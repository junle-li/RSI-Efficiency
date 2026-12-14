"""Client for the local broker and logical request accounting."""

from __future__ import annotations

import select
import socket
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from itertools import count
from pathlib import Path

from rsi_efficiency.api import wire
from rsi_efficiency.api.receipts import reflection_directory, reflection_receipt
from rsi_efficiency.api.settings import ApiSettings
from rsi_efficiency.api.types import (
    ApiFailure,
    CellGate,
    Completion,
    Deadline,
    EpisodeExpired,
    Failure,
    PoolError,
    Retry,
    Usage,
    call_cost,
    failure_cost,
)
from rsi_efficiency.common import atomic_json, digest
from rsi_efficiency.protocol import Protocol, Role

_QUEUE_CHECK_SECONDS = 0.25


class _Reassign(ApiFailure):
    """The shared policy grants another attempt for this failure."""


class Attempt:
    def __init__(self, sock: socket.socket, protocol: Protocol, gate: CellGate, retry: Retry):
        self.socket = sock
        self.protocol = protocol
        self.gate = gate
        self.retry = retry
        self.slot: str | None = None
        self.calls: list[dict] = []
        self.finished = False
        self.inflight = None
        self.receipt_directory: Path | None = None
        self.persist: Callable[[], None] = lambda: None
        self.retain_on_failure: Callable[[Failure], bool] | None = None

    def _reply(self, *, stage: str | None = None) -> dict:
        try:
            return wire.response(self.socket)
        except ApiFailure as error:
            call = failure_cost(error.failure, stage)
            if self.inflight is not None:
                call["dispatch_id"] = self.inflight["dispatch_id"]
            self.calls.append(call)
            if not error.failure.outcome_unknown:
                self.inflight = None
            self.persist()
            if self.slot is None:
                self.slot = error.failure.slot
            if self.retain_on_failure is not None and self.retain_on_failure(error.failure):
                # The caller can use the confirmed ledger to recover separately.
                self.finished = True
                raise
            # Close the gate as soon as the terminal reply arrives, before
            # unwinding the native worker or writing any audit files.
            if self.retry.advance(error):
                failure = _Reassign(error.failure)
            else:
                failure = self.retry.terminal(self.gate, error)
            raise failure from error

    def _send(self, row: dict, *, stage: str | None = None) -> None:
        try:
            wire.send(self.socket, row)
        except OSError as error:
            # A disable notice can already be queued when the peer closes its
            # write side. Preserve that reason even after a failed local send.
            self._reply(stage=stage)
            raise PoolError("Local API broker disconnected during dispatch") from error

    def check_abort(self) -> None:
        if select.select([self.socket], [], [], 0)[0]:
            self._reply()
            raise PoolError("Unexpected message from the local API broker")

    def complete(
        self,
        role: Role,
        messages: list[dict],
        parameters: dict,
        before_send: Callable[[], None],
        *,
        reasoning: str | None = None,
        deadline: Deadline | None = None,
        stage: str | None = None,
    ) -> Completion:
        def authorize() -> None:
            before_send()
            if deadline is not None:
                deadline.remaining()

        self.check_abort()
        self.gate.check()
        authorize()
        self._send(
            {
                "op": "complete",
                "role": role,
                "messages": messages,
                "parameters": parameters,
                "stage": stage,
                "reasoning": reasoning if role == "improver" else self.protocol.task_reasoning_effort,
            }, stage=stage,
        )
        while not select.select([self.socket], [], [], _QUEUE_CHECK_SECONDS)[0]:
            self.gate.check()
            authorize()
        admission = self._reply(stage=stage)
        self.slot = admission["admitted"]
        identifier = admission["dispatch_id"]

        def dispatch() -> None:
            authorize()
            number = len(self.calls) + 1
            self.inflight = {"dispatch_id": identifier, "call": number, "role": role, "stage": stage}
            self.persist()
            self._send({"op": "send", "number": number, "deadline": deadline.end if deadline is not None else None,
                        "receipt_directory": str(self.receipt_directory.resolve()) if self.receipt_directory else None},
                       stage=stage)

        self.gate.dispatch(dispatch)
        # A cell may stop while this request is already dispatched. Drain it
        # so that a confirmed response can still be audited.
        row = self._reply(stage=stage)
        if "expired" in row:
            self.inflight = None
            self.persist()
            raise EpisodeExpired
        completion = Completion.from_wire(row["completion"])
        self.calls.append({**call_cost(completion, role, stage), "dispatch_id": identifier})
        self.inflight = None
        if role == "improver":
            self.finished = True
        self.persist()
        return completion

    def finish(self, *, expired: bool = False) -> None:
        if expired:
            # The broker can still be waiting for admission or send permission.
            # Closing withdraws that request; dispatched calls have already drained.
            self.socket.close()
        else:
            self.check_abort()
            self._send({"op": "finish"})
            self._reply()
        self.finished = True

    @property
    def confirmed_total_tokens(self) -> int:
        return sum(
            call["usage"]["counts"].get("total_tokens", 0) for call in self.calls if call["usage"] is not None
        )

    def audit(self) -> dict:
        confirmed = self.confirmed_total_tokens
        return {
            "status": "completed" if self.finished else "discarded",
            **({"broker_receipts": True} if self.receipt_directory else {}),
            **({"inflight": self.inflight} if self.inflight is not None else {}),
            "slot": self.slot,
            "counted_total_tokens": confirmed if self.finished else None,
            "confirmed_total_tokens": confirmed,
            "calls": self.calls,
        }


class ApiPool:
    def __init__(self, settings: ApiSettings, protocol: Protocol, *, name: str, address: str | None = None):
        self.address = address if address is not None else wire.address()
        self.protocol = protocol
        # Include configured standby routes that could be activated for this batch.
        self.context_limits = [(settings.reflection_windows[ep.slot], ep.default_temperature_only)
                               for ep in (*settings.reflections, *settings.standby)
                               if ep.slot in settings.reflection_windows]
        self.registration = wire.connect(self.address, start=address is None)
        try:
            wire.send(
                self.registration,
                {
                    "op": "register",
                    "name": name,
                    "tasks": [ep.slot for ep in settings.tasks],
                    "reflections": [ep.slot for ep in settings.reflections],
                    "endpoints": [
                        asdict(ep) for ep in settings.tasks + settings.reflections + settings.standby
                    ],
                    "timeout": settings.timeout,
                },
            )
            registration = wire.response(self.registration)
            if registration.get("dispatch_receipts") != 1:
                raise PoolError("The active broker predates dispatch receipts. Restart it after its active runs finish.")
            self.token = registration["batch"]
        except BaseException:
            self.registration.close()
            raise

    def close(self) -> None:
        with self.registration:
            wire.send(self.registration, {"op": "close"})
            wire.response(self.registration)

    @contextmanager
    def attempt(self, gate: CellGate, *, role: Role, retry: Retry | None = None) -> Iterator[Attempt]:
        gate.check()
        state = retry if retry is not None else Retry()
        previous = state.previous
        with wire.connect(self.address) as sock:
            wire.send(
                sock,
                {
                    "op": "begin",
                    "batch": self.token,
                    "role": role,
                    "previous": asdict(replace(previous, usage=None)) if previous is not None else None,
                    "reassignments": state.reassignments,
                },
            )
            wire.response(sock)
            yield Attempt(sock, self.protocol, gate, state)

    def run_attempts[T](
        self,
        gate: CellGate,
        role: Role,
        execute: Callable[[Attempt, int], T],
        record: Callable[[int, dict], None],
        *,
        retry: Retry | None = None,
    ) -> T:
        if retry is None:
            retry = Retry()
        for number in count(1):
            with self.attempt(gate, role=role, retry=retry) as attempt:
                try:
                    return execute(attempt, number)
                except _Reassign:
                    continue
                finally:
                    record(number, attempt.audit())

    def reflect(
        self,
        gate: CellGate,
        messages: list[dict],
        parameters: dict,
        before_send: Callable[[], None],
        *,
        reasoning: str | None,
        audit_path: Path,
    ) -> Completion:
        request_id = digest([messages, parameters, reasoning])
        previous = reflection_receipt(audit_path, recover_reply=True) if audit_path.is_file() else {}
        if previous and previous["request_sha256"] != request_id:
            raise ValueError("Reflection receipt belongs to a different request")
        attempts = list(previous.get("attempts", []))
        if "response" in previous and attempts:
            call = next(c for attempt in reversed(attempts) for c in reversed(attempt["calls"])
                        if c["status"] == "completed")
            usage = Usage(**call["usage"])
            data = {"choices": [{"message": {"role": "assistant", "content": previous["response"]},
                                 "finish_reason": call["finish_reason"]}], "usage": usage.counts}
            return Completion(data, previous["counted_total_tokens"], call["elapsed_seconds"], call["slot"], usage)
        offset = len(attempts)
        body = {}

        def record(number: int, audit: dict) -> None:
            index = offset + number - 1
            if index == len(attempts):
                attempts.append(audit)
            else:
                attempts[index] = audit
            atomic_json(audit_path, {"request_sha256": request_id, "attempts": attempts,
                                     "counted_total_tokens": audit["counted_total_tokens"], **body})

        def execute(attempt: Attempt, number: int) -> Completion:
            # Commit the response and the confirmed receipt in the same replacement.
            attempt.receipt_directory = reflection_directory(audit_path, offset + number)
            attempt.persist = lambda: record(number, attempt.audit()) if not attempt.finished else None
            reply = attempt.complete("improver", messages, parameters, before_send, reasoning=reasoning)
            body["response"] = reply.data["choices"][0]["message"].get("content") or ""
            record(number, attempt.audit())
            return reply

        return self.run_attempts(gate, "improver", execute, record)


def control(action: str, *, address: str | None = None, **fields) -> dict:
    path = address if address is not None else wire.address()
    with wire.connect(path, start=address is None and action != "shutdown") as sock:
        wire.send(sock, {"op": action, **fields})
        return wire.response(sock)
