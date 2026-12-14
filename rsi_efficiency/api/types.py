from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from threading import RLock
from time import monotonic
from typing import Literal

from rsi_efficiency.protocol import Role

FailureKind = Literal["endpoint", "disabled", "request", "unavailable"]
Settlement = Literal["final", "incremental", "unsettled"]
MAX_REASSIGNMENTS = 3
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


@dataclass(frozen=True)
class Usage:
    settlement: Settlement
    counts: dict[str, int]
    increments: list[tuple[int, int, int]]

    @property
    def known_total(self) -> int | None:
        return self.counts.get("total_tokens")


@dataclass(frozen=True)
class Failure:
    slot: str | None
    role: Role
    http_status: int | None
    code: str | int
    kind: FailureKind
    at: float
    usage: Usage | None = None
    outcome_unknown: bool = False

    @classmethod
    def from_wire(cls, row: dict) -> Failure:
        usage = row["usage"]
        return cls(**{**row, "usage": Usage(**usage) if usage is not None else None})

    def record(self) -> dict:
        return {
            "slot": self.slot,
            "role": self.role,
            "http_status": self.http_status,
            "code": self.code,
            "kind": self.kind,
            **({"outcome_unknown": True} if self.outcome_unknown else {}),
        }


class ApiFailure(RuntimeError):
    def __init__(self, failure: Failure, *, reassignments: int | None = None):
        self.failure = failure
        self.reassignments = reassignments
        super().__init__(
            f"{failure.role} API slot {failure.slot} failed ({failure.http_status}, {failure.code})"
        )

    def record(self) -> dict:
        row = self.failure.record()
        if self.reassignments is not None:
            row["failure_reassignments"] = self.reassignments
        return row


class PoolError(RuntimeError):
    pass


class CellStopped(RuntimeError):
    pass


class EpisodeExpired(TimeoutError):
    pass


@dataclass(frozen=True)
class Deadline:
    end: float

    def remaining(self) -> float:
        seconds = self.end - monotonic()
        if seconds <= 0:
            raise EpisodeExpired
        return seconds


@dataclass
class CellGate:
    failure: ApiFailure | None = None
    # A failed dispatch write can receive a terminal notice and stop its own gate.
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def check(self) -> None:
        with self._lock:
            self._check()

    def dispatch(self, send: Callable[[], None]) -> None:
        with self._lock:
            self._check()
            send()

    def _check(self) -> None:
        if self.failure is not None:
            raise CellStopped(str(self.failure))

    def stop(self, failure: ApiFailure) -> None:
        with self._lock:
            if self.failure is None:
                self.failure = failure


@dataclass(frozen=True)
class Completion:
    data: dict
    total_tokens: int
    elapsed_seconds: float
    endpoint_slot: str
    usage: Usage

    @classmethod
    def from_wire(cls, row: dict) -> Completion:
        return cls(**{**row, "usage": Usage(**row["usage"])})

    def worker_reply(self) -> dict:
        return {
            "data": self.data,
            "total_tokens": self.total_tokens,
            "elapsed_seconds": self.elapsed_seconds,
            "endpoint_slot": self.endpoint_slot,
        }


@dataclass
class Retry:
    previous: Failure | None = None
    reassignments: int = 0

    def advance(self, error: ApiFailure) -> bool:
        self.previous = error.failure
        if error.failure.kind == "disabled":
            return True
        if error.failure.kind == "endpoint" and self.reassignments < MAX_REASSIGNMENTS:
            self.reassignments += 1
            return True
        return False

    def terminal(self, gate: CellGate, error: ApiFailure) -> ApiFailure:
        final = ApiFailure(error.failure, reassignments=self.reassignments)
        gate.stop(final)
        return final


def call_cost(reply: Completion, role: Role, stage: str | None) -> dict:
    usage = reply.data["usage"]
    return {
        "role": role,
        "stage": stage,
        "settlement": reply.usage.settlement,
        "finish_reason": reply.data["choices"][0].get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "slot": reply.endpoint_slot,
        "status": "completed",
        "elapsed_seconds": reply.elapsed_seconds,
        "total_tokens": reply.total_tokens,
        "usage": asdict(reply.usage),
    }


def failure_cost(error: Failure, stage: str | None = None) -> dict:
    counts = error.usage.counts if error.usage is not None else {}
    return {
        **error.record(),
        "stage": stage,
        "status": "failed",
        "settlement": error.usage.settlement if error.usage is not None else "unsettled",
        "finish_reason": None,
        "prompt_tokens": counts.get("prompt_tokens"),
        "completion_tokens": counts.get("completion_tokens"),
        "reasoning_tokens": None,
        "total_tokens": None,
        "usage": asdict(error.usage) if error.usage is not None else None,
    }
