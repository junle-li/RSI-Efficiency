"""Share provider connections, capacity, and switches across local batches."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import socket
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx

from rsi_efficiency.api import wire
from rsi_efficiency.api.dispatch import Dispatch
from rsi_efficiency.api.scheduler import Batch, RoutingLimits, Scheduler
from rsi_efficiency.api.settings import SLOTS, Endpoint, parse_slots
from rsi_efficiency.api.streaming import complete_http
from rsi_efficiency.api.types import (
    MAX_REASSIGNMENTS,
    ApiFailure,
    Completion,
    Deadline,
    EpisodeExpired,
    Failure,
    PoolError,
)
from rsi_efficiency.common import ROOT
from rsi_efficiency.protocol import Role

LOG = logging.getLogger(__name__)
_ROLES = ("task", "environment", "evaluator", "improver")


@dataclass(eq=False)
class Session:
    token: str
    role: Role
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    reassignments: int
    slot: str | None = None
    request: asyncio.Task[Completion] | None = None
    dispatch: Dispatch | None = None
    disabled: bool = False
    done: asyncio.Event = field(default_factory=asyncio.Event)

    def disconnect(self) -> None:
        if self.request is not None:
            self.request.cancel()
        self.writer.close()

    async def transfer(self, call: asyncio.Task[Completion], disconnected: asyncio.Task[bytes],
                       write_failed: asyncio.Future[PoolError]) -> Completion | None:
        self.request = call
        try:
            await asyncio.wait((call, disconnected, write_failed), return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not call.done():
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
        return None if call.cancelled() else call.result()

    def disable(self) -> None:
        self.disabled = True
        if self.dispatch is not None:
            # Only cancel the HTTP transfer. The session owns the final receipt and client notification.
            if self.request is not None:
                self.request.cancel()
            return
        if not self.writer.is_closing():
            wire.write_async(self.writer, {"failure": asdict(self.disabled_failure())})
        self.disconnect()

    def disabled_failure(self) -> Failure:
        usage = self.dispatch.meter.snapshot() if self.dispatch is not None else None
        unknown = self.request is not None and not (usage and usage.counts)
        return Failure(self.slot, self.role, None, "endpoint_disabled", "disabled", monotonic(), usage, unknown)


class Broker:
    def __init__(
        self,
        *,
        limits: RoutingLimits = RoutingLimits(),
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.scheduler = Scheduler(limits)
        self.sessions: set[Session] = set()
        self.stopped = asyncio.Event()
        self.ready = asyncio.Event()
        self.receipt_writers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="broker-receipt")
        capacity = httpx.Limits(max_connections=None, max_keepalive_connections=64)
        # Keep plain HTTP credentials on the direct route. HTTPS can use the
        # process's standard proxy settings with TLS to the provider.
        mounts = (
            {"http://": httpx.AsyncHTTPTransport(retries=0, limits=capacity)} if transport is None else None
        )
        self.client = httpx.AsyncClient(
            transport=transport,
            mounts=mounts,
            limits=capacity,
            timeout=None,
        )

    async def serve(self, path: str) -> None:
        async with AsyncExitStack() as stack:
            stack.enter_context(self.receipt_writers)
            await stack.enter_async_context(self.client)
            server = await asyncio.start_unix_server(self.handle, path=path)
            await stack.enter_async_context(server)
            self.ready.set()
            await self.stopped.wait()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            peer = writer.get_extra_info("socket")
            _, uid, _ = struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if uid != os.getuid():
                raise PoolError("The broker accepts connections from its owner")
            request = await wire.receive_async(reader)
            operation = request["op"]
            if operation == "register":
                await self._register(request, reader, writer)
            elif operation == "begin":
                await self._session(request, reader, writer)
            else:
                await self._control(operation, request, writer)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        except (PoolError, ValueError, KeyError, TypeError) as error:
            if not writer.is_closing():
                await wire.send_async(writer, {"error": str(error)})
        except Exception:
            LOG.exception("Local API broker request failed")
            if not writer.is_closing():
                await wire.send_async(writer, {"error": "Local API broker request failed; see its log"})
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass

    async def _register(self, row: dict, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        endpoints = {config["slot"]: Endpoint(**config) for config in row["endpoints"]}
        tasks = set(parse_slots(",".join(row["tasks"]), "task"))
        reflections = (
            set(parse_slots(",".join(row["reflections"]), "reflection")) if row["reflections"] else set()
        )
        if not tasks | reflections <= endpoints.keys():
            raise PoolError("Selected endpoints are missing from the batch configuration")
        batch = Batch(row["name"], endpoints, tasks, reflections, row["timeout"])
        token = uuid4().hex
        self.scheduler.register(token, batch)
        try:
            await wire.send_async(writer, {"batch": token, "dispatch_receipts": 1})
            closing = await wire.receive_async(reader)
            if closing["op"] != "close":
                raise PoolError("Expected batch close")
        finally:
            batch.closing = True
            sessions = [s for s in self.sessions if s.token == token]
            for session in sessions:
                session.disconnect()
            await asyncio.gather(*(s.done.wait() for s in sessions))
            self.scheduler.unregister(token)
        await wire.send_async(writer, {"closed": True})

    async def _control(self, operation: str, row: dict, writer: asyncio.StreamWriter) -> None:
        if operation in {"disable", "enable"}:
            slot = row["slot"]
            if slot not in SLOTS:
                raise PoolError("Unknown endpoint slot")
            self.scheduler.switch(slot, operation == "enable")
            if operation == "disable":
                for session in self.sessions:
                    if session.slot == slot:
                        session.disable()
        elif operation == "add":
            tasks = set(parse_slots(row["tasks"], "task")) if row["tasks"] else set()
            reflections = set(parse_slots(row["reflections"], "reflection")) if row["reflections"] else set()
            if not tasks and not reflections:
                raise PoolError("Select at least one endpoint to add")
            self.scheduler.add(row["name"], tasks, reflections)
        elif operation == "shutdown":
            if self.scheduler.batches:
                raise PoolError("Active batches must finish before broker shutdown")
            await wire.send_async(writer, {"shutdown": True})
            self.stopped.set()
            return
        elif operation != "status":
            raise PoolError("Unknown pool operation")
        await wire.send_async(writer, self.scheduler.status())

    async def _session(self, row: dict, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        token = row["batch"]
        batch = self.scheduler.batches.get(token)
        if batch is None or batch.closing:
            raise PoolError("Batch is no longer registered")
        role = row["role"]
        if role not in {"task", "improver"}:
            raise PoolError("Start a TASK or Reflection attempt")
        previous = Failure.from_wire(row["previous"]) if row["previous"] is not None else None
        session = Session(token, role, reader, writer, row["reassignments"])
        self.sessions.add(session)
        try:
            await wire.send_async(writer, {"ready": True})
            while not writer.is_closing():
                request = await wire.receive_async(reader)
                if request["op"] == "finish":
                    session.slot = None
                    await wire.send_async(writer, {"finished": True})
                    return
                if request["op"] != "complete" or request["role"] not in _ROLES:
                    raise PoolError("Expected a chat completion")
                if (role == "improver") != (request["role"] == "improver"):
                    raise PoolError("An attempt cannot change API pools")
                session.role = request["role"]
                if session.disabled:
                    raise ApiFailure(session.disabled_failure())
                completed = await self._complete(batch, session, request, previous)
                if not completed:
                    return
        except EpisodeExpired:
            if not writer.is_closing():
                await wire.send_async(writer, {"expired": True})
        except ApiFailure as error:
            if not writer.is_closing():
                await wire.send_async(writer, {"failure": asdict(error.failure)})
        finally:
            self.sessions.discard(session)
            session.done.set()

    async def _complete(self, batch: Batch, session: Session, row: dict, previous: Failure | None) -> bool:
        # A queued client may leave because its search budget or cell has stopped.
        # Wait for its dispatch permission only after granting a capacity slot.
        permission = asyncio.create_task(wire.receive_async(session.reader))
        permission.add_done_callback(lambda _: self.scheduler.notify())
        endpoint = None
        try:
            endpoint = await self.scheduler.acquire(
                batch,
                session.role,
                session.slot,
                previous,
                session.reassignments,
                row["parameters"].get("temperature", 1),
                lambda: permission.done() or session.writer.is_closing(),
            )
            if endpoint is None:
                return False
            session.slot = endpoint.slot
            identifier = uuid4().hex
            await wire.send_async(session.writer, {"admitted": endpoint.slot, "dispatch_id": identifier})
            grant = await permission
            if grant["op"] != "send":
                raise PoolError("Expected dispatch permission")
            if session.writer.is_closing():
                return False
            directory = Path(grant.get("receipt_directory") or ROOT / ".cache/api-pool/dispatches")
            if not directory.is_absolute():
                raise PoolError("Dispatch receipt directory must be absolute")
            dispatch = Dispatch(directory / f"{identifier}.json", grant.get("number", 1), session.role,
                                row.get("stage"), endpoint.usage_mode, self.receipt_writers)
            reply = await self._dispatch(batch, session, endpoint, row, grant.get("deadline"), dispatch)
            if reply is None:
                return False
            self.scheduler.release(endpoint.slot)
            endpoint = None
            one_request = session.role == "improver"
            if one_request:
                session.slot = None
            await wire.send_async(session.writer, {"completion": asdict(reply)})
            return not one_request
        finally:
            session.dispatch = None
            if endpoint is not None:
                self.scheduler.release(endpoint.slot)
            permission.cancel()
            await asyncio.gather(permission, return_exceptions=True)

    async def _dispatch(
        self, batch: Batch, session: Session, endpoint: Endpoint, row: dict, deadline: float | None, dispatch: Dispatch
    ) -> Completion | None:
        if deadline is not None:
            Deadline(deadline).remaining()
        session.dispatch = dispatch
        disconnected = asyncio.create_task(session.reader.read(1))
        reply = None
        failure = None
        try:
            await dispatch.start()
            try:
                if not session.disabled and not disconnected.done() and not session.writer.is_closing():
                    self.scheduler.dispatched(endpoint.slot)
                    call = asyncio.create_task(complete_http(
                        self.client, endpoint, session.role, row["messages"], row["parameters"],
                        row["reasoning"], batch.timeout, dispatch.meter, dispatch.path.stem,
                    ))
                    reply = await session.transfer(call, disconnected, dispatch.write_failed)
                if session.disabled and reply is None:
                    raise ApiFailure(session.disabled_failure())
                if session.request is None:
                    # The client left while the initial receipt was being saved. No HTTP request left the broker.
                    failure = Failure(endpoint.slot, session.role, None, "client_disconnected_before_send",
                                      "request", monotonic(), dispatch.meter.snapshot())
            except ApiFailure as error:
                failure = error.failure
                if error.failure.kind == "endpoint" and session.reassignments < MAX_REASSIGNMENTS:
                    self.scheduler.fault(endpoint.slot)
                raise
            finally:
                await dispatch.finish(reply, failure)
            if reply is not None:
                self.scheduler.success(endpoint.slot)
            return None if disconnected.done() or session.writer.is_closing() else reply
        finally:
            disconnected.cancel()
            await asyncio.gather(disconnected, return_exceptions=True)
            session.request = None


async def _main() -> None:
    try:
        await Broker().serve(wire.address())
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise


if __name__ == "__main__":
    asyncio.run(_main())
