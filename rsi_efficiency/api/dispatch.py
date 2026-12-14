"""Ordered receipt writes for one provider dispatch, owned by the broker event loop."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from rsi_efficiency.api.settings import UsageMode
from rsi_efficiency.api.streaming import UsageTracker
from rsi_efficiency.api.types import Completion, Failure, PoolError, Usage, call_cost, failure_cost
from rsi_efficiency.common import atomic_json
from rsi_efficiency.protocol import Role

PROGRESS_SECONDS = 10.0
LOG = logging.getLogger(__name__)


class Dispatch:
    def __init__(self, path: Path, number: int, role: Role, stage: str | None,
                 mode: UsageMode, writers: ThreadPoolExecutor):
        self.path = path
        self.number = number
        self.role = role
        self.stage = stage
        self.meter = UsageTracker(mode, on_usage=self._changed)
        self.loop = asyncio.get_running_loop()
        self.writers = writers
        self.write_failed: asyncio.Future[PoolError] = self.loop.create_future()
        self._pending: asyncio.Future[None] | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._next_save = float("-inf")
        self._dirty = False
        self._closing = False

    def _write(self, state: str, result: Usage | Failure | Completion) -> None:
        # Runs on a bounded writer pool. Its argument contains only data frozen on the event loop.
        identifier = self.path.stem
        extra = {}
        if isinstance(result, Completion):
            call = call_cost(result, self.role, self.stage)
            if self.role == "improver":
                extra["response"] = result.data["choices"][0]["message"].get("content") or ""
        elif isinstance(result, Failure):
            call = failure_cost(result, self.stage)
        else:
            call = {"role": self.role, "stage": self.stage, "status": "unknown", "usage": asdict(result)}
        try:
            atomic_json(self.path, {"dispatch_id": identifier, "number": self.number, "state": state,
                                    "call": {**call, "dispatch_id": identifier}, **extra})
        except (OSError, ValueError, TypeError) as error:
            LOG.error("Could not write %s dispatch receipt %s: %s", state, self.path, error)
            raise PoolError(f"Could not write {state} dispatch receipt {self.path}: {error}") from error

    def _submit(self, state: str, result: Usage | Failure | Completion) -> asyncio.Future[None]:
        return self.loop.run_in_executor(self.writers, self._write, state, result)

    async def start(self) -> None:
        await self._submit("dispatched", self.meter.snapshot(include_increments=False))

    def _changed(self) -> None:
        if not self._dirty:
            self._dirty = True
            self._schedule()

    def _schedule(self) -> None:
        if self._closing or self._pending is not None or not self._dirty or self.write_failed.done():
            return
        if self.loop.time() >= self._next_save:
            self._flush()
        else:
            self._timer = self.loop.call_at(self._next_save, self._flush)

    def _flush(self) -> None:
        self._timer = None
        self._dirty = False
        self._pending = self._submit("dispatched", self.meter.snapshot(include_increments=False))
        self._pending.add_done_callback(self._saved)

    def _saved(self, write: asyncio.Future[None]) -> None:
        self._pending = None
        if error := write.exception():
            self.write_failed.set_result(error)
            return
        self._next_save = self.loop.time() + PROGRESS_SECONDS
        self._schedule()

    async def finish(self, reply: Completion | None, failure: Failure | None) -> None:
        self._closing = True
        self.meter.on_usage = None
        if self._timer is not None:
            self._timer.cancel()
        if self._pending is not None:
            # Even after a progress failure, try to preserve the definitive result.
            await asyncio.wait([self._pending])
        if reply is not None:
            await self._submit("completed", reply)
        elif failure is not None:
            await self._submit("unknown" if failure.outcome_unknown else "failed", failure)
        else:
            await self._submit("unknown", self.meter.snapshot())
        if self.write_failed.done():
            raise self.write_failed.result()
