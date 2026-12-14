"""Admission, routing, and endpoint health for the machine-local broker."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic

from rsi_efficiency.api.settings import SLOTS, Endpoint, PoolName
from rsi_efficiency.api.types import ApiFailure, Failure, PoolError
from rsi_efficiency.protocol import Role


@dataclass(frozen=True)
class RoutingLimits:
    unavailable_seconds: float = 300
    cooldown_seconds: float = 300
    recovery_probe_seconds: float = 15
    fault_threshold: int = 5


@dataclass
class Batch:
    name: str
    endpoints: dict[str, Endpoint]
    tasks: set[str]
    reflections: set[str]
    timeout: float
    closing: bool = False

    def selected(self, pool: PoolName) -> set[str]:
        return self.tasks if pool == "task" else self.reflections


@dataclass
class Health:
    disabled: bool = False
    faults: int = 0
    cooldown_until: float = 0
    recovered_at: float = 0
    in_flight: int = 0
    served: int = 0

    def refresh(self, now: float) -> None:
        if self.cooldown_until and now >= self.cooldown_until:
            self.recovered_at = self.cooldown_until
            self.cooldown_until = 0
            self.faults = 0

    @property
    def available(self) -> bool:
        return not self.disabled and self.cooldown_until == 0


class Scheduler:
    def __init__(self, limits: RoutingLimits):
        self.limits = limits
        self.health = {slot: Health() for slot in SLOTS}
        self.batches: dict[str, Batch] = {}
        self._change = asyncio.Event()

    def notify(self) -> None:
        change = self._change
        self._change = asyncio.Event()
        change.set()

    def _active(self) -> dict[str, Endpoint]:
        return {
            slot: batch.endpoints[slot]
            for batch in self.batches.values()
            for slot in batch.tasks | batch.reflections
        }

    def _validate(self, batch: Batch, slots: set[str]) -> None:
        active = self._active()
        for slot in sorted(slots):
            endpoint = batch.endpoints[slot]
            if slot in active and active[slot] != endpoint:
                raise PoolError(f"Slot {slot} has a different configuration in another active batch")
            if any(other != slot and ep.identity == endpoint.identity for other, ep in active.items()):
                raise PoolError(f"Slot {slot} duplicates another active endpoint")
            active[slot] = endpoint

    def register(self, token: str, batch: Batch) -> None:
        if not batch.tasks:
            raise PoolError("A batch must select at least one TASK slot")
        if any(other.name == batch.name for other in self.batches.values()):
            raise PoolError(f"Batch {batch.name} is already registered")
        self._validate(batch, batch.tasks | batch.reflections)
        self.batches[token] = batch
        self.notify()

    def unregister(self, token: str) -> None:
        del self.batches[token]
        self.notify()

    def add(self, name: str, tasks: set[str], reflections: set[str]) -> Batch:
        batch = next((item for item in self.batches.values() if item.name == name), None)
        if batch is None:
            raise PoolError(f"No active batch named {name}")
        requested = tasks | reflections
        for slot in requested:
            if slot not in batch.endpoints:
                raise PoolError(f"Slot {slot} is missing from the batch's environment snapshot")
        self._validate(batch, requested)
        batch.tasks.update(tasks)
        batch.reflections.update(reflections)
        self.notify()
        return batch

    def switch(self, slot: str, enabled: bool) -> None:
        state = self.health[slot]
        now = monotonic()
        state.refresh(now)
        if enabled and state.disabled:
            state.recovered_at = now
        state.disabled = not enabled
        self.notify()

    def success(self, slot: str) -> None:
        state = self.health[slot]
        now = monotonic()
        state.refresh(now)
        state.faults = 0
        state.recovered_at = now
        self.notify()

    def fault(self, slot: str) -> None:
        state = self.health[slot]
        now = monotonic()
        state.refresh(now)
        if not state.disabled and not state.cooldown_until:
            state.faults += 1
            if state.faults >= self.limits.fault_threshold:
                state.cooldown_until = now + self.limits.cooldown_seconds
        self.notify()

    def release(self, slot: str) -> None:
        self.health[slot].in_flight -= 1
        self.notify()

    def dispatched(self, slot: str) -> None:
        self.health[slot].served += 1

    async def acquire(
        self,
        batch: Batch,
        role: Role,
        pinned: str | None,
        previous: Failure | None,
        reassignments: int,
        temperature: float,
        cancelled: Callable[[], bool],
    ) -> Endpoint | None:
        unavailable_since = None
        pool: PoolName = "reflection" if role == "improver" else "task"
        while not cancelled():
            now = monotonic()
            selected = {pinned} if pinned is not None else batch.selected(pool)
            slots = {
                slot
                for slot in selected
                if temperature == 1 or not batch.endpoints[slot].default_temperature_only
            }
            for slot in slots:
                self.health[slot].refresh(now)
            online = [slot for slot in sorted(slots) if self.health[slot].available]
            wake_after = [
                self.health[slot].cooldown_until for slot in slots if self.health[slot].cooldown_until
            ]
            # Wait for a healthy alternate even when it is busy. The failed endpoint
            # can be retried only after a recovery signal or a delayed retry probe.
            if pinned is None and previous is not None and previous.slot in online:
                failed = previous.slot
                alternatives = [slot for slot in online if slot != failed]
                # Leave later recovery probes more time when the same endpoint
                # keeps failing and no other batch can confirm its recovery.
                delay = min(
                    self.limits.recovery_probe_seconds * 4 ** max(0, reassignments - 1),
                    self.limits.unavailable_seconds * 0.9,
                )
                probe_at = previous.at + delay
                if alternatives:
                    online = alternatives
                elif self.health[failed].recovered_at <= previous.at:
                    if previous.kind == "disabled" or now < probe_at:
                        online = []
                        if previous.kind != "disabled":
                            wake_after.append(probe_at)

            if online:
                unavailable_since = None
                candidates = [
                    batch.endpoints[slot]
                    for slot in online
                    if self.health[slot].in_flight < batch.endpoints[slot].capacity
                ]
                if candidates:
                    endpoint = min(candidates, key=self._load)
                    self.health[endpoint.slot].in_flight += 1
                    return endpoint
            else:
                if unavailable_since is None:
                    unavailable_since = now
                deadline = unavailable_since + self.limits.unavailable_seconds
                if now >= deadline:
                    slot = pinned if pinned is not None else (previous.slot if previous else None)
                    code = "no_compatible_endpoint" if selected and not slots else "no_available_endpoint"
                    raise ApiFailure(Failure(slot, role, None, code, "unavailable", now))
                wake_after.append(deadline)

            delay = min(wake_after) - now if wake_after else None
            try:
                async with asyncio.timeout(delay):
                    await self._change.wait()
            except TimeoutError:
                continue
        return None

    def _load(self, endpoint: Endpoint) -> tuple[float, float]:
        state = self.health[endpoint.slot]
        return state.in_flight / endpoint.capacity, state.served / endpoint.capacity

    def status(self) -> dict:
        now = monotonic()
        active = self._active()
        rows = {}
        for slot, state in self.health.items():
            state.refresh(now)
            rows[slot] = {
                "enabled": not state.disabled,
                "consecutive_faults": state.faults,
                "cooldown_remaining_seconds": round(max(0, state.cooldown_until - now), 3),
                "in_flight": state.in_flight,
                "capacity": active[slot].capacity if slot in active else None,
            }
        return {
            "slots": rows,
            "batches": {
                batch.name: {"task": sorted(batch.tasks), "reflection": sorted(batch.reflections)}
                for batch in self.batches.values()
            },
        }
