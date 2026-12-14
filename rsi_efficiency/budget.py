from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import Callable

from rsi_efficiency.protocol import SearchLimits


class SearchStopped(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class SearchClock:
    binding: str
    search_seconds: float
    wall_timestamp: float
    running: bool

    def __post_init__(self) -> None:
        if (
            not isinstance(self.binding, str) or type(self.running) is not bool
            or any(type(v) not in (int, float) or not isfinite(v) or v < 0
                   for v in (self.search_seconds, self.wall_timestamp))
        ):
            raise ValueError("Invalid search timing snapshot")


class SearchBudget:
    def __init__(self, limits: SearchLimits, clock: Callable[[], float] = monotonic):
        self.limits = limits
        self.clock = clock
        self.started = clock()
        self.restored_seconds = 0.0
        self.improver_tokens = 0
        self.proposals: set[str] = set()

    @property
    def elapsed(self) -> float:
        return self.clock() - self.started

    @property
    def remaining(self) -> int:
        return self.limits.unique_proposals - len(self.proposals)

    def restore_elapsed(self, seconds: float) -> None:
        if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid restored search duration")
        self.started -= max(0.0, seconds - self.restored_seconds)
        self.restored_seconds = max(self.restored_seconds, seconds)

    def check_proposal(self) -> None:
        if self.remaining <= 0:
            raise SearchStopped("unique_proposals")

    def admit(self, identifier: str) -> bool:
        if identifier in self.proposals:
            return False
        self.check_proposal()
        self.proposals.add(identifier)
        return True

    def record(self) -> dict:
        return {
            "improver_tokens": self.improver_tokens,
            "unique_proposals": len(self.proposals),
            "search_seconds": self.elapsed,
        }
