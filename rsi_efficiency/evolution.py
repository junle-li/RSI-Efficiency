"""Paired evolve sampling and quality/cost decisions, independent of search method."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from random import Random

from rsi_efficiency.catalog import TaskRecord
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.protocol import EvolveSampling

SCORE_ALLOWANCE = 2
PARENT_TOKEN_LIMIT_PERCENT = 103
EVOLVE_GATE_GUIDANCE = (
    f"On n, the candidate can lose at most {SCORE_ALLOWANCE} total official score points vs the paired parent. "
    f"On n+m, it can lose at most {SCORE_ALLOWANCE} points vs paired H0. "
    f"On each batch, mean whole-episode tokens must be at most {PARENT_TOKEN_LIMIT_PERCENT}% "
    "of the paired parent's mean."
)


def meets_quality_floor(child: Measurement, reference: Measurement) -> bool:
    return child.score + SCORE_ALLOWANCE + 1e-12 >= reference.score


@dataclass(frozen=True, slots=True)
class RoundTasks:
    n: list[TaskRecord]
    m: list[TaskRecord]

    @property
    def all(self) -> list[TaskRecord]:
        return self.n + self.m

    @classmethod
    def draw(
        cls, train: Sequence[TaskRecord], seed: int, number: int, sampling: EvolveSampling
    ) -> RoundTasks:
        domain = train[0].benchmark
        rng = Random(f"{domain}/{seed}/{number}")
        n = sampling.proposal_tasks
        rows = rng.sample(train, n + sampling.expansion_tasks[domain])
        return cls(rows[:n], rows[n:])


@dataclass(frozen=True, slots=True)
class Comparison:
    h0: Measurement
    parent: Measurement
    child: Measurement

    def __post_init__(self) -> None:
        for h, p, c in zip(
            self.h0.observations, self.parent.observations, self.child.observations, strict=True
        ):
            if not (
                h.trial.task_id == p.trial.task_id == c.trial.task_id
                and h.trial.seed == p.trial.seed == c.trial.seed
            ):
                raise ValueError("Evolve comparison requires identical task IDs and execution seeds")

    @property
    def within_parent_token_limit(self) -> bool:
        # The paired means have the same denominator. Compare integer totals at the inclusive limit.
        return 100 * self.child.total_tokens <= PARENT_TOKEN_LIMIT_PERCENT * self.parent.total_tokens

    @property
    def screen_passed(self) -> bool:
        return meets_quality_floor(self.child, self.parent) and self.within_parent_token_limit

    @property
    def qualified(self) -> bool:
        return meets_quality_floor(self.child, self.h0) and self.within_parent_token_limit

    def combine(self, other: Comparison) -> Comparison:
        def join(a: Measurement, b: Measurement) -> Measurement:
            if a.candidate != b.candidate:
                raise ValueError("Cannot pool different candidates")
            return Measurement(a.candidate, a.observations + b.observations)

        return Comparison(
            join(self.h0, other.h0), join(self.parent, other.parent), join(self.child, other.child)
        )

    def record(self) -> dict:
        arms = {"h0": self.h0, "parent": self.parent, "child": self.child}
        return {
            "tasks": len(self.child.observations),
            **{name: {**m.record(), "total_quality": m.score} for name, m in arms.items()},
            "pairs": [
                {
                    "task_id": h.trial.task_id,
                    "seed": h.trial.seed,
                    **{
                        name: {"quality": obs.trial.quality, "total_tokens": obs.trial.total_tokens}
                        for name, obs in zip(arms, (h, p, c), strict=True)
                    },
                }
                for h, p, c in zip(
                    self.h0.observations, self.parent.observations, self.child.observations, strict=True
                )
            ],
        }


@dataclass(frozen=True, slots=True)
class EvolveDecision:
    n: Comparison
    m: Comparison | None
    combined: Comparison | None

    @property
    def accepted(self) -> bool:
        return self.combined is not None and self.combined.qualified

    @property
    def reason(self) -> str:
        if self.combined is None:
            return "screen_cost" if meets_quality_floor(self.n.child, self.n.parent) else "screen_quality"
        if not meets_quality_floor(self.combined.child, self.combined.h0):
            return "combined_quality"
        return "accepted" if self.accepted else "combined_cost"

    def record(self) -> dict:
        return {
            "reason": self.reason,
            "accepted": self.accepted,
            "n": self.n.record(),
            "m": self.m.record() if self.m is not None else None,
            "n+m": self.combined.record() if self.combined is not None else None,
        }
