from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Action:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Evaluation:
    quality: float
    metrics: dict[str, Any]
    evaluator: str


@dataclass(frozen=True)
class Trial:
    task_id: str
    seed: int
    quality: float
    total_tokens: int
    answer: Any
    metrics: dict[str, Any]


@dataclass(frozen=True)
class Observation:
    trial: Trial
    trace: tuple[dict, ...]


def tokens_by_role(trial: Trial) -> dict[str, int]:
    if "tokens_by_role" in trial.metrics:  # Audited H0 imports predate per-call receipts.
        totals = trial.metrics["tokens_by_role"]
    else:
        totals = {}
        for call in trial.metrics["calls"]:
            role = call["role"]
            totals[role] = totals.get(role, 0) + call["total_tokens"]
    if sum(totals.values()) != trial.total_tokens:
        raise ValueError(f"Role receipts differ from episode total for {trial.task_id}")
    return {role: totals.get(role, 0) for role in ("task", "environment", "evaluator")}


@dataclass(frozen=True)
class Usage:
    calls: int = 0
    input: int | None = 0
    output: int | None = 0
    total: int = 0

    def combine(self, other: Usage, sign: int = 1) -> Usage:
        def combine_count(a, b):
            return None if a is None or b is None else a + sign * b

        return Usage(
            self.calls + sign * other.calls,
            combine_count(self.input, other.input),
            combine_count(self.output, other.output),
            self.total + sign * other.total,
        )
