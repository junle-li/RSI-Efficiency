from dataclasses import dataclass
from math import fsum
from statistics import fmean

from rsi_efficiency.core import Observation, tokens_by_role
from rsi_efficiency.methods.candidate import Candidate


@dataclass(frozen=True)
class Measurement:
    candidate: Candidate
    observations: list[Observation]

    @property
    def score(self) -> float:
        return fsum(row.trial.quality for row in self.observations)

    @property
    def quality(self) -> float:
        return fmean(row.trial.quality for row in self.observations)

    @property
    def tokens(self) -> float:
        return fmean(row.trial.total_tokens for row in self.observations)

    @property
    def total_tokens(self) -> int:
        return sum(row.trial.total_tokens for row in self.observations)

    def record(self, *, roles: bool = False) -> dict:
        summary = {
            "candidate": self.candidate.id,
            "tasks": len(self.observations),
            "quality": self.quality,
            "mean_total_tokens": self.tokens,
        }
        if roles:
            breakdown = [tokens_by_role(r.trial) for r in self.observations]
            summary["mean_tokens_by_role"] = {
                role: fmean(row[role] for row in breakdown) for role in breakdown[0]
            }
        return summary
