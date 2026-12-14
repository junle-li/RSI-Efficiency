"""Stable TRAIN citations and grouped fitting populations for callback search."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rsi_efficiency.catalog import TaskRecord, payload
from rsi_efficiency.common import digest
from rsi_efficiency.methods.harnessmm.controller import PublicFeatures, supported_keys
from rsi_efficiency.methods.harnessmm.routing import public_features


@dataclass(frozen=True, slots=True)
class Population:
    records: tuple[TaskRecord, ...]
    features: dict[str, PublicFeatures]
    aliases: dict[str, str]
    support: tuple[str, ...]

    @classmethod
    def build(cls, records: Sequence[TaskRecord], seed: int) -> Population:
        ordered = tuple(sorted(records, key=lambda r: digest([seed, r.benchmark, r.task_id])))
        if any(r.split != "evolve" for r in ordered):
            raise ValueError("HarnessMM training requires evolve records")
        features = {r.task_id: public_features(r, payload(r)) for r in ordered}
        aliases = {r.task_id: f"T{i:04d}" for i, r in enumerate(ordered, 1)}
        support = supported_keys((r.group_id, features[r.task_id].key) for r in ordered)
        return cls(ordered, features, aliases, support)

    def excluding(self, extra: Sequence[TaskRecord]) -> Population:
        excluded = {r.task_id for r in extra}
        records = tuple(r for r in self.records if r.task_id not in excluded)
        support = supported_keys((r.group_id, self.features[r.task_id].key) for r in records)
        return Population(records, self.features, self.aliases, support)

    def manifest(self) -> list[dict]:
        return [
            {
                "alias": self.aliases[r.task_id],
                "task_id": r.task_id,
                "group": r.group_id,
                "key": self.features[r.task_id].key,
                "supported": self.features[r.task_id].key in self.support,
            }
            for r in self.records
        ]
