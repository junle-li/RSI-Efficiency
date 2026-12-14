from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from rsi_efficiency.common import ROOT, digest
from rsi_efficiency.protocol import Method

CAVEMAN_SOURCE = ROOT / "external/methods/caveman/skills/caveman/SKILL.md"


@dataclass(frozen=True)
class Candidate:
    method: Method
    definition: dict

    @property
    def id(self) -> str:
        if self.method == "AFlow":
            return digest([self.method, self.definition["domain"], self.definition["semantic"]])
        return digest([self.method, self.definition])


H0 = Candidate("H0", {})


@cache
def caveman() -> Candidate:
    _, body = CAVEMAN_SOURCE.read_text(encoding="utf-8").split("\n---\n", 1)
    return Candidate("Caveman", {"instruction": body.strip()})
