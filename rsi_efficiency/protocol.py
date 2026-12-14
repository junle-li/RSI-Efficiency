from __future__ import annotations

import tomllib
from dataclasses import dataclass
from typing import Literal

from rsi_efficiency.common import ROOT

Benchmark = Literal["IFB", "ALF", "HQA", "TAU", "APP"]
Method = Literal["H0", "Caveman", "GEPA-P", "ACE", "RRSI", "AFlow", "HarnessMM"]
Split = Literal["evolve", "selection", "test"]
EvaluationSplit = Split
Role = Literal["task", "environment", "evaluator", "improver"]
STATIC_METHODS = ("H0", "Caveman")


@dataclass(frozen=True)
class SeedPair:
    search: int
    test: int


@dataclass(frozen=True)
class SearchLimits:
    unique_proposals: int
    no_improvement_rounds: int = 6


@dataclass(frozen=True, slots=True)
class EvolveSampling:
    proposal_tasks: int
    expansion_tasks: dict[Benchmark, int]


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    quality: str
    harness: str
    decode_tokens: int
    temperature: float
    episode_seconds: int
    workers: int


@dataclass(frozen=True)
class Cell:
    method: Method
    benchmark: Benchmark

    @property
    def static(self) -> bool:
        return self.method in STATIC_METHODS


@dataclass(frozen=True)
class Protocol:
    protocol: str
    task_model: str
    task_reasoning_effort: str
    task_thinking_slots: list[str]
    improver_model: str
    improver_efforts: dict[Method, str]
    improver_max_output_tokens: dict[Method, int]
    seeds: dict[str, SeedPair]
    budget: SearchLimits
    evolve: EvolveSampling
    methods: dict[Method, tuple[Benchmark, ...]]
    benchmarks: dict[Benchmark, BenchmarkConfig]

    reflection_context_window: int = 850_000

    def cells(self) -> list[Cell]:
        return [Cell(method, benchmark) for method, domains in self.methods.items() for benchmark in domains]


def load_protocol() -> Protocol:
    with (ROOT / "configs/experiment.toml").open("rb") as stream:
        raw = tomllib.load(stream)
    raw["seeds"] = {key: SeedPair(**pair) for key, pair in raw["seeds"].items()}
    raw["budget"] = SearchLimits(**raw["budget"])
    raw["evolve"] = EvolveSampling(**raw["evolve"])
    raw["methods"] = {key: tuple(domains) for key, domains in raw["methods"].items()}
    raw["benchmarks"] = {key: BenchmarkConfig(**config) for key, config in raw["benchmarks"].items()}
    return Protocol(**raw)
