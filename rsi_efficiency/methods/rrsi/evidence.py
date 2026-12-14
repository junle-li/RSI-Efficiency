"""Paired evolve evidence shared by the RRSI roles. Only agent-visible events and public scores enter traces."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Sequence

from rsi_efficiency.common import digest
from rsi_efficiency.core import Observation, Usage
from rsi_efficiency.methods.candidate import Candidate
from rsi_efficiency.methods.reflection_context import page

if TYPE_CHECKING:
    from rsi_efficiency.catalog import TaskRecord
    from rsi_efficiency.search import Measurement


@dataclass
class TaskEvidence:
    seed: int
    quality: float
    tokens: int
    stages: dict[str, Usage]
    finish_reasons: dict[str, int]
    outcome: dict
    deliveries: dict[str, int]
    context_byte_delta: dict[str, int]

    h0_quality: float | None = None
    h0_tokens: int | None = None

    def table_row(self, alias: str) -> str:
        costs = " ".join(f"{s}={v.calls}/{v.input}/{v.output}/{v.total}" for s, v in self.stages.items())
        reference = "" if self.h0_quality is None else f" | H0={self.h0_quality:g}/{self.h0_tokens}"
        return f"{alias} {self.quality:g} {self.tokens} {costs}{reference}"


def summarize(bench: str, observation: Observation) -> TaskEvidence:
    trial = observation.trial
    metrics = trial.metrics
    stages: dict[str, Usage] = {}
    finishes: Counter[str] = Counter()
    for call in metrics["calls"]:
        stage = "answer" if bench == "IFB" and call["stage"] == "generation" else call["stage"]
        key = f"{call.get('role', 'task')}/{stage}"
        usage = Usage(1, call.get("prompt_tokens"), call.get("completion_tokens"), call["total_tokens"])
        stages[key] = stages.get(key, Usage()).combine(usage)
        finishes[str(call.get("finish_reason"))] += 1
    if sum(v.total for v in stages.values()) != trial.total_tokens:
        raise ValueError("Episode and role/stage token receipts disagree")

    public_keys = {
        "IFB": ("strict_all", "instructions"),
        "ALF": ("success",),
        "HQA": ("answer_em", "answer_f1"),
        "TAU": ("reward",),
        "APP": ("success",),
    }
    outcome = {k: metrics[k] for k in (*public_keys[bench], "status") if k in metrics}
    if bench == "ALF" and trial.answer is not None:
        outcome.update({k: trial.answer[k] for k in ("steps", "refinements")})
    if bench == "APP" and "appworld_profile" in metrics:
        outcome.update(
            {
                k: metrics["appworld_profile"][k]
                for k in (
                    "code_executions",
                    "observation_bytes",
                    "documentation_requests",
                    "repeated_documentation_requests",
                )
            }
        )
    delivered, byte_delta = Counter(), Counter()
    for event in observation.trace:
        if event["event"] in ("rrsi_components", "rrsi_alf_context"):
            for name in event["changes"]:
                delivered[f"{event['stage']}.{name}"] += 1
            byte_delta[event["stage"]] += event["added_bytes"]
        elif event["event"] == "skill_directory":
            delivered[f"{event['stage']}.{event['mechanism_id']}.directory"] += 1
    return TaskEvidence(
        trial.seed,
        trial.quality,
        trial.total_tokens,
        stages,
        dict(finishes),
        outcome,
        dict(delivered),
        dict(byte_delta),
    )


def _compact(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]} … [{len(text) - 2 * half} chars omitted] … {text[-half:]}"


@dataclass
class Trace:
    summary: TaskEvidence
    events: tuple[dict, ...]

    @classmethod
    def from_observation(cls, summary: TaskEvidence, observation: Observation):
        calls = iter(
            (i, call)
            for i, call in enumerate(observation.trial.metrics["calls"], 1)
            if call.get("role", "task") == "task"
        )
        events = []
        for event in observation.trace:
            if event["event"] == "model":
                request_id, call = next(calls)
                messages = [
                    {k: m[k] for k in ("role", "content", "name", "tool_calls", "tool_call_id") if k in m}
                    for m in event["messages"]
                ]
                event = {
                    **{k: event[k] for k in ("event", "stage", "tools", "output", "total_tokens",
                                             "parameters", "public_state") if k in event},
                    "messages": messages,
                    "request_id": request_id,
                    "usage": {
                        k: call.get(k)
                        for k in (
                            "stage",
                            "prompt_tokens",
                            "completion_tokens",
                            "total_tokens",
                            "finish_reason",
                        )
                    },
                }
            events.append(event)
        return cls(summary, tuple(events))

    def read(self, start=1, end=None, detail=True, offset=0, limit=60_000) -> str:
        if type(start) is not int or start < 1 or (end is not None and (type(end) is not int or end < start)):
            raise ValueError("Invalid inclusive trace step range")
        return self.header() + "\n" + page("\n".join(self.lines(detail, start, end)), offset, limit)

    def header(self) -> str:
        return json.dumps(asdict(self.summary), ensure_ascii=False, separators=(",", ":"))

    def lines(self, detail: bool, start: int = 1, end: int | None = None):
        last = len(self.events) if end is None else min(end, len(self.events))
        for i in range(max(1, start), last + 1):
            event = self.events[i - 1]
            content = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
            if not detail:
                yield f"[step {i}] {_compact(content, 1600)}"
                continue
            for offset in range(0, len(content), 2500):
                yield f"[step {i}] {content[offset : offset + 2500]}"


@dataclass
class Evidence:
    candidate: Candidate
    quality: float
    tokens: float
    tasks: dict[str, TaskEvidence]
    traces: dict[str, Trace]

    @classmethod
    def collect(
        cls, measurement: Measurement, records: Sequence[TaskRecord], *, traces: bool = False
    ) -> Evidence:
        tasks = {}
        trajectories = {}
        for record, obs in zip(records, measurement.observations, strict=True):
            if record.split != "evolve" or record.task_id != obs.trial.task_id:
                raise ValueError("RRSI evidence requires paired evolve tasks in assignment order")
            alias = "task-" + digest([record.benchmark, record.task_id])[:12]
            if alias in tasks:
                raise ValueError("Duplicate RRSI proposal task alias")
            tasks[alias] = summarize(record.benchmark, obs)
            if traces:
                trajectories[alias] = Trace.from_observation(tasks[alias], obs)
        return cls(measurement.candidate, measurement.quality, measurement.tokens, tasks, trajectories)

    def record(self) -> dict:
        return {
            "candidate": self.candidate.id,
            "quality": self.quality,
            "mean_total_tokens": self.tokens,
            "tasks": len(self.tasks),
        }


def attribution(parent: Evidence, candidate: Evidence, baseline: Evidence, edits: list[dict]):
    if parent.tasks.keys() != candidate.tasks.keys() or baseline.tasks.keys() != parent.tasks.keys():
        raise ValueError("RRSI compared different evolve task sets")
    stages: dict[str, Usage] = {}
    paired = {}
    for alias, current in candidate.tasks.items():
        prior, h0 = parent.tasks[alias], baseline.tasks[alias]
        if current.seed != prior.seed or current.seed != h0.seed:
            raise ValueError("RRSI compared different TASK seeds")
        delta = {}
        for stage in sorted(current.stages.keys() | prior.stages.keys()):
            value = current.stages.get(stage, Usage()).combine(prior.stages.get(stage, Usage()), -1)
            delta[stage] = asdict(value)
            stages[stage] = stages.get(stage, Usage()).combine(value)
        paired[alias] = {
            "delta_quality": current.quality - prior.quality,
            "delta_tokens": current.tokens - prior.tokens,
            "delta_quality_vs_h0": current.quality - h0.quality,
            "delta_tokens_vs_h0": current.tokens - h0.tokens,
            "by_stage": delta,
            "deliveries": current.deliveries,
            "context_byte_delta": current.context_byte_delta,
        }
    predictions = []
    for edit in edits:
        affected = edit["predicted_affected"]
        lever = edit["cost_lever"]
        effects = {}
        for alias in affected:
            deltas = [stage[lever] for stage in paired[alias]["by_stage"].values()]
            effects[alias] = {
                "delta_" + lever: sum(deltas) if None not in deltas else None,
                "delta_total_tokens": paired[alias]["delta_tokens"],
                "delta_quality": paired[alias]["delta_quality"],
            }
        predictions.append(
            {
                "edit": edit["id"],
                "predicted": affected,
                "cost_lever": lever,
                "observed_deltas": effects,
                "saved_tokens": [a for a in affected if paired[a]["delta_tokens"] < 0],
                "lost_quality": [a for a in affected if paired[a]["delta_quality"] < 0],
            }
        )
    regressions = sorted(
        (a for a in paired if paired[a]["delta_quality"] < 0), key=lambda a: (paired[a]["delta_quality"], a)
    )
    feedback = {
        "candidate": candidate.candidate.id,
        "paired_tasks": len(paired),
        "bundle_size": len(edits),
        "predictions": predictions,
        "quality_regressions": regressions[:8],
        "sum_delta_by_stage": {s: asdict(v) for s, v in stages.items()},
    }
    return paired, feedback
