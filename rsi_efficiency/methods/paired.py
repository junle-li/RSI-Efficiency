"""Proposal-task evidence for the two learned text methods."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import cache
from statistics import fmean, median
from typing import TYPE_CHECKING

from rsi_efficiency.catalog import TaskRecord, records, verify_source
from rsi_efficiency.common import ROOT, read_json
from rsi_efficiency.core import Observation, Trial, Usage, tokens_by_role
from rsi_efficiency.evolution import EvolveDecision
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.prompt_policy import CONTRACT

if TYPE_CHECKING:
    from rsi_efficiency.search import Search


def _short(value: object, size: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if len(text) <= size:
        return text
    half = size // 2
    return text[:half] + " … " + text[-half:]


@cache
def _evolve_public_goal(domain: str, task_id: str) -> str:
    """Read the native public input only for a task bound to this evolve split."""
    record = next((r for r in records(domain, "evolve") if r.task_id == task_id), None)
    if record is None:
        return ""
    path = ROOT / record.source
    verify_source(path, record.source_sha256)
    if domain == "APP":
        return read_json(path)["instruction"]

    import pyarrow.parquet as pq

    key, field = {"IFB": ("key", "prompt"), "HQA": ("id", "question")}[domain]
    (prompt,) = pq.read_table(path, columns=[field], filters=[(key, "=", task_id)])[field].to_pylist()
    return prompt


def public_goal(domain: str, models: list[dict], task_id: str | None = None) -> str:
    for event in models:
        users = [m["content"] for m in event["messages"] if m["role"] == "user"]
        if users:
            visible = users[-1]
            if domain == "HQA" and "[Chat interface contract]" in visible:
                data = json.loads(visible.rsplit("\n", 1)[-1])
                visible = data["current_question"]
            elif domain == "ALF":
                goals = re.findall(r"(?im)^# (?:your task is to:|task:) (.+)$", visible)
                visible = goals[-1] if goals else visible[-800:]
            elif domain == "APP":
                visible = visible.partition("Task: ")[2] or visible
            return visible
    if domain in {"IFB", "HQA", "APP"} and task_id is not None:
        return _evolve_public_goal(domain, task_id)
    return ""


def confirmed_task_calls(trial: Trial) -> dict[int, dict]:
    # The worker numbers requests across all roles. A legacy settled call may lack a status.
    return {
        i: call
        for i, call in enumerate(trial.metrics.get("calls", ()), 1)
        if call["role"] == "task"
        and call.get("status", "completed") == "completed"
        and isinstance(call.get("total_tokens"), int)
    }


def _delivery_evidence(observation: Observation, models: list[dict]) -> dict:
    calls = confirmed_task_calls(observation.trial)
    outputs = {e["request_id"]: e for e in models if "request_id" in e}
    if len(calls) == len(models):
        # An unnumbered legacy output is usable only with an unambiguous full sequence.
        if all(
            e.get("request_id", i) == i and e["stage"] == calls[i]["stage"]
            for i, e in zip(calls, models, strict=True)
        ):
            outputs = dict(zip(calls, models, strict=True))
    delivered = {}
    for event in observation.trace:
        if event["event"] == "strategy_injection":
            i = event["request_id"]
            if i in calls and event.get("stage", calls[i]["stage"]) == calls[i]["stage"]:
                delivered[i] = event
    injections, citations, missing = Counter(), Counter(), Counter()
    for i, event in delivered.items():
        ids = set(event["bullet_ids"])
        injections.update(ids)
        model = outputs.get(i)
        output = model.get("output") if model and model["stage"] == calls[i]["stage"] else None
        if (
            output is None
            or isinstance(output, dict)
            and output.get("content") is None
            and not output.get("tool_calls")
        ):
            missing.update(ids)
            continue
        text = json.dumps(output, ensure_ascii=False)
        citations.update(bid for bid in ids if "[" + bid + "]" in text)
    return {
        "injected_ids": sorted(injections),
        "explicit_citations": sorted(citations),
        "injected_requests": dict(injections),
        "citing_requests": {**citations, **dict.fromkeys(missing)},
        "citation_gaps": {
            bid: {"unobserved_outputs": n, "observed_citations": citations[bid]} for bid, n in missing.items()
        },
        "injections": len(delivered),
        "added_utf8_bytes": sum(e["added_bytes"] for e in delivered.values()),
    }


@dataclass(frozen=True, slots=True)
class Episode:
    task_id: str
    seed: int
    quality: float
    tokens: int
    evidence: dict

    @classmethod
    def collect(cls, domain: str, observation: Observation) -> Episode:
        trial = observation.trial
        metrics = trial.metrics
        stages: dict[str, Usage] = {}
        reasons = Counter()
        for c in metrics.get("calls", ()):
            key = c["role"] + "/" + c["stage"]
            usage = Usage(1, c.get("prompt_tokens"), c.get("completion_tokens"), c["total_tokens"])
            stages[key] = stages.get(key, Usage()).combine(usage)
            reasons[str(c.get("finish_reason", "unknown"))] += 1
        diagnostics = {k: metrics[k] for k in ("instructions", "answer_em", "answer_f1") if k in metrics}
        if domain == "HQA":
            diagnostics["retrievals"] = 0
        if domain == "APP" and "appworld_profile" in metrics:
            diagnostics.update(
                {
                    k: metrics["appworld_profile"][k]
                    for k in (
                        "code_executions",
                        "observation_bytes",
                        "documentation_requests",
                        "repeated_documentation_requests",
                    ) if k in metrics["appworld_profile"]
                }
            )
        if domain == "ALF" and isinstance(trial.answer, dict):
            diagnostics.update({k: trial.answer[k] for k in ("steps", "refinements") if k in trial.answer})
        models = [e for e in observation.trace if e["event"] == "model"
                  and (domain != "TAU" or e["stage"] == "agent_response")]
        expensive = max(models, key=lambda e: e["total_tokens"], default=None)
        excerpts = [
            {"stage": e["stage"], "output": _short(e.get("output"), 400), "tokens": e["total_tokens"]}
            for e in models
            if e is expensive or e is models[-1]
        ]
        observations = [
            e
            for e in observation.trace
            if e["event"] in ("environment_action", "appworld_execution", "retrieval")
        ]
        last = observations[-1] if observations else {}
        if last.get("event") == "retrieval":
            diagnostics["last_query"] = _short(last["query"], 240)
            diagnostics["retrievals"] = len(observations)
        elif "observation" in last:
            diagnostics["last_observation"] = _short(last["observation"], 300)
        evidence = {
            "goal": _short(public_goal(domain, models, trial.task_id), 800),
            "contract": CONTRACT[domain],
            "outcome": diagnostics,
            "quality": trial.quality,
            "tokens": trial.total_tokens,
            "roles": tokens_by_role(trial) if "calls" in metrics or "tokens_by_role" in metrics else None,
            "stages": {s: asdict(v) for s, v in stages.items()},
            "finish_reasons": dict(reasons),
            "observed_outputs": excerpts,
            **_delivery_evidence(observation, models),
            "status": metrics.get("status"),
        }
        return cls(
            trial.task_id,
            trial.seed,
            trial.quality,
            trial.total_tokens,
            evidence,
        )


COST_GUIDANCE = {
    "IFB": "Inspect generated tokens and the actual constraints. Target excess output only where the "
    "request permits it. Do not add a general checking routine to every answer.",
    "ALF": "Compare initial plan and feedback-repair calls separately. Look for avoidable repairs or "
    "redundant generated code while preserving valid actions, ordering and recovery.",
    "HQA": "Inspect retrieval count and cumulative input tokens. Avoid repeating a query or retrieving "
    "after the necessary evidence is visible. Use the native stop sentence: The answer is <answer>.",
    "TAU": "Compare agent, simulator and evaluator usage. Target redundant exchanges or repeated tool "
    "queries while preserving authentication, confirmations and policy-required checks.",
    "APP": "Inspect code executions, repeated documentation requests and observation bytes, especially "
    "on the most expensive failure. Look for a way to change approach after repeated identical results "
    "without abandoning the user's task or declaring success prematurely.",
}


def _usage(row: Episode) -> Usage:
    total = Usage()
    for stage in row.evidence["stages"].values():
        total = total.combine(Usage(**stage))
    return total


def panel_summary(baseline: Sequence[Episode], parent: Sequence[Episode], child: Sequence[Episode]) -> dict:
    deltas = [c.tokens - p.tokens for p, c in zip(parent, child, strict=True)]
    return {
        "tasks": len(child),
        "quality": {
            k: fmean(r.quality for r in rows)
            for k, rows in (("h0", baseline), ("parent", parent), ("child", child))
        },
        "mean_tokens": {
            k: fmean(r.tokens for r in rows)
            for k, rows in (("h0", baseline), ("parent", parent), ("child", child))
        },
        "cheaper_tasks_vs_parent": sum(d < 0 for d in deltas),
        "median_delta_tokens_vs_parent": median(deltas),
        "largest_delta_tokens_vs_parent": max(deltas),
    }


def author_trial(
    parent: Candidate, child: Candidate, baseline: list[Episode], before: list[Episode], after: list[Episode]
) -> dict:
    """Compact, same-task author evidence, including the most costly and lowest-quality changes."""
    comparisons = [
        (c.quality - p.quality, c.tokens - p.tokens, i)
        for i, (p, c) in enumerate(zip(before, after, strict=True))
    ]
    worst_quality = min(comparisons, key=lambda x: (x[0], -x[1]))[2]
    worst_cost = max(comparisons, key=lambda x: x[1])[2]
    best_cost = min(comparisons, key=lambda x: x[1])[2]
    examples = []
    for i in dict.fromkeys((worst_quality, worst_cost, best_cost)):
        p, c = before[i], after[i]
        examples.append(
            {
                "task": c.task_id,
                "quality_vs_parent": c.quality - p.quality,
                "cost_vs_parent": asdict(_usage(c).combine(_usage(p), sign=-1)),
                "parent_outcome": p.evidence["outcome"],
                "child_outcome": c.evidence["outcome"],
                "child_output": _short(c.evidence["observed_outputs"], 400),
            }
        )
    return {
        "parent": parent.id,
        "child": child.id,
        "child_edit": child.definition,
        "paired_author_results": panel_summary(baseline, before, after),
        "examples": examples,
    }


def paired_feedback(current: Episode, baseline: Episode) -> dict:
    if (current.task_id, current.seed) != (baseline.task_id, baseline.seed):
        raise ValueError("Evolve task or seed differs across a pair")
    return {
        "task_id": current.task_id,
        **current.evidence,
        "h0_quality": baseline.quality,
        "h0_tokens": baseline.tokens,
        "delta_quality": current.quality - baseline.quality,
        "delta_tokens": current.tokens - baseline.tokens,
        "h0_stages": baseline.evidence["stages"],
        "h0_outcome": baseline.evidence["outcome"],
        "cost_vs_h0": asdict(_usage(current).combine(_usage(baseline), sign=-1)),
    }


@dataclass(frozen=True, slots=True)
class ProposalEvidence:
    """Only the n current proposal tasks cross the reflection boundary."""

    parent: Measurement
    baseline: Measurement
    h0: list[Episode]
    before: list[Episode]

    @classmethod
    def load(cls, search: Search, parent: Candidate, tasks: Sequence[TaskRecord]) -> ProposalEvidence:
        domain = search.cell.benchmark
        baseline = search.evolve(H0, tasks)
        current = baseline if parent == H0 else search.evolve(parent, tasks)
        h0 = [Episode.collect(domain, r) for r in baseline.observations]
        before = h0 if current is baseline else [Episode.collect(domain, r) for r in current.observations]
        return cls(current, baseline, h0, before)

    def summaries(self) -> list[dict]:
        return [paired_feedback(p, h) for p, h in zip(self.before, self.h0, strict=True)]

    def outcome(self, domain: str, decision: EvolveDecision) -> dict:
        candidate = decision.n.child
        after = [Episode.collect(domain, r) for r in candidate.observations]
        trial = author_trial(self.parent.candidate, candidate.candidate, self.h0, self.before, after)
        trial["result"] = decision.reason
        for label, panel in (("m", decision.m), ("n+m", decision.combined)):
            trial[label] = (
                None
                if panel is None
                else {
                    "tasks": len(panel.child.observations),
                    "official_total": {"child": panel.child.score, "h0": panel.h0.score},
                    "mean_tokens": {"child": panel.child.tokens, "parent": panel.parent.tokens},
                }
            )
        return trial

    def inspect(self, prompt: str, improve: Callable[[str], str]) -> str:
        # Several AppWorld trajectories exceed a single reflection context even on their own.
        # The index exposes every character while keeping repeated tool history out of the initial prompt.
        traces = {
            r.trial.task_id: json.dumps(
                {"calls": r.trial.metrics["calls"], "events": r.trace},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for r in self.parent.observations
        }
        if sum(map(len, traces.values())) <= 60_000:
            return improve(
                prompt + "\nFull parent trajectories:\n" + "\n".join(f"{k}: {v}" for k, v in traces.items())
            )
        page_size = 24_000
        index = {k: (len(v) + page_size - 1) // page_size for k, v in traces.items()}
        request = (
            "\nFull parent trajectories are available in numbered pages. Reply with "
            '{"read_trace":{"task_id":"...","page":1},"notes":"carry-forward observations"} '
            "to inspect a page, or give your final response. Page counts: " + json.dumps(index)
        )
        viewed: set[tuple[str, int]] = set()
        excerpt = ""
        while True:
            answer = improve(prompt + request + excerpt)
            if not answer.lstrip().startswith("{"):
                return answer
            try:
                value = json.loads(answer)
            except json.JSONDecodeError:
                return answer
            if not isinstance(value, dict) or "read_trace" not in value:
                return answer
            page = value["read_trace"]
            if not isinstance(page, dict):
                raise InvalidTraceRequest("read_trace must specify a task_id and page")
            task_id, number = page.get("task_id"), page.get("page")
            if not isinstance(task_id, str) or task_id not in traces or type(number) is not int:
                raise InvalidTraceRequest("Unknown proposal task or invalid page number")
            if not 1 <= number <= index[task_id] or (task_id, number) in viewed:
                raise InvalidTraceRequest("Invalid or repeated trajectory page")
            viewed.add((task_id, number))
            start = (number - 1) * page_size
            excerpt = (
                f"\nYour notes: {value.get('notes', '')}\n{task_id} page {number}:\n"
                + traces[task_id][start : start + page_size]
            )


class InvalidTraceRequest(ValueError):
    """Invalid external request to inspect the current proposal evidence."""
