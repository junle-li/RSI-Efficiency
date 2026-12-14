"""Fixed-control evidence from the current proposal tasks."""

from collections.abc import Sequence
from typing import NotRequired, TypedDict

from rsi_efficiency.catalog import TaskRecord, payload
from rsi_efficiency.core import Observation
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.episode_pairs import arm, paired
from rsi_efficiency.methods.harnessmm.routing import public_task
from rsi_efficiency.methods.harnessmm.training import Population

Accounting = dict[str, float | int | dict[str, int]]


class PublicTurn(TypedDict):
    stage: str
    reply: NotRequired[str]
    reply_characters: NotRequired[int]
    tools: NotRequired[list[str]]


class TaskEvidence(TypedDict):
    task_id: str
    public_key: str
    supported: bool
    public_prompt: str


class EvidenceRow(TypedDict):
    task: TaskEvidence
    h0: Accounting
    authorship_only: Accounting
    enabled: Accounting
    raw_episode_deltas: dict[str, int]
    eligible_policy_delta: dict[str, float | int]
    replacement_evidence: dict[str, int | None]
    visible_native_turns: list[PublicTurn]
    parent: NotRequired[Accounting]
    parent_branch: NotRequired[str]


class FitFeedback(TypedDict):
    tasks: int
    eligible_tasks: int
    oof_routed: int
    oof_mean_token_delta: float
    oof_mean_quality_delta: float
    oof_score_delta: float
    eligible_router: bool


class TrainFeedback(TypedDict):
    control_candidate: NotRequired[str]
    parent: str
    train_evidence: list[EvidenceRow]
    train_fit: NotRequired[FitFeedback]
    instruction: NotRequired[str]
    format_error: NotRequired[str]
    train_status: NotRequired[str]


COUNTERS = (
    "author_calls",
    "author_by_stage",
    "author_turn_tokens",
    "author_tokens_by_stage",
    "empty_banks",
    "nonempty_banks",
    "bad_banks",
    "invalid_roots",
    "guard_rejections",
    "native_slow",
    "native_by_stage",
    "fallback_reasons",
    "substitutions",
    "certificates",
    "receipt_kinds",
    "alf_window",
    "native_reissued_roots",
)


def public_excerpt(obs: Observation, domain: str) -> list[PublicTurn]:
    stage = {"APP": "code", "TAU": "agent_response", "ALF": "in_plan"}[domain]
    turns: list[PublicTurn] = []
    for e in obs.trace:
        if e["event"] != "model" or e["stage"] != stage:
            continue
        output = e["output"]
        turn: PublicTurn = {"stage": stage}
        if domain == "TAU":
            # Only the agent's public reply and tool names. Simulator prompts, raw IDs,
            # grading traces and even native tool arguments never enter the proposer.
            turn["reply_characters"] = len(output.get("content") or "")
            turn["tools"] = [c["function"]["name"] for c in output.get("tool_calls") or []]
        else:
            turn["reply"] = (output.get("content") or "")[:210]
        turns.append(turn)
    return turns[-2:]


def _accounting(row: Observation) -> Accounting:
    counters = row.trial.metrics.get("harnessmm", {})
    return {**arm(row), **{k: counters[k] for k in COUNTERS if k in counters}}


def evidence_rows(
    tasks: Sequence[TaskRecord],
    baseline: Measurement,
    author: Measurement,
    enabled: Measurement,
    population: Population,
) -> list[EvidenceRow]:
    rows: list[EvidenceRow] = []
    for task, (a, b), (_, c) in zip(tasks, paired(baseline, author), paired(baseline, enabled), strict=True):
        alias = population.aliases[task.task_id]
        if a.trial.task_id != task.task_id:
            raise ValueError("Misaligned TRAIN panel")
        key = population.features[task.task_id].key
        supported = key in population.support

        rows.append(
            {
                "task": {
                    "task_id": alias,
                    "public_key": key,
                    "supported": supported,
                    "public_prompt": public_task(task, payload(task))["public_prompt"][:450],
                },
                "h0": arm(a),
                "authorship_only": _accounting(b),
                "enabled": _accounting(c),
                "raw_episode_deltas": {
                    "author_minus_h0": b.trial.total_tokens - a.trial.total_tokens,
                    "enabled_minus_author": c.trial.total_tokens - b.trial.total_tokens,
                    "enabled_minus_h0": c.trial.total_tokens - a.trial.total_tokens,
                },
                "eligible_policy_delta": {
                    "quality": c.trial.quality - a.trial.quality if supported else 0,
                    "tokens": c.trial.total_tokens - a.trial.total_tokens if supported else 0,
                },
                "replacement_evidence": {
                    "receipt_confirmed_callbacks": c.trial.metrics.get("harnessmm", {}).get(
                        "certificates", 0
                    ),
                    "counterfactual_tokens": None,
                },
                "visible_native_turns": public_excerpt(a, task.benchmark),
            }
        )
    return rows
