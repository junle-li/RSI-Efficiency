"""Closed RSI edit space: official graph bounds and authorship focus only.

Free procedural instructions can rewrite a native agent's plan. They are not an
admissible candidate for this adapter, even if an upstream optimizer accepts one.
"""

import json

from rsi_efficiency.evolution import EVOLVE_GATE_GUIDANCE, SCORE_ALLOWANCE

FOCI = {
    "already_decided_followups": "Express only useful future decisions already made by this actor turn.",
    "independent_known_reads": "Prefer already decided independent native reads with fully known literal parameters.",
    "minimal_bank": "Prefer a small bank; abstain when a future decision needs any new interpretation.",
}
STAGES = {
    "ALF": ("initial_plan", "feedback_repair"),
    "TAU": ("user_turn", "tool_receipt"),
    "APP": ("initial_action", "after_execution"),
}
DEFAULT = {
    "schema": "hmm-authorship-policy/v2",
    "maximum_candidates": 16,
    "maximum_fast_steps": 8,
    "focus": "already_decided_followups",
    "authoring_detail": "compact",
    "topology": "chain",
    "author_stages": sorted(stage for stages in STAGES.values() for stage in stages),
}


def parse_policy(instruction):
    if not instruction:
        return dict(DEFAULT)
    value = json.loads(instruction)
    if isinstance(value, dict) and "author_stages" not in value:
        value["author_stages"] = DEFAULT["author_stages"]
    if (
        not isinstance(value, dict)
        or set(value) != set(DEFAULT)
        or value["schema"] != DEFAULT["schema"]
        or not isinstance(value["focus"], str)
        or value["focus"] not in FOCI
        or value["authoring_detail"] not in ("compact", "explicit")
        or value["topology"] not in ("chain", "exclusive_branches")
        or type(value["maximum_candidates"]) is not int
        or not 1 <= value["maximum_candidates"] <= 16
        or type(value["maximum_fast_steps"]) is not int
        or not 1 <= value["maximum_fast_steps"] <= 8
        or not isinstance(value["author_stages"], list)
        or not all(isinstance(s, str) and s in DEFAULT["author_stages"] for s in value["author_stages"])
        or len(set(value["author_stages"])) != len(value["author_stages"])
    ):
        raise ValueError("Candidate is outside the closed EDG authorship edit space")
    return {**value, "author_stages": sorted(value["author_stages"])}


def render_policy(policy):
    return (
        FOCI[policy["focus"]]
        + " Author at most "
        + str(policy["maximum_candidates"])
        + " candidate nodes; allow at most "
        + str(policy["maximum_fast_steps"])
        + " consecutive native callback substitutions. This policy does not change "
        "the native plan, tools, permissions, required user turns or guards. "
        + "Authoring detail: "
        + policy["authoring_detail"]
        + ". Preferred topology: "
        + policy["topology"]
        + "."
    )


OPTIMIZER_OBJECTIVE = (
    "Edit the current accepted instruction using public TRAIN executions to propose one closed EDG authorship policy. "
    "Rank feasible policies by lowest mean RAW whole-episode inference tokens. Pay the complete author turn. Improver tokens are separate. "
    "Keep native permissions, tool parameters, observations, guards, confirmations and scoring. "
    "Minimize whole-population raw episode tokens subject to the paired quality floor. "
    f"Fit the router on grouped out-of-fold predictions with at most {SCORE_ALLOWANCE} total score points "
    "lost against paired H0 across all folds. A feasible fit must save tokens against H0 on that population. "
    f"Apply the evolve gates to the frozen policy. {EVOLVE_GATE_GUIDANCE} "
    "Unsupported or unrouted tasks contribute H0 to the full denominator. A receipt certifies a skipped "
    "callback only. Episode deltas include stochastic trajectory changes. Compare H0, authorship_only and "
    "enabled. Use earlier TRAIN evidence to narrow the paid stages or bank size when justified. Choose author_stages "
    "only from this benchmark's eligible stages. An empty list uses the native slow path everywhere. "
    "Return a JSON object with "
    "instruction (a JSON-encoded policy STRING) and supporting_task_ids (at least two distinct "
    "visible TRAIN aliases). The policy has schema hmm-authorship-policy/v2; maximum_candidates "
    "integer 1..16; maximum_fast_steps integer 1..8; focus already_decided_followups, "
    "independent_known_reads or minimal_bank; authoring_detail compact or explicit; "
    "topology chain or exclusive_branches. Return an empty instruction and empty support "
    "when there is no supported edit. Omit Markdown."
)
