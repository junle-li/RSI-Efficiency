"""Match the native public input used by the protected HarnessMM router."""

from __future__ import annotations

import json
import unicodedata
from functools import cache
from pathlib import Path

from rsi_efficiency.catalog import TAU_DATA, TaskRecord
from rsi_efficiency.common import ROOT, atomic_json, digest, file_hash, read_json
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.harnessmm.controller import Router, features
from rsi_efficiency.methods.harnessmm.vendor.harnessmm.harness import codex_chisel as core


@cache
def source_hashes(domain: str) -> dict[str, str]:
    binding = read_json(ROOT / "sources/bindings.json")["cells"]["HarnessMM/" + domain]
    package = Path(__file__).resolve().parent
    files = [
        ROOT / binding["harness"],
        ROOT / "configs/harnessmm.json",
        *(
            package / name
            for name in (
                "routing.py",
                "controller.py",
                "feedback.py",
                "training.py",
                "tau_boundary.py",
                "search.py",
                "policy.py",
                "hooks.py",
                "runtime.py",
                "authoring.py",
                "app_authoring.py",
                "bridge.mjs",
                "vendor/js/sar_v2.mjs",
                "vendor/js/cot_jev.mjs",
            )
        ),
    ]
    return {**{p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}, "binding": digest(binding)}


@cache
def _tau_policy(domain: str) -> str:
    name = "main_policy.md" if domain == "telecom" else "policy.md"
    return (TAU_DATA / "tau2/domains" / domain / name).read_text(encoding="utf-8")


def public_task(record: TaskRecord, data: dict) -> dict[str, str]:
    text = ""
    if record.benchmark == "APP":
        text = data["instruction"]
    elif record.benchmark == "ALF":
        grammar = read_json((ROOT / record.source).with_name("game.tw-pddl"))["grammar"]
        blocks = grammar.split('"""', 2)
        if len(blocks) == 3:
            rules = json.loads(blocks[1]).get("task", [])
            if len(rules) == 1 and set(rules[0]) == {"rhs"}:
                goal = rules[0]["rhs"]
                if goal.startswith("Your task is to:") and not any(c in goal for c in "#{}"):
                    text = goal
    else:
        # The simulator's goals and scoring state are private. Route TAU from
        # the policy the native agent receives, which is shared by its domain.
        text = _tau_policy(record.stratum)
    public = " ".join(unicodedata.normalize("NFC", text).split()) or core.MISSING_PUBLIC_INPUT
    return {"task_id": record.task_id, "unit_id": record.group_id, "public_prompt": public}


def public_features(record: TaskRecord, data: dict):
    public = public_task(record, data)
    return features(public["public_prompt"], record.stratum if record.benchmark == "TAU" else "")


def route(policy: dict, record: TaskRecord, data: dict) -> tuple[Candidate, dict]:
    if policy.get("schema") == "grouped_episode_tokens":
        if policy["sha256"] != digest({k: v for k, v in policy.items() if k != "sha256"}):
            raise ValueError("Frozen HarnessMM policy checksum mismatch")
        if policy["fit"]["sources"] != source_hashes(record.benchmark):
            raise ValueError("HarnessMM source binding changed after fit")
        public = public_features(record, data)
        enabled = Router(**policy["router"]).route(public)
        decision = {"public_key": public.key, "routed": enabled, "policy": policy["sha256"]}
        return (Candidate("HarnessMM", {"instruction": policy["instruction"]}) if enabled else H0), decision
    legacy = core.FrozenPolicy.from_dict(policy)
    decision = legacy.route(public_task(record, data)["public_prompt"])
    return (
        Candidate("HarnessMM", {"instruction": policy["candidate"]["instruction"]})
        if decision["residual_id"] is not None
        else H0
    ), decision


def for_episode(candidate: Candidate, record: TaskRecord, data: dict, work: Path) -> Candidate:
    chosen, decision = route(candidate.definition["policy"], record, data)
    atomic_json(work / "route.json", decision)
    return chosen
