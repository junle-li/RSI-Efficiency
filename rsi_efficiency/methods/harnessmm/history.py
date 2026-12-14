"""Publish only TRAIN evidence. Fit populations stay local; same-task lookups use the current panel."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from rsi_efficiency.common import digest, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.episode_pairs import arm
from rsi_efficiency.recovery import bind


def accounting(row):
    if row is None:
        return None
    return {
        k: row[k]
        for k in ("quality", "total_tokens", "prompt_tokens", "completion_tokens", "calls")
        if row.get(k) is not None
    }


def train_context(search, population):
    return {
        "benchmark": search.cell.benchmark,
        "execution_seed": search.seeds.test,
        "measurement": search.measurement_binding(),
        "aliases_sha256": digest(population.aliases),
    }


def archived_accounting(search, identifier, task, recorded):
    """Enrich a published TRAIN arm only. Never evaluate a missing result or query an arbitrary task."""
    if recorded is None or {"prompt_tokens", "completion_tokens", "calls"} <= recorded.keys():
        return recorded
    path = search.evolve_paths.get((identifier, task))
    if path is None and identifier == H0.id:
        path = search.archive_paths.get(task)
    if path is None or not (path / "result.json").is_file():
        return recorded
    trial = Trial(**read_json(path / "result.json"))
    if (trial.task_id, trial.seed) != (task, search.seeds.test):
        raise ValueError("Stored episode differs from TRAIN task or execution seed")
    actual = accounting(arm(Observation(trial, ())))
    if any(actual[k] != recorded[k] for k in recorded.keys() & actual.keys()):
        raise ValueError("Stored episode differs from published TRAIN outcome")
    return {**recorded, **actual}


def release(folder, population, task_aliases, feedback, context, number, *, legacy_search=None):
    """Project fit.json and just the n portion of the frozen execution ledger into the TRAIN catalogue."""
    policy = feedback.get("instruction")
    fit = read_json(folder / "fit.json") if (folder / "fit.json").is_file() else {}
    frozen = read_json(folder / "frozen-policy.json") if (folder / "frozen-policy.json").is_file() else None
    parent_rows = {
        r["task"]["task_id"]: {"outcome": accounting(r["parent"]), "branch": r.get("parent_branch")}
        for r in feedback["train_evidence"]
        if "parent" in r
    }
    result = {
        "context": context,
        "round": number,
        "parent": feedback["parent"],
        "parent_rows": parent_rows,
        "control": feedback.get("control_candidate"),
        "controls": {
            r["task"]["task_id"]: {"h0": accounting(r["h0"]), "enabled": accounting(r["enabled"])}
            for r in feedback["train_evidence"]
        },
        "entry": None,
    }
    if "train_fit" not in feedback:
        return result
    head = {
        "round": number,
        "candidate": Candidate("HarnessMM", {"instruction": policy}).id,
        "instruction": policy,
        "parent": feedback["parent"],
        "train_status": feedback["train_status"],
        "fit": feedback["train_fit"],
        "frozen_policy": Candidate("HarnessMM", {"policy": frozen}).id if frozen else None,
    }
    pairs = {}
    for pair in fit.get("pairs", ()):
        key = population.aliases[pair["task_id"]]
        if (
            pair.get("alias", key) != key
            or pair.get("seed", context["execution_seed"]) != context["execution_seed"]
        ):
            raise ValueError("TRAIN fit row differs from bound task or execution seed")
        if key in pairs:
            raise ValueError("Duplicate TRAIN fit row")
        ran = pair.get("enabled_executed")
        if ran is None and "supported" in pair:
            # Prior fits measured the enabled arm exactly on supported keys with a nonempty stage set.
            ran = bool(pair["supported"] and json.loads(policy)["author_stages"])
        baseline, active = accounting(pair.get("h0")), accounting(pair.get("eligible_arm"))
        if legacy_search is not None:
            baseline = archived_accounting(legacy_search, H0.id, pair["task_id"], baseline)
            if ran:
                active = archived_accounting(legacy_search, head["candidate"], pair["task_id"], active)
        routed = pair.get("oof_enabled")
        pairs[key] = {
            "h0": baseline,
            "enabled_execution": active if ran else None,
            "fit_branch": {True: "enabled", False: "protocol_h0", None: None}[ran],
            "oof_prediction": {
                "branch": "enabled" if routed else "protocol_h0",
                "outcome": active if routed else baseline,
            }
            if routed is not None
            else None,
        }
    frozen_rows = {}
    if (folder / "promotion.json").is_file():
        promotion = read_json(folder / "promotion.json")
        if promotion["policy"] != head["frozen_policy"]:
            raise ValueError("Frozen TRAIN results refer to another policy")
        for p in promotion["pairs"]:
            if p["task_id"] in task_aliases:
                if p["seed"] != context["execution_seed"]:
                    raise ValueError("Frozen TRAIN result execution seed differs")
                frozen_rows[task_aliases[p["task_id"]]] = {
                    "branch": "enabled" if p["routed"] else "protocol_h0",
                    "outcome": accounting(p["candidate"]),
                }
    result["entry"] = {
        "summary": head,
        "fit_rows": pairs,
        "frozen_rows": frozen_rows,
        "panel": feedback["train_evidence"],
    }
    return result


@dataclass
class TrainHistory:
    context: dict
    entries: dict = field(default_factory=dict)
    frozen: dict = field(default_factory=dict)
    releases: dict = field(default_factory=dict)
    baseline: dict = field(default_factory=dict)
    controls: dict = field(default_factory=dict)

    def add(self, record):
        if record["context"] != self.context:
            raise ValueError("Incompatible TRAIN benchmark, seed or measurement binding")
        number = str(record["round"])
        signature = digest(record)
        if number in self.releases:
            if self.releases[number] != signature:
                raise ValueError("Conflicting TRAIN release")
            return
        self.releases[number] = signature
        for key, row in record["controls"].items():
            self.baseline[key] = row["h0"]
            if record["control"]:
                self.controls.setdefault(record["control"], {})[key] = row["enabled"]
        if record["parent"] != H0.id:
            self.frozen.setdefault(record["parent"], {}).update(record["parent_rows"])
        entry = record["entry"]
        if entry:
            head = entry["summary"]
            if head["candidate"] in self.entries:
                raise ValueError("Duplicate unique instruction in TRAIN catalogue")
            self.entries[head["candidate"]] = entry
            if head["frozen_policy"]:
                self.frozen.setdefault(head["frozen_policy"], {}).update(entry["frozen_rows"])

    def same_task(self, key):
        rows = []
        for identifier, entry in self.entries.items():
            fit = entry["fit_rows"].get(key, {})
            frozen = self.frozen.get(entry["summary"]["frozen_policy"], {}).get(key)
            enabled, source = fit.get("enabled_execution"), "train_fit"
            if enabled is None:
                enabled, source = self.controls.get(identifier, {}).get(key), "train_control"
            if enabled is None and frozen and frozen["branch"] == "enabled":
                enabled, source = frozen["outcome"], "frozen_train_execution"
            rows.append(
                {
                    "task_id": key,
                    "candidate": identifier,
                    "round": entry["summary"]["round"],
                    "h0": fit.get("h0") or self.baseline.get(key),
                    "enabled_execution": enabled,
                    "enabled_execution_source": source if enabled else None,
                    "fit_branch": fit.get("fit_branch"),
                    "oof_prediction": fit.get("oof_prediction"),
                    "frozen_execution": frozen,
                }
            )
        return rows

    def candidate(self, ref):
        if ref in self.entries:
            return self.entries[ref]
        return next((e for e in self.entries.values() if e["summary"]["instruction"] == ref), None)

    @classmethod
    def restore(cls, search, population):
        archive = cls(train_context(search, population))
        for number in range(1, search.rounds + 1):
            folder = search.work / "harnessmm" / f"{number:04d}"
            path = folder / "train-history.json"
            if path.is_file():
                record = read_json(path)
            else:
                # Completed, configuration-bound legacy round. Missing per-row predictions remain unknown.
                decision = read_json(folder / "decision.json")
                aliases = {raw: key for key, raw in decision["aliases"].items()}
                record = release(
                    folder,
                    population,
                    aliases,
                    decision["train_feedback"],
                    archive.context,
                    number,
                    legacy_search=search,
                )
                bind(path, record)
            archive.add(record)
        return archive
