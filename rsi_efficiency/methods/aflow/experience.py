"""Index generating graphs and retain the measured public edge in its round ledger."""

from __future__ import annotations

from pathlib import Path

from rsi_efficiency.common import file_hash, read_json
from rsi_efficiency.evolution import SCORE_ALLOWANCE
from rsi_efficiency.methods.candidate import H0

STAGES = ("n", "m", "n+m")


def summarize_edge(edge: dict) -> dict:
    stages = {}
    for stage in STAGES:
        report = edge.get(stage)
        if report is None:
            stages[stage] = "未评"
            continue
        child, parent = report["child"], report["parent"]
        stages[stage] = {
            "tasks": report["tasks"],
            "triggered_tasks": report["triggered_tasks"],
            "score_delta_vs_parent": child["total_quality"] - parent["total_quality"],
            "score_delta_vs_h0": child["total_quality"] - report["h0"]["total_quality"],
            "mean_paid_token_delta_vs_parent": child["mean_total_tokens"] - parent["mean_total_tokens"],
            "attributable_net_savings": report["attributable_net_savings"],
        }
    unmet = []
    for stage in ("n", "n+m"):
        metrics = stages[stage]
        if metrics == "未评":
            continue
        if metrics["mean_paid_token_delta_vs_parent"] >= 0:
            unmet.append(f"{stage}: mean paid tokens did not decrease")
        if stage == "n" and metrics["score_delta_vs_parent"] < -1e-12:
            unmet.append("n: total official score below parent")
        if stage == "n" and metrics["triggered_tasks"] == 0:
            unmet.append("n: change never triggered")
        if stage == "n+m" and metrics["score_delta_vs_h0"] < -SCORE_ALLOWANCE - 1e-12:
            unmet.append("n+m: total official score below the H0 allowance")
        if stage == "n+m" and metrics["attributable_net_savings"] <= 0:
            unmet.append("n+m: nonpositive attributable net savings")
    return {
        "unmet_gates": unmet,
        "change": edge.get("change"),
        "stages": stages,
        "reason": edge["reason"],
        **({"failure": edge["failure"]} if edge.get("failure") else {}),
    }


class Families:
    def __init__(self, folder: Path, root_id: str, rounds: int, index: dict | None):
        self.folder = folder
        self.root_id = root_id
        self.index = index if index is not None else {}
        if index is None:
            for number in range(1, rounds + 1):
                path = self.path(number)
                if not path.is_file():
                    raise ValueError(
                        f"AFlow cannot reconstruct the generating graph and full experience: missing {path}"
                    )
                try:
                    self.add(number, read_json(path))
                except KeyError as exc:
                    raise ValueError(f"Cannot reconstruct AFlow edge: missing {exc} in {path}") from exc

    def path(self, number):
        return self.folder / f"{number:04d}" / "evaluation.json"

    def add(self, number, edge):
        # Older invalid-parent records used the execution binding for the root.
        graph = edge["parent"] if edge["parent"] != H0.id else self.root_id
        entry = {
            "round": number,
            "child": edge.get("candidate"),
            "result": edge["reason"],
            "sha256": file_hash(self.path(number)),
        }
        if entry["child"] and (
            edge.get("n") is not None
            or edge["reason"] == "invalid_graph"
            and edge.get("child_stage_executed")
        ):
            entry["summary"] = summarize_edge(edge)
        self.index.setdefault(graph, []).append(entry)

    def measured(self, graph):
        return {r["child"]: r for r in self.index.get(graph, []) if "summary" in r}

    def full(self, entry):
        path = self.path(entry["round"])
        if not path.is_file() or file_hash(path) != entry["sha256"]:
            raise ValueError(f"Missing or changed AFlow experience at {path}")
        record = read_json(path)
        return {**record, **{stage: "未评" for stage in STAGES if record.get(stage) is None}}
