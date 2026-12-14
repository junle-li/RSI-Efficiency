"""Grade a recorded TAU episode and publish its complete split."""

import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from rsi_efficiency.api import ApiPool, ApiSettings
from rsi_efficiency.catalog import records
from rsi_efficiency.common import ROOT, atomic_json, digest, read_json
from rsi_efficiency.core import Trial
from rsi_efficiency.episodes import (
    Episodes,
    deployed_candidate,
    search_costs,
    split_confirmed_tokens,
    split_settlements,
)
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.protocol import Protocol
from rsi_efficiency.provenance import cell_provenance_file, source_tree
from rsi_efficiency.recovery import run_lock


def _split_measurement(cell: Path, summary: dict) -> Measurement | None:
    split = summary["split"]
    selected = cell / "selected.json"
    archive_h0 = split == "evolve" and summary["method"] == "H0"
    if (not archive_h0 and split not in {"selection", "test"}) or not selected.exists():
        return None
    candidate = deployed_candidate(cell)
    manifest = read_json(cell / "manifest.json")
    seed = manifest["execution_seed"]
    tasks = records("TAU", split)
    rows = split_settlements(cell / split, tasks, seed, candidate,
                             binding=digest(manifest) if "checkout_sha256" in manifest else None)
    if len(rows) != len(tasks):
        return None
    return Measurement(candidate, [rows[r.task_id] for r in tasks])


def _complete_split(cell: Path, summary: dict) -> bool:
    measurement = _split_measurement(cell, summary)
    if measurement is None:
        return False
    split = summary["split"]
    roles = (split == "evolve" and summary["method"] == "H0") or summary["method"] in {"GEPA-P", "ACE"}
    summary.pop("detail", None)
    summary.update(status="completed", regraded=True)
    summary[split] = {
        **measurement.record(roles=roles),
        "wall_seconds": summary[f"{split}_wall_seconds"],
        "regrade_episode_seconds": sum(
            read_json(t)["wall_seconds"] for t in (cell / split).glob("*/grading/*/timing.json")
        ),
    }
    return True


def _refresh_search(work: Path, *, confirmed_only: bool = False) -> dict:
    path = work / "search.json"
    if not path.is_file():
        return {}
    costs = search_costs(work, confirmed_only=confirmed_only)
    if confirmed_only:
        costs["evaluation_total_tokens"] = None
    search = read_json(path)
    search.update(costs)
    atomic_json(path, search)
    return costs


def publish_search_costs(work: Path) -> None:
    """Refresh existing source-run costs after automatic grading, preserving outcomes."""
    cell = work.parent
    if not (cell / "summary.json").is_file():
        _refresh_search(work)
        return
    _publish(cell.parents[2], cell, costs_only=True)


def _publish(
    root: Path, cell: Path, *, integrity_error: str | None = None, costs_only: bool = False,
) -> None:
    with (root / ".grading.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = read_json(cell / "summary.json")
        detected = None
        try:
            costs = _refresh_search(cell / "search")
        except GradingIssue as error:
            detected = error
            integrity_error = str(error)
            costs = _refresh_search(cell / "search", confirmed_only=True)
        if costs:
            summary["search"].update(costs)
        publish_state = False
        if not costs_only and not integrity_error:
            try:
                if summary["status"] == "pending_evaluation":
                    publish_state = _complete_split(cell, summary)
                elif summary["status"] == "completed" and (cell / "selected.json").is_file():
                    split = summary["split"]
                    measurement = _split_measurement(cell, summary)
                    if measurement is None or any(summary[split].get(k) != v for k, v in
                            measurement.record(roles="mean_tokens_by_role" in summary[split]).items()):
                        raise GradingIssue("integrity_failed", f"Completed split differs from settlements at {cell}")
            except GradingIssue as error:
                detected = error
                integrity_error = str(error)
        if integrity_error is not None:
            summary.update(status="integrity_failed", detail=integrity_error)
            summary.pop(summary["split"], None)
            summary.pop("delta_vs_h0", None)
            publish_state = True
        split = summary["split"]
        actual_field = f"{split}_confirmed_tokens"
        if actual_field in summary:
            summary[actual_field] = split_confirmed_tokens(cell / split)
        matrix_file = root / "matrix.json"
        if not matrix_file.is_file():
            atomic_json(cell / "summary.json", summary)
            if detected:
                raise detected
            return
        matrix = read_json(matrix_file)
        index = next(
            i
            for i, item in enumerate(matrix)
            if (item["group"], item["method"], item["benchmark"])
            == (summary["group"], summary["method"], "TAU")
        )
        if actual_field in summary:
            matrix[index][actual_field] = summary[actual_field]
        if publish_state:
            matrix[index] = {**matrix[index], **summary}
            if summary["status"] == "completed":
                matrix[index].pop("detail", None)
            elif summary["status"] == "integrity_failed":
                matrix[index].pop(split, None)
                matrix[index].pop("delta_vs_h0", None)
                if summary["method"] == "H0":
                    for row in matrix:
                        if row["benchmark"] == "TAU" and row.get("split") == split:
                            row.pop("delta_vs_h0", None)
        elif costs:
            matrix[index]["search"].update(costs)
        reference = next(
            (
                row[split]
                for row in matrix
                if row["benchmark"] == "TAU" and row["method"] == "H0" and row["status"] == "completed"
                and split in row
            ),
            None,
        )
        if reference and publish_state:
            for row in matrix:
                if row["benchmark"] == "TAU" and row["method"] != "H0" and row["status"] == "completed" and split in row:
                    row["delta_vs_h0"] = {
                        k: row[split][k] - reference[k] for k in ("quality", "mean_total_tokens")
                    }
        atomic_json(matrix_file, matrix)
        atomic_json(cell / "summary.json", summary)
        if detected:
            raise detected


def regrade(episode: Path, env: Path, slots: str | None, protocol: Protocol) -> Trial:
    episode = episode.resolve()
    path = episode.relative_to(ROOT / "runs")
    if len(path.parts) < 6 or path.parts[3] != "TAU":
        raise ValueError("Expected a TAU episode directory under runs/<id>/<group>/<method>/TAU")
    root = ROOT / "runs" / path.parts[0]
    with run_lock(root):
        return _regrade(root, root.joinpath(*path.parts[1:4]), episode, env, slots, protocol)


def _regrade(root: Path, cell: Path, episode: Path, env: Path, slots: str | None, protocol: Protocol) -> Trial:
    settled = (episode / "result.json").is_file()
    if not ((episode / "grading-request.json").is_file() or settled) or not (root / "matrix.json").is_file():
        raise ValueError("A finished batch and a saved grading request are required")
    if read_json(cell_provenance_file(root, cell))["sha256"] != source_tree()["sha256"]:
        raise ValueError("Replay requires the experiment's original source tree")
    pool = None
    try:
        summary = read_json(cell / "summary.json")
        if episode.parent == cell / summary["split"]:
            if not (cell / "selected.json").is_file():
                raise GradingIssue("integrity_failed", f"Missing frozen deployment at {cell}")
            _split_measurement(cell, summary)
        else:
            search_costs(cell / "search")
        if not settled:
            settings = ApiSettings.load(env, protocol, needs_improver=False, task_slots=slots)
            pool = ApiPool(settings, protocol, name=f"regrade-{episode.name}-{uuid4().hex[:8]}")
        with ThreadPoolExecutor(1) as workers:
            trial = Episodes(pool, workers).regrade(episode)
    except GradingIssue as error:
        if error.status == "integrity_failed":
            _publish(root, cell, integrity_error=str(error))
        raise
    finally:
        if pool is not None:
            pool.close()
        _publish(root, cell)
    return trial
