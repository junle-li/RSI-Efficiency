"""Execute the report matrix and persist each cell independently."""

from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path

from rsi_efficiency.api import ApiFailure, ApiPool, ApiSettings, CellGate
from rsi_efficiency.api.settings import REFLECTION_SLOTS
from rsi_efficiency.catalog import FROZEN, records
from rsi_efficiency.common import atomic_json, digest, file_hash, read_json
from rsi_efficiency.episodes import (
    Episodes,
    SelectionIncomplete,
    deployed_candidate,
    search_costs,
    split_confirmed_tokens,
    split_settlements,
)
from rsi_efficiency.evolution import PARENT_TOKEN_LIMIT_PERCENT, SCORE_ALLOWANCE
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.methods.candidate import H0, caveman
from rsi_efficiency.methods.reflection_context import ContextOverflow
from rsi_efficiency.protocol import Cell, EvaluationSplit, Protocol
from rsi_efficiency.provenance import binding, source_tree
from rsi_efficiency.recovery import SplitClock, bind, open_run
from rsi_efficiency.search import Measurement, Search


def _completed_summary(folder: Path, item: dict, manifest: dict, *, validation: bool) -> dict:
    updated = dict(item)
    split = item["split"]
    try:
        if not validation:
            chosen = deployed_candidate(folder)
            tasks = records(item["benchmark"], split)
            rows = split_settlements(
                folder / split, tasks, manifest["execution_seed"], chosen, binding=digest(manifest)
            )
            if len(rows) != len(tasks):
                raise GradingIssue("integrity_failed", f"Incomplete settlements for completed cell at {folder}")
            actual = Measurement(chosen, [rows[r.task_id] for r in tasks]).record(
                roles="mean_tokens_by_role" in item[split]
            )
            if any(item[split].get(k) != value for k, value in actual.items()):
                raise GradingIssue("integrity_failed", f"Completed summary differs from settlements at {folder}")
        if "evaluation_total_tokens" in item.get("search", {}):
            updated["search"] = {**item["search"], **search_costs(folder / "search")}
    except GradingIssue as error:
        updated.pop(split, None)
        updated.pop("delta_vs_h0", None)
        updated.update(status=error.status, detail=str(error))
        if "search" in item:
            updated["search"] = {**item["search"], **search_costs(folder / "search", confirmed_only=True),
                                 "evaluation_total_tokens": None}
    if not validation:
        updated[f"{split}_confirmed_tokens"] = split_confirmed_tokens(folder / split)
    if updated != item:
        atomic_json(folder / "summary.json", updated)
    return updated


def run_cell(
    cell: Cell,
    group: str,
    root: Path,
    protocol: Protocol,
    pool: ApiPool,
    episodes: Episodes,
    source: dict,
    workers: int,
    split: EvaluationSplit = "test",
    validation: bool = False,
    checkpoint: Path | None = None,
    validation_rounds: int = 1,
    selection_checkpoint: Path | None = None,
) -> dict:
    folder = root / group / cell.method / cell.benchmark
    folder.mkdir(parents=True, exist_ok=True)
    seed = protocol.seeds[group]
    config = protocol.benchmarks[cell.benchmark]
    archive_h0 = cell.method == "H0" and split == "evolve"
    gate = CellGate()
    window = min(workers, config.workers)
    validation_label = "paired_evolve_rounds"
    body = {
        "method": cell.method,
        "benchmark": cell.benchmark,
        "group": group,
        "split": "evolve" if validation else split,
        **({"validation": validation_label, "validation_rounds": validation_rounds} if validation else {}),
        "execution_seed": seed.test,
        "seeds": asdict(seed),
        "quality_metric": config.quality,
        "decode_tokens": config.decode_tokens,
        "binding": binding(cell),
        "checkout_sha256": source["sha256"],
        "checkout_commit": source["commit"],
        "protocol": protocol.protocol,
    }
    if archive_h0:
        body["evolve_archive"] = {
            "split_sha256": file_hash(FROZEN / cell.benchmark / "evolve.jsonl"),
            "public_trace": "public-trace.json",
        }
        if cell.benchmark == "APP":
            body["evolve_archive"]["temperature"] = config.temperature
    bind(folder / "manifest.json", body)
    summary = folder / "summary.json"
    if summary.is_file() and (saved := read_json(summary)).get("status") == "completed":
        return _completed_summary(folder, saved, body, validation=validation)
    search = None
    clock = None
    selection = {}
    try:
        if cell.static:
            chosen = H0 if cell.method == "H0" else caveman()
        elif (folder / "selected.json").is_file():
            chosen = deployed_candidate(folder)
        else:
            search = Search(cell, seed, protocol, pool, gate, episodes, folder / "search", window, source["sha256"])
            search.recovering = search.work.is_dir()
            chosen = search.run(validation=validation, checkpoint=checkpoint, validation_rounds=validation_rounds,
                                selection_checkpoint=selection_checkpoint)
        if validation:
            result = {"status": "completed", "validation": validation_label, "validation_rounds": search.rounds}
        else:
            if not cell.static:
                decision = read_json(folder / "search/deployment.json")
                selection = {key: decision[key] for key in ("selection_winner", "fallback_h0") if key in decision}
            bind(folder / "selected.json", {"id": chosen.id, **asdict(chosen)})
            clock = SplitClock(folder, split)
            observations = episodes.batch(
                records(cell.benchmark, split),
                config,
                chosen,
                folder / split,
                seed.test,
                gate,
                lambda: None,
                capture=archive_h0,
                window=window,
                archive_h0=archive_h0,
                measurement_binding=digest(body),
                completed=lambda *_: clock.save(),
            )
            result = {
                "status": "completed",
                split: {
                    **Measurement(chosen, observations).record(
                        roles=cell.benchmark == "TAU" and (archive_h0 or cell.method in ("GEPA-P", "ACE"))
                    ),
                    "wall_seconds": clock.elapsed,
                },
            }
    except ContextOverflow as error:
        result = {"status": "context_budget_error", "detail": str(error)}
    except SelectionIncomplete as error:
        result = {"status": "selection_incomplete", "detail": str(error)}
    except GradingIssue as error:
        result = {"status": error.status, "detail": str(error)}
    except ApiFailure as error:
        result = {"status": "api_failed", "api_error": (gate.failure or error).record()}
    except Exception as error:
        if gate.failure is not None:
            result = {"status": "api_failed", "api_error": gate.failure.record()}
        else:
            (folder / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            result = {"status": "failed", "error": type(error).__name__, "detail": str(error)}
    if clock is not None:
        clock.save(running=False)
        result[f"{split}_wall_seconds"] = clock.elapsed
        result[f"{split}_confirmed_tokens"] = split_confirmed_tokens(folder / split)
    if search is not None:
        result["search"] = {**search.record, "stop_reason": search.stop_reason}
    elif (folder / "search/search.json").is_file():
        result["search"] = read_json(folder / "search/search.json")
    result = {
        "method": cell.method, "benchmark": cell.benchmark, "group": group, "split": "evolve" if validation else split,
        **selection, **result,
    }
    atomic_json(folder / "summary.json", result)
    return result


def run(
    cells: list[Cell],
    group: str,
    root: Path,
    protocol: Protocol,
    settings: ApiSettings,
    parallel_cells: int,
    workers: int,
    split: EvaluationSplit = "test",
    validation: bool = False,
    checkpoint: Path | None = None,
    validation_rounds: int = 1,
    selection_checkpoint: Path | None = None,
    resume: bool = False,
) -> list[dict]:
    if not resume and root.exists():
        raise FileExistsError(f"Run already exists: {root}")
    if resume and not (root / "run.json").is_file():
        raise ValueError("Run has no committed recovery manifest")
    source = source_tree()
    frozen = read_json(root / "run.json") if resume else {}
    profiles = {
        ep.slot: {"model": ep.model.casefold(), "usage_mode": ep.usage_mode, "continuous_usage": ep.continuous_usage,
                  "enable_thinking": ep.enable_thinking, "token_limit_field": ep.token_limit_field,
                  "default_temperature_only": ep.default_temperature_only}
        for ep in (*settings.tasks, *settings.reflections, *settings.standby)
    }
    if any(cell.method in ("AFlow", "RRSI", "ACE", "HarnessMM") for cell in cells):
        for slot, limit in settings.reflection_windows.items():
            if slot in profiles:
                profiles[slot]["context_window"] = limit
    per_task_evidence = any(c.method in ("ACE", "HarnessMM") for c in cells)
    if per_task_evidence:
        for slot in profiles.keys() & set(REFLECTION_SLOTS):
            profiles[slot]["context_window"] = settings.reflection_windows.get(slot)
    plan = {
        "cells": [asdict(cell) for cell in cells], "group": group, "split": split,
        "validation": validation, "validation_rounds": validation_rounds,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "selection_checkpoint": str(selection_checkpoint) if selection_checkpoint else None,
        "checkpoint_hash": file_hash(checkpoint or selection_checkpoint) if checkpoint or selection_checkpoint else None,
        "api": frozen.get("api", {"task_slots": [ep.slot for ep in settings.tasks],
                                  "reflection_slots": [ep.slot for ep in settings.reflections],
                                  "profiles": profiles}),
        "commit": frozen.get("commit", source["commit"]),
        "source": source["sha256"], "protocol": digest(asdict(protocol)), "seeds": asdict(protocol.seeds[group]),
        "splits": {
            domain: {key: file_hash(FROZEN / domain / f"{key}.jsonl") for key in ("evolve", "selection", "test")}
            for domain in dict.fromkeys(cell.benchmark for cell in cells)
        },
    }
    if any(not cell.static for cell in cells):
        plan["evolve_gates"] = {
            "score_allowance": SCORE_ALLOWANCE,
            "parent_token_limit_percent": PARENT_TOKEN_LIMIT_PERCENT,
        }
    if per_task_evidence:
        plan["reflection_context"] = {
            "protocol_window": protocol.reflection_context_window,
            "output_reserve": {c.method: protocol.improver_max_output_tokens[c.method] for c in cells if not c.static},
        }
    with open_run(root, plan, resume=resume):
        known = plan["api"]["profiles"]
        if validation and any(c.method in ("ACE", "HarnessMM", "AFlow", "RRSI") for c in cells) and (settings.standby or any(ep.slot not in plan["api"][key]
                for endpoints, key in ((settings.tasks, "task_slots"), (settings.reflections, "reflection_slots"))
                for ep in endpoints)):
            raise ValueError("Validation endpoints must be registered in the original batch slot selection")
        for endpoint in (*settings.tasks, *settings.reflections):
            allowed = [known[endpoint.slot]] if endpoint.slot in known else known.values()
            if profiles[endpoint.slot] not in allowed:
                raise ValueError(f"Model or usage configuration differs for slot {endpoint.slot}")
        source = {**source, "commit": plan["commit"]}
        return _execute(cells, group, root, protocol, settings, parallel_cells, workers, split, validation,
                        checkpoint, validation_rounds, selection_checkpoint, source)


def _execute(
    cells: list[Cell], group: str, root: Path, protocol: Protocol, settings: ApiSettings,
    parallel_cells: int, workers: int, split: EvaluationSplit, validation: bool,
    checkpoint: Path | None, validation_rounds: int, selection_checkpoint: Path | None, source: dict,
) -> list[dict]:
    if not (root / "provenance.json").is_file():
        atomic_json(
            root / "provenance.json",
            {
                **source,
                "task_model": protocol.task_model,
                "task_endpoints": [
                    {"slot": ep.slot, "wire_model": ep.model, "capacity": ep.capacity} for ep in settings.tasks
                ],
                "reflection_endpoints": [
                    {"slot": ep.slot, "wire_model": ep.model, "capacity": ep.capacity}
                    for ep in settings.reflections
                ],
            },
        )
    completed = {}
    for cell in cells:
        path = root / group / cell.method / cell.benchmark / "summary.json"
        if path.is_file() and (item := read_json(path)).get("status") == "completed":
            manifest = read_json(path.with_name("manifest.json"))
            expected = {"method": cell.method, "benchmark": cell.benchmark, "group": group,
                        "split": "evolve" if validation else split}
            if (any(item.get(k) != v or manifest.get(k) != v for k, v in expected.items())
                    or manifest["checkout_sha256"] != source["sha256"]
                    or manifest["seeds"] != asdict(protocol.seeds[group])):
                raise ValueError(f"Completed cell differs from frozen matrix: {path}")
            completed[cell] = _completed_summary(path.parent, item, manifest, validation=validation)
    needs_pool = any(cell not in completed for cell in cells)
    pool = ApiPool(settings, protocol, name=root.name) if needs_pool else None
    try:
        with (
            ThreadPoolExecutor(max_workers=workers) as episode_workers,
            ThreadPoolExecutor(
                max_workers=parallel_cells,
            ) as cell_workers,
        ):
            episodes = Episodes(pool, episode_workers)
            order = [
                cell
                for pair in zip_longest(
                    (cell for cell in cells if cell.static),
                    (cell for cell in cells if not cell.static),
                )
                for cell in pair
                if cell is not None
            ]
            jobs = {
                cell: cell_workers.submit(
                    run_cell, cell, group, root, protocol, pool, episodes, source, workers, split, validation, checkpoint,
                    validation_rounds, selection_checkpoint
                )
                for cell in order if cell not in completed
            }
            for job in as_completed(jobs.values()):
                item = job.result()
                detail = item.get("api_error") or item.get("detail") or ""
                print(f"{item['method']}/{item['benchmark']} {item['status']} {detail}".rstrip(), flush=True)
            results = [completed[cell] if cell in completed else jobs[cell].result() for cell in cells]
        baselines = {
            row["benchmark"]: row[split]
            for row in results
            if row["method"] == "H0" and row["status"] == "completed"
        }
        for row in results:
            if row["method"] != "H0" and row["status"] == "completed" and row["benchmark"] in baselines:
                reference = baselines[row["benchmark"]]
                row["delta_vs_h0"] = {
                    key: row[split][key] - reference[key] for key in ("quality", "mean_total_tokens")
                }
        atomic_json(root / "matrix.json", results)
        return results
    finally:
        if pool is not None:
            pool.close()
