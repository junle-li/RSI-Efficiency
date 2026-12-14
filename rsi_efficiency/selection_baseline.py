"""Optionally reuse a complete H0 selection run from this checkout."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from rsi_efficiency.common import ROOT, digest, read_json
from rsi_efficiency.core import Observation, Trial, tokens_by_role
from rsi_efficiency.episodes import deployed_candidate, split_settlements
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.candidate import H0
from rsi_efficiency.recovery import bind

if TYPE_CHECKING:
    from rsi_efficiency.search import Search


def frozen_h0(search: Search) -> Measurement | None:
    domain = search.cell.benchmark
    group = next(k for k, v in search.protocol.seeds.items() if v == search.seeds)
    folder = ROOT / "runs" / f"h0-selection-{group.lower()}" / group / "H0" / domain
    if not folder.exists():
        return None
    manifest = read_json(folder / "manifest.json")
    expected = {
        "method": "H0", "group": group, "benchmark": domain, "split": "selection",
        "checkout_sha256": search.checkout_sha256, "seeds": asdict(search.seeds),
        "execution_seed": search.seeds.test, "protocol": search.protocol.protocol,
    }
    if (any(manifest.get(k) != v for k, v in expected.items()) or deployed_candidate(folder) != H0
            or read_json(folder / "summary.json")["status"] != "completed"):
        raise ValueError(f"Complete a matching H0 selection run at {folder} before reusing it")
    settled = split_settlements(
        folder / "selection", search.selection, search.seeds.test, H0, binding=digest(manifest)
    )
    if len(settled) != len(search.selection):
        raise ValueError(f"Incomplete H0 selection run at {folder}")

    # Expose only scores and accounting. Keep answers and grader details out of search.
    rows = []
    for task in search.selection:
        trial = settled[task.task_id].trial
        metrics = {"model_calls": len(trial.metrics["calls"])}
        if domain == "TAU":
            metrics["tokens_by_role"] = tokens_by_role(trial)
        rows.append(Observation(
            Trial(trial.task_id, trial.seed, trial.quality, trial.total_tokens, None, metrics), ()
        ))
    measurement = Measurement(H0, rows)
    bind(search.work / "selection-h0.json", {
        "source": str(folder.relative_to(ROOT)), "manifest_sha256": digest(manifest),
        "rows_sha256": digest([asdict(row.trial) for row in rows]),
        **measurement.record(roles=domain == "TAU"),
    })
    return measurement
