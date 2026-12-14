"""Use optional local H0 evolve runs and pin the source used by each search."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from rsi_efficiency.catalog import FROZEN, TaskRecord, records
from rsi_efficiency.common import ROOT, atomic_json, digest, file_hash, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.methods.candidate import H0
from rsi_efficiency.protocol import Benchmark, Cell, Protocol, SeedPair
from rsi_efficiency.provenance import binding


def episode_paths(folder: Path, tasks: Sequence[TaskRecord]) -> dict[str, Path]:
    return {
        task.task_id: folder / f"{index:04d}-{digest(task.task_id)[:10]}"
        for index, task in enumerate(tasks, 1)
    }


def read_observation(folder: Path, task: TaskRecord, seed: int) -> Observation:
    trial = Trial(**read_json(folder / "result.json"))
    if (trial.task_id, trial.seed) != (task.task_id, seed):
        raise ValueError(f"Wrong evolve task or execution seed at {folder}")
    return Observation(trial, tuple(read_json(folder / "public-trace.json")))


def h0_paths(
    domain: Benchmark, seeds: SeedPair, protocol: Protocol, *, audit_path: Path, checkout_sha256: str,
) -> dict[str, Path]:
    group = next(k for k, pair in protocol.seeds.items() if pair == seeds)
    batch = ROOT / "runs" / f"h0-evolve-{group.lower()}"
    folder = batch / group / "H0" / domain
    # A resumed search must keep its original source even if a cache appeared later.
    saved = read_json(audit_path) if audit_path.is_file() else None
    if saved is not None and saved.get("source") == "on_demand":
        return {}
    if not folder.exists():
        if saved is not None:
            raise ValueError("Previously bound evolve H0 archive is missing")
        atomic_json(audit_path, {"source": "on_demand", "available_tasks": 0, "task_ids": []})
        return {}
    manifest = read_json(folder / "manifest.json")
    archive = manifest["evolve_archive"]
    if (
        (manifest["method"], manifest["group"], manifest["benchmark"], manifest["split"])
        != ("H0", group, domain, "evolve")
        or manifest["seeds"] != asdict(seeds)
        or manifest["execution_seed"] != seeds.test
        or manifest["protocol"] != protocol.protocol
        or manifest["checkout_sha256"] != checkout_sha256
        or manifest["binding"]["h0_source"] != binding(Cell("H0", domain))["h0_source"]
        or manifest["decode_tokens"] != protocol.benchmarks[domain].decode_tokens
        or manifest["quality_metric"] != protocol.benchmarks[domain].quality
        or archive["split_sha256"] != file_hash(FROZEN / domain / "evolve.jsonl")
        or archive["public_trace"] != "public-trace.json"
        or read_json(folder / "selected.json")["id"] != H0.id
        or read_json(batch / "provenance.json")["task_model"] != protocol.task_model
    ):
        raise ValueError(f"Frozen evolve H0 binding mismatch at {folder}")
    # Legacy AppWorld archives used the original ReCoMa temperature.
    if domain == "APP" and archive.get("temperature", 0.0) != protocol.benchmarks[domain].temperature:
        raise ValueError(f"Frozen evolve H0 temperature differs at {folder}")
    available = {
        task_id: path
        for task_id, path in episode_paths(folder / "evolve", records(domain, "evolve")).items()
        if (path / "result.json").is_file()
    }
    if saved is not None:
        if (saved["manifest_sha256"] != file_hash(folder / "manifest.json")
                or saved["execution_seed"] != seeds.test or not set(saved["task_ids"]) <= available.keys()):
            raise ValueError("Previously bound evolve H0 archive differs")
        return {key: available[key] for key in saved["task_ids"]}
    atomic_json(
        audit_path,
        {
            "source": str(folder.relative_to(ROOT)),
            "manifest_sha256": file_hash(folder / "manifest.json"),
            "split_sha256": archive["split_sha256"],
            "execution_seed": seeds.test,
            "available_tasks": len(available),
            "task_ids": list(available),
        },
    )
    return available
