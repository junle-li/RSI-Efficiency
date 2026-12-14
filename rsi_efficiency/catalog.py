from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from rsi_efficiency.common import ROOT, file_hash, read_json
from rsi_efficiency.protocol import Benchmark, Split

FROZEN = ROOT / "manifests/frozen/v3"
TAU_DATA = ROOT / "external/benchmarks/tau2-bench/data"
APP_ROOT = ROOT / "data/resources/APP"
HQA_INDEX = ROOT / "data/resources/HQA/index/abstracts.sqlite"
DATA_BINDINGS = ROOT / "sources/data.json"


@dataclass(frozen=True)
class TaskRecord:
    benchmark: Benchmark
    task_id: str
    group_id: str
    split: Split
    source: Path
    source_sha256: str
    stratum: str | list[str]

    @classmethod
    def parse(cls, row: dict) -> TaskRecord:
        path = Path(row["source"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Task source must be repository-relative")
        return cls(
            row["benchmark_id"],
            row["task_id"],
            row["group_id"],
            row["split"],
            path,
            row["source_sha256"],
            row["stratum"],
        )


@cache
def records(benchmark: Benchmark, split: Split) -> tuple[TaskRecord, ...]:
    path = FROZEN / benchmark / f"{split}.jsonl"
    if file_hash(path) != read_json(DATA_BINDINGS)["split_sha256"][path.relative_to(ROOT).as_posix()]:
        raise ValueError(f"Frozen split hash mismatch: {path.relative_to(ROOT)}")
    rows = tuple(TaskRecord.parse(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines())
    if not rows or any(row.benchmark != benchmark or row.split != split for row in rows):
        raise ValueError(f"Invalid {benchmark} {split} task membership")
    if len({row.task_id for row in rows}) != len(rows):
        raise ValueError(f"Duplicate task in {benchmark} {split}")
    return rows


@cache
def verify_source(path: Path, expected: str) -> None:
    if file_hash(path) != expected:
        raise ValueError(f"Task source hash mismatch: {path.relative_to(ROOT)}")


@cache
def _table(source: Path, benchmark: Benchmark) -> dict[str, dict]:
    import pyarrow.parquet as pq

    columns = (
        ["id", "question", "answer"]
        if benchmark == "HQA"
        else ["key", "prompt", "instruction_id_list", "kwargs"]
    )
    rows = pq.read_table(source, columns=columns).to_pylist()
    return {str(row[columns[0]]): row for row in rows}


@cache
def _tau_tasks(path: Path) -> dict[str, dict]:
    return {str(row["id"]): row for row in read_json(path)}


def payload(record: TaskRecord) -> dict[str, Any]:
    path = ROOT / record.source
    verify_source(path, record.source_sha256)
    if record.benchmark in ("IFB", "HQA"):
        return _table(path, record.benchmark)[record.task_id]
    if record.benchmark == "TAU":
        return _tau_tasks(path)[record.task_id.split(":", 1)[1]]
    return read_json(path)
