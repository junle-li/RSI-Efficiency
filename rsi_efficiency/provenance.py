from __future__ import annotations

import subprocess
from pathlib import Path

from rsi_efficiency.common import ROOT, digest, file_hash, read_json
from rsi_efficiency.protocol import Cell

SOURCE_DIRS = ("rsi_efficiency", "configs", "external", "manifests", "sources", "environments")
SOURCE_FILES = ("pyproject.toml", "uv.lock", "environments/app/pyproject.toml", "environments/app/uv.lock")


def git(*arguments: str) -> str:
    return subprocess.check_output(["git", "--no-optional-locks", *arguments], cwd=ROOT, text=True).strip()


def source_tree() -> dict:
    paths = git(
        "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *SOURCE_DIRS, *SOURCE_FILES
    ).split("\0")
    files = {path: file_hash(ROOT / path) for path in paths if path and (ROOT / path).is_file()}
    return {"commit": git("rev-parse", "HEAD"), "sha256": digest(files), "files": files}


def cell_provenance_file(batch: Path, cell_folder: Path) -> Path:
    path = batch / "provenance.json"
    index = read_json(path)
    if index.get("kind") != "consolidated_runs":
        return path
    cell = cell_folder.relative_to(batch).as_posix()
    entry = index["cells"][cell]
    original = (batch / entry["provenance"]).resolve()
    if not original.is_relative_to(batch.resolve()) or file_hash(original) != entry["provenance_sha256"]:
        raise ValueError(f"Invalid source provenance for {cell}")
    return original


def binding(cell: Cell) -> dict:
    row = read_json(ROOT / "sources/bindings.json")["cells"][f"{cell.method}/{cell.benchmark}"]
    upstream = read_json(ROOT / "sources/upstream.json")
    return {**row, "upstream": {name: upstream[name] for name in row["upstream"]}}
