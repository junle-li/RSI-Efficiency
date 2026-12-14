"""Install the pinned benchmark inputs without writing experiment outputs."""

from __future__ import annotations

import bz2
import json
import os
import shutil
import sqlite3
import subprocess
import tarfile
import zipfile
from pathlib import Path

import httpx
from filelock import FileLock

from rsi_efficiency.catalog import DATA_BINDINGS, HQA_INDEX, TAU_DATA, records, verify_source
from rsi_efficiency.common import ROOT, atomic_json, file_hash, read_json
from rsi_efficiency.protocol import Benchmark, Split

NLTK = {
    "punkt": "tokenizers",
    "punkt_tab": "tokenizers",
    "stopwords": "corpora",
    "averaged_perceptron_tagger_eng": "taggers",
}
NLTK_ROOT = ROOT / "data/resources/nltk"
ALF_ROOT = ROOT / "data/resources/ALF"
CORPUS = ROOT / "data/resources/HQA/enwiki-20171001-abstracts.tar.bz2"
TAU_ARCHIVE = ROOT / "data/raw/TAU/source.tar.gz"
BENCH_ARCHIVES = {
    "IFB": ("data/raw/IFBench_test/", "data/resources/nltk/archives/"),
    "ALF": ("data/raw/ALF/",),
    "HQA": ("data/raw/HQA/", "data/resources/HQA/"),
    "APP": ("data/raw/APP/",),
    "TAU": (),
}


def app_python() -> Path:
    folder = ROOT / "environments/app/.venv"
    interpreter = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not interpreter.is_file():
        raise FileNotFoundError("Run uv sync --project environments/app --locked for AppWorld")
    return interpreter


def download(client: httpx.Client, path: Path, url: str, *, expected: str | None = None,
             replace: bool = False) -> None:
    if path.is_file() and not replace:
        if expected is not None:
            verify_source(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    try:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with temp.open("wb") as stream:
                for chunk in response.iter_bytes(1024 * 1024):
                    stream.write(chunk)
        if expected is not None and file_hash(temp) != expected:
            raise ValueError(f"Downloaded checksum mismatch: {path}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def extract_zip(path: Path, target: Path, includes=lambda name: True) -> None:
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir() or not includes(member.filename):
                continue
            dest = target / member.filename
            if not dest.resolve().is_relative_to(target.resolve()):
                raise ValueError("Zip member outside the data directory")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, dest.open("wb") as stream:
                shutil.copyfileobj(source, stream)


def build_index(archive: Path, index: Path) -> None:
    index.parent.mkdir(parents=True, exist_ok=True)
    build = index.with_suffix(".building")
    build.unlink(missing_ok=True)
    try:
        with sqlite3.connect(build) as db, tarfile.open(archive, "r:bz2") as tar:
            db.execute("PRAGMA cache_size=-65536")
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute(
                "CREATE VIRTUAL TABLE documents USING fts5(page_id UNINDEXED,title,text,tokenize='unicode61')"
            )
            count = 0
            for member in tar:
                if not member.isfile() or not member.name.endswith(".bz2"):
                    continue
                rows = []
                with bz2.open(tar.extractfile(member), "rt", encoding="utf-8") as lines:
                    for line in lines:
                        doc = json.loads(line)
                        text = " ".join("".join(p) if isinstance(p, list) else p for p in doc["text"])
                        rows.append((str(doc["id"]), doc["title"], text))
                db.executemany("INSERT INTO documents VALUES (?,?,?)", rows)
                count += len(rows)
                if count % 10000 < len(rows):
                    db.commit()
            db.execute("INSERT INTO documents(documents) VALUES('optimize')")
            if count != 5233329 or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Incomplete or invalid official fullwiki BM25 index")
        build.replace(index)
    finally:
        build.unlink(missing_ok=True)


def _tau(client: httpx.Client) -> None:
    binding = read_json(DATA_BINDINGS)["tau_assets"]
    commit = read_json(ROOT / "sources/upstream.json")["benchmarks/tau2-bench"]["commit"]
    files = {path: sha for path, sha in binding.items() if not (TAU_DATA / path).is_file()}
    if not files:
        return
    download(client, TAU_ARCHIVE, f"https://codeload.github.com/sierra-research/tau2-bench/tar.gz/{commit}")
    with tarfile.open(TAU_ARCHIVE, "r:gz") as archive:
        for member in archive:
            parts = Path(member.name).parts
            relative = Path(*parts[2:]).as_posix() if len(parts) > 2 and parts[1] == "data" else ""
            if relative not in files or not member.isfile():
                continue
            destination = TAU_DATA / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".part")
            try:
                with archive.extractfile(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                if file_hash(temporary) != files[relative]:
                    raise ValueError(f"τ² asset checksum mismatch: {relative}")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)


def _prepare_domain(client: httpx.Client, benchmark: Benchmark) -> None:
    for path, metadata in read_json(DATA_BINDINGS)["archives"].items():
        if path.startswith(BENCH_ARCHIVES[benchmark]):
            download(client, ROOT / path, metadata["url"], expected=metadata["sha256"])
    if benchmark == "IFB":
        for name, category in NLTK.items():
            archives = NLTK_ROOT / "archives"
            extract_zip(archives / f"{name}.zip", NLTK_ROOT / category)
        for directory, dirs, files in os.walk(NLTK_ROOT):
            for path in [Path(directory), *(Path(directory) / name for name in (*dirs, *files))]:
                path.chmod(path.stat().st_mode & ~0o022)
    elif benchmark == "ALF":
        task_directories = {
            row.source.parent.relative_to(ALF_ROOT.relative_to(ROOT)).as_posix()
            for split in ("evolve", "selection", "test")
            for row in records("ALF", split)
        }
        raw = ROOT / "data/raw/ALF"
        for name in ("json_2.1.1_json", "json_2.1.1_pddl", "json_2.1.3_tw-pddl"):
            extract_zip(
                raw / f"{name}.zip", ALF_ROOT, lambda p: Path(p).parent.as_posix() in task_directories
            )
        (ALF_ROOT / "logic").mkdir(parents=True, exist_ok=True)
        for name in ("alfred.pddl", "alfred.twl2"):
            shutil.copyfile(ROOT / "configs/alfworld" / name, ALF_ROOT / "logic" / name)
    elif benchmark == "HQA" and not HQA_INDEX.exists():
        build_index(CORPUS, HQA_INDEX)
    elif benchmark == "TAU":
        _tau(client)
    elif benchmark == "APP":
        subprocess.run([str(app_python()), "-B", "-m", "rsi_efficiency.app_assets"], cwd=ROOT, check=True)


def check_data(
    benchmark: Benchmark,
    *,
    deep: bool = False,
    heldout: bool = True,
    splits: tuple[Split, ...] = ("evolve", "selection", "test"),
) -> None:
    metadata = read_json(DATA_BINDINGS)
    if not heldout:
        splits = tuple(split for split in splits if split != "test")
    tasks = [row for split in splits for row in records(benchmark, split)]
    paths: dict[Path, str | None] = {ROOT / row.source: row.source_sha256 for row in tasks}
    if benchmark == "IFB":
        paths.update({NLTK_ROOT / category / name: None for name, category in NLTK.items()})
    elif benchmark == "ALF":
        games = read_json(ROOT / "sources/alf-games.json")
        paths.update(
            {
                ROOT / row.source.with_name("game.tw-pddl"): games[
                    row.source.with_name("game.tw-pddl").as_posix()
                ]
                for row in tasks
            }
        )
    elif benchmark == "HQA":
        paths[HQA_INDEX] = None
    elif benchmark == "TAU":
        paths.update({TAU_DATA / path: sha for path, sha in metadata["tau_assets"].items()})
    elif benchmark == "APP":
        app_python()
        paths.update({ROOT / row["path"]: row["sha256"] for row in metadata["app_base_dbs"]})
    missing = [p.relative_to(ROOT).as_posix() for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{benchmark} is missing {missing[0]}. Run rsi prepare {benchmark} ({len(missing)} missing)."
        )
    if deep:
        for path, sha in paths.items():
            if sha is not None:
                verify_source(path, sha)


def prepare_tokenizer() -> None:
    from rsi_efficiency.methods.reflection_context import RANKS_SHA256, RANKS_URL, ranks_file

    path = ranks_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if path.is_file() and file_hash(path) == RANKS_SHA256:
            return
        # A bad existing file must never be used for token accounting.
        with httpx.Client(follow_redirects=True, timeout=90) as client:
            download(client, path, RANKS_URL, expected=RANKS_SHA256, replace=True)


def prepare(benchmark: Benchmark) -> None:
    lock = ROOT / "data" / f".{benchmark}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock), httpx.Client(follow_redirects=True, timeout=90) as client:
        _prepare_domain(client, benchmark)
        check_data(benchmark, deep=True)
        atomic_json(
            lock.with_suffix(".ready.json"), {"benchmark": benchmark, "binding": file_hash(DATA_BINDINGS)}
        )
