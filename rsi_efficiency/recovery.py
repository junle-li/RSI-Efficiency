"""Durable run identity and the exclusive writer boundary for run and regrade."""

import fcntl
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, time

from rsi_efficiency.common import atomic_json, digest, read_json


@contextmanager
def run_lock(root: Path):
    with (root / ".run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Run already has an active writer: {root.name}") from error
        yield


def bind(path: Path, value: dict) -> None:
    if path.exists():
        if digest(read_json(path)) != digest(value):
            raise ValueError(f"Recovery binding differs at {path}")
    else:
        atomic_json(path, value)


@contextmanager
def open_run(root: Path, plan: dict, *, resume: bool):
    if resume:
        if not (root / "run.json").is_file():
            raise ValueError("Run has no committed recovery manifest")
        with run_lock(root):
            bind(root / "run.json", plan)
            yield
        return

    # Publishing the directory also publishes the complete dispatch plan and the held lock.
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".initializing-", dir=root.parent) as temporary:
        staging = Path(temporary) / root.name
        staging.mkdir()
        with run_lock(staging):
            atomic_json(staging / "run.json", plan)
            with (root.parent / ".create.lock").open("a") as launch:
                fcntl.flock(launch, fcntl.LOCK_EX)
                if root.exists():
                    raise FileExistsError(f"Run already exists: {root}")
                staging.rename(root)
                Path(temporary).rmdir()
            yield


class SplitClock:
    """Accumulate active split time up to the last durable task activity across restarts."""

    def __init__(self, folder: Path, split: str):
        self.path = folder / f"{split}-clock.json"
        self.started = monotonic()
        self.prior = 0.0
        self.lock = Lock()
        if self.path.is_file():
            clock = read_json(self.path)
            self.prior = clock["seconds"]
            if clock["running"]:
                patterns = ("*/result.json", "*/attempts/*/api.json", "*/grading/*/*/api.json")
                latest = max((p.stat().st_mtime for pattern in patterns for p in (folder / split).glob(pattern)),
                             default=clock["timestamp"])
                self.prior += max(0.0, latest - clock["timestamp"])
        self.save()

    @property
    def elapsed(self) -> float:
        return self.prior + monotonic() - self.started

    def save(self, *, running: bool = True) -> None:
        with self.lock:
            atomic_json(self.path, {"seconds": self.elapsed, "timestamp": time(), "running": running})
