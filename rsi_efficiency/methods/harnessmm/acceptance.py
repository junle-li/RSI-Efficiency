"""Evolve-only engineering measurements sealed to the execution, candidate and episode."""

import fcntl
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import asdict
from itertools import islice

from rsi_efficiency.common import atomic_json, digest, file_hash, read_json
from rsi_efficiency.core import Observation, Trial, tokens_by_role
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.candidate import H0


def bind(path, expected):
    if path.exists():
        if digest(read_json(path)) != digest(expected):
            raise ValueError(f"Different execution binding at {path}")
    else:
        atomic_json(path, expected)


class EvolvePanel:
    def __init__(self, search, execution):
        self.search = search
        self.execution = execution
        self.allowed = {r.task_id: r for r in search.train}
        bind(search.work / "execution.json", execution)

    def episode(self, candidate, record):
        s = self.search
        if record.split != "evolve" or self.allowed.get(record.task_id) != record:
            raise PermissionError("Engineering episodes must match the frozen evolve assignment")
        row = {**asdict(record), "source": record.source.as_posix()}
        expected = {
            "execution_sha256": digest(self.execution),
            "task": row,
            "seed": s.seeds.test,
            "candidate": asdict(candidate),
            "id": candidate.id,
            "arm_mode": candidate.definition.get("mode", "on")
            if candidate.method == "HarnessMM"
            else "native",
        }
        folder = s.work / "episodes" / candidate.id / digest([row, s.seeds.test])
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = folder / "native"
            if path.exists() and not (folder / "binding.json").is_file():
                raise ValueError(f"Episode without original binding at {path}")
            bind(folder / "binding.json", expected)
            result, trace = path / "result.json", path / "public-trace.json"
            seal = folder / "seal.json"
            if seal.exists():
                bind(
                    seal,
                    {"binding": digest(expected), "result": file_hash(result), "trace": file_hash(trace)},
                )
                obs = Observation(Trial(**read_json(result)), tuple(read_json(trace)))
            else:
                if (path / "grading-request.json").is_file():
                    s.episodes.regrade(path)
                elif not path.exists():
                    try:
                        s.episodes.one(
                            record, s.config, candidate, path, s.seeds.test, s.gate, s.gate.check, True
                        )
                    except GradingIssue as error:
                        if error.status != "pending_evaluation":
                            raise
                        s.episodes.regrade(path)
                elif not (result.is_file() and trace.is_file()):
                    raise RuntimeError(f"Unsettled original episode at {path}; inspect its API receipt")
                obs = Observation(Trial(**read_json(result)), tuple(read_json(trace)))
                tokens_by_role(obs.trial)
                if (obs.trial.task_id, obs.trial.seed) != (record.task_id, s.seeds.test):
                    raise ValueError("Completed episode differs from its original binding")
                bind(
                    seal,
                    {"binding": digest(expected), "result": file_hash(result), "trace": file_hash(trace)},
                )
            if (obs.trial.task_id, obs.trial.seed) != (record.task_id, s.seeds.test):
                raise ValueError("Bound observation has a different task or seed")
            return obs

    def measure(self, candidate, tasks, *, capture=False):
        # Always retain native traces so later proposal feedback never needs to rerun an episode.
        s = self.search
        if candidate == H0:
            return s.evolve(H0, tasks)
        rows = list(tasks)
        queue = iter(rows)
        observations = {}
        pending = set()

        def dispatch(number):
            for task in islice(queue, number):
                s.gate.check()
                pending.add(s.episodes.workers.submit(self.episode, candidate, task))

        try:
            dispatch(s.window)
            while pending:
                ready, pending = wait(pending, return_when=FIRST_COMPLETED)
                for job in ready:
                    obs = job.result()
                    observations[obs.trial.task_id] = obs
                dispatch(len(ready))
        finally:
            for job in pending:
                job.cancel()
            wait(pending)
        return Measurement(candidate, [observations[r.task_id] for r in rows])
