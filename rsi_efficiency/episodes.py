"""Run independent benchmark processes with one shared, parent-owned API pool."""

from __future__ import annotations

import fcntl
import json
import os
import select
import signal
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic
from typing import Callable, Literal, Sequence

from rsi_efficiency.api import ApiFailure, ApiPool, Attempt, CellGate
from rsi_efficiency.api.receipts import attempt_receipt, confirmed_usage, reflection_receipt
from rsi_efficiency.api.types import Deadline, EpisodeExpired, Retry
from rsi_efficiency.catalog import APP_ROOT, TAU_DATA, TaskRecord, payload
from rsi_efficiency.common import ROOT, atomic_json, digest, file_hash, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.prepare import NLTK_ROOT, app_python
from rsi_efficiency.protocol import STATIC_METHODS, BenchmarkConfig
from rsi_efficiency.recovery import bind


class EpisodeError(RuntimeError):
    pass


class InvalidCandidate(EpisodeError):
    def __init__(
        self,
        message: str,
        *,
        candidate_id: str,
        task_id: str,
        role: Literal["h0", "parent", "child"] | None = None,
        stage: Literal["n", "m"] | None = None,
    ) -> None:
        super().__init__(message)
        self.candidate_id = candidate_id
        self.task_id = task_id
        self.role = role
        self.stage = stage

    def paired(self, role: Literal["h0", "parent", "child"], stage: Literal["n", "m"]) -> InvalidCandidate:
        return InvalidCandidate(
            str(self), candidate_id=self.candidate_id, task_id=self.task_id, role=role, stage=stage
        )

    def record(self) -> dict:
        return {
            "candidate": self.candidate_id, "task_id": self.task_id,
            "role": self.role, "stage": self.stage, "error": str(self),
        }


class SelectionIncomplete(EpisodeError):
    """At least one frozen selection score has not been settled."""


class _GradingApiFailure(GradingIssue):
    def __init__(self, error: ApiFailure) -> None:
        super().__init__("pending_evaluation", str(error))
        self.api_failure = error


def check_trajectory(request: dict, trajectory: dict) -> None:
    record = request["record"]
    domain, _, native_id = record["task_id"].partition(":")
    if (domain != record["stratum"] or trajectory.get("task_id") != native_id
            or trajectory.get("id") != request["episode"] or type(trajectory.get("seed")) is not int
            or trajectory["seed"] != request["seed"]):
        raise GradingIssue("integrity_failed", "TAU trajectory task, simulation ID or seed differs from its episode")


def recover_trajectory(work: Path) -> None:
    """Finish materializing the pre-grading transaction before any new evaluator is dispatched."""
    marker = work / "grading-request.json"
    if marker.is_file():
        return
    prepared = list(work.glob("attempts/*/grade-ready.json"))
    if len(prepared) != 1:
        raise GradingIssue("integrity_failed", f"TAU trajectory lacks a unique grading binding: {work}")
    path = prepared[0]
    state = read_json(path)
    if state["request"] != read_json(work / "episode.json") or state["attempt"] != int(path.parent.name):
        raise GradingIssue("integrity_failed", f"TAU grading preparation differs from its episode: {work}")
    check_trajectory(state["request"], state["trajectory"])
    trajectory = path.with_name("trajectory.json")
    receipt = path.with_name("api.json")
    if not receipt.is_file() or digest(read_json(receipt)) != state["receipt_sha256"]:
        raise GradingIssue("integrity_failed", f"Missing or changed TAU dialogue receipt: {work}")
    bind(trajectory, state["trajectory"])
    atomic_json(marker, {
        "request": state["request"], "attempt": state["attempt"], "trajectory_sha256": file_hash(trajectory),
        "artifacts": state.get("artifacts", {}),
        "dialogue_calls": len(read_json(receipt)["calls"]), "dialogue_sha256": digest(read_json(receipt)["calls"]),
        "detail": "Dialogue committed before official grading",
    })
    path.unlink()


def publish_trial(work: Path, trial: Trial, receipts: list[Path], capture: bool) -> None:
    total = confirmed_usage(attempt_receipt(p, materialize=True) for p in receipts)
    if total != trial.total_tokens:
        raise EpisodeError(f"Formal trial cost differs from its execution receipts: {work}")
    atomic_json(work / "settlement.json", {
        "episode": file_hash(work / "episode.json"), "result": digest(asdict(trial)),
        "trace": file_hash(work / "public-trace.json") if capture else None,
        "receipts": {str(p.relative_to(work)): file_hash(p) for p in receipts},
    })
    atomic_json(work / "result.json", asdict(trial))


def deployed_candidate(cell: Path) -> Candidate:
    try:
        selected = read_json(cell / "selected.json")
        candidate = Candidate(selected["method"], selected["definition"])
        if selected["id"] != candidate.id:
            raise ValueError("selected candidate checksum differs")
        manifest = cell / "manifest.json"
        method = read_json(manifest).get("method") if manifest.is_file() else None
        if method is not None and method not in STATIC_METHODS:
            if read_json(cell / "search/deployment.json")["selected"] != candidate.id:
                raise ValueError("selected candidate differs from search deployment")
        return candidate
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise GradingIssue("integrity_failed", f"Invalid frozen deployment at {cell}: {error}") from error


def check_execution(work: Path, request: dict, task: TaskRecord, seed: int, deployed: Candidate | None = None) -> None:
    if TaskRecord.parse(request["record"]) != task or request["seed"] != seed:
        raise GradingIssue("integrity_failed", f"Episode task or seed differs at {work}")
    try:
        arm = Candidate(**request["candidate"])
        arm_id = arm.id
    except (KeyError, TypeError, ValueError) as error:
        raise GradingIssue("integrity_failed", f"Invalid execution branch at {work}") from error
    identity = request.get("deployed_candidate", arm_id)
    if deployed is None and work.parent.name == task.split:
        selected = work.parent.parent / "selected.json"
        if selected.exists():
            deployed = deployed_candidate(selected.parent)
        elif (selected.parent / "manifest.json").is_file():
            raise GradingIssue("integrity_failed", f"Missing frozen deployment at {selected.parent}")
    if deployed is not None and deployed.id != identity:
        raise GradingIssue("integrity_failed", f"Result differs from frozen deployment at {work}")
    if ("frozen_policy" in request or (deployed and "policy" in deployed.definition)
            or "policy" in arm.definition or arm_id != identity):
        from rsi_efficiency.methods.harnessmm.routing import route

        policy = request.get("frozen_policy")
        if not policy or Candidate("HarnessMM", {"policy": policy}).id != identity:
            raise GradingIssue("integrity_failed", f"Missing or changed frozen HarnessMM policy at {work}")
        try:
            expected, decision = route(policy, task, payload(task))
            recorded = read_json(work / "route.json")
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise GradingIssue("integrity_failed", f"Invalid HarnessMM policy or route at {work}: {error}") from error
        if expected != arm or recorded != decision:
            raise GradingIssue("integrity_failed", f"HarnessMM route or execution branch differs at {work}")


def settled_observation(work: Path, task: TaskRecord, seed: int, capture: bool,
                        deployed: Candidate | None = None) -> Observation:
    if (work / "integrity-failure.json").is_file():
        raise GradingIssue("integrity_failed", f"Recorded integrity failure at {work}")
    if (work / "episode.json").exists():
        check_execution(work, read_json(work / "episode.json"), task, seed, deployed)
    elif (work / "settlement.json").exists() or (deployed and "policy" in deployed.definition):
        raise GradingIssue("integrity_failed", f"Missing execution binding at {work}")
    trial = Trial(**read_json(work / "result.json"))
    if (trial.task_id != task.task_id or trial.seed != seed or type(trial.quality) not in (int, float)
            or not 0 <= trial.quality <= 1 or type(trial.total_tokens) is not int or trial.total_tokens < 0
            or not isinstance(trial.metrics, dict)
            or trial.metrics.get("status", "completed") not in {"completed", "timeout"}):
        raise GradingIssue("integrity_failed", f"Invalid completed score, cost or task identity: {work}")
    proof = work / "settlement.json"
    if proof.exists():
        saved = read_json(proof)
        if (saved["result"] != digest(asdict(trial)) or saved["episode"] != file_hash(work / "episode.json")
                or (saved["trace"] is not None and (not (work / "public-trace.json").is_file()
                                                    or saved["trace"] != file_hash(work / "public-trace.json")))
                or any(not (work / p).is_file() or sha != file_hash(work / p) for p, sha in saved["receipts"].items())):
            raise GradingIssue("integrity_failed", f"Saved result or receipt differs from settlement: {work}")
    elif (work / "episode.json").is_file() and "deployed_candidate" in read_json(work / "episode.json"):
        raise GradingIssue("integrity_failed", f"Missing settlement evidence: {work}")
    return Observation(trial, tuple(read_json(work / "public-trace.json")) if capture else ())


def execution_receipts(folder: Path, prefix: str):
    for pattern in ("attempts/*/api.json", "grading/*/*/api.json"):
        for path in folder.glob(f"{prefix}/{pattern}"):
            yield attempt_receipt(path)


def confirmed_tokens(measurements: Path) -> int:
    return confirmed_usage(execution_receipts(measurements, "*/*"))


def split_confirmed_tokens(folder: Path) -> int:
    return confirmed_usage(execution_receipts(folder, "*"))


def register_settlement(seen: dict, key, path: Path, trial: Trial) -> bool:
    trace = path / "public-trace.json"
    signature = digest(asdict(trial)), file_hash(trace) if trace.exists() else None
    if key in seen:
        if seen[key] != signature:
            raise GradingIssue("integrity_failed", f"Conflicting settlements for {trial.task_id} at {path}")
        return False
    seen[key] = signature
    return True


def split_settlements(folder: Path, tasks: Sequence[TaskRecord], seed: int, deployed: Candidate,
                     *, capture: bool = False, binding: str | None = None) -> dict[str, Observation]:
    assigned = {r.task_id: r for r in tasks}
    observations = {}
    signatures = {}
    for result in sorted(folder.glob("*/result.json")):
        path = result.parent
        key = read_json(result)["task_id"]
        if key not in assigned:
            raise GradingIssue("integrity_failed", f"Unassigned task in {result}")
        if binding is not None:
            request = path / "episode.json"
            if not request.is_file() or read_json(request).get("measurement_binding") != binding:
                raise GradingIssue("integrity_failed", f"Result differs from split configuration at {path}")
        obs = settled_observation(path, assigned[key], seed, capture, deployed)
        if register_settlement(signatures, key, path, obs.trial):
            observations[key] = obs
    return observations


def evaluation_tokens(folders: set[Path]) -> int:
    seen = {}
    total = 0
    for folder in folders:
        for result in (folder / "measurements").glob("*/*/result.json"):
            path = result.parent
            trial = Trial(**read_json(result))
            if (path / "episode.json").is_file():
                request = read_json(path / "episode.json")
                task = TaskRecord.parse(request["record"])
                settled_observation(path, task, request["seed"], False)
                candidate = request.get("deployed_candidate") or Candidate(**request["candidate"]).id
                batch_file = path.parent / "batch.json"
                if batch_file.is_file():
                    batch = read_json(batch_file)
                    if (batch["candidate"] != candidate or trial.task_id not in batch["tasks"]
                            or batch["execution_seed"] != trial.seed
                            or batch.get("binding") != request.get("measurement_binding")):
                        raise GradingIssue("integrity_failed", f"Result differs from search batch at {path}")
                key = (task.benchmark, task.split, candidate, task.task_id, request["seed"],
                       request.get("measurement_binding") or digest(request["config"]))
            else:
                if (path / "settlement.json").is_file():
                    raise GradingIssue("integrity_failed", f"Missing execution binding at {path}")
                batch_file = path.parent / "batch.json"
                batch = read_json(batch_file) if batch_file.is_file() else {}
                key = (*path.parent.name.split("-", 2)[1:], batch.get("candidate"), trial.task_id,
                       trial.seed, batch.get("binding"))
            if register_settlement(seen, key, path, trial):
                total += trial.total_tokens
    return total


def search_costs(work: Path, *, confirmed_only: bool = False) -> dict[str, int]:
    sources = work / "cost-sources.json"
    folders = {work.resolve()}
    if sources.is_file():
        folders.update(Path(p).resolve() for p in read_json(sources))
    costs = {
        "improver_confirmed_tokens": confirmed_usage(
            attempt
            for folder in folders for p in (folder / "reflection").glob("*.json")
            for receipt in [reflection_receipt(p)]
            for attempt in receipt.get("attempts", [{"confirmed_total_tokens": receipt.get("counted_total_tokens") or 0}])
        ),
        "evaluation_confirmed_tokens": confirmed_usage(
            audit for p in folders for audit in execution_receipts(p / "measurements", "*/*")
        ),
    }
    if not confirmed_only:
        costs["evaluation_total_tokens"] = evaluation_tokens(folders)
    return costs


def _environment(work: Path) -> dict[str, str]:
    scratch = work / "scratch"
    scratch.mkdir()
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "PYTHONPATH": str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHON_DOTENV_DISABLED": "1",
        "TMPDIR": str(scratch),
        "XDG_CACHE_HOME": str(scratch),
        "NLTK_DATA": str(NLTK_ROOT),
        "TAU2_DATA_DIR": str(TAU_DATA),
        "APPWORLD_ROOT": str(APP_ROOT),
        "APPWORLD_CACHE": str(scratch),
        "ALFWORLD_DATA": str(ROOT / "data/resources/ALF"),
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_TELEMETRY": "False",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }


class Episodes:
    def __init__(self, pool: ApiPool, workers: ThreadPoolExecutor) -> None:
        self.pool = pool
        self.workers = workers

    def one(
        self,
        record: TaskRecord,
        config: BenchmarkConfig,
        candidate: Candidate,
        work: Path,
        seed: int,
        gate: CellGate,
        before_send: Callable[[], None],
        capture: bool,
        *,
        archive_h0: bool = False,
        measurement_binding: str | None = None,
    ) -> Observation:
        gate.check()
        before_send()
        deadline = Deadline(monotonic() + config.episode_seconds)
        identity = measurement_binding or work.relative_to(ROOT).as_posix()
        episode = digest([identity, candidate.id, record.split, record.task_id, seed])[:20]
        work.mkdir(parents=True, exist_ok=True)
        policy_id = candidate.id
        deployed = candidate
        has_execution = (work / "result.json").exists() or (work / "attempts").exists()
        if has_execution:
            if not (work / "episode.json").is_file():
                raise GradingIssue("integrity_failed", f"Missing persisted episode binding at {work}")
            check_execution(work, read_json(work / "episode.json"), record, seed, deployed)
        data = payload(record)
        if candidate.method == "HarnessMM" and "policy" in candidate.definition:
            from rsi_efficiency.methods.harnessmm.routing import route

            candidate, decision = route(candidate.definition["policy"], record, data)
            bind(work / "route.json", decision)
        interpreter = app_python() if record.benchmark == "APP" else Path(sys.executable)
        request = {
            "record": {
                "benchmark_id": record.benchmark,
                "task_id": record.task_id,
                "group_id": record.group_id,
                "split": record.split,
                "source": record.source.as_posix(),
                "source_sha256": record.source_sha256,
                "stratum": record.stratum,
            },
            "payload": data,
            "config": asdict(config),
            "candidate": asdict(candidate),
            "deployed_candidate": policy_id,
            "seed": seed,
            "model": self.pool.protocol.task_model,
            "episode": episode,
            "capture": capture,
            "archive_h0": archive_h0,
            "measurement_binding": measurement_binding,
        }
        binding = {k: v for k, v in request.items() if k != "payload"}
        if "policy" in deployed.definition and deployed.method == "HarnessMM":
            binding["frozen_policy"] = deployed.definition["policy"]
        bind(work / "episode.json", binding)
        check_execution(work, binding, record, seed, deployed)
        if (work / "integrity-failure.json").is_file():
            raise GradingIssue("integrity_failed", f"Recorded integrity failure: {work}")
        if not (work / "result.json").is_file():
            if record.benchmark == "TAU" and (any(work.glob("attempts/*/grade-ready.json"))
                    or any(work.glob("attempts/*/trajectory.json"))):
                recover_trajectory(work)
            if (work / "grading-request.json").is_file():
                try:
                    self.regrade(work)
                except ApiFailure as error:
                    raise GradingIssue("pending_evaluation", str(error)) from error
        if (work / "result.json").is_file():
            observed = settled_observation(work, record, seed, capture, deployed)
            return Observation(observed.trial, ()) if archive_h0 else observed
        previous_attempt = max((int(p.name) for p in (work / "attempts").glob("[0-9]*") if p.is_dir()), default=0)

        winning_receipt = None

        def execute(attempt: Attempt, number: int) -> Observation:
            nonlocal winning_receipt
            number += previous_attempt
            attempt_work = work / "attempts" / f"{number:04d}"
            attempt_work.mkdir(parents=True)
            winning_receipt = attempt_work / "api.json"
            trajectory = attempt_work / "trajectory.json"

            def persist():
                receipt = attempt.audit()
                if (work / "grading-request.json").exists():
                    receipt.update(status="completed", counted_total_tokens=receipt["confirmed_total_tokens"])
                atomic_json(attempt_work / "api.json", receipt)

            attempt.persist = persist
            attempt.receipt_directory = attempt_work / "dispatches"
            persist()
            if record.benchmark == "TAU":
                # TAU writes the original trajectory before its first evaluator call.
                attempt.retain_on_failure = lambda failure: failure.role == "evaluator" and trajectory.is_file()

            def save_grading_request(detail: str, *, api_failure: ApiFailure | None = None) -> None:
                saved = work / "grading-request.json"
                marker = {
                    **(read_json(saved) if saved.is_file() else {}),
                    "attempt": number, "trajectory_sha256": file_hash(trajectory),
                    "request": binding, "detail": detail,
                }
                if api_failure is not None:
                    marker["api_failure"] = api_failure.record()
                atomic_json(work / "grading-request.json", marker)

            try:
                return self._run_attempt(interpreter, request, record, attempt, before_send, attempt_work, deadline)
            except ApiFailure as error:
                if not attempt.finished:
                    raise
                pending = _GradingApiFailure(error)
                save_grading_request(str(pending), api_failure=error)
                raise pending from error
            except GradingIssue as error:
                if error.status == "pending_evaluation":
                    save_grading_request(str(error))
                else:
                    atomic_json(work / "integrity-failure.json", {"attempt": number, "detail": str(error)})
                raise

        def audit(number: int, receipt: dict) -> None:
            if (work / "grading-request.json").exists():
                receipt.update(status="completed", counted_total_tokens=receipt["confirmed_total_tokens"])
            atomic_json(work / "attempts" / f"{previous_attempt + number:04d}" / "api.json", receipt)

        try:
            observation = self.pool.run_attempts(gate, "task", execute, audit)
        except ApiFailure as error:
            atomic_json(work / "failure.json", error.record())
            raise
        except InvalidCandidate as error:
            atomic_json(work / "invalid-candidate.json", error.record())
            raise
        if capture:
            atomic_json(work / "public-trace.json", observation.trace)
        publish_trial(work, observation.trial, [winning_receipt], capture)
        if record.benchmark == "TAU":
            (work / "grading-request.json").unlink(missing_ok=True)
            # The scored simulation contains the full transcript; pending attempts keep their original snapshot.
            for artifact in ("trajectory.json", "dialogue-trace.json"):
                for path in work.glob(f"attempts/*/{artifact}"):
                    if (path.parent / "simulation.json").is_file():
                        path.unlink()
        # A static baseline batch only needs the scores in memory once the trace is published.
        return Observation(observation.trial, ()) if archive_h0 else observation

    def regrade(self, work: Path, *, retry: Retry | None = None) -> Trial:
        """Re-evaluate one saved TAU trajectory and settle the combined per-episode receipts."""
        marker = work / "grading-request.json"
        if not marker.is_file() and (work / "result.json").is_file():
            request = read_json(work / "episode.json")
            return settled_observation(work, TaskRecord.parse(request["record"]), request["seed"], False).trial
        with marker.open("r+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (work / "integrity-failure.json").exists():
                raise GradingIssue("integrity_failed", "Recorded replay integrity failure")
            binding = json.load(lock)
            if (work / "result.json").is_file():
                request = binding["request"]
                if read_json(work / "episode.json") != request:
                    raise GradingIssue("integrity_failed", "Grading request differs from original episode")
                return settled_observation(work, TaskRecord.parse(request["record"]), request["seed"], False).trial
            original = work / "attempts" / f"{binding['attempt']:04d}"
            trajectory = original / "trajectory.json"
            if not trajectory.is_file() or file_hash(trajectory) != binding["trajectory_sha256"]:
                raise GradingIssue("integrity_failed", "Recorded trajectory checksum mismatch")
            for name, sha in binding.get("artifacts", {}).items():
                if not (original / name).is_file() or file_hash(original / name) != sha:
                    raise GradingIssue("integrity_failed", f"Changed grading artifact: {name}")
            request = binding["request"]
            if not (work / "episode.json").exists() and "deployed_candidate" not in request:
                # Legacy grading requests contain the original episode binding.
                atomic_json(work / "episode.json", request)
            if not (work / "episode.json").is_file() or request != read_json(work / "episode.json"):
                raise GradingIssue("integrity_failed", "Grading request differs from original episode")
            record = TaskRecord.parse(request["record"])
            check_execution(work, request, record, request["seed"])
            if "episode" in request:
                check_trajectory(request, read_json(trajectory))
            if record.benchmark != "TAU" or request["model"] != self.pool.protocol.task_model:
                raise ValueError("Grade-only replay requires the bound TAU task model")
            replay = {
                **request, "payload": payload(record), "candidate": asdict(H0),
                "recorded": read_json(trajectory), "capture": False,
            }
            if not (original / "api.json").is_file():
                raise GradingIssue("integrity_failed", "Original trajectory receipt is missing")
            def checked_receipt(path: Path) -> dict:
                if not path.is_file():
                    raise GradingIssue("integrity_failed", f"Incomplete grading receipts at {path}")
                receipt = attempt_receipt(path, materialize=True)
                if pending := receipt.get("inflight"):
                    identifier = pending.get("dispatch_id")
                    status = "pending_evaluation" if identifier else "integrity_failed"
                    raise GradingIssue(status, f"Unreconciled TAU grader dispatch {identifier or ''} at {path}")
                return receipt

            cost = checked_receipt(original / "api.json")
            if ("dialogue_sha256" in binding and
                    digest(cost["calls"][:binding["dialogue_calls"]]) != binding["dialogue_sha256"]):
                raise GradingIssue("integrity_failed", "Unreconciled TAU grader call or changed dialogue receipt")
            if cost["status"] != "completed":
                raise GradingIssue("integrity_failed", "Original trajectory has no settled receipt")
            grades = work / "grading"
            grades.mkdir(exist_ok=True)
            prior = sorted(grades.iterdir())
            for grade in prior:
                for prior_attempt in grade.iterdir():
                    if prior_attempt.is_dir():
                        checked_receipt(prior_attempt / "api.json")
            scored = work / "scored-grade.json"
            grade_binding = digest([request, binding["trajectory_sha256"]])
            if scored.is_file():
                saved = read_json(scored)
                receipt_file = grades / saved["receipt"] / "api.json"
                if (saved["binding"] != grade_binding or not receipt_file.is_file()
                        or file_hash(receipt_file) != saved["receipt_sha256"]):
                    raise GradingIssue("integrity_failed", "Saved grade differs from its original receipt")
                outcome = Observation(Trial(**saved["trial"]), ())
            else:
                folder = grades / f"{len(prior) + 1:04d}"
                folder.mkdir()
                gate = CellGate()
                deadline = Deadline(monotonic() + request["config"]["episode_seconds"])

                def execute(attempt: Attempt, number: int) -> Observation:
                    attempt_work = folder / f"{number:04d}"
                    attempt_work.mkdir()
                    attempt.receipt_directory = attempt_work / "dispatches"
                    attempt.retain_on_failure = lambda failure: failure.outcome_unknown
                    attempt.persist = lambda: atomic_json(attempt_work / "api.json", attempt.audit())
                    attempt.persist()
                    result = self._run_attempt(
                        Path(sys.executable), replay, record, attempt, gate.check, attempt_work, deadline
                    )
                    atomic_json(attempt_work / "api.json", attempt.audit())
                    atomic_json(scored, {"binding": grade_binding, "trial": asdict(result.trial),
                                         "receipt": str(attempt_work.relative_to(grades)),
                                         "receipt_sha256": file_hash(attempt_work / "api.json")})
                    return result

                started = monotonic()
                try:
                    outcome = self.pool.run_attempts(
                        gate, "task", execute,
                        lambda n, audit: atomic_json(folder / f"{n:04d}" / "api.json", audit),
                        **({"retry": retry} if retry is not None else {}),
                    )
                except ApiFailure as error:
                    atomic_json(folder / "status.json", {"status": "pending_evaluation", "api_failure": error.record()})
                    if error.failure.outcome_unknown:
                        raise GradingIssue("pending_evaluation", f"Unreconciled TAU grader dispatch at {folder}") from error
                    raise
                except GradingIssue as error:
                    atomic_json(folder / "status.json", {"status": error.status, "detail": str(error)})
                    if error.status == "integrity_failed":
                        atomic_json(work / "integrity-failure.json", {"detail": str(error)})
                    raise
                finally:
                    atomic_json(folder / "timing.json", {"wall_seconds": monotonic() - started})
            receipts = [cost, *(checked_receipt(p) for p in sorted(grades.glob("*/*/api.json")))]
            calls = []
            dispatched = set()
            for receipt in receipts:
                for call in receipt["calls"]:
                    identifier = call.get("dispatch_id")
                    if identifier is not None:
                        if identifier in dispatched:
                            continue
                        dispatched.add(identifier)
                    if call["usage"] is not None:
                        confirmed = call["usage"]["counts"].get("total_tokens", 0)
                        calls.append({**{k: v for k, v in call.items() if k != "usage"}, "total_tokens": confirmed})
            actor_metrics = original / "actor-metrics.json"
            dialogue = read_json(actor_metrics) if actor_metrics.exists() else {}
            trial = replace(
                outcome.trial, total_tokens=confirmed_usage(receipts),
                metrics={**outcome.trial.metrics, **dialogue, "model_calls": len(calls), "calls": calls, "regraded": True},
            )
            if request["capture"]:
                atomic_json(work / "public-trace.json", read_json(original / "dialogue-trace.json"))
            publish_trial(work, trial, [original / "api.json", *sorted(grades.glob("*/*/api.json"))], request["capture"])
            scored.unlink(missing_ok=True)
            return trial

    def _run_attempt(
        self,
        interpreter: Path,
        request: dict,
        record: TaskRecord,
        attempt: Attempt,
        before_send: Callable[[], None],
        work: Path,
        deadline: Deadline,
    ) -> Observation:
        with (work / "native.log").open("wb") as log:
            process = subprocess.Popen(
                [str(interpreter), "-B", "-m", "rsi_efficiency.worker"],
                cwd=work,
                env=_environment(work),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                start_new_session=True,
            )
            try:
                return self._communicate(process, request, record, attempt, before_send, work, deadline)
            finally:
                if not attempt.finished:
                    self._kill_worker(process)
                process.stdin.close()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self._kill_worker(process)
                    process.wait()
                finally:
                    process.stdout.close()

    @staticmethod
    def _kill_worker(process: subprocess.Popen) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _communicate(
        self,
        process: subprocess.Popen,
        request: dict,
        record: TaskRecord,
        attempt: Attempt,
        before_send: Callable[[], None],
        work: Path,
        deadline: Deadline,
    ) -> Observation:
        events = []
        workflow_decisions = []

        def send(row: dict) -> None:
            process.stdin.write(json.dumps(row, ensure_ascii=True, allow_nan=False).encode() + b"\n")
            process.stdin.flush()

        def next_message() -> dict:
            while True:
                remaining = deadline.remaining()
                ready, _, _ = select.select([process.stdout, attempt.socket], [], [], min(0.25, remaining))
                if attempt.socket in ready:
                    attempt.check_abort()
                if process.stdout in ready:
                    line = process.stdout.readline()
                    if not line:
                        raise EpisodeError(
                            f"Native {record.benchmark} worker exited for {record.task_id}; see {work / 'native.log'}"
                        )
                    row = json.loads(line)
                    deadline.remaining()
                    return row
                attempt.gate.check()

        try:
            before_send()
            deadline.remaining()
            send(request)
            while True:
                row = next_message()
                if row["type"] == "grading_ready":
                    if record.benchmark != "TAU" or "recorded" in request:
                        raise EpisodeError("Unexpected grading preparation")
                    episode = work.parents[1]
                    check_trajectory(request, row["trajectory"])
                    receipt = attempt.audit()
                    receipt.update(status="completed", counted_total_tokens=receipt["confirmed_total_tokens"])
                    atomic_json(work / "api.json", receipt)
                    artifacts = {p.name: file_hash(p) for name in ("actor-metrics.json", "dialogue-trace.json")
                                 if (p := work / name).exists()}
                    atomic_json(work / "grade-ready.json", {
                        "artifacts": artifacts,
                        "request": read_json(episode / "episode.json"), "attempt": int(work.name),
                        "trajectory": row["trajectory"], "receipt_sha256": digest(receipt),
                    })
                    recover_trajectory(episode)
                    send({})
                    continue
                if row["type"] == "trace_event":
                    events.append(row["event"])
                    if "aflow_decisions" in row:
                        workflow_decisions = row["aflow_decisions"]
                    send({})
                    continue
                if row["type"] == "result":
                    evaluation = row["evaluation"]
                    score = float(evaluation["quality"])
                    if not 0 <= score <= 1:
                        raise EpisodeError(f"Official score outside [0, 1] for {record.task_id}")
                    metrics = {**evaluation["metrics"], "status": "completed"}
                    answer = row["answer"]
                    trace = tuple(events) if request["capture"] else tuple(row["trace"])
                    attempt.finish()
                    break
                if row["type"] in {"pending_evaluation", "integrity_failed"}:
                    attempt.finish()
                    raise GradingIssue(row["type"], row["error"])
                if row["type"] == "invalid_candidate":
                    raise InvalidCandidate(
                        row["error"], candidate_id=Candidate(**request["candidate"]).id,
                        task_id=record.task_id,
                    )
                if row["type"] != "completion":
                    raise EpisodeError(f"Unknown message from native {record.benchmark} worker")
                if "recorded" in request and row["role"] != "evaluator":
                    raise EpisodeError("Dialogue model request during a grade-only replay")
                reply = attempt.complete(
                    row["role"],
                    row["messages"],
                    row["parameters"],
                    before_send,
                    stage=row["stage"],
                    deadline=deadline,
                )
                deadline.remaining()
                send(reply.worker_reply())
        except ApiFailure:
            if attempt.finished:
                self._kill_worker(process)
            raise
        except EpisodeExpired:
            attempt.finish(expired=True)
            self._kill_worker(process)
            if (work / "trajectory.json").exists() or "recorded" in request:
                raise GradingIssue("pending_evaluation", "Official grading deadline expired")
            score, answer, trace = 0.0, None, tuple(events)
            metrics = {"status": "timeout"}
            if request["candidate"]["method"] == "AFlow":
                metrics["aflow_decisions"] = workflow_decisions

        metrics.update(
            model_calls=len(attempt.calls),
            calls=[{key: value for key, value in call.items() if key != "usage"} for call in attempt.calls],
        )
        trial = Trial(record.task_id, request["seed"], score, attempt.confirmed_total_tokens, answer, metrics)
        return Observation(trial, trace)

    def batch(
        self,
        records: Sequence[TaskRecord],
        config: BenchmarkConfig,
        candidate: Candidate,
        work: Path,
        seed: int,
        gate: CellGate,
        before_send: Callable[[], None],
        capture: bool,
        window: int,
        *,
        archive_h0: bool = False,
        continue_invalid: bool = False,
        completed: Callable[[TaskRecord, Path, Observation], None] | None = None,
        measurement_binding: str | None = None,
    ) -> list[Observation]:
        outstanding: dict[Future, int] = {}
        existing = {}
        if records and work.name == records[0].split:
            existing = split_settlements(work, records, seed, candidate, capture=capture and not archive_h0,
                                        binding=measurement_binding)
        results = {i: existing[r.task_id] for i, r in enumerate(records) if r.task_id in existing}
        ungraded: dict[int, ApiFailure | None] = {}
        invalid: InvalidCandidate | None = None
        pending = ((i, r) for i, r in enumerate(records) if i not in results)

        def episode_folder(index: int) -> Path:
            return work / f"{index + 1:04d}-{digest(records[index].task_id)[:10]}"

        def settle(index: int, observation: Observation) -> None:
            results[index] = observation
            if completed is not None:
                completed(records[index], episode_folder(index), observation)

        def add() -> None:
            gate.check()
            before_send()
            next_task = next(pending, None)
            if next_task is not None:
                index, record = next_task
                future = self.workers.submit(
                    self.one, record, config, candidate, episode_folder(index), seed, gate, before_send, capture,
                    archive_h0=archive_h0,
                    measurement_binding=measurement_binding,
                )
                outstanding[future] = index

        try:
            for _ in range(min(window, len(records))):
                add()
            while outstanding:
                done, _ = wait(outstanding, return_when=FIRST_COMPLETED)
                for future in done:
                    index = outstanding.pop(future)
                    if future.cancelled():
                        continue
                    try:
                        settle(index, future.result())
                    except InvalidCandidate as error:
                        invalid = error
                        atomic_json(
                            episode_folder(index) / "invalid-candidate.json",
                            error.record(),
                        )
                    except GradingIssue as error:
                        if error.status != "pending_evaluation":
                            raise
                        ungraded[index] = error.api_failure if isinstance(error, _GradingApiFailure) else None
                    except EpisodeError as error:
                        record = records[index]
                        atomic_json(
                            episode_folder(index) / "execution-error.json",
                            {"status": "execution_error", "candidate": candidate.id,
                             "task_id": record.task_id, "split": record.split,
                             "error": type(error).__name__, "detail": str(error)},
                        )
                        raise
                if invalid is None or continue_invalid:
                    for _ in done:
                        add()
                else:
                    # Drain active episodes before classifying an invalid candidate. An
                    # infrastructure or grading failure on a sibling interrupts the round.
                    for future in outstanding:
                        future.cancel()
        finally:
            for future in outstanding:
                future.cancel()
            if outstanding:
                wait(outstanding)
        gate.check()
        # Give the other dialogues their normal dispatch window before retrying official scores.
        for index, failure in sorted(ungraded.items()):
            if failure is None or failure.failure.outcome_unknown:
                continue
            retry = Retry()
            if not retry.advance(failure) and failure.failure.kind != "unavailable":
                continue
            before_send()
            folder = episode_folder(index)
            try:
                trial = self.workers.submit(self.regrade, folder, retry=retry).result()
            except ApiFailure:
                continue
            except GradingIssue as error:
                if error.status != "pending_evaluation":
                    raise
                continue
            trace = tuple(read_json(folder / "public-trace.json")) if capture and not archive_h0 else ()
            settle(index, Observation(trial, trace))
            del ungraded[index]
        gate.check()
        if ungraded:
            missing = sorted(records[index].task_id for index in ungraded)
            raise GradingIssue("pending_evaluation", "Missing official scores for " + ", ".join(missing))
        if invalid is not None:
            raise invalid
        if records and work.name == records[0].split and measurement_binding is not None:
            settled = split_settlements(work, records, seed, candidate, capture=capture and not archive_h0,
                                        binding=measurement_binding)
            if len(settled) != len(records):
                raise GradingIssue("integrity_failed", f"Missing final settlement at {work}")
            return [settled[r.task_id] for r in records]
        return [results[index] for index in range(len(records))]
