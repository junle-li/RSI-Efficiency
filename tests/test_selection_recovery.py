"""Frozen selection and partial evolve recovery using real batch scheduling, no API."""

import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from shutil import copytree
from time import time
from types import SimpleNamespace

import pytest

from rsi_efficiency.api import CellGate
from rsi_efficiency.catalog import payload
from rsi_efficiency.common import ROOT, atomic_json, file_hash, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.episodes import (
    EpisodeError,
    Episodes,
    InvalidCandidate,
    SelectionIncomplete,
    publish_trial,
)
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.ace import Cursor, _restore, _save
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.harnessmm.routing import route
from rsi_efficiency.protocol import Cell, load_protocol
from rsi_efficiency.search import Search


def search_at(work: Path, runner: Episodes, method: str = "ACE", group: str = "S02", domain: str = "IFB") -> Search:
    protocol = load_protocol()
    search = Search(Cell(method, domain), protocol.seeds[group], protocol, None, CellGate(), runner, work, 1)
    search.archive_paths = {}
    return search


class Replay:
    def __init__(self) -> None:
        self.calls = Counter()
        self.failures = {}

    def one(self, task, config, candidate, work, seed, gate, before_send, capture, **kwargs):
        deployment = {}
        if candidate.method == "HarnessMM" and "policy" in candidate.definition:
            policy = candidate.definition["policy"]
            deployment = {"deployed_candidate": candidate.id, "frozen_policy": policy}
            candidate, decision = route(policy, task, payload(task))
            atomic_json(work / "route.json", decision)
        self.calls[candidate.id, task.task_id] += 1
        atomic_json(work / "episode.json", {
            "record": {
                "benchmark_id": task.benchmark, "task_id": task.task_id, "group_id": task.group_id,
                "split": task.split, "source": str(task.source), "source_sha256": task.source_sha256,
                "stratum": task.stratum,
            },
            "candidate": asdict(candidate), "config": asdict(config), "model": load_protocol().task_model,
            "seed": seed, "capture": capture, "measurement_binding": kwargs["measurement_binding"], **deployment,
        })
        atomic_json(work / "attempts/0001/api.json", {"confirmed_total_tokens": 10})
        if error := self.failures.get((candidate.id, task.task_id)):
            raise error
        cost = 100 if candidate == H0 else 80
        trial = Trial(task.task_id, seed, 1, cost, None, {
            "status": "completed", "tokens_by_role": {"task": cost, "environment": 0, "evaluator": 0},
        })
        atomic_json(work / "public-trace.json", [])
        if deployment:
            receipt = work / "attempts/0001/api.json"
            atomic_json(receipt, {"status": "completed", "calls": [], "confirmed_total_tokens": cost})
            publish_trial(work, trial, [receipt], capture)
        else:
            atomic_json(work / "result.json", asdict(trial))
        return Observation(trial, ())


@pytest.fixture
def replay():
    data = Replay()
    with ThreadPoolExecutor(2) as workers:
        runner = Episodes(None, workers)
        runner.one = data.one
        yield data, runner


def freeze(search, candidates):
    for candidate in candidates:
        search.propose(candidate)
        search.nominate(candidate)
    for _ in range(6):
        search.finish_round(False)
    search.stop_reason = "no_improvement"
    _save(search, Cursor(parent=candidates[0]))


def test_first_candidate_error_does_not_skip_remaining_selection_or_publish_fallback(tmp_path, monkeypatch, replay):
    data, runner = replay
    search = search_at(tmp_path / "first", runner)
    candidates = [Candidate("ACE", {"bullets": [f"Brief {i}"]}) for i in range(2)]
    task = search.selection[0]
    data.failures[candidates[0].id, task.task_id] = InvalidCandidate(
        "unseen branch", candidate_id=candidates[0].id, task_id=task.task_id
    )
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s, **kw: freeze(s, candidates))
    with pytest.raises(SelectionIncomplete):
        search.run()
    assert sum(data.calls.values()) == 54 * 3
    assert len(search.selection_paths) == 54 * 3 - 1
    assert not (search.work / "deployment.json").exists()
    assert read_json(search.work / "search.json")["best_candidate"] is None
    state = read_json(search.work / "selection-state.json")
    assert state["missing"] == {candidates[0].id: [task.task_id]}
    assert read_json(next((search.work / "measurements").glob("*/*/invalid-candidate.json")))["task_id"] == task.task_id
    del data.failures[candidates[0].id, task.task_id]
    resumed = search_at(tmp_path / "resumed", runner)
    _restore(resumed, search.work / "ace/checkpoint.json")
    resumed._deploy()
    assert sum(data.calls.values()) == 54 * 3 + 1
    assert read_json(resumed.work / "deployment.json")["fallback_h0"] is False


@pytest.mark.parametrize("completed_candidate_tasks", [0, 17, 54])
def test_ace_restores_full_h0_and_full_or_partial_candidate_without_new_evolve(tmp_path, monkeypatch, replay, completed_candidate_tasks):
    data, runner = replay
    original = search_at(tmp_path / "original", runner)
    candidate = Candidate("ACE", {"bullets": ["Brief"]})
    freeze(original, [candidate])
    atomic_json(original.work / "shortlist.json", {
        "binding": original.measurement_binding(), "definitions": [asdict(candidate)],
        "candidates": [candidate.id], "stop_reason": "no_improvement", "rounds": 6,
    })
    original.select(H0)
    if completed_candidate_tasks:
        original.observe(candidate, original.selection[:completed_candidate_tasks], "selection", capture=False)
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    for i in range(3):
        resumed = search_at(tmp_path / f"resume-{i}", runner)
        assert resumed.run(checkpoint=original.work / "ace/checkpoint.json") == candidate
        assert resumed.rounds == 6 and resumed.no_improvement == 6
        assert len(resumed.measurements[H0.id].observations) == 54
        assert len(resumed.measurements[candidate.id].observations) == 54
        assert all(count == 1 for count in data.calls.values())
        assert len(data.calls) == 108
        assert resumed.record["evaluation_confirmed_tokens"] == 1080
        original = resumed


def test_partial_evolve_failure_reuses_successes_even_without_batch_manifest(tmp_path, replay):
    data, runner = replay
    original = search_at(tmp_path / "original", runner, method="RRSI", group="S01", domain="APP")
    candidate = Candidate("RRSI", {"code": {"instruction": "Brief"}})
    tasks = original.train[:3]
    data.failures[candidate.id, tasks[2].task_id] = InvalidCandidate(
        "bad parent branch", candidate_id=candidate.id, task_id=tasks[2].task_id
    )
    for i in range(2):
        child = Candidate("RRSI", {"code": {"instruction": f"Brief variant {i}"}})
        with pytest.raises(InvalidCandidate) as failure:
            original.compare(candidate, child, tasks, stage="m")
        assert failure.value.role == "parent" and failure.value.stage == "m"
        assert not any(key[0] == child.id for key in data.calls)
    assert [data.calls[candidate.id, t.task_id] for t in tasks] == [1, 1, 2]
    for path in (original.work / "measurements").glob("*/batch.json"):
        path.unlink()
    resumed = search_at(tmp_path / "resumed", runner, method="RRSI", group="S01", domain="APP")
    resumed.restore_evolve(original.work)
    del data.failures[candidate.id, tasks[2].task_id]
    assert len(resumed.evolve(candidate, tasks).observations) == 3
    assert [data.calls[candidate.id, t.task_id] for t in tasks] == [1, 1, 3]
    # Valid identity, but incompatible execution configuration cannot reuse a score.
    episode = next((original.work / "measurements").glob("*/*/result.json")).with_name("episode.json")
    binding = read_json(episode)
    binding["seed"] = 999
    atomic_json(episode, binding)
    with pytest.raises(ValueError, match="binding"):
        search_at(tmp_path / "wrong", runner, method="RRSI", group="S01", domain="APP").restore_evolve(original.work)


def test_environment_interrupt_preserves_partial_selection_for_resume(tmp_path, monkeypatch, replay):
    data, runner = replay
    search = search_at(tmp_path / "first", runner)
    candidate = Candidate("ACE", {"bullets": ["Brief"]})
    task = search.selection[7]
    data.failures[candidate.id, task.task_id] = EpisodeError("environment unavailable")
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s, **kw: freeze(s, [candidate]))
    with pytest.raises(EpisodeError):
        search.run()
    assert len(search.selection_paths) == 61
    assert not (search.work / "deployment.json").exists()
    del data.failures[candidate.id, task.task_id]
    resumed = search_at(tmp_path / "resumed", runner)
    _restore(resumed, search.work / "ace/checkpoint.json")
    resumed._deploy()
    assert sum(data.calls.values()) == 109
    assert resumed.no_improvement == 6


def test_run_cell_never_starts_test_for_incomplete_selection(tmp_path, monkeypatch):
    from rsi_efficiency.run import run_cell

    def incomplete(search, **kwargs):
        raise SelectionIncomplete("missing official score")

    monkeypatch.setattr(Search, "run", incomplete)
    monkeypatch.setattr("rsi_efficiency.run.binding", lambda _: {})
    runner = SimpleNamespace(batch=lambda *a, **kw: pytest.fail("formal test was dispatched"))
    summary = run_cell(Cell("ACE", "IFB"), "S02", tmp_path, load_protocol(), None, runner,
                       {"sha256": "replay", "commit": "replay"}, 1)
    assert summary["status"] == "selection_incomplete"
    assert not (tmp_path / "S02/ACE/IFB/selected.json").exists()


def test_frozen_selection_resumes_in_place_without_running_optimizer(tmp_path, monkeypatch, replay):
    data, runner = replay
    search = search_at(tmp_path, runner, method="AFlow", group="S01")
    from rsi_efficiency.methods.aflow.search import root_graph

    candidate = root_graph("IFB")
    task = search.selection[1]
    data.failures[candidate.id, task.task_id] = InvalidCandidate(
        "uncovered branch", candidate_id=candidate.id, task_id=task.task_id
    )
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s: freeze(s, [candidate]))
    with pytest.raises(SelectionIncomplete):
        search.run()
    del data.failures[candidate.id, task.task_id]
    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s: pytest.fail("evolve after freeze"))
    for _ in range(2):
        resumed = search_at(tmp_path, runner, method="AFlow", group="S01")
        assert resumed.run() == candidate
        assert sum(data.calls.values()) == 109
        assert resumed.no_improvement == 6 and resumed.budget.proposals == {candidate.id}
        assert resumed.record["evaluation_confirmed_tokens"] == 1090
        assert read_json(tmp_path / "selection-state.json")["phase"] == "deployed"


@pytest.mark.parametrize("status", ["pending_evaluation", "integrity_failed"])
@pytest.mark.parametrize("split", ["evolve", "selection"])
def test_ace_tau_resume_settles_original_trajectory_or_blocks_without_new_dialogue(
    tmp_path, monkeypatch, replay, status, split,
):
    data, runner = replay
    monkeypatch.setattr("rsi_efficiency.episodes.payload", lambda task: {"id": task.task_id})
    original = search_at(tmp_path / "original", runner, group="S01", domain="TAU")
    candidate = Candidate("ACE", {"bullets": ["Brief"]})
    task = (original.train if split == "evolve" else original.selection)[0]
    identity = candidate.id, task.task_id
    data.failures[identity] = GradingIssue(status, "original dialogue requires settlement")
    native = data.one
    recorded = []

    def interrupted(row, config, arm, work, *args, **kwargs):
        try:
            return native(row, config, arm, work, *args, **kwargs)
        except GradingIssue:
            recorded.append(work)
            request = read_json(work / "episode.json")
            atomic_json(work / "attempts/0001/trajectory.json", {"original_dialogue": "do not replace"})
            atomic_json(work / "attempts/0001/dialogue-trace.json", [])
            atomic_json(work / "attempts/0001/api.json", {"status": "completed", "confirmed_total_tokens": 100, "calls": [
                {"role": "task", "stage": "agent_response", "usage": {"counts": {"total_tokens": 100}}},
            ]})
            if status == "pending_evaluation":
                atomic_json(work / "grading-request.json", {
                    "attempt": 1, "request": request,
                    "trajectory_sha256": file_hash(work / "attempts/0001/trajectory.json"),
                })
            else:
                atomic_json(work / "integrity-failure.json", {"attempt": 1, "detail": "original failure"})
            raise

    runner.one = interrupted
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s, **kw: freeze(s, [candidate]))
    if split == "selection":
        with pytest.raises(GradingIssue):
            original.run()
    else:
        original.propose(candidate)
        _save(original, Cursor(parent=candidate))
        with pytest.raises(GradingIssue):
            original.evolve(candidate, [task])
    (episode,) = recorded
    # Exercise episode discovery even when interruption left no batch manifest.
    (episode.parent / "batch.json").unlink()
    original_digest = file_hash(episode / "attempts/0001/trajectory.json")
    grading_calls = []

    def grade(gate, role, execute, audit):
        grading_calls.append(role)
        assert file_hash(episode / "attempts/0001/trajectory.json") == original_digest
        audit(1, {"status": "completed", "confirmed_total_tokens": 20, "calls": [
            {"role": "evaluator", "stage": "grading", "usage": {"counts": {"total_tokens": 20}}},
        ]})
        return Observation(Trial(task.task_id, 101, 1, 20, None, {}), ())

    runner.pool = SimpleNamespace(protocol=original.protocol, run_attempts=grade)

    def no_replacement(row, config, arm, *args, **kwargs):
        assert (arm.id, row.task_id) != identity, "A fresh dialogue replaced the saved original"
        return native(row, config, arm, *args, **kwargs)

    runner.one = no_replacement
    checkpoint = original.work / "ace/checkpoint.json"
    for index in range(2):
        resumed = search_at(tmp_path / f"resumed-{index}", runner, group="S01", domain="TAU")
        if split == "selection":
            # Restore through the real ACE optimizer, which must skip evolve.
            from rsi_efficiency.methods.ace import optimize

            monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: optimize)
            def action():
                return resumed.run(checkpoint=checkpoint)
        else:
            _restore(resumed, checkpoint)
            def action():
                return resumed.evolve(candidate, [task])
        if status == "pending_evaluation":
            result = action()
            if split == "selection":
                assert result == candidate
            else:
                assert result.observations[0].trial.total_tokens == 120
            assert read_json(episode / "result.json")["total_tokens"] == 120
            assert grading_calls == ["task"]
        else:
            with pytest.raises(GradingIssue) as error:
                action()
            assert error.value.status == "integrity_failed" and not grading_calls
            assert not (resumed.work / "deployment.json").exists()
        assert data.calls[identity] == 1
        if split == "selection":
            checkpoint = resumed.work / "ace/checkpoint.json"


@pytest.mark.parametrize("split", ["evolve", "selection"])
def test_resume_checks_every_result_directory_in_the_assigned_batch(tmp_path, replay, split):
    data, runner = replay
    source = search_at(tmp_path / "source", runner)
    candidate = Candidate("ACE", {"bullets": ["Brief"]})
    task = (source.train if split == "evolve" else source.selection)[0]
    source.observe(candidate, [task], split)
    result = next(source.work.glob("measurements/*/*/result.json"))
    duplicate = result.parent.with_name("additional-settlement")
    copytree(result.parent, duplicate)
    def restore():
        search = search_at(tmp_path / "resumed", runner)
        (search.restore_evolve if split == "evolve" else search.restore_selection)(source.work)
        return search.evolve_paths if split == "evolve" else search.selection_paths
    assert restore() == {(candidate.id, task.task_id): result.parent}
    atomic_json(duplicate / "result.json", {**read_json(result), "quality": 0.0})
    with pytest.raises(GradingIssue, match="Conflicting settlements"):
        restore()
    assert sum(data.calls.values()) == 1


def test_original_unsettled_episode_precedes_later_score_even_without_its_batch_manifest(tmp_path, replay):
    data, runner = replay
    source = search_at(tmp_path / "source", runner, group="S01", domain="TAU")
    candidate = Candidate("ACE", {"bullets": ["Brief"]})
    task = source.train[0]
    source.observe(candidate, [task])
    first = source.evolve_paths[candidate.id, task.task_id]
    # Reconstruct the state left by the old recovery bug in isolated data: an
    # unresolved original followed by a scored replacement dialogue.
    (first / "result.json").unlink()
    (first.parent / "batch.json").unlink()
    atomic_json(first / "integrity-failure.json", {"detail": "original execution failed integrity"})
    source.observe(candidate, [task])
    resumed = search_at(tmp_path / "resumed", runner, group="S01", domain="TAU")
    resumed.restore_evolve(source.work)
    assert resumed.evolve_paths[candidate.id, task.task_id] == first
    with pytest.raises(GradingIssue) as failure:
        resumed.evolve(candidate, [task])
    assert failure.value.status == "integrity_failed"
    assert data.calls[candidate.id, task.task_id] == 2


def routed_tau_candidate(search):
    from rsi_efficiency.catalog import payload
    from rsi_efficiency.methods.harnessmm.controller import Router
    from rsi_efficiency.methods.harnessmm.routing import public_features, source_hashes
    from rsi_efficiency.methods.harnessmm.search import control

    task = next(row for row in search.selection if row.stratum == "airline")
    public = public_features(task, payload(task))
    head = Router(("airline",), 0.0, (0.0,) * len(public.values), 0.0)
    policy = head.freeze(control("TAU"), {"sources": source_hashes("TAU")})
    return Candidate("HarnessMM", {"policy": policy})


@pytest.mark.usefixtures("router_inputs")
def test_harnessmm_missing_selection_uses_execution_arm_and_reuses_h0(tmp_path, monkeypatch, replay):
    data, runner = replay
    original = search_at(tmp_path / "original", runner, method="HarnessMM", group="S01", domain="TAU")
    candidate = routed_tau_candidate(original)
    routes = original._selection_routes(candidate)
    active = [task for task in original.selection if routes[task.task_id] != H0.id]
    assert len(active) == 10 and len(routes) == 30
    failure_key = routes[active[0].task_id], active[0].task_id
    data.failures[failure_key] = InvalidCandidate(
        "callback branch", candidate_id=failure_key[0], task_id=failure_key[1],
    )
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s: freeze(s, [candidate]))
    with pytest.raises(SelectionIncomplete):
        original.run()
    state = read_json(original.work / "selection-state.json")
    assert state["missing"] == {candidate.id: [failure_key[1]]}
    assert sum(data.calls.values()) == 40
    assert not (original.work / "deployment.json").exists()
    del data.failures[failure_key]
    resumed = search_at(tmp_path / "resumed", runner, method="HarnessMM", group="S01", domain="TAU")
    assert resumed.run(selection_checkpoint=original.work / "shortlist.json").id == candidate.id
    assert sum(data.calls.values()) == 41
    assert resumed.measurements[candidate.id].tokens == (10 * 80 + 20 * 100) / 30


@pytest.mark.parametrize("method", ["RRSI", "AFlow", "GEPA-P", "HarnessMM"])
@pytest.mark.usefixtures("router_inputs")
def test_formal_cli_resumes_frozen_selection_for_every_non_ace_method(tmp_path, monkeypatch, replay, method):
    from unittest.mock import Mock

    from rsi_efficiency import cli, run
    from rsi_efficiency.api import ApiSettings
    from rsi_efficiency.methods.aflow.search import root_graph

    data, runner = replay
    domain = "TAU" if method == "HarnessMM" else "IFB"
    original = search_at(tmp_path / "original", runner, method=method, group="S01", domain=domain)
    candidate = (
        routed_tau_candidate(original) if method == "HarnessMM" else root_graph("IFB") if method == "AFlow"
        else Candidate(method, {"answer": {"instruction": "Brief"}} if method == "RRSI" else {"instruction": "Brief"})
    )
    routes = original._selection_routes(candidate)
    task_id, identity = next((task, arm) for task, arm in routes.items() if arm != H0.id)
    data.failures[identity, task_id] = InvalidCandidate("branch", candidate_id=identity, task_id=task_id)
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s: freeze(s, [candidate]))
    with pytest.raises(SelectionIncomplete):
        original.run()
    before = sum(data.calls.values())
    del data.failures[identity, task_id]
    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s: pytest.fail("evolve after freeze"))
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "check_data", Mock())
    settings = Mock(return_value=ApiSettings((), (), 5))
    monkeypatch.setattr(ApiSettings, "load", settings)
    monkeypatch.setattr(run, "source_tree", lambda: {"sha256": "", "commit": "offline"})
    monkeypatch.setattr(run, "ApiPool", Mock())
    monkeypatch.setattr(run, "Episodes", lambda *args: runner)
    checkpoint = original.work / "shortlist.json"
    selection_calls = before
    for index in range(2):
        run_id = f"resumed-{index}"
        assert cli.main(["run", "--method", method, "--benchmark", domain, "--group", "S01", "--id", run_id,
                         "--workers", "1", "--selection-checkpoint", str(checkpoint)]) == 0
        folder = tmp_path / "runs" / run_id / "S01" / method / domain
        assert read_json(folder / "selected.json")["id"] == candidate.id
        summary = read_json(folder / "summary.json")
        assert summary["search"]["unique_proposals"] == 1
        assert summary["search"]["consecutive_no_improvement"] == 6
        assert summary["search"]["evaluation_confirmed_tokens"] == (selection_calls + 1) * 10
        assert settings.call_args.kwargs["needs_improver"] is False
        checkpoint = folder / "search/shortlist.json"
    selection_ids = {row.task_id for row in original.selection}
    assert sum(count for (_, task), count in data.calls.items() if task in selection_ids) == before + 1
    assert data.calls[identity, task_id] == 2


def test_frozen_selection_checkpoint_rejects_different_seed_before_dispatch(tmp_path, monkeypatch, replay):
    data, runner = replay
    original = search_at(tmp_path / "original", runner, method="RRSI", group="S01")
    candidate = Candidate("RRSI", {"answer": {"instruction": "Brief"}})
    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s: freeze(s, [candidate]))
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    original.run()
    before = dict(data.calls)
    resumed = search_at(tmp_path / "resumed", runner, method="RRSI", group="S02")
    with pytest.raises(ValueError, match="configuration differs"):
        resumed.run(selection_checkpoint=original.work / "shortlist.json")
    assert dict(data.calls) == before


def test_ace_restores_measured_proposals_from_dispatched_integrity_failure(tmp_path, monkeypatch, replay):
    data, runner = replay
    candidate = Candidate("ACE", {"bullets": ["Brief"]})
    source = search_at(tmp_path / "source", runner, group="S01", domain="TAU")
    task = source.train[0]
    data.failures[candidate.id, task.task_id] = GradingIssue("integrity_failed", "recorded replay mismatch")
    native = data.one

    def fail(row, config, arm, work, *args, **kwargs):
        try:
            return native(row, config, arm, work, *args, **kwargs)
        except GradingIssue:
            atomic_json(work / "integrity-failure.json", {"detail": "recorded replay mismatch"})
            raise

    runner.one = fail

    def optimize(search, *, checkpoint):
        cursor = _restore(search, checkpoint) if checkpoint else Cursor()
        _save(search, cursor)
        if not search.budget.proposals:
            search.propose(candidate)
        search.evolve(candidate, [task])

    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: optimize)
    checkpoint = None
    for index in range(3):
        search = source if index == 0 else search_at(tmp_path / f"resumed-{index}", runner, group="S01", domain="TAU")
        with pytest.raises(GradingIssue) as failure:
            search.run(checkpoint=checkpoint)
        assert failure.value.status == "integrity_failed"
        assert search.record["unique_proposals"] == search.record["measured_proposals"] == 1
        assert search.record["evaluation_confirmed_tokens"] == 10
        assert search.rounds == search.no_improvement == 0
        assert data.calls[candidate.id, task.task_id] == 1
        checkpoint = search.work / "ace/checkpoint.json"
    assert read_json(source.work / "ace/checkpoint.json")["measured"] == []


@pytest.mark.parametrize("clock_snapshot", [True, False])
def test_frozen_selection_hard_exit_recovers_active_time_and_only_missing_tasks(
    tmp_path, monkeypatch, replay, clock_snapshot,
):
    script = r'''
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import time
from rsi_efficiency import search as module
from rsi_efficiency.common import ROOT
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.episodes import Episodes
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.candidate import H0, Candidate
sys.path.insert(0, str(ROOT / "tests"))
from test_selection_recovery import Replay, search_at

folder = Path(sys.argv[1])
clock_snapshot = sys.argv[2] == "True"
elapsed, wall = [0.0], time()
module.time = lambda: wall + elapsed[0]
candidate = Candidate("GEPA-P", {"instruction": "Brief"})
def baseline(search):
    return Measurement(H0, [Observation(Trial(t.task_id, 101, 1, 100, None, {}), ()) for t in search.selection])
module.frozen_h0 = baseline
def optimize(search):
    search.propose(candidate)
    search.nominate(candidate)
    elapsed[0] = 1.62
    while True:
        search.check_round()
        search.finish_round(False)
module.optimizer = lambda method: optimize
replay = Replay()
def one(task, config, arm, work, *args, **kwargs):
    assert not replay.calls
    replay.one(task, config, arm, work, *args, **kwargs)
    elapsed[0] += 3.02
    os.utime(folder / "shortlist.json", (wall + 1.62, wall + 1.62))
    for path in (work / "result.json", work / "attempts/0001/api.json"):
        os.utime(path, (wall + elapsed[0], wall + elapsed[0]))
    if not clock_snapshot:
        (folder / "search-clock.json").unlink()
    os._exit(73)
with ThreadPoolExecutor(1) as workers:
    episodes = Episodes(None, workers)
    episodes.one = one
    search = search_at(folder, episodes, method="GEPA-P", group="S01")
    search.budget.clock = lambda: elapsed[0]
    search.budget.started = 0.0
    search.run()
'''
    source = tmp_path / "source"
    stopped = subprocess.run([sys.executable, "-c", script, str(source), str(clock_snapshot)],
                             cwd=ROOT, timeout=30, capture_output=True, text=True)
    assert stopped.returncode == 73, stopped.stderr
    assert not (source / "search.json").exists()
    frozen = read_json(source / "shortlist.json")
    assert frozen["stop_reason"] == "no_improvement" and frozen["rounds"] == 6
    assert frozen["budget"]["search_seconds"] == pytest.approx(1.62)
    data, runner = replay
    elapsed = [0.0]
    native = data.one

    def one(*args, **kwargs):
        if not data.calls:
            elapsed[0] += 0.6
        return native(*args, **kwargs)

    runner.one = one
    # Recovery happens much later; stopped time must not enter search_seconds.
    monkeypatch.setattr("rsi_efficiency.search.time", lambda: time() + 36_000 + elapsed[0])
    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s: pytest.fail("evolve after freeze"))
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda s: Measurement(H0, [
        Observation(Trial(t.task_id, 101, 1, 100, None, {}), ()) for t in s.selection
    ]))
    work = tmp_path / "resumed"
    checkpoint = source / "shortlist.json"
    for _ in range(3):
        resumed = search_at(work, runner, method="GEPA-P", group="S01")
        resumed.budget.clock = lambda: elapsed[0]
        resumed.budget.started = elapsed[0]
        assert resumed.run(selection_checkpoint=checkpoint).id == frozen["candidates"][0]
        assert sum(data.calls.values()) == 53
        assert resumed.record["search_seconds"] == pytest.approx(1.62 + 3.02 + 0.6, abs=1e-5)
        assert resumed.record["evaluation_confirmed_tokens"] == 540
        assert "selection_seconds" not in resumed.record and "evolve_seconds" not in resumed.record
        checkpoint = work / "shortlist.json"
