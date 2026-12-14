"""Settled TAU grading receipts survive search summaries and repeated ACE resumes."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi_efficiency.api import CellGate
from rsi_efficiency.common import atomic_json, digest, file_hash, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.episodes import Episodes, confirmed_tokens, search_costs
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.methods.ace import Cursor, _restore, _save
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.protocol import Cell, load_protocol
from rsi_efficiency.search import Search


@pytest.fixture(autouse=True)
def simulated_task(monkeypatch):
    monkeypatch.setattr("rsi_efficiency.episodes.payload", lambda task: {"id": task.task_id})


def receipt(tokens: int, role: str, status: str = "completed") -> dict:
    return {
        "status": status,
        "confirmed_total_tokens": tokens,
        "calls": [{"role": role, "stage": role, "usage": {"counts": {"total_tokens": tokens}}}],
    }


def search_at(work: Path) -> Search:
    protocol = load_protocol()
    return Search(Cell("ACE", "TAU"), protocol.seeds["S01"], protocol, None, CellGate(), None, work, 1)


@pytest.mark.parametrize("discarded", [0, 9])
@pytest.mark.parametrize("grades", [[20], [7, 13]])
def test_regrade_current_costs_and_repeated_ace_restore(tmp_path, monkeypatch, discarded, grades):
    search = search_at(tmp_path / "original")
    task = search.train[0]
    batch = search.work / "measurements" / f"000001-evolve-{H0.id[:12]}"
    work = batch / f"0001-{digest(task.task_id)[:10]}"
    number = 2 if discarded else 1
    original = work / "attempts" / f"{number:04d}"
    atomic_json(batch / "batch.json", {"candidate": H0.id, "execution_seed": 101, "tasks": [task.task_id]})
    if discarded:
        atomic_json(work / "attempts/0001/api.json", receipt(discarded, "task", "discarded"))
    atomic_json(original / "api.json", receipt(100, "task"))
    atomic_json(original / "trajectory.json", {"recorded": True})
    atomic_json(original / "dialogue-trace.json", [{"event": "model", "stage": "agent_response"}])
    request = {
        "record": {
            "benchmark_id": task.benchmark,
            "task_id": task.task_id,
            "group_id": task.group_id,
            "split": task.split,
            "source": task.source.as_posix(),
            "source_sha256": task.source_sha256,
            "stratum": task.stratum,
        },
        "model": search.protocol.task_model,
        "candidate": asdict(H0),
        "capture": True,
        "config": asdict(search.config),
        "seed": 101,
    }
    atomic_json(
        work / "grading-request.json",
        {
            "attempt": number,
            "trajectory_sha256": file_hash(original / "trajectory.json"),
            "request": request,
        },
    )
    outcomes = iter(enumerate(grades))

    def grade(gate, role, execute, audit):
        index, cost = next(outcomes)
        audit(1, receipt(cost, "evaluator"))
        if index != len(grades) - 1:
            raise GradingIssue("pending_evaluation", "invalid judge response")
        return Observation(Trial(task.task_id, 101, 1, cost, None, {}), ())

    runner = Episodes(SimpleNamespace(protocol=search.protocol, run_attempts=grade), None)
    for _ in grades[:-1]:
        with pytest.raises(GradingIssue, match="invalid judge response"):
            runner.regrade(work)
    trial = runner.regrade(work)
    assert trial == runner.regrade(work)
    assert trial.total_tokens == sum(c["total_tokens"] for c in trial.metrics["calls"]) == 120
    assert confirmed_tokens(search.work / "measurements") == 120 + discarded
    assert len(list(work.glob("grading/*/*/api.json"))) == len(grades)

    def stop(search, *, checkpoint):
        while True:
            search.check_round()
            search.finish_round(False)

    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda method: stop)
    search.run()
    assert search.record["evaluation_total_tokens"] == 120
    assert search.record["evaluation_confirmed_tokens"] == 120 + discarded
    cursor = Cursor()
    for index in range(3):
        _save(search, cursor)
        resumed = search_at(tmp_path / f"resume-{index}")
        cursor = _restore(resumed, search.work / "ace/checkpoint.json")
        assert resumed.prior_evaluation_tokens == 120
        assert resumed.prior_confirmed_tokens == 120 + discarded
        assert _restore(resumed, search.work / "ace/checkpoint.json") == cursor
        resumed.run()
        assert resumed.record["evaluation_total_tokens"] == 120
        assert resumed.record["evaluation_confirmed_tokens"] == 120 + discarded
        search = resumed


@pytest.mark.parametrize("status", ["completed", "pending_evaluation", "failed"])
def test_independent_regrade_republishes_search_summary_and_matrix_idempotently(tmp_path, status):
    from rsi_efficiency.common import read_json
    from rsi_efficiency.episodes import search_costs
    from rsi_efficiency.regrade import _publish

    root = tmp_path / "isolated"
    cell = root / "S01/ACE/TAU"
    search = search_at(cell / "search")
    outcomes = iter([20, 7])

    def grade(gate, role, execute, audit):
        cost = next(outcomes)
        audit(1, receipt(cost, "evaluator"))
        task = search.train[0 if cost == 20 else 1]
        return Observation(Trial(task.task_id, 101, 1, cost, None, {}), ())

    runner = Episodes(SimpleNamespace(protocol=search.protocol, run_attempts=grade), None)

    def pending(index, original_tokens):
        task = search.train[index]
        work = search.work / "measurements" / f"{index + 1:06d}-evolve-{H0.id[:12]}" / "episode"
        original = work / "attempts/0001"
        atomic_json(original / "api.json", receipt(original_tokens, "task"))
        atomic_json(original / "trajectory.json", {"recorded": True})
        request = {
            "record": {"benchmark_id": "TAU", "task_id": task.task_id, "group_id": task.group_id,
                       "split": "evolve", "source": str(task.source), "source_sha256": task.source_sha256,
                       "stratum": task.stratum},
            "model": search.protocol.task_model, "candidate": asdict(H0), "capture": False,
            "config": asdict(search.config), "seed": 101, "measurement_binding": search.measurement_binding(),
        }
        atomic_json(work / "episode.json", request)
        atomic_json(work / "public-trace.json", [])
        atomic_json(work / "grading-request.json", {
            "attempt": 1, "trajectory_sha256": file_hash(original / "trajectory.json"), "request": request,
        })
        return work

    first = pending(0, 100)
    fields = {**search_costs(search.work), "best_candidate": "frozen-winner", "phase": "selection", "search_seconds": 1.0}
    atomic_json(search.work / "search.json", fields)
    summary = {"group": "S01", "method": "ACE", "benchmark": "TAU", "split": "test", "status": status,
               "search": fields, "test": {"quality": 0.75}, "detail": "preserve pending state"}
    atomic_json(cell / "summary.json", summary)
    atomic_json(root / "matrix.json", [{**summary, "test": {"quality": 0.8}, "selected": "frozen-winner"}])
    assert runner.regrade(first).total_tokens == 120
    for _ in range(3):
        assert runner.regrade(first).total_tokens == 120
        _publish(root, cell)
        for record in [read_json(search.work / "search.json"), read_json(cell / "summary.json")["search"],
                       read_json(root / "matrix.json")[0]["search"]]:
            assert record["evaluation_confirmed_tokens"] == record["evaluation_total_tokens"] == 120
            assert record["best_candidate"] == "frozen-winner"
        assert read_json(cell / "summary.json")["test"] == {"quality": 0.75}
        assert read_json(root / "matrix.json")[0]["test"] == {"quality": 0.8}
        assert read_json(root / "matrix.json")[0]["selected"] == "frozen-winner"
        _save(search, Cursor())
        resumed = search_at(tmp_path / f"resume-{_}")
        _restore(resumed, search.work / "ace/checkpoint.json")
        assert search_costs(resumed.work)["evaluation_confirmed_tokens"] == 120
    # A separate saved trajectory incurs a new, actually confirmed grading call.
    second = pending(1, 0)
    assert runner.regrade(second).total_tokens == 7
    for _ in range(2):
        _publish(root, cell)
        assert read_json(root / "matrix.json")[0]["search"]["evaluation_confirmed_tokens"] == 127
        assert read_json(search.work / "search.json")["evaluation_total_tokens"] == 127


@pytest.mark.parametrize("status", ["pending_evaluation", "completed", "failed"])
@pytest.mark.parametrize("grades", [[20], [7, 13]])
def test_automatic_regrade_refreshes_origin_and_resumed_costs_without_republishing_outcomes(
    tmp_path, monkeypatch, status, grades,
):
    root = tmp_path / "origin"
    cell = root / "S01/ACE/TAU"
    source = search_at(cell / "search")
    candidate = Candidate("ACE", {"bullets": ["Brief"]})
    source.propose(candidate)
    _save(source, Cursor())
    first, other = source.train[:2]
    for index, (task, cost) in enumerate([(first, 100), (other, 290)], 1):
        work = source.work / "measurements" / f"{index:06d}-evolve-{candidate.id[:12]}" / "episode"
        original = work / "attempts/0001"
        request = {
            "record": {"benchmark_id": "TAU", "task_id": task.task_id, "group_id": task.group_id,
                       "split": "evolve", "source": str(task.source), "source_sha256": task.source_sha256,
                       "stratum": task.stratum},
            "model": source.protocol.task_model, "candidate": asdict(candidate), "capture": True,
            "config": asdict(source.config), "seed": 101, "measurement_binding": source.measurement_binding(),
        }
        atomic_json(work / "episode.json", request)
        atomic_json(original / "api.json", receipt(cost, "task"))
        atomic_json(original / "dialogue-trace.json", [])
        if index == 1:
            atomic_json(original / "trajectory.json", {"original": True})
            atomic_json(work / "grading-request.json", {
                "attempt": 1, "request": request, "trajectory_sha256": file_hash(original / "trajectory.json"),
            })
        else:
            atomic_json(work / "result.json", asdict(Trial(task.task_id, 101, 1, cost, None, {})))
            atomic_json(work / "public-trace.json", [])
    fields = {**source.budget.record(), **search_costs(source.work), "best_candidate": "preserved", "phase": "evolve"}
    assert fields["evaluation_confirmed_tokens"] == 390
    atomic_json(source.work / "search.json", fields)
    summary = {"group": "S01", "method": "ACE", "benchmark": "TAU", "split": "test", "status": status,
               "search": fields, "test": {"quality": 0.75}, "detail": "preserved"}
    atomic_json(cell / "summary.json", summary)
    atomic_json(root / "matrix.json", [summary])
    grading_calls = []

    def grade(gate, role, execute, audit):
        grading_calls.append(role)
        cost = grades[len(grading_calls) - 1]
        audit(1, receipt(cost, "evaluator"))
        if len(grading_calls) < len(grades):
            raise GradingIssue("pending_evaluation", "judge response not settled")
        return Observation(Trial(first.task_id, 101, 1, cost, None, {}), ())

    runner = Episodes(SimpleNamespace(protocol=source.protocol, run_attempts=grade), None)

    def optimize(search, *, checkpoint):
        cursor = _restore(search, checkpoint)
        _save(search, cursor)
        assert search.evolve(candidate, [first]).observations[0].trial.total_tokens == 120
        while True:
            search.check_round()
            search.finish_round(False)

    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: optimize)
    checkpoint = source.work / "ace/checkpoint.json"
    for index in range(3):
        resumed = search_at(tmp_path / f"resumed-{index}")
        resumed.episodes = runner
        incomplete = index == 0 and len(grades) > 1
        if incomplete:
            with pytest.raises(GradingIssue, match="judge response not settled"):
                resumed.run(checkpoint=checkpoint)
        else:
            resumed.run(checkpoint=checkpoint)
            assert grading_calls == ["task"] * len(grades)
        expected_confirmed = 397 if incomplete else 410
        expected_settled = 290 if incomplete else 410
        assert resumed.record["evaluation_confirmed_tokens"] == expected_confirmed
        assert resumed.record["evaluation_total_tokens"] == expected_settled
        for data in (read_json(source.work / "search.json"), read_json(cell / "summary.json")["search"],
                     read_json(root / "matrix.json")[0]["search"]):
            assert data["evaluation_confirmed_tokens"] == expected_confirmed
            assert data["evaluation_total_tokens"] == expected_settled
            assert data["best_candidate"] == "preserved"
        assert read_json(cell / "summary.json")["status"] == status
        assert read_json(root / "matrix.json")[0]["test"] == {"quality": 0.75}
        checkpoint = resumed.work / "ace/checkpoint.json"
