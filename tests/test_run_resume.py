"""Same-ID recovery across the CLI, worker receipts and pre-grading commit."""

import multiprocessing
import os
import signal
from dataclasses import replace
from shutil import copytree
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from rsi_efficiency import cli, episodes, run
from rsi_efficiency import search as search_module
from rsi_efficiency.api import ApiPool, ApiSettings, CellGate, Endpoint
from rsi_efficiency.catalog import records
from rsi_efficiency.common import atomic_json, read_json
from rsi_efficiency.core import Observation, Trial, tokens_by_role
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.protocol import Cell, load_protocol
from rsi_efficiency.recovery import run_lock


def simulate_run(root, argv, *, interrupt=False, source="bound", usage_mode="cumulative", empty=False):
    tasks = records("IFB", "test")[:3]

    class Pool:
        def __init__(self, settings, protocol, **kwargs):
            self.protocol = protocol

        def close(self):
            pass

        def run_attempts(self, gate, role, execute, audit):
            attempt = SimpleNamespace(tokens=0)
            attempt.audit = lambda: {"confirmed_total_tokens": attempt.tokens, "calls": [],
                                     "status": "completed", "counted_total_tokens": attempt.tokens}
            result = execute(attempt, 1)
            audit(1, attempt.audit())
            return result

    def deploy(search, **kwargs):
        atomic_json(search.work / "deployment.json", {"selected": H0.id, "binding": search.measurement_binding()})
        atomic_json(search.work / "search.json", {"phase": "deployed"})
        return H0

    def native(self, interpreter, request, task, attempt, before, path, deadline):
        attempt.tokens = 7
        attempt.persist()
        if interrupt and "ACE" in path.parts and task == tasks[1]:
            os.kill(os.getpid(), signal.SIGKILL)
        attempt.tokens = 20
        status = "timeout" if task == tasks[0] else "completed"
        return Observation(Trial(task.task_id, request["seed"], float(status == "completed"), 20,
                                 "done", {"status": status}), ())

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "ROOT", root)
        patch.setattr(episodes, "ROOT", root)
        patch.setattr(cli, "check_data", Mock())
        def settings(env, protocol, *, needs_improver, task_slots, reflection_slots):
            if "--resume" in argv and source == "bound" and "--group" not in argv:
                assert task_slots == "0"
            task = Endpoint("0", "https://offline.invalid/task", "never-persist", protocol.task_model, 1,
                            usage_mode=usage_mode)
            reflection = Endpoint("OPT", "https://offline.invalid/improver", "never-persist", protocol.improver_model, 1)
            return ApiSettings((task,), (reflection,) if needs_improver else (), 1)

        patch.setattr(ApiSettings, "load", settings)
        patch.setattr(run, "source_tree", lambda: {"commit": "offline", "sha256": source})
        patch.setattr(run, "records", lambda *_: tasks)
        patch.setattr(run, "ApiPool", Pool)
        patch.setattr(episodes, "payload", lambda _: {})
        if empty:
            def no_nominees(search, **kwargs):
                while True:
                    search.check_round()
                    search.finish_round(False)

            patch.setattr(search_module, "optimizer", lambda _: no_nominees)
        else:
            patch.setattr(run.Search, "run", deploy)
        patch.setattr(episodes.Episodes, "_run_attempt", native)
        return cli.main(["run", "--id", "experiment", "--workers", "1", "--parallel-cells", "1", *argv])


def killed(target, *args, **kwargs):
    process = multiprocessing.get_context("spawn").Process(target=target, args=args, kwargs=kwargs)
    process.start()
    process.join(90)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Child did not reach the crash boundary")
    assert process.exitcode == -signal.SIGKILL


def test_resume_cli_preserves_matrix_timeout_deployment_and_discarded_receipts(tmp_path):
    args = ["--group", "S02", "--method", "H0", "--method", "ACE", "--method", "Caveman", "--benchmark", "IFB"]
    killed(simulate_run, tmp_path, args, interrupt=True)
    root = tmp_path / "runs/experiment"
    ace = root / "S02/ACE/IFB"
    complete = root / "S02/H0/IFB/summary.json"
    original = complete.stat().st_mtime_ns
    assert not (root / "S02/Caveman").exists()
    assert not (root / "matrix.json").exists()
    with pytest.raises(SystemExit):
        simulate_run(tmp_path, args)
    with run_lock(root), pytest.raises(SystemExit):
        simulate_run(tmp_path, ["--resume"])
    for options in (["--group", "S01"], ["--split", "evolve"]):
        with pytest.raises(SystemExit):
            simulate_run(tmp_path, ["--resume", *options])
    with pytest.raises(SystemExit):
        simulate_run(tmp_path, ["--resume"], source="different")
    with pytest.raises(SystemExit):
        simulate_run(tmp_path, ["--resume"], usage_mode="delta")
    assert b"never-persist" not in (root / "run.json").read_bytes()
    deployed = (ace / "selected.json").read_bytes()
    assert simulate_run(tmp_path, ["--resume"]) == 0
    matrix = read_json(root / "matrix.json")
    assert len(matrix) == 3 and all(row["status"] == "completed" for row in matrix)
    assert complete.stat().st_mtime_ns == original
    assert (ace / "selected.json").read_bytes() == deployed
    results = sorted((ace / "test").glob("*/result.json"))
    assert [read_json(p)["metrics"]["status"] for p in results] == ["timeout", "completed", "completed"]
    assert [len(list(p.parent.glob("attempts/*/api.json"))) for p in results] == [1, 2, 1]
    assert read_json(ace / "summary.json")["test_confirmed_tokens"] == 67
    assert sum(read_json(p)["total_tokens"] for p in results) == 60
    (root / "matrix.json").unlink()
    assert simulate_run(tmp_path, ["--resume"]) == 0
    assert read_json(root / "matrix.json") == matrix
    assert complete.stat().st_mtime_ns == original
    duplicate = ace / "test/duplicate"
    copytree(results[-1].parent, duplicate)
    assert simulate_run(tmp_path, ["--resume"]) == 0
    summary = read_json(ace / "summary.json")
    assert summary["test"]["tasks"] == 3 and summary["test_confirmed_tokens"] == 87
    trial = Trial(**read_json(duplicate / "result.json"))
    episodes.publish_trial(duplicate, replace(trial, quality=0), [duplicate / "attempts/0001/api.json"], False)
    assert simulate_run(tmp_path, ["--resume"]) == 1
    blocked = next(row for row in read_json(root / "matrix.json") if row["method"] == "ACE")
    assert blocked["status"] == "integrity_failed" and "test" not in blocked
    assert blocked["test_confirmed_tokens"] == 87


@pytest.mark.parametrize("group", ["S01", "S02"])
def test_empty_shortlist_measures_h0_and_resumes_offline(tmp_path, group):
    args = ["--group", group, "--method", "ACE", "--benchmark", "IFB"]
    assert simulate_run(tmp_path, args, empty=True) == 0
    root = tmp_path / "runs/experiment"
    cell = root / group / "ACE/IFB"
    deployment = read_json(cell / "search/deployment.json")
    assert deployment["measurements"] == [] and not deployment["reuse_h0_test"]
    assert deployment["fallback_h0"] and deployment["selected"] == deployment["selection_winner"] == H0.id
    assert not (tmp_path / "runs" / f"h0-test-{group.lower()}").exists()
    summary = read_json(cell / "summary.json")
    assert summary["test"]["candidate"] == H0.id and summary["test"]["tasks"] == 3
    assert summary["test_confirmed_tokens"] == 60
    assert len(list((cell / "test").glob("*/settlement.json"))) == 3
    (root / "matrix.json").unlink()
    assert simulate_run(tmp_path, ["--resume"], empty=True) == 0
    assert read_json(root / "matrix.json") == [summary]
    # A changed receipt must still fail verification on a completed run.
    result = next((cell / "test").glob("*/result.json"))
    atomic_json(result, {**read_json(result), "total_tokens": 999})
    assert simulate_run(tmp_path, ["--resume"], empty=True) == 1
    assert read_json(root / "matrix.json")[0]["status"] == "integrity_failed"


def test_fallback_candidate_is_measured_and_reused_after_test_interruption(tmp_path, monkeypatch):
    protocol = load_protocol()
    nominee = Candidate("GEPA-P", {"instruction": "Measure the ranked fallback"})

    def optimize(search):
        search.propose(nominee)
        search.nominate(nominee)
        search.finish_round(True)
        while True:
            search.check_round()
            search.finish_round(False)

    def observe(search, candidate, rows, label, *, capture):
        assert label == "selection"
        return Measurement(candidate, [
            Observation(Trial(r.task_id, 101, 1, 100 if candidate == H0 else 125, None, {}), ())
            for r in rows
        ])

    monkeypatch.setattr(search_module, "optimizer", lambda _: optimize)
    monkeypatch.setattr(search_module, "frozen_h0", lambda _: None)
    monkeypatch.setattr(run.Search, "observe", observe)
    runner = Mock()
    runner.batch.side_effect = episodes.EpisodeError("interrupted test")
    cell = Cell("GEPA-P", "IFB")
    source = {"commit": "offline", "sha256": "bound"}

    def execute():
        return run.run_cell(cell, "S01", tmp_path, protocol, Mock(), runner, source, 1)

    folder = tmp_path / "S01/GEPA-P/IFB"
    bind = run.bind

    def interrupt_publication(path, value):
        if path.name == "selected.json":
            raise episodes.EpisodeError("interrupted after search deployment")
        bind(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(run, "bind", interrupt_publication)
        interrupted = execute()
    assert interrupted["status"] == "failed" and interrupted["fallback_h0"]
    assert not (folder / "selected.json").exists()
    assert read_json(folder / "search/deployment.json")["selected"] == nominee.id
    runner.batch.assert_not_called()

    def unexpected_optimizer(*args, **kwargs):
        pytest.fail("restarted optimization")

    monkeypatch.setattr(search_module, "optimizer", lambda _: unexpected_optimizer)
    interrupted = execute()
    assert interrupted["status"] == "failed" and interrupted["fallback_h0"]
    assert runner.batch.call_args.args[2] == nominee
    assert read_json(folder / "selected.json")["id"] == nominee.id
    monkeypatch.setattr(run.Search, "run", lambda *_a, **_kw: pytest.fail("restarted search"))

    def test_batch(rows, config, candidate, work, seed, *args, **kwargs):
        assert (candidate, seed, work.name) == (nominee, 101, "test")
        assert tuple(rows) == records("IFB", "test")
        return [
            Observation(Trial(r.task_id, seed, i % 2, 70, None, {}), ()) for i, r in enumerate(rows)
        ]

    runner.batch.side_effect = test_batch
    summary = execute()
    assert summary["status"] == "completed" and summary["fallback_h0"]
    assert summary["selection_winner"] == H0.id
    assert summary["test"]["candidate"] == nominee.id
    assert summary["test"]["quality"] == 0.5 and summary["test"]["mean_total_tokens"] == 70


def interrupt_tau(work, address, settings, task):
    protocol = load_protocol()
    pool = ApiPool(settings, protocol, name="original", address=address)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(episodes, "recover_trajectory", lambda _: os.kill(os.getpid(), signal.SIGKILL))
        episodes.Episodes(pool, None).one(task, protocol.benchmarks["TAU"], H0, work, 101,
                                          CellGate(), lambda: None, True, measurement_binding="pregrade-test")


def interrupt_grade(work, address, settings):
    protocol = load_protocol()
    pool = ApiPool(settings, protocol, name="before-grade-publication", address=address)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(episodes, "publish_trial", lambda *_: os.kill(os.getpid(), signal.SIGKILL))
        episodes.Episodes(pool, None).regrade(work)


def test_tau_pregrade_kill_recovers_dialogue_with_zero_reexecution(tmp_path, api_broker):
    from rsi_efficiency.grading import GradingIssue

    protocol = load_protocol()
    task = next(row for row in records("TAU", "evolve") if row.task_id == "retail:107")
    if not (episodes.ROOT / task.source).is_file():
        pytest.skip("Native TAU data required")
    # Native workers can also be exercised with a pytest temp directory outside the checkout.
    replies = iter(["###STOP###", '{"results":[{"expectedOutcome":"Agent should exchange items in both orders.","metExpectation":false,'
                                  '"reasoning":"No exchanges"}]}'])
    calls = []

    def provider(request):
        calls.append(request.url.host)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": next(replies)},
                                                      "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})

    broker = api_broker(provider)
    endpoint = Endpoint("0", "https://offline.invalid/task", "offline", protocol.task_model, 1)
    settings = ApiSettings((endpoint,), (), 10)
    work = tmp_path / "episode"
    killed(interrupt_tau, work, broker.path, settings, task)
    assert len(calls) == 1
    attempt = work / "attempts/0001"
    assert (attempt / "grade-ready.json").is_file() and not (work / "grading-request.json").exists()
    runner = episodes.Episodes(broker.register(settings, protocol), None)
    episodes.recover_trajectory(work)
    receipt = attempt / "api.json"
    previous = read_json(receipt)
    atomic_json(receipt, {**previous, "inflight": {"role": "evaluator", "call": 2}})
    with pytest.raises(GradingIssue, match="Unreconciled"):
        runner.regrade(work)
    receipt.unlink()
    with pytest.raises(GradingIssue, match="receipt is missing"):
        runner.regrade(work)
    assert len(calls) == 1
    atomic_json(receipt, previous)
    killed(interrupt_grade, work, broker.path, settings)
    assert (work / "scored-grade.json").is_file() and not (work / "result.json").exists()
    trial = runner.regrade(work)
    assert trial == runner.regrade(work)
    assert tokens_by_role(trial) == {"task": 0, "environment": 15, "evaluator": 15}
    assert len(calls) == 2 and len(list(work.glob("attempts/*"))) == 1
