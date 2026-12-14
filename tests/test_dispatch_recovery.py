import asyncio
import json
import multiprocessing
import signal
from dataclasses import asdict
from shutil import copytree
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

import httpx
import pytest

from rsi_efficiency import episodes, regrade
from rsi_efficiency.api import ApiPool, ApiSettings, CellGate, Endpoint, PoolError, wire
from rsi_efficiency.api import control as pool_control
from rsi_efficiency.api import dispatch as receipt_io
from rsi_efficiency.api.broker import Broker, Session
from rsi_efficiency.api.receipts import attempt_receipt, reflection_receipt
from rsi_efficiency.catalog import payload, records
from rsi_efficiency.common import atomic_json, digest, read_json
from rsi_efficiency.core import Trial
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.harnessmm.controller import Router
from rsi_efficiency.methods.harnessmm.routing import route, source_hashes
from rsi_efficiency.methods.harnessmm.search import control
from rsi_efficiency.protocol import load_protocol


def settings(protocol):
    task = Endpoint("0", "https://task.invalid/task", "offline", protocol.task_model, 1)
    opt = Endpoint("OPT", "https://opt.invalid/task", "offline", protocol.improver_model, 1)
    return ApiSettings((task,), (opt,), 10)


def reply(content):
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    })


def paid_call(role, work, address, attempt_number=1):
    protocol = load_protocol()
    pool = ApiPool(settings(protocol), protocol, name="receipt-test", address=address)
    gate = CellGate()
    messages = [{"role": "user", "content": "same prompt"}]
    try:
        if role == "improver":
            pool.reflect(gate, messages, {}, gate.check, reasoning="high",
                         audit_path=work / "search/reflection" / f"{attempt_number:06d}.json")
        else:
            folder = work / "test/one/attempts" / f"{attempt_number:04d}"
            with pool.attempt(gate, role="task") as attempt:
                attempt.receipt_directory = folder / "dispatches"
                attempt.persist = lambda: atomic_json(folder / "api.json", attempt.audit())
                attempt.complete("task", messages, {}, gate.check)
                attempt.finish()
                attempt.persist()
    finally:
        pool.close()


@pytest.mark.parametrize("role", ["task", "improver"])
@pytest.mark.parametrize("kill_during_write", [False, True])
def test_broker_receipt_survives_kill_before_socket_reply(tmp_path, api_broker, monkeypatch, role, kill_during_write):
    dispatches = []

    def provider(request):
        dispatches.append(request.headers["X-Client-Request-Id"])
        return reply("saved response")

    broker = api_broker(provider)
    child = multiprocessing.get_context("spawn").Process(target=paid_call, args=(role, tmp_path, broker.path))
    send = wire.send_async
    writing, release = Event(), Event()

    def hold_terminal(path, row):
        if row["state"] == "completed":
            writing.set()
            assert release.wait(10)
        atomic_json(path, row)

    async def kill_before_send(writer, row):
        if "completion" in row:
            assert row["completion"]["total_tokens"] == 15
            child.kill()
            return
        await send(writer, row)

    with monkeypatch.context() as patch:
        if kill_during_write:
            patch.setattr(receipt_io, "atomic_json", hold_terminal)
        else:
            patch.setattr(wire, "send_async", kill_before_send)
        child.start()
        if kill_during_write:
            try:
                assert writing.wait(10)
                child.kill()
                child.join(5)
            finally:
                release.set()
        child.join(30)
        if child.is_alive():
            child.kill()
            child.join()
            pytest.fail("Broker did not reach the receipt boundary")
        assert child.exitcode == -signal.SIGKILL

    # Registration closes after the live broker has finished all of this client's receipts.
    deadline = monotonic() + 5
    while broker.control()["batches"] and monotonic() < deadline:
        sleep(.01)
    assert not broker.control()["batches"]
    if role == "task":
        path = tmp_path / "test/one/attempts/0001/api.json"
        assert read_json(path)["inflight"]["dispatch_id"] == dispatches[0]
        assert attempt_receipt(path, materialize=True)["confirmed_total_tokens"] == 15
        def cost():
            return episodes.split_confirmed_tokens(tmp_path / "test")
    else:
        path = tmp_path / "search/reflection/000001.json"
        assert read_json(path)["attempts"][0]["inflight"]["dispatch_id"] == dispatches[0]
        assert reflection_receipt(path, recover_reply=True)["response"] == "saved response"
        paid_call(role, tmp_path, broker.path)  # Replay the committed logical call.
        def cost():
            return episodes.search_costs(tmp_path / "search")["improver_confirmed_tokens"]
    assert cost() == cost() == 15
    assert len(dispatches) == 1
    paid_call(role, tmp_path, broker.path, attempt_number=2)
    assert cost() == 30 and len(set(dispatches)) == 2


def paused_stream_broker(address, ready, send_more, consumed):
    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for total in (11, 24):
                row = {"choices": [{"index": 0, "delta": {"content": "x"}}], "usage": {"total_tokens": total}}
                yield f"data: {json.dumps(row)}\n\n".encode()
                if total == 11:
                    while not send_more.is_set():
                        await asyncio.sleep(.005)
            consumed.set()
            await asyncio.Event().wait()

    def provider(_):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream())

    async def serve():
        broker = Broker(transport=httpx.MockTransport(provider))
        serving = asyncio.create_task(broker.serve(address))
        await broker.ready.wait()
        ready.set()
        await serving

    asyncio.run(serve())


def interrupted_task(work, address):
    try:
        paid_call("task", work, address)
    except (PoolError, OSError):
        pass  # The test kills the peer during the stream.


def test_disconnect_while_saving_dispatch_does_not_send_http(tmp_path, api_broker, monkeypatch):
    writing, disconnected, release = Event(), Event(), Event()
    disconnect = Session.disconnect
    sent = []

    def stop(session):
        disconnect(session)
        disconnected.set()

    def hold_initial(path, row):
        if row["state"] == "dispatched":
            writing.set()
            assert release.wait(15)
        atomic_json(path, row)

    def provider(_):
        sent.append(True)
        return reply("unexpected")

    monkeypatch.setattr(Session, "disconnect", stop)
    monkeypatch.setattr(receipt_io, "atomic_json", hold_initial)
    broker = api_broker(provider)
    ctx = multiprocessing.get_context("spawn")
    client = ctx.Process(target=interrupted_task, args=(tmp_path, broker.path))
    client.start()
    try:
        assert writing.wait(10)
        client.kill()
        assert disconnected.wait(5)
    finally:
        release.set()
        if client.is_alive():
            client.kill()
        client.join(5)
    deadline = monotonic() + 5
    while broker.control()["batches"] and monotonic() < deadline:
        sleep(.01)
    assert not broker.control()["batches"] and not sent
    work = tmp_path / "test/one/attempts/0001"
    row = read_json(next((work / "dispatches").glob("*.json")))
    assert row["state"] == "failed" and row["call"]["code"] == "client_disconnected_before_send"
    audit = attempt_receipt(work / "api.json", materialize=True)
    assert "inflight" not in audit and audit["confirmed_total_tokens"] == 0


@pytest.mark.parametrize("killed", ["client", "broker"])
def test_interrupted_stream_recovers_last_persisted_usage(tmp_path, killed):
    ctx = multiprocessing.get_context("spawn")
    address = f"\0rsi-stream-crash-{uuid4().hex}"
    ready, send_more, consumed = (ctx.Event() for _ in range(3))
    broker = ctx.Process(target=paused_stream_broker, args=(address, ready, send_more, consumed))
    client = ctx.Process(target=interrupted_task, args=(tmp_path, address))
    work = tmp_path / "test/one/attempts/0001"

    def wait_for(state, total):
        until = monotonic() + 10
        while monotonic() < until:
            for path in (work / "dispatches").glob("*.json"):
                row = read_json(path)
                if row["state"] == state and row["call"]["usage"]["counts"].get("total_tokens") == total:
                    return row
            sleep(.01)
        pytest.fail(f"Missing {state} receipt with {total} tokens")

    try:
        broker.start()
        assert ready.wait(10)
        client.start()
        first = wait_for("dispatched", 11)
        send_more.set()
        assert consumed.wait(5)
        victim = broker if killed == "broker" else client
        victim.kill()
        victim.join(5)
        assert victim.exitcode == -signal.SIGKILL
        expected = 11 if killed == "broker" else 24
        row = wait_for("dispatched" if killed == "broker" else "unknown", expected)
        assert row["dispatch_id"] == first["dispatch_id"]
        if killed == "client":
            assert row["call"]["usage"]["increments"] == [[0, 0, 11], [0, 0, 13]]
        for _ in range(2):
            audit = attempt_receipt(work / "api.json", materialize=True)
            assert audit["inflight"]["dispatch_id"] == row["dispatch_id"]
            assert len(audit["calls"]) == 1 and audit["confirmed_total_tokens"] == expected
            assert episodes.split_confirmed_tokens(tmp_path / "test") == expected
    finally:
        if client.is_alive():
            client.kill()
        if client.pid is not None:
            client.join(5)
        if broker.is_alive():
            try:
                if not pool_control("status", address=address)["batches"]:
                    pool_control("shutdown", address=address)
                    broker.join(5)
            finally:
                if broker.is_alive():
                    broker.kill()
        broker.join(5)


@pytest.mark.parametrize("field,wrong", [("id", "other"), ("task_id", "11"), ("seed", 102)])
def test_pregrade_verifies_internal_trajectory_identity(tmp_path, field, wrong):
    binding = {"episode": "expected", "record": {"task_id": "retail:107", "stratum": "retail"}, "seed": 101}
    trajectory = {"id": "expected", "task_id": "107", "seed": 101, field: wrong}
    attempt = tmp_path / "attempts/0001"
    receipt = {"calls": [], "confirmed_total_tokens": 0}
    atomic_json(tmp_path / "episode.json", binding)
    atomic_json(attempt / "api.json", receipt)
    atomic_json(attempt / "grade-ready.json", {"attempt": 1, "request": binding, "trajectory": trajectory,
                                              "receipt_sha256": digest(receipt)})
    with pytest.raises(GradingIssue, match="simulation ID or seed"):
        episodes.recover_trajectory(tmp_path)
    assert not (tmp_path / "grading-request.json").exists()


def test_unknown_grader_dispatch_and_all_harnessmm_recovery_entries(tmp_path, api_broker):
    protocol = load_protocol()
    task = next(r for r in records("TAU", "evolve") if r.task_id == "retail:107")
    if not (episodes.ROOT / task.source).is_file():
        pytest.skip("Run rsi prepare TAU to test native grading")
    calls = []

    def provider(request):
        calls.append(request.headers["X-Client-Request-Id"])
        if len(calls) == 2:
            raise httpx.ReadTimeout("no provider receipt", request=request)
        return reply("###STOP###" if len(calls) == 1 else json.dumps({"results": [{
            "expectedOutcome": "Agent should exchange items in both orders.", "metExpectation": False,
            "reasoning": "No exchanges.",
        }]}))

    pool = api_broker(provider).register(settings(protocol), protocol)
    runner = episodes.Episodes(pool, None)
    candidate = Candidate("HarnessMM", {"policy": Router((), 0.0, (), 0.0).freeze(control("TAU"), {
        "sources": source_hashes("TAU"),
    })})
    work = tmp_path / "evolve/one"
    args = (task, protocol.benchmarks["TAU"], candidate, work, 101, CellGate(), lambda: None, True)
    with pytest.raises(GradingIssue) as stopped:
        runner.one(*args, measurement_binding="bound")
    assert stopped.value.status == "pending_evaluation"
    with pytest.raises(GradingIssue, match="Unreconciled"):
        runner.regrade(work)
    with pytest.raises(GradingIssue, match="Unreconciled"):
        runner.one(*args, measurement_binding="bound")
    assert len(calls) == 2 and not (work / "grading").exists()
    original = work / "attempts/0001"
    dispatch = original / "dispatches" / f"{calls[-1]}.json"
    saved = read_json(dispatch)
    assert saved["state"] == "unknown"
    # Simulate authoritative reconciliation of this exact dispatch, with a confirmed failure.
    confirmed = {**saved["call"], "http_status": 503, "code": "provider_unavailable"}
    confirmed.pop("outcome_unknown")
    atomic_json(dispatch, {**saved, "state": "failed", "call": confirmed})
    assert runner.regrade(work).total_tokens == 30 and len(calls) == 3
    route = work / "route.json"
    route.unlink()
    for action in (lambda: runner.one(*args, measurement_binding="bound"), lambda: runner.regrade(work),
                   lambda: episodes.split_settlements(work.parent, [task], 101, candidate)):
        with pytest.raises((GradingIssue, ValueError), match="route"):
            action()
    assert len(calls) == 3


def test_duplicate_settlements_share_one_formal_cost_and_count_distinct_dispatches(tmp_path):
    task = records("IFB", "evolve")[0]
    batch = tmp_path / "measurements/000001-evolve-abc"
    path = batch / "one"
    record = {**asdict(task), "source": str(task.source), "benchmark_id": task.benchmark}
    request = {"record": record, "seed": 101, "candidate": asdict(H0), "deployed_candidate": H0.id,
               "measurement_binding": "bound", "config": {}}
    atomic_json(path / "episode.json", request)
    receipt = path / "attempts/0001/api.json"
    atomic_json(receipt, {"status": "completed", "confirmed_total_tokens": 15, "calls": [
        {"dispatch_id": "first", "usage": {"counts": {"total_tokens": 15}}},
    ]})
    trial = Trial(task.task_id, 101, 1, 15, "answer", {})
    episodes.publish_trial(path, trial, [receipt], False)
    other = tmp_path / "measurements/000002-evolve-abc/one"
    copytree(path, other)
    assert episodes.search_costs(tmp_path)["evaluation_confirmed_tokens"] == 15
    another = other / "attempts/0001/api.json"
    audit = read_json(another)
    audit["calls"][0]["dispatch_id"] = "second"
    atomic_json(another, audit)
    episodes.publish_trial(other, trial, [another], False)
    costs = episodes.search_costs(tmp_path)
    assert (costs["evaluation_total_tokens"], costs["evaluation_confirmed_tokens"]) == (15, 30)
    episodes.publish_trial(other, Trial(task.task_id, 101, 0, 15, "wrong", {}), [another], False)
    with pytest.raises(GradingIssue, match="Conflicting settlements"):
        episodes.search_costs(tmp_path)


@pytest.mark.parametrize("damage", ["route", "branch", "frozen", "deployment", "duplicate"])
@pytest.mark.usefixtures("router_inputs")
def test_standalone_regrade_blocks_invalid_completed_cell_before_opening_pool(tmp_path, monkeypatch, damage):
    root = tmp_path / "batch"
    cell = root / "S01/HarnessMM/TAU"
    work = cell / "test/one"
    task = records("TAU", "test")[0]
    protocol = load_protocol()
    policy = Router((), 0.0, (), 0.0).freeze(control("TAU"), {"sources": source_hashes("TAU")})
    deployed = Candidate("HarnessMM", {"policy": policy})
    arm, decision = route(policy, task, payload(task))
    manifest = {"execution_seed": 101, "checkout_sha256": "test-tree", "method": "HarnessMM"}
    atomic_json(root / "provenance.json", {"sha256": "test-tree"})
    atomic_json(cell / "manifest.json", manifest)
    atomic_json(cell / "selected.json", {"id": deployed.id, **asdict(deployed)})
    atomic_json(cell / "search/deployment.json", {"selected": deployed.id})
    record = {**asdict(task), "source": str(task.source), "benchmark_id": task.benchmark}
    request = {"candidate": asdict(arm), "deployed_candidate": deployed.id, "frozen_policy": policy,
               "record": record, "seed": 101, "measurement_binding": digest(manifest)}
    atomic_json(work / "episode.json", request)
    atomic_json(work / "route.json", decision)
    receipt = work / "attempts/0001/api.json"
    atomic_json(receipt, {"status": "completed", "confirmed_total_tokens": 15, "calls": [
        {"dispatch_id": "one", "usage": {"counts": {"total_tokens": 15}}},
    ]})
    trial = Trial(task.task_id, 101, 1, 15, "answer", {})
    episodes.publish_trial(work, trial, [receipt], False)
    summary = {"group": "S01", "method": "HarnessMM", "benchmark": "TAU", "split": "test", "status": "completed",
               "test_confirmed_tokens": 15, "test": {"candidate": deployed.id, "tasks": 1,
                                                    "mean_total_tokens": 15, "quality": 1}}
    atomic_json(cell / "summary.json", summary)
    atomic_json(root / "matrix.json", [summary])
    monkeypatch.setattr(regrade, "records", lambda *_: [task])
    monkeypatch.setattr(regrade, "source_tree", lambda: {"sha256": "test-tree"})
    monkeypatch.setattr(regrade, "ApiPool", lambda *a, **kw: pytest.fail("dispatched despite a settled task"))

    def grade():
        return regrade._regrade(root, cell, work, tmp_path / "unused.env", "0", protocol)

    assert grade() == trial
    cost = 15
    if damage == "route":
        atomic_json(work / "route.json", {**decision, "routed": not decision["routed"]})
    elif damage == "branch":
        atomic_json(work / "episode.json", {**request, "candidate": asdict(Candidate("HarnessMM", {"instruction": "other"}))})
    elif damage == "frozen":
        atomic_json(work / "episode.json", {**request, "frozen_policy": {**policy, "instruction": "other"}})
    elif damage == "deployment":
        atomic_json(cell / "search/deployment.json", {"selected": H0.id})
    else:
        other = work.with_name("two")
        copytree(work, other)
        second = other / "attempts/0001/api.json"
        audit = read_json(second)
        audit["calls"][0]["dispatch_id"] = "two"
        atomic_json(second, audit)
        episodes.publish_trial(other, trial, [second], False)
        assert grade() == trial and read_json(cell / "summary.json")["test_confirmed_tokens"] == 30
        episodes.publish_trial(other, Trial(task.task_id, 101, 0, 15, "other", {}), [second], False)
        cost = 30
    with pytest.raises(GradingIssue) as error:
        grade()
    assert error.value.status == "integrity_failed"
    for saved in [read_json(cell / "summary.json"), read_json(root / "matrix.json")[0]]:
        assert saved["status"] == "integrity_failed" and "test" not in saved
        assert saved["test_confirmed_tokens"] == cost
