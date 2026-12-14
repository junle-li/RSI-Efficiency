from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, current_thread
from time import monotonic, sleep
from types import SimpleNamespace

import httpx
import pytest

from rsi_efficiency import episodes as native
from rsi_efficiency import run as report
from rsi_efficiency.api import ApiFailure, ApiSettings, CellGate, CellStopped, Endpoint, PoolError
from rsi_efficiency.api import dispatch as receipt_io
from rsi_efficiency.api import types as api_types
from rsi_efficiency.api.scheduler import RoutingLimits
from rsi_efficiency.catalog import records
from rsi_efficiency.common import atomic_json, read_json
from rsi_efficiency.methods.aflow.search import root_graph
from rsi_efficiency.methods.candidate import H0, Candidate, caveman
from rsi_efficiency.protocol import Cell, load_protocol
from rsi_efficiency.search import Search

PROTOCOL = load_protocol()
MESSAGES = [{"role": "user", "content": "probe"}]


def _settings(tasks=("0", "6"), reflections=("OPT", "OPT_spare"), standby=(), *, delta=False):
    def endpoint(slot):
        reflection = slot.startswith("OPT")
        model = PROTOCOL.improver_model if reflection else PROTOCOL.task_model
        return Endpoint(
            slot,
            f"https://slot-{slot}.invalid/v1/chat/completions",
            "offline",
            model,
            1,
            "delta" if delta else "cumulative",
            not reflection,
        )

    return ApiSettings(
        tuple(map(endpoint, tasks)),
        tuple(map(endpoint, reflections)),
        4,
        tuple(map(endpoint, standby)),
    )


def _task(pool, gate=None, text="probe", receipt_directory=None):
    with pool.attempt(gate or CellGate(), role="task") as attempt:
        attempt.receipt_directory = receipt_directory
        answer = attempt.complete("task", [{"role": "user", "content": text}], {}, lambda: None)
        attempt.finish()
        return answer


@pytest.fixture
def offline_worker(tmp_path, monkeypatch):
    worker = """import json, sys
from pathlib import Path
request = json.loads(input())
for role in sys.argv[1:]:
    print(json.dumps({"type": "completion", "role": role, "stage": role, "messages": [], "parameters": {}}), flush=True)
    input()
    if request.get("archive_h0"):
        print(json.dumps({"type": "trace_event", "event": {"event": "model", "stage": role}}), flush=True)
        assert json.loads(input()) == {}
        Path("archived-turn").touch()
print(json.dumps({"type": "result", "evaluation": {"quality": 1, "metrics": {}},
                  "answer": "done", "trace": []}), flush=True)
"""
    popen = subprocess.Popen
    monkeypatch.setattr(native, "ROOT", tmp_path)
    monkeypatch.setattr(native, "app_python", lambda: sys.executable)
    monkeypatch.setattr(native, "payload", lambda _: {})

    def start(roles=("task",)):
        monkeypatch.setattr(
            native.subprocess, "Popen", lambda argv, **kw: popen([sys.executable, "-c", worker, *roles], **kw)
        )

    return start


@pytest.mark.parametrize("expire", [False, True])
def test_h0_evolve_publishes_completed_events_even_on_timeout(api_broker, offline_worker, tmp_path, monkeypatch, expire):
    offline_worker()
    work = tmp_path / "evolve" / "episode"
    config = PROTOCOL.benchmarks["IFB"]

    def clock():
        if expire and (work / "attempts/0001/archived-turn").exists():
            return monotonic() + config.episode_seconds + 1
        return monotonic()

    monkeypatch.setattr(api_types, "monotonic", clock)
    pool = api_broker(lambda _: _reply(11)).register(_settings(("0",), ()), PROTOCOL)
    with ThreadPoolExecutor(1) as workers:
        obs = native.Episodes(pool, workers).one(
            records("IFB", "evolve")[0], config, H0, work, 101, CellGate(),
            lambda: None, capture=True, archive_h0=True,
        )
    assert obs.trace == ()
    assert read_json(work / "public-trace.json") == [{"event": "model", "stage": "task"}]
    result = read_json(work / "result.json")
    assert result["metrics"]["status"] == ("timeout" if expire else "completed")
    assert result["total_tokens"] == 11


def test_normal_evolve_timeout_keeps_completed_public_events_and_workflow_decisions(api_broker, tmp_path, monkeypatch):
    launcher = """import runpy, sys, types
from pathlib import Path
from rsi_efficiency.h0.ircot_chat import chat_messages
from rsi_efficiency.methods.aflow.ircot_view import demonstrations

def execute(record, payload, context):
    question = 'Where?'
    text = '\\n\\n\\n'.join(demonstrations()) + '\\n\\nQ: Where?\\nA:'
    context.public_state = {'question': question, 'native_question': question, 'paragraphs': [], 'sentences': []}
    context.complete(chat_messages(text, 'reasoning', question, []), stage='reasoning')
    context.workflow.decisions[-1].continuation_depth = 1
    context.workflow.decisions[-1].forced_final = True
    context.event('ircot_state', stage='step_by_step_exit_controller', next='answer_main_question')
    context.complete(chat_messages(text, 'final', question, []), stage='final')
    Path('public-finished').touch()
    context.complete(chat_messages(text, 'final', question, []), stage='final')
    raise AssertionError('The unfinished third call must time out')

sys.modules['rsi_efficiency.h0.capture_test'] = types.SimpleNamespace(execute=execute)
runpy.run_module('rsi_efficiency.worker', run_name='__main__')
"""
    popen = subprocess.Popen
    monkeypatch.setattr(native.subprocess, "Popen", lambda argv, **kw: popen([sys.executable, "-c", launcher], **kw))
    monkeypatch.setattr(native, "ROOT", tmp_path)
    monkeypatch.setattr(native, "payload", lambda _: {})
    work = tmp_path / "episode"
    config = replace(PROTOCOL.benchmarks["HQA"], harness="capture_test")

    def clock():
        if (work / "attempts/0001/public-finished").exists():
            return monotonic() + config.episode_seconds + 1
        return monotonic()

    monkeypatch.setattr(api_types, "monotonic", clock)
    pool = api_broker(lambda _: _reply(46)).register(_settings(("0",), ()), PROTOCOL)
    task = records("HQA", "evolve")[0]
    candidate = root_graph("HQA")
    protocol = replace(PROTOCOL, benchmarks={**PROTOCOL.benchmarks, "HQA": config})
    search = Search(Cell("AFlow", "HQA"), protocol.seeds["S01"], protocol, None, CellGate(), None, tmp_path / "search", 1)
    with ThreadPoolExecutor(1) as workers:
        obs = native.Episodes(pool, workers).one(
            task, config, candidate, work, 101, CellGate(), lambda: None, True,
            measurement_binding=search.measurement_binding(),
        )
    assert (obs.trial.quality, obs.trial.total_tokens, obs.trial.metrics["status"]) == (0, 92, "timeout")
    assert len(obs.trial.metrics["calls"]) == 2
    assert [e["event"] for e in obs.trace] == ["model", "ircot_state", "model"]
    assert [e["stage"] for e in obs.trace if e["event"] == "model"] == ["reasoning", "final"]
    decisions = obs.trial.metrics["aflow_decisions"]
    assert len(decisions) == 2 and decisions[0]["forced_final"] and decisions[0]["continuation_depth"] == 1
    assert read_json(work / "attempts/0001/api.json")["confirmed_total_tokens"] == 92
    search.evolve_paths[candidate.id, task.task_id] = work
    assert search.evolve(candidate, [task]).observations == [obs]
    search.config = PROTOCOL.benchmarks["HQA"]
    with pytest.raises(ValueError, match="binding mismatch"):
        search.evolve(candidate, [task])


@pytest.fixture
def offline_episode(api_broker, offline_worker, tmp_path):
    def run(provider, domain, candidate, gate, roles=("task",)):
        offline_worker(roles)
        pool = api_broker(provider).register(_settings(reflections=()), PROTOCOL)
        with ThreadPoolExecutor(max_workers=1) as workers:
            return (
                native.Episodes(pool, workers)
                .one(
                    records(domain, "selection")[0],
                    PROTOCOL.benchmarks[domain],
                    candidate,
                    tmp_path / "episode",
                    101,
                    gate,
                    lambda: None,
                    False,
                )
                .trial
            )

    return run


@pytest.mark.parametrize("cell", PROTOCOL.cells(), ids=lambda cell: f"{cell.method}-{cell.benchmark}")
def test_shared_episode_dispatch_and_settlement(offline_episode, cell, tmp_path):
    roles = ("task", "environment", "evaluator") if cell.benchmark == "TAU" else ("task",)
    trial = offline_episode(
        lambda _: _reply(11), cell.benchmark,
        root_graph(cell.benchmark) if cell.method == "AFlow" else Candidate(cell.method, {}), CellGate(), roles
    )
    assert trial.quality == 1
    assert trial.metrics["status"] == "completed"
    assert [call["role"] for call in trial.metrics["calls"]] == list(roles)
    receipt = read_json(tmp_path / "episode/attempts/0001/api.json")
    assert trial.total_tokens == receipt["counted_total_tokens"] == 11 * len(roles)


@pytest.mark.parametrize(
    ("cell", "task_recovers"),
    [
        *(pytest.param(cell, True, id=f"{cell.method}-{cell.benchmark}") for cell in PROTOCOL.cells()),
        pytest.param(Cell("GEPA-P", "IFB"), False, id="task-retries-exhausted"),
    ],
)
def test_formal_cells_follow_shared_reassignment(
    api_broker, offline_worker, monkeypatch, tmp_path, cell, task_recovers
):
    attempted = []

    def provider(request):
        host = request.url.host
        attempted.append(host)
        if host == "slot-opt_spare.invalid":
            return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})
        if host == "slot-0.invalid" or (host == "slot-6.invalid" and not task_recovers):
            return httpx.Response(503, json={"error": {"code": "vendor_unavailable"}})
        return _reply()

    def search_probe(search, **_):
        temperature = 0 if search.cell.method == "RRSI" else 1
        assert search.improve("probe", temperature=temperature) == "ok"
        assert search.budget.improver_tokens == 17
        chosen = root_graph(search.cell.benchmark) if search.cell.method == "AFlow" else Candidate(search.cell.method, {})
        atomic_json(search.work / "deployment.json", {
            "selected": chosen.id, "selection_winner": chosen.id, "fallback_h0": False, "reuse_h0_test": False,
        })
        return chosen

    offline_worker()
    monkeypatch.setattr(report, "records", lambda domain, split: records(domain, split)[:1])
    monkeypatch.setattr(report.Search, "run", search_probe)
    settings = _settings(reflections=() if cell.static else ("OPT", "OPT_spare"))
    pool = api_broker(provider).register(settings, PROTOCOL)
    expected = []
    if not cell.static:
        # After the first settled request, the idle spare has lower served load.
        assert _reflect(pool, CellGate(), tmp_path / "warmup.json").endpoint_slot == "OPT"
        attempted.clear()
        expected.extend(("slot-opt_spare.invalid", "slot-opt.invalid"))

    root = tmp_path / "run"
    with ThreadPoolExecutor(max_workers=1) as workers:
        result = report.run_cell(
            cell,
            "S01",
            root,
            PROTOCOL,
            pool,
            native.Episodes(pool, workers),
            {"sha256": "offline", "commit": "offline"},
            1,
        )

    task_route = ["slot-0.invalid", "slot-6.invalid"]
    assert attempted == expected + task_route * (1 if task_recovers else 2)
    if task_recovers:
        assert result["status"] == "completed"
        assert result["test"]["mean_total_tokens"] == 17
    else:
        assert result["status"] == "api_failed"
        assert result["api_error"] == {
            "slot": "6",
            "role": "task",
            "http_status": 503,
            "code": "vendor_unavailable",
            "kind": "endpoint",
            "failure_reassignments": 3,
        }


@pytest.mark.parametrize("expire_at", ["in_flight", "next_request", "result"])
def test_expired_episode_keeps_inflight_cost_and_rejects_late_worker_messages(
    offline_episode, monkeypatch, expire_at
):
    calls = []

    def expire():
        monkeypatch.setattr(
            api_types, "monotonic", lambda: monotonic() + PROTOCOL.benchmarks["APP"].episode_seconds + 1
        )

    def provider(request):
        calls.append(request)
        if expire_at == "in_flight":
            expire()
        return _reply(11)

    # Expire after select has observed the next worker message as ready.
    select = native.select.select

    def ready(*args):
        result = select(*args)
        if expire_at != "in_flight" and calls and args[0][0] in result[0]:
            expire()
        return result

    monkeypatch.setattr(native, "select", SimpleNamespace(select=ready))
    roles = ("task", "task") if expire_at == "next_request" else ("task",)
    trial = offline_episode(provider, "APP", caveman(), CellGate(), roles)
    assert (trial.quality, trial.total_tokens, trial.metrics["status"]) == (0, 11, "timeout")
    assert len(calls) == trial.metrics["model_calls"] == 1


@pytest.mark.parametrize(("status", "expected"), [(503, 4), (400, 1)])
def test_terminal_task_failure_closes_gate_before_worker_cleanup(
    offline_episode, monkeypatch, tmp_path, status, expected
):
    gate = CellGate()
    requests = []

    def provider(request):
        requests.append(request)
        return httpx.Response(status, json={"error": {"code": "vendor_code"}})

    kill = native.Episodes._kill_worker

    def cleanup(process):
        kill(process)
        if len(requests) == expected:
            with pytest.raises(CellStopped):
                gate.dispatch(lambda: pytest.fail("gate admitted a new request at cleanup"))
        else:
            gate.check()

    monkeypatch.setattr(native.Episodes, "_kill_worker", staticmethod(cleanup))
    with pytest.raises(ApiFailure) as error:
        offline_episode(provider, "APP", caveman(), gate)
    assert len(requests) == expected and gate.failure is error.value
    failure = read_json(tmp_path / "episode/failure.json")
    assert (failure["http_status"], failure["code"], failure["failure_reassignments"]) == (
        status,
        "vendor_code",
        expected - 1,
    )


def test_expiration_with_a_queued_request_releases_its_lease(api_broker):
    active, release, queued = Event(), Event(), Event()
    seen = []

    async def provider(request):
        message = json.loads(request.content)["messages"][0]["content"]
        seen.append(message)
        if message == "active":
            active.set()
            while not release.is_set():
                await asyncio.sleep(0.005)
        return _reply()

    pool = api_broker(provider).register(_settings(tasks=("6",)), PROTOCOL)
    with ThreadPoolExecutor(max_workers=1) as workers:
        running = workers.submit(_task, pool, None, "active")
        try:
            assert active.wait(3)
            with pool.attempt(CellGate(), role="task") as attempt:
                with pytest.raises(api_types.EpisodeExpired):
                    attempt.complete(
                        "task", MESSAGES, {}, queued.set, deadline=api_types.Deadline(monotonic() + 0.1)
                    )
                attempt.finish(expired=True)
                assert queued.is_set() and attempt.audit()["counted_total_tokens"] == 0
        finally:
            release.set()
        assert running.result(timeout=3).total_tokens == 17
    assert _task(pool, text="next").total_tokens == 17
    assert seen == ["active", "next"]


@pytest.mark.parametrize("expiry", ["admission", "broker"])
def test_expired_dispatch_permission_never_reaches_provider(api_broker, monkeypatch, expiry):
    calls = []

    def provider(request):
        calls.append(request)
        return _reply()

    pool = api_broker(provider).register(_settings(), PROTOCOL)
    gate = CellGate()
    client_thread = current_thread()
    end = monotonic() + 60
    if expiry == "admission":
        dispatch = gate.dispatch

        def delayed_dispatch(send):
            monkeypatch.setattr(api_types, "monotonic", lambda: end)
            dispatch(send)

        monkeypatch.setattr(gate, "dispatch", delayed_dispatch)
    else:
        monkeypatch.setattr(
            api_types, "monotonic", lambda: monotonic() if current_thread() is client_thread else end
        )
    with pool.attempt(gate, role="task") as attempt:
        with pytest.raises(api_types.EpisodeExpired):
            attempt.complete("task", MESSAGES, {}, lambda: None, deadline=api_types.Deadline(end))
        attempt.finish(expired=True)
        assert attempt.audit()["counted_total_tokens"] == 0
    assert calls == []
    gate.check()


def _reflect(pool, gate, audit_path):
    return pool.reflect(gate, MESSAGES, {"seed": 11}, lambda: None, reasoning="medium", audit_path=audit_path)


def _reply(total=17):
    return httpx.Response(
        200, json={"usage": {"total_tokens": total}, "choices": [{"message": {"content": "ok"}}]}
    )


def _part(delta, *, finish=None, usage=None, index=0):
    return {"choices": [{"index": index, "delta": delta, "finish_reason": finish}], "usage": usage}


def _sse_bytes(row):
    return f"data: {json.dumps(row) if isinstance(row, dict) else row}\r\n\r\n".encode()


def _events(*rows):
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        content=b"".join(map(_sse_bytes, rows)),
    )


class _Stream(httpx.AsyncByteStream):
    def __init__(self, events):
        self.events = events

    async def __aiter__(self):
        async for event in self.events():
            yield _sse_bytes(event)


def _stream(events):
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=_Stream(events))


@pytest.mark.parametrize("terminal", ["final", "incremental", "delta"])
def test_task_stream_settlement_and_fragmented_tools(api_broker, terminal, tmp_path):
    def mock(request):
        body = json.loads(request.content)
        assert body["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
        first = {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10}
        second = {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}
        tail = []
        if terminal == "final":
            # The final bill is authoritative even if earlier estimates are higher.
            tail.append(
                {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}}
            )
        if terminal == "incremental":
            second = {"completion_tokens": 5}
        if terminal == "delta":
            second = {"total_tokens": 4}
        return _events(
            _part(
                {
                    "reasoning_content": "Use tool.",
                    "tool_calls": [
                        {
                            "index": 0,
                            "type": "function",
                            "id": "call_",
                            "function": {"name": "read", "arguments": '{"a":'},
                        },
                    ],
                },
                usage=first,
            ),
            _part(
                {
                    "tool_calls": [
                        {"index": 0, "id": "a", "type": None, "function": {"name": None, "arguments": "1}"}},
                    ]
                },
                usage=second,
            ),
            _part({}, finish="tool_calls"),
            *tail,
            "[DONE]",
        )

    pool = api_broker(mock).register(_settings(tasks=("6",), delta=terminal == "delta"), PROTOCOL)
    reply = _task(pool, receipt_directory=tmp_path)
    assert reply.total_tokens == (13 if terminal == "final" else 14)
    assert reply.usage.settlement == ("final" if terminal == "final" else "incremental")
    counts = {"prompt_tokens": 9, "completion_tokens": {"final": 4, "incremental": 5, "delta": 1}[terminal],
              "total_tokens": reply.total_tokens}
    increments = [[9, 1, 10], [0, 0 if terminal == "delta" else 4, 4]]
    assert reply.usage.counts == counts and reply.usage.increments == increments
    receipt = read_json(next(tmp_path.glob("*.json")))
    assert receipt["state"] == "completed"
    assert receipt["call"]["usage"] == {"settlement": reply.usage.settlement, "counts": counts,
                                       "increments": increments}
    message = reply.data["choices"][0]["message"]
    assert message["reasoning_content"] == "Use tool."
    assert message["tool_calls"] == [
        {"id": "call_a", "type": "function", "function": {"name": "read", "arguments": '{"a":1}'}},
    ]


def test_blocked_periodic_write_allows_status_and_other_completions(api_broker, tmp_path, monkeypatch):
    blocked, release, provider_done = Event(), Event(), Event()
    writes = []
    atomic_json = receipt_io.atomic_json
    monkeypatch.setattr(receipt_io, "PROGRESS_SECONDS", 0.03)

    def write(path, row):
        if path.parent == tmp_path / "slow":
            total = row["call"]["usage"]["counts"].get("total_tokens")
            if row["state"] == "dispatched" and total == 20:
                blocked.set()
                assert release.wait(8)
            atomic_json(path, row)
            writes.append((row["state"], total))
        else:
            atomic_json(path, row)

    monkeypatch.setattr(receipt_io, "atomic_json", write)

    async def stream():
        yield _part({"content": "x"}, usage={"total_tokens": 10})
        yield _part({"content": "x"}, usage={"total_tokens": 20})
        while not blocked.is_set():
            await asyncio.sleep(.005)
        for total in range(21, 101):
            yield _part({"content": "x"}, usage={"total_tokens": total})
        provider_done.set()
        yield _part({}, finish="stop", usage={"total_tokens": 100})
        yield "[DONE]"

    def provider(request):
        message = json.loads(request.content)["messages"][0]["content"]
        return _stream(stream) if message == "slow" else _reply(9)

    broker = api_broker(provider)
    pool = broker.register(_settings(reflections=()), PROTOCOL)
    with ThreadPoolExecutor(2) as callers:
        first = callers.submit(_task, pool, text="slow", receipt_directory=tmp_path / "slow")
        try:
            assert provider_done.wait(3)
            assert not first.done()
            assert callers.submit(broker.control).result(timeout=2)["batches"]["test"]
            other = callers.submit(_task, pool, text="fast", receipt_directory=tmp_path / "fast")
            assert other.result(timeout=2).total_tokens == 9
            assert writes == [("dispatched", None), ("dispatched", 10)]
        finally:
            release.set()
        assert first.result(timeout=3).total_tokens == 100
    assert writes == [("dispatched", None), ("dispatched", 10), ("dispatched", 20), ("completed", 100)]
    receipt = read_json(next((tmp_path / "slow").glob("*.json")))
    assert receipt["state"] == "completed" and len(receipt["call"]["usage"]["increments"]) == 82


@pytest.mark.parametrize("point", ["dispatch", "progress", "terminal"])
def test_receipt_write_error_reaches_client(api_broker, tmp_path, monkeypatch, point):
    sent = []
    atomic_json = receipt_io.atomic_json

    def write(path, row):
        counts = row["call"]["usage"]["counts"]
        failing = (row["state"] == "completed" and point == "terminal"
                   or row["state"] == "dispatched" and point == ("progress" if counts else "dispatch"))
        if failing:
            raise OSError("injected NFS failure")
        atomic_json(path, row)

    monkeypatch.setattr(receipt_io, "atomic_json", write)

    async def stalled():
        yield _part({"content": "x"}, usage={"total_tokens": 5})
        await asyncio.Event().wait()

    def provider(request):
        sent.append(request.headers["X-Client-Request-Id"])
        assert read_json(tmp_path / f"{sent[-1]}.json")["state"] == "dispatched"
        return _stream(stalled) if point == "progress" else _reply(5)

    pool = api_broker(provider).register(_settings(tasks=("0",), reflections=()), PROTOCOL)
    with pytest.raises(PoolError, match="dispatch receipt .*injected NFS failure"):
        _task(pool, receipt_directory=tmp_path)
    assert len(sent) == (0 if point == "dispatch" else 1)
    if sent:
        state = read_json(tmp_path / f"{sent[0]}.json")["state"]
        assert state == ("unknown" if point == "progress" else "dispatched")


def test_task_network_failure_with_partial_usage_and_completion_without_final(api_broker):
    async def text(complete):
        yield _part({"content": "hi"}, usage={"total_tokens": 8})
        if complete:
            yield _part({}, finish="stop")
        raise httpx.ReadError("relay reset")

    def mock(request):
        complete = json.loads(request.content)["messages"][0]["content"] == "complete"

        async def events():
            async for event in text(complete):
                yield event

        return _stream(events)

    broker = api_broker(mock)
    pool = broker.register(_settings(tasks=("6",)), PROTOCOL)
    with pytest.raises(ApiFailure) as failed:
        _task(pool)
    error = failed.value.failure
    assert error.code == "ReadError"
    assert error.usage is not None and error.usage.known_total == 8
    assert broker.control()["slots"]["6"]["consecutive_faults"] == 1
    assert _task(pool, text="complete").total_tokens == 8
    assert broker.control()["slots"]["6"]["consecutive_faults"] == 0


def test_text_only_task_reply_is_an_endpoint_failure(api_broker):
    broker = api_broker(lambda _: _events(_part({"content": "unmetered"}, finish="stop"), "[DONE]"))
    pool = broker.register(_settings(tasks=("6",)), PROTOCOL)
    with pytest.raises(ApiFailure) as failed:
        _task(pool)
    assert failed.value.failure.code == "missing_usage"
    assert failed.value.failure.usage.known_total is None


def test_reflection_replays_current_request_and_counts_only_final_usage(api_broker, tmp_path):
    seen = []

    def mock(request):
        body = json.loads(request.content)
        seen.append((request.url.host, body))
        assert body["stream_options"] == {"include_usage": True}
        if len(seen) == 1:
            return _events(
                _part({"content": "bad"}, usage={"total_tokens": 9}), _part({}, finish="stop"), "[DONE]"
            )
        return _events(
            _part({"content": "ok"}, finish="stop"), {"choices": [], "usage": {"total_tokens": 17}}, "[DONE]"
        )

    broker = api_broker(mock)
    pool = broker.register(_settings(), PROTOCOL)
    path = tmp_path / "reflection.json"
    reply = _reflect(pool, CellGate(), path)
    assert reply.total_tokens == 17
    assert [host for host, _ in seen] == ["slot-opt.invalid", "slot-opt_spare.invalid"]
    assert seen[0][1] == seen[1][1]
    audit = read_json(path)
    assert audit["counted_total_tokens"] == 17
    discarded, completed = audit["attempts"]
    assert discarded["status"] == "discarded"
    assert discarded["confirmed_total_tokens"] == 9
    assert discarded["calls"][0]["code"] == "missing_final_usage"
    assert completed["confirmed_total_tokens"] == 17


def test_reflection_respects_openai_wire_limit_and_sampling_compatibility(api_broker, tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "BASE_URL_6=https://task.invalid/v1\nAPI_KEY_6=offline\n"
        f"MODEL_6={PROTOCOL.task_model}\n"
        "BASE_URL_OPT=https://primary.invalid/v1\nAPI_KEY_OPT=offline\n"
        f"MODEL_OPT={PROTOCOL.improver_model}\n"
        "BASE_URL_OPT_spare=https://api.openai.com/v1\nAPI_KEY_OPT_spare=offline\n"
        f"MODEL_OPT_spare={PROTOCOL.improver_model}\n",
        encoding="utf-8",
    )
    seen = []

    def mock(request):
        body = json.loads(request.content)
        seen.append(request.url.host)
        assert body["seed"] == 11
        if request.url.host == "api.openai.com":
            assert body["max_completion_tokens"] == 32
            assert "max_tokens" not in body
            assert body["temperature"] == 1
        else:
            assert body["max_tokens"] == 32
            assert body["temperature"] == 0
        return _reply()

    broker = api_broker(mock, limits=RoutingLimits(unavailable_seconds=0.05))
    settings = ApiSettings.load(dotenv, PROTOCOL, needs_improver=True, reflection_slots="OPT_spare")
    pool = broker.register(settings, PROTOCOL)

    def reflect(temperature):
        return pool.reflect(
            CellGate(),
            MESSAGES,
            {"temperature": temperature, "seed": 11, "max_tokens": 32},
            lambda: None,
            reasoning="medium",
            audit_path=tmp_path / f"reflection-{temperature}.json",
        )

    assert reflect(1).endpoint_slot == "OPT_spare"
    with pytest.raises(ApiFailure) as failed:
        reflect(0)
    assert failed.value.failure.code == "no_compatible_endpoint"
    broker.control("add", name="test", tasks=None, reflections="OPT")
    assert reflect(0).endpoint_slot == "OPT"
    assert seen == ["api.openai.com", "primary.invalid"]


def test_retry_limit_alternates_endpoints_and_closes_only_its_cell(api_broker, tmp_path):
    seen = []

    def mock(request):
        if "opt" in request.url.host:
            seen.append(request.url.host)
            return httpx.Response(429, json={"error": {"code": "vendor_rate_limit"}})
        return _reply()

    broker = api_broker(mock)
    pool = broker.register(_settings(), PROTOCOL)
    gate = CellGate()
    with pytest.raises(ApiFailure) as raised:
        _reflect(pool, gate, tmp_path / "failed.json")
    assert raised.value.record() == {
        "slot": "OPT_spare",
        "role": "improver",
        "http_status": 429,
        "code": "vendor_rate_limit",
        "kind": "endpoint",
        "failure_reassignments": 3,
    }
    with pytest.raises(CellStopped):
        _task(pool, gate)
    assert _task(pool).total_tokens == 17
    assert seen == ["slot-opt.invalid", "slot-opt_spare.invalid"] * 2
    assert broker.control()["slots"]["OPT_spare"]["consecutive_faults"] == 1
    assert read_json(tmp_path / "failed.json")["counted_total_tokens"] is None


def test_operator_cancel_is_free_and_batch_can_add_a_slot(api_broker, tmp_path):
    active = Event()
    cancelled = Event()
    seen = []

    async def pending():
        try:
            yield _part({"content": "partial"}, usage={"total_tokens": 11})
            active.set()
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    def mock(request):
        seen.append(request.url.host)
        if request.url.host == "slot-opt.invalid":
            return _stream(pending)
        return _reply()

    broker = api_broker(mock)
    pool = broker.register(
        _settings(tasks=("6",), reflections=("OPT",), standby=("OPT_spare",)),
        PROTOCOL,
    )
    with ThreadPoolExecutor(max_workers=1) as workers:
        path = tmp_path / "cancelled.json"
        future = workers.submit(_reflect, pool, CellGate(), path)
        assert active.wait(3)
        broker.control("disable", slot="OPT")
        assert cancelled.wait(3)
        assert not future.done()
        status = broker.control("add", name="test", tasks=None, reflections="OPT_spare")
        assert status["batches"]["test"]["reflection"] == ["OPT", "OPT_spare"]
        assert future.result(timeout=3).total_tokens == 17
    assert seen == ["slot-opt.invalid", "slot-opt_spare.invalid"]
    audit = read_json(path)["attempts"]
    assert audit[0]["calls"][0]["kind"] == "disabled"
    assert audit[0]["confirmed_total_tokens"] == 11
    assert broker.control()["slots"]["OPT"]["consecutive_faults"] == 0


def test_exhaustion_after_disable_does_not_use_fault_reassignments(api_broker, tmp_path):
    broker = api_broker(
        lambda _: pytest.fail("disabled slot was called"), limits=RoutingLimits(unavailable_seconds=0.04)
    )
    pool = broker.register(_settings(tasks=("6",), reflections=("OPT",)), PROTOCOL)
    broker.control("disable", slot="OPT")
    with pytest.raises(ApiFailure) as raised:
        _reflect(pool, CellGate(), tmp_path / "unavailable.json")
    assert raised.value.record()["code"] == "no_available_endpoint"
    assert raised.value.record()["failure_reassignments"] == 0


def test_single_slot_can_recover_within_wait_window(api_broker, tmp_path):
    calls = 0

    def mock(_):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("offline")
        return _reply()

    broker = api_broker(mock, limits=RoutingLimits(unavailable_seconds=0.5, recovery_probe_seconds=0.03))
    pool = broker.register(_settings(reflections=("OPT",)), PROTOCOL)
    assert _reflect(pool, CellGate(), tmp_path / "recovered.json").total_tokens == 17
    assert calls == 2
    assert broker.control()["slots"]["OPT"]["consecutive_faults"] == 0


def test_five_consecutive_faults_cool_down_then_reset(api_broker):
    count = 0

    def mock(_):
        nonlocal count
        count += 1
        if count <= 5:
            raise httpx.ConnectError("offline")
        return _reply()

    broker = api_broker(mock, limits=RoutingLimits(cooldown_seconds=0.18))
    pool = broker.register(_settings(tasks=("6",)), PROTOCOL)
    for _ in range(5):
        with pytest.raises(ApiFailure):
            _task(pool)
    state = broker.control()["slots"]["6"]
    assert state["consecutive_faults"] == 5
    assert state["cooldown_remaining_seconds"] > 0
    assert _task(pool).total_tokens == 17
    state = broker.control()["slots"]["6"]
    assert state["consecutive_faults"] == state["cooldown_remaining_seconds"] == 0


def test_batches_share_capacity_and_queued_cell_cancellation(api_broker, tmp_path):
    active = Event()
    release = Event()
    seen = Counter()

    async def mock(request):
        text = json.loads(request.content)["messages"][0]["content"]
        seen[text] += 1
        if text == "active":
            active.set()
            while not release.is_set():
                await asyncio.sleep(0.005)
        if "opt" in request.url.host:
            return httpx.Response(400, json={"error": {"code": "invalid_parameter"}})
        return _reply()

    broker = api_broker(mock)
    first = broker.register(_settings(tasks=("6",)), PROTOCOL, name="first")
    second = broker.register(_settings(tasks=("6",)), PROTOCOL, name="second")
    gate = CellGate()
    with ThreadPoolExecutor(max_workers=3) as workers:
        running = workers.submit(_task, first, gate, "active")
        assert active.wait(3)
        queued = workers.submit(_task, first, gate, "queued")
        independent = workers.submit(_task, second, None, "another cell")
        try:
            with pytest.raises(ApiFailure) as raised:
                _reflect(first, gate, tmp_path / "invalid.json")
            with pytest.raises(CellStopped):
                queued.result(timeout=3)
            assert raised.value.record()["code"] == "invalid_parameter"
            assert broker.control()["slots"]["6"]["in_flight"] == 1
            assert not independent.done()
        finally:
            release.set()
        assert running.result(timeout=3).total_tokens == 17
        assert independent.result(timeout=3).total_tokens == 17
    assert seen == Counter({"active": 1, "another cell": 1, "probe": 1})


@pytest.mark.parametrize("reason", ["provider_fault", "operator_disable"])
def test_task_reassignment_starts_new_native_worker_and_audits_discarded_cost(
    api_broker,
    tmp_path,
    monkeypatch,
    reason,
):
    worker = tmp_path / "stateful_worker.py"
    worker.write_text(
        """
import json, sys, time
from pathlib import Path
request = json.loads(sys.stdin.readline())
state = Path("db")
assert not state.exists()
state.write_text("initial")
for expected in ("initial", "turn-1"):
    print(json.dumps({"type": "completion", "role": "task", "stage": "act",
                      "messages": [{"role": "user", "content": state.read_text()}],
                      "parameters": {"seed": request["seed"]}}), flush=True)
    reply = json.loads(sys.stdin.readline())
    state.write_text("turn-1")
    if reply["total_tokens"] == 5:
        Path("received-first").touch()
        if request["capture"]:
            time.sleep(10)
print(json.dumps({"type": "result", "evaluation": {"quality": 1, "metrics": {}},
                  "answer": "new state", "trace": []}), flush=True)
""",
        encoding="utf-8",
    )
    existing_popen = subprocess.Popen

    def fake_worker(argv, **kwargs):
        return existing_popen([argv[0], "-B", str(worker)], **kwargs)

    monkeypatch.setattr(native.subprocess, "Popen", fake_worker)
    monkeypatch.setattr(native, "ROOT", tmp_path)
    monkeypatch.setattr(native, "payload", lambda _: {})
    seen = []

    def mock(request):
        host = request.url.host
        text = json.loads(request.content)["messages"][0]["content"]
        seen.append((host, text))
        if host == "slot-0.invalid":
            if text == "initial":
                return _reply(5)

            async def partial():
                yield _part({"content": "partial"}, usage={"total_tokens": 4})
                raise httpx.RemoteProtocolError("connection closed")

            return _stream(partial)
        return _reply(10)

    broker = api_broker(mock)
    pool = broker.register(_settings(), PROTOCOL)
    work = tmp_path / "task"
    capture = reason == "operator_disable"
    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(
            native.Episodes(pool, workers).one,
            records("TAU", "test")[0],
            PROTOCOL.benchmarks["TAU"],
            H0,
            work,
            101,
            CellGate(),
            lambda: None,
            capture,
        )
        if capture:
            marker = work / "attempts/0001/received-first"
            wait_until = monotonic() + 3
            while not marker.exists() and monotonic() < wait_until:
                sleep(0.01)
            assert marker.exists()
            broker.control("disable", slot="0")
        assert future.result(timeout=3).trial.total_tokens == 20
    expected = [("slot-0.invalid", "initial")]
    if not capture:
        expected.append(("slot-0.invalid", "turn-1"))
    assert seen == [*expected, ("slot-6.invalid", "initial"), ("slot-6.invalid", "turn-1")]
    old = read_json(work / "attempts/0001/api.json")
    good = read_json(work / "attempts/0002/api.json")
    assert old["status"] == "discarded" and old["counted_total_tokens"] is None
    assert old["confirmed_total_tokens"] == (5 if capture else 9)
    assert good["counted_total_tokens"] == read_json(work / "result.json")["total_tokens"] == 20
    assert broker.control()["slots"]["0"]["consecutive_faults"] == (0 if capture else 1)
