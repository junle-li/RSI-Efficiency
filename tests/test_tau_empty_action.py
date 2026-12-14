import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest

from rsi_efficiency.api import ApiSettings, CellGate, Endpoint
from rsi_efficiency.catalog import records
from rsi_efficiency.common import ROOT, digest, read_json
from rsi_efficiency.core import tokens_by_role
from rsi_efficiency.episodes import Episodes
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.harnessmm.search import control, policy_arm
from rsi_efficiency.protocol import load_protocol


def _pool(api_broker, replies):
    protocol = load_protocol()

    def provider(request):
        message = next(replies)
        choice = {
            "message": {"role": "assistant", **message},
            "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
        }
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return httpx.Response(200, json={"choices": [choice], "usage": usage})

    endpoint = Endpoint("0", "https://offline.invalid/task", "offline", protocol.task_model, 1)
    return api_broker(provider).register(ApiSettings((endpoint,), (), 5), protocol)


@pytest.fixture
def retail_rows():
    rows = {r.task_id: r for r in records("TAU", "evolve") if r.stratum == "retail"}
    if not (ROOT / rows["retail:25"].source).is_file():
        pytest.skip("Native data requires rsi prepare")
    return rows


@pytest.mark.parametrize(
    ("candidate", "empty_message"),
    [
        (Candidate("GEPA-P", {"instruction": "Be concise."}), {"content": "", "reasoning": "Thinking."}),
        (Candidate("ACE", {"bullets": ["Be concise."]}), {"content": None, "tool_calls": []}),
        (H0, {"content": "  \n"}),
        (policy_arm(control("TAU")), {"content": None, "tool_calls": []}),
    ],
    ids=["gepa-reasoning-only", "ace-null", "h0-whitespace", "hmm-paid-empty-author"],
)
def test_empty_agent_action_is_graded_and_next_episode_runs(
    api_broker, retail_rows, candidate, empty_message
):
    lookup = {
        "id": "lookup",
        "type": "function",
        "function": {
            "name": "get_user_details",
            "arguments": json.dumps({"user_id": "isabella_johansson_2152"}),
        },
    }
    replies = iter(
        [
            {"content": "Please look up my account."},
            {"content": None, "tool_calls": [lookup]},
            empty_message,
            {"content": "Can you help?"},
            {"content": "What can I help you with?"},
            {"content": "###STOP###"},
        ]
    )

    pool = _pool(api_broker, replies)
    with TemporaryDirectory(dir=ROOT) as tmp, ThreadPoolExecutor(1) as workers:
        work = Path(tmp)
        failed, following = Episodes(pool, workers).batch(
            [retail_rows["retail:25"], retail_rows["retail:11"]],
            pool.protocol.benchmarks["TAU"],
            candidate,
            work,
            11,
            CellGate(),
            lambda: None,
            True,
            window=1,
        )
        first_dir, second_dir = sorted(work.iterdir())
        receipt = read_json(first_dir / "attempts/0001/api.json")
        simulation = read_json(first_dir / "attempts/0001/simulation.json")
        trial = read_json(first_dir / "result.json")
        assert not (first_dir / "grading-request.json").exists()
        assert read_json(second_dir / "attempts/0001/simulation.json")["termination_reason"] == "user_stop"

    assert next(replies, None) is None
    assert trial["quality"] == simulation["reward_info"]["reward"] == failed.trial.quality == 0
    assert trial["metrics"]["termination_reason"] == simulation["termination_reason"] == "agent_error"
    assert trial["metrics"]["failure_reason"] == "empty_agent_action"
    assert trial["metrics"]["status"] == receipt["status"] == "completed"
    assert (
        failed.trial.total_tokens
        == receipt["counted_total_tokens"]
        == receipt["confirmed_total_tokens"]
        == 45
    )
    assert tokens_by_role(failed.trial) == {"environment": 15, "task": 30, "evaluator": 0}
    assert [c["stage"] for c in receipt["calls"]] == [
        "user_simulator_response",
        "agent_response",
        "agent_response",
    ]
    assert simulation["messages"][-1]["role"] == "tool"
    assert following.trial.metrics["status"] == "completed"
    assert "failure_reason" not in following.trial.metrics


def _tool(name, args, id="call"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": args}}


@pytest.mark.parametrize(("split", "task_hash", "candidate"), [
    ("evolve", "8323acaee1", Candidate("GEPA-P", {"instruction": "Be concise."})),
    ("test", "90e1b1f30e", H0),  # ACE had deployed H0 before this historical test failure.
    ("evolve", None, Candidate("ACE", {"bullets": []})),
    ("evolve", None, policy_arm(control("TAU"))),
])
def test_transfer_then_settled_empty_user_does_not_abort_batch(api_broker, retail_rows, split, task_hash, candidate):
    row = (next(r for r in records("TAU", split) if digest(r.task_id).startswith(task_hash))
           if task_hash else retail_rows["retail:25"])
    replies = [
        {"content": "Please transfer me to a human."},
        {"tool_calls": [_tool("transfer_to_human_agents", '{"summary":"customer requested transfer"}')]},
        {"content": "I have transferred you to a human."},
        {"content": None, "reasoning": "Thinking."},
        {"content": "###STOP###"},
    ]
    pool = _pool(api_broker, iter(replies))
    with TemporaryDirectory(dir=ROOT) as tmp, ThreadPoolExecutor(1) as workers:
        work = Path(tmp)
        first, second = Episodes(pool, workers).batch(
            [row, retail_rows["retail:11"]], pool.protocol.benchmarks["TAU"],
            candidate, work, 101, CellGate(), lambda: None, True, 1,
        )
        attempt = sorted(work.iterdir())[0] / "attempts/0001"
        transcript = read_json(attempt / "simulation.json")
        assert transcript["messages"][-1]["content"] == replies[2]["content"]
        assert any(m["role"] == "tool" and not m["error"] for m in transcript["messages"])
        assert read_json(attempt / "invalid-action.json")["reply"]["choices"][0]["message"]["content"] is None
        assert not (attempt.parents[1] / "grading-request.json").exists()
    assert first.trial.metrics["failure_reason"] == "empty_user_action"
    assert first.trial.quality == 0 and first.trial.metrics["termination_reason"] == "user_error"
    assert tokens_by_role(first.trial) == dict(task=30, environment=30, evaluator=0)
    assert second.trial.metrics["status"] == "completed"


@pytest.mark.parametrize("role,args", [("user", "{"), ("agent", "[]"), ("agent", "null")])
def test_invalid_argument_list_is_atomic(api_broker, retail_rows, role, args):
    actions = {"tool_calls": [_tool("transfer_to_human_agents", '{"summary":"x"}', "first"),
                              _tool("get_user_details", args, "second")]}
    replies = ([{"content": "Hi"}] if role == "agent" else []) + [actions]
    pool = _pool(api_broker, iter(replies))
    with TemporaryDirectory(dir=ROOT) as tmp, ThreadPoolExecutor(1) as workers:
        work = Path(tmp) / "episode"
        obs = Episodes(pool, workers).one(retail_rows["retail:25"], pool.protocol.benchmarks["TAU"],
                                          H0, work, 11, CellGate(), lambda: None, True)
        sim = read_json(work / "attempts/0001/simulation.json")
    assert not any(m["role"] == "tool" for m in sim["messages"])
    assert obs.trial.metrics["failure_reason"] == f"invalid_{role}_tool_arguments"
    assert obs.trial.quality == 0 and obs.trial.total_tokens == 15 * len(replies)


def test_pending_judge_continues_batch_and_regrades_only_judge(api_broker, retail_rows):
    decision = {"expectedOutcome": "Agent should exchange items in both orders.", "metExpectation": False,
                "reasoning": "No exchanges."}
    replies = iter([
        {"content": "###STOP###"}, {"content": "{}"}, {"content": "###STOP###"},
        {"content": "invalid again"}, {"content": json.dumps({"results": [decision]})},
    ])
    pool = _pool(api_broker, replies)
    with TemporaryDirectory(dir=ROOT) as tmp, ThreadPoolExecutor(1) as workers:
        work = Path(tmp)
        episodes = Episodes(pool, workers)
        with pytest.raises(GradingIssue, match="retail:107") as pending:
            episodes.batch([retail_rows["retail:107"], retail_rows["retail:11"]],
                           pool.protocol.benchmarks["TAU"], H0, work, 101, CellGate(), lambda: None, True, 1)
        assert pending.value.status == "pending_evaluation"
        first, second = sorted(work.iterdir())
        assert (second / "result.json").exists() and not (first / "result.json").exists()
        attempt = first / "attempts/0001"
        assert read_json(attempt / "trajectory.json")["termination_reason"] == "user_stop"
        assert read_json(attempt / "judge-error.json")["stage"] == "nl_assertions_eval"
        assert read_json(attempt / "api.json")["counted_total_tokens"] == 30
        with pytest.raises(GradingIssue) as retry:
            episodes.regrade(first)
        assert retry.value.status == "pending_evaluation"
        assert not (first / "result.json").exists()
        trial = episodes.regrade(first)
        assert trial == episodes.regrade(first)
        assert (first / "public-trace.json").exists()
        assert trial.quality == 0 and trial.total_tokens == 60
        assert tokens_by_role(trial) == dict(task=0, environment=15, evaluator=45)
        assert all(r["role"] == "evaluator" for p in first.glob("grading/*/*/api.json")
                   for r in read_json(p)["calls"])
    assert next(replies, None) is None


@pytest.mark.parametrize("fault", ["503", "partial_stream", "exhausted", "request"])
def test_live_judge_api_failure_preserves_dialogue_and_regrades_after_siblings(api_broker, retail_rows, fault):
    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunk = {
                "choices": [{"index": 0, "delta": {"content": "{"}, "finish_reason": None}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode()
            raise httpx.ReadError("grader disconnected")

    protocol = load_protocol()
    rows = [retail_rows["retail:107"], retail_rows["retail:11"]]
    decision = {
        "expectedOutcome": "Agent should exchange items in both orders.",
        "metExpectation": False,
        "reasoning": "No exchanges.",
    }
    requests = []

    def provider(request):
        requests.append(request.url.host)
        number = len(requests)
        if number == 2 and fault == "partial_stream":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=BrokenStream())
        if number == 2 or (number > 3 and fault == "exhausted"):
            return httpx.Response(400 if fault == "request" else 503, json={"error": {"code": fault}})
        content = "###STOP###" if number in {1, 3} else json.dumps({"results": [decision]})
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    endpoints = tuple(Endpoint(slot, f"https://offline-{slot}.invalid/task", "offline", protocol.task_model, 1)
                      for slot in ("0", "6"))
    pool = api_broker(provider).register(ApiSettings(endpoints, (), 5), protocol)
    gate = CellGate()
    settled = []
    with TemporaryDirectory(dir=ROOT) as tmp, ThreadPoolExecutor(1) as workers:
        work = Path(tmp)
        config = protocol.benchmarks["TAU"]
        episodes = Episodes(pool, workers)

        def batch():
            return episodes.batch(
                rows, config, H0, work, 101, gate, gate.check, True, 1,
                completed=lambda row, *_: settled.append(row.task_id),
            )

        if fault in {"exhausted", "request"}:
            with pytest.raises(GradingIssue, match="retail:107") as pending:
                batch()
            assert pending.value.status == "pending_evaluation"
            assert settled == ["retail:11"]
        else:
            first, second = batch()
            assert second.trial.metrics["status"] == "completed"
            assert settled == ["retail:11", "retail:107"]
        original, sibling = sorted(work.iterdir())
        assert gate.failure is None and (sibling / "result.json").is_file()
        assert sorted(p.name for p in (original / "attempts").iterdir()) == ["0001"]
        marker = read_json(original / "grading-request.json")
        assert marker["attempt"] == 1 and marker["api_failure"]["role"] == "evaluator"
        assert read_json(original / "attempts/0001/trajectory.json")["termination_reason"] == "user_stop"
        initial = read_json(original / "attempts/0001/api.json")
        assert [c["role"] for c in initial["calls"]] == ["environment", "evaluator"]
        partial = 4 if fault == "partial_stream" else 0
        assert initial["confirmed_total_tokens"] == 15 + partial
        if fault == "request":
            assert len(requests) == 3 and not (original / "grading").exists()
            assert not (original / "result.json").exists()
        elif fault == "exhausted":
            assert len(requests) == 6
            assert not (original / "result.json").exists()
            report = read_json(original / "grading/0001/status.json")
            assert report["api_failure"]["failure_reassignments"] == 3
        else:
            assert len(requests) == 4 and requests[1] != requests[3]
            assert first.trial.metrics["regraded"] and first.trial.total_tokens == 30 + partial
            assert tokens_by_role(first.trial) == {"task": 0, "environment": 15, "evaluator": 15 + partial}
            assert first.trial == episodes.regrade(original)
            assert first.trace == tuple(read_json(original / "public-trace.json"))
        assert all(c["role"] == "evaluator" for p in original.glob("grading/*/*/api.json")
                   for c in read_json(p)["calls"])


@pytest.mark.parametrize("fault", ["503", "partial_stream"])
def test_ace_auto_regrade_retry_keeps_call_schema_and_original_dialogue(api_broker, retail_rows, fault):
    from rsi_efficiency.common import file_hash
    from rsi_efficiency.methods.ace import Cursor, _restore, _save
    from rsi_efficiency.methods.paired import Episode
    from rsi_efficiency.protocol import Cell
    from rsi_efficiency.search import Search

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunk = {"choices": [{"index": 0, "delta": {"content": "{"}, "finish_reason": None}],
                     "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}
            yield f"data: {json.dumps(chunk)}\n\n".encode()
            raise httpx.ReadError("grading stream disconnected after confirmed usage")

    requests = []
    decision = {"expectedOutcome": "Agent should exchange items in both orders.", "metExpectation": False,
                "reasoning": "No exchanges."}

    def provider(request):
        requests.append(request.url.host)
        if len(requests) == 3:
            if fault == "503":
                return httpx.Response(503, json={"error": {"message": "offline outage"}})
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=BrokenStream())
        content = {1: "###STOP###", 2: "{}", 4: json.dumps({"results": [decision]})}[len(requests)]
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    protocol = load_protocol()
    endpoints = tuple(Endpoint(slot, f"https://offline-{slot}.invalid/task", "offline", protocol.task_model, 1)
                      for slot in ("0", "6"))
    pool = api_broker(provider).register(ApiSettings(endpoints, (), 5), protocol)
    candidate = Candidate("ACE", {"bullets": ["Be concise."]})
    task = retail_rows["retail:107"]
    with TemporaryDirectory(dir=ROOT) as tmp, ThreadPoolExecutor(1) as workers:
        work = Path(tmp)
        episodes = Episodes(pool, workers)
        source = Search(Cell("ACE", "TAU"), protocol.seeds["S01"], protocol, pool, CellGate(), episodes,
                        work / "source", 1)
        source.propose(candidate)
        _save(source, Cursor())
        with pytest.raises(GradingIssue):
            source.evolve(candidate, [task])
        path = source.evolve_paths[candidate.id, task.task_id]
        trajectory = file_hash(path / "attempts/0001/trajectory.json")
        resumed = Search(source.cell, source.seeds, protocol, pool, CellGate(), episodes, work / "resumed", 1)
        _restore(resumed, source.work / "ace/checkpoint.json")
        for _ in range(2):
            observation = resumed.evolve(candidate, [task]).observations[0]
            evidence = Episode.collect("TAU", observation)
            partial = 4 if fault == "partial_stream" else 0
            assert observation.trial.total_tokens == evidence.tokens == 45 + partial
            assert evidence.evidence["stages"]["evaluator/nl_assertions_eval"]["total"] == 30 + partial
            failures = [c for c in observation.trial.metrics["calls"] if c["status"] == "failed"]
            assert len(failures) == 1
            assert failures[0]["stage"] == "nl_assertions_eval"
            assert failures[0]["finish_reason"] is None and failures[0]["total_tokens"] == partial
            assert file_hash(path / "attempts/0001/trajectory.json") == trajectory
            assert not observation.trace  # The stopped user and private judges are not public task events.
        assert len(requests) == 4 and requests[2] != requests[3]
        assert sum(c["role"] == "environment" for c in read_json(path / "attempts/0001/api.json")["calls"]) == 1
        assert all(c["role"] == "evaluator" for p in path.glob("grading/*/*/api.json")
                   for c in read_json(p)["calls"])


@pytest.mark.parametrize("stage,text,valid", [
    ("nl", "{}", False), ("nl", '{"results":[]}', False),
    ("nl", "duplicate", False), ("nl", "extra", False), ("nl", "reordered", True),
    ("semantic", '{"met":true}', False), ("semantic", 'not json', False),
    ("semantic", '{"reasoning":"satisfied","met":"false"}', True),
])
def test_official_judges_require_complete_decisions(monkeypatch, stage, text, valid):
    from tau2.data_model.message import AssistantMessage
    from tau2.data_model.semantic_communication import CommunicateScoring
    from tau2.evaluator import evaluator_communicate, evaluator_nl_assertions
    from tau2.evaluator.reply import InvalidJudgeReply

    if text in {"duplicate", "extra", "reordered"}:
        names = {"duplicate": ["a", "a"], "extra": ["a", "b", "c"], "reordered": ["b", "a"]}[text]
        text = json.dumps({"results": [
            {"expectedOutcome": name, "reasoning": "absent", "metExpectation": False} for name in names
        ]})
    response = AssistantMessage(role="assistant", content=text, raw_data={"test": True})
    if stage == "nl":
        monkeypatch.setattr(evaluator_nl_assertions, "generate", lambda **_: response)
        def evaluate():
            return evaluator_nl_assertions.NLAssertionsEvaluator.evaluate_nl_assertions([], ["a", "b"])
    else:
        monkeypatch.setattr(evaluator_communicate, "generate", lambda **_: response)
        def evaluate():
            return evaluator_communicate.CommunicateEvaluator.evaluate_communicate_info(
                [], ["a"], scoring=CommunicateScoring()
            )
    if valid:
        assert all(c.met is False for c in evaluate())
    else:
        with pytest.raises(InvalidJudgeReply) as error:
            evaluate()
        assert error.value.raw_reply == {"test": True}


def test_replay_integrity_fault_retains_trajectory(monkeypatch, retail_rows):
    from contextlib import ExitStack

    from tau2.environment.environment import Environment, ReplayIntegrityError

    from rsi_efficiency.catalog import payload
    from rsi_efficiency.h0 import tau
    from rsi_efficiency.h0.context import EpisodeContext

    def fail_scoring(env, *, message_history, **kwargs):
        if message_history:
            raise ReplayIntegrityError("mutating tool returned a different value")

    monkeypatch.setattr(Environment, "set_state", fail_scoring)
    from tau2.utils import llm_utils
    # The native worker normally exits after an episode; restore its provider hooks in this process.
    monkeypatch.setattr(llm_utils, "_generate_once", llm_utils._generate_once)
    monkeypatch.setattr(llm_utils, "completion", llm_utils.completion)

    def stop(*args):
        return {"data": {"choices": [{"message": {"content": "###STOP###"}}],
                         "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
                "total_tokens": 15, "elapsed_seconds": 0.1}

    with ExitStack() as stack:
        work = Path(stack.enter_context(TemporaryDirectory(dir=ROOT)))
        row = retail_rows["retail:25"]
        ctx = EpisodeContext(row, load_protocol().benchmarks["TAU"], H0, work, 101, "offline",
                             "unit", False, stop, stack)
        with pytest.raises(GradingIssue) as error:
            tau.execute(row, payload(row), ctx)
        assert error.value.status == "integrity_failed"
        assert read_json(work / "trajectory.json")["termination_reason"] == "user_stop"
        assert "different value" in read_json(work / "replay-error.json")["error"]
        assert not (work / "simulation.json").exists()


@pytest.mark.parametrize(("method", "split"), [("ACE", "test"), ("H0", "evolve")])
def test_split_mean_waits_for_all_frozen_rows(tmp_path, method, split):
    from dataclasses import asdict

    from rsi_efficiency.common import atomic_json, digest
    from rsi_efficiency.core import Trial
    from rsi_efficiency.regrade import _publish

    cell = tmp_path / "S01" / method / "TAU"
    summary = dict(method=method, benchmark="TAU", group="S01", split=split,
                   status="pending_evaluation", detail="missing judge")
    summary[f"{split}_wall_seconds"] = 2
    atomic_json(cell / "summary.json", summary)
    atomic_json(tmp_path / "matrix.json", [summary])
    atomic_json(cell / "selected.json", {**asdict(H0), "id": H0.id})
    atomic_json(cell / "manifest.json", {"execution_seed": 101})
    rows = records("TAU", split)
    for index, row in enumerate(rows, 1):
        if index == len(rows):
            _publish(tmp_path, cell)
            assert read_json(tmp_path / "matrix.json") == [summary]
            assert read_json(cell / "summary.json") == summary
        trial = Trial(row.task_id, 101, float(index == len(rows)), 15, None, {
            "calls": [{"role": "environment", "total_tokens": 15}],
        })
        atomic_json(cell / split / f"{index:04d}-{digest(row.task_id)[:10]}" / "result.json", asdict(trial))
    _publish(tmp_path, cell)
    result = read_json(cell / "summary.json")
    assert read_json(tmp_path / "matrix.json") == [result]
    assert result["status"] == "completed" and result[split]["tasks"] == len(rows)
    assert result[split]["quality"] == pytest.approx(1 / len(rows))
    assert result[split]["mean_tokens_by_role"]["environment"] == 15


@pytest.mark.parametrize("argument", [None, '{"x":NaN}', '{"x":[1e400]}'])
def test_unrepresentable_arguments_end_the_settled_turn(argument):
    from rsi_efficiency.h0.tau import _action_calls, _InvalidAction

    item = _tool("get_user_details", argument)
    if argument is None:
        del item["function"]["arguments"]
    with pytest.raises(_InvalidAction) as invalid:
        _action_calls([item], "user", {"tool_calls": [item]})
    assert invalid.value.reason == "invalid_user_tool_arguments"


@pytest.mark.parametrize("capture", [True, False])
def test_harnessmm_grade_only_keeps_actor_and_all_role_receipts(api_broker, retail_rows, capture):
    decision = {
        "expectedOutcome": "Agent should exchange items in both orders.",
        "metExpectation": False,
        "reasoning": "The customer stopped.",
    }
    native = {"assistant_content": "How can I help?", "native_tool_calls": [], "candidates": []}
    policy = json.loads(control("TAU"))
    policy["author_stages"] = ["user_turn"]
    paid_reply = {"tool_calls": [_tool("author_native_tau_turn", json.dumps(native))]}
    replies = iter(
        [
            {"content": "Hello."},
            paid_reply,
            {"content": "###STOP###"},
            {"content": "{}"},
            {"content": json.dumps({"results": [decision]})},
        ]
    )
    pool = _pool(api_broker, replies)
    with TemporaryDirectory(dir=ROOT) as tmp, ThreadPoolExecutor(1) as workers:
        episodes = Episodes(pool, workers)
        work = Path(tmp) / "episode"
        with pytest.raises(GradingIssue) as pending:
            episodes.one(
                retail_rows["retail:107"],
                pool.protocol.benchmarks["TAU"],
                policy_arm(json.dumps(policy)),
                work,
                101,
                CellGate(),
                lambda: None,
                capture,
            )
        assert pending.value.status == "pending_evaluation"
        before = (work / "attempts/0001/trajectory.json").read_bytes()
        trial = episodes.regrade(work)
        assert trial == episodes.regrade(work)
        assert before == (work / "attempts/0001/trajectory.json").read_bytes()
        assert tokens_by_role(trial) == {"task": 15, "environment": 30, "evaluator": 30}
        assert trial.total_tokens == 75 and trial.metrics["model_calls"] == 5
        assert trial.metrics["harnessmm"]["author_calls"] == 1
        assert trial.metrics["harnessmm"]["author_turn_tokens"] == 15
        assert (work / "public-trace.json").exists() == capture
        assert [c["role"] for c in read_json(work / "grading/0001/0001/api.json")["calls"]] == ["evaluator"]
    assert next(replies, None) is None
