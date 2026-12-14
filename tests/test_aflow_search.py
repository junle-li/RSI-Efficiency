"""Parent-relative AFlow search gates and request attribution."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from rsi_efficiency import episodes as episode_module
from rsi_efficiency.api import ApiFailure, ApiSettings, CellGate, Endpoint
from rsi_efficiency.api.scheduler import RoutingLimits
from rsi_efficiency.common import digest
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.evolution import Comparison, RoundTasks
from rsi_efficiency.h0.ircot_chat import chat_messages
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.aflow.evidence import Change, EdgeEvidence, Effect
from rsi_efficiency.methods.aflow.graph import Candidate as Workflow
from rsi_efficiency.methods.aflow.graph import bundle, render
from rsi_efficiency.methods.aflow.ircot_view import demonstrations
from rsi_efficiency.methods.aflow.records import public_history
from rsi_efficiency.methods.aflow.search import _evaluate, root_graph
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.protocol import Cell, load_protocol
from rsi_efficiency.search import Search


def observed(
    tid: str,
    cost: int,
    *,
    quality: float = 1,
    request: str = "native",
    changed: bool = False,
    review: int = 0,
    graph: bool = False,
    stage: str = "generation",
    forced_final: bool = False,
    native_request: str | None = None,
) -> Observation:
    messages = [{"role": "user", "content": request}]
    event = {"event": "model", "stage": stage, "messages": messages, "parameters": {}, "output": {"content": "OK"}}
    calls = [{"stage": stage, "total_tokens": cost - review}]
    metrics = {"calls": calls}
    if graph:
        metrics["aflow_decisions"] = [
            {
                "changed": changed,
                "reviews": int(bool(review)),
                "forced_final": forced_final,
                "stage": stage,
                "request": digest([{}, messages]),
                "native_request": digest([{}, [{"role": "user", "content": native_request or ("native" if changed else request)}]]),
                "input_history": digest([]),
                "review_requests": [],
                "lines": [3, 4],
                "operators": ["generation"],
                "signals": [],
            }
        ]
    if review:
        calls.insert(0, {"stage": "review", "total_tokens": review})
    return Observation(Trial(tid, 101, quality, cost, None, metrics), (event,))


def joined(*steps: Observation) -> Observation:
    metrics = {"calls": [call for step in steps for call in step.trial.metrics["calls"]]}
    if "aflow_decisions" in steps[0].trial.metrics:
        metrics["aflow_decisions"] = [d for step in steps for d in step.trial.metrics["aflow_decisions"]]
    if "aflow_decisions" in metrics:
        prior = []
        for decision, step in zip(metrics["aflow_decisions"], steps, strict=True):
            decision["input_history"] = digest(public_history(prior))
            prior.extend(step.trace)
    return Observation(
        Trial(steps[0].trial.task_id, 101, 1, sum(s.trial.total_tokens for s in steps), None, metrics),
        tuple(event for step in steps for event in step.trace),
    )


@pytest.mark.parametrize("review", [0, 20])
def test_random_early_reasoning_exit_before_changed_final_is_not_attributable(review):
    parent = joined(
        observed("one", 100, stage="reasoning"),
        observed("one", 500, stage="reasoning", request="extra reasoning"),
        observed("one", 100, stage="final", request="final"),
    )
    child = joined(
        observed("one", 100, stage="reasoning", graph=True),
        observed(
            "one", 110 + review, stage="final", request="new final", native_request="final", changed=True, review=review, graph=True
        ),
    )
    (attribution,) = EdgeEvidence.compare(
        Measurement(H0, [parent]), Measurement(root_graph("HQA"), [child])
    ).tasks
    assert attribution.raw_savings == 490 - review
    assert attribution.attributable_savings == -10 - review
    assert (attribution.parent_effect_start, attribution.child_effect_start) == (2, 1)
    assert child.trial.total_tokens == 210 + review


def test_actual_control_flow_savings_still_pass_combined_gate(tmp_path):
    candidate = root_graph("HQA")

    def compare(parent, child, tasks, *, stage):
        task = tasks[0].task_id
        before = joined(
            observed(task, 100, stage="reasoning"),
            observed(task, 500, stage="reasoning", request="extra reasoning"),
            observed(task, 100, stage="final", request="final"),
        )
        after = joined(
            observed(task, 10, stage="reasoning", graph=True, forced_final=True),
            observed(task, 100, stage="final", request="final", graph=True),
        )
        base = Measurement(H0, [before])
        return Comparison(base, base, Measurement(candidate, [after]))

    edge = {"n": None, "m": None, "n+m": None}
    batch = RoundTasks([SimpleNamespace(task_id="n")], [SimpleNamespace(task_id="m")])
    search = SimpleNamespace(compare=compare, seeds=SimpleNamespace(test=101))
    checkpoint = tmp_path / "screen.json"
    winner = _evaluate(search, batch, H0, candidate, edge, checkpoint)
    assert winner is not None and edge["reason"] == "qualified"
    assert edge["n+m"]["attributable_net_savings"] == 1000
    assert edge["n+m"]["child"]["mean_total_tokens"] == 110
    def expand_only(parent, child, rows, *, stage):
        assert stage == "m"
        return compare(parent, child, rows, stage=stage)
    search.compare = expand_only
    resumed = {}
    assert _evaluate(search, batch, H0, candidate, resumed, checkpoint) == winner
    assert digest(resumed) == digest(edge)


def test_identical_later_request_with_random_answer_cuts_an_existing_causal_suffix():
    def answer(step, text):
        return replace(step, trace=({**step.trace[0], "output": {"content": text}},))

    parent = joined(
        answer(observed("one", 100, stage="reasoning"), "first parent answer"),
        answer(observed("one", 100, stage="reasoning", request="same next request"), "continue"),
        observed("one", 500, stage="reasoning", request="extra reasoning"),
        observed("one", 100, stage="final", request="final"),
    )
    child = joined(
        answer(observed("one", 103, stage="reasoning", request="modified first", changed=True, graph=True),
               "first modified answer"),
        answer(observed("one", 50, stage="reasoning", request="same next request", graph=True), "finish"),
        observed("one", 100, stage="final", request="final", graph=True),
    )
    evidence = EdgeEvidence.compare(Measurement(H0, [parent]), Measurement(root_graph("HQA"), [child]))
    assert evidence.tasks[0].raw_savings == 547
    assert evidence.savings == -3


@pytest.mark.parametrize(
    "signature", ["self", "self, stage", "self, stage, op, required", "self, *, stage, op"]
)
def test_invalid_entrypoint_signature_is_rejected_before_sandbox(signature):
    graph = f"class Workflow:\n    def __call__({signature}):\n        return None"
    with pytest.raises(ValueError, match="cannot accept"):
        bundle("IFB", graph, "")


@pytest.mark.parametrize("failure", ["candidate", "sandbox", "api"])
def test_initialization_failure_classification_and_round_count(failure, api_broker, tmp_path, monkeypatch):
    protocol = load_protocol()
    endpoint = Endpoint("0", "https://offline.invalid/task", "offline", protocol.task_model, 1)

    def provider(request):
        assert failure == "api", "Invalid initialization must not reach TASK"
        return httpx.Response(401, json={"error": {"code": "invalid_api_key", "message": "offline failure"}})

    pool = api_broker(provider, limits=RoutingLimits(recovery_probe_seconds=0.01)).register(
        ApiSettings((endpoint,), (), 5), protocol
    )
    monkeypatch.setattr(episode_module, "ROOT", tmp_path)
    monkeypatch.setattr(episode_module, "payload", lambda _: {
        "prompt": "Write a short reply.", "instruction_id_list": [], "kwargs": [],
    })
    if failure == "sandbox":
        launcher = """import runpy, sys
from rsi_efficiency.methods.aflow import graph
graph.python_namespace = lambda *args: [sys.executable, '-c', "raise OSError('sandbox unavailable')"]
runpy.run_module('rsi_efficiency.worker', run_name='__main__')
"""
        popen = subprocess.Popen
        monkeypatch.setattr(
            episode_module.subprocess,
            "Popen",
            lambda argv, **kw: popen([sys.executable, "-c", launcher], **kw),
        )
    with ThreadPoolExecutor(1) as workers:
        episodes = episode_module.Episodes(pool, workers)
        search = Search(
            Cell("AFlow", "IFB"), protocol.seeds["S01"], protocol, pool, CellGate(), episodes, tmp_path, 1
        )
        actual = search.evolve

        def evolve(candidate, tasks):
            if candidate == H0:
                return Measurement(H0, [observed(t.task_id, 100) for t in tasks])
            return actual(candidate, tasks)

        search.evolve = evolve
        search.archive_paths = {}
        root = root_graph("IFB")

        def propose(*args, **kwargs):
            if failure == "candidate":
                graph = (
                    root.definition["graph"].rstrip()
                    + f"\n    def __init__(self):\n        {search.rounds + 1} / 0\n"
                )
            else:
                graph = root.definition["graph"].replace(
                    "op.generation(view)", 'op.generation(op.hint(view, "Short."))'
                )
            return f"<modification>one edit</modification><graph>{graph}</graph><prompt></prompt>"

        search.improve = propose
        if failure == "candidate":
            assert search.run() == H0
            assert search.stop_reason == "no_improvement"
            assert search.rounds == search.no_improvement == 6
            assert len(search.budget.proposals) == len(search.measured) == 6
            for index in range(1, 7):
                edge = episode_module.read_json(tmp_path / "aflow" / f"{index:04d}/evaluation.json")
                assert edge["reason"] == "invalid_graph" and "ZeroDivisionError" in edge["detail"]
                assert edge["failure"]["role"] == "child" and edge["failure"]["stage"] == "n"
        else:
            with pytest.raises(episode_module.EpisodeError if failure == "sandbox" else ApiFailure):
                search.run()
            assert search.rounds == search.no_improvement == 0
            assert search.record["incomplete_round"] == 1
            assert not (tmp_path / "rejections").exists()


@pytest.mark.parametrize("failure_stage", ["n", "m"])
def test_parent_failure_is_not_rejected_as_child_and_preserves_completed_n(tmp_path, monkeypatch, failure_stage):
    protocol = load_protocol()
    search = Search(
        Cell("AFlow", "IFB"), protocol.seeds["S01"], protocol, None, CellGate(), None, tmp_path, 1
    )
    root = root_graph("IFB")
    candidates = [
        Candidate(
            "AFlow",
            bundle(
                "IFB",
                root.definition["graph"].replace(
                    "op.generation(view)", f'op.generation(op.hint(view, "Short {i}"))'
                ),
                "",
            ),
        )
        for i in range(2)
    ]
    monkeypatch.setattr("rsi_efficiency.methods.aflow.search.draw", lambda s, nodes: nodes[-1])
    monkeypatch.setattr(
        "rsi_efficiency.methods.aflow.evidence._effect", lambda parent, before, after: Effect((Change(0, main=True, counterfactual_request=digest([{}, before.trace[0]["messages"]])),))
    )
    attempted = []
    failure_task = None

    def evolve(candidate, tasks):
        nonlocal failure_task
        attempted.append((candidate.id, search.rounds, len(tasks)))
        if candidate.id == candidates[0].id and search.rounds == 1 and len(tasks) == (10 if failure_stage == "n" else 70):
            failure_task = tasks[0].task_id
            raise episode_module.InvalidCandidate(
                "parent failed", candidate_id=candidate.id, task_id=failure_task
            )
        cost = 100 if candidate == H0 else (60 if candidate.id == candidates[0].id else 50)
        return Measurement(
            candidate, [observed(t.task_id, cost, request=candidate.id, graph=candidate != H0) for t in tasks]
        )

    def propose(*args, **kwargs):
        candidate = candidates[search.rounds]
        return f"<modification>shorter</modification><graph>{candidate.definition['graph']}</graph><prompt></prompt>"

    search.evolve, search.improve = evolve, propose
    search.run(validation=True, validation_rounds=2)
    assert (search.rounds, search.no_improvement) == (2, 1)
    assert list(search.finalists) == [candidates[0].id]
    edge = episode_module.read_json(tmp_path / "aflow/0002/evaluation.json")
    assert edge["reason"] == "invalid_parent"
    assert edge["failure"] == {
        "candidate": candidates[0].id,
        "task_id": failure_task,
        "role": "parent",
        "stage": failure_stage,
        "error": "parent failed",
    }
    assert (edge["n"] is None) if failure_stage == "n" else edge["n"]["tasks"] == 10
    assert edge["m"] is None and edge["n+m"] is None
    assert (candidates[1].id, 1, 70) not in attempted
    assert [p.stem for p in (tmp_path / "rejections").glob("*.json")] == [candidates[0].id]


def test_no_effect_main_length_noise_and_added_review_paid_in_full():
    child = root_graph("IFB")
    baseline = Measurement(H0, [observed("same", 700), observed("review", 500)])
    observed_child = Measurement(
        child,
        [
            observed("same", 12, quality=0, graph=True),
            observed("review", 56, review=17, graph=True),
        ],
    )
    edge = EdgeEvidence.compare(baseline, observed_child)
    assert [row.effect.triggered for row in edge.tasks] == [False, True]
    assert [row.attributable_savings for row in edge.tasks] == [0, -17]
    assert [row.matched_main_calls for row in edge.tasks] == [1, 1]
    assert observed_child.tokens == 34 and observed_child.quality == 0.5


def test_unchanged_main_call_within_changed_episode_has_no_output_credit():
    parent_a = observed("one", 500)
    parent_b = observed("one", 90, request="later")
    child_a = observed("one", 10, graph=True)
    child_b = observed("one", 85, request="mutated", native_request="later", changed=True, graph=True)
    base = Measurement(
        H0,
        [
            Observation(
                Trial(
                    "one",
                    101,
                    1,
                    590,
                    None,
                    {
                        "calls": parent_a.trial.metrics["calls"] + parent_b.trial.metrics["calls"],
                    },
                ),
                parent_a.trace + parent_b.trace,
            )
        ],
    )
    child = Measurement(
        root_graph("HQA"),
        [
            Observation(
                Trial(
                    "one",
                    101,
                    1,
                    95,
                    None,
                    {
                        "calls": child_a.trial.metrics["calls"] + child_b.trial.metrics["calls"],
                        "aflow_decisions": child_a.trial.metrics["aflow_decisions"]
                        + child_b.trial.metrics["aflow_decisions"],
                    },
                ),
                child_a.trace + child_b.trace,
            )
        ],
    )
    (row,) = EdgeEvidence.compare(base, child).tasks
    assert row.raw_savings == 495 and row.attributable_savings == 5


def test_unreached_mutation_after_accepted_parent_has_no_effect():
    root = root_graph("IFB")
    code = root.definition["graph"].replace(
        "return op.generation(view)",
        'return op.generation(op.hint(view, "Keep short"))',
    )
    parent = Candidate("AFlow", bundle("IFB", code, ""))
    child = Candidate(
        "AFlow",
        bundle(
            "IFB",
            code.replace('"Keep short"', '"Select one" if op.explicit_format(view) else "Keep short"'),
            "",
        ),
    )
    base_messages = [{"role": "user", "content": "Name a country."}]
    with Workflow(child.definition) as actual:
        messages = render(
            actual, "IFB", base_messages, "generation", {}, [], None, parameters={}, capture_frame=True
        )
        steps = [step.record() for step in actual.decisions]
    paid_event = {
        "event": "model",
        "stage": "generation",
        "messages": messages,
        "output": {"content": "Italy"},
    }
    after = Observation(
        Trial(
            "one",
            101,
            1,
            30,
            "Italy",
            {
                "calls": [{"stage": "generation", "total_tokens": 30}],
                "aflow_decisions": steps,
            },
        ),
        (paid_event,),
    )
    # A sampled difference in an earlier trajectory can change request text.
    # The parent still renders exactly the same request on the child's actual input.
    before = observed("one", 430, request="unrelated upstream text", graph=True, changed=True)
    edge = EdgeEvidence.compare(Measurement(parent, [before]), Measurement(child, [after]))
    assert not edge.triggered and edge.savings == 0


@pytest.mark.parametrize("extra_cost,extra_quality,expected", [(80, 0.0, True), (120, 1.0, False)])
def test_screen_with_negative_attribution_still_expands(extra_cost, extra_quality, expected):
    candidate = root_graph("HQA")
    first = Comparison(
        Measurement(H0, [observed("n", 100)]),
        Measurement(H0, [observed("n", 100)]),
        Measurement(candidate, [observed("n", 70, graph=True, review=10)]),
    )
    extra = Comparison(
        Measurement(H0, [observed("m", 100)]),
        Measurement(H0, [observed("m", 100)]),
        Measurement(
            candidate,
            [observed("m", extra_cost, quality=extra_quality, request="new", changed=True, graph=True)],
        ),
    )
    requested = []

    def compare(parent, child, tasks, *, stage):
        requested.append(tasks)
        return first if tasks == ["n"] else extra

    edge = {"n": None, "m": None, "n+m": None}
    winner = _evaluate(SimpleNamespace(compare=compare), RoundTasks(["n"], ["m"]), H0, candidate, edge)
    assert requested == [["n"], ["m"]]
    assert edge["n"]["attributable_net_savings"] == -10
    assert edge["n+m"]["child"]["total_quality"] == 1 + extra_quality
    assert (winner is not None) == expected


def test_screen_without_any_trigger_leaves_expansion_unevaluated():
    child = root_graph("IFB")
    base = Measurement(H0, [observed("n", 100)])
    first = Comparison(base, base, Measurement(child, [observed("n", 20, graph=True)]))
    calls = []

    def compare(parent, child, tasks, *, stage):
        calls.append(tasks)
        return first

    edge = {"n": None, "m": None, "n+m": None}
    assert _evaluate(SimpleNamespace(compare=compare), RoundTasks(["n"], ["m"]), H0, child, edge) is None
    assert calls == [["n"]] and edge["m"] is None and edge["n+m"] is None


def test_timeout_with_partial_receipt_cannot_claim_uncompleted_main_request():
    parent = root_graph("IFB")
    before = observed("expired", 400, changed=True, graph=True)
    observed_child = observed("expired", 40, request="other", changed=True, graph=True, review=10)
    incomplete = Observation(
        Trial("expired", 101, 0, 40, None, {**observed_child.trial.metrics, "status": "timeout"}),
        (),
    )
    (row,) = EdgeEvidence.compare(Measurement(parent, [before]), Measurement(parent, [incomplete])).tasks
    assert not row.effect.triggered and row.raw_savings == 360
    assert row.attributable_savings == -10 and row.child_review_tokens == 10


def test_parent_invalid_only_on_observed_child_state_has_no_main_credit():
    root = root_graph("IFB")
    code = root.definition["graph"].replace(
        "return op.generation(view)",
        'return op.generation(view[0] if "country" in view[0]["content"] else view)',
    )
    parent = Candidate("AFlow", bundle("IFB", code, ""))
    base_messages = [{"role": "user", "content": "Name a country."}]
    with Workflow(root.definition) as graph:
        messages = render(
            graph, "IFB", base_messages, "generation", {}, [], None, parameters={}, capture_frame=True
        )
        steps = [step.record() for step in graph.decisions]
    before = observed("one", 400, graph=True)
    after = Observation(
        Trial(
            "one",
            101,
            1,
            20,
            None,
            {"calls": [{"stage": "generation", "total_tokens": 20}], "aflow_decisions": steps},
        ),
        ({"event": "model", "stage": "generation", "messages": messages, "output": {"content": "Italy"}},),
    )
    (row,) = EdgeEvidence.compare(Measurement(parent, [before]), Measurement(root, [after])).tasks
    assert row.effect.replay_detail.startswith("parent_replay_error")
    assert not row.effect.triggered and row.attributable_savings == 0


def test_removed_hqa_review_does_not_hide_later_changed_final_request():
    root = root_graph("HQA").definition["graph"]
    parent = Candidate(
        "AFlow",
        bundle(
            "HQA",
            root.replace(
                "            return op.reasoning(view)",
                '            op.review(view, "Check reasoning.")\n            return op.reasoning(view)',
            ),
            "",
        ),
    )
    child = Candidate(
        "AFlow",
        bundle("HQA", root.replace("op.final(view)", 'op.final(op.hint(view, "Answer briefly."))'), ""),
    )
    text = "\n\n\n".join(demonstrations()) + "\n\nQ: Where?\nA:"
    state = {"native_question": "Where?", "question": "Where?", "paragraphs": [], "sentences": []}

    def measure(policy: Candidate, costs: list[int]) -> Measurement:
        trace, calls = [], []
        amounts = iter(costs)

        def record(stage: str, messages: list[dict]) -> str:
            calls.append({"stage": stage, "total_tokens": next(amounts)})
            trace.append(
                {"event": "model", "stage": stage, "messages": messages, "output": {"content": "OK"}}
            )
            return "OK"

        with Workflow(policy.definition) as graph:
            for stage in ("reasoning", "final"):
                native = chat_messages(text, stage, "Where?", [])
                request = render(
                    graph,
                    "HQA",
                    native,
                    stage,
                    state,
                    trace,
                    lambda msgs: record("review", msgs),
                    parameters={},
                    capture_frame=True,
                )
                record(stage, request)
            trial = Trial(
                "one", 101, 1, sum(costs), None, {"calls": calls, "aflow_decisions": [step.record() for step in graph.decisions]}
            )
        return Measurement(policy, [Observation(trial, tuple(trace))])

    evidence = EdgeEvidence.compare(measure(parent, [10, 100, 90]), measure(child, [5, 10]))
    change = evidence.tasks[0].effect
    assert change.replay_detail == ""
    assert [(c.step, c.review, c.main) for c in change.changes] == [(0, True, False), (1, False, True)]
    assert evidence.savings == 90


def test_parent_n_errors_reach_selection_after_existing_six_round_patience(tmp_path, monkeypatch):
    protocol = load_protocol()
    search = Search(Cell("AFlow", "IFB"), protocol.seeds["S01"], protocol, None, CellGate(), None, tmp_path, 1)
    root = root_graph("IFB")
    graph = root.definition["graph"].replace("op.generation(view)", 'op.generation(op.hint(view, "Brief."))').strip()
    parent = Candidate("AFlow", bundle("IFB", graph, ""))
    monkeypatch.setattr("rsi_efficiency.methods.aflow.search.draw", lambda s, nodes: nodes[-1])
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    search.improve = lambda *args: f"<modification>brief</modification><graph>{graph}</graph><prompt></prompt>"

    def evolve(candidate, tasks):
        if candidate == parent and search.rounds >= 1:
            raise episode_module.InvalidCandidate("unseen parent branch", candidate_id=parent.id, task_id=tasks[0].task_id)
        return Measurement(candidate, [observed(t.task_id, 100 if candidate == H0 else 60,
                           request="native" if candidate == H0 else "changed", changed=candidate != H0,
                           graph=candidate != H0) for t in tasks])

    selected = []

    def observe(candidate, tasks, label, *, capture):
        selected.append((candidate.id, len(tasks)))
        assert label == "selection" and not capture
        return Measurement(candidate, [observed(t.task_id, 100 if candidate == H0 else 60) for t in tasks])

    search.evolve, search.observe = evolve, observe
    assert search.run() == parent
    assert (search.rounds, search.no_improvement, search.budget.remaining) == (7, 6, search.protocol.budget.unique_proposals - 1)
    assert selected == [(H0.id, 54), (parent.id, 54)]
    assert list(search.finalists) == [parent.id]
    assert episode_module.read_json(tmp_path / "deployment.json")["selected"] == parent.id
