"""Public execution semantics and causal pairing, independent of capture or API randomness."""

from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rsi_efficiency.catalog import records
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.evolution import Comparison, RoundTasks
from rsi_efficiency.h0.context import EpisodeContext
from rsi_efficiency.h0.ircot_chat import chat_messages
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.aflow.evidence import EdgeEvidence
from rsi_efficiency.methods.aflow.graph import Candidate as Workflow
from rsi_efficiency.methods.aflow.graph import bundle, render
from rsi_efficiency.methods.aflow.ircot_view import demonstrations
from rsi_efficiency.methods.aflow.records import WorkflowStep
from rsi_efficiency.methods.aflow.search import _evaluate, root_graph
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.protocol import load_protocol


def native(paragraph=""):
    text = "\n\n\n".join(demonstrations()) + "\n\n\n" + paragraph + "\n\nQ: Where?\nA:"
    return chat_messages(text, "final", "Where?", [])


def state(paragraph=""):
    return {"question": "Where?", "native_question": "Where?", "paragraphs": [paragraph] if paragraph else [], "sentences": []}


def test_same_frozen_graph_has_same_public_events_and_requests_in_all_phases(tmp_path):
    root = root_graph("HQA")
    code = root.definition["graph"].replace("return op.final(view)", '''prior = [e for e in op.events if e["event"] == "model"][-1]
        if prior["public_state"]["question"] == "Where?" and prior["parameters"]["seed"] == 101 and prior["request_id"] == 1:
            return op.final(op.hint(view, "Brief."))
        return op.final(view)''')
    candidate = Candidate("AFlow", bundle("HQA", code, ""))
    outputs = []
    for phase, capture, archive in [("evolve", True, True), ("selection", False, False), ("test", False, False), ("evolve", True, False)]:
        requests, archived = [], []

        def send(role, messages, parameters, stage):
            requests.append((role, messages, parameters, stage))
            return {"data": {"choices": [{"message": {"content": "OK"}}], "usage": {}}, "total_tokens": 10}

        protocol = load_protocol()
        with ExitStack() as scope:
            context = EpisodeContext(records("HQA", "evolve")[0], protocol.benchmarks["HQA"], candidate,
                                     tmp_path, 101, protocol.task_model, "paired", capture, send, scope,
                                     archive_event=(lambda event, steps: archived.append((event, steps))) if archive else None)
            context.public_state = state()
            context.complete(native(), stage="reasoning")
            context.public_state["sentences"].append("later reasoning")
            assert context.trace[0]["public_state"]["sentences"] == []
            if capture:
                assert context.workflow.decisions[0].frame.state["sentences"] == []
            context.complete([{"role": "user", "content": "private simulator"}], role="environment", stage="environment")
            context.complete([{"role": "user", "content": "private grading"}], role="evaluator", stage="grading")
            context.complete(native(), stage="final")
            assert len(context.trace) == 2
            assert all("private simulator" not in str(event) and "private grading" not in str(event) for event in context.trace)
            assert context.workflow.decisions[-1].changed
            assert bool(archived) == archive
            outputs.append((requests, context.trace))
            for step in context.workflow.decisions:
                assert WorkflowStep.parse(step.record()) == step
    assert all(output == outputs[0] for output in outputs)
    assert candidate == Candidate("AFlow", bundle("HQA", code, ""))


def test_prior_retrieval_context_cannot_flip_three_token_final_increase_to_positive():
    graph = root_graph("HQA").definition["graph"].replace("op.final(view)", 'op.final(op.hint(view, "Brief."))')
    child = Candidate("AFlow", bundle("HQA", graph, ""))
    short = "Wikipedia Title: A\nSmall public paragraph."
    long = "Wikipedia Title: B\n" + "Different retrieved content. " * 20

    def replay(paragraph, final_cost, candidate):
        prefix = {"event": "retrieval", "documents": [{"title": paragraph, "text": paragraph}]}
        trace = [prefix]
        messages = native(paragraph)
        decisions = None
        if candidate != H0:
            with Workflow(candidate.definition) as execution:
                messages = render(execution, "HQA", messages, "final", state(paragraph), trace, None,
                                  parameters={}, capture_frame=True)
                decisions = [s.record() for s in execution.decisions]
        trace.append({"event": "model", "stage": "final", "messages": messages, "parameters": {}, "output": {"content": "OK"}})
        metrics = {"calls": [{"stage": "final", "total_tokens": final_cost}]}
        if decisions is not None:
            metrics["aflow_decisions"] = decisions
        return Measurement(candidate, [Observation(Trial("paired", 101, 1, final_cost, None, metrics), tuple(trace))])

    observed = replay(short, 103, child)
    same = EdgeEvidence.compare(replay(short, 100, H0), observed).tasks[0]
    diverged = EdgeEvidence.compare(replay(long, 265, H0), observed).tasks[0]
    assert same.attributable_savings == -3
    assert diverged.raw_savings == 162
    assert diverged.attributable_savings == 0
    assert diverged.unsupported_main_steps == (0,)
    assert observed.observations[0].trial.total_tokens == 103


@pytest.mark.parametrize("expression", ["op.native(1)", "op.generation(view, 3)", "op.hint(view)"])
def test_operator_signature_rejected_before_proposal(expression):
    root = root_graph("IFB")
    with pytest.raises(ValueError, match="operator .* arguments"):
        bundle("IFB", root.definition["graph"].replace("op.generation(view)", expression), "")


def test_execution_step_boundary_rejects_malformed_record():
    with Workflow(root_graph("IFB").definition) as workflow:
        render(workflow, "IFB", [{"role": "user", "content": "Answer"}], "generation", {}, [], None)
        record = workflow.decisions[0].record()
    assert WorkflowStep.parse(record).record() == record
    record["reviews"] = "one"
    with pytest.raises(ValueError, match="execution step"):
        WorkflowStep.parse(record)


def test_added_review_is_fully_paid_when_existing_review_randomly_shortens():
    root = root_graph("HQA").definition["graph"]
    first = root.replace("return op.final(view)", 'op.review(view, "Check.")\n        return op.final(view)')
    second = first.replace('op.review(view, "Check.")', 'op.review(view, "Check.")\n        op.review(view, "Check again.")')
    parent = Candidate("AFlow", bundle("HQA", first, ""))
    child = Candidate("AFlow", bundle("HQA", second, ""))

    def measure(candidate, costs):
        trace, calls = [], []
        amounts = iter(costs)

        def record(messages):
            calls.append({"stage": "review", "total_tokens": next(amounts)})
            trace.append({"event": "model", "stage": "review", "messages": messages, "output": {"content": "OK"}})
            return "OK"

        with Workflow(candidate.definition) as workflow:
            messages = render(workflow, "HQA", native(), "final", state(), trace, record,
                              parameters={}, capture_frame=True)
            calls.append({"stage": "final", "total_tokens": next(amounts)})
            trace.append({"event": "model", "stage": "final", "messages": messages, "output": {"content": "OK"}})
            metrics = {"calls": calls, "aflow_decisions": [s.record() for s in workflow.decisions]}
        return Measurement(candidate, [Observation(Trial("paired", 101, 1, sum(costs), None, metrics), tuple(trace))])

    result = EdgeEvidence.compare(measure(parent, [100, 100]), measure(child, [10, 5, 100])).tasks[0]
    assert result.raw_savings == 85
    assert result.attributable_savings == -5


def test_evidenced_context_reduction_keeps_its_paid_savings():
    paragraph = "Wikipedia Title: A\nPublic evidence."
    original = native(paragraph)
    graph = root_graph("HQA").definition["graph"].replace("op.final(view)", "op.final(op.context([], []))")
    child = Candidate("AFlow", bundle("HQA", graph, ""))
    with Workflow(child.definition) as workflow:
        reduced = render(workflow, "HQA", original, "final", state(paragraph), [], None,
                         parameters={}, capture_frame=True)
        steps = [s.record() for s in workflow.decisions]
    assert len(reduced[0]["content"]) < len(original[0]["content"])

    def observation(messages, cost, metrics):
        return Observation(Trial("paired", 101, 1, cost, None, {
            "calls": [{"stage": "final", "total_tokens": cost}], **metrics,
        }), ({"event": "model", "stage": "final", "messages": messages,
              "parameters": {}, "output": {"content": "OK"}},))

    result = EdgeEvidence.compare(
        Measurement(H0, [observation(original, 100, {})]),
        Measurement(child, [observation(reduced, 40, {"aflow_decisions": steps})]),
    )
    assert result.triggered and result.savings == 60


@pytest.fixture
def ircot_replay(tmp_path, monkeypatch):
    from rsi_efficiency.h0 import ircot

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(ircot.HotpotQA, "reset", lambda self, task: None)
    monkeypatch.setattr(ircot.HotpotQA, "step", lambda self, action: {"documents": [
        {"page_id": "one", "title": "Evidence", "text": "The answer is yes."},
    ]})

    def replay(candidate, replies, costs, *, task=None, task_payload=None):
        paid, requests = [], []
        outputs, tokens = iter(replies), iter(costs)

        def send(role, messages, parameters, stage):
            cost = next(tokens)
            requests.append((messages, parameters))
            paid.append({"stage": stage, "total_tokens": cost})
            return {"data": {"choices": [{"message": {"content": next(outputs)}}], "usage": {}},
                    "total_tokens": cost}

        protocol = load_protocol()
        task = task or records("HQA", "evolve")[0]
        with ExitStack() as scope:
            context = EpisodeContext(task, protocol.benchmarks["HQA"], candidate, tmp_path, 101,
                                     protocol.task_model, "offline", True, send, scope,
                                     archive_event=lambda event, steps: None)
            result = ircot.execute(task, task_payload or {"question": "Is the answer yes?", "answer": "yes"}, context)
            metrics = {"calls": paid}
            if candidate != H0:
                metrics["aflow_decisions"] = [step.record() for step in context.workflow.decisions]
            observed = Observation(Trial(task.task_id, 101, result["evaluation"]["quality"],
                                         sum(c["total_tokens"] for c in paid), None, metrics), tuple(context.trace))
        return observed, requests

    return replay


def test_native_ircot_random_exit_after_unchanged_second_request_cannot_qualify(ircot_replay):
    root = root_graph("HQA")
    graph = root.definition["graph"].replace(
        "return op.reasoning(view)",
        'if not op.state["sentences"]:\n                view = op.hint(view, "Brief.")\n            return op.reasoning(view)',
    )
    candidate = Candidate("AFlow", bundle("HQA", graph, ""))
    parent, parent_requests = ircot_replay(H0, ["First fact.", "Second fact.", "The answer is yes.", "The answer is yes."],
                                         [100, 100, 500, 100])
    child, child_requests = ircot_replay(candidate, ["First fact.", "The answer is yes.", "The answer is yes."],
                                       [103, 50, 100])
    assert len(parent_requests) == 4 and len(child_requests) == 3
    assert parent_requests[0] != child_requests[0]
    assert parent_requests[1] == child_requests[1]
    assert EdgeEvidence.compare(Measurement(H0, [parent]), Measurement(candidate, [child])).savings == -3

    def compare(before, after, tasks, *, stage):
        baseline = Measurement(H0, [replace(parent, trial=replace(parent.trial, task_id=t)) for t in tasks])
        measured = Measurement(candidate, [replace(child, trial=replace(child.trial, task_id=t)) for t in tasks])
        return Comparison(baseline, baseline, measured)

    edge = {"n": None, "m": None, "n+m": None}
    assert _evaluate(SimpleNamespace(compare=compare), RoundTasks(list(range(10)), list(range(10, 100))),
                     H0, candidate, edge) is None
    assert edge["n"]["attributable_net_savings"] == -30
    assert edge["n+m"]["attributable_net_savings"] == -300
    assert edge["reason"] == "no_attributable_net_savings"


def test_native_ircot_forced_exit_retains_savings_when_only_usage_receipt_changes(ircot_replay):
    root = root_graph("HQA")
    graph = root.definition["graph"].replace("op.reasoning(view)", "op.reasoning(op.finish_after(view, 2))")
    candidate = Candidate("AFlow", bundle("HQA", graph, ""))
    parent, before = ircot_replay(H0, ["First fact.", "Second fact.", "The answer is yes.", "The answer is yes."],
                                 [100, 100, 8235, 100])
    child, after = ircot_replay(candidate, ["First fact.", "Second fact.", "The answer is yes."], [101, 100, 100])
    assert len(before) == 4 and len(after) == 3 and before[:2] == after[:2]
    assert child.trial.metrics["aflow_decisions"][1]["forced_final"]
    result = EdgeEvidence.compare(Measurement(H0, [parent]), Measurement(candidate, [child]))
    assert result.savings == 8235
    assert result.tasks[0].raw_savings == 8234


def test_ircot_forced_exit_uses_parsed_state_and_still_qualifies(ircot_replay, monkeypatch):
    from rsi_efficiency.h0 import ircot

    task = records("HQA", "evolve")[0]
    before, _ = ircot_replay(
        H0, ["First fact.", "Second fact.", "The answer is yes.", "The answer is yes."],
        [8136, 8522, 8820, 8749], task=task,
    )
    models = [event for event in before.trace if event["event"] == "model"]
    root = root_graph("HQA")
    graph = root.definition["graph"].replace("op.reasoning(view)", "op.reasoning(op.finish_after(view, 2))")
    candidate = Candidate("AFlow", bundle("HQA", graph, ""))
    def parsed(row):
        return [e for e in row.trace if e["event"] == "ircot_state"
                and e["stage"] == "step_by_step_cot_reasoning_gen"]

    for changed, suffix in ((1, ""), (0, " "), (1, " ")):
        retrievals = iter(e for e in before.trace if e["event"] == "retrieval")

        def retrieve(self, action):
            event = next(retrievals)
            assert action.arguments["query"] == event["query"]
            return {"documents": event["documents"]}

        monkeypatch.setattr(ircot.HotpotQA, "step", retrieve)
        replies = [e["output"]["content"] for e in (*models[:2], models[-1])]
        replies[changed] += suffix
        after, requests = ircot_replay(
            candidate, replies,
            [8136, 8522, 8749], task=task,
        )
        assert requests[:2] == [(e["messages"], e["parameters"]) for e in models[:2]]
        assert before.trial.quality == after.trial.quality == 1
        assert (before.trial.total_tokens, after.trial.total_tokens) == (34227, 25407)
        assert len(requests) == 3 and after.trial.metrics["aflow_decisions"][1]["forced_final"]
        assert parsed(before)[:2] == parsed(after)
        assert [e["output"]["content"] for e in after.trace if e["event"] == "model"] == replies
        evidence = EdgeEvidence.compare(Measurement(root, [before]), Measurement(candidate, [after]))
        assert evidence.savings == evidence.tasks[0].raw_savings == 8820

    def compare(parent, child, tasks, *, stage):
        prior = [replace(before, trial=replace(before.trial, task_id=t)) for t in tasks]
        current = [replace(after, trial=replace(after.trial, task_id=t)) for t in tasks]
        return Comparison(Measurement(H0, prior), Measurement(root, prior), Measurement(candidate, current))

    edge = {"n": None, "m": None, "n+m": None}
    assert _evaluate(SimpleNamespace(compare=compare), RoundTasks(list(range(10)), list(range(10, 100))),
                     root, candidate, edge) is not None
    assert edge["n+m"]["attributable_net_savings"] == 882000 and edge["reason"] == "qualified"


def test_native_ircot_forced_exit_does_not_hide_different_parsed_response(ircot_replay):
    root = root_graph("HQA")
    graph = root.definition["graph"].replace("op.reasoning(view)", "op.reasoning(op.finish_after(view, 2))")
    candidate = Candidate("AFlow", bundle("HQA", graph, ""))
    before, parent_requests = ircot_replay(H0, ["First fact.", "Second fact.", "The answer is yes.", "The answer is yes."],
                                         [100, 100, 500, 100])
    after, child_requests = ircot_replay(candidate, ["First fact.", "Different second fact.", "The answer is yes."],
                                       [100, 100, 100])
    assert parent_requests[:2] == child_requests[:2]
    evidence = EdgeEvidence.compare(Measurement(H0, [before]), Measurement(candidate, [after]))
    assert evidence.tasks[0].raw_savings == 500 and evidence.savings == 0


def test_native_parser_equivalence_does_not_hide_random_graph_visible_branch(ircot_replay):
    graph = root_graph("HQA").definition["graph"].replace("return op.reasoning(view)", '''prior = [e for e in op.events if e["event"] == "model" and e["stage"] == "reasoning"]
            if len(prior) == 2 and prior[-1]["output"]["content"].endswith(" "):
                view = op.hint(view, "Be brief.")
            return op.reasoning(view)''')
    parent = Candidate("AFlow", bundle("HQA", graph, ""))
    child_graph = graph.replace("return op.reasoning(view)", '''if not op.state["sentences"]:
                view = op.hint(view, "Brief.")
            return op.reasoning(view)''')
    child = Candidate("AFlow", bundle("HQA", child_graph, ""))
    before, parent_requests = ircot_replay(parent,
        ["First fact.", "Second fact.", "Third fact.", "The answer is yes.", "The answer is yes."],
        [100, 100, 100, 500, 100])
    after, child_requests = ircot_replay(child,
        ["First fact. Unused sentence.", "Second fact. ", "The answer is yes.", "The answer is yes."],
        [103, 50, 50, 100])
    assert parent_requests[1] == child_requests[1] and parent_requests[2] != child_requests[2]
    evidence = EdgeEvidence.compare(Measurement(parent, [before]), Measurement(child, [after]))
    assert evidence.tasks[0].raw_savings == 597 and evidence.savings == -3
