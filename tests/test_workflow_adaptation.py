import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rsi_efficiency.catalog import records
from rsi_efficiency.common import ROOT
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.evolution import RoundTasks
from rsi_efficiency.h0.ircot_chat import chat_messages
from rsi_efficiency.methods.aflow.graph import Candidate as Graph
from rsi_efficiency.methods.aflow.graph import bundle, render
from rsi_efficiency.methods.aflow.ircot_view import Frame, demonstrations
from rsi_efficiency.methods.aflow.operators import answer_path, constraints, explicit_format
from rsi_efficiency.methods.aflow.views import CandidateError
from rsi_efficiency.methods.harnessmm import app_authoring, authoring
from rsi_efficiency.methods.harnessmm.controller import Pair, PublicFeatures, Router, features, fit
from rsi_efficiency.methods.harnessmm.hooks import alf_ask
from rsi_efficiency.methods.harnessmm.policy import DEFAULT
from rsi_efficiency.methods.harnessmm.routing import public_task
from rsi_efficiency.methods.harnessmm.runtime import Runtime
from rsi_efficiency.methods.harnessmm.training import Population
from rsi_efficiency.protocol import load_protocol
from rsi_efficiency.validate_workflows import controls


@pytest.mark.parametrize(
    "task,branch",
    [
        ("Choose one of: A, B.", "options"),
        ("Separate lines with a single space.", "layout"),
        ("Explain in at least 30 words. Choose one of: A, B.", ""),
    ],
)
def test_ifb_pregeneration(task, branch):
    msg = [{"role": "user", "content": task}]
    assert explicit_format(msg) == branch
    assert answer_path(msg, "counted")[0]["content"].startswith(task)
    if "at least" in task:
        assert set(constraints(msg)) >= {"explanation", "length_floor", "count"}


def test_hqa_host_and_unmodified_graph():
    question = "Where?"
    native = (
        "\n\n\n".join(demonstrations())
        + "\n\n\nWikipedia Title: A\nx\n\nWikipedia Title: B\ny\n\nQ: Where?\nA: Accepted."
    )
    for stage in ("reasoning", "final"):
        m = chat_messages(native, stage, question, ["Accepted."])
        state = {
            "question": question,
            "native_question": question,
            "sentences": ["Accepted."],
            "paragraphs": ["Wikipedia Title: A\nx", "Wikipedia Title: B\ny"],
        }
        f = Frame.read(m[0]["content"], question, tuple(state["paragraphs"]))
        assert f.view(None, None) == m
        view = f.view([1], [1])[0]["content"]
        assert view == demonstrations()[1] + "\n\n\nWikipedia Title: B\ny" + f.suffix
        assert all(s in view for s in ("Q: Where?", "Accepted.", "[Chat interface contract]"))
        with pytest.raises(CandidateError):
            f.view([13], [])
        for name, candidate in controls("HQA").items():
            if name == "h0":
                continue
            with Graph(candidate.definition) as g:
                out = render(g, "HQA", m, stage, state, [], None)
                assert (out != m) == (name == "context_only")
                assert (g.finish_after == 1) == (stage == "reasoning" and name == "hop_only")
        graph = "class Workflow:\n    def __call__(self,stage,op):\n        v=op.native()\n        v[0]['content']='other question'\n        return op.reasoning(v)"
        with Graph(bundle("HQA", graph, "")) as g, pytest.raises(CandidateError):
            render(g, "HQA", m, "reasoning", state, [], None)


@pytest.mark.parametrize("domain,total,extra", [("ALF", 422, 90), ("TAU", 30, 30), ("APP", 40, 50)])
@pytest.mark.usefixtures("router_inputs")
def test_actual_fit_excludes_only_expansion_ids(domain, total, extra):
    rows = records(domain, "evolve")
    protocol = load_protocol()
    batch = RoundTasks.draw(rows, 11, 1, protocol.evolve)
    # Group labels, not the public feature values, govern fold assignment.
    pop = Population.build(rows, 11)
    train = pop.excluding(batch.m).records
    assert (len(train), len(batch.m)) == (total, extra)
    assert set(r.task_id for r in train) == {r.task_id for r in rows} - {r.task_id for r in batch.m}
    assert {r.task_id for r in batch.n} <= {r.task_id for r in train}
    assert {r.group_id for r in train} & {r.group_id for r in batch.m}


def test_sparse_population_fit_raw_tokens_with_quality_floor():
    rows = []
    for i in range(20):
        # Two tasks per group with opposite outcomes. Absolute savings dominate
        # the small raw loss on the expensive cohort and the full quality guard.
        for j in (0, 1):
            f = PublicFeatures("on" if i % 2 == 0 else "off", (float(i % 2),))
            rows.append(
                Pair(
                    f"{i}:{j}",
                    str(i),
                    f,
                    -1.0 if i == 0 and j == 0 else 0.0,
                    (-900 if j == 0 else 80) if i % 2 == 0 else 450,
                )
            )
    rows.append(Pair("single", "unique", PublicFeatures("unsupported", (0.0,)), 0.0, -999))
    router, a = fit(rows, 11)
    assert router is not None and a["tasks"] == 41 and a["groups"] == 21
    assert a["oof_token_delta"] == -8200 and a["oof_mean_quality_delta"] == pytest.approx(-1 / 41)
    assert router.route(rows[0].public) and not router.route(rows[-1].public)
    cold = Router(**router.freeze("", a)["router"])
    assert cold.route(rows[0].public)
    assert fit([replace(r, token_delta=15) for r in rows], 11)[0] is None


def test_tau_visible_support_across_businesses(monkeypatch):
    monkeypatch.setattr("rsi_efficiency.methods.harnessmm.routing._tau_policy", lambda d: f"Policy for {d}")
    keys = {}
    for r in records("TAU", "evolve"):
        a = public_task(r, {})
        assert a == public_task(r, {"user_scenario": "different private goal", "evaluation_criteria": {}})
        keys.setdefault(r.stratum, set()).add(features(a["public_prompt"], r.stratum).key)
    assert keys == {d: {d} for d in ("airline", "retail", "telecom")}


def wrapped(tool, value):
    return {
        "content": None,
        "tool_calls": [{"id": "call-test", "function": {"name": tool, "arguments": json.dumps(value)}}],
    }


def test_app_invalid_metadata_is_discarded_and_literal_code_survives():
    root = '```python\nprint("<CHISEL_PLAN>")\n```'
    turn = app_authoring.project(wrapped(app_authoring.NAME, {"root_response": root, "candidates": "bad"}))
    assert (turn.response, turn.bank) == (root, "")
    mixed = "<CHISEL_PLAN>\n```python\nprint('bad')\n```</CHISEL_PLAN>\n" + root
    turn = app_authoring.project(wrapped(app_authoring.NAME, {"root_response": mixed, "candidates": []}))
    assert turn.bank == "" and turn.response.strip() == root
    assert app_authoring.project({"content": root}).response == root
    turn = app_authoring.project(wrapped(app_authoring.NAME, {"root_response": root, "candidates": []}))
    assert turn.bank and turn.response == root


def test_tau_projection_preserves_root_once_on_bad_bank():
    value = {
        "assistant_content": None,
        "native_tool_calls": [{"name": "read", "arguments": {"id": "2"}}],
        "candidates": {},
    }
    turn = authoring.project_tau_turn(wrapped(authoring.TAU_TURN_TOOL, value))
    assert turn.content is None and turn.error and len(turn.calls) == 1 and not turn.bank
    assert turn.calls[0]["arguments"] == {"id": "2"}
    with pytest.raises(authoring.ProviderAuthorFormatError):
        authoring.project_tau_turn(wrapped(authoring.TAU_TURN_TOOL, {**value, "native_tool_calls": [1]}))


def test_tau_author_wire_and_projection_match_native_text_turns():
    from jsonschema import Draft202012Validator

    tool = SimpleNamespace(
        name="read", openai_schema={"function": {"name": "read", "parameters": {"type": "object"}}}
    )
    contract = authoring.tau_turn_tools([tool], DEFAULT, ["read"])[0]["function"]["parameters"]
    wire = Draft202012Validator(contract)
    call = {"name": "read", "arguments": {}}
    for text, calls, valid in (
        (None, [call], True),
        ("", [call, call], False),
        ("Please confirm.", [], True),
        ("Please confirm.", [call], False),
        (" ", [], False),
    ):
        value = {"assistant_content": text, "native_tool_calls": calls, "candidates": []}
        assert wire.is_valid(value) == valid
        if valid:
            turn = authoring.project_tau_turn(wrapped(authoring.TAU_TURN_TOOL, value))
            assert turn.content == text and len(turn.calls) == len(calls)
        else:
            with pytest.raises(authoring.ProviderAuthorFormatError):
                authoring.project_tau_turn(wrapped(authoring.TAU_TURN_TOOL, value))


def runtime(tmp_path, mode="on"):
    return Runtime(
        SimpleNamespace(
            request={
                "benchmark_id": "ALF",
                "task_id": "demo",
                "seed": 101,
                "episode": "demo",
                "hmm_mode": mode,
                "hmm_instruction": json.dumps(DEFAULT),
            },
            work=tmp_path,
            event=lambda *a, **kw: None,
        )
    )


@pytest.mark.parametrize("purpose", ["code_check", "restart_step", None])
def test_alf_native_short_path(tmp_path, purpose):
    rt = runtime(tmp_path)
    rt.alf_purpose = purpose
    assert alf_ask(rt, "original", lambda text: text, None) == "original"
    assert rt.counts["author_calls"] == rt.counts["substitutions"] == 0


def successor(tool, args, needle):
    return {
        "candidate_id": "A",
        "predecessor_id": "root",
        "tool": tool,
        "arguments": args,
        "guard": {"return_code": 0, "stdout_contains": needle},
        "required_receipt_fields": ["stdout", "return_code"],
        "expected_local_cost": {"selector_upper_tokens": 8192},
        "dependency_ids": [],
    }


@pytest.mark.parametrize(
    "mode,changed,certificates", [("on", False, 1), ("authorship_only", False, 0), ("on", True, 0)]
)
def test_alf_certificate_requires_existing_exact_ask_and_receipt(tmp_path, mode, changed, certificates):
    from rsi_efficiency.h0.adaplanner_chat import extract_solution, parse_plan
    from rsi_efficiency.methods.harnessmm.hooks import alf_before, alf_plan_selected

    rt = runtime(tmp_path, mode)
    rt.ctx.last_tokens = 2200
    rt.alf_purpose = "initial_plan"
    future = "Which lamp is on the desk?"
    node = successor("alf_ask", {"prompt": future, "answer": "lamp 1"}, "lamp 1")
    bank = {"root_action": "go to desk 1", "candidates": [node]}
    plan = (
        "def solution(agent, start_from=1):\n    # HMM_BANK: "
        + json.dumps(bank)
        + "\n    agent.goto('desk 1')\n    ask("
        + repr(future)
        + ")"
    )
    clean = alf_ask(rt, "native", lambda _: plan, extract_solution)
    assert "HMM_BANK" not in clean
    rt.alf_purpose = "code_check"
    assert alf_ask(rt, "Is this correct?", lambda text: text, None) == "Is this correct?"
    alf_plan_selected(rt, parse_plan(clean))
    rt.after_tool(alf_before(rt, "go to desk 1"), "On the desk you see a lamp 1.")
    completed = alf_ask(rt, future + "?" if changed else future, lambda _: "native answer", None)
    assert completed == ("lamp 1" if certificates else "native answer")
    assert rt.counts["certificates"] == rt.counts["substitutions"] == certificates


@pytest.mark.parametrize(
    "mutation,intervening_user,expected", [(False, False, 1), (True, False, 0), (False, True, 0)]
)
def test_tau_fast_read_requires_same_visible_user_and_immediate_receipt(
    tmp_path, mutation, intervening_user, expected
):
    from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage

    from rsi_efficiency.methods.harnessmm.hooks import tau_generate
    from rsi_efficiency.methods.harnessmm.runtime import schema

    rt = runtime(tmp_path)
    rt.ctx.last_tokens = 3000
    rt.tau_env = SimpleNamespace(_is_mutating_tool=lambda name: mutation and name == "followup")
    tools = [
        SimpleNamespace(name=name, openai_schema={"function": schema(name, {"id": {"type": "string"}})})
        for name in ("lookup", "followup")
    ]
    root = ToolCall(id="root-call", name="lookup", arguments={"id": "A"})
    messages = [UserMessage(role="user", content="Read A and B.")]
    bank = (
        "<CHISEL_PLAN>"
        + json.dumps({"candidates": [successor("followup", {"id": "B"}, "found")]})
        + "</CHISEL_PLAN>"
    )
    first = tau_generate(
        rt,
        messages,
        tools,
        lambda _: (AssistantMessage(role="assistant", content=None, tool_calls=[root]), bank),
    )
    rt.after_tool(rt.before_tool(root.name, root.arguments, root.id), "found")
    messages += [first, ToolMessage(role="tool", id=root.id, requestor="assistant", content="found")]
    if intervening_user:
        messages.append(UserMessage(role="user", content="Cancel B."))
    msg = tau_generate(
        rt, messages, tools, lambda _="": (AssistantMessage(role="assistant", content="Please confirm."), "")
    )
    if expected:
        (call,) = msg.tool_calls
        rt.after_tool(rt.before_tool(call.name, call.arguments, call.id), "done")
    else:
        assert msg.content == "Please confirm."
    assert rt.counts["certificates"] == expected


def test_visible_json_never_executes_or_transmits_the_bank():
    code = "```python\nprint(3)\n```"
    envelope = {"root_response": code, "candidates": [{"code": "not executable"}]}
    turn = app_authoring.project({"content": json.dumps(envelope)})
    assert turn.response == code and not turn.bank
    env = {
        "assistant_content": None,
        "native_tool_calls": [{"name": "read", "arguments": {"id": "A"}}],
        "candidates": [1],
    }
    root = authoring.project_tau_turn({"content": json.dumps(env)}, "episode1-turn9")
    assert root.calls == [{"id": "episode1-turn9-native-0", "name": "read", "arguments": {"id": "A"}}]
    assert root.content is None and not root.bank and root.error
    with pytest.raises(authoring.ProviderAuthorFormatError):
        authoring.project_tau_turn({"content": '{"native_tool_calls":broken'})


def test_historical_options_graph_changes_only_its_public_request():
    graph = """class Workflow:
    def __call__(self, stage, op):
        view = op.native()
        if op.explicit_format(view) == "options":
            view = op.hint(view, prompt_custom.OPTIONS)
        return op.generation(view)"""
    hint = (
        "Use the requested option wording. Omit unrequested explanation. "
        "Preserve all explicit constraints, including required explanations and minimum length."
    )
    with Graph(bundle("IFB", graph, "OPTIONS = " + repr(hint))) as g:
        for task, hit in (
            ("Choose one of A or B", True),
            ("Use a new line", False),
            ("Explain both options", False),
        ):
            native = [{"role": "user", "content": task}]
            view = render(
                g, "IFB", native, "generation", {}, [], None, parameters={"max_tokens": 32768, "seed": 101}
            )
            assert view == [{"role": "user", "content": task + ("\n\n" + hint if hit else "")}]


def test_native_final_copies_trimmed_question_but_keeps_original_contract():
    question = "Who won? "
    paragraph = "Wikipedia Title: A\nThe first clue.\n\nWikipedia Title: literal text within A."
    native = "\n\n\n".join(demonstrations()) + "\n\n\n" + paragraph + "\n\nQ: Who won?\nA:"
    messages = chat_messages(native, "final", question, ["Accepted sentence."])
    state = {
        "question": question,
        "native_question": question.strip(),
        "sentences": ["Accepted sentence."],
        "paragraphs": [paragraph],
    }
    graph = controls("HQA")["context_only"]
    with Graph(graph.definition) as g:
        view = render(g, "HQA", messages, "final", state, [], None)
    assert paragraph in view[0]["content"]
    assert view[0]["content"].endswith(messages[0]["content"].split("\n\nQ: Who won?\nA:")[-1])
    assert json.loads(view[0]["content"].splitlines()[-1])["current_question"] == question


@pytest.mark.usefixtures("router_inputs")
def test_full_population_policy_reuses_unrouted_h0_receipts():
    from rsi_efficiency.measurement import Measurement
    from rsi_efficiency.methods.candidate import H0
    from rsi_efficiency.methods.harnessmm.routing import source_hashes
    from rsi_efficiency.methods.harnessmm.search import control, routed_measure

    tasks = [
        next(r for r in records("TAU", "evolve") if r.stratum == d) for d in ("airline", "retail", "telecom")
    ]
    router = Router(("retail",), 1.0, (0.0,) * 8, 0.0)
    policy = router.freeze(control("TAU"), {"sources": source_hashes("TAU")})

    def obs(r, tokens):
        return Observation(Trial(r.task_id, 101, 1.0, tokens, "", {"model_calls": 2}), ())

    baseline = Measurement(H0, [obs(r, 100) for r in tasks])

    def observe(candidate, rows):
        assert [r.stratum for r in rows] == ["retail"]
        return Measurement(candidate, [obs(rows[0], 10)])

    measured, ledger = routed_measure(policy, tasks, baseline, observe)
    assert [r["routed"] for r in ledger] == [False, True, False]
    assert measured.tokens == 70 and measured.quality == 1.0
    assert measured.observations[0] is baseline.observations[0]


def test_historical_native_tau_multi_action_is_preserved():
    commands = [
        {"id": f"original-{i}", "function": {"name": "read", "arguments": json.dumps({"n": i})}}
        for i in (1, 2)
    ]
    turn = authoring.project_tau_turn({"content": None, "tool_calls": commands})
    assert turn.calls == [{"id": f"original-{i}", "name": "read", "arguments": {"n": i}} for i in (1, 2)]
    assert not turn.bank


@pytest.mark.parametrize("change", ["unknown", "replaced", "intervening", "match"])
def test_compact_alf_bank_expires_with_native_plan_and_first_receipt(tmp_path, change):
    from rsi_efficiency.h0.adaplanner_chat import extract_solution, parse_plan
    from rsi_efficiency.methods.harnessmm.hooks import alf_before, alf_plan_selected

    rt = runtime(tmp_path)
    rt.ctx.last_tokens = 2200
    rt.alf_purpose = "initial_plan"
    prompt = "Which lamp is on the desk?"
    bank = ["go to desk 1", prompt, "lamp 1", "you see a lamp 1"]
    plan = (
        "def solution(agent, start_from=1):\n    # HMM_BANK: "
        + json.dumps(bank)
        + "\n    agent.goto('desk 1')\n    ask("
        + repr(prompt)
        + ")"
    )
    clean = alf_ask(rt, "native", lambda _: plan, extract_solution)
    alf_plan_selected(rt, parse_plan(clean.replace("desk 1", "desk 2") if change == "replaced" else clean))
    rt.after_tool(
        alf_before(rt, "go to desk 1"), "you see a mug" if change == "unknown" else "you see a lamp 1"
    )
    if change == "intervening":
        rt.after_tool(alf_before(rt, "go to desk 2"), "you see a lamp 1")
    answer = alf_ask(rt, prompt, lambda _: "native", None)
    assert (answer == "lamp 1") == (change == "match")
    assert rt.counts["certificates"] == int(change == "match")
    assert rt.counts["alf_window"]["literal_guard_passed"] == int(change == "match")
    if change == "unknown":
        assert rt.counts["guard_rejections"]["guard_false"] == 1


@pytest.mark.parametrize(
    "domain,read,write",
    [
        ("airline", "get_reservation_details", "update_reservation_baggages"),
        ("retail", "get_order_details", "exchange_delivered_order_items"),
        ("telecom", "get_customer_by_phone", "enable_roaming"),
    ],
)
def test_tau_policy_disables_authorship_and_clears_stale_graph(tmp_path, domain, read, write):
    import importlib

    from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage

    from rsi_efficiency.methods.harnessmm.hooks import tau_generate

    if not (ROOT / records("TAU", "evolve")[0].source).is_file():
        pytest.skip("Run rsi prepare TAU to test the native environment")
    env = importlib.import_module(f"tau2.domains.{domain}.environment").get_environment()
    assert not env._is_mutating_tool(read) and env._is_mutating_tool(write)

    def action(name, ident):
        return [
            AssistantMessage(
                role="assistant", content=None, tool_calls=[ToolCall(id=ident, name=name, arguments={})]
            ),
            ToolMessage(role="tool", id=ident, requestor="assistant", content="same public receipt"),
        ]

    start = [UserMessage(role="user", content="Read the status.")]
    cases = {
        "write": start + action(write, "w1") + action(write, "w2"),
        "confirmation": start
        + [
            AssistantMessage(role="assistant", content="Please confirm these details and price."),
            UserMessage(role="user", content="Yes"),
        ],
        "repeated_no_progress": start + action(read, "r1") + action(read, "r2"),
    }
    for kind, history in cases.items():
        dest = tmp_path / kind
        dest.mkdir()
        rt = runtime(dest)
        rt.tau_env = env
        rt.bank = {"candidates": [{"candidate_id": "A"}]}
        rt.messages = [{"role": "assistant", "content": []}]
        calls = []

        def native(instruction=""):
            calls.append(instruction)
            return AssistantMessage(role="assistant", content="Native response"), ""

        assert tau_generate(rt, history, env.get_tools(), native).content == "Native response"
        assert calls == [""] and rt.bank is None and rt.pending is None
        assert rt.counts["native_by_stage"] == {"native_" + kind: 1}
        assert rt.counts["certificates"] == rt.counts["author_calls"] == 0
