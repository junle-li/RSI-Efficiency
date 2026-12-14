from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pytest

from rsi_efficiency.api import ApiFailure, ApiSettings, CellGate, Endpoint
from rsi_efficiency.api.types import Failure
from rsi_efficiency.budget import SearchStopped
from rsi_efficiency.catalog import records
from rsi_efficiency.common import ROOT, atomic_json, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.episodes import Episodes, InvalidCandidate
from rsi_efficiency.evolution import RoundTasks
from rsi_efficiency.h0.context import EpisodeContext
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.rrsi.evidence import Evidence, Trace, attribution, summarize
from rsi_efficiency.methods.rrsi.policy_worker import allowed_path, changed_targets, read_policy
from rsi_efficiency.methods.rrsi.search import Evolution
from rsi_efficiency.protocol import Cell, load_protocol
from rsi_efficiency.search import Measurement, Search


def observation(task, quality, cost, stage="generation", role="task", seed=101):
    receipts = [
        {
            "role": role,
            "stage": stage,
            "total_tokens": cost,
            "prompt_tokens": 2,
            "completion_tokens": cost - 2,
            "finish_reason": "stop",
        }
    ]
    return Observation(Trial(task, seed, quality, cost, "", {"calls": receipts}), ())


def test_tau_all_role_usage_private_scores_and_paired_attribution():
    rows = records("TAU", "evolve")[:1]
    obs = observation(rows[0].task_id, 1, 8, "agent_response")
    calls = obs.trial.metrics["calls"] + [
        {
            "role": role,
            "stage": stage,
            "total_tokens": 6,
            "prompt_tokens": 3,
            "completion_tokens": 3,
            "finish_reason": "stop",
        }
        for role, stage in (("environment", "user_response"), ("evaluator", "judge"))
    ]
    obs = Observation(
        replace(obs.trial, total_tokens=20, metrics={"calls": calls, "nl_assertions": ["PRIVATE"]}), ()
    )
    baseline = Evidence.collect(Measurement(H0, [obs]), rows, traces=True)
    calls = [{**calls[0], "completion_tokens": 4, "total_tokens": 6}, *calls[1:]]
    shorter = Observation(replace(obs.trial, total_tokens=18, metrics={"calls": calls}), ())
    candidate = Evidence.collect(Measurement(Candidate("RRSI", {}), [shorter]), rows, traces=True)
    (alias,) = baseline.traces
    assert "PRIVATE" not in baseline.traces[alias].header()
    paired, feedback = attribution(
        baseline, candidate, baseline, [{"id": "E", "cost_lever": "output", "predicted_affected": [alias]}]
    )
    assert paired[alias]["by_stage"]["task/agent_response"]["output"] == -2
    assert paired[alias]["by_stage"]["environment/user_response"]["total"] == 0
    assert paired[alias]["by_stage"]["evaluator/judge"]["total"] == 0
    assert paired[alias]["delta_tokens"] == -2
    assert feedback["predictions"][0]["saved_tokens"] == [alias]
    assert feedback["predictions"][0]["observed_deltas"][alias]["delta_output"] == -2
    with pytest.raises(ValueError, match="receipts disagree"):
        summarize("TAU", Observation(replace(obs.trial, total_tokens=8), ()))


def scripted_evolution(tmp_path, group, costs, verdicts):
    protocol = load_protocol()
    search = Search(Cell("RRSI", "IFB"), protocol.seeds[group], protocol, None, CellGate(), None, tmp_path, 1)
    saved = []
    investigated = []

    def measure(candidate, rows):
        cost = 100 if candidate == H0 else int(candidate.definition["answer"]["instruction"])
        if candidate != H0:
            investigated.append(("execute", cost))
        return Measurement(candidate, [observation(r.task_id, 1, cost, seed=search.seeds.test) for r in rows])

    search.evolve = measure
    search.nominate = saved.append
    search.round_tasks = lambda _: RoundTasks(list(search.train[:10]), list(search.train[10:80]))
    evolution = Evolution(search)
    source = ROOT / "configs/rrsi/IFB/harness"
    assert not allowed_path("hooks.py", ("answer",), "IFB")
    assert read_policy(source, "IFB", ("answer",)) == {"answer": {"instruction": ""}}
    assert evolution.domain.reachable == ("prompt",)

    drafts = iter(costs)
    reviews = iter(verdicts)
    evolution.analyze = lambda domain, traces, *_: {"tasks": len(traces)}
    evolution.review = lambda *args, **kwargs: {"verdict": next(reviews)}

    def propose(domain, directory, *args, **kwargs):
        cost = next(drafts)
        investigated.append(("draft", cost))
        (directory / "answer.json").write_text(json.dumps({"instruction": str(cost)}))
        return {
            "status": "done",
            "summary": "cost",
            "targets_mode": "calls",
            "edits": [
                {
                    "id": "E",
                    "hypothesis": "reduce repeated tokens",
                    "cost_lever": "output",
                    "targets": ["answer.instruction"],
                    "predicted_affected": list(kwargs["traces"]),
                }
            ],
        }

    evolution.propose = propose
    return evolution, saved, investigated


@pytest.mark.parametrize("group", ["S01", "S02"])
def test_both_drafts_close_before_evaluation_and_only_winner_advances(tmp_path, group):
    evolution, saved, investigated = scripted_evolution(
        tmp_path,
        group,
        [80, 79, 60, 59, 61, 62],
        ["reject", "accept", "reject", "accept", "accept", "accept"],
    )
    search = evolution.search
    comparisons = []
    compare = search.compare

    def paired_compare(parent, child, tasks, *, stage):
        comparisons.append((parent.id, stage, [r.task_id for r in tasks]))
        return compare(parent, child, tasks, stage=stage)

    search.compare = paired_compare
    assert evolution.round(1)
    batch = search.round_tasks(1)
    assert comparisons == [
        (H0.id, stage, [r.task_id for r in tasks])
        for _ in range(2) for stage, tasks in (("n", batch.n), ("m", batch.m))
    ]
    assert evolution.prior["tasks"] == 10
    assert investigated[:4] == [("draft", 80), ("draft", 79), ("draft", 60), ("draft", 59)]
    assert all(kind == "execute" and cost in (79, 59) for kind, cost in investigated[4:])
    assert len(search.budget.proposals) == 4
    assert len(saved) == 1 and evolution.parent == saved[0]
    assert saved[0].definition["answer"]["instruction"] == "59"
    audit = read_json(tmp_path / "rrsi/0001/round.json")
    assert [v["adopted"] for v in audit["variants"]] == [False, False, False, True]
    assert not evolution.round(2)
    assert len(saved) == 1 and evolution.parent == saved[0]
    audit = read_json(tmp_path / "rrsi/0002/round.json")
    for row in audit["variants"]:
        batches = row["batches"]
        assert batches["n"]["tasks"] == 10 and batches["m"] is None and batches["n+m"] is None
    assert not search.measurements
    assert not any("selection" in x for x in evolution.history)

    from rrsi import propose as role

    root = search.evolve(H0, search.train[:1])
    summary = summarize("IFB", root.observations[0])
    trace = Trace(summary, ({"first": 1}, {"second": "X" * 70_000 + "THE_END"}, {"third": 3}))
    page = role._read_trace(evolution.domain, {"a": trace}, "a", 2, 2, True, 0)
    assert "[step 1]" not in page and "[step 3]" not in page and "next offset" in page
    assert "THE_END" in role._read_trace(evolution.domain, {"a": trace}, "a", 2, 2, True, role.TRACE_READ_CAP)


@pytest.mark.parametrize(
    "verdicts,variants,winner",
    [
        (["accept", "reject"], [1, 2], "80"),
        (["reject", "accept"], [1, 1], "60"),
        (["accept", "accept"], [1, 2], "60"),
        (["reject", "reject"], [1, 1], None),
    ],
)
def test_rrsi_settles_last_two_reviews(tmp_path, verdicts, variants, winner):
    evolution, nominated, _ = scripted_evolution(tmp_path, "S01", [80, 60], verdicts)
    search = evolution.search
    search.budget.proposals.update(str(i) for i in range(search.budget.limits.unique_proposals - 2))
    assert evolution.round(1) is (winner is not None)
    assert search.rounds == 1 and search.no_improvement == int(winner is None)
    assert len(search.budget.proposals) == search.budget.limits.unique_proposals
    round_log = read_json(tmp_path / "rrsi/0001/round.json")
    assert [row["variant"] for row in round_log["variants"]] == variants
    for verdict, row in zip(verdicts, round_log["variants"], strict=True):
        if verdict == "accept":
            assert row["batches"]["n+m"]["tasks"] == 80
        else:
            assert row["status"] == "critic_reject" and "batches" not in row
    assert [c.definition["answer"]["instruction"] for c in nominated] == ([winner] if winner else [])
    with pytest.raises(SearchStopped, match="unique_proposals"):
        evolution.round(2)


@pytest.mark.parametrize("domain", ["IFB", "ALF", "HQA", "TAU", "APP"])
def test_rrsi_all_domains_configure_two_variants_and_one_revision(domain):
    config = read_json(ROOT / "configs/rrsi" / domain / "search.json")
    assert config["schedule"]["variants"] == 2
    assert config["schedule"]["repair_rounds"] == 1


def test_parent_expansion_failure_preserves_screen_and_counts_one_unsuccessful_round(tmp_path):
    evolution, _, _ = scripted_evolution(tmp_path, "S01", [80, 70, 60, 50, 40, 30], ["accept"] * 6)
    search = evolution.search
    assert evolution.round(1)
    parent = evolution.parent
    batch = search.round_tasks(2)
    original = search.evolve
    child_expansions = []

    def fail_parent(candidate, rows):
        if candidate == parent and rows == batch.m:
            atomic_json(tmp_path / "paid-parent/api.json", {"confirmed_total_tokens": 17})
            raise InvalidCandidate("invalid parent branch", candidate_id=parent.id, task_id=rows[0].task_id)
        if candidate not in (H0, parent) and rows == batch.m:
            child_expansions.append(candidate.id)
        return original(candidate, rows)

    search.evolve = fail_parent
    assert not evolution.round(2)
    assert not child_expansions and evolution.parent == parent
    assert (search.rounds, search.no_improvement) == (2, 1)
    rows = read_json(tmp_path / "rrsi/0002/round.json")["variants"]
    for row in rows:
        assert row["status"] == "invalid_parent"
        assert row["failure"] == {
            "candidate": parent.id, "task_id": batch.m[0].task_id,
            "role": "parent", "stage": "m", "error": "invalid parent branch",
        }
        assert row["batches"]["n"]["tasks"] == 10
        assert row["batches"]["m"] is None and row["batches"]["n+m"] is None
    assert [p.stem for p in (tmp_path / "rejections").glob("*.json")] == [parent.id]
    assert read_json(tmp_path / "paid-parent/api.json")["confirmed_total_tokens"] == 17
    feedback = evolution.scoreboard[-2:]
    assert [item["stages"]["n"]["mean_paid_tokens"] for item in feedback] == [60, 50]
    assert [item["stages"]["n"]["mean_paid_token_delta_vs_parent"] for item in feedback] == [-10, -20]
    assert all(item["stage"] == "n" and item["reason"] == "invalid_parent" for item in feedback)
    seen = []
    propose = evolution.propose

    def inspect_feedback(domain, directory, prior, history, *args, **kwargs):
        assert [item["stages"]["n"]["mean_paid_tokens"] for item in history[-2:]] == [60, 50]
        assert all(item["stage"] == "n" and item["stages"]["m"] == "未评" for item in history[-2:])
        assert kwargs["scoreboard"][-2:] == feedback
        seen.append(directory)
        return propose(domain, directory, prior, history, *args, **kwargs)

    evolution.propose = inspect_feedback
    assert not evolution.round(3)
    assert len(seen) == 2 and search.no_improvement == 2


@pytest.mark.parametrize("questions", [{"question": "Why?"}, "Why?", [3]])
def test_malformed_analyst_questions_are_bounded_format_feedback_not_cell_failure(tmp_path, questions):
    evolution, _, _ = scripted_evolution(tmp_path, "S01", [], [])
    search = evolution.search
    evolution.analyze = Evolution(search).analyze
    batch = search.round_tasks(1)
    evidence = Evidence.collect(search.evolve(H0, batch.n), batch.n, traces=True)
    alias = next(iter(evidence.traces))
    prompts = []

    def generate(prompt, **kwargs):
        prompts.append(prompt)
        return json.dumps({"action": "digest_many", "requests": [
            {"task_id": alias, "lens": "cost", "questions": questions},
        ]})

    search.improve = generate
    with pytest.raises(RuntimeError, match="Incomplete RRSI analysis"):
        evolution.round(1)
    assert len(prompts) == evolution.turns.analyst - 1
    assert "questions must be a list of strings" in prompts[1]
    assert (search.rounds, search.no_improvement, len(search.budget.proposals)) == (0, 0, 0)
    assert read_json(tmp_path / "rrsi/0001/analysis_report.json")["n_digests"] == 0


def test_analyst_can_correct_questions_within_existing_turn_budget(tmp_path):
    evolution, nominated, _ = scripted_evolution(tmp_path, "S01", [80, 70], ["accept", "accept"])
    search = evolution.search
    roles = Evolution(search)
    evolution.analyze = roles.analyze
    batch = search.round_tasks(1)
    evidence = Evidence.collect(search.evolve(H0, batch.n), batch.n, traces=True)
    alias = next(iter(evidence.traces))
    digested = []

    def digest(rendered, task_id, lens, brief, questions, *, model):
        digested.append(questions)
        return {"task_id": task_id, "lens": lens, "cost_opportunities": []}

    roles.digest = digest
    replies = iter([
        {"action": "digest_many", "requests": [{"task_id": alias, "lens": "cost", "questions": {}}]},
        {"action": "digest_many", "requests": [{"task_id": alias, "lens": "cost", "questions": ["What repeats?"]}]},
        {"action": "report"},
    ])
    search.improve = lambda *args, **kwargs: json.dumps(next(replies))
    assert evolution.round(1)
    assert digested == [["What repeats?"]]
    assert len(nominated) == 1 and search.rounds == 1 and search.no_improvement == 0


def test_native_role_endpoint_failure_does_not_finish_round(tmp_path):
    evolution, _, _ = scripted_evolution(tmp_path, "S01", [80], ["accept"])
    search = evolution.search
    search.budget.proposals.update(str(i) for i in range(search.budget.limits.unique_proposals - 1))

    def failed(*_, **__):
        raise ApiFailure(Failure("OPT", "improver", 503, "outage", "endpoint", 0.0))

    # Exercise the upstream Critic, including the paid review of the last proposal.
    evolution.review = Evolution(search).review
    search.improve = failed
    with pytest.raises(ApiFailure):
        evolution.round(1)
    assert search.budget.remaining == 0
    assert search.rounds == search.no_improvement == 0 and not search.measured
    assert not (tmp_path / "rrsi/0001/round.json").exists()


def test_tau_preserves_environment_and_evaluator_wire_messages(tmp_path):
    config = load_protocol().benchmarks["TAU"]
    task = records("TAU", "evolve")[0]
    candidate = Candidate("RRSI", {"agent_response": {"instruction": "Check existing details."}})
    messages = [{"role": "system", "content": "Native policy"}, {"role": "user", "content": "Question"}]
    sent = {}
    streamed = []

    def capture(role, wire_messages, parameters, stage):
        sent[role] = wire_messages
        return {"total_tokens": 1, "data": {"usage": {}, "choices": [{"message": {"content": "OK"}}]}}

    with ExitStack() as scope:
        context = EpisodeContext(
            task, config, candidate, tmp_path, 101, "offline", "tau", True, capture, scope,
            archive_event=lambda event, decisions: streamed.append(event),
        )
        for role, stage in (
            ("task", "agent_response"),
            ("environment", "user_response"),
            ("evaluator", "judge"),
        ):
            context.complete(messages, role=role, stage=stage)
    assert sent["task"][0]["content"] == "Native policy\n\nCheck existing details."
    assert sent["task"][1:] == messages[1:]
    assert sent["environment"] == sent["evaluator"] == messages
    assert [event["stage"] for event in context.trace if event["event"] == "model"] == ["agent_response"]
    assert streamed == context.trace
    assert [event["stage"] for event in streamed if event["event"] == "model"] == ["agent_response"]


def test_native_worker_isolates_invalid_rrsi_hook(tmp_path, api_broker):
    protocol = load_protocol()
    record = records("APP", "evolve")[0]
    if not (ROOT / record.source).is_file():
        pytest.skip("AppWorld task data requires rsi prepare APP")
    stage = '{"instruction":""}'
    (tmp_path / "code.json").write_text(stage)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "bad.py").write_text("def run(view):\n    return list(view)\n")
    (tmp_path / "components.json").write_text(
        json.dumps(
            {
                "version": 1,
                "mechanisms": [
                    {"id": "bad", "interface": "client_tool", "stages": ["code"], "run": "tools/bad.py:run"}
                ],
            }
        )
    )
    policy = read_policy(tmp_path, "APP", ("code",))
    assert changed_targets({"code": policy["code"]}, policy, "APP", ("code",)) == {
        "mechanism.bad": "client_tool"
    }
    endpoint = Endpoint("0", "https://local.invalid/task", "offline", protocol.task_model, 1)
    pool = api_broker(lambda request: pytest.fail("invalid hook reached provider")).register(
        ApiSettings((endpoint,), (), 5), protocol
    )
    # Episode directories normally live under the project (episode ID is repository-relative).
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=ROOT) as work, ThreadPoolExecutor(1) as workers:
        with pytest.raises(InvalidCandidate, match="client_tool returns"):
            Episodes(pool, workers).one(
                record,
                protocol.benchmarks["APP"],
                Candidate("RRSI", policy),
                Path(work) / "episode",
                101,
                CellGate(),
                lambda: None,
                True,
            )


@pytest.mark.parametrize("failure", ["candidate", "api", "environment"])
def test_accepted_parent_n_failure_keeps_identity_and_records_the_right_round_semantics(tmp_path, failure):
    from rsi_efficiency.episodes import EpisodeError

    evolution, saved, _ = scripted_evolution(tmp_path, "S01", [80, 70], ["accept", "accept"])
    assert evolution.round(1)
    search = evolution.search
    parent = evolution.parent
    original = search.evolve
    batch = search.round_tasks(2)
    proposals = set(search.budget.proposals)

    def fail(candidate, tasks):
        if candidate == parent and tasks == batch.n:
            if failure == "candidate":
                raise InvalidCandidate("uncovered source branch", candidate_id=parent.id, task_id=tasks[0].task_id)
            if failure == "api":
                raise ApiFailure(Failure("0", "task", 503, "outage", "endpoint", 0.0))
            raise EpisodeError("sandbox infrastructure unavailable")
        return original(candidate, tasks)

    search.evolve = fail
    if failure == "candidate":
        assert not evolution.round(2)
        assert (search.rounds, search.no_improvement) == (2, 1)
        record = read_json(tmp_path / "rrsi/0002/round.json")
        assert record["failure"]["candidate"] == parent.id
        assert record["failure"]["task_id"] == batch.n[0].task_id
        assert (record["failure"]["role"], record["failure"]["stage"]) == ("parent", "n")
        assert not record["child_executed"] and not record["variants"]
    else:
        with pytest.raises(ApiFailure if failure == "api" else EpisodeError):
            evolution.round(2)
        assert (search.rounds, search.no_improvement) == (1, 0)
    assert evolution.parent == parent and saved == [parent]
    assert search.budget.proposals == proposals


@pytest.mark.parametrize("signature", ["", "view, required", "*, view"])
def test_rrsi_hook_arity_is_rejected_at_source_boundary(tmp_path, signature):
    (tmp_path / "code.json").write_text('{"instruction":""}')
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/bad.py").write_text(f'def run({signature}):\n    return {{"context": "brief"}}\n')
    atomic_json(tmp_path / "components.json", {
        "version": 1, "mechanisms": [
            {"id": "bad", "interface": "client_tool", "stages": ["code"], "run": "tools/bad.py:run"}
        ],
    })
    with pytest.raises(ValueError, match="entry signature"):
        read_policy(tmp_path, "APP", ("code",))


def test_resume_between_variants_reuses_review_and_finishes_uncommitted_workspace(tmp_path):
    original, _, events = scripted_evolution(tmp_path, "S01", [80, 60], ["accept", "accept"])
    propose = original.propose

    def interrupted(domain, workspace, *args, **kwargs):
        if workspace.parent.name == "variant-2":
            (workspace / "answer.json").write_text("{")
            raise RuntimeError("interrupted proposer")
        return propose(domain, workspace, *args, **kwargs)

    original.propose = interrupted
    with pytest.raises(RuntimeError, match="interrupted proposer"):
        original.round(1)
    assert events == [("draft", 80)]
    resumed, nominated, events = scripted_evolution(tmp_path, "S01", [60], ["accept"])
    resumed.search.recovering = True
    resumed.search.restore_round()
    assert resumed.round(1)
    assert [value for op, value in events if op == "draft"] == [60]
    assert len(nominated) == 1 and nominated[0].definition["answer"]["instruction"] == "60"
    assert len(resumed.search.budget.proposals) == 2 and resumed.search.rounds == 1


@pytest.mark.parametrize("phase", ["sent", "reviewed"])
def test_resume_inside_a_repair_preserves_charge_source_and_verdict(tmp_path, monkeypatch, phase):
    from rsi_efficiency.methods.rrsi import search as rrsi

    original, _, before = scripted_evolution(tmp_path, "S01", [85, 65], ["reject", "accept"])
    write = rrsi.atomic_json

    def interrupt(path, row):
        write(path, row)
        if path.name == "revision-1.json" and row.get("phase") == phase:
            raise RuntimeError("crash at Critic checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(rrsi, "atomic_json", interrupt)
        with pytest.raises(RuntimeError, match="Critic checkpoint"):
            original.round(1)
    assert before == [("draft", 85), ("draft", 65)]
    resumed, winners, after = scripted_evolution(tmp_path, "S01", [55], ["accept"] * (2 if phase == "sent" else 1))
    resumed.search.recovering = True
    resumed.search.restore_round()
    assert resumed.round(1)
    assert after[0] == ("draft", 55)
    assert len(resumed.search.budget.proposals) == 3 and winners[0].definition["answer"]["instruction"] == "55"


def test_variant_inputs_are_frozen_and_analyst_sees_both_previous_results(tmp_path):
    evolution, _, events = scripted_evolution(tmp_path, "S01", [110, 70, 91, 93], ["accept"] * 4)
    first_hypothesis = "ONLY_VARIANT_ONE_PROPOSED_THIS"
    prior_reports = []
    inputs = []
    analyze, propose = evolution.analyze, evolution.propose
    batch = evolution.search.round_tasks(1)
    hidden_aliases = set(Evidence.collect(evolution.search.evolve(H0, batch.m), batch.m).tasks)

    def analyst(domain, traces, tasks, folder, context):
        prior_reports.append(context)
        assert len(tasks) == len(traces) == 10
        assert all("H0=" in row.table_row(alias) for alias, row in tasks.items())
        assert not hidden_aliases.intersection(traces)
        return {**analyze(domain, traces), "failure_modes": [{"mode": "failure"}],
                "success_habits": [{"habit": "success"}], "capability_gaps": [{"mode": "previous only"}]}

    def variant(domain, workspace, report, edits, *args, **kwargs):
        raw = json.dumps([report, edits, kwargs["findings"], kwargs["scoreboard"], kwargs["variant_brief"]])
        assert not any(a in raw for a in hidden_aliases)
        inputs.append(raw)
        reply = propose(domain, workspace, report, edits, *args, **kwargs)
        if len(inputs) == 1:
            reply["edits"][0]["hypothesis"] = first_hypothesis
        return reply

    evolution.analyze, evolution.propose = analyst, variant
    assert evolution.round(1)
    assert events[:2] == [("draft", 110), ("draft", 70)]
    assert first_hypothesis not in inputs[1]
    assert not evolution.round(2)
    previous = prior_reports[1]
    assert set(previous) == {"failure_modes", "success_habits", "previous_variants"}
    assert previous["failure_modes"] and previous["success_habits"]
    assert [(v["variant"], v["stage"], v["result"]) for v in previous["previous_variants"]] == [
        (1, "n", "failed_gate"), (2, "n+m", "inherited")]
    assert previous["previous_variants"][0]["stages"]["n+m"] == "未评"
    assert first_hypothesis in inputs[2]
    # A checkpoint containing the old variant-based window can rebuild history from round files.
    search = evolution.search
    state = dict(search.cursor)
    for key in ("edit_history", "edit_attribution", "previous_variants"):
        del state[key]
    search.cursor = {**state, "history": [], "scoreboard": []}
    rebuilt = Evolution(search)
    assert (rebuilt.history, rebuilt.scoreboard, rebuilt.previous_variants) == (
        evolution.history, evolution.scoreboard, evolution.previous_variants)


@pytest.mark.parametrize("empty_final", [False, True])
def test_registered_rrsi_final_edits_and_unversioned_checkpoint(tmp_path, monkeypatch, empty_final):
    # Both variants reuse ID E. Candidate source and Critic admission are per revision.
    ev, _, _ = scripted_evolution(tmp_path, "S01", [90, 85, 80, 70],
                                  ["reject", "reject", "accept"] if empty_final else
                                  ["reject", "reject", "reject", "accept"])
    from rrsi import analyst, critic, propose

    s = ev.search

    def proposer(domain, directory, *args, **kwargs):
        draft = ev.propose(domain, directory, *args, **kwargs)
        if empty_final and directory.parent.name == "variant-1" and kwargs.get("repair_brief"):
            draft.update(status="abort", edits=[], reason="withdrawn after review")
        return draft

    monkeypatch.setattr(propose, "propose", proposer)
    monkeypatch.setattr(analyst, "analyze", lambda *args, **kwargs: {"failure_modes": [], "success_habits": []})
    monkeypatch.setattr(critic, "review", ev.review)
    s.nominate = Search.nominate.__get__(s)
    s.run(validation=True)
    folder = tmp_path / "rrsi/0001"
    assert [(v["variant"], v["repair"]) for v in read_json(folder / "round.json")["variants"]] == [
        (1, 0), (1, 1), (2, 0), (2, 1)]
    assert len(s.budget.proposals) == (3 if empty_final else 4)
    assert len(s.finalists) == 1 and s.rounds == 1 and s.no_improvement == 0
    state = s.cursor
    assert [(r["variant"], r["revision"], r["edit_id"], r["result"]) for r in state["edit_history"]] == (
        [] if empty_final else [(1, 1, "E", "unmeasured")]
    ) + [(2, 1, "E", "inherited")]
    assert [r["stage"] for r in state["edit_attribution"]] == ["n+m"]
    outcomes = state["previous_variants"]
    assert outcomes[0]["reason"] == ("abort" if empty_final else "critic_reject")
    if empty_final:
        assert outcomes[0]["changes"] == [] and outcomes[0]["detail"] == "withdrawn after review"
    assert outcomes[1]["result"] == "inherited"
    for variant in (1, 2):
        for repair in (0, 1):
            work = folder / f"variant-{variant}"
            assert (work / f"draft-{repair}.json").is_file()
            assert "answer.json" in read_json(work / f"revision-{repair}.json")["diff"]
            assert (work / f"review-{repair}.json").is_file() == (not empty_final or (variant, repair) != (1, 1))

    # Make an old on-disk checkpoint that already contains the superseded edits.
    path = tmp_path / "checkpoint.json"
    checkpoint = read_json(path)
    old = checkpoint["method_state"]
    del old["edit_history_scope"]
    old["edit_history"].insert(0, {**old["edit_history"][-1], "revision": 0, "stage": "未评"})
    old["edit_attribution"] = []
    old["previous_variants"] = []
    atomic_json(path, checkpoint)
    if empty_final:
        # Even with no final draft file, its revision snapshot proves zero declarations.
        ledger = read_json(folder / "round.json")
        del ledger["variants"][1]["edits"]
        del ledger["variants"][1]["reason"]
        atomic_json(folder / "round.json", ledger)
        (folder / "variant-1/draft-1.json").unlink()
    s.restore_round()
    rebuilt = Evolution(s)
    assert (rebuilt.history, rebuilt.scoreboard, rebuilt.previous_variants) == (
        state["edit_history"], state["edit_attribution"], state["previous_variants"])
    if empty_final:
        revision = folder / "variant-1/revision-1.json"
        saved = read_json(revision)
        revision.unlink()
        with pytest.raises(ValueError, match=r"need .*variant-1/draft-1.json.*variant-1/revision-1.json"):
            Evolution(s)
        atomic_json(revision, saved)
    frozen = folder.parent / "0002/evidence.json"
    atomic_json(frozen, {"edit_history_sha256": "superseded history"})
    with pytest.raises(ValueError, match=r"incompatible.*0002/evidence.json"):
        Evolution(s)
    frozen.unlink()
    path = folder / "round.json"
    ledger = read_json(path)
    atomic_json(path, {**ledger, "variants": ledger["variants"][:-1]})
    with pytest.raises(ValueError, match=r"Missing RRSI variant outcome.*variant-2/draft-1.json"):
        Evolution(s)
    atomic_json(path, ledger)
    for name in ("feedback-n+m.json", "attribution.json"):
        (folder / "variant-2" / name).unlink()
    with pytest.raises(ValueError, match=r"n\+m.*variant-2/attribution.json"):
        Evolution(s)
    (folder / "round.json").unlink()
    with pytest.raises(ValueError, match=r"missing .*0001/round.json"):
        Evolution(s)


def test_rrsi_repaired_variant_uses_exact_final_declarations(tmp_path):
    from rsi_efficiency.methods.rrsi.history import records

    def edit(name):
        return {"id": name, "hypothesis": name, "component": "prompt"}

    def revision(v, i, ids):
        return {"round": 12, "variant": v, "repair": i, "edits": [edit(e) for e in ids],
                "status": "critic_reject", "reason": ["review objection"], "adopted": False}

    rows = [revision(1, 0, ["retained", "removed", "old_name"]), revision(2, 1, ["retained"]),
            revision(1, 1, ["retained", "new_name", "added"]), revision(2, 0, ["retained", "old_name"])]
    items, attribution, variants = records(tmp_path, rows, 2)
    assert [(r["variant"], r["edit_id"], r["stage"]) for r in items] == [
        (1, "retained", "未评"), (1, "new_name", "未评"), (1, "added", "未评"), (2, "retained", "未评")]
    assert [v["changes"] for v in variants] == [["retained", "new_name", "added"], ["retained"]]
    assert len(attribution) == 0
