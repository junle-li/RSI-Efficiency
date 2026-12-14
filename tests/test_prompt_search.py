"""Offline paired-search regressions on all ten real matrix bindings."""

import json
from contextlib import ExitStack
from dataclasses import replace
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from conftest import write_episodes
from gepa.core.state import GEPAState
from gepa.gepa_utils import remove_dominated_programs, select_program_candidate_from_pareto_front

from rsi_efficiency.api import CellGate, CellStopped
from rsi_efficiency.catalog import records
from rsi_efficiency.common import ROOT, atomic_json, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.h0.context import EpisodeContext
from rsi_efficiency.methods.ace import Edit, InvalidEdit, judgements
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.gepa_p.search import Frontier, row_score
from rsi_efficiency.methods.paired import Episode
from rsi_efficiency.methods.prompt_policy import BULLET_LIMIT, STAGES, bullet_id
from rsi_efficiency.protocol import Cell, SearchLimits, load_protocol
from rsi_efficiency.provenance import binding
from rsi_efficiency.search import Search
from rsi_efficiency.selection_baseline import frozen_h0

DOMAINS = ["IFB", "ALF", "HQA", "TAU", "APP"]


class Replay:
    def __init__(self, loss=1, saving=1):
        self.loss = loss
        self.saving = saving
        self.batches = []

    def evolve_tokens(self, candidate):
        return 100 if candidate == H0 else 88

    def batch(self, rows, config, candidate, work, seed, gate, before_send, capture, window, **kwargs):
        before_send()
        self.batches.append((candidate.id, rows[0].split, [r.task_id for r in rows]))
        output = []
        for i, row in enumerate(rows):
            changed = candidate != H0
            held = row.split == "selection"
            quality = float(not (changed and held and i < self.loss))
            cost = 100 - self.saving * changed if held else self.evolve_tokens(candidate)
            stage = STAGES[row.benchmark][0]
            calls = [
                dict(
                    role="task",
                    stage=stage,
                    prompt_tokens=30,
                    completion_tokens=cost - 30,
                    finish_reason="stop",
                    total_tokens=cost,
                )
            ]
            if row.benchmark == "TAU":
                calls[0].update(total_tokens=cost - 24, completion_tokens=cost - 54)
                for role, n in [("environment", 20), ("evaluator", 4)]:
                    calls.append(
                        dict(
                            role=role,
                            stage=role,
                            prompt_tokens=n,
                            completion_tokens=0,
                            total_tokens=n,
                            finish_reason="stop",
                        )
                    )
            model = {
                "event": "model",
                "stage": stage,
                "messages": [{"role": "user", "content": row.task_id}],
                "output": {"content": "Native output"},
                "total_tokens": calls[0]["total_tokens"],
            }
            answer = {"steps": 2, "refinements": 0} if row.benchmark == "ALF" else "Native output"
            trial = Trial(row.task_id, seed, quality, cost, answer, {"calls": calls, "status": "completed"})
            output.append(Observation(trial, (model,) if capture else ()))
        write_episodes(work, output)
        return output


class Improver:
    def __init__(self):
        self.messages = []
        self.step = 0

    def reflect(self, gate, messages, parameters, before, *, reasoning, audit_path):
        before()
        self.messages.append(messages)
        if len(messages) == 1:
            reply = "```\nRespect required lengths and omit filler.\n```"
        elif messages[0]["content"].startswith("Examine expensive"):
            reply = '{"reasoning":"Expensive successful rollout","bullet_tags":[]}'
        else:
            self.step += 1
            reply = json.dumps(
                {
                    "reasoning": "lower output",
                    "operations": [
                        {"type": "ADD", "section": "strategy", "content": f"Use concise wording {self.step}."}
                    ],
                }
            )
        atomic_json(audit_path, {"counted_total_tokens": 10})
        return SimpleNamespace(total_tokens=10, data={"choices": [{"message": {"content": reply}}]})


def setup(domain, method, folder, replay=None, pool=None, *, limit=1, group="S01"):
    config = replace(load_protocol(), budget=SearchLimits(limit))
    search = Search(
        Cell(method, domain),
        config.seeds[group],
        config,
        pool or Improver(),
        CellGate(),
        replay or Replay(),
        folder,
        2,
    )

    search.archive_paths = {}
    return search


@pytest.mark.parametrize(("method", "group"), [("GEPA-P", "S01"), ("GEPA-P", "S02"), ("ACE", "S01")])
@pytest.mark.parametrize("domain", DOMAINS)
def test_full_pipeline_by_cell(domain, method, group, tmp_path, monkeypatch):
    replay = Replay()
    search = setup(domain, method, tmp_path, replay, group=group)

    def load_final_baseline(s):
        assert (s.work / "shortlist.json").is_file()
        assert all(split == "evolve" for _, split, _ in replay.batches)
        return None

    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", load_final_baseline)
    chosen = search.run()
    assert chosen.method == method
    assert binding(search.cell)["h0_source"] == binding(Cell("H0", domain))["h0_source"]
    sample = read_json(tmp_path / "samples/0001.json")
    assert (
        len(sample["n"]) == 10
        and len(sample["m"]) == {"IFB": 70, "ALF": 90, "HQA": 90, "TAU": 30, "APP": 50}[domain]
    )
    assert not set(sample["n"]).intersection(sample["m"])
    child_batches = [ids for arm, split, ids in replay.batches if arm == chosen.id and split == "evolve"]
    assert child_batches == [sample["n"], sample["m"]]
    assert [(split, ids) for _, split, ids in replay.batches if split != "evolve"] == [
        ("selection", [r.task_id for r in records(domain, "selection")])
    ] * 2
    proof = read_json(tmp_path / "deployment.json")
    assert proof["quality_floor"] == pytest.approx(1 - 2 / len(records(domain, "selection")))
    assert not proof["fallback_h0"]
    decision = read_json(tmp_path / "decisions/0001.json")
    for label, ids in (("n", sample["n"]), ("m", sample["m"]), ("n+m", sample["n"] + sample["m"])):
        assert [r["task_id"] for r in decision[label]["pairs"]] == ids
        assert decision[label]["child"]["mean_total_tokens"] == 88
    assert decision["reason"] == "accepted"
    if domain == "TAU":
        assert proof["measurements"][1]["mean_tokens_by_role"] == {
            "task": 75,
            "environment": 20,
            "evaluator": 4,
        }
    if method == "GEPA-P":
        gepa = read_json(tmp_path / "gepa.json")
        assert set(gepa["per_task_scores"]) == set(sample["n"] + sample["m"])
        assert "same-task H0" in search.pool.messages[0][0]["content"]
    else:
        update = read_json(tmp_path / "ace/0001/update.json")
        assert set(update["generator_tasks"]) == set(sample["n"]) and len(search.pool.messages) == 11
        assert len(update["reflection_evidence"]) == 10
        assert read_json(tmp_path / "ace/checkpoint.json")["parent"] == {
            "method": chosen.method,
            "definition": chosen.definition,
        }


@pytest.mark.parametrize(
    "loss,saving,deploy", [(3, 10, False), (0, 0, True), (2, 0, True), (3, 0, False), (0, -1, False)]
)
def test_selection_uses_inclusive_paired_limits(loss, saving, deploy, tmp_path, monkeypatch):
    search = setup("IFB", "GEPA-P", tmp_path, Replay(loss, saving))
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    selected = search.run()
    assert selected.id == next(iter(search.finalists))
    proof = read_json(tmp_path / "deployment.json")
    assert proof["selection_winner"] == (selected.id if deploy else H0.id)
    assert proof["fallback_h0"] is not deploy
    assert not proof["reuse_h0_test"]


@pytest.mark.parametrize("domain", DOMAINS)
def test_first_search_without_baselines(domain, tmp_path, monkeypatch):
    from rsi_efficiency import evolve_archive, selection_baseline

    monkeypatch.setattr(evolve_archive, "ROOT", tmp_path)
    monkeypatch.setattr(selection_baseline, "ROOT", tmp_path)
    search = setup(domain, "GEPA-P", tmp_path / "search")
    del search.archive_paths
    assert frozen_h0(search) is None
    search.run()
    assert read_json(search.work / "evolve-h0.json")["source"] == "on_demand"
    assert {split for arm, split, _ in search.episodes.batches if arm == H0.id} == {"evolve", "selection"}
    # A new cache cannot change the baseline during a resume.
    (tmp_path / "runs/h0-evolve-s01/S01/H0" / domain).mkdir(parents=True)
    del search.archive_paths
    assert search.archive_paths == {}


@pytest.mark.parametrize("method", ["GEPA-P", "ACE"])
@pytest.mark.parametrize("domain", DOMAINS)
def test_single_validation_round(domain, method, tmp_path, monkeypatch):
    search = setup(domain, method, tmp_path, limit=120)
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda s: pytest.fail("selection leak"))
    search.run(validation=True)
    assert len(search.budget.proposals) == 1 and search.stop_reason == "validation_round"
    assert {split for _, split, _ in search.episodes.batches} == {"evolve"}
    assert len(read_json(tmp_path / "samples/0001.json")["n"]) == 10
    assert not (tmp_path / "deployment.json").exists()


@pytest.mark.parametrize("method", ["GEPA-P", "ACE"])
@pytest.mark.parametrize("legacy", [False, True])
def test_validation_shortlist_cannot_start_formal_selection_or_test(method, legacy, tmp_path, monkeypatch):
    from rsi_efficiency import cli, run
    from rsi_efficiency.api import ApiSettings

    replay, pool = Replay(), Improver()
    pool.close = lambda: None
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "check_data", Mock())
    monkeypatch.setattr(ApiSettings, "load", Mock(return_value=ApiSettings((), (), 5)))
    monkeypatch.setattr(run, "source_tree", lambda: {"sha256": "offline", "commit": "offline"})
    monkeypatch.setattr(run, "ApiPool", lambda *args, **kwargs: pool)
    monkeypatch.setattr(run, "Episodes", lambda *args: replay)
    monkeypatch.setattr(Search, "archive_paths", property(lambda self: {}))
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    args = ["run", "--method", method, "--benchmark", "IFB", "--group", "S01", "--workers", "1"]
    assert cli.main([*args, "--id", "validation", "--validate-proposal"]) == 0
    source = tmp_path / "runs/validation/S01" / method / "IFB/search"
    shortlist = read_json(source / "shortlist.json")
    assert shortlist["stop_reason"] == "validation_round"
    assert shortlist["rounds"] == shortlist["budget"]["unique_proposals"] == 1
    assert shortlist["no_improvement"] == 0
    if legacy:
        shortlist.pop("validation", None)
        atomic_json(source / "shortlist.json", shortlist)
    before = list(replay.batches)
    assert cli.main([*args, "--id", "formal", "--selection-checkpoint", str(source / "shortlist.json")]) == 1
    folder = tmp_path / "runs/formal/S01" / method / "IFB"
    assert read_json(folder / "summary.json")["status"] == "failed"
    assert not (folder / "selected.json").exists()
    assert not (folder / "search/deployment.json").exists()
    assert replay.batches == before
    # The same directory entry point must enforce the same boundary.
    restored = Search(Cell(method, "IFB"), load_protocol().seeds["S01"], load_protocol(), pool, CellGate(),
                      replay, source, 1, "offline")
    with pytest.raises(ValueError, match="[Vv]alidation|[Ff]ormal selection"):
        restored.run()
    assert replay.batches == before


@pytest.mark.parametrize("method", ["GEPA-P", "ACE"])
def test_historical_expansion_details_hidden(method, tmp_path, monkeypatch):
    search = setup("IFB", method, tmp_path, limit=10)
    search.train = [replace(r, task_id=f"trace-id<{r.task_id}>") for r in search.train]
    search.run(validation=True, validation_rounds=2)
    first = read_json(tmp_path / "samples/0001.json")
    second = read_json(tmp_path / "samples/0002.json")
    next_prompt = json.dumps(search.pool.messages[-1])
    assert "recent_author_trials" in next_prompt and all(k in next_prompt for k in second["n"])
    assert all(k not in next_prompt for k in set(first["m"]) - set(second["n"]))
    initial = json.dumps(search.pool.messages[:10] if method == "ACE" else search.pool.messages[0])
    assert all(k in initial for k in first["n"]) and all(k not in initial for k in first["m"])


def test_native_frequency_weighted_sparse_fronts():
    first = Candidate("GEPA-P", {"instruction": "One"})
    second = Candidate("GEPA-P", {"instruction": "Two"})
    front = Frontier(
        [H0, first, second],
        {
            "h0_only": {0: 1},
            "one": {0: 0, 1: 1},
            "two": {0: 0, 2: 1},
            "tie": {0: 0, 1: 1, 2: 1},
            "h0_wins": {0: 1, 1: 0},
            "other": {0: 0, 1: 1},
        },
    )
    rng = Mock()
    rng.choice.return_value = 2
    assert front.choose(rng) == 2
    votes = rng.choice.call_args.args[0]
    assert sorted(votes) == [0, 1, 1, 1, 2, 2]


@pytest.mark.parametrize("kind,count", [("multi", 2), ("oversize", 1), ("unknown_target", 1)])
def test_invalid_playbook_edits(kind, count):
    parent = Candidate("ACE", {"bullets": ["Original advice"]})
    op = (
        {"type": "ADD", "content": "新" * 121}
        if kind == "oversize"
        else {"type": "DELETE", "id": "unknown"}
        if kind == "unknown_target"
        else {"type": "ADD", "content": "More"}
    )
    with pytest.raises(InvalidEdit):
        Edit.parse(json.dumps({"operations": [op] * count})).apply(parent)


def test_curator_single_edit_contract():
    parent = Candidate("ACE", {"bullets": ["One", "Two"]})

    def revise(ops):
        return Edit.parse(json.dumps({"operations": ops})).apply(parent).definition["bullets"]

    assert revise([]) == ["One", "Two"]
    assert revise([{"type": "ADD", "content": "Three"}]) == ["One", "Two", "Three"]
    assert revise([{"type": "DELETE", "id": bullet_id("One")}]) == ["Two"]
    assert revise([{"type": "REPLACE", "id": bullet_id("One"), "content": "New"}]) == ["New", "Two"]


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("method", ["ACE", "GEPA-P"])
def test_injection_contracts(domain, method, tmp_path):
    bullets = [f"Task advice {i}" for i in range(8)]
    candidate = Candidate(method, {"bullets": bullets} if method == "ACE" else {"instruction": "Be brief."})
    record = records(domain, "evolve")[0]
    messages = [
        {"role": "system", "content": "Original policy"},
        {"role": "user", "content": "Go"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "demo"}]},
        {"role": "tool", "tool_call_id": "demo", "content": "Output"},
    ]
    tools = [{"type": "function", "function": {"name": "native"}}]
    with ExitStack() as stack:
        response = {"choices": [{"message": {"content": "OK"}}], "usage": {"total_tokens": 17}}
        send = Mock(return_value={"total_tokens": 17, "data": response})
        ctx = EpisodeContext(
            record,
            load_protocol().benchmarks[domain],
            candidate,
            tmp_path,
            101,
            "offline",
            "a",
            True,
            send,
            stack,
        )
        for stage in (*STAGES[domain], "final", "code_check", "in_plan", "restart_step"):
            for role in ("task", "environment", "evaluator"):
                ctx.complete(messages, role, stage=stage, tools=tools, tool_choice="auto")
                args = send.call_args.args
                assert args[1][1:] == messages[1:] and args[2]["tools"] is tools
                if stage in STAGES[domain] and role == "task":
                    assert args[1][0]["content"].startswith("Original policy\n\n")
                else:
                    assert args[1] == messages
        deliveries = [e for e in ctx.trace if e["event"] == "strategy_injection"]
        assert len(deliveries) == len(STAGES[domain])
        if method == "ACE":
            assert all(len(e["bullet_ids"]) == BULLET_LIMIT[domain] for e in deliveries)


def test_cache_keys_timeouts_and_attribution(tmp_path):
    search = setup("IFB", "ACE", tmp_path)
    a = search.train[0]
    with pytest.raises(ValueError, match="volve"):
        search.evolve(H0, [replace(a, split="selection")])
    first, second = bullet_id("A"), bullet_id("B")
    trial = Trial(
        a.task_id,
        101,
        1,
        1,
        "",
        {
            "status": "completed",
            "calls": [
                {
                    "role": "task",
                    "stage": "generation",
                    "prompt_tokens": 1,
                    "completion_tokens": 0,
                    "total_tokens": 1,
                    "finish_reason": "stop",
                }
            ],
        },
    )
    trace = (
        {"event": "strategy_injection", "bullet_ids": [first], "request_id": 1, "added_bytes": 20},
        {
            "event": "model",
            "stage": "generation",
            "messages": [{"role": "user", "content": "Brief answer."}],
            "output": {"content": f"[{first}] [{second}]"},
            "total_tokens": 1,
        },
    )
    normal = Episode.collect("IFB", Observation(trial, trace))
    assert normal.evidence["injected_ids"] == normal.evidence["explicit_citations"] == [first]
    assert (
        row_score(replace(trial, total_tokens=0, metrics={"status": "timeout"}, quality=0), trial)
        < row_score(replace(trial, quality=0), trial)
        < row_score(trial, trial)
    )
    assert judgements([{"id": first, "tag": "harmful"}, {"id": second, "tag": "helpful"}], {first}) == {
        first: "harmful"
    }
    assert judgements([{"id": first, "tag": v} for v in ("helpful", "harmful")], {first}) == {}


def test_ace_rollback_patience_and_checkpoint_resume(tmp_path, monkeypatch):
    class CostlyFurtherEdits(Replay):
        def evolve_tokens(self, candidate):
            if candidate != H0 and len(candidate.definition["bullets"]) > 1:
                return 92
            return super().evolve_tokens(candidate)

    search = setup("IFB", "ACE", tmp_path / "initial", CostlyFurtherEdits(), limit=300)
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    original = search.pool.reflect

    def stop_after_update(*args, **kwargs):
        if len(search.pool.messages) == 22:
            raise CellStopped("interrupt")
        return original(*args, **kwargs)

    search.pool.reflect = stop_after_update
    with pytest.raises(CellStopped):
        search.run()
    checkpoint = search.work / "ace/checkpoint.json"
    saved = read_json(checkpoint)
    parent = Candidate(**saved["parent"])
    assert saved["rounds"] == 2 and saved["no_improvement"] == 1
    assert saved["author_history"][-1]["child"] != parent.id
    assert read_json(search.work / "ace/0002/update.json")["result"] == "rolled_back"
    resume = setup("IFB", "ACE", tmp_path / "resumed", CostlyFurtherEdits(), limit=300)
    resume.pool.step = 2
    assert resume.run(checkpoint=checkpoint) == parent
    assert resume.stop_reason == "no_improvement"
    assert resume.budget.improver_tokens == 770 and len(resume.budget.proposals) == 7
    assert read_json(resume.work / "ace/checkpoint.json")["rounds"] == 7
    with pytest.raises(ValueError, match="checkpoint"):
        setup("IFB", "ACE", tmp_path / "other", limit=300, group="S02").run(checkpoint=checkpoint)


@pytest.mark.parametrize("domain", ["IFB", "ALF", "HQA", "TAU"])
@pytest.mark.parametrize("method", ["GEPA-P", "ACE"])
def test_native_episode_with_offline_provider(domain, method, api_broker):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import httpx

    from rsi_efficiency.api import ApiSettings, Endpoint
    from rsi_efficiency.episodes import Episodes

    protocol = load_protocol()
    row = records(domain, "evolve")[0]
    if not (ROOT / row.source).exists():
        pytest.skip("Native data requires rsi prepare")
    user_calls = 0

    def provider(request):
        nonlocal user_calls
        body = json.loads(request.content)
        content = "Brief response."
        if domain == "HQA":
            content = "The answer is London."
        if domain == "ALF":
            content = "def solution(agent, start_from=1):\n    pass"
        if domain == "TAU":
            if "tools" in body:
                content = "How can I assist?"
            elif "expectedOutcome" in str(body["messages"]):
                content = '{"results":[]}'
            else:
                user_calls += 1
                content = "Please help with my request." if user_calls == 1 else "###STOP###"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    endpoint = Endpoint("0", "https://offline.invalid/task", "offline", protocol.task_model, 1)
    pool = api_broker(provider).register(ApiSettings((endpoint,), (), 5), protocol)
    definition = {"instruction": "Be brief."} if method == "GEPA-P" else {"bullets": ["Be brief."]}
    with TemporaryDirectory(dir=ROOT) as tmp, ThreadPoolExecutor(1) as workers:
        result = Episodes(pool, workers).one(
            row,
            protocol.benchmarks[domain],
            Candidate(method, definition),
            Path(tmp) / "run",
            101,
            CellGate(),
            lambda: None,
            True,
        )
    assert result.trial.metrics["status"] == "completed"
    evidence = Episode.collect(domain, result).evidence
    assert evidence["injections"] > 0 and sum(evidence["roles"].values()) == result.trial.total_tokens
    assert all(e["stage"] in STAGES[domain] for e in result.trace if e["event"] == "strategy_injection")
    if domain == "TAU":
        assert evidence["roles"]["environment"] > 0


def test_resume_last_paid_pending_candidate(tmp_path, monkeypatch):
    search = setup("IFB", "ACE", tmp_path / "initial")
    decide = Search.evaluate

    def interrupt(*args):
        raise CellStopped("interrupt_during_pilot")

    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    monkeypatch.setattr(Search, "evaluate", interrupt)
    with pytest.raises(CellStopped):
        search.run()
    assert len(search.budget.proposals) == 1
    monkeypatch.setattr(Search, "evaluate", decide)
    resume = setup("IFB", "ACE", tmp_path / "resumed")
    chosen = resume.run(checkpoint=search.work / "ace/checkpoint.json")
    assert chosen.method == "ACE" and not resume.pool.messages
    assert len(resume.budget.proposals) == 1 and resume.budget.improver_tokens == 110


def test_oversize_gepa_instruction_never_reaches_task_pool(tmp_path, monkeypatch):
    search = setup("IFB", "GEPA-P", tmp_path, limit=120)

    class LongAnswer(Improver):
        def reflect(self, *args, **kwargs):
            reply = super().reflect(*args, **kwargs)
            reply.data["choices"][0]["message"]["content"] = "字" * 300
            return reply

    search.pool = LongAnswer()
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    assert search.run() == H0 and search.stop_reason == "no_improvement"
    assert len(search.budget.proposals) == 0
    assert all(candidate == H0.id for candidate, _, _ in search.episodes.batches)
    assert len(list((tmp_path / "rejections").glob("*.json"))) == 1
    assert read_json(tmp_path / "gepa.json")["rounds"] == 6


@pytest.mark.parametrize("method", ["ACE", "GEPA-P"])
@pytest.mark.parametrize(
    "stage,status",
    [
        ("evolve", "pending_evaluation"),
        ("selection", "pending_evaluation"),
        ("selection", "integrity_failed"),
    ],
)
def test_incomplete_tau_grading_cannot_deploy(method, stage, status, tmp_path, monkeypatch):
    from rsi_efficiency.grading import GradingIssue

    replay = Replay()
    batch = replay.batch

    def ungraded(rows, config, candidate, *args, **kwargs):
        if rows[0].split == stage and candidate != H0:
            raise GradingIssue(status, "ungraded episode")
        return batch(rows, config, candidate, *args, **kwargs)

    monkeypatch.setattr(replay, "batch", ungraded)
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    search = setup("TAU", method, tmp_path, replay)
    with pytest.raises(GradingIssue, match="ungraded episode"):
        search.run()
    assert search.stop_reason == status
    assert not (tmp_path / "deployment.json").exists()


def test_gepa_prunes_ties_using_observed_raw_scores_on_competing_tasks(monkeypatch):
    first = Candidate("GEPA-P", {"instruction": "A"})
    second = Candidate("GEPA-P", {"instruction": "B"})
    front = Frontier(
        [H0, first, second],
        {
            "native_only": {0: 100},
            "easy": {0: 1.0, 1: 1.01},
            "hard": {0: -1.0, 2: 0.01},
            "tied": {0: -1.0, 1: 1.0, 2: 1.0},
        },
    )
    choose = Mock(return_value=2)
    monkeypatch.setattr(
        "rsi_efficiency.methods.gepa_p.search.select_program_candidate_from_pareto_front", choose
    )
    front.choose(Mock())
    fronts, averages, _ = choose.call_args.args
    assert set(fronts) == {"easy", "hard", "tied"} and fronts["tied"] == {1, 2}
    assert averages == pytest.approx([-1 / 3, 1.005, 0.505])


@pytest.mark.parametrize("seed", [0, 11, 22, 101])
def test_gepa_sparse_tie_pruning_tickets_and_choice_match_upstream(seed, monkeypatch):
    front = Frontier(
        [H0, Candidate("GEPA-P", {"instruction": "A"}), Candidate("GEPA-P", {"instruction": "B"})],
        {
            "h0_only": {0: 100},
            "easy": {0: 1.005, 1: -1.0},
            "hard": {0: -1.0, 2: -2.0},
            "shared_tie": {0: 1.005, 1: 1.01, 2: 1.01},
        },
    )
    competing = {k: v for k, v in front.scores.items() if len(v) > 1}
    state = SimpleNamespace(prog_candidate_val_subscores=[
        {task: scores[i] for task, scores in competing.items() if i in scores} for i in range(3)
    ])
    means = [GEPAState.get_program_average_val_subset(state, i)[0] for i in range(3)]
    fronts = {task: {i for i, s in scores.items() if s == max(scores.values())}
              for task, scores in competing.items()}
    expected_pruned = remove_dominated_programs(fronts, means)
    assert expected_pruned["shared_tie"] == {1}
    pruned = []

    def prune(fronts, scores):
        result = remove_dominated_programs(fronts, scores)
        pruned.append(result)
        return result

    monkeypatch.setattr("gepa.gepa_utils.remove_dominated_programs", prune)

    class Tickets(Random):
        def choice(self, population):
            self.tickets = list(population)
            return super().choice(population)

    upstream, actual = Tickets(seed), Tickets(seed)
    chosen = select_program_candidate_from_pareto_front(fronts, means, upstream)
    assert front.choose(actual) == chosen
    assert actual.tickets == upstream.tickets
    assert pruned == [expected_pruned, expected_pruned]
    assert "h0_only" not in pruned[-1]
    assert all(len(scores) == len(competing[task]) for task, scores in front.scores.items() if task in competing)


def test_all_proposal_trajectories_accessible_in_pages(tmp_path):
    from rsi_efficiency.methods.paired import InvalidTraceRequest, ProposalEvidence

    search = setup("IFB", "ACE", tmp_path)
    tasks = search.train[:10]
    evidence = ProposalEvidence.load(search, H0, tasks)
    rows = evidence.parent.observations
    # Include content beyond the initial summary and beyond the first trajectory page.
    rows[-1] = replace(rows[-1], trace=({"event": "long_event", "contents": "x" * 65000 + "tail-marker"},))
    key = tasks[-1].task_id
    improve = Mock(side_effect=[json.dumps({"read_trace": {"task_id": key, "page": 3}}), "done"])
    assert evidence.inspect("inspect", improve) == "done"
    assert "tail-marker" not in improve.call_args_list[0].args[0]
    assert "tail-marker" in improve.call_args_list[1].args[0]
    with pytest.raises(InvalidTraceRequest):
        evidence.inspect("inspect", lambda _: '{"read_trace":{"task_id":"not-in-n","page":1}}')


def test_ace_six_abstentions_without_candidates(tmp_path, monkeypatch):
    search = setup("IFB", "ACE", tmp_path)
    original = search.pool.reflect

    def abstain(*args, **kwargs):
        reply = original(*args, **kwargs)
        if not search.pool.messages[-1][0]["content"].startswith("Examine expensive"):
            reply.data["choices"][0]["message"]["content"] = '{"reasoning":"abstain","operations":[]}'
        return reply

    monkeypatch.setattr(search.pool, "reflect", abstain)
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    assert search.run() == H0 and search.stop_reason == "no_improvement"
    assert search.rounds == search.no_improvement == 6 and not search.budget.proposals
    assert all(read_json(p)["result"] == "abstained" for p in (tmp_path / "ace").glob("*/update.json"))

@pytest.mark.parametrize("method", ["GEPA-P", "ACE"])
def test_round_commit_continues_with_identical_parent_history_rng_and_budget(tmp_path, method):
    def instance(path, pool):
        search = setup("IFB", method, path, pool=pool, limit=300)
        sampling = replace(search.protocol.evolve, proposal_tasks=2, expansion_tasks={"IFB": 1})
        search.protocol = replace(search.protocol, evolve=sampling)
        return search

    reference = instance(tmp_path / "reference", Improver())
    reference.run(validation=True, validation_rounds=3)
    provider = Improver()
    partial = instance(tmp_path / "resumed", provider)
    commit = partial.finish_round

    def stop(improved):
        commit(improved)
        raise CellStopped("exit immediately after the commit")

    partial.finish_round = stop
    with pytest.raises(CellStopped):
        partial.run(validation=True, validation_rounds=3)
    resumed = instance(partial.work, provider)
    resumed.recovering = True
    resumed.run(validation=True, validation_rounds=3)
    assert read_json(reference.work / "checkpoint.json") == read_json(resumed.work / "checkpoint.json")
    assert reference.pool.messages == provider.messages
    assert len(list((resumed.work / "rounds").glob("*.json"))) == 3
    assert not list((resumed.work / "current").iterdir())


def test_gepa_resume_after_parent_draw_restores_post_draw_rng_without_drawing(tmp_path, monkeypatch):
    from rsi_efficiency.methods.gepa_p.search import ProposalEvidence

    def instance():
        search = setup("IFB", "GEPA-P", tmp_path, pool=Improver(), limit=300)
        search.protocol = replace(search.protocol, evolve=replace(search.protocol.evolve, proposal_tasks=2,
                                                                  expansion_tasks={"IFB": 1}))
        return search

    original = instance()
    load = ProposalEvidence.load
    def interrupt(search, parent, tasks):
        if search.rounds == 1:
            raise CellStopped("after parent draw")
        return load(search, parent, tasks)

    with monkeypatch.context() as patch:
        patch.setattr(ProposalEvidence, "load", interrupt)
        with pytest.raises(CellStopped, match="after parent draw"):
            original.run(validation=True, validation_rounds=2)
    saved = read_json(tmp_path / "current/0002/parent.json")
    resumed = instance()
    resumed.recovering = True
    monkeypatch.setattr(Frontier, "choose", lambda *_: pytest.fail("redrew committed parent"))
    resumed.run(validation=True, validation_rounds=2)
    assert read_json(tmp_path / "checkpoint.json")["rng"] == saved["rng_after"]
    assert read_json(tmp_path / "gepa/0002.json")["parent"] == saved["parent"]
