"""The formal RRSI analysis roles with archived reply shapes and settled-call replay."""

import json
import re

import pytest
from test_prompt_search import setup
from test_reflection_evidence import ReceiptedPool

from rsi_efficiency.api import CellStopped
from rsi_efficiency.common import read_json
from rsi_efficiency.methods.rrsi.search import Evolution


def test_dispatch_body_executes_one_unambiguous_action(tmp_path):
    Evolution(setup("HQA", "RRSI", tmp_path))
    from rrsi.analysis_actions import decode_action
    from rrsi.digester import digest_task

    read = {"action": "read_file", "path": "task-example.txt", "offset": 1, "limit": 2}
    raw = json.dumps(read) * 2
    alias = read["path"][:-4]
    (tmp_path / read["path"]).write_text('{"tokens":100}\npublic event\n')
    finish = json.dumps({"action": "return", "digest": {"opportunity": "shorter output"}})
    replies = iter([raw + finish, raw + " trailing", raw, finish * 3])
    prompts = []

    def generate(prompt, **_):
        prompts.append(prompt)
        return next(replies)

    result = digest_task(tmp_path, alias, "cost", "", max_turns=4, generate_fn=generate)
    assert result["opportunity"] == "shorter output"
    assert "Conflicting actions" in prompts[1] and "Nothing was executed" in prompts[2]
    assert all("[you] " not in p for p in prompts[:3]) and prompts[3].count("[you] ") == 1
    assert "No more reads" in prompts[-1]
    assert decode_action('{"action":"glob"}  \n { "action" : "glob" }') == {"action": "glob"}
    for invalid in (
        '{"action":"glob"}{"action":"glob"',
        '[{"action":"glob"}]',
        '{"action":"read_file","offset":1}{"action":"read_file","offset":true}',
        '{"action":"glob","action":"return"}',
    ):
        with pytest.raises(ValueError):
            decode_action(invalid)


@pytest.mark.parametrize("domain", ["HQA", "TAU", "APP", "IFB", "ALF"])
def test_cost_digest_reaches_both_proposers(domain, tmp_path):
    roles = []
    resumed = False

    def respond(prompt, _):
        if prompt.startswith("=== EVOLVE TASK TABLE"):
            roles.append("analyst")
            if "[result]" in prompt:
                assert "shorter output" in prompt
                return '{"action":"report","cost_opportunities":[{"mode":"shorter output"}]}'
            ids = re.findall(r"(task-[0-9a-f]+) [^\n]+trace=yes", prompt)
            return json.dumps(
                {"action": "digest_many", "requests": [{"task_id": key, "lens": "cost"} for key in ids[:3]]}
            )
        if prompt.startswith("Assigned trace:"):
            key = prompt.split()[2]
            if "[you]" not in prompt:
                roles.append("read")
                return json.dumps({"action": "read_file", "path": key, "limit": 2}) * 2
            if domain == "HQA" and not resumed:
                raise CellStopped("after paid duplicate read")
            roles.append("return")
            return '{"action":"return","digest":{"opportunity":"shorter output"}}'
        roles.append("proposer")
        assert "shorter output" in prompt
        return '{"action":"done","edits":[],"summary":"no source edit"}'

    pool = ReceiptedPool(respond)
    s = setup(domain, "RRSI", tmp_path, pool=pool)
    if domain == "HQA":
        with pytest.raises(CellStopped):
            s.run(validation=True)
        assert s.rounds == s.no_improvement == 0 and len(pool.calls) == 2
        hashes = {read_json(p)["request_sha256"] for p in (tmp_path / "reflection").glob("*.json")}
        s = setup(domain, "RRSI", tmp_path, pool=pool)
        resumed = s.recovering = True
    s.run(validation=True)
    if resumed:
        reused = [read_json(p) for p in (tmp_path / "reflection-reuse").glob("*.json")]
        assert {r["request_sha256"] for r in reused} == hashes and all(
            r["new_dispatches"] == 0 for r in reused
        )
    report = read_json(tmp_path / "rrsi/0001/analysis_report.json")
    assert report["n_digests"] == report["successful_digests"] == 1
    assert roles[:4] == ["analyst", "read", "return", "analyst"] and set(roles[4:]) == {"proposer"}
    assert len(read_json(tmp_path / "rrsi/0001/round.json")["variants"]) == 2
    assert s.record["improver_confirmed_tokens"] == 19 * len(pool.calls)


def test_cost_assignments_exhausted_stops_before_empty_dispatch_and_patience(tmp_path):
    analysts, digesters = [], []

    def respond(prompt, _):
        if prompt.startswith("=== EVOLVE TASK TABLE"):
            analysts.append(prompt)
            keys = re.findall(r"(task-[0-9a-f]+) [^\n]+trace=yes", prompt)
            return json.dumps(
                {"action": "digest_many", "requests": [{"task_id": key, "lens": "cost"} for key in keys[:3]]}
            )
        digesters.append(prompt)
        return '{"action":"glob"}{"action":"return"}'

    pool = ReceiptedPool(respond)
    s = setup("TAU", "RRSI", tmp_path, pool=pool)
    with pytest.raises(RuntimeError, match="budget exhausted without a successful cost digest"):
        s.run(validation=True)
    report = read_json(tmp_path / "rrsi/0001/analysis_report.json")
    assert report["n_digests"] == len(analysts) == len({a["task_id"] for a in report["assignments"]}) == 3
    assert len(digesters) == 18 and report["successful_digests"] == 0
    assert all("error" in a for a in report["assignments"])
    assert s.rounds == s.no_improvement == 0 and not s.budget.proposals
    assert s.record["improver_confirmed_tokens"] == 21 * 19
    assert not (tmp_path / "shortlist.json").exists()
    s = setup("TAU", "RRSI", tmp_path, pool=pool)
    s.recovering = True
    with pytest.raises(RuntimeError, match="budget exhausted"):
        s.run(validation=True)
    assert len(pool.calls) == 21 and s.record["improver_confirmed_tokens"] == 21 * 19


def test_failed_cost_can_be_replaced_within_the_three_slots(tmp_path):
    s = setup("IFB", "RRSI", tmp_path)
    ev = Evolution(s)
    from rrsi.analyst import analyze, load_digests

    from rsi_efficiency.methods.candidate import H0
    from rsi_efficiency.methods.rrsi.evidence import Evidence

    tasks = s.train[:3]
    sample = Evidence.collect(s.evolve(H0, tasks), tasks, traces=True)
    a, b, c = sample.traces
    prompts, dispatched = [], []
    requests = [
        {"task_id": a, "lens": "cost"},
        {"task_id": b, "lens": "cost"},
        {"task_id": c, "lens": "success"},
    ]

    def generate(prompt, **_):
        prompts.append(prompt)
        if len(prompts) == 4:
            assert "Digest dispatch is closed" in prompt
            return '{"action":"report"}'
        return json.dumps(
            {"action": "digest_many", "requests": requests if len(prompts) < 3 else requests[2:]}
        )

    def digest(_, key, lens, *args, **kwargs):
        dispatched.append(key)
        return {
            "task_id": key,
            "lens": lens,
            **({"error": "no digest returned"} if key == a else {"opportunity": "shorter output"}),
        }

    result = analyze(
        ev.domain, sample.traces, sample.tasks, tmp_path, {}, generate_fn=generate, digest_fn=digest
    )
    assert dispatched == [a, b, c] and len(prompts) == 4
    assert (result["n_digests"], result["successful_digests"]) == (3, 2)
    assert {r["task_id"] for r in load_digests(tmp_path)} == {b, c}
    assert result["assignments"][0]["error"] == "no digest returned"


def test_context_reads_cannot_dispatch_an_assignment_on_last_analyst_call(tmp_path):
    from dataclasses import replace

    from rsi_efficiency.methods.candidate import H0
    from rsi_efficiency.methods.rrsi.evidence import Evidence

    def respond(prompt, i):
        if i == 0:
            ref = re.search(r"read_context ref=([^ ]+)", prompt)[1]
            return json.dumps({"action": "read_context", "ref": ref, "limit": 10}) * 2
        assert "Final Analyst call" in prompt
        return json.dumps({"action": "digest_many", "requests": [{"lens": "cost", "task_id": key}]})

    pool = ReceiptedPool(respond, limit=22_000)
    search = setup("IFB", "RRSI", tmp_path, pool=pool)
    ev = Evolution(search)
    ev.turns = replace(ev.turns, analyst=2)
    tasks = search.train[:1]
    evidence = Evidence.collect(search.evolve(H0, tasks), tasks, traces=True)
    (key,) = evidence.tasks
    result = ev.analyze(ev.domain, evidence.traces, evidence.tasks, tmp_path, {"prior": "x" * 60_000})
    assert result["error"] and result["n_digests"] == 0 and result["assignments"] == []
    assert len(pool.calls) == 2 and search.budget.improver_tokens == 38


def test_first_digest_call_requires_visible_assigned_receipt(tmp_path):
    from rsi_efficiency.methods.reflection_context import ContextOverflow

    def respond(prompt, _):
        assert '1: {"tokens":321}' in prompt
        return '{"action":"return","digest":{"opportunity":"inspect repeated output"}}'

    pool = ReceiptedPool(respond)
    search = setup("HQA", "RRSI", tmp_path, pool=pool)
    search.reflection_fits = lambda prompt, system, **_: len(prompt) + len(system or "") <= 850
    ev = Evolution(search)
    trace = tmp_path / "task-example.txt"
    trace.write_text('{"tokens":321}\npublic event\n')
    assert ev.digest(tmp_path, trace.stem, "cost", "", [], model=None)["lens"] == "cost"
    trace.write_text(json.dumps({"cost_by_stage": "x" * 2000}) + "\n")
    with pytest.raises(ContextOverflow):
        ev.digest(tmp_path, trace.stem, "cost", "", [], model=None)
    assert len(pool.calls) == 1
