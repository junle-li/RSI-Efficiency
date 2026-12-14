"""Scoped public evidence, single-edit windows, offline preflight and receipt replay."""

import json
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rsi_efficiency.api import CellGate
from rsi_efficiency.common import atomic_json, digest, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.aflow.experience import Families
from rsi_efficiency.methods.aflow.proposal import ProposalEvidence, propose_graph
from rsi_efficiency.methods.aflow.search import root_graph
from rsi_efficiency.methods.candidate import H0
from rsi_efficiency.methods.reflection_context import estimate, messages_for
from rsi_efficiency.methods.rrsi import history
from rsi_efficiency.methods.rrsi.search import Evolution
from rsi_efficiency.protocol import Cell, load_protocol
from rsi_efficiency.search import Search


def search_at(folder, method="AFlow", domain="IFB", pool=None, **settings):
    protocol = replace(load_protocol(), **settings)
    return Search(Cell(method, domain), protocol.seeds["S01"], protocol, pool, CellGate(), None, folder, 1)


def parents(search, batch, failures=0):
    obs = []
    for i, task in enumerate(batch.n):
        stage = "generation" if search.cell.benchmark == "IFB" else "reasoning"
        call = {
            "role": "task",
            "stage": stage,
            "total_tokens": 100 + i,
            "prompt_tokens": 90,
            "completion_tokens": 10 + i,
            "finish_reason": "stop",
        }
        event = {
            "event": "model",
            "stage": stage,
            "messages": [{"role": "user", "content": "public question"}],
            "output": {"content": "PUBLIC_RAW_" + str(i)},
            "parameters": {},
        }
        metrics = {
            "right_answer": "PRIVATE_GOLD",
            "calls": [call],
            "strict_all": i >= failures,
            "answer_em": False,
            "answer_f1": 0.299 if i < failures else 0.3,
        }
        score = metrics["answer_em"] if search.cell.benchmark == "HQA" else metrics["strict_all"]
        obs.append(
            Observation(
                Trial(task.task_id, 101, float(score), 100 + i, "prediction", metrics),
                (event,),
            )
        )
    return Measurement(H0, obs)


def stage_record():
    arm = {"total_quality": 8, "mean_total_tokens": 30}
    return {
        "tasks": 10,
        "parent": arm,
        "h0": arm,
        "child": {"total_quality": 7, "mean_total_tokens": 20},
        "triggered_tasks": 7,
        "attributable_net_savings": 35,
        "pairs": [{"task_id": "earlier evolve task"}],
    }


@pytest.fixture
def aflow_inputs(monkeypatch):
    monkeypatch.setattr("rsi_efficiency.methods.aflow.proposal.payload", lambda task: {
        "question": "Where?", "prompt": "Reply briefly.", "answer": "PRIVATE_GOLD",
    })


@pytest.mark.parametrize("domain,failures,expected", [("HQA", 0, 0), ("HQA", 2, 2), ("IFB", 7, 3)])
def test_diagnostics_are_frozen_and_private_scores_and_m_are_inaccessible(
    tmp_path, domain, failures, expected, aflow_inputs
):
    s = search_at(tmp_path, domain=domain)
    root = root_graph(domain)
    batch = s.round_tasks(1)
    native = parents(s, batch, failures)
    families = Families(tmp_path, root.id, 0, None)
    before = s.rng.getstate()

    def build():
        return ProposalEvidence(s, root, batch.n, native, native, families, tmp_path)

    evidence = build()
    if domain == "HQA":
        assert all(row["parent"]["quality"] == 0 for row in evidence.rows)
    assert len(evidence.logs) == len({r["id"] for r in evidence.logs}) == expected
    assert {r["id"] for r in evidence.logs} <= {r.task_id for r in batch.n[:failures]}
    assert s.rng.getstate() == before and s.round_tasks(1) == batch
    assert evidence.logs == build().logs
    prompt = evidence.initial(s.reflection_fits)
    assert "PRIVATE_GOLD" not in prompt and "right_answer" not in prompt
    expensive = max(evidence.rows, key=lambda r: r["parent"]["total_tokens"])
    assert "PUBLIC_RAW_9" not in prompt
    assert "PUBLIC_RAW_9" in evidence.read(
        {"action": "read_trace", "task_id": expensive["id"], "from_step": 1}
    )
    assert expensive["parent"]["total_tokens"] == expensive["h0"]["total_tokens"] == 109
    with pytest.raises(ValueError, match="this round"):
        evidence.read({"action": "read_trace", "task_id": batch.m[0].task_id})
    with pytest.raises(ValueError, match="sampled evolve"):
        ProposalEvidence(
            s, root, [replace(r, split="test") for r in batch.n], native, native, families, tmp_path
        )


def test_generating_graph_history_rebuild_and_large_single_child_pages(tmp_path, aflow_inputs):
    s = search_at(tmp_path)
    root = root_graph("IFB")
    batch = s.round_tasks(1)
    native = parents(s, batch, failures=1)
    families = Families(tmp_path / "aflow", root.id, 0, None)
    for i in range(1, 12):
        parent = "different-graph" if i == 4 else root.id
        reason = {9: "invalid_parent", 10: "duplicate", 11: "invalid_proposal"}.get(i, "parent_screen_failed")
        edge = {
            "parent": parent,
            "execution_parent": H0.id if parent == root.id else parent,
            "candidate": f"child-{i}",
            "change": f"hypothesis-{i}",
            "reason": reason,
            "n": stage_record() if i < 9 else None,
            "m": None,
            "n+m": None,
        }
        if i == 7:
            edge["change"] += " repeated edit text" * 2500 + "END_OF_RECORD"
        atomic_json(families.path(i), edge)
        families.add(i, edge)
    restored = Families(tmp_path / "aflow", root.id, 11, None)
    assert restored.index == families.index
    assert len(restored.measured(root.id)) == 7
    records = ProposalEvidence(s, root, batch.n, native, native, restored, tmp_path / "next")
    text = records.initial(s.reflection_fits)
    assert "hypothesis-1" in text and "END_OF_RECORD" in text and "hypothesis-4" not in text
    assert "child-9" not in text and "child-10" not in text and "child-11" not in text
    # If the complete request just exceeds the budget, keep the actual diagnostic
    # and switch the direct children to their index before abbreviating its trace.
    near_limit = records.initial(lambda body: len(body) < len(text))
    assert "PUBLIC_RAW_0" in near_limit and "hypothesis-1" not in near_limit
    assert all(c in near_limit for c in restored.measured(root.id))
    indexed = records.initial(lambda text: len(text) < 30_000)
    assert "hypothesis-1" not in indexed and all(c in indexed for c in restored.measured(root.id))
    summary = records.children["child-7"]["summary"]
    assert summary["stages"]["n"]["score_delta_vs_parent"] == -1
    assert summary["stages"]["n"]["mean_paid_token_delta_vs_parent"] == -10
    assert summary["stages"]["n"]["attributable_net_savings"] == 35 and summary["stages"]["m"] == "未评"
    action = {"action": "read_experience", "child": "child-7", "limit": 2000}
    assert "next offset=2000" in records.read(action)
    assert "END_OF_RECORD" in records.read({**action, "offset": 47000})
    full = records.read({**action, "view": "full", "limit": 100_000})
    assert "earlier evolve task" in full and '"m":"未评"' in full
    with pytest.raises(ValueError, match="direct child"):
        records.read({**action, "child": "child-4"})
    families.path(1).unlink()
    with pytest.raises(ValueError, match="missing.*0001"):
        Families(tmp_path / "aflow", root.id, 11, None)


def test_real_edit_windows_count_individual_edits_once(tmp_path):
    rows, scoreboard = [], []
    ev = Evolution(search_at(tmp_path, "RRSI"))
    for i in range(1, 15):
        folder = tmp_path / str(i)
        entries = []
        for v in (1, 2):
            edits = [
                {
                    "id": f"E{e}",
                    "component": "prompt",
                    "hypothesis": f"test {e}",
                    "targets": ["answer.instruction"],
                }
                for e in range(3)
            ]
            measured = v == 1 or i % 2 == 0
            n_only = measured and i % 3 == 0
            entry = {
                "variant": v,
                "repair": 0,
                "round": i,
                "candidate": f"C{i}-{v}",
                "edits": edits,
                "status": "screen_failed" if n_only else "eligible" if measured else "critic_reject",
                "adopted": measured and not n_only and v == 1,
            }
            if measured:
                stage = "n" if n_only else "n+m"
                entry["batches"] = {s: stage_record() for s in (("n",) if n_only else ("n", "m", "n+m"))}
                atomic_json(
                    folder / f"variant-{v}/feedback-{stage}.json",
                    {
                        "stage": stage,
                        "candidate": entry["candidate"],
                        "per_task": {"a": {"delta_quality": -1}},
                        "predictions": [
                            {
                                "edit": e["id"],
                                "predicted": ["a"],
                                "cost_lever": "input",
                                "saved_tokens": ["a"],
                                "observed_deltas": {},
                                "lost_quality": ["a"],
                            }
                            for e in edits
                        ],
                    },
                )
            stale = {
                **entry,
                "repair": 0,
                "status": "critic_reject",
                "adopted": False,
                "edits": [{**edit, "id": "dropped-" + edit["id"]} for edit in edits],
            }
            stale.pop("batches", None)
            entry["repair"] = 1
            entries.extend([stale, entry] if v == 1 else [entry, stale])
        delta, feedback, previous = history.records(folder, entries, 2)
        ev.remember(folder, entries)
        rows.extend(delta)
        scoreboard.extend(feedback)
    assert len(rows) == 14 * 2 * 3 and all(not r["edit_id"].startswith("dropped-") for r in rows)
    view = history.edit_window(rows)
    assert len(view) == 40
    assert sum(r["stage"] == "未评" for r in view) == 4
    assert [(r["round"], r["variant"], r["edit_id"]) for r in view] == sorted(
        (r["round"], r["variant"], r["edit_id"]) for r in view
    )
    assert [r for r in view if r["stage"] == "未评"] == [r for r in rows if r["stage"] == "未评"][-4:]
    assert ev.scoreboard == scoreboard[-20:] and all(r["stage"] != "未评" for r in ev.scoreboard)
    assert len({(r["candidate"], r["edit_id"]) for r in scoreboard}) == len(scoreboard)
    assert all(r["measurement"] == "whole_candidate" and r["bundle_size"] == 3 for r in view)
    assert [r["result"] for r in previous] == ["inherited", "qualified_runner_up"]


def test_offline_budget_counts_utf8_once_and_reserves_actual_output(monkeypatch):
    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **kw: pytest.fail("tokenizer attempted a network fetch"))
    messages = [
        {"role": "system", "content": "中"},
        {"role": "assistant", "content": "x"},
        {"role": "tool", "content": "中", "tool_call_id": "x"},
    ]
    result = estimate(messages, 850_000, 20_000)
    assert result.utf8_bytes == 8 and result.estimated_input_tokens == 4
    assert result.template_tokens == 15 and result.cl100k_base_tokens is None and result.fits
    critical = estimate(messages_for(" word" * 400_000, "audit"), 850_000, 32_768)
    assert critical.cl100k_base_tokens == 400_001 and critical.fits
    overflow = estimate(messages_for("🙂界" * 300_000, None), 850_000, 20_000)
    assert overflow.cl100k_base_tokens >= 900_000 and not overflow.fits


class ReceiptedPool:
    def __init__(self, respond, limit=None):
        self.respond = respond
        self.context_limits = [(limit, False)] if limit else []
        self.calls = []

    def reflect(self, gate, messages, parameters, before_send, *, reasoning, audit_path):
        before_send()
        raw = self.respond(messages[-1]["content"], len(self.calls))
        self.calls.append(messages)
        # Simulate interruption after the acknowledged response became durable.
        counts = {"prompt_tokens": 13, "completion_tokens": 6, "total_tokens": 19}
        call = {"status": "completed", "slot": "OPT", **counts}
        atomic_json(
            audit_path,
            {
                "response": raw,
                "request_sha256": digest([messages, parameters, reasoning]),
                "counted_total_tokens": 19,
                "attempts": [
                    {
                        "status": "completed",
                        "calls": [call],
                        "confirmed_total_tokens": 19,
                        "counted_total_tokens": 19,
                    }
                ],
            },
        )
        return SimpleNamespace(
            total_tokens=19, data={"usage": counts, "choices": [{"message": {"content": raw}}]}
        )


def test_graph_read_resume_reuses_confirmed_reply_and_single_final_submission(tmp_path, monkeypatch):
    from rsi_efficiency.methods.aflow import proposal
    from rsi_efficiency.validate_workflows import draft

    root = root_graph("IFB")

    def respond(prompt, i):
        if i == 0:
            return json.dumps(
                {"action": "read_trace", "task_id": batch.n[-1].task_id, "notes": "inspect costly success"}
            )
        assert "PUBLIC_RAW_9" in prompt and "inspect costly success" in prompt
        graph = root.definition["graph"].replace(
            "op.generation(view)", 'op.generation(op.hint(view, "Short."))'
        )
        return f"<modification>short answer</modification><graph>{graph}</graph><prompt></prompt>"

    pool = ReceiptedPool(respond)
    s = search_at(tmp_path, pool=pool)
    batch = s.round_tasks(1)
    native = parents(s, batch)
    folder = tmp_path / "aflow/0001"
    families = Families(tmp_path / "aflow", root.id, 0, None)
    bind = proposal.bind

    def stop(path, value):
        if path.parent.name == "reads":
            raise RuntimeError("crash before read checkpoint")
        bind(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(proposal, "bind", stop)
        with pytest.raises(RuntimeError, match="before read"):
            propose_graph(s, root, batch.n, native, native, families, folder)
    assert len(pool.calls) == 1 and not s.budget.proposals
    s = search_at(tmp_path, pool=pool)
    s.restore_round()
    s.restore_round()
    assert s.budget.improver_tokens == 19
    # Engineering validation resumes the same reader as the registered optimizer.
    candidate, _ = draft(s, batch.n, {"root": root}, {"h0": native})
    assert len(pool.calls) == 2 and s.budget.proposals == {candidate.id} and s.budget.improver_tokens == 38
    assert read_json(folder / "proposal.json")["reads"] == 1 and (folder / "reads/0001.json").is_file()
    s = search_at(tmp_path, pool=pool)
    s.restore_round()
    assert draft(s, batch.n, {"root": root}, {"h0": native})[0] == candidate
    assert s.budget.improver_tokens == 38 and len(pool.calls) == 2 and s.budget.proposals == {candidate.id}


@pytest.mark.parametrize("limit,repeats", [(22_000, 20_000), (850_000, 300_000)])
def test_rrsi_long_review_can_read_its_tail_within_existing_turns_and_replay(tmp_path, limit, repeats):
    long_review = "🙂界" * repeats + "FINAL_REVIEW_NOTE"
    system = "You are the proposer of this variant."

    def respond(prompt, i):
        if i == 0:
            assert "FINAL_REVIEW_NOTE" not in prompt
            ref = re.search(r"read_context ref=([^ ]+)", prompt)[1]
            return json.dumps(
                {"action": "read_context", "ref": ref, "offset": len(long_review) - 20, "limit": 130}
            )
        assert "FINAL_REVIEW_NOTE" in prompt and "Private other variant" not in prompt
        return '{"action":"done"}'

    pool = ReceiptedPool(respond, limit=limit)
    content = "=== REVIEWER OBJECTIONS ===\n" + long_review
    for restart in (False, True):
        s = search_at(tmp_path, method="RRSI", pool=pool)
        if restart:
            s.restore_round()
        call = Evolution(s).role_calls("variant-2/repair-1/proposer", 2)
        assert call(content, system=system) == '{"action":"done"}'
        assert call(content, system=system) is None and len(pool.calls) == 2
        assert s.budget.improver_tokens == 38
        for p in (tmp_path / "reflection").glob("*.json"):
            context = read_json(p)["context_budget"]
            assert context["context_window"] == limit and context["max_output_tokens"] == 20_000
            assert context["usage_prompt_tokens"] == 13
            assert (context["cl100k_base_tokens"] is not None) == (limit == 22_000)
    with pytest.raises(ValueError, match="pagination"):
        s.improve(content, system=system, temperature=0)
    assert len(pool.calls) == 2
    pool.respond = lambda *args: "tiny"
    assert s.improve("abc", max_tokens=10) == "tiny"
    assert read_json(tmp_path / "reflection/000003.json")["context_budget"]["max_output_tokens"] == 10


def test_aflow_850k_window_indexes_and_pages_an_oversized_direct_child(tmp_path):
    root = root_graph("IFB")
    long_change = "🙂界" * 300_000 + "END_OF_LARGE_EDIT"
    edge = {
        "parent": root.id,
        "candidate": "measured-child",
        "change": long_change,
        "reason": "parent_screen_failed",
        "n": stage_record(),
        "m": None,
        "n+m": None,
    }
    families = Families(tmp_path / "aflow", root.id, 0, None)
    atomic_json(families.path(1), edge)
    families.add(1, edge)

    def respond(prompt, i):
        assert "measured-child" in prompt
        if i == 0:
            assert "END_OF_LARGE_EDIT" not in prompt and "parent_screen_failed" in prompt
            return json.dumps(
                {
                    "action": "read_experience",
                    "child": "measured-child",
                    "view": "summary",
                    "offset": len(long_change) - 30,
                    "limit": 100,
                }
            )
        assert "END_OF_LARGE_EDIT" in prompt and "next offset" in prompt
        return "<modification>final</modification><graph>graph</graph><prompt></prompt>"

    pool = ReceiptedPool(respond)
    s = search_at(tmp_path, pool=pool)
    s.rounds = 1
    batch = s.round_tasks(2)
    native = parents(s, batch)
    folder = tmp_path / "aflow/0002"
    raw = propose_graph(s, root, batch.n, native, native, families, folder)
    assert raw.startswith("<modification>") and not s.budget.proposals
    assert len(pool.calls) == 2 and s.budget.improver_tokens == 38
    for messages in pool.calls:
        assert estimate(messages, 850_000, 32_768).fits


def test_digester_cap_includes_assignment_fields_and_long_reads_keep_offsets(tmp_path):
    Evolution(search_at(tmp_path, "RRSI"))
    from rrsi.digester import DIGEST_MAX_CHARS, digest_task

    alias = "task-a"
    (tmp_path / f"{alias}.txt").write_text("receipt\n" + "x" * 30_000 + "END")
    replies = iter(
        [
            {"action": "read_file", "path": "other.txt"},
            {"action": "read_file", "path": f"{alias}.txt"},
            {"action": "read_file", "path": f"{alias}.txt", "char_offset": 25000},
            {"action": "return", "digest": {"opportunity": "x" * (DIGEST_MAX_CHARS - 32)}},
            {"action": "return", "digest": {"opportunity": "short"}},
        ]
    )
    seen = []

    def generate(prompt, **kwargs):
        seen.append(prompt)
        return json.dumps(next(replies))

    d = digest_task(tmp_path, alias, "cost", "", generate_fn=generate, max_turns=5)
    assert "only readable file" in seen[1] and "next char_offset=25000" in seen[2] and "END" in seen[3]
    assert "cap is 6000" in seen[4] and len(json.dumps(d, ensure_ascii=False)) <= 6000


def _graph_edit():
    graph = (
        root_graph("IFB")
        .definition["graph"]
        .replace("op.generation(view)", 'op.generation(op.hint(view, "Short."))')
    )
    return f"<modification>short answer</modification><graph>{graph}</graph><prompt></prompt>"


def _aflow_round(work, pool, *, resume=False):
    search = search_at(work, pool=pool)

    def execute(candidate, rows):
        obs = parents(search, SimpleNamespace(n=rows)).observations
        return Measurement(candidate, obs)

    search.evolve = execute
    search.recovering = resume
    search.run(validation=True)
    return search


@pytest.mark.parametrize("last", ["read", "bad_xml", "unchanged", "valid"])
def test_registered_aflow_bounds_stalled_reads_and_charges_only_submission(tmp_path, last):
    from rsi_efficiency.validate_workflows import draft

    invalid = '{"action": "unknown"}'
    # A provider willing to repeat this action 24 times must receive only four requests.
    replies = [invalid] * 24
    if last == "bad_xml":
        replies[3] = "<modification>unfinished</modification>"
    elif last == "unchanged":
        graph = root_graph("IFB").definition["graph"]
        prompt = root_graph("IFB").definition["prompt"]
        replies[3] = f"<modification>unchanged</modification><graph>{graph}</graph><prompt>{prompt}</prompt>"
    elif last == "valid":
        replies[3] = _graph_edit()

    def respond(prompt, i):
        assert ("FINAL SUBMISSION ONLY" in prompt) == (i == 3)
        return replies[i]

    pool = ReceiptedPool(respond)
    s = _aflow_round(tmp_path, pool)
    folder = tmp_path / "aflow/0001"
    terminal = read_json(folder / "proposal.json")
    assert terminal["consecutive_no_progress"] == terminal["reads"] == 3 and terminal["final_submission_only"]
    assert len(pool.calls) == 4 and s.budget.improver_tokens == s.record["improver_confirmed_tokens"] == 76
    assert len(s.budget.proposals) == int(last == "valid")
    assert s.rounds == s.no_improvement == 1
    edge = read_json(folder / "evaluation.json")
    assert edge["reason"] == ("no_changed_workflow_triggered" if last == "valid" else "read_no_progress")
    assert terminal["exit_reason"] == ("submitted" if last == "valid" else "read_no_progress")
    if last != "valid":
        assert edge["n"] is edge["m"] is edge["n+m"] is None
        assert "child" not in edge and "candidate" not in edge
        # The independent engineering entry uses the same terminal contract and receipts.
        engineering = tmp_path / "engineering"
        other_pool = ReceiptedPool(respond)
        for _ in range(2):
            eng = search_at(engineering, pool=other_pool)
            eng.restore_round()
            tasks = eng.round_tasks(1)
            assert draft(eng, tasks.n, {"root": root_graph("IFB")}, {"h0": parents(eng, tasks)}) is None
        receipt = read_json(engineering / "improver.json")
        assert receipt["rejected"] == "read_no_progress" and receipt["improver_tokens"] == 76
        assert len(other_pool.calls) == 4


@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.parametrize(
    "cut", ["before_transition", "after_transition", "after_final_receipt", "after_terminal"]
)
def test_aflow_final_call_restart_matches_uninterrupted(tmp_path, monkeypatch, cut, valid):
    from rsi_efficiency.methods.aflow import proposal

    def respond(prompt, i):
        assert i < 4
        assert ("FINAL SUBMISSION ONLY" in prompt) == (i == 3)
        return _graph_edit() if i == 3 and valid else '{"action":"bad syntax"'

    reference, interrupted = tmp_path / "reference", tmp_path / "interrupted"
    reference_pool, pool = ReceiptedPool(respond), ReceiptedPool(respond)
    expected = _aflow_round(reference, reference_pool)
    bind, write = proposal.bind, proposal.atomic_json

    def transition(path, row):
        stop = path.name == "0003.json" and path.parent.name == "reads"
        if stop and cut == "before_transition":
            raise RuntimeError("power loss")
        bind(path, row)
        if stop and cut == "after_transition":
            raise RuntimeError("power loss")

    def terminal(path, row):
        if path.name == "proposal.json" and cut == "after_final_receipt":
            raise RuntimeError("power loss")
        write(path, row)
        if path.name == "proposal.json" and cut == "after_terminal":
            raise RuntimeError("power loss")

    with monkeypatch.context() as patch:
        patch.setattr(proposal, "bind", transition)
        patch.setattr(proposal, "atomic_json", terminal)
        with pytest.raises(RuntimeError, match="power loss"):
            _aflow_round(interrupted, pool)
    assert len(pool.calls) == (3 if "transition" in cut else 4)
    actual = _aflow_round(interrupted, pool, resume=True)
    assert reference_pool.calls == pool.calls and len(pool.calls) == 4
    assert actual.budget.improver_tokens == expected.budget.improver_tokens == 76
    assert actual.budget.proposals == expected.budget.proposals
    assert actual.no_improvement == expected.no_improvement == 1
    for name in ("proposal.json", "evaluation.json", "reads/0003.json"):
        assert read_json(reference / "aflow/0001" / name) == read_json(interrupted / "aflow/0001" / name)


def test_aflow_tracks_delivered_pages_across_bounds_notes_and_targets(tmp_path):
    root = root_graph("IFB")
    pool = ReceiptedPool(lambda _, i: responses[i])
    s = search_at(tmp_path, pool=pool)
    batch = s.round_tasks(1)
    native = parents(s, batch)
    native = Measurement(
        H0,
        [
            replace(obs, trace=(*obs.trace, {"event": "public", "text": "next step"}))
            for obs in native.observations
        ],
    )
    families = Families(tmp_path / "aflow", root.id, 0, None)
    for i in range(1, 3):
        edge = {
            "parent": root.id,
            "candidate": f"C{i}",
            "change": "edit",
            "reason": "parent_screen_failed",
            "n": stage_record(),
            "m": None,
            "n+m": None,
        }
        atomic_json(families.path(i), edge)
        families.add(i, edge)
    folder = tmp_path / "proposal"
    tid = batch.n[0].task_id
    trace = {"action": "read_trace", "task_id": tid, "from_step": 1, "to_step": 1, "limit": 2}
    actions = [{**trace, "offset": off} for off in range(0, 48, 2)]
    actions += [
        {**trace, "to_step": 2, "notes": "look again"},
        {**trace, "limit": 1, "notes": "another note"},
        {**trace, "from_step": 2, "to_step": 2},
        {**trace, "from_step": 99},
        {"action": "read_context", "ref": "out-of-scope"},
        {**trace, "task_id": batch.n[1].task_id},
        *[{"action": "read_experience", "child": child} for child in ("C1", "C2", "C1")],
        {"action": "read_experience", "child": "C2", "offset": 999999},
        {"action": "read_experience", "child": "C1", "view": "full"},
        {**trace, "offset": 47},  # One character in this page has already been seen.
        {**trace, "offset": 47, "limit": 1},
    ]
    responses = [json.dumps(action, indent=i % 2) for i, action in enumerate(actions)] + [_graph_edit()]
    assert propose_graph(s, root, batch.n, native, native, families, folder) == _graph_edit()
    logs = [read_json(p) for p in sorted((folder / "reads").glob("*.json"))]
    assert [v["consecutive_no_progress"] for v in logs] == [0] * 24 + [1, 2, 0, 1, 2, 0, 0, 0, 1, 2, 0, 0, 1]
    assert logs[0]["returned_range"] == logs[24]["returned_range"] == [0, 2]
    assert logs[26]["returned_range"][0] > 48
    assert len(pool.calls) == len(actions) + 1 and s.budget.improver_tokens == 19 * len(pool.calls)
    assert not any(log["final_submission_only"] for log in logs)


def test_formal_aflow_stops_after_six_stalled_rounds(tmp_path):
    invalid = ['{"action":"not_a_reader"}'] * 24
    pool = ReceiptedPool(lambda _, i: invalid[i])
    s = search_at(tmp_path, pool=pool)
    s.evolve = lambda candidate, rows: parents(s, SimpleNamespace(n=rows))
    assert s.run() == H0 and s.stop_reason == "no_improvement"
    assert s.rounds == s.no_improvement == 6 and not s.budget.proposals
    assert len(pool.calls) == 24 and s.budget.improver_tokens == s.record["improver_confirmed_tokens"] == 456
    folders = sorted((tmp_path / "aflow").iterdir())
    assert all(read_json(f / "proposal.json")["reads"] == 3 for f in folders)
    assert all(read_json(f / "evaluation.json")["reason"] == "read_no_progress" for f in folders)


def test_duplicate_graph_after_final_chance_uses_existing_admission(tmp_path):
    def respond(prompt, i):
        if "FINAL SUBMISSION ONLY" in prompt:
            return _graph_edit()
        return "not even a readable action"

    pool = ReceiptedPool(respond)
    s = search_at(tmp_path, pool=pool)
    s.evolve = lambda candidate, rows: Measurement(
        candidate, parents(s, SimpleNamespace(n=rows)).observations
    )
    s.run(validation=True, validation_rounds=2)
    assert len(pool.calls) == 8 and s.budget.improver_tokens == 152
    assert len(s.budget.proposals) == 1 and s.no_improvement == 2
    assert read_json(tmp_path / "aflow/0002/evaluation.json")["reason"] == "duplicate"


def test_aflow_read_context_counts_actual_page_after_budget_shrinks_it(tmp_path):
    from rsi_efficiency.methods.aflow.proposal import StalledReads

    root = root_graph("IFB")
    root = replace(root, definition={**root.definition, "prompt": "# long parent comment\n" * 4000})
    ref, actual_end = "", 0

    def respond(prompt, i):
        nonlocal ref, actual_end
        if i == 0:
            ref = re.search(r"=== PARENT GRAPH AND PROMPTS ===\n\[read_context ref=([^ ]+)", prompt)[1]
        elif i == 1:
            match = re.search(r"\[chars 0:(\d+)/(\d+)\]", prompt)
            actual_end, total = map(int, match.groups())
            assert 0 < actual_end < total
        elif i == 7:
            assert "FINAL SUBMISSION ONLY" in prompt
            assert "read_context" not in prompt and READ_INSTRUCTIONS not in prompt
            return '{"action":"list_traces"}'
        action = {"action": "read_context", "ref": ref, "notes": f"note-{i}"}
        if i in (0, 1, 2):
            action["limit"] = 10_000_000 if i < 2 else actual_end
        elif i == 3:
            action.update(offset=actual_end, limit=10)
        else:
            action.update(offset=actual_end, limit=3)
        return json.dumps(action, indent=i % 2)

    from rsi_efficiency.methods.aflow.proposal import READ_INSTRUCTIONS

    pool = ReceiptedPool(respond)
    s = search_at(tmp_path, pool=pool)
    s.reflection_fits = lambda text, system=None: len(text) <= 4500
    batch = s.round_tasks(1)
    native = parents(s, batch)
    folder = tmp_path / "aflow/0001"
    with pytest.raises(StalledReads):
        propose_graph(s, root, batch.n, native, native, Families(folder.parent, root.id, 0, None), folder)
    rows = [read_json(p) for p in sorted((folder / "reads").glob("*.json"))]
    assert [r["consecutive_no_progress"] for r in rows] == [0, 1, 2, 0, 1, 2, 3]
    assert rows[0]["returned_range"] == rows[1]["returned_range"] == [0, actual_end]
    assert len(pool.calls) == 8 and s.budget.improver_tokens == 8 * 19
