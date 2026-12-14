"""One offline proposal through each registered search adapter."""

import json
import multiprocessing
import os
import re
import signal
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from conftest import write_episodes

from rsi_efficiency.api import ApiPool, ApiSettings, CellGate, Endpoint
from rsi_efficiency.common import ROOT, atomic_json, digest, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.protocol import Cell, SearchLimits, load_protocol
from rsi_efficiency.search import Search


class Measurements:
    def batch(self, rows, config, candidate, work, seed, gate, before_send, capture, window, **kwargs):
        del config, gate, window
        before_send()
        baseline = candidate.method == "H0" or (
            candidate.method == "AFlow" and "GUIDE" not in candidate.definition["prompt"]
        )
        quote = {
            "event": "model",
            "stage": "generation",
            "messages": [{"role": "user", "content": "Respond concisely"}],
            "output": {"content": "Mock output"},
            "total_tokens": 100 if baseline else 50,
            "parameters": {},
        }
        graph_metrics = {}
        if candidate.method == "AFlow":
            quote["messages"] = [{"role": "user", "content": "Respond concisely\n\nAvoid filler."}]
            graph_metrics["aflow_decisions"] = [{
                "changed": True, "forced_final": False, "reviews": 0, "stage": "generation",
                "request": digest([{}, quote["messages"]]), "lines": [3, 4],
                "native_request": digest([{}, [{"role": "user", "content": "Respond concisely"}]]),
                "review_requests": [], "input_history": digest([]),
                "operators": ["native", "hint", "generation"], "signals": [],
            }]
        observations = [
            Observation(
                Trial(
                    row.task_id,
                    seed,
                    1.0,
                    quote["total_tokens"],
                    "Mock output",
                    {
                        "status": "completed",
                        **graph_metrics,
                        "calls": [
                            {
                                "role": "task",
                                "stage": "generation",
                                "total_tokens": quote["total_tokens"],
                                "prompt_tokens": 10,
                                "completion_tokens": quote["total_tokens"] - 10,
                                "finish_reason": "stop",
                            }
                        ],
                    },
                ),
                (quote,) if capture else (),
            )
            for row in rows
        ]
        write_episodes(work, observations)
        return observations


def _offline_inputs(method, monkeypatch):
    if method == "ACE":
        import tiktoken

        monkeypatch.setattr(
            tiktoken, "get_encoding", lambda _: SimpleNamespace(encode=lambda text: text.split())
        )
    if method == "HarnessMM":
        from rsi_efficiency.methods.harnessmm import feedback, routing, training
        from rsi_efficiency.methods.harnessmm import search as hmm

        def public(record, _):
            return {"task_id": record.task_id, "unit_id": record.group_id, "public_prompt": "Current public policy"}

        for module in (feedback, training, hmm):
            monkeypatch.setattr(module, "payload", lambda record: {})
        for module in (routing, feedback):
            monkeypatch.setattr(module, "public_task", public)

    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)


def _interrupt_candidate(method, domain, protocol, settings, address, work, boundary):
    # Independent interpreter with the real optimizer and a process-owned broker registration.
    with pytest.MonkeyPatch.context() as patch:
        _offline_inputs(method, patch)
        pool = ApiPool(settings, protocol, name="before-kill", address=address)
        search = Search(Cell(method, domain), protocol.seeds["S01"], protocol, pool, CellGate(),
                        Measurements(), work, 2)
        search.archive_paths = {}
        search.selection = search.selection[:4]
        observe = search.observe

        def interrupt(candidate, tasks, *args, **kwargs):
            if candidate.id in search.budget.proposals:
                observe(candidate, tasks[:1], *args, **kwargs)
                atomic_json(work / "interruption.json", {"candidate": candidate.id, "task": tasks[0].task_id})
                os.kill(os.getpid(), signal.SIGKILL)
            return observe(candidate, tasks, *args, **kwargs)

        if boundary == "curator":
            improve = search.improve
            def stop_at_curator(prompt, **kwargs):
                if "ACE Curator" in prompt[:500]:
                    os.kill(os.getpid(), signal.SIGKILL)
                return improve(prompt, **kwargs)
            search.improve = stop_at_curator
        else:
            search.observe = interrupt
        search.run()
        raise AssertionError("Optimizer never dispatched an admitted candidate")


@pytest.mark.parametrize(
    "method,domain,reflection_limit,interrupt",
    [
        (method, domain, limit, interrupt)
        for method, domain, limit in [
            ("GEPA-P", "IFB", 9216), ("ACE", "IFB", 9216), ("RRSI", "IFB", 20000),
            ("AFlow", "IFB", 32768), ("HarnessMM", "TAU", 32768),
            ("HarnessMM", "ALF", 32768), ("HarnessMM", "APP", 32768),
        ]
        for interrupt in ([False, True] if domain in {"IFB", "TAU"} else [False])
    ] + [("ACE", "IFB", 9216, "curator")],
)
def test_optimizer_admits_unique_candidate(
    method, domain, reflection_limit, interrupt, tmp_path, monkeypatch, api_broker
):
    protocol = replace(load_protocol(), budget=SearchLimits(1))
    task_ep = Endpoint("0", "https://local.invalid/task/chat/completions", "offline", protocol.task_model, 1)
    opt_ep = Endpoint(
        "OPT", "https://local.invalid/opt/chat/completions", "offline", protocol.improver_model, 1
    )
    spare = replace(opt_ep, slot="OPT_spare", url="https://local.invalid/spare/chat/completions")
    calls = 0
    author_roles = []
    interrupted = False
    drafts = 0
    trace_alias = None

    def shortener(body):
        nonlocal drafts, trace_alias
        if method == "GEPA-P":
            return "```\nUse concise and complete output.\n```"
        if method == "AFlow":
            prompt = body["messages"][-1]["content"]
            if trace_alias is None:
                assert "=== DIAGNOSTIC LOGS ===\n[]" in prompt and "Respond concisely" not in prompt
                rows = json.loads(prompt.split("=== PAIRED PARENT TABLE ===\n")[1].split("\n===")[0])
                assert len(rows) == 10 and all(row["stages"]["task/answer"] == [1, 10, 90, 100] for row in rows)
                trace_alias = rows[0]["id"]
                return json.dumps({"action": "read_trace", "task_id": trace_alias, "from_step": 1})
            if calls == 2:
                assert "[step 1]" in prompt and "Respond concisely" in prompt
            if calls < 5:
                return '{"action":"unknown"}'
            assert "FINAL SUBMISSION ONLY" in prompt
            return (
                "<modification>Short hint</modification><graph>class Workflow:\n"
                "    def __call__(self, stage, op):\n        view = op.native()\n"
                "        return op.generation(op.hint(view, prompt_custom.GUIDE))</graph>"
                "<prompt>GUIDE = 'Avoid filler.'</prompt>"
            )
        content = body["messages"][-1]["content"]
        if method == "ACE":
            author_roles.append("curator" if "curator" in content[:500].lower() else "reflector")
            if "curator" in content[:500].lower():
                return json.dumps(
                    {
                        "reasoning": "Reuse a general formatting rule",
                        "operations": [
                            {
                                "type": "ADD",
                                "section": "STRATEGIES & INSIGHTS",
                                "content": "Use the minimum required words.",
                            },
                        ],
                    }
                )
            return '{"reasoning":"Prefer concise output","bullet_tags":[]}'
        if method == "RRSI":
            system = body["messages"][0]["content"]
            if system.startswith("You are the batch analyst"):
                if trace_alias is None:
                    trace_alias = re.search(r"(task-[0-9a-f]+) [^\n]*trace=yes", content)[1]
                    return json.dumps(
                        {"action": "digest_many", "requests": [{"task_id": trace_alias, "lens": "cost"}]}
                    )
                return json.dumps({"action": "report", "cost_opportunities": [{"mode": "verbose"}]})
            if system.startswith("You are a trajectory digester"):
                assert "Your lens for this assignment: cost" in system
                if "[result]" not in content:
                    return json.dumps({"action": "read_file", "path": f"{trace_alias}.txt", "limit": 1})
                return json.dumps({"action": "return", "digest": {"opportunity": "shorten output"}})
            if system.startswith("You are a strict reviewer"):
                return '{"verdict":"accept","reasons":[]}'
            drafts += 1
            if drafts == 1:
                old = (ROOT / "configs/rrsi/IFB/harness/answer.json").read_text()
                return json.dumps(
                    {
                        "action": "edit_file",
                        "path": "answer.json",
                        "old": old,
                        "new": '{"instruction":"Use the minimum required words."}',
                    }
                )
            return json.dumps(
                {
                    "action": "done",
                    "summary": "Reduce unnecessary text",
                    "edits": [
                        {
                            "id": "edit-1",
                            "component": "prompt",
                            "hypothesis": "Avoid filler",
                            "targets_mode": "verbose response",
                            "predicted_affected": [trace_alias],
                            "targets": ["answer.instruction"],
                            "cost_lever": "output",
                            "quality_risk": "length requirements",
                            "retroactive_check": "strict score and total tokens",
                            "file": "answer.json",
                            "field": "instruction",
                        }
                    ],
                }
            )
        evidence = json.loads(content)["training_evidence"]
        return json.dumps(
            {
                "instruction": json.dumps(
                    {
                        "schema": "hmm-authorship-policy/v2",
                        "maximum_candidates": 2,
                        "maximum_fast_steps": 1,
                        "focus": "minimal_bank",
                        "authoring_detail": "compact",
                        "topology": "chain",
                    }
                ),
                "supporting_task_ids": [row["task"]["task_id"] for row in evidence[:2]],
            }
        )

    def mock(request):
        nonlocal calls, interrupted
        body = json.loads(request.content)
        assert body["max_tokens"] == reflection_limit
        assert body["reasoning_effort"] == "high"
        if method == "GEPA-P" and not interrupted:
            interrupted = True
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(
                    'data: {"choices":[{"delta":{"content":"discard"},"finish_reason":null}],'
                    '"usage":{"total_tokens":9000}}\n\n'
                ),
            )
        calls += 1
        return httpx.Response(
            200,
            json={
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                "choices": [
                    {"message": {"content": shortener(body)}},
                ],
            },
        )

    _offline_inputs(method, monkeypatch)
    broker = api_broker(mock)
    settings = ApiSettings((task_ep,), (opt_ep, spare), 1)
    if interrupt:
        process = multiprocessing.get_context("spawn").Process(
            target=_interrupt_candidate, args=(method, domain, protocol, settings, broker.path, tmp_path, interrupt),
        )
        process.start()
        process.join(120)
        if process.is_alive():
            process.kill()
            process.join()
            pytest.fail("Optimizer did not reach the interruption point")
        assert process.exitcode == -signal.SIGKILL
        previous_calls = calls
    pool = broker.register(settings, protocol)
    search = Search(
        Cell(method, domain),
        protocol.seeds["S01"],
        protocol,
        pool,
        CellGate(),
        Measurements(),
        tmp_path,
        2,
    )
    search.archive_paths = {}
    search.selection = search.selection[:4]
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    search.recovering = interrupt
    best = search.run()
    if interrupt == "curator":
        assert previous_calls == 10
        assert author_roles == ["reflector"] * 10 + ["curator"]
        assert search.rounds == 1
    elif interrupt:
        assert calls == previous_calls
        cut = read_json(tmp_path / "interruption.json")
        rows = [read_json(p) for p in (tmp_path / "measurements").glob("*-evolve-*/batch.json")]
        assert sum(cut["task"] in row["tasks"] for row in rows if row["candidate"] == cut["candidate"]) == 1
        assert search.rounds == 1

    assert search.budget.improver_tokens == calls * 7
    assert len(search.budget.proposals) == 1
    assert search.stop_reason == "unique_proposals"
    if method == "GEPA-P":
        audit = read_json(tmp_path / "reflection/000001.json")
        assert audit["attempts"][0]["confirmed_total_tokens"] == 9000
        assert audit["counted_total_tokens"] == 7
    if method in {"RRSI", "AFlow"}:
        receipts = [read_json(p) for p in (tmp_path / "reflection").glob("*.json")]
        assert len(receipts) == calls
        assert all(r["context_budget"]["usage_prompt_tokens"] == 5 for r in receipts)
        assert all(r["context_budget"]["max_output_tokens"] == reflection_limit for r in receipts)
        if method == "AFlow":
            assert calls == 5 and read_json(tmp_path / "aflow/0001/proposal.json")["reads"] == 4
            assert search.no_improvement == 0
        else:
            assert any(r["scope"].startswith("digester/") for r in receipts)
    assert best.method == method
    if method == "HarnessMM":
        n_train, n_combined = {"ALF": (422, 100), "TAU": (30, 40), "APP": (40, 60)}[domain]
        folder = tmp_path / "harnessmm/0001"
        fit = read_json(folder / "fit.json")
        promotion = read_json(folder / "promotion.json")
        assert fit["tasks"] == len(fit["pairs"]) == n_train
        assert len(promotion["pairs"]) == n_combined and promotion["passed"]
        assert len(read_json(tmp_path / "selection-pairs" / (best.id + ".json"))) == len(search.selection)
