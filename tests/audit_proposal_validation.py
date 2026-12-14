"""Read-only reconciliation of a real single-round ACE/HarnessMM validation batch."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from math import isclose
from pathlib import Path

from rsi_efficiency.api.receipts import attempt_receipt, reflection_receipt
from rsi_efficiency.catalog import records
from rsi_efficiency.common import ROOT, digest, read_json
from rsi_efficiency.evolution import RoundTasks
from rsi_efficiency.evolve_archive import episode_paths, read_observation
from rsi_efficiency.methods.candidate import H0
from rsi_efficiency.methods.harnessmm.search import control, policy_arm
from rsi_efficiency.methods.reflection_context import compact, estimate, messages_for
from rsi_efficiency.protocol import load_protocol


def totals(calls):
    counts = {"calls": len(calls), "slots": dict(Counter(c["slot"] for c in calls))}
    counts["status"] = dict(Counter(c.get("status", "settled") for c in calls))
    counts["failures_by_code"] = dict(
        Counter(str(c.get("code") or c.get("kind") or "unknown") for c in calls if c.get("status") == "failed")
    )
    counts["calls_without_total_usage"] = sum(c.get("total_tokens") is None for c in calls)
    counts["confirmed_usage"] = {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        available = [c[k] for c in calls if c.get(k) is not None]
        counts["confirmed_usage"][k] = sum(available)
        counts[k] = sum(available) if len(available) == len(calls) else None
    return counts


def passes_gate(comparison, score_reference, score_allowance, parent_token_limit_percent):
    child_tokens = sum(p["child"]["total_tokens"] for p in comparison["pairs"])
    parent_tokens = sum(p["parent"]["total_tokens"] for p in comparison["pairs"])
    if parent_token_limit_percent is None:  # Historical batches required a strict decrease.
        within_limit = child_tokens < parent_tokens
    else:
        within_limit = 100 * child_tokens <= parent_token_limit_percent * parent_tokens
    return (
        within_limit
        and comparison["child"]["total_quality"] + score_allowance + 1e-12
        >= comparison[score_reference]["total_quality"]
    )


def audit(root):
    protocol, plan = load_protocol(), read_json(root / "run.json")
    (cell,) = plan["cells"]
    assert plan["validation"] and plan["validation_rounds"] == 1
    method, domain = cell["method"], cell["benchmark"]
    folder = root / plan["group"] / method / domain
    work = folder / "search"
    assert read_json(folder / "summary.json")["status"] == "completed"
    assert not any((folder / p).exists() for p in ("selected.json", "test", "search/deployment.json"))
    assert not list(work.glob("measurements/*-selection-*"))
    assert read_json(work / "shortlist.json")["validation"]
    status = read_json(work / "search.json")
    assert status["completed_rounds"] == 1 and status["stop_reason"] == "validation_round"
    batch = RoundTasks.draw(records(domain, "evolve"), plan["seeds"]["search"], 1, protocol.evolve)
    sample = read_json(work / "samples/0001.json")
    assert sample["n"] == [r.task_id for r in batch.n] and sample["m"] == [r.task_id for r in batch.m]
    api = plan["api"]
    assert set(api["profiles"]) == set(api["task_slots"] + api["reflection_slots"])
    assert api["task_slots"] and api["reflection_slots"]
    windows = [api["profiles"][slot]["context_window"] for slot in api["reflection_slots"]]
    window = min([plan["reflection_context"]["protocol_window"], *(limit for limit in windows if limit)])
    reserve = plan["reflection_context"]["output_reserve"][method]
    parameters = {"temperature": 1.0, "top_p": 1, "max_tokens": reserve, "seed": plan["seeds"]["search"],
                  "response_format": {"type": "json_object"}}
    expected = {}
    request_dir = work / method.lower() / "0001"
    for p in request_dir.glob("**/requests/*.json"):
        saved = read_json(p)
        messages = messages_for(compact(saved["message"]), saved.get("system"))
        signature = digest([messages, parameters, protocol.improver_efforts[method]])
        expected.setdefault(signature, []).append(estimate(messages, window, reserve).record())

    physical = defaultdict(list)
    reflection_roles = defaultdict(list)
    seen = set()

    def add(call, slots):
        assert call["slot"] in slots and call["dispatch_id"] not in seen
        seen.add(call["dispatch_id"])
        physical[call["role"]].append(call)

    budgets, reflection_sends = [], []
    for p in sorted((work / "reflection").glob("*.json")):
        receipt = reflection_receipt(p)
        attempts = [c for a in receipt["attempts"] for c in a["calls"]]
        for call in attempts:
            add(call, api["reflection_slots"])
            reflection_roles[receipt["scope"].split("/")[-1]].append(call)
        reflection_sends.append(len(attempts))
        budget = receipt["context_budget"]
        local = expected[receipt["request_sha256"]].pop()
        assert all(budget[k] == v for k, v in local.items())
        assert budget["fits"] and budget["budget_total"] <= budget["context_window"]
        assert budget["max_output_tokens"] == protocol.improver_max_output_tokens[method]
        budgets.append(
            {
                "request": p.stem,
                "scope": receipt["scope"],
                "request_sha256": receipt["request_sha256"],
                **budget,
                "completion_tokens": next(
                    (c.get("completion_tokens") for c in reversed(attempts) if c["status"] == "completed"),
                    None,
                ),
            }
        )
    assert not any(expected.values())

    task_attempts = Counter()
    for p in sorted(work.glob("measurements/*/*/**/api.json")):
        attempt = attempt_receipt(p)
        calls = attempt["calls"]
        if calls:
            task_attempts["native_first" if int(p.parent.name) == 1 else "native_redispatch"] += 1
        for c in calls:
            add(c, api["task_slots"])
            task_attempts[
                "model_calls_in_first_attempt" if int(p.parent.name) == 1 else "model_calls_in_redispatch"
            ] += 1
    settled = defaultdict(list)
    episode_status = Counter()
    measured = {}
    episodes = list(work.glob("measurements/*/*/result.json"))
    for p in episodes:
        r = read_json(p)
        candidate = read_json(p.parent.parent / "batch.json")["candidate"]
        key = candidate, r["task_id"]
        assert key not in measured
        measured[key] = {k: r[k] for k in ("quality", "total_tokens")}
        episode_status[r["metrics"].get("status", "unspecified")] += 1
        assert r["seed"] == plan["seeds"]["test"]
        assert sum(c["total_tokens"] for c in r["metrics"]["calls"]) == r["total_tokens"]
        for c in r["metrics"]["calls"]:
            settled[c["role"]].append(c)
    assert (
        sum(c["total_tokens"] for calls in settled.values() for c in calls)
        == status["evaluation_total_tokens"]
    )
    assert (
        sum(c["total_tokens"] or 0 for role, rows in physical.items() if role != "improver" for c in rows)
        == status["evaluation_confirmed_tokens"]
    )
    assert sum(c["total_tokens"] or 0 for c in physical["improver"]) == status["improver_confirmed_tokens"]
    baseline = {}
    archive_rows = work / "evolve-h0-rows.json"
    consumed = read_json(archive_rows) if archive_rows.is_file() else {}
    tasks = records(domain, "evolve")
    paths = episode_paths(ROOT / read_json(work / "evolve-h0.json")["source"] / "evolve", tasks)
    for task in tasks:
        if task.task_id in consumed:
            obs = read_observation(paths[task.task_id], task, plan["seeds"]["test"])
            assert digest([asdict(obs.trial), obs.trace]) == consumed[task.task_id]
            baseline[task.task_id] = {"quality": obs.trial.quality, "total_tokens": obs.trial.total_tokens}
    assert baseline.keys() == consumed.keys()
    for (candidate, task_id), row in measured.items():
        if candidate == H0.id:
            assert task_id not in baseline
            baseline[task_id] = row
    result = {
        "id": root.name,
        "cell": cell,
        "seeds": plan["seeds"],
        "source": plan["source"],
        "completed_rounds": status["completed_rounds"],
        "unique_proposals": status["unique_proposals"],
        "shortlisted": status["nominated_candidates"],
        "settled_new_episodes": len(episodes),
        "episode_status": dict(episode_status),
        "number_of_reused_h0_tasks": len(consumed),
        "reflection_logical": len(budgets),
        "reflection_first_dispatch": sum(n > 0 for n in reflection_sends),
        "reflection_redispatch": sum(max(0, n - 1) for n in reflection_sends),
        "reflection_receipts_reused": len(list((work / "reflection-reuse").glob("*.json"))),
        "task_attempts": dict(task_attempts),
        "physical": {r: totals(cs) for r, cs in physical.items()},
        "settled_episode_calls": {r: totals(cs) for r, cs in settled.items()},
        "reflection_roles": {r: totals(cs) for r, cs in reflection_roles.items()},
        "largest_local_request": max(budgets, key=lambda b: b["budget_total"]),
        "largest_local_by_role": {
            role: max((b for b in budgets if b["scope"].split("/")[-1] == role), key=lambda b: b["budget_total"])
            for role in reflection_roles
        },
        "largest_provider_prompt": max(
            (b["usage_prompt_tokens"] for b in budgets if b["usage_prompt_tokens"] is not None), default=None
        ),
    }
    outcome = work / ("ace/0001/update.json" if method == "ACE" else "harnessmm/0001/decision.json")
    record = read_json(outcome)
    result["round_outcome"] = record["result"] if method == "ACE" else record["status"]
    if method == "ACE":
        result["reports"] = len(record["reflection_evidence"])
        result["operations"] = record["operation_count"]
        rows = record["reflection_evidence"]
        result["parent_n"] = {
            "rows": len(rows),
            "score": sum(r["quality"] for r in rows),
            "whole_episode_tokens": sum(r["tokens"] for r in rows),
        }
    else:
        feedback = record["train_feedback"]
        rows = feedback["train_evidence"]
        for row in rows:
            task = record["aliases"][row["task"]["task_id"]]
            for arm in ("h0", "parent", "authorship_only", "enabled"):
                raw = baseline[task] if arm in ("h0", "parent") else measured[
                    policy_arm(control(domain), author_only=arm == "authorship_only").id, task
                ]
                assert all(row[arm][k] == v for k, v in raw.items())
        result["fixed_controls_n"] = {
            arm: {
                "rows": len(rows),
                "score": sum(r[arm]["quality"] for r in rows),
                "whole_episode_tokens": sum(r[arm]["total_tokens"] for r in rows),
                **{
                    k: sum(r[arm][k] for r in rows)
                    for k in ("calls", "prompt_tokens", "completion_tokens", "author_calls", "empty_banks",
                              "nonempty_banks", "substitutions", "certificates")
                    if all(r[arm].get(k) is not None for r in rows)
                },
            }
            for arm in ("h0", "authorship_only", "enabled", "parent")
        }
        result["train_fit"] = feedback.get("train_fit")
    decision = work / ("decisions/0001.json" if method == "ACE" else "harnessmm/0001/promotion.json")
    if decision.is_file():
        data = read_json(decision)
        result["paired_decision"] = data.get("reason", data.get("passed"))
        data = data.get("batches", data)
        for label, expected_tasks in (("n", batch.n), ("m", batch.m), ("n+m", batch.all)):
            comparison = data[label]
            if comparison is None:
                continue
            pairs = comparison["pairs"]
            assert [p["task_id"] for p in pairs] == [t.task_id for t in expected_tasks]
            for pair in pairs:
                task = pair["task_id"]
                assert pair["seed"] == plan["seeds"]["test"]
                assert pair["h0"] == pair["parent"] == baseline[task]
                if method == "ACE":
                    assert pair["child"] == measured[record["trial"], task]
            for arm in ("h0", "parent", "child"):
                assert isclose(sum(p[arm]["quality"] for p in pairs), comparison[arm]["total_quality"])
                assert isclose(sum(p[arm]["total_tokens"] for p in pairs) / len(pairs),
                               comparison[arm]["mean_total_tokens"])
        gates = plan.get("evolve_gates", {})
        token_limit = gates.get("parent_token_limit_percent")
        if gates or method == "ACE":
            assert (data["m"] is not None) == passes_gate(
                data["n"], "parent", gates.get("score_allowance", 0), token_limit
            )
        combined = data["n+m"]
        if combined:
            assert combined["pairs"] == data["n"]["pairs"] + data["m"]["pairs"]
            assert (result["shortlisted"] == 1) == passes_gate(
                combined, "h0", gates.get("score_allowance", 2), token_limit
            )
        else:
            assert result["shortlisted"] == 0
        result["paired"] = {
            k: {arm: data[k][arm] for arm in ("h0", "parent", "child")} if data[k] else None
            for k in ("n", "m", "n+m")
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    print(json.dumps([audit(ROOT / p) for p in parser.parse_args().runs], indent=2, ensure_ascii=False))
