"""Formal TRAIN proposal boundary, using published row shapes and synthetic candidate histories."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_prompt_search import Replay, setup
from test_reflection_evidence import ReceiptedPool

from rsi_efficiency import cli, run
from rsi_efficiency.api import ApiSettings, CellStopped, Endpoint
from rsi_efficiency.common import atomic_json, digest, read_json
from rsi_efficiency.evolution import RoundTasks
from rsi_efficiency.methods.candidate import H0
from rsi_efficiency.methods.harnessmm import search as hmm
from rsi_efficiency.methods.harnessmm.history import TrainHistory, release, train_context
from rsi_efficiency.methods.harnessmm.training import Population
from rsi_efficiency.methods.reflection_context import ContextOverflow
from rsi_efficiency.search import Search

pytestmark = pytest.mark.usefixtures("router_inputs")


def history_fixture(s, population, batch, count):
    """Build deterministic TRAIN evidence without storing benchmark outputs."""
    baseline = {"quality": 1, "total_tokens": 100, "calls": 1, "prompt_tokens": 30, "completion_tokens": 70}
    enabled = {**baseline, "total_tokens": 88, "completion_tokens": 58}
    by_task = {
        r.task_id: {
            "task": {"task_id": r.task_id, "public_prompt": "Find the latest message."},
            "h0": baseline, "enabled": enabled, "visible_native_turns": [],
        }
        for r in population.records
    }
    fit = [{"task_id": key, "h0": baseline, "eligible_arm": enabled, "supported": True} for key in by_task]
    pairs = {p["task_id"]: p for p in fit}
    target = next(r.task_id for r in batch.n if r.task_id in pairs and r.task_id in by_task)
    control = by_task[target]
    assert control["h0"] == pairs[target]["h0"]
    alias = population.aliases[target]
    native = {**pairs[target], "alias": alias, "seed": 101}
    sample = {
        **control,
        "task": {**control["task"], "task_id": alias},
        "parent": control["h0"],
        "parent_branch": "protocol_h0",
    }
    current_tasks = {r.task_id for r in batch.n}
    older_task = next(t for t in by_task if t not in current_tasks and t in population.aliases)
    older = {
        **by_task[older_task],
        "task": {**by_task[older_task]["task"], "task_id": population.aliases[older_task]},
        "parent": by_task[older_task]["h0"],
        "parent_branch": "protocol_h0",
    }
    archive = TrainHistory(train_context(s, population))
    history = []
    for i in range(count):
        policy = json.loads(hmm.control("APP"))
        policy.update(
            maximum_candidates=i % 16 + 1,
            maximum_fast_steps=(i // 16) % 8 + 1,
            focus=["minimal_bank", "independent_known_reads", "already_decided_followups"][i // 128],
        )
        instruction = hmm.normalize(json.dumps(policy), "APP")
        folder = s.work / "harnessmm" / f"{i + 1:04d}"
        feedback = {
            "parent": H0.id,
            "train_evidence": [sample, older] if i == 0 else [sample],
            "instruction": instruction,
            "train_status": "fit_no_threshold" if i % 2 else "fit_qualified",
            "train_fit": {"eligible_router": not i % 2},
        }
        if i == 0:
            frozen = {"synthetic_router": True}
            atomic_json(folder / "frozen-policy.json", frozen)
            frozen_id = hmm.Candidate("HarnessMM", {"policy": frozen}).id
            atomic_json(
                folder / "promotion.json",
                {
                    "policy": frozen_id,
                    "pairs": [
                        {"task_id": target, "seed": 101, "routed": False, "candidate": native["h0"]},
                        {
                            "task_id": "expansion_only",
                            "seed": 101,
                            "routed": True,
                            "candidate": {"secret": "EXPANSION_ONLY"},
                        },
                    ],
                },
            )
        row = {**native, "enabled_executed": i != 1, "oof_enabled": True if i == 0 else None}
        atomic_json(folder / "fit.json", {"pairs": [row] if i < 2 else []})
        source_panel = {target: alias}
        if i == 0:
            source_panel[older_task] = population.aliases[older_task]
        record = release(folder, population, source_panel, feedback, train_context(s, population), i + 1)
        atomic_json(folder / "train-history.json", record)
        archive.add(record)
        history.append(feedback)
    return archive, history[-4:], alias, native


def test_old_fit_rows_missing_predictions_and_branch_accounting(tmp_path):
    s = setup("APP", "HarnessMM", tmp_path)
    pop = Population.build(s.train, 11)
    batch = s.round_tasks(1)
    archive, _, key, raw = history_fixture(s, pop, batch, 3)
    first, second, missing = archive.same_task(key)
    assert first["enabled_execution"] == raw["eligible_arm"]
    assert first["oof_prediction"] == {"branch": "enabled", "outcome": raw["eligible_arm"]}
    assert first["frozen_execution"] == {"branch": "protocol_h0", "outcome": raw["h0"]}
    assert second["fit_branch"] == "protocol_h0" and second["h0"] and second["enabled_execution"] is None
    assert missing["fit_branch"] is missing["enabled_execution"] is None
    assert missing["h0"] is not None  # Independently observed in the published panel.
    assert missing["frozen_execution"] is missing["oof_prediction"] is None
    folder = s.work / "harnessmm/0002"
    record = read_json(folder / "train-history.json")
    feedback = {
        "parent": H0.id,
        "train_status": "fit_no_threshold",
        "instruction": record["entry"]["summary"]["instruction"],
        "train_fit": {},
        "train_evidence": [],
    }
    for seed in (101, 102):
        legacy_row = {k: v for k, v in raw.items() if k != "oof_enabled"}
        legacy_row["eligible_arm"] = {k: raw["eligible_arm"][k] for k in ("quality", "total_tokens")}
        atomic_json(folder / "fit.json", {"pairs": [{**legacy_row, "seed": seed, "alias": key}]})
        if seed == 101:
            legacy = release(folder, pop, {}, feedback, train_context(s, pop), 2)["entry"]["fit_rows"][key]
            assert legacy["oof_prediction"] is None and "prompt_tokens" not in legacy["enabled_execution"]
        else:
            with pytest.raises(ValueError, match="execution seed"):
                release(folder, pop, {}, feedback, train_context(s, pop), 2)
    with pytest.raises(ValueError, match="Incompatible TRAIN"):
        archive.add({**record, "context": {**record["context"], "execution_seed": 102}})


@pytest.mark.parametrize("final_page", ["list_candidates", "error"])
def test_299_instruction_blind_replay_and_page_recovery(tmp_path, final_page):
    logs = []
    for choice in ("first-m", "changed-m"):
        work = tmp_path / choice
        pool = ReceiptedPool(lambda *_: None)
        s = setup("APP", "HarnessMM", work, pool=pool, limit=300)
        s.rounds = 299
        batch = RoundTasks.draw(s.train, 11, 300, s.protocol.evolve)
        others = [r for r in s.train if r not in batch.all][: len(batch.m)]
        if choice == "changed-m":
            batch = RoundTasks(batch.n, others + batch.m[len(others) :])
        assert len(batch.n) == 10 and len(batch.m) == 50
        pop = Population.build(s.train, 11)
        archive, recent, key, _ = history_fixture(s, pop, batch, 299)
        first = next(iter(archive.entries))
        historical = archive.entries[first]["panel"][1]["task"]["task_id"]
        current = {pop.aliases[r.task_id] for r in batch.n}
        missing = next(pop.aliases[r.task_id] for r in batch.n if pop.aliases[r.task_id] != key)
        actions = [
            {"action": "list_candidates", "limit": 1700},
            {"action": "list_candidates", "offset": -1},  # Filled with the true last-page offset.
            {"action": "read_candidate", "candidate": first},
            {"action": "read_task", "task_id": key},
            {"action": "read_task", "task_id": missing},
            {"action": "read_candidate", "candidate": "unknown"},
            {"action": "read_trace", "task_id": "unknown"},
            {"action": "read_trace", "task_id": key},
            {"action": "list_candidates", "offset": 64}
            if final_page == "list_candidates"
            else {"action": "read_candidate", "candidate": "another unknown"},
        ]
        resumed = False

        def respond(prompt, i):
            msg = json.loads(prompt)
            if i == 1:
                assert "previous_train_decisions" not in msg and "training_evidence" not in msg
                actions[1]["offset"] = msg["page"]["characters"] - 65
            if i == 2:
                assert msg["page"]["next_offset"] is None
                if not resumed:
                    raise CellStopped("after reading the first catalogue page")
            if i == 0:
                assert msg["previous_candidates"] == 299 and len(msg["training_evidence"]) == 10
                assert [r["round"] for r in msg["previous_train_decisions"]] == [296, 297, 298, 299]
                assert first not in prompt
            else:
                assert "previous_train_decisions" not in msg and "training_evidence" not in msg
                assert msg["notes"] == ""
                aliases = set(msg["citation_aliases"])
                # The older panel is first opened at i=3. Its new alias becomes legal on that page.
                expected = current | ({historical} if i >= 4 else set())
                assert aliases == expected
                assert not any(a in prompt for a in set(pop.aliases.values()) - current - {historical})
            if i in (3, 4, 5, 8):
                assert msg["current_parent"] == H0.id and msg["eligible_stages"]
            if i == 4:
                assert (
                    json.loads(msg["page"]["text"].splitlines()[0])["frozen_execution"]["branch"]
                    == "protocol_h0"
                )
            if i == 5:
                assert json.loads(msg["page"]["text"].splitlines()[0])["enabled_execution"] is None
            if i in (6, 7):
                assert msg["kind"] == "error"
            assert "EXPANSION_ONLY" not in prompt
            if i == len(actions):
                kind = msg["kind"] if "kind" in msg else msg["page"]["kind"]
                assert kind == final_page
                visible = msg["citation_aliases"]
                instruction = json.loads(hmm.control("APP"))
                instruction["author_stages"] = []
                return json.dumps(
                    {
                        "instruction": json.dumps(instruction),
                        "supporting_task_ids": [
                            next(a for a in visible if a != historical),
                            next(a for a in visible if a == historical),
                        ],
                    }
                )
            return json.dumps(actions[i])

        pool.respond = respond
        s.cursor = {
            "parent": {"method": "H0", "definition": {}},
            "history": recent,
            "train_history_sha256": digest(archive.releases),
        }
        s.budget.proposals = set(archive.entries)
        s.validation = True
        s.save_checkpoint(None)
        s.round_tasks = lambda _: batch
        with pytest.raises(CellStopped, match="reading"):
            s.run(validation=True, validation_rounds=300)
        hashes = {
            p.name: read_json(p)["request_sha256"] for p in sorted((work / "reflection").glob("*.json"))
        }
        assert len(pool.calls) == len(hashes) == 2
        resumed = True
        s = setup("APP", "HarnessMM", work, pool=pool, limit=300)
        s.recovering = True
        s.round_tasks = lambda _: batch
        s.run(validation=True, validation_rounds=300)
        assert s.stop_reason == "validation_round" and len(pool.calls) == len(actions) + 1
        assert s.record["improver_confirmed_tokens"] == s.budget.improver_tokens == 19 * len(pool.calls)
        assert hashes == {k: read_json(work / "reflection" / k)["request_sha256"] for k in hashes}
        reused = [read_json(p) for p in (work / "reflection-reuse").glob("*.json")]
        assert {r["request_sha256"] for r in reused} == set(hashes.values())
        assert len(reused) == 2 and all(r["new_dispatches"] == 0 for r in reused)
        folder = work / "harnessmm/0300"
        proposal = read_json(folder / "proposal.json")
        decision = read_json(folder / "decision.json")
        assert decision["train_feedback"]["instruction"] and "train_fit" in decision["train_feedback"]
        requests = [read_json(p)["message"] for p in sorted((folder / "requests").glob("*.json"))]
        assert requests == [json.loads(msgs[-1]["content"]) for msgs in pool.calls]
        assert [r["citation_aliases"] for r in proposal["pages_read"]] == [
            msg["citation_aliases"] for msg in requests[1:]
        ]
        receipts = [read_json(p) for p in sorted((work / "reflection").glob("*.json"))]
        parameters = {
            "temperature": 1.0,
            "top_p": 1,
            "max_tokens": s.improver_max_output_tokens,
            "seed": s.seeds.search,
            "response_format": {"type": "json_object"},
        }
        for receipt, messages in zip(receipts, pool.calls, strict=True):
            assert receipt["request_sha256"] == digest(
                [messages, parameters, s.protocol.improver_efforts["HarnessMM"]]
            )
            estimate = s.reflection_estimate(messages, s.improver_max_output_tokens, 1)
            assert receipt["context_budget"]["budget_total"] == estimate.budget_total and estimate.fits
        logs.append((pool.calls, proposal, read_json(folder / "evidence.json"), [r.task_id for r in batch.m]))
        budgets = [
            read_json(p)["context_budget"]["budget_total"]
            for p in sorted((work / "reflection").glob("*.json"))
        ]
        print("HarnessMM synthetic 299", choice, "maxima", budgets[0], max(budgets))
    assert logs[0][:3] == logs[1][:3]
    assert set(logs[0][3]) != set(logs[1][3])


@pytest.mark.parametrize(
    "extras", [{"unrecognized": 1}, {"round": 926, "notes": "different", "offset": 10}, None]
)
def test_invalid_query_dispatch_count(tmp_path, extras):
    correct = extras is None
    missing = {"action": "read_candidate", "candidate": "missing"}

    def respond(prompt, i):
        msg = json.loads(prompt)
        if i == 0:
            return json.dumps(missing)
        if i == 1:
            assert msg["kind"] == "error"
            return json.dumps(
                {"action": "read_candidate", "candidate": first} if correct else {**missing, **extras}
            )
        if correct:
            assert msg["page"]["kind"] == "read_candidate"
        return '{"instruction":"","supporting_task_ids":[]}'

    pool = ReceiptedPool(respond)
    s = setup("APP", "HarnessMM", tmp_path, pool=pool, limit=300)
    pop = Population.build(s.train, 11)
    archive, recent, _, _ = history_fixture(s, pop, s.round_tasks(1), 2)
    first = next(iter(archive.entries))
    s.rounds = 2
    s.cursor = {
        "parent": {"method": "H0", "definition": {}},
        "history": recent,
        "train_history_sha256": digest(archive.releases),
    }
    s.run(validation=True, validation_rounds=3)
    round_dir = tmp_path / "harnessmm/0003"
    decision = read_json(round_dir / "decision.json")
    expected = 3 if correct else 2
    assert len(pool.calls) == len(list((round_dir / "requests").glob("*.json"))) == expected
    assert s.record["improver_confirmed_tokens"] == 19 * expected
    if correct:
        assert decision["status"] == "abstained"
    else:
        assert decision["status"] == "format_error"
        assert "Repeated TRAIN page" in decision["train_feedback"]["format_error"]


@pytest.mark.parametrize("mode", ["repeated-negative", "resumed", "corrected"])
def test_catalogue_range_error_dispatches(tmp_path, mode):
    correct_offset = mode == "corrected"
    offsets = [-1, 0, 1] if correct_offset else list(range(-1, -11, -1))

    def respond(prompt, i):
        if i < len(offsets):
            return json.dumps({"action": "list_candidates", "offset": offsets[i], "limit": 1})
        return '{"instruction":"","supporting_task_ids":[]}'

    pool = ReceiptedPool(respond)
    s = setup("APP", "HarnessMM", tmp_path, pool=pool)
    if mode == "resumed":
        improve = s.improve_with_usage

        def interrupt_after_receipt(*args, **kwargs):
            result = improve(*args, **kwargs)
            if len(pool.calls) == 2:
                raise CellStopped("after error page receipt")
            return result

        s.improve_with_usage = interrupt_after_receipt
        with pytest.raises(CellStopped, match="after error page receipt"):
            s.run(validation=True, validation_rounds=1)
        hashes = {read_json(p)["request_sha256"] for p in (tmp_path / "reflection").glob("*.json")}
        assert len(hashes) == len(pool.calls) == 2
        s = setup("APP", "HarnessMM", tmp_path, pool=pool)
        s.recovering = True
    s.run(validation=True, validation_rounds=1)
    if mode == "resumed":
        reused = [read_json(p) for p in (tmp_path / "reflection-reuse").glob("*.json")]
        assert {r["request_sha256"] for r in reused} == hashes
        assert len(reused) == 2 and all(r["new_dispatches"] == 0 for r in reused)
    messages = [json.loads(call[-1]["content"]) for call in pool.calls]
    errors = [msg["error"] for msg in messages if msg.get("kind") == "error"]
    assert errors == ["Invalid character range"]
    assert [msg["page"]["offset"] for msg in messages if "page" in msg] == ([0, 1] if correct_offset else [])
    expected = 4 if correct_offset else 2  # Initial request plus the pages actually dispatched.
    assert len(pool.calls) == len(list((tmp_path / "harnessmm/0001/requests").glob("*.json"))) == expected
    assert s.record["improver_confirmed_tokens"] == 19 * expected
    decision = read_json(tmp_path / "harnessmm/0001/decision.json")
    assert decision["status"] == ("abstained" if correct_offset else "format_error")
    if not correct_offset:
        assert "Repeated TRAIN page" in decision["train_feedback"]["format_error"]


@pytest.mark.parametrize("window", [35_900, 32_768])
def test_small_window_and_zero_dispatch(window, tmp_path):
    replies = []

    def respond(prompt, i):
        msg = json.loads(prompt)
        if i == 0:
            key = msg["training_evidence"][0]["task"]["task_id"]
            replies.append(key)
            return json.dumps({"read_trace": key, "offset": 0, "notes": "字" * 18000})
        page = msg["page"]
        assert msg["eligible_stages"] and msg["objective"] and "training_evidence" not in msg
        assert len(msg["citation_aliases"]) == 10 and replies[0] in msg["citation_aliases"]
        assert 0 < page["end"] - page["offset"] < 16000
        if i == 1:
            replies.append(page["end"])
            return json.dumps({"read_trace": replies[0], "offset": page["next_offset"]})
        assert page["offset"] == replies[1]
        return '{"instruction":"","supporting_task_ids":[]}'

    pool = ReceiptedPool(respond, limit=window)
    s = setup("APP", "HarnessMM", tmp_path, pool=pool)
    measure = s.evolve

    def long(c, rows):
        m = measure(c, rows)
        for i, obs in enumerate(m.observations):
            m.observations[i] = replace(
                obs, trace=(*obs.trace, {"event": "appworld_execution", "observation": "界笑" * 16000})
            )
        return m

    s.evolve = long
    if window == 32768:
        with pytest.raises(ContextOverflow):
            s.run(validation=True)
        assert (
            not pool.calls and s.stop_reason == "context_budget_error" and s.rounds == s.no_improvement == 0
        )
        assert read_json(next((tmp_path / "context-errors").glob("*.json")))["new_dispatches"] == 0
    else:
        s.run(validation=True)
        assert len(pool.calls) == 3 and len(set(replies)) == 2
        print(
            "HarnessMM reduced page",
            replies[1],
            "max",
            max(
                read_json(p)["context_budget"]["budget_total"]
                for p in (tmp_path / "reflection").glob("*.json")
            ),
        )


def test_cli_validation_registers_only_original_slots(tmp_path, monkeypatch):
    roles = {"0", "4", "5", "6", "OPT"}

    def settings(*args, **kwargs):
        assert kwargs["task_slots"] == "0,4,5,6" and kwargs["reflection_slots"] == "OPT"
        eps = [
            Endpoint(k, "http://localhost", "unused", "qwen3.8-27b" if k.isdigit() else "gpt-6.1-sol", 1)
            for k in ("0", "4", "5", "6", "OPT", "OPT_spare")
        ]
        return ApiSettings(tuple(eps[:4]), (eps[4],), 1, (eps[-1],), {"OPT": 849990})

    pool = ReceiptedPool(lambda *_: '{"instruction":"","supporting_task_ids":[]}', limit=849990)
    pool.close = lambda: None

    def register(settings, *args, **kwargs):
        assert not settings.standby and {e.slot for e in settings.tasks + settings.reflections} == roles
        return pool

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "check_data", Mock())
    monkeypatch.setattr(ApiSettings, "load", settings)
    monkeypatch.setattr(run, "source_tree", lambda: {"sha256": "offline", "commit": "offline"})
    monkeypatch.setattr(run, "ApiPool", register)
    monkeypatch.setattr(run, "Episodes", lambda *_: Replay())
    monkeypatch.setattr(Search, "archive_paths", property(lambda _: {}))
    assert (
        cli.main(
            [
                "run",
                "--method",
                "HarnessMM",
                "--benchmark",
                "TAU",
                "--group",
                "S01",
                "--id",
                "validation",
                "--validate-proposal",
                "--validation-rounds",
                "1",
                "--task-slots",
                "0,4,5,6",
                "--reflection-slots",
                "OPT",
            ]
        )
        == 0
    )
    root = tmp_path / "runs/validation"
    cell = root / "S01/HarnessMM/TAU"
    profiles = read_json(root / "run.json")["api"]["profiles"]
    assert set(profiles) == roles and profiles["OPT"]["context_window"] == 849990
    assert read_json(cell / "search/shortlist.json")["validation"] and not (cell / "test").exists()


def test_legacy_published_fit_uses_only_aligned_existing_receipts(tmp_path):
    from rsi_efficiency.methods.harnessmm.history import archived_accounting

    s = setup("APP", "HarnessMM", tmp_path)
    row = s.train[0]
    c = hmm.policy_arm(hmm.control("APP"))
    obs = s.evolve(c, [row]).observations[0]
    expected = {"quality": obs.trial.quality, "total_tokens": obs.trial.total_tokens}
    assert archived_accounting(s, c.id, row.task_id, expected) == {
        **expected,
        "calls": 1,
        "prompt_tokens": 30,
        "completion_tokens": 58,
    }
    assert archived_accounting(s, c.id, "unmeasured", None) is None
    assert len(s.episodes.batches) == 1
    with pytest.raises(ValueError, match="published TRAIN outcome"):
        archived_accounting(s, c.id, row.task_id, {**expected, "total_tokens": 0})


@pytest.mark.parametrize("domain,confirm", [("ALF", False), ("TAU", False), ("TAU", True)])
def test_consecutive_flat_abstentions_review_an_unfitted_experiment(domain, confirm, tmp_path, monkeypatch):
    panels = []
    reviews = []
    original = hmm.panel_feedback

    def measured_panel(tasks, arms, population):
        rows = original(tasks, arms, population)
        # Model the contrasts observed in S01. Only public proposal-arm evidence is changed.
        for i, r in enumerate(rows):
            active = r["enabled"]
            r["task"]["supported"] = True
            active["author_by_stage"] = {("initial_plan" if domain == "ALF" else "tool_receipt"): 1}
            other = "feedback_repair" if domain == "ALF" else "user_turn"
            active["native_by_stage"] = {other: 1} if domain == "TAU" else {}
            if domain == "ALF" and i == 0:
                active["author_by_stage"][other] = 1
            active["total_tokens"] = r["h0"]["total_tokens"] + (300 if i else -20)
            r["eligible_policy_delta"] = {
                "quality": 0,
                "tokens": active["total_tokens"] - r["h0"]["total_tokens"],
            }
        return rows

    monkeypatch.setattr(hmm, "panel_feedback", measured_panel)
    abstain = '{"instruction":"","supporting_task_ids":[]}'

    def respond(prompt, _):
        msg = json.loads(prompt)
        if msg.get("kind") != "review_abstention":
            panels.append(msg)
            return abstain
        reviews.append(msg)
        assert "training_evidence" not in msg and msg["initial_reply"] == json.loads(abstain)
        experiments = msg["unfitted_experiments"]
        assert experiments[0]["instruction"] == hmm.control(domain)
        experiment = next(
            e
            for e in experiments
            if json.loads(e["instruction"])["author_stages"]
            == (["feedback_repair"] if domain == "ALF" else ["user_turn"])
        )
        refs = [r["task_id"] for r in experiment["fixed_control_examples"]]
        assert len(set(refs)) == 2 and set(refs) <= set(msg["citation_aliases"])
        if not resumed:
            raise CellStopped("review before commitment")
        if confirm:
            return abstain
        return json.dumps({"instruction": experiment["instruction"], "supporting_task_ids": refs})

    pool = ReceiptedPool(respond)
    search = setup(domain, "HarnessMM", tmp_path, pool=pool)
    resumed = False
    with pytest.raises(CellStopped, match="before commitment"):
        search.run(validation=True, validation_rounds=2)
    assert search.rounds == 1 and len(pool.calls) == 2 and not list(tmp_path.rglob("fit-plan.json"))
    resumed = True
    search = setup(domain, "HarnessMM", tmp_path, pool=pool)
    search.recovering = True
    search.run(validation=True, validation_rounds=2)
    assert reviews[0] == reviews[1] and len(reviews) == len(panels) == 2
    assert len(pool.calls) == 3 and search.record["improver_confirmed_tokens"] == 57
    folder = tmp_path / "harnessmm/0002"
    assert read_json(folder / "proposal.json")["pages_read"][0]["kind"] == "review_abstention"
    if confirm:
        assert read_json(folder / "decision.json")["status"] == "abstained" and not search.budget.proposals
        assert not (folder / "fit.json").exists()
    else:
        plan = read_json(folder / "fit-plan.json")
        assert len(search.budget.proposals) == 1 and (folder / "fit-result.json").is_file()
        assert set(plan["tasks"]).isdisjoint(plan["m"]) and set(plan["n"]) <= set(plan["tasks"])
