import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from rsi_efficiency.catalog import records
from rsi_efficiency.common import atomic_json, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.evolution import RoundTasks
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.harnessmm.acceptance import EvolvePanel
from rsi_efficiency.methods.harnessmm.controller import Pair, PublicFeatures, fit
from rsi_efficiency.methods.harnessmm.feedback import evidence_rows
from rsi_efficiency.methods.harnessmm.search import Settings, control, policy_arm
from rsi_efficiency.methods.harnessmm.tau_boundary import boundary
from rsi_efficiency.methods.harnessmm.training import Population
from rsi_efficiency.protocol import Cell, load_protocol

pytestmark = pytest.mark.usefixtures("router_inputs")


@pytest.mark.parametrize("lost,passes", [(2, True), (3, False)])
def test_quality_allowance_is_shared_across_folds(lost, passes):
    rows = [
        Pair(str(i), f"group-{i}", PublicFeatures("common", (1.0,)), -float(i < lost), -10) for i in range(12)
    ]
    head, audit = fit(rows, seed=11)
    assert (head is not None) == passes
    if passes:
        assert audit["oof_routed"] == 12
        assert audit["oof_score_delta"] == -2
    assert len(set(audit["group_folds"].values())) > 1


def test_only_mappable_training_aliases_enter_proposal():
    rows = records("TAU", "evolve")
    pop = Population.build(rows, 11)
    batch = RoundTasks.draw(rows, 11, 1, load_protocol().evolve)
    tasks = batch.n

    def measured(arm):
        return Measurement(
            arm,
            [
                Observation(
                    Trial(r.task_id, 101, 1, 200, "", {"model_calls": 1}),
                    (
                        {"event": "model", "stage": "agent_response", "output": {"content": r.task_id}},
                        {
                            "event": "model",
                            "stage": "user_simulator",
                            "output": {"content": "private-scenario"},
                        },
                    ),
                )
                for r in tasks
            ],
        )

    report = evidence_rows(
        tasks,
        measured(H0),
        measured(policy_arm(control("TAU"), author_only=True)),
        measured(policy_arm(control("TAU"))),
        pop,
    )
    encoded = json.dumps(report)
    assert "PERSONA" not in encoded and "private-scenario" not in encoded
    assert all(r.task_id not in encoded and pop.aliases[r.task_id] in encoded for r in tasks)


@pytest.mark.parametrize(
    "domain,read,write",
    [
        ("airline", "get_reservation_details", "update_reservation_baggages"),
        ("retail", "get_order_details", "exchange_delivered_order_items"),
        ("telecom", "get_customer_by_phone", "enable_roaming"),
    ],
)
def test_public_read_write_confirm_and_no_progress(domain, read, write):
    def speech(role, text):
        return {"role": role, "content": text}

    def action(name, ident):
        return [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": ident, "function": {"name": name, "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": ident, "content": "ok"},
        ]

    def classify(history, error=False):
        return boundary(history, lambda name: name == write, error)

    start = [speech("user", "What is my current status?")]
    once = start + action(read, "r1")
    assert classify(once) == "read_success"
    assert classify(once + action(read, "r2")) == "repeated_no_progress"
    assert classify(once + action(write, "w1") + action(write, "w2")) == "write"
    assert classify(once, error=True) == "error"
    assert (
        classify(once + [speech("assistant", "Please confirm the details and price."), speech("user", "Yes")])
        == "confirmation"
    )
    assert classify([speech("user", "Please change the service.")] + action(read, "r3")) == "confirmation"


def test_bound_episode_reuse_and_tampering(tmp_path):
    r = records("APP", "evolve")[0]

    def run(row, config, candidate, path, seed, *_):
        atomic_json(
            path / "result.json",
            asdict(Trial(row.task_id, seed, 1, 23, "ok", {"calls": [{"role": "task", "total_tokens": 23}]})),
        )
        atomic_json(path / "public-trace.json", [])

    search = SimpleNamespace(
        train=[r],
        work=tmp_path,
        config={},
        seeds=load_protocol().seeds["S01"],
        gate=SimpleNamespace(check=lambda: None),
        episodes=SimpleNamespace(one=run),
    )
    panel = EvolvePanel(search, {"model": "bound", "decode": 42, "source": "a"})
    assert panel.episode(H0, r) == panel.episode(H0, r)
    with pytest.raises(PermissionError):
        panel.episode(H0, replace(r, split="test"))
    with pytest.raises(ValueError, match="binding"):
        EvolvePanel(search, {"model": "different", "decode": 42, "source": "a"})
    (path,) = tmp_path.glob("episodes/*/*/native/result.json")
    atomic_json(path, {**read_json(path), "total_tokens": 1})
    with pytest.raises(ValueError, match="binding"):
        panel.episode(H0, r)


def test_train_feedback_proposal_paging_fit_and_frozen_promotion(tmp_path, monkeypatch):
    from rsi_efficiency.methods.harnessmm import search as hmm

    domain = "TAU"
    protocol = load_protocol()
    rows = records(domain, "evolve")
    batch = RoundTasks.draw(rows, 11, 1, protocol.evolve)
    population = Population.build(rows, 11)
    aliases = [population.aliases[r.task_id] for r in batch.n]
    first = control(domain)
    another = json.dumps({**json.loads(first), "maximum_candidates": 3})
    replies = iter(
        [
            {"read_trace": aliases[-1], "offset": 0},
            {"instruction": first, "supporting_task_ids": aliases},
            {"instruction": another, "supporting_task_ids": aliases},
            {"instruction": another, "supporting_task_ids": aliases},
            {"instruction": "", "supporting_task_ids": []},
            {"instruction": "", "supporting_task_ids": []},
            {},
        ]
    )
    seen = set()
    requests = []

    def admit(c):
        if c.id in seen:
            return False
        seen.add(c.id)
        return True

    def improve(msg, **_):
        requests.append(json.loads(msg))
        return json.dumps(next(replies)), 21

    search = SimpleNamespace(
        cell=Cell("HarnessMM", domain),
        work=tmp_path,
        seeds=protocol.seeds["S01"],
        improve_with_usage=improve,
        propose=admit, rounds=0, reflection_fits=lambda *_: True, reflection_window=lambda _: 850_000,
        improver_max_output_tokens=32768, measurement_binding=lambda: "test",
    )

    def measure(candidate, tasks):
        values = []
        for r in tasks:
            trace = (
                {
                    "event": "model",
                    "stage": "agent_response",
                    "output": {"content": "Public reply"},
                    "total_tokens": 50,
                },
            )
            # Both instructions tie on n. The second is too costly relative to the first on n+m.
            cost = 1000
            if candidate != H0 and r not in batch.n:
                cost = 850 if candidate.definition["instruction"] == first else 990
            values.append(
                Observation(Trial(r.task_id, 101, 1, cost, "", {"model_calls": 2, "calls": []}), trace)
            )
        return Measurement(candidate, values)

    history = []
    parent = H0
    statuses = []
    archive = hmm.TrainHistory.restore(search, population)
    for i in range(6):
        search.rounds = i
        folder = tmp_path / f"case-{i}"
        if i == 0:
            bind = hmm.bind
            def cut(path, value):
                if path.name == "frozen-policy.json":
                    raise RuntimeError("after atomic freeze")
                bind(path, value)
            with monkeypatch.context() as patch:
                patch.setattr(hmm, "bind", cut)
                with pytest.raises(RuntimeError, match="atomic freeze"):
                    hmm.run_round(search, measure, population, parent, batch, history, folder, Settings.load(), archive=archive)
            plan = read_json(folder / "fit-plan.json")
            assert plan["group_folds"] == read_json(folder / "fit.json")["group_folds"]
            assert set(plan["tasks"]) == {r.task_id for r in rows} - {r.task_id for r in batch.m}
            committed = read_json(folder / "fit-result.json")
            assert committed["phase"] == "ready_for_promotion" and committed["candidate"]
            assert not (folder / "frozen-policy.json").exists()
            seen.clear()  # Resume from the last committed round budget.
            with monkeypatch.context() as patch:
                patch.setattr(hmm, "fit_router", lambda *_: pytest.fail("repeated a committed fit"))
                patch.setattr(hmm, "_prepare_proposal", lambda *a, **kw: pytest.fail("repeated proposal panel"))
                result = hmm.run_round(search, measure, population, parent, batch, history, folder, Settings.load(), archive=archive)
        else:
            result = hmm.run_round(search, measure, population, parent, batch, history, folder, Settings.load(), archive=archive)
        statuses.append(read_json(folder / "decision.json")["status"])
        if result is not None:
            parent = result
    assert statuses == ["accepted", "promotion_failed", "duplicate", "abstained", "abstained", "format_error"]
    assert len(seen) == 2
    assert requests[1]["page"]["alias"] == aliases[-1] and "Public reply" in requests[1]["page"]["text"]
    assert requests[2]["parent_instruction"] == json.loads(first)
    assert requests[3]["previous_train_decisions"][-1]["train_status"] == "fit_qualified"
    assert len(requests[-1]["previous_train_decisions"]) == 4
    assert all(r.task_id not in json.dumps(requests) for r in batch.m)
    audit = read_json(tmp_path / "case-0/promotion.json")
    assert audit["passed"] and len(audit["pairs"]) == 40
    second = read_json(tmp_path / "case-1/promotion.json")["batches"]["n+m"]
    assert (
        1.03 * second["parent"]["mean_total_tokens"]
        < second["child"]["mean_total_tokens"]
        < second["h0"]["mean_total_tokens"]
    )
    fitted = read_json(tmp_path / "case-0/fit.json")["pairs"]
    assert len(fitted) == 30 and {r["task_id"] for r in fitted}.isdisjoint(r.task_id for r in batch.m)


@pytest.mark.parametrize(
    "cost,loss,reason", [(103, 2, "accepted"), (104, 2, "screen_cost"), (103, 3, "screen_quality")]
)
def test_frozen_policy_must_pass_n_before_expanding(cost, loss, reason, tmp_path, monkeypatch):
    from rsi_efficiency.methods.harnessmm import search as hmm

    tasks = records("TAU", "evolve")[:6]
    batch = RoundTasks(list(tasks[:4]), list(tasks[4:]))
    parent = Candidate("HarnessMM", {"policy": {"instruction": "parent"}})
    child = Candidate("HarnessMM", {"policy": {"instruction": "child"}})
    monkeypatch.setattr(
        hmm, "selection_routes",
        lambda policy, rows: dict.fromkeys((r.task_id for r in rows), policy_arm(policy["instruction"]).id),
    )
    panels = []

    def measure(candidate, rows):
        panels.append(rows)
        is_child = candidate == policy_arm("child")
        tokens = 80 if candidate == H0 else cost if is_child else 100
        return Measurement(candidate, [
            Observation(Trial(r.task_id, 101, float(not (is_child and r in batch.n[:loss])), tokens, None, {}), ())
            for r in rows
        ])

    passed = reason == "accepted"
    assert hmm.promotion(parent, child, batch, measure, tmp_path) is passed
    assert panels == [batch.n] * 3 + ([batch.m] * 3 if passed else [])
    record = read_json(tmp_path / "promotion.json")
    assert record["reason"] == reason
    assert [r["task_id"] for r in record["pairs"]] == [r.task_id for r in (batch.all if passed else batch.n)]
    assert (record["batches"]["m"] is not None) is passed
    assert (record["batches"]["n+m"] is not None) is passed


def test_selection_chooses_lowest_feasible_full_episode_cost(tmp_path):
    from rsi_efficiency.search import Search

    rows = records("APP", "selection")[:4]

    def sample(candidate, quality, cost):
        return Measurement(
            candidate,
            [
                Observation(Trial(r.task_id, 101, q, cost, "", {}), ())
                for r, q in zip(rows, quality, strict=True)
            ],
        )

    search = Search.__new__(Search)
    search.selection = rows
    search.selection_paths = {}
    search.seeds = load_protocol().seeds["S01"]
    search.work = tmp_path
    search.measurements = {H0.id: sample(H0, [1, 1, 1, 1], 1000)}
    search.best = H0

    def observe(c, *_args, **_kwargs):
        return sample(c, c.definition["quality"], c.definition["cost"])

    search.observe = observe
    for cost, q in [(1000, 4), (501, 2), (900, 4), (800, 3), (810, 4), (501, 3)]:
        search.select(Candidate("HarnessMM", {"quality": [1] * q + [0] * (4 - q), "cost": cost}))
    assert search.best.definition == {"quality": [1, 1, 1, 0], "cost": 501}
    assert search.min_quality == 0.5
