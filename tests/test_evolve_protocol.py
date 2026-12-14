from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import pytest

from rsi_efficiency.api import CellGate
from rsi_efficiency.common import atomic_json, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.episodes import EpisodeError
from rsi_efficiency.evolution import Comparison
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.protocol import Cell, load_protocol
from rsi_efficiency.search import Search


def make_search(cell: Cell, group: str, work: Path) -> Search:
    protocol = load_protocol()
    return Search(cell, protocol.seeds[group], protocol, Mock(), CellGate(), Mock(), work, 1)


@pytest.mark.parametrize("group", ["S01", "S02"])
def test_all_search_cells_share_only_the_round_sample(group, tmp_path):
    protocol = load_protocol()
    sizes = {"IFB": 70, "ALF": 90, "HQA": 90, "TAU": 30, "APP": 50}
    per_domain = {}
    for cell in (c for c in protocol.cells() if not c.static):
        search = make_search(cell, group, tmp_path / cell.method / cell.benchmark)
        for number in (1, 2, 8):
            # Optimizer choices between draws cannot shift the draws of the other methods.
            search.rng.random()
            batch = search.round_tasks(number)
            ids = tuple(r.task_id for r in batch.all)
            assert (len(batch.n), len(batch.m)) == (10, sizes[cell.benchmark])
            assert len(set(ids)) == len(ids)
            assert ids == per_domain.setdefault((cell.benchmark, number), ids)
        assert per_domain[cell.benchmark, 1] != per_domain[cell.benchmark, 2]
    first = make_search(Cell("ACE", "APP"), group, tmp_path / "app").round_tasks(1)
    assert {r.group_id for r in first.n} & {r.group_id for r in first.m}


@pytest.mark.parametrize(
    "scores,cost,screened,qualified",
    [
        ([0, 0, 1, 1], 103, True, True),
        ([0, 0, 0.99, 1], 100, True, False),
        ([0, 0, 0, 1], 103, True, False),
        ([0, 0, 0, 0.99], 1, False, False),
        ([1, 1, 1, 1], 104, False, False),
    ],
)
def test_evolve_score_and_cost_use_different_paired_references(scores, cost, screened, qualified):
    def arm(scores, cost):
        return Measurement(
            H0, [Observation(Trial(str(i), 101, q, cost, None, {}), ()) for i, q in enumerate(scores)]
        )

    h0 = arm([1, 1, 1, 1], 50)
    parent = arm([1, 1, 1, 0], 100)
    comparison = Comparison(h0, parent, arm(scores, cost))
    assert comparison.screen_passed is screened
    assert comparison.qualified is qualified


@pytest.mark.parametrize("extra_token,reason", [(0, "accepted"), (1, "combined_cost")])
def test_evolve_pools_the_full_batch_at_the_exact_token_cap(extra_token, reason, tmp_path):
    search = make_search(Cell("GEPA-P", "APP"), "S01", tmp_path)
    batch = search.round_tasks(1)
    parent = Candidate("GEPA-P", {"instruction": "parent"})
    child = Candidate("GEPA-P", {"instruction": "child"})

    def measure(candidate, tasks):
        rows = []
        for i, task in enumerate(tasks):
            quality = 1
            if candidate == H0:
                tokens = 1000
            elif tasks == batch.n:
                tokens = 2000
                quality = float(candidate == parent or i >= 2)
            elif candidate == parent:
                tokens = 1602
            else:
                tokens = 1662 + (3 + extra_token if i == 0 else 0)
            rows.append(Observation(Trial(task.task_id, 101, quality, tokens, None, {}), ()))
        return Measurement(candidate, rows)

    search.evolve = measure
    decision = search.evaluate(parent, child, batch)
    assert decision.reason == reason
    assert decision.m is not None and not decision.m.qualified
    assert decision.combined.parent.total_tokens == 100_100
    assert decision.combined.child.total_tokens == 103_103 + extra_token


def test_freezes_every_nominee_after_six_unsuccessful_rounds(tmp_path, monkeypatch):
    search = make_search(Cell("GEPA-P", "IFB"), "S01", tmp_path)
    candidates = [Candidate("GEPA-P", {"instruction": str(i)}) for i in range(5)]

    def optimize(s):
        while True:
            s.check_round()
            improved = s.rounds < len(candidates)
            if improved:
                c = candidates[s.rounds]
                assert s.propose(c)
                s.nominate(c)
            s.finish_round(improved)

    def observe(candidate, rows, label, *, capture):
        assert label == "selection" and not capture
        assert read_json(search.work / "shortlist.json")["candidates"] == [c.id for c in candidates]
        i = candidates.index(candidate) if candidate != H0 else -1
        losses = [0, 1, 2, 3, 0][i] if i >= 0 else 0
        cost = [98, 95, 90, 80, 100][i] if i >= 0 else 100
        return Measurement(
            candidate,
            [
                Observation(Trial(r.task_id, 101, float(n >= losses), cost, None, {}), ())
                for n, r in enumerate(rows)
            ],
        )

    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: optimize)
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    monkeypatch.setattr(search, "observe", observe)
    assert search.run() == candidates[2]
    assert len(search.measurements) == 6
    assert search.stop_reason == "no_improvement"
    assert (search.rounds, search.no_improvement) == (11, 6)


@pytest.mark.parametrize(
    "scores_and_costs,winner,fallback",
    [
        ([(1, 130), (0, 120), (-3, 30)], 1, True),
        ([(0, 130), (2, 120), (1, 120), (-3, 30)], 1, True),
        ([(-3, 50), (-4, 20), (-3, 45)], 2, True),
        ([(-1, 130), (-2, 110), (-3, 40)], 0, True),
        ([(-2, 90), (1, 130), (-3, 40)], 0, False),
    ],
)
def test_test_nomination_uses_fallback_ranking_only_without_a_qualified_candidate(
    scores_and_costs, winner, fallback, tmp_path, monkeypatch
):
    search = make_search(Cell("GEPA-P", "IFB"), "S01", tmp_path)
    candidates = [Candidate("GEPA-P", {"instruction": str(i)}) for i in range(len(scores_and_costs))]
    for candidate in candidates:
        search.nominate(candidate)

    def observe(candidate, rows, label, *, capture):
        points = len(rows) - 2
        delta, cost = (0, 100) if candidate == H0 else scores_and_costs[candidates.index(candidate)]
        return Measurement(candidate, [
            Observation(Trial(r.task_id, 101, int(i < points + delta), cost, None, {}), ())
            for i, r in enumerate(rows)
        ])

    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    monkeypatch.setattr(search, "observe", observe)
    selected = search._deploy()
    decision = read_json(tmp_path / "deployment.json")
    assert selected == candidates[winner]
    assert decision["selected"] == selected.id
    assert decision["selection_winner"] == (H0.id if fallback else selected.id)
    assert decision["fallback_h0"] is fallback
    assert not decision["reuse_h0_test"]
    assert len(decision["measurements"]) == len(candidates) + 1


def test_interrupted_round_cannot_advance_patience_or_trigger_deployment(tmp_path, monkeypatch):
    search = make_search(Cell("RRSI", "IFB"), "S01", tmp_path)

    def interrupted(s):
        s.finish_round(False)
        s.check_round()
        raise EpisodeError("environment unavailable")

    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: interrupted)
    with pytest.raises(EpisodeError, match="environment unavailable"):
        search.run()
    record = read_json(tmp_path / "search.json")
    assert (record["completed_rounds"], record["consecutive_no_improvement"], record["incomplete_round"]) == (
        1,
        1,
        2,
    )
    assert record["interrupted_phase"] == "evolve" and record["best_candidate"] is None
    assert not (tmp_path / "deployment.json").exists()


@pytest.mark.parametrize("reason,proposals,patience,validation,allowed", [
    ("unique_proposals", 70, 0, False, True),
    ("no_improvement", 1, 6, False, True),
    ("unique_proposals", 69, 0, False, False),
    ("unique_proposals", 71, 0, False, False),
    ("no_improvement", 1, 5, False, False),
    ("validation_round", 1, 0, False, False),
    ("method_complete", 1, 0, False, False),
    ("unique_proposals", 70, 0, True, False),
])
def test_formal_selection_restore_requires_protocol_stop(
    tmp_path, monkeypatch, reason, proposals, patience, validation, allowed,
):
    search = make_search(Cell("GEPA-P", "IFB"), "S01", tmp_path / "resumed")
    candidates = [Candidate("GEPA-P", {"instruction": str(i)}) for i in range(proposals)]
    nominee = candidates[-1]
    checkpoint = tmp_path / "source/shortlist.json"
    atomic_json(checkpoint, {
        "binding": search.measurement_binding(), "cell": asdict(search.cell),
        "definitions": [asdict(nominee)], "candidates": [nominee.id],
        "stop_reason": reason, "proposals": [c.id for c in candidates], "measured": [],
        "rounds": proposals + patience, "no_improvement": patience, "validation": validation,
        "budget": {**search.budget.record(), "unique_proposals": proposals},
    })
    calls = []

    def observe(candidate, tasks, label, *, capture):
        calls.append(label)
        return Measurement(candidate, [Observation(Trial(t.task_id, 101, 1, 100 if candidate == H0 else 80, None, {}), ())
                                       for t in tasks])

    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: lambda s: pytest.fail("evolve after freeze"))
    monkeypatch.setattr("rsi_efficiency.search.frozen_h0", lambda _: None)
    monkeypatch.setattr(search, "observe", observe)
    if allowed:
        assert search.run(selection_checkpoint=checkpoint) == nominee
        assert calls == ["selection", "selection"]
    else:
        with pytest.raises(ValueError, match="[Vv]alidation|[Ff]ormal selection"):
            search.run(selection_checkpoint=checkpoint)
        assert calls == []
        assert not (search.work / "deployment.json").exists()
        assert not (search.work / "shortlist.json").exists()


def test_early_optimizer_return_cannot_freeze_formal_shortlist(tmp_path, monkeypatch):
    search = make_search(Cell("GEPA-P", "IFB"), "S01", tmp_path)

    def early_return(s):
        candidate = Candidate("GEPA-P", {"instruction": "Brief"})
        s.propose(candidate)
        s.nominate(candidate)
        s.finish_round(True)

    monkeypatch.setattr("rsi_efficiency.search.optimizer", lambda _: early_return)
    with pytest.raises(ValueError, match="Formal selection requires"):
        search.run()
    assert not (search.work / "shortlist.json").exists()
    assert not (search.work / "deployment.json").exists()
    search.episodes.batch.assert_not_called()


def test_s02_archive_binding_and_fill_only_missing_parent_tasks(tmp_path, monkeypatch):
    from dataclasses import asdict

    from conftest import write_episodes

    from rsi_efficiency import evolve_archive
    from rsi_efficiency.catalog import FROZEN
    from rsi_efficiency.common import atomic_json, file_hash
    from rsi_efficiency.provenance import binding

    search = make_search(Cell("GEPA-P", "IFB"), "S02", tmp_path / "search")
    batch = tmp_path / "runs/h0-evolve-s02"
    folder = batch / "S02/H0/IFB"
    atomic_json(batch / "provenance.json", {"task_model": search.protocol.task_model})
    atomic_json(folder / "selected.json", {"id": H0.id})
    atomic_json(
        folder / "manifest.json",
        {
            "method": "H0",
            "group": "S02",
            "benchmark": "IFB",
            "split": "evolve",
            "seeds": asdict(search.seeds),
            "execution_seed": 102,
            "checkout_sha256": search.checkout_sha256,
            "protocol": search.protocol.protocol,
            "binding": binding(Cell("H0", "IFB")),
            "decode_tokens": search.config.decode_tokens,
            "quality_metric": search.config.quality,
            "evolve_archive": {
                "public_trace": "public-trace.json",
                "split_sha256": file_hash(FROZEN / "IFB/evolve.jsonl"),
            },
        },
    )
    first, second = search.train[:2]

    def observation(task):
        return Observation(Trial(task.task_id, 102, 1, 20, None, {}), ({"event": "model"},))

    write_episodes(folder / "evolve", [observation(first)])
    monkeypatch.setattr(evolve_archive, "ROOT", tmp_path)

    def measure(tasks, config, candidate, work, seed, gate, before, capture, window, **kwargs):
        assert seed == 102 and candidate == H0 and list(tasks) == [second]
        observed = [observation(second)]
        write_episodes(work, observed)
        return observed

    search.episodes.batch.side_effect = measure
    for tasks in ([second, first], [first, second]):
        result = search.evolve(H0, tasks)
        assert result.observations == [observation(t) for t in tasks]
    assert search.episodes.batch.call_count == 1
    assert read_json(search.work / "evolve-h0.json")["available_tasks"] == 1
    archived = search.archive_paths[first.task_id]
    atomic_json(archived / "result.json", {**asdict(observation(first).trial), "seed": 101})
    with pytest.raises(ValueError, match="execution seed"):
        search.evolve(H0, [first])


def test_invalid_candidate_and_concurrent_environment_failure_interrupt_batch(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from rsi_efficiency.episodes import Episodes, InvalidCandidate

    search = make_search(Cell("AFlow", "IFB"), "S01", tmp_path)
    started = Barrier(2)
    with ThreadPoolExecutor(2) as workers:
        runner = Episodes(Mock(), workers)
        tasks = search.train[:3]

        def execute(task, *args, **kwargs):
            started.wait(timeout=3)
            if task == tasks[0]:
                raise InvalidCandidate("invalid branch", candidate_id="candidate", task_id=task.task_id)
            assert task == tasks[1]
            raise EpisodeError("official environment failed")

        monkeypatch.setattr(runner, "one", execute)
        with pytest.raises(EpisodeError, match="official environment failed"):
            runner.batch(tasks, search.config, H0, tmp_path, 101, search.gate, search.gate.check, True, 2)
