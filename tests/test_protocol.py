from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from rsi_efficiency import catalog, cli, prepare, run
from rsi_efficiency.api import ApiSettings
from rsi_efficiency.budget import SearchBudget, SearchStopped
from rsi_efficiency.catalog import records
from rsi_efficiency.common import ROOT, atomic_json, file_hash, read_json
from rsi_efficiency.core import Observation, Trial
from rsi_efficiency.h0.context import EpisodeContext
from rsi_efficiency.methods.candidate import CAVEMAN_SOURCE, H0, caveman
from rsi_efficiency.protocol import SearchLimits, SeedPair, load_protocol
from rsi_efficiency.provenance import binding, cell_provenance_file


def test_cell_provenance_keeps_original_receipt_for_consolidated_runs(tmp_path):
    cell = tmp_path / "S01/H0/IFB"
    receipt = tmp_path / "provenance.json"
    atomic_json(receipt, {"sha256": "checkout"})
    assert cell_provenance_file(tmp_path, cell) == receipt

    original = tmp_path / "origins/ifbench-h0-test-s01/provenance.json"
    original.parent.mkdir(parents=True)
    receipt.rename(original)
    entry = {"provenance": original.relative_to(tmp_path).as_posix(), "provenance_sha256": file_hash(original)}
    atomic_json(receipt, {"kind": "consolidated_runs", "cells": {"S01/H0/IFB": entry}})
    assert cell_provenance_file(tmp_path, cell) == original
    atomic_json(original, {"sha256": "other checkout"})
    with pytest.raises(ValueError, match="Invalid source provenance for S01/H0/IFB"):
        cell_provenance_file(tmp_path, cell)


def test_report_matrix_and_frozen_bindings():
    protocol = load_protocol()
    cells = protocol.cells()
    assert len(cells) == len(set(cells)) == 30
    assert sum(cell.static for cell in cells) == 10
    assert protocol.methods["AFlow"] == ("IFB", "HQA")
    assert protocol.methods["HarnessMM"] == ("ALF", "TAU", "APP")
    assert protocol.seeds == {"S01": SeedPair(11, 101), "S02": SeedPair(22, 102)}
    assert protocol.budget == SearchLimits(70, 6)
    expected = {
        "IFB": (120, 54, 120),
        "ALF": (512, 128, 274),
        "HQA": (500, 100, 1000),
        "TAU": (60, 30, 60),
        "APP": (90, 57, 585),
    }
    for domain, counts in expected.items():
        rows = [records(domain, split) for split in ("evolve", "selection", "test")]
        assert tuple(map(len, rows)) == counts
        groups = [{task.group_id for task in split} for split in rows]
        assert sum(map(len, groups)) == len(set.union(*groups))
    for cell in cells:
        source = binding(cell)
        assert source["assignments"] == {
            split: f"manifests/frozen/v3/{cell.benchmark}/{split}.jsonl" for split in ("evolve", "selection", "test")
        }
        assert (ROOT / source["method_source"]).is_file()
        assert (ROOT / source["h0_source"]).is_file()
        assert not Path(source["harness"]).is_absolute()


@pytest.mark.parametrize(
    ("domain", "stages"),
    [
        ("IFB", ["generation"]),
        ("ALF", ["initial_plan", "code_check", "feedback_repair", "restart_step", "in_plan"]),
        ("HQA", ["reasoning", "final"]),
        ("TAU", ["agent_response"]),
        ("APP", ["code"]),
    ],
)
def test_caveman_sends_the_full_skill_only_to_task_calls(domain, stages, tmp_path):
    record = records(domain, "selection")[0]
    config = load_protocol().benchmarks[domain]
    skill = CAVEMAN_SOURCE.read_text().split("\n---\n", 1)[1].strip()
    user = {"role": "user", "content": "Task"}
    messages = [{"role": "system", "content": "Domain policy"}, user] if domain == "TAU" else [user]
    calls = [("task", stage) for stage in stages]
    if domain == "TAU":
        calls.extend([("environment", "user_simulator_response"), ("evaluator", "nl_assertions_eval")])
    with ExitStack() as scope:
        for candidate in (H0, caveman()):
            send = Mock(return_value={"total_tokens": 17, "data": {"usage": {"total_tokens": 17}}})
            ctx = EpisodeContext(
                record, config, candidate, tmp_path, 101, "mock", "offline", False, send, scope
            )
            for role, stage in calls:
                ctx.complete(messages, role, stage=stage)
                expected = messages
                if candidate.method == "Caveman" and role == "task":
                    prefix = skill + "\n\nDomain policy" if domain == "TAU" else skill
                    expected = [{"role": "system", "content": prefix}, user]
                send.assert_called_with(
                    role,
                    expected,
                    {
                        "temperature": config.temperature,
                        "top_p": 1.0,
                        "max_tokens": config.decode_tokens,
                        "seed": 101,
                    },
                    stage,
                )


@pytest.mark.parametrize(
    ("group", "options", "split", "seed"),
    [
        ("S01", ["--split", "evolve"], "evolve", 101),
        ("S01", ["--split", "selection"], "selection", 101),
        ("S02", [], "test", 102),
    ],
)
def test_static_evaluation_uses_requested_split(tmp_path, monkeypatch, group, options, split, seed):
    def evaluate(self, rows, config, candidate, work, execution_seed, gate, before_send, capture, window, *, archive_h0, measurement_binding, completed):
        assert measurement_binding and callable(completed)
        assert rows == records("IFB", split)
        assert execution_seed == seed
        assert work.name == split
        assert capture == archive_h0 == (candidate == H0 and split == "evolve")
        cost = 12 if candidate == H0 else 15
        return [Observation(Trial(row.task_id, seed, 1.0, cost, "answer", {}), ()) for row in rows]

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "check_data", Mock())
    settings = ApiSettings((), (), 5)
    monkeypatch.setattr(ApiSettings, "load", Mock(return_value=settings))
    monkeypatch.setattr(run, "source_tree", lambda: {"sha256": "offline", "commit": "offline"})
    monkeypatch.setattr(run, "ApiPool", Mock())
    monkeypatch.setattr(run.Episodes, "batch", evaluate)
    assert (
        cli.main(
            [
                "run",
                "--method",
                "H0",
                "--method",
                "Caveman",
                "--benchmark",
                "IFB",
                "--workers",
                "1",
                "--group",
                group,
                "--id",
                "offline",
                *options,
            ]
        )
        == 0
    )
    cli.check_data.assert_called_once_with("IFB", deep=True, splits=(split,))
    root = tmp_path / "runs/offline"
    h0_manifest = read_json(root / group / "H0/IFB/manifest.json")
    if split == "evolve":
        assert h0_manifest["evolve_archive"] == {
            "split_sha256": file_hash(catalog.FROZEN / "IFB/evolve.jsonl"),
            "public_trace": "public-trace.json",
        }
    else:
        assert "evolve_archive" not in h0_manifest
    cell = root / group / "Caveman/IFB"
    manifest = read_json(cell / "manifest.json")
    assert manifest["binding"]["assignments"][split] == f"manifests/frozen/v3/IFB/{split}.jsonl"
    assert (manifest["split"], manifest["execution_seed"]) == (split, seed)
    result = read_json(cell / "summary.json")
    assert result[split]["tasks"] == len(records("IFB", split))
    assert result[split]["candidate"] == read_json(cell / "selected.json")["id"]
    assert read_json(root / "matrix.json")[1]["delta_vs_h0"]["mean_total_tokens"] == 3


@pytest.mark.parametrize("split", ["evolve", "selection"])
def test_static_split_rejects_search_methods_before_dispatch(split, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--method", "H0", "--method", "ACE", "--split", split])
    assert exc.value.code == 2
    assert f"--split {split} requires static methods" in capsys.readouterr().err


def test_mixed_run_only_checks_splits_used_by_each_domain(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "check_data", Mock())
    monkeypatch.setattr(cli, "run", Mock(return_value=[]))
    monkeypatch.setattr(cli.shutil, "which", lambda name: name)
    monkeypatch.setattr(ApiSettings, "load", Mock(return_value=ApiSettings((), (), 5)))
    assert (
        cli.main(
            [
                "run",
                "--method",
                "H0",
                "--method",
                "HarnessMM",
                "--benchmark",
                "IFB",
                "--benchmark",
                "APP",
                "--workers",
                "1",
                "--id",
                "offline",
            ]
        )
        == 0
    )
    assert cli.check_data.call_args_list == [call("IFB", deep=True, splits=("test",)), call("APP", deep=True)]


def test_static_data_checks_bound_assets_and_reuses_validation(tmp_path, monkeypatch):
    question = tmp_path / "task.json"
    question.write_text("[]")
    row = catalog.TaskRecord(
        "TAU", "airline:1", "1", "selection", Path(question.name), file_hash(question), "airline"
    )
    policy = tmp_path / "policy.md"
    policy.write_text("original")
    binding_path = tmp_path / "binding.json"
    atomic_json(binding_path, {"tau_assets": {policy.name: file_hash(policy)}})
    policy.write_text("changed")
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    monkeypatch.setattr(catalog, "ROOT", tmp_path)
    monkeypatch.setattr(prepare, "TAU_DATA", tmp_path)
    monkeypatch.setattr(prepare, "DATA_BINDINGS", binding_path)
    monkeypatch.setattr(
        prepare, "records", lambda domain, split: {("TAU", "selection"): [row]}[domain, split]
    )
    hashes = Mock(wraps=file_hash)
    monkeypatch.setattr(catalog, "file_hash", hashes)
    with pytest.raises(ValueError, match="policy.md"):
        prepare.check_data("TAU", splits=("selection",), deep=True)
    policy.write_text("original")
    prepare.check_data("TAU", splits=("selection",), deep=True)
    prepare.check_data("TAU", splits=("selection",), deep=True)
    assert hashes.call_args_list == [call(question), call(policy), call(policy)]


def test_only_unique_proposals_limit_generation():
    clock = [0]
    budget = SearchBudget(SearchLimits(2), clock=lambda: clock[0])
    assert budget.admit("a")
    assert not budget.admit("a")
    clock[0] = 216_001
    budget.improver_tokens = 106_214_401
    budget.check_proposal()
    assert budget.admit("b")
    assert budget.remaining == 0
    assert not budget.admit("b")
    with pytest.raises(SearchStopped, match="unique_proposals"):
        budget.check_proposal()
    with pytest.raises(SearchStopped, match="unique_proposals"):
        budget.admit("c")
    assert budget.record() == {
        "unique_proposals": 2, "improver_tokens": 106_214_401, "search_seconds": 216_001,
    }
