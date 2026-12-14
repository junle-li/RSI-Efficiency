"""Regression tests for public installation and locally generated baselines."""

from dataclasses import asdict

import httpx
import pytest
from test_prompt_search import setup

from rsi_efficiency import prepare, selection_baseline
from rsi_efficiency.common import atomic_json, digest, file_hash, read_json
from rsi_efficiency.core import Trial
from rsi_efficiency.episodes import publish_trial
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.methods import reflection_context
from rsi_efficiency.methods.candidate import H0


@pytest.mark.parametrize("group", ["S01", "S02"])
def test_local_selection_verifies_settlements_and_hides_answers(tmp_path, monkeypatch, group):
    monkeypatch.setattr(selection_baseline, "ROOT", tmp_path)
    search = setup("TAU", "ACE", tmp_path / "search", group=group)
    search.selection = search.selection[:2]
    search.checkout_sha256 = "source"
    assert selection_baseline.frozen_h0(search) is None
    folder = tmp_path / "runs" / f"h0-selection-{group.lower()}" / group / "H0/TAU"
    manifest = {
        "method": "H0", "group": group, "benchmark": "TAU", "split": "selection",
        "checkout_sha256": search.checkout_sha256, "seeds": asdict(search.seeds),
        "execution_seed": search.seeds.test, "protocol": search.protocol.protocol,
    }
    atomic_json(folder / "manifest.json", manifest)
    atomic_json(folder / "selected.json", {"id": H0.id, **asdict(H0)})
    atomic_json(folder / "summary.json", {"status": "completed"})
    for i, task in enumerate(search.selection):
        episode = folder / "selection" / str(i)
        atomic_json(episode / "episode.json", {
            "record": {**asdict(task), "source": str(task.source), "benchmark_id": task.benchmark},
            "candidate": asdict(H0), "deployed_candidate": H0.id, "seed": search.seeds.test,
            "measurement_binding": digest(manifest),
        })
        receipt = episode / "attempts/0001/api.json"
        atomic_json(receipt, {"confirmed_total_tokens": 20})
        metrics = {"calls": [{"role": "task", "total_tokens": 20}], "grader": "hidden"}
        trial = Trial(task.task_id, search.seeds.test, i, 20, "hidden", metrics)
        publish_trial(episode, trial, [receipt], False)
    baseline = selection_baseline.frozen_h0(search)
    assert baseline.tokens == 20 and baseline.quality == 0.5
    assert all(row.trial.answer is None and not row.trace for row in baseline.observations)
    assert all(set(row.trial.metrics) == {"tokens_by_role", "model_calls"} for row in baseline.observations)
    assert selection_baseline.frozen_h0(search) == baseline
    search.checkout_sha256 = "different"
    with pytest.raises(ValueError, match="matching H0"):
        selection_baseline.frozen_h0(search)
    search.checkout_sha256 = "source"
    path = folder / "selection/0/result.json"
    atomic_json(path, {**read_json(path), "quality": 1})
    with pytest.raises(GradingIssue, match="settlement"):
        selection_baseline.frozen_h0(search)


def test_tokenizer_download_verifies_before_replacing(tmp_path, monkeypatch):
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    ranks = reflection_context.ranks_file()
    ranks.write_bytes(b"verified")
    checksum = file_hash(ranks)
    ranks.write_bytes(b"old")
    monkeypatch.setattr(reflection_context, "RANKS_SHA256", checksum)
    replies = iter([b"bad", b"verified"])

    def serve(request):
        assert str(request.url) == reflection_context.RANKS_URL
        return httpx.Response(200, content=next(replies))

    client = httpx.Client
    monkeypatch.setattr(prepare.httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(serve)))
    with pytest.raises(ValueError, match="checksum"):
        prepare.prepare_tokenizer()
    assert ranks.read_bytes() == b"old"
    prepare.prepare_tokenizer()
    prepare.prepare_tokenizer()
    assert ranks.read_bytes() == b"verified"
