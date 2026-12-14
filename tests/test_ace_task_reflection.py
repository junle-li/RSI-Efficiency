"""Single-episode Reflectors, measured content versions and replay of the paid search path."""

import json
from dataclasses import replace

import pytest
from conftest import write_episodes
from test_prompt_search import Replay, setup
from test_reflection_evidence import ReceiptedPool

from rsi_efficiency.api import CellStopped
from rsi_efficiency.catalog import records
from rsi_efficiency.common import atomic_json, file_hash, read_json
from rsi_efficiency.core import Observation
from rsi_efficiency.evolution import RoundTasks
from rsi_efficiency.methods.ace import Edit, InvalidEdit
from rsi_efficiency.methods.ace_evidence import TaskView, UsageHistory, usage_rows
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.paired import Episode, ProposalEvidence
from rsi_efficiency.methods.prompt_policy import bullet_id
from rsi_efficiency.methods.reflection_context import ContextOverflow


def test_atomic_add_unique_identity_and_capacity():
    p = Candidate("ACE", {"bullets": ["keep"]})

    def apply(ops, parent=p):
        return Edit.parse(json.dumps({"operations": ops})).apply(parent)

    add = [{"type": "ADD", "content": s} for s in ("A", "B")]
    assert apply(add).id == apply(add[1:], apply(add[:1])).id
    for bad in (
        [*add, add[0]],
        [*add, {"type": "DELETE", "id": bullet_id("keep")}],
        [*add, {"type": "ADD", "content": "界" * 121}],
        [*add, {"type": "ADD", "content": chr(0xd800)}],
    ):
        with pytest.raises(InvalidEdit):
            apply(bad)
    full = Candidate("ACE", {"bullets": [str(i) for i in range(23)]})
    with pytest.raises(InvalidEdit):
        apply(add, full)
    assert len(full.definition["bullets"]) == 23 and p.definition == {"bullets": ["keep"]}


@pytest.mark.parametrize("cross_directory", [False, True])
def test_partial_reflector_recovery(tmp_path, cross_directory):
    def respond(prompt, index):
        msg = json.loads(prompt)
        if msg.get("role") == "ACE Curator":
            assert len(msg["reports"]) == 10
            return '{"operations":[{"type":"ADD","content":"A"},{"type":"ADD","content":"B"}]}'
        if index == 4 and not resumed:
            raise CellStopped("partial reflection")
        return '{"conclusion":"The generator completed the public task.","bullet_tags":[]}'

    resumed = False
    pool = ReceiptedPool(respond)
    s = setup("IFB", "ACE", tmp_path / "first", pool=pool)
    # A new-directory checkpoint is also bound to its validation mode by Search.
    with pytest.raises(CellStopped):
        s.run(validation=True)
    assert len(pool.calls) == 4 and s.rounds == 0
    receipts = {p.name: read_json(p)["request_sha256"] for p in (s.work / "reflection").glob("*.json")}
    assert len(receipts) == 4
    batch = read_json(s.work / "samples/0001.json")
    for i, messages in enumerate(pool.calls):
        assert json.loads(messages[-1]["content"])["task_id"] == batch["n"][i]
    resumed = True
    checkpoint = s.work / "ace/checkpoint.json" if cross_directory else None
    original = s.work
    s = setup("IFB", "ACE", tmp_path / "second" if cross_directory else original, pool=pool)
    s.recovering = not cross_directory
    s.run(validation=True, checkpoint=checkpoint)
    assert s.record["improver_tokens"] == s.record["improver_confirmed_tokens"] == 11 * 19
    assert receipts == {p: read_json(original / "reflection" / p)["request_sha256"] for p in receipts}
    assert len(pool.calls) == 11 and len(s.budget.proposals) == 1
    assert [json.loads(m[-1]["content"])["task_id"] for m in pool.calls[:10]] == batch["n"]
    assert read_json(s.work / "ace/0001/update.json")["operation_count"] == 2


def test_content_version_counts_include_failed_trial_but_only_once(tmp_path):
    s = setup("IFB", "ACE", tmp_path)
    obs = s.evolve(H0, s.train[:1]).observations[0]

    def rows(text, tag):
        version = bullet_id(text)
        c = Candidate("ACE", {"bullets": [text]})
        model = {**obs.trace[0], "output": {"content": "[" + version + "]"}}
        injection = {
            "event": "strategy_injection",
            "bullet_ids": [version],
            "added_bytes": 16,
            "request_id": 1,
        }
        observed = Observation(obs.trial, (injection, model))
        episode = Episode.collect("IFB", observed)
        report = (
            {"bullet_tags": [{"id": version, "tag": tag, "evidence": "specific outcome"}]} if tag else None
        )
        return usage_rows("IFB", observed, episode, c, report, source="round/task")

    history = UsageHistory()
    for row in (
        rows("original", None),
        rows("original", "harmful"),
        rows("original", "helpful"),
        rows("replacement", None),
        rows("replacement", None),
    ):
        history.add(row)
    old, failed = (history.counts()[bullet_id(text)] for text in ("original", "replacement"))
    assert (
        old["episodes"],
        old["injected_requests"],
        old["citing_requests"],
        old["harmful"],
        old["helpful"],
    ) == (1, 1, 1, 1, 0)
    assert (
        failed["episodes"] == 1
        and failed["harmful"] == 0
        and failed["examples"]["observed"][0]["task"] == obs.trial.task_id
    )


def test_independent_settled_dispatches_and_same_run_resume(tmp_path):
    bid = bullet_id("shared")

    class SamePublicResult(Replay):
        def batch(self, tasks, config, candidate, work, *args, **kwargs):
            observations = super().batch(tasks, config, candidate, work, *args, **kwargs)
            if candidate != H0:
                for i, obs in enumerate(observations):
                    # Both playbooks deliver exactly the same text. Only the broker IDs differ.
                    call = {
                        **obs.trial.metrics["calls"][0],
                        "status": "completed",
                        "dispatch_id": f"send-{len(self.batches)}-{i}",
                    }
                    trial = replace(obs.trial, metrics={**obs.trial.metrics, "calls": [call]})
                    injection = {
                        "event": "strategy_injection",
                        "request_id": 1,
                        "stage": "generation",
                        "bullet_ids": [bid],
                        "added_bytes": 10,
                    }
                    model = {**obs.trace[0], "request_id": 1, "output": {"content": f"[{bid}]"}}
                    observations[i] = Observation(trial, (injection, model))
                write_episodes(work, observations)
            return observations

    def respond(prompt, i):
        msg = json.loads(prompt)
        if msg.get("role") == "ACE Curator":
            if i == 32:
                if not resumed:
                    raise CellStopped("before third Curator")
                return '{"operations":[]}'
            content = "shared" if i == 10 else "other"
            return json.dumps({"operations": [{"type": "ADD", "content": content}]})
        assert "entry_usage_by_content" not in msg
        tags = [{"id": b, "tag": "helpful", "evidence": "explicitly cited"} for b in msg["injected_entries"]]
        return json.dumps({"conclusion": "same public result", "bullet_tags": tags})

    pool, replay = ReceiptedPool(respond), SamePublicResult()
    resumed = False
    s = setup("IFB", "ACE", tmp_path, replay, pool, limit=300)
    fixed = s.round_tasks(1)
    s.round_tasks = lambda _: fixed
    with pytest.raises(CellStopped, match="third Curator"):
        s.run(validation=True, validation_rounds=3)
    assert s.rounds == 2 and len(pool.calls) == 32
    assert len(s.finalists) == 2
    batches = len(replay.batches)
    hashes = [read_json(p)["request_sha256"] for p in sorted((tmp_path / "reflection").glob("*.json"))]
    resumed = True
    s = setup("IFB", "ACE", tmp_path, replay, pool, limit=300)
    s.recovering = True
    s.round_tasks = lambda _: fixed
    s.run(validation=True, validation_rounds=3)
    assert len(replay.batches) == batches and len(pool.calls) == 33
    assert s.record["improver_confirmed_tokens"] == s.budget.improver_tokens == 33 * 19
    reused = [read_json(p) for p in (tmp_path / "reflection-reuse").glob("*.json")]
    assert {r["request_sha256"] for r in reused} == set(hashes[-10:])
    assert len(reused) == 10 and all(r["new_dispatches"] == 0 for r in reused)
    counts = json.loads(pool.calls[-1][-1]["content"])["entry_usage_by_content"][bid]
    assert (
        counts["episodes"],
        counts["injected_requests"],
        counts["citing_requests"],
        counts["helpful"],
    ) == (
        20,
        20,
        20,
        20,
    )
    # Re-reading the published round ledgers also includes repeated parent observations.
    assert UsageHistory.load([tmp_path, tmp_path], 3).counts()[bid]["episodes"] == 20


@pytest.fixture
def public_input(tmp_path, monkeypatch):
    """Write a small real public input and bind its checksum to a single evolve task."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from rsi_efficiency.methods import paired

    def install(task):
        path = tmp_path / task.source
        prompt = f"Public task for {task.benchmark}."
        if task.benchmark == "APP":
            atomic_json(path, {"instruction": prompt})
        else:
            key, field = {"IFB": ("key", "prompt"), "HQA": ("id", "question")}[task.benchmark]
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({key: [task.task_id], field: [prompt], "answer": ["hidden"]}), path)
        bound = replace(task, source_sha256=file_hash(path))
        monkeypatch.setattr(paired, "ROOT", tmp_path)
        monkeypatch.setattr(paired, "records", lambda domain, split: (bound,) if split == "evolve" else ())
        return path, prompt

    paired._evolve_public_goal.cache_clear()
    yield install
    paired._evolve_public_goal.cache_clear()


@pytest.mark.parametrize("state", ["prepared", "paid", "visible", "uncited"])
def test_timeout_delivery_and_public_goal(state, tmp_path, monkeypatch, public_input):
    import pyarrow.parquet as pq

    from rsi_efficiency.methods.paired import _evolve_public_goal

    s = setup("IFB", "ACE", tmp_path)
    task = s.train[0]
    source = s.evolve(H0, [task]).observations[0]
    expected_path, prompt = public_input(task)
    read = pq.read_table
    reads = []
    _evolve_public_goal.cache_clear()

    def public_only(path, *, columns, filters):
        reads.append(filters)
        assert (
            path == expected_path and columns == ["prompt"] and filters == [("key", "=", task.task_id)]
        )
        return read(path, columns=columns, filters=filters)

    monkeypatch.setattr(pq, "read_table", public_only)
    marker = bullet_id("one")
    call = {**source.trial.metrics["calls"][0], "dispatch_id": "paid-task", "status": "completed"}
    injection = {
        "event": "strategy_injection",
        "request_id": 1,
        "stage": call["stage"],
        "bullet_ids": [marker],
        "added_bytes": 9,
    }
    events = [injection]
    calls = [] if state == "prepared" else [call]
    if state in {"visible", "uncited"}:
        events.append(
            {
                **source.trace[0],
                "request_id": 1,
                "messages": [{"role": "user", "content": prompt}],
                "output": {"content": f"[{marker}]" if state == "visible" else "done"},
            }
        )
    cost = sum(c["total_tokens"] for c in calls)
    trial = replace(
        source.trial, answer=None, quality=0, metrics={"status": "timeout", "calls": calls}, total_tokens=cost
    )
    obs = Observation(trial, tuple(events))
    ep = Episode.collect("IFB", obs)
    view = TaskView.build("IFB", obs, ep, ep, {marker: "one"})
    assert ep.evidence["goal"] == prompt[:800] and view.first(len(prompt))["goal"]["excerpt"] == prompt
    assert cost == ep.tokens == ep.evidence["roles"]["task"] == view.summary["tokens"]
    rows = usage_rows("IFB", obs, ep, Candidate("ACE", {"bullets": ["one"]}), source="round/task")
    if state == "prepared":
        assert rows == [] and ep.evidence["injections"] == ep.evidence["added_utf8_bytes"] == 0
    else:
        assert len(rows) == 1 and rows[0]["injected"] == 1 and ep.evidence["added_utf8_bytes"] == 9
        history = UsageHistory()
        history.add(rows)
        expected = {"paid": None, "visible": 1, "uncited": 0}[state]
        assert rows[0]["cited"] == history.counts()[marker]["citing_requests"] == expected
        assert view.summary["citing_requests"].get(marker, 0) == expected
    # An ID from outside evolve cannot fetch a fallback prompt.
    other = replace(obs, trial=replace(trial, task_id=records("IFB", "selection")[0].task_id), trace=())
    assert Episode.collect("IFB", other).evidence["goal"] == ""
    assert len(reads) == int(state in {"prepared", "paid"})


@pytest.mark.parametrize("domain", ["HQA", "APP"])
def test_timeout_goal_uses_only_bound_public_input(domain, monkeypatch, public_input):
    import pyarrow.parquet as pq

    from rsi_efficiency.methods import paired

    task = records(domain, "evolve")[0]
    path, expected = public_input(task)
    reads = []
    parquet_read = pq.read_table

    def public_question(source, *, columns, filters):
        assert domain == "HQA" and source == path
        assert columns == ["question"] and filters == [("id", "=", task.task_id)]
        reads.append(source)
        return parquet_read(source, columns=columns, filters=filters)

    def public_instruction(source):
        assert domain == "APP" and source == path
        reads.append(source)
        return {"instruction": expected}

    paired._evolve_public_goal.cache_clear()
    monkeypatch.setattr(pq, "read_table", public_question)
    monkeypatch.setattr(paired, "read_json", public_instruction)
    for split in ("selection", "test"):
        assert paired.public_goal(domain, [], records(domain, split)[0].task_id) == ""
    event = {"messages": [{"role": "user", "content": "Visible native task"}]}
    assert paired.public_goal(domain, [event], task.task_id) == "Visible native task"
    assert not reads
    assert paired.public_goal(domain, [], task.task_id) == expected
    assert reads == [path]


@pytest.mark.parametrize("domain", ["IFB", "HQA", "APP"])
def test_timeout_prompt_reaches_formal_reflector(tmp_path, domain, public_input):
    seen_goals = []

    def respond(prompt, i):
        msg = json.loads(prompt)
        if i == 10:
            assert len(msg["reports"]) == 10
            return '{"operations":[]}'
        if msg["task_id"] == target.task_id:
            seen_goals.append(msg["goal"]["excerpt"])
            assert msg["environment_feedback"] == {"official_score": 0.0, "status": "timeout"}
            assert msg["tokens"] == 0 and not msg["injected_entries"]
        return '{"conclusion":"observed outcome","bullet_tags":[]}'

    s = setup(domain, "ACE", tmp_path, pool=ReceiptedPool(respond))
    target = s.round_tasks(1).n[0]
    _, expected_goal = public_input(target)
    assert expected_goal
    measure = s.evolve

    def timed_out(candidate, tasks):
        result = measure(candidate, tasks)
        for i, obs in enumerate(result.observations):
            if obs.trial.task_id == target.task_id:
                trial = replace(
                    obs.trial,
                    answer=None,
                    quality=0.0,
                    total_tokens=0,
                    metrics={"status": "timeout", "calls": []},
                )
                result.observations[i] = Observation(trial, ())
        return result

    s.evolve = timed_out
    s.run(validation=True)
    assert seen_goals == [expected_goal]
    assert s.rounds == 1 and len(s.pool.calls) == 11


def test_republished_archive_and_legacy_fallback(tmp_path):
    search = setup("IFB", "ACE", tmp_path)
    playbook = Candidate("ACE", {"bullets": ["Keep the response short."]})
    source = search.evolve(playbook, search.train[:1]).observations[0]
    injection = {
        "event": "strategy_injection", "bullet_ids": [bullet_id(playbook.definition["bullets"][0])],
        "added_bytes": 16, "request_id": 1,
    }
    paid = {**source.trial.metrics["calls"][0], "dispatch_id": "first-physical-dispatch", "status": "completed"}
    trial = replace(source.trial, metrics={**source.trial.metrics, "calls": [paid]})
    obs = Observation(trial, (injection, {**source.trace[0], "request_id": 1}))
    other = Candidate("ACE", {"bullets": [*playbook.definition["bullets"], "Undelivered extra entry."]})
    (call,) = obs.trial.metrics["calls"]
    (bid,) = Episode.collect("IFB", obs).evidence["injected_ids"]
    tag = {"bullet_tags": [{"id": bid, "tag": "neutral", "evidence": "same observed output"}]}

    def publish(cost, policy, source):
        trial = replace(obs.trial, metrics={**obs.trial.metrics, "calls": [cost]})
        copy = replace(obs, trial=trial)
        return usage_rows("IFB", copy, Episode.collect("IFB", copy), policy, tag, source=source)

    first = publish(call, playbook, "original")
    again = publish(call, playbook, "republished")
    # Only the second dispatch ID is simulated. Its score, cost and public trace stay byte-identical.
    independent = publish({**call, "dispatch_id": "second-physical-dispatch"}, other, "independent")
    legacy = {k: v for k, v in call.items() if k != "dispatch_id"}
    unattributed = publish(legacy, playbook, "old")
    history = UsageHistory()
    history.add(unattributed + publish(legacy, other, "old-copy"))
    old = history.counts()[bid]
    assert old["episodes"] == old["legacy_fingerprint_episodes"] == 1
    history.add(first + independent + again + unattributed)
    count = history.counts()[bid]
    assert count["episodes"] == count["injected_requests"] == count["neutral"] == 2
    assert count["legacy_fingerprint_episodes"] == 0
    examples = count["examples"]["neutral"]
    assert {e["playbook"] for e in examples} == {playbook.id, other.id}
    assert {e["source"] for e in examples} == {"original", "independent"}
    assert len({e["trajectory"] for e in examples}) == 2


def test_mixed_citations_use_settled_task_ordinals(tmp_path):
    s = setup("IFB", "ACE", tmp_path)
    source = s.evolve(H0, s.train[:1]).observations[0]
    bid = bullet_id("shared")
    call = {**source.trial.metrics["calls"][0], "status": "completed"}
    calls = [{**call, "role": "environment"}, call, call]
    trial = replace(
        source.trial,
        total_tokens=sum(c["total_tokens"] for c in calls),
        metrics={"calls": calls, "status": "timeout"},
    )
    injection = {"event": "strategy_injection", "stage": call["stage"], "bullet_ids": [bid], "added_bytes": 7}
    model = {**source.trace[0], "request_id": 2, "output": {"content": f"[{bid}]"}}
    # Request 1 belongs to the environment, 2 has a public output, 3 has a receipt only,
    # and 4 has neither a receipt nor usable execution evidence.
    events = tuple({**injection, "request_id": k} for k in (1, 2, 2, 3, 4))
    obs = Observation(trial, (*events, model, {**model, "request_id": 4}))
    ep = Episode.collect("IFB", obs)
    rows = usage_rows("IFB", obs, ep, Candidate("ACE", {"bullets": ["shared"]}), source="mixed")
    history = UsageHistory()
    history.add(rows + rows)
    counts = history.counts()[bid]
    assert counts["citing_requests"] is None
    assert (counts["injected_requests"], counts["observed_citations"], counts["unobserved_outputs"]) == (
        2,
        1,
        1,
    )
    assert ep.evidence["injections"] == 2 and ep.evidence["added_utf8_bytes"] == 14
    assert sum(ep.evidence["roles"].values()) == trial.total_tokens == ep.tokens


@pytest.mark.parametrize("domain", ["IFB", "HQA", "ALF", "TAU", "APP"])
def test_official_feedback_and_public_result_are_separate(domain, tmp_path):
    s = setup(domain, "ACE", tmp_path)
    r = s.evolve(H0, s.train[:1]).observations[0]
    metrics = {**r.trial.metrics, "private_goal": "SECRET", "nl_assertions": ["SECRET"]}
    if domain == "IFB":
        metrics.update(strict_all=False, instructions=[False, True])
    if domain == "HQA":
        metrics.update(answer_em=0, answer_f1=0.73)
    events = list(r.trace)
    if domain == "TAU":
        events[0] = {**events[0], "messages": [{"role": "user", "content": "public goal"}]}
        events.append({"event": "model", "stage": "user_simulator", "output": "SECRET"})
    if domain in ("APP", "ALF"):
        events.append(
            {
                "event": "environment_action" if domain == "ALF" else "appworld_execution",
                "observation": "public result",
            }
        )
    obs = Observation(replace(r.trial, metrics=metrics), tuple(events))
    ep = Episode.collect(domain, obs)
    view = TaskView.build(domain, obs, ep, ep, {})
    front = view.first(1600)
    feedback = front["environment_feedback"]
    assert "SECRET" not in view.text + json.dumps(front)
    assert feedback["official_score"] == ep.quality and front["task_contract"] != feedback
    if domain == "IFB":
        assert feedback["instructions"] == [False, True]
    if domain == "HQA":
        assert feedback["answer_f1"] == 0.73
    if domain == "TAU":
        assert r.trial.task_id not in json.dumps(front)
    if domain in ("APP", "ALF"):
        assert feedback["last_public_observation"]["excerpt"] == "public result"


@pytest.mark.parametrize("window", [850_000, 11_500])
def test_app_long_trace_and_curator(window, tmp_path):
    ranges, pages = [], []

    def respond(prompt, _):
        m = json.loads(prompt)
        if m.get("role") == "ACE Curator":
            assert len(m["reports"]) == 10
            return '{"operations":[]}'
        if m["task_id"] == target:
            if "page" in m:
                page = m["page"]
                assert page["offset"] == ranges[-1] and page["text"] == source[page["offset"] : page["end"]]
                pages.append(page["end"] - page["offset"])
                offset = page["next_offset"]
            else:
                assert len(m["actual_result"]["excerpt"]) <= 1600
                assert prompt.count("trajectory tail marker") == 1
                assert len(m["environment_feedback"]["last_public_observation"]["excerpt"]) <= 1600
                offset = 0 if window == 850_000 else len(source) - 28_000
            if offset is not None:
                ranges.append(offset)
                return json.dumps(
                    {"read_trace": {"task_id": target, "offset": offset}, "notes": "latest notes"}
                )
        return '{"conclusion":"Observed cost with official score.","bullet_tags":[]}'

    pool = ReceiptedPool(respond, limit=window)
    s = setup("APP", "ACE", tmp_path, pool=pool)
    batch = RoundTasks.draw(s.train, 11, 6, s.protocol.evolve)
    target = batch.n[0].task_id
    s.round_tasks = lambda _: batch
    original = s.evolve

    def measure(c, tasks):
        result = original(c, tasks)
        for i, obs in enumerate(result.observations):
            if obs.trial.task_id == target:
                # Stress both answer and public feedback independently of the historical settlement.
                changed = replace(
                    obs,
                    trial=replace(obs.trial, answer="The computed result is ready. " * 100),
                    trace=(
                        *obs.trace,
                        {
                            "event": "appworld_execution",
                            "observation": "wide界" * 8700 + " trajectory tail marker",
                        },
                    ),
                )
                result.observations[i] = changed
        return result

    s.evolve = measure
    only_target = [r for r in batch.n if r.task_id == target]
    evidence = ProposalEvidence.load(s, H0, only_target)
    source = TaskView.build(
        "APP", evidence.parent.observations[0], evidence.before[0], evidence.h0[0], {}
    ).text
    s.run(validation=True)
    assert pages and ranges[-1] + pages[-1] == len(source)
    assert all(a + size == b for a, size, b in zip(ranges, pages, ranges[1:]))
    if window < 850_000:
        assert max(pages[:-1]) < 24_000
    budgets = {}
    for path in (s.work / "reflection").glob("*.json"):
        receipt = read_json(path)
        b = receipt["context_budget"]
        assert b["budget_total"] <= window and b["usage_prompt_tokens"] == 13
        role = receipt["scope"].split("/")[-1]
        budgets[role] = max(budgets.get(role, 0), b["budget_total"])
    print("ACE AppWorld replay", window, "characters", len(source), "pages", len(pages), "maxima", budgets)


def test_minimal_ace_context_records_zero_dispatch(tmp_path):
    pool = ReceiptedPool(lambda *_: pytest.fail("dispatched"), limit=9216)
    s = setup("IFB", "ACE", tmp_path, pool=pool)
    with pytest.raises(ContextOverflow):
        s.run(validation=True)
    assert not pool.calls and s.stop_reason == "context_budget_error" and s.rounds == s.no_improvement == 0
    (error,) = (s.work / "context-errors").glob("*.json")
    assert read_json(error)["new_dispatches"] == 0 and not read_json(error)["context_budget"]["fits"]


def test_rollback_replacement_and_reused_observations_through_search(tmp_path):
    from conftest import write_episodes
    from test_prompt_search import Replay

    class Generators(Replay):
        def batch(self, tasks, config, candidate, work, *args, **kwargs):
            observations = super().batch(tasks, config, candidate, work, *args, **kwargs)
            if candidate != H0:
                text = candidate.definition["bullets"][0]
                cost = {"old": 80, "failed": 130, "new": 60}[text]
                ids = [bullet_id(t) for t in candidate.definition["bullets"]]
                for i, obs in enumerate(observations):
                    call = {
                        **obs.trial.metrics["calls"][0],
                        "total_tokens": cost,
                        "completion_tokens": cost - 30,
                    }
                    trial = replace(
                        obs.trial, metrics={**obs.trial.metrics, "calls": [call]}, total_tokens=cost
                    )
                    event = {**obs.trace[0], "total_tokens": cost, "output": {"content": "[" + ids[0] + "]"}}
                    observations[i] = Observation(
                        trial,
                        (
                            {
                                "event": "strategy_injection",
                                "request_id": 1,
                                "bullet_ids": ids,
                                "added_bytes": 10,
                            },
                            event,
                        ),
                    )
                write_episodes(work, observations)
            return observations

    edits = [
        [{"type": "ADD", "content": "old"}, {"type": "ADD", "content": "steady"}],
        [{"type": "REPLACE", "id": bullet_id("old"), "content": "failed"}],
        [{"type": "REPLACE", "id": bullet_id("old"), "content": "new"}],
        [],
    ]
    curators = []

    def respond(prompt, _):
        m = json.loads(prompt)
        if m.get("role") == "ACE Curator":
            ops = edits[len(curators)]
            curators.append(m)
            return json.dumps({"operations": ops})
        assert "entry_usage_by_content" not in m
        return json.dumps(
            {
                "conclusion": "Observed the generator.",
                "bullet_tags": [
                    {
                        "id": bid,
                        "tag": "helpful" if bid in m["citing_requests"] else "neutral",
                        "evidence": "actual episode " + m["task_id"],
                    }
                    for bid in m["injected_entries"]
                ],
            }
        )

    s = setup("IFB", "ACE", tmp_path, Generators(), pool=ReceiptedPool(respond), limit=300)
    batch = s.round_tasks(1)
    s.round_tasks = lambda _: batch
    s.run(validation=True, validation_rounds=4)
    old, steady, failed, new = [bullet_id(b) for b in ("old", "steady", "failed", "new")]
    assert len(s.budget.proposals) == 3 and len(s.finalists) == 2
    third, fourth = curators[2:4]
    assert list(third["current_playbook"]) == [old, steady] and list(fourth["current_playbook"]) == [
        new,
        steady,
    ]
    assert failed not in fourth["current_playbook"]
    assert [o["result"] for o in third["recent_author_trials"]] == ["accepted", "screen_cost"]
    counts = fourth["entry_usage_by_content"]
    for bid in (old, failed, new):
        assert counts[bid]["episodes"] == counts[bid]["citing_requests"] == 10
    assert (
        counts[steady]["episodes"] == 30
        and counts[steady]["neutral"] == 20
        and counts[steady]["citing_requests"] == 0
    )
    assert counts[old]["helpful"] == counts[new]["helpful"] == 10 and counts[failed]["helpful"] == 0


def test_curator_compacts_examples_preserving_every_conclusion_and_tag(tmp_path):
    from rsi_efficiency.methods.ace import _curate

    pool = ReceiptedPool(lambda *_: '{"operations":[]}', limit=11_200)
    s = setup("IFB", "ACE", tmp_path, pool=pool)
    long = "individual evidence 界" * 12000
    reports = [
        {
            "task_id": str(i),
            "conclusion": f"conclusion {i}",
            "source": f"task-{i}/report.json",
            "bullet_tags": [{"id": "entry", "tag": "neutral", "evidence": long}],
        }
        for i in range(10)
    ]
    _curate(s, "IFB", tmp_path, {"entry": "entry"}, reports, {}, [])
    assert len(pool.calls) == 1
    rows = json.loads(pool.calls[0][-1]["content"])["reports"]
    assert len(rows) == 10
    for original, shown in zip(reports, rows, strict=True):
        assert all(shown[k] == original[k] for k in ("task_id", "conclusion", "source"))
        tag = shown["bullet_tags"][0]
        assert tag["tag"] == "neutral" and len(tag["evidence"]) < 1600
    assert read_json(tmp_path / "reflection/000001.json")["context_budget"]["fits"]


def test_curator_overflow_preserves_ten_paid_reports_across_resume(tmp_path):
    pool = ReceiptedPool(
        lambda *_: json.dumps({"conclusion": "本题执行成功但成本高。" * 150, "bullet_tags": []}), limit=11_200
    )
    for restart in (False, True):
        s = setup("IFB", "ACE", tmp_path, pool=pool)
        s.recovering = restart
        with pytest.raises(ContextOverflow):
            s.run(validation=True)
        assert len(pool.calls) == 10 and s.budget.improver_tokens == 190
        assert len(list((tmp_path / "ace/0001").glob("reflector-*/report.json"))) == 10
        assert len(list((tmp_path / "reflection-reuse").glob("*.json"))) == (10 if restart else 0)
        assert not list((tmp_path / "proposals").glob("*.json")) and s.rounds == s.no_improvement == 0
        assert s.record["improver_confirmed_tokens"] == 190
        (path,) = (tmp_path / "context-errors").glob("*.json")
        assert read_json(path)["scope"] == "ace/curator" and read_json(path)["new_dispatches"] == 0


@pytest.mark.parametrize("first_offset,interrupt", [(0, False), (17, True)])
def test_repeated_trace_read_finishes_task_and_reaches_curator(tmp_path, first_offset, interrupt):
    reports = []
    pages = []
    finals = []

    def respond(prompt, _):
        msg = json.loads(prompt)
        if msg.get("role") == "ACE Curator":
            reports.append(msg["reports"])
            return '{"operations":[{"type":"ADD","content":"Answer concisely."}]}'
        if msg["task_id"] == target:

            def read(offset):
                return json.dumps(
                    {"read_trace": {"task_id": target, "offset": offset}, "notes": "paid evidence"}
                )

            if msg.get("action") == "finish_report":
                finals.append(msg)
                assert msg["notes"] == "paid evidence" and "page" not in msg
                assert msg["read_ranges"] == [[0, msg["trajectory_characters"]]]
                if interrupt and msg["attempt"] == 1:
                    return read(0)
            elif "page" in msg:
                page = msg["page"]
                pages.append((page["offset"], page["end"]))
                assert page["next_offset"] is None
                return read(0 if page["offset"] == first_offset else first_offset + 1)
            else:
                return read(first_offset)
        return '{"conclusion":"Finding from the public episode","bullet_tags":[]}'

    pool = ReceiptedPool(respond)
    search = setup("HQA", "ACE", tmp_path, pool=pool)
    target = search.round_tasks(1).n[2].task_id
    if interrupt:
        with pytest.raises(RuntimeError, match="Incomplete ACE Reflector report"):
            search.run(validation=True)
        assert search.rounds == search.no_improvement == 0 and not search.budget.proposals
        prior = {read_json(p)["request_sha256"] for p in (tmp_path / "reflection").glob("*.json")}
        assert len(prior) == len(pool.calls) and not reports
        search = setup("HQA", "ACE", tmp_path, pool=pool)
        search.recovering = True
    search.run(validation=True)
    if interrupt:
        reuse = [read_json(p) for p in (tmp_path / "reflection-reuse").glob("*.json")]
        assert {r["request_sha256"] for r in reuse} == prior and all(r["new_dispatches"] == 0 for r in reuse)
    assert pages == (
        [(17, finals[0]["trajectory_characters"]), (0, 17)]
        if interrupt
        else [(0, finals[0]["trajectory_characters"])]
    )
    assert len(finals) == 1 + interrupt and len(reports) == 1 and len(reports[0]) == 10
    assert (
        len({r["task_id"] for r in reports[0]}) == 10 and len(search.budget.proposals) == search.rounds == 1
    )
    assert len(pool.calls) == 11 + len(pages) + len(finals)
    assert search.record["improver_confirmed_tokens"] == 19 * len(pool.calls)


def test_hqa_replays_requests_through_curator(tmp_path):
    def respond(prompt, _):
        msg = json.loads(prompt)
        if msg.get("role") == "ACE Curator":
            assert len(msg["reports"]) == 10
            return '{"operations":[]}'
        if msg.get("action") == "finish_report":
            finalized.add(msg["task_id"])
            return json.dumps({"conclusion": msg["notes"], "bullet_tags": []})
        return json.dumps({"read_trace": {"task_id": msg["task_id"], "offset": 0}, "notes": "Checked"})

    finalized = set()
    search = setup("HQA", "ACE", tmp_path, pool=ReceiptedPool(respond))
    search.run(validation=True)
    assert len(finalized) == 10
    assert read_json(tmp_path / "ace/0001/update.json")["result"] == "abstained"
