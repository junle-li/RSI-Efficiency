"""Shared search budgets, fresh measurements and held-out selection boundary."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict
from functools import cached_property
from pathlib import Path
from random import Random
from shutil import rmtree
from threading import Lock
from time import time
from typing import Literal

from rsi_efficiency.api import ApiFailure, ApiPool, CellGate, CellStopped
from rsi_efficiency.api.receipts import reflection_receipt
from rsi_efficiency.budget import SearchBudget, SearchClock, SearchStopped
from rsi_efficiency.catalog import TaskRecord, records
from rsi_efficiency.common import atomic_json, digest, read_json
from rsi_efficiency.core import Observation
from rsi_efficiency.episodes import (
    Episodes,
    InvalidCandidate,
    SelectionIncomplete,
    check_execution,
    recover_trajectory,
    register_settlement,
    search_costs,
    settled_observation,
)
from rsi_efficiency.evolution import (
    SCORE_ALLOWANCE,
    Comparison,
    EvolveDecision,
    RoundTasks,
    meets_quality_floor,
)
from rsi_efficiency.evolve_archive import episode_paths, h0_paths, read_observation
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.harnessmm.search import routed_measure, selection_routes
from rsi_efficiency.methods.reflection_context import ContextOverflow, estimate, messages_for
from rsi_efficiency.methods.registry import optimizer
from rsi_efficiency.protocol import Cell, Protocol, SeedPair
from rsi_efficiency.recovery import bind, run_lock
from rsi_efficiency.regrade import publish_search_costs
from rsi_efficiency.selection_baseline import frozen_h0


class Search:
    def __init__(
        self,
        cell: Cell,
        seeds: SeedPair,
        protocol: Protocol,
        pool: ApiPool,
        gate: CellGate,
        episodes: Episodes,
        work: Path,
        window: int,
        checkout_sha256: str = "",
    ) -> None:
        self.checkout_sha256 = checkout_sha256
        self.cell = cell
        self.seeds = seeds
        self.protocol = protocol
        self.config = protocol.benchmarks[cell.benchmark]
        self.improver_max_output_tokens = protocol.improver_max_output_tokens[cell.method]
        self.pool = pool
        self.gate = gate
        self.episodes = episodes
        self.work = work
        self.window = window
        self.rng = Random(seeds.search)
        self.train = records(cell.benchmark, "evolve")
        self.selection = records(cell.benchmark, "selection")
        self.budget = SearchBudget(protocol.budget)
        self.improver_lock = Lock()
        self.reflection_number = 0
        self.cursor = {}
        self.ace_reply_sources: list[Path] = []
        self.reply_counts = Counter()
        self.reflection_scope = ""
        self.counted_replies = set()
        self.dispatched = set()
        self.recovered_invalid = {}
        self.evolve_calls = Counter()
        self.evolve_request = None
        self.recovering = False
        self.measurements: dict[str, Measurement] = {}
        self.finalists: dict[str, Candidate] = {}
        self.measured: set[str] = set()
        self.rounds = 0
        self.no_improvement = 0
        self.validation = False
        self.validation_rounds = 1
        self.evolve_paths: dict[tuple[str, str], Path] = {}
        self.selection_paths: dict[tuple[str, str], Path] = {}
        self.settlement_signatures = {}
        self.selection_routes: dict[str, dict[str, str]] = {}
        self.phase = "evolve"
        self.best = H0
        self.batch_number = max(
            (int(p.name.split("-", 1)[0]) for p in (work / "measurements").glob("[0-9]*-*") if p.is_dir()),
            default=0,
        )
        self.batch_lock = Lock()
        self.stop_reason = "method_complete"
        self.record = {}
        self.prior_evaluation_tokens = 0
        self.prior_confirmed_tokens = 0

    def restore_round(self) -> None:
        clock = self.work / "search-clock.json"
        if clock.is_file():
            self.restore_timing(self.work, 0.0, clock.stat().st_mtime)
        self.save_timing()
        # Reconstruct paid replies from the last committed budget plus the open round.
        self.budget.improver_tokens = 0
        self.counted_replies.clear()
        self.reply_counts.clear()
        path = self.work / "checkpoint.json"
        if path.is_file():
            saved = read_json(path)
            protocol = asdict(self.protocol)
            accepted_protocols = {digest(protocol)}
            if self.cell.method in ("AFlow", "RRSI") and protocol.pop("reflection_context_window") == 850_000:
                accepted_protocols.add(digest(protocol))  # Old completed rounds are reconstructed by the method.
            if (saved["binding"] != self.measurement_binding() or saved["validation"] != self.validation
                    or saved["cell"] != asdict(self.cell) or saved["seeds"] != asdict(self.seeds)
                    or saved["protocol_sha256"] not in accepted_protocols):
                raise ValueError("Evolve checkpoint configuration differs")
            self.rounds = saved["rounds"]
            self.no_improvement = saved["no_improvement"]
            finalists = [Candidate(**item) for item in saved["finalists"]]
            self.finalists = {c.id: c for c in finalists}
            self.budget.proposals.update(saved["proposals"])
            self.measured.update(saved["measured"])
            self.budget.improver_tokens = saved["improver_tokens"]
            self.reflection_number = saved["reflection_number"]
            version, state, gaussian = saved["rng"]
            self.rng.setstate((version, tuple(state), gaussian))
            self.cursor = saved["method_state"]
            if saved["round_record"] is not None:
                bind(self.work / "rounds" / f"{self.rounds:04d}.json", saved["round_record"])
        for folder in (self.work / "current").glob("[0-9]*"):
            if folder.is_dir() and int(folder.name) <= self.rounds:
                self.clear_stage(folder)
        current = self.work / "current" / f"{self.rounds + 1:04d}"
        method_folder = self.work / self.cell.method.lower() / current.name
        for entry in current.glob("reply-*.json"):
            journal = read_json(entry)
            if self.cell.method in ("AFlow", "RRSI") and "context_budget" not in journal and not (
                method_folder / "evidence.json"
            ).is_file():
                finalized = ((method_folder / "proposal.json").is_file() if self.cell.method == "AFlow" else
                             (current / "reviewed.json").is_file() and read_json(current / "reviewed.json")["next_variant"] == 2)
                if not finalized:
                    raise ValueError(f"Legacy unfinished {self.cell.method} round {current.name} lacks frozen evidence "
                                     f"and read state for {entry.name}; resume that round with its original checkout")
            number = journal["number"]
            self.reflection_number = max(number, self.reflection_number)
            audit = self.work / "reflection" / f"{number:06d}.json"
            if audit.exists() and "response" in (reply := reflection_receipt(audit, recover_reply=True)):
                self._audit_context(audit, reply, journal)
                self.budget.improver_tokens += reply["counted_total_tokens"]
                self.counted_replies.add(number)
        sources = self.work / "cost-sources.json"
        if sources.exists():
            for source in read_json(sources):
                self.restore_evolve(Path(source))
        self.restore_evolve(self.work)

    def check_round(self) -> None:
        self.gate.check()
        if self.validation and self.rounds >= self.validation_rounds:
            raise SearchStopped("validation_round")
        self.budget.check_proposal()
        if self.no_improvement >= self.protocol.budget.no_improvement_rounds:
            raise SearchStopped("no_improvement")

    def finish_round(self, improved: bool) -> None:
        self.gate.check()
        self.rounds += 1
        self.no_improvement = 0 if improved else self.no_improvement + 1
        record = {
            "improved": improved, "consecutive_no_improvement": self.no_improvement,
            "unique_proposals": len(self.budget.proposals), "measured_proposals": len(self.measured),
        }
        self.save_checkpoint(record)
        atomic_json(self.work / "rounds" / f"{self.rounds:04d}.json", record)
        stage = self.work / "current" / f"{self.rounds:04d}"
        if stage.is_dir():
            self.clear_stage(stage)
        self.reply_counts.clear()
        self.counted_replies.clear()
        self.recovered_invalid.clear()
        self.evolve_calls.clear()

    def clear_stage(self, stage: Path) -> None:
        for entry in stage.glob("reply-*.json"):
            number = read_json(entry)["number"]
            audit = self.work / "reflection" / f"{number:06d}.json"
            if audit.exists() and "response" in (receipt := read_json(audit)):
                del receipt["response"]
                atomic_json(audit, receipt)
        rmtree(stage)

    def save_checkpoint(self, record: dict | None) -> None:
        # The round outcome, method state, RNG and admission counters commit together.
        atomic_json(self.work / "checkpoint.json", {
            "binding": self.measurement_binding(), "validation": self.validation,
            "cell": asdict(self.cell), "seeds": asdict(self.seeds), "protocol_sha256": digest(asdict(self.protocol)),
            "rounds": self.rounds, "no_improvement": self.no_improvement, "round_record": record,
            "proposals": sorted(self.budget.proposals), "measured": sorted(self.measured),
            "finalists": [asdict(c) for c in self.finalists.values()], "method_state": self.cursor,
            "reflection_number": self.reflection_number, "improver_tokens": self.budget.improver_tokens,
            "rng": self.rng.getstate(),
        })

    def round_tasks(self, number: int) -> RoundTasks:
        batch = RoundTasks.draw(self.train, self.seeds.search, number, self.protocol.evolve)
        bind(
            self.work / "samples" / f"{number:04d}.json",
            {
                "round": number,
                "search_seed": self.seeds.search,
                "execution_seed": self.seeds.test,
                "n": [r.task_id for r in batch.n],
                "m": [r.task_id for r in batch.m],
            },
        )
        return batch

    @cached_property
    def archive_paths(self) -> dict[str, Path]:
        return h0_paths(
            self.cell.benchmark, self.seeds, self.protocol, audit_path=self.work / "evolve-h0.json",
            checkout_sha256=self.checkout_sha256,
        )

    def evolve(self, candidate: Candidate, tasks: Sequence[TaskRecord]) -> Measurement:
        if any(r.split != "evolve" or r.benchmark != self.cell.benchmark for r in tasks):
            raise ValueError("Evolve feedback requires evolve tasks from the current benchmark")
        candidate_id = candidate.id
        # The same parent can fail on one variant and be tried again on another.
        # Replay that failure only at its original point in the round.
        request = digest([candidate_id, [task.task_id for task in tasks]])
        self.evolve_calls[request] += 1
        self.evolve_request = f"{request}-{self.evolve_calls[request]}"
        if (error := self.recovered_invalid.get(self.evolve_request)) is not None:
            raise InvalidCandidate(error["error"], candidate_id=candidate_id, task_id=error["task_id"])
        archived = self.archive_paths if candidate == H0 else {}
        paths = {
            r.task_id: archived.get(r.task_id) or self.evolve_paths.get((candidate_id, r.task_id))
            for r in tasks
        }
        missing = [r for r in tasks if paths[r.task_id] is None]
        observed = {
            r.task_id: (
                read_observation(path, r, self.seeds.test) if r.task_id in archived
                else self._completed(candidate_id, r, path, capture=True)
            )
            for r in tasks
            if (path := paths[r.task_id]) is not None
        }
        if archived:
            # The source archive lives outside this run. Bind exactly the scores and
            # public evidence actually consumed by the optimizer.
            audit = self.work / "evolve-h0-rows.json"
            known = read_json(audit) if audit.exists() else {}
            changed = False
            for key, obs in observed.items():
                if key in archived:
                    sha = digest([asdict(obs.trial), obs.trace])
                    if key in known and known[key] != sha:
                        raise ValueError(f"Previously consumed evolve H0 result changed for {key}")
                    if key not in known:
                        known[key] = sha
                        changed = True
            if changed:
                atomic_json(audit, known)
        if missing:
            result = self.observe(candidate, missing)
            observed.update((obs.trial.task_id, obs) for obs in result.observations)
        if observed and candidate_id in self.budget.proposals:
            self.measured.add(candidate_id)
        return Measurement(candidate, [observed[r.task_id] for r in tasks])

    def measurement_binding(self) -> str:
        return digest([
            asdict(self.config), self.protocol.task_model, self.protocol.task_reasoning_effort,
            self.protocol.task_thinking_slots, self.protocol.protocol, self.seeds.test, self.checkout_sha256,
        ])

    def save_timing(self, *, running: bool = True) -> None:
        atomic_json(self.work / "search-clock.json", asdict(SearchClock(
            self.measurement_binding(), self.budget.elapsed, time(), running,
        )))

    def restore_timing(self, work: Path, seconds: float, wall_timestamp: float) -> None:
        snapshot = work / "search-clock.json"
        end = work / "search.json"
        clock = SearchClock(**read_json(snapshot)) if snapshot.is_file() else None
        if clock is not None and clock.binding != self.measurement_binding():
            raise ValueError("Search timing configuration differs")
        if clock is not None:
            seconds = max(seconds, clock.search_seconds)
        if clock is not None and clock.running or clock is None and not end.is_file():
            # Use the last durable activity, never the time at which recovery
            # starts: hours spent with the process stopped are not search time.
            patterns = (
                "reflection/*.json", "proposals/*.json", "rounds/*.json", "shortlist.json",
                "measurements/*/batch.json", "measurements/*/*/result.json",
                "measurements/*/*/grading-request.json", "measurements/*/*/integrity-failure.json",
                "measurements/*/*/attempts/*/api.json", "measurements/*/*/grading/*/*/api.json",
            )
            stamp = clock.wall_timestamp if clock is not None else wall_timestamp
            elapsed = clock.search_seconds if clock is not None else seconds
            latest = max((p.stat().st_mtime for pattern in patterns for p in work.glob(pattern)), default=stamp)
            seconds = max(seconds, elapsed + max(0.0, latest - stamp))
        if end.is_file():
            seconds = max(seconds, read_json(end)["search_seconds"])
        self.budget.restore_elapsed(seconds)

    def _check_episode(self, candidate_id: str, task: TaskRecord, path: Path) -> None:
        binding = path / "episode.json"
        grading = path / "grading-request.json"
        requests = [read_json(binding)] if binding.is_file() else []
        if grading.is_file():
            requests.append(read_json(grading)["request"])
        # Older results without episode bindings are bound by their batch manifest.
        for request in requests:
            if (
                request.get("deployed_candidate", Candidate(**request["candidate"]).id) != candidate_id
                or TaskRecord.parse(request["record"]) != task or request["seed"] != self.seeds.test
                or request["config"] != asdict(self.config) or request["model"] != self.protocol.task_model
                or "measurement_binding" in request and request["measurement_binding"] != self.measurement_binding()
            ):
                raise ValueError(f"Episode binding mismatch at {path}")
            check_execution(path, request, task, self.seeds.test)

    def _completed(self, candidate_id: str, task: TaskRecord, path: Path, *, capture: bool) -> Observation:
        self._check_episode(candidate_id, task, path)
        if (path / "integrity-failure.json").is_file():
            raise GradingIssue("integrity_failed", f"Recorded replay integrity failure: {path}")
        grading = path / "grading-request.json"
        prepared = task.benchmark == "TAU" and not (path / "result.json").is_file() and (
            any(path.glob("attempts/*/grade-ready.json")) or any(path.glob("attempts/*/trajectory.json"))
        )
        if grading.is_file() or prepared:
            source = path.parents[2]
            guard = nullcontext()
            if source.resolve() != self.work.resolve() and source.name == "search" and len(source.parents) >= 4:
                root = source.parents[3]
                if (root / "run.json").exists() or (root / "provenance.json").exists():
                    guard = run_lock(root)
            with guard:
                self.save_timing()
                try:
                    if not (path / "result.json").is_file():
                        if not grading.is_file():
                            recover_trajectory(path)
                        self.episodes.regrade(path)
                finally:
                    publish_search_costs(source)
                    self.save_timing()
        observation = settled_observation(path, task, self.seeds.test, capture)
        register_settlement(self.settlement_signatures, (task.split, candidate_id, task.task_id), path, observation.trial)
        paths = self.evolve_paths if task.split == "evolve" else self.selection_paths
        paths[candidate_id, task.task_id] = path
        return observation

    def _index_episode(self, candidate_id: str, task: TaskRecord, path: Path) -> None:
        dispatched = any(p.is_dir() for p in (path / "attempts").glob("*"))
        outcome = any((path / name).is_file() for name in ("result.json", "grading-request.json", "integrity-failure.json"))
        if task.benchmark == "TAU" and not outcome and (any(path.glob("attempts/*/trajectory.json"))
                or any(path.glob("attempts/*/grade-ready.json"))):
            outcome = True
        if dispatched and task.split == "evolve":
            self.dispatched.add(candidate_id)
        if not dispatched and not outcome:
            return
        self._check_episode(candidate_id, task, path)
        if task.split == "evolve" and candidate_id in self.budget.proposals and dispatched:
            self.measured.add(candidate_id)
        if not outcome:
            return
        paths = self.evolve_paths if task.split == "evolve" else self.selection_paths
        # A pending or failed grade owns this execution identity just as a score
        # does. It must never be replaced by dispatching a new conversation.
        paths.setdefault((candidate_id, task.task_id), path)
        if (path / "result.json").is_file():
            observation = settled_observation(path, task, self.seeds.test, False)
            register_settlement(self.settlement_signatures, (task.split, candidate_id, task.task_id), path,
                                observation.trial)

    def restore_evolve(self, work: Path) -> None:
        self._restore_measurements(work, "evolve")

    def restore_selection(self, work: Path) -> None:
        self._restore_measurements(work, "selection")

    def _restore_measurements(self, work: Path, split: Literal["evolve", "selection"]) -> None:
        tasks = {r.task_id: r for r in (self.train if split == "evolve" else self.selection)}
        # Preserve dispatch order even if an earlier batch manifest is absent.
        # A later score must not replace an earlier unresolved TAU trajectory.
        for folder in sorted((work / "measurements").glob(f"*-{split}-*")):
            manifest = folder / "batch.json"
            if manifest.is_file():
                batch = read_json(manifest)
                if batch["execution_seed"] != self.seeds.test:
                    raise ValueError(f"Cannot reuse a different execution seed at {manifest}")
                if "binding" in batch and batch["binding"] != self.measurement_binding():
                    raise ValueError(f"Measurement configuration mismatch at {manifest}")
                rows = [tasks[key] for key in batch["tasks"]]
                assignments = episode_paths(folder, rows)
                for key, path in assignments.items():
                    self._index_episode(batch["candidate"], tasks[key], path)
                    invalid = path / "invalid-candidate.json"
                    if (work == self.work and split == "evolve" and self.cell.method in {"AFlow", "RRSI"}
                            and batch.get("round") == self.rounds + 1 and batch.get("operation") and invalid.is_file()):
                        self.recovered_invalid.setdefault(batch["operation"], read_json(invalid))
                canonical = set(assignments.values())
                for result in sorted(folder.glob("*/result.json")):
                    if result.parent not in canonical:
                        key = read_json(result)["task_id"]
                        if key not in assignments:
                            raise GradingIssue("integrity_failed", f"Unassigned task in {result}")
                        self._index_episode(batch["candidate"], tasks[key], result.parent)
                continue
            # The per-episode binding survives without a batch manifest.
            for path in sorted(folder.iterdir()):
                if not path.is_dir():
                    continue
                if (path / "episode.json").is_file():
                    request = read_json(path / "episode.json")
                elif (path / "grading-request.json").is_file():
                    request = read_json(path / "grading-request.json")["request"]
                else:
                    if any(path.glob("attempts/*/trajectory.json")) or any(path.glob("attempts/*/grade-ready.json")):
                        raise GradingIssue("integrity_failed", f"Unbound TAU execution: {path}")
                    continue
                task = TaskRecord.parse(request["record"])
                if task != tasks[task.task_id]:
                    raise ValueError(f"Episode task differs from the frozen assignment at {path}")
                self._index_episode(request.get("deployed_candidate", Candidate(**request["candidate"]).id), task, path)

    def parent_evidence(self, parent: Candidate, tasks: Sequence[TaskRecord]) -> Measurement:
        try:
            return self.evolve(parent, tasks)
        except InvalidCandidate as error:
            raise error.paired("parent", "n") from error

    def compare(
        self, parent: Candidate, child: Candidate, tasks: Sequence[TaskRecord], *, stage: Literal["n", "m"]
    ) -> Comparison:
        def measure(candidate: Candidate, role: Literal["h0", "parent", "child"]) -> Measurement:
            try:
                return self.evolve(candidate, tasks)
            except InvalidCandidate as error:
                raise error.paired(role, stage) from error

        baseline = measure(H0, "parent" if parent == H0 else "h0")
        before = baseline if parent == H0 else measure(parent, "parent")
        return Comparison(baseline, before, measure(child, "child"))

    def evaluate(self, parent: Candidate, child: Candidate, batch: RoundTasks) -> EvolveDecision:
        n = self.compare(parent, child, batch.n, stage="n")
        m = self.compare(parent, child, batch.m, stage="m") if n.screen_passed else None
        decision = EvolveDecision(n, m, n.combine(m) if m is not None else None)
        atomic_json(
            self.work / "decisions" / f"{self.rounds + 1:04d}.json",
            {
                "parent": parent.id,
                "candidate": child.id,
                **decision.record(),
            },
        )
        return decision

    def nominate(self, candidate: Candidate) -> None:
        self.finalists[candidate.id] = candidate
        atomic_json(self.work / "nominees.json", [asdict(c) for c in self.finalists.values()])

    def reflection_window(self, temperature):
        windows = [self.protocol.reflection_context_window]
        windows.extend(limit for limit, default_only in getattr(self.pool, "context_limits", ())
                       if temperature == 1 or not default_only)
        return min(windows)

    def reflection_estimate(self, messages, output, temperature):
        return estimate(messages, self.reflection_window(temperature), output)

    def reflection_fits(self, prompt, system=None, *, temperature=1.0):
        return self.reflection_estimate(messages_for(prompt, system), self.improver_max_output_tokens, temperature).fits

    @staticmethod
    def _audit_context(path, receipt, journal, prompt_tokens=None):
        if "context_budget" not in journal:
            return
        calls = (call for attempt in reversed(receipt.get("attempts", [])) for call in reversed(attempt["calls"])
                 if call["status"] == "completed")
        call = next(calls, {})
        usage = call.get("prompt_tokens", prompt_tokens)
        if usage is None:
            usage = receipt.get("context_budget", {}).get("usage_prompt_tokens")
        context = {**journal["context_budget"], "usage_prompt_tokens": usage}
        if receipt.get("context_budget") != context or receipt.get("scope") != journal["scope"]:
            atomic_json(path, {**receipt, "context_budget": context, "scope": journal["scope"]})

    def improve(
        self,
        content: str | list[dict],
        *,
        system: str | None = None,
        temperature: float = 1.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
        scope: str | None = None,
    ) -> str:
        text, _ = self.improve_with_usage(
            content, system=system, temperature=temperature, json_mode=json_mode, max_tokens=max_tokens, scope=scope
        )
        return text

    def improve_with_usage(
        self,
        content: str | list[dict],
        *,
        system: str | None = None,
        temperature: float = 1.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
        scope: str | None = None,
    ) -> tuple[str, int]:
        messages = [{"role": "user", "content": content}] if isinstance(content, str) else list(content)
        if system:
            messages.insert(0, {"role": "system", "content": system})
        parameters = {
            "temperature": temperature,
            "top_p": 1,
            "max_tokens": (
                self.improver_max_output_tokens
                if max_tokens is None
                else min(max_tokens, self.improver_max_output_tokens)
            ),
            "seed": self.seeds.search,
        }
        if json_mode:
            parameters["response_format"] = {"type": "json_object"}
        with self.improver_lock:
            request_id = digest([messages, parameters, self.protocol.improver_efforts[self.cell.method]])
            stage = self.work / "current" / f"{self.rounds + 1:04d}"
            key = digest([scope or self.reflection_scope, request_id])
            self.reply_counts[key] += 1
            step = stage / f"reply-{key}-{self.reply_counts[key]}.json"
            prior = read_json(step) if step.is_file() else {}
            number = prior.get("number", self.reflection_number + 1)
            audit = self.work / "reflection" / f"{number:06d}.json"
            previous = reflection_receipt(audit, recover_reply=True) if prior and audit.is_file() else {}
            if "response" in previous:
                if previous["request_sha256"] != request_id:
                    raise ValueError("Saved Reflection request differs")
                tokens = previous["counted_total_tokens"]
                if number not in self.counted_replies:
                    self.budget.improver_tokens += tokens
                    self.counted_replies.add(number)
                self._audit_context(audit, previous, prior)
                bind(self.work / "reflection-reuse" / f"{stage.name}-{step.name}", {"round": self.rounds + 1, "number": number,
                     "request_sha256": request_id, "scope": scope or self.reflection_scope, "new_dispatches": 0})
                return previous["response"], tokens
            # A new-directory ACE checkpoint already includes these settled requests in its budget.
            for source in self.ace_reply_sources:
                origin = source / step.relative_to(self.work)
                if origin.is_file():
                    saved = read_json(origin)
                    receipt_path = source / "reflection" / f"{saved['number']:06d}.json"
                    receipt = reflection_receipt(receipt_path, recover_reply=True) if receipt_path.is_file() else {}
                    if "response" in receipt:
                        if receipt["request_sha256"] != request_id:
                            raise ValueError("ACE checkpoint Reflection request or budget differs")
                        bind(self.work / "reflection-reuse" / f"{stage.name}-{step.name}", {"round": self.rounds + 1,
                             "source": str(source), "number": saved["number"], "request_sha256": request_id,
                             "scope": scope or self.reflection_scope, "new_dispatches": 0})
                        return receipt["response"], receipt["counted_total_tokens"]
            journal = {}
            if self.cell.method in ("AFlow", "RRSI", "ACE", "HarnessMM"):
                budget = self.reflection_estimate(messages, parameters["max_tokens"], temperature)
                journal = {"context_budget": budget.record(), "scope": scope or self.reflection_scope}
            if journal and not budget.fits:
                atomic_json(self.work / "context-errors" / f"{self.rounds + 1:04d}-{key}.json", {
                    **journal, "request_sha256": request_id, "new_dispatches": 0,
                })
                raise ContextOverflow("Reflection input needs pagination before dispatch: minimum exceeds context budget")
            if not prior:
                atomic_json(step, {"number": number, "request_sha256": request_id, **journal})
            self.reflection_number = max(number, self.reflection_number)
            try:
                reply = self.pool.reflect(
                    self.gate, messages, parameters, self.gate.check,
                    reasoning=self.protocol.improver_efforts[self.cell.method], audit_path=audit,
                )
            except Exception:
                if journal and audit.is_file():
                    self._audit_context(audit, read_json(audit), journal)
                raise
            body = reply.data["choices"][0]["message"].get("content") or ""
            saved = read_json(audit) if audit.is_file() else {}
            if "response" not in saved:
                saved.update(request_sha256=request_id, response=body, counted_total_tokens=reply.total_tokens)
                atomic_json(audit, saved)
            if journal:
                self._audit_context(audit, saved, journal, reply.data.get("usage", {}).get("prompt_tokens"))
            self.counted_replies.add(number)
            self.budget.improver_tokens += reply.total_tokens
        return body, reply.total_tokens

    def observe(
        self,
        candidate: Candidate,
        tasks: Sequence[TaskRecord],
        label: str = "evolve",
        *,
        capture: bool = True,
    ) -> Measurement:
        if label not in {"evolve", "selection"} or any(
            row.split != label or row.benchmark != self.cell.benchmark for row in tasks
        ):
            raise PermissionError("Search batch differs from the requested split or benchmark")
        self.gate.check()
        with self.batch_lock:
            self.batch_number += 1
            number = self.batch_number
        folder = self.work / "measurements" / f"{number:06d}-{label}-{candidate.id[:12]}"
        atomic_json(
            folder / "batch.json",
            {
                "candidate": candidate.id,
                "tasks": [r.task_id for r in tasks],
                "round": self.rounds + 1,
                "operation": self.evolve_request if label == "evolve" else None,
                "execution_seed": self.seeds.test,
                "binding": self.measurement_binding(),
            },
        )
        self.save_timing()
        def completed(row: TaskRecord, path: Path, observation: Observation) -> None:
            self._completed(candidate.id, row, path, capture=capture)
            self.save_timing()

        try:
            observations = self.episodes.batch(
                tasks,
                self.config,
                candidate,
                folder,
                self.seeds.test,
                self.gate,
                self.gate.check,
                capture,
                self.window,
                continue_invalid=label == "selection",
                completed=completed,
                measurement_binding=self.measurement_binding(),
            )
        finally:
            # Also discover completed siblings drained after a failing future.
            for row, path in zip(tasks, episode_paths(folder, tasks).values(), strict=True):
                self._index_episode(candidate.id, row, path)
            # Even an interrupted candidate can already have dispatched native attempts.
            if (
                label == "evolve"
                and candidate.id in self.budget.proposals
                and candidate.id not in self.measured
                and any(folder.glob("*/attempts/*"))
            ):
                self.measured.add(candidate.id)
            self.save_timing()
        for row, obs in zip(tasks, observations, strict=True):
            if (obs.trial.task_id, obs.trial.seed) != (row.task_id, self.seeds.test):
                raise ValueError(f"Unpaired observation in {folder}")
        if label == "evolve":
            self.evolve_paths.update(
                ((candidate.id, k), path) for k, path in episode_paths(folder, tasks).items()
            )
        measured = Measurement(candidate, observations)
        atomic_json(
            folder / "summary.json",
            measured.record(roles=self.cell.benchmark == "TAU" and self.cell.method in ("GEPA-P", "ACE")),
        )
        return measured

    @property
    def baseline(self) -> Measurement:
        return self.measurements[H0.id]

    @property
    def min_quality(self) -> float:
        return (self.baseline.score - SCORE_ALLOWANCE) / len(self.selection)

    def select(self, candidate: Candidate) -> Measurement:
        if candidate.id in self.measurements:
            return self.measurements[candidate.id]

        def measure(arm: Candidate, tasks: Sequence[TaskRecord]) -> Measurement:
            observed = {
                row.task_id: self._completed(arm.id, row, path, capture=False)
                for row in tasks if (path := self.selection_paths.get((arm.id, row.task_id))) is not None
            }
            missing = [row for row in tasks if row.task_id not in observed]
            if missing:
                result = self.observe(arm, missing, "selection", capture=False)
                observed.update((obs.trial.task_id, obs) for obs in result.observations)
            return Measurement(arm, [observed[row.task_id] for row in tasks])

        if candidate.method == "HarnessMM" and "policy" in candidate.definition:
            routes = self._selection_routes(candidate)
            result, ledger = routed_measure(
                candidate.definition["policy"], self.selection, self.baseline, measure, routes=routes,
            )
            atomic_json(self.work / "selection-pairs" / (candidate.id + ".json"), ledger)
        else:
            result = measure(candidate, self.selection)
        if any(
            (row.task_id, self.seeds.test) != (obs.trial.task_id, obs.trial.seed)
            for row, obs in zip(self.selection, result.observations, strict=True)
        ):
            raise ValueError("Selection task or execution seed differs from the frozen assignment")
        self.measurements[candidate.id] = result
        if candidate != H0 and meets_quality_floor(result, self.baseline):
            previous = self.measurements[self.best.id]
            tokens = result.total_tokens
            if tokens <= self.baseline.total_tokens and (
                self.best == H0 or (tokens, -result.score) < (previous.total_tokens, -previous.score)
            ):
                self.best = candidate
        return result

    def _selection_routes(self, candidate: Candidate) -> dict[str, str]:
        if candidate.id not in self.selection_routes:
            routes = (
                selection_routes(candidate.definition["policy"], self.selection)
                if candidate.method == "HarnessMM" and "policy" in candidate.definition
                else {row.task_id: candidate.id for row in self.selection}
            )
            self.selection_routes[candidate.id] = routes
            bind(self.work / "selection-routes" / (candidate.id + ".json"), routes)
        return self.selection_routes[candidate.id]

    def _selection_missing(self, candidate: Candidate) -> list[str]:
        routes = self.selection_routes[candidate.id]
        missing = []
        for task_id, identity in routes.items():
            if identity in self.measurements:
                continue
            path = self.selection_paths.get((identity, task_id))
            if path is None or not (path / "result.json").is_file() or (path / "integrity-failure.json").is_file():
                missing.append(task_id)
        return missing

    def propose(self, candidate: Candidate) -> bool:
        admitted = self.budget.admit(candidate.id)
        if admitted:
            if candidate.id in self.dispatched:
                self.measured.add(candidate.id)
            atomic_json(
                self.work / "proposals" / f"{len(self.budget.proposals):04d}-{candidate.id[:12]}.json",
                asdict(candidate),
            )
        return admitted

    def reject(self, candidate: Candidate, error: InvalidCandidate | ValueError) -> None:
        atomic_json(
            self.work / "rejections" / f"{candidate.id}.json",
            error.record() if isinstance(error, InvalidCandidate) else {"candidate": candidate.id, "error": str(error)},
        )

    def _deploy(self) -> Candidate:
        self.phase = "selection"
        invalid: dict[str, dict] = {}
        for candidate in ([H0, *self.finalists.values()] if self.finalists else []):
            self._selection_routes(candidate)
        try:
            if self.finalists:
                baseline = None if any(key[0] == H0.id for key in self.selection_paths) else frozen_h0(self)
                if baseline is None:
                    if self.recovering and (self.work / "selection-h0.json").is_file():
                        raise SelectionIncomplete("Previously bound selection H0 is unavailable")
                    self.select(H0)
                else:
                    self.measurements[H0.id] = baseline
            for candidate in self.finalists.values():
                try:
                    self.select(candidate)
                except InvalidCandidate as error:
                    self.reject(candidate, error)
                    invalid[candidate.id] = error.record()
        finally:
            atomic_json(self.work / "selection-state.json", {
                "phase": "selection",
                "candidates": list(self.finalists),
                "completed": list(self.measurements),
                "errors": invalid,
                "missing": {
                    c.id: self._selection_missing(c)
                    for c in ([H0, *self.finalists.values()] if self.finalists else [])
                    if c.id not in self.measurements
                },
            })
        if any(key not in self.measurements for key in self.finalists):
            raise SelectionIncomplete("Frozen selection has unresolved candidate errors or missing scores")
        selected = self.best
        if self.best == H0 and self.finalists:
            measured = [self.measurements[key] for key in self.finalists]
            baseline_score = self.baseline.score
            nonnegative = [m for m in measured if m.score >= baseline_score]
            if nonnegative:
                selected = min(nonnegative, key=lambda m: (m.total_tokens, -m.score)).candidate
            else:
                selected = min(measured, key=lambda m: (-m.score, m.total_tokens)).candidate
        atomic_json(
            self.work / "deployment.json",
            {
                "selection_tasks": len(self.selection),
                "quality_floor": self.min_quality if self.finalists else None,
                "invalid_candidates": invalid,
                "minimum_total_quality": self.baseline.score - SCORE_ALLOWANCE if self.finalists else None,
                "measurements": [
                    {**m.record(roles=self.cell.benchmark == "TAU"), "total_quality": m.score}
                    for m in self.measurements.values()
                ],
                "selected": selected.id,
                "selection_winner": self.best.id,
                "fallback_h0": self.best == H0,
                "reuse_h0_test": False,
                "binding": self.measurement_binding(),
            },
        )
        self.phase = "deployed"
        state = read_json(self.work / "selection-state.json")
        atomic_json(self.work / "selection-state.json", {**state, "phase": self.phase})
        return selected

    def _require_formal_stop(
        self, *, reason: str, proposals: int, rounds: int, no_improvement: int, validation: bool,
    ) -> None:
        if type(validation) is not bool or validation:
            raise ValueError("Validation shortlist cannot resume formal selection")
        limits = self.protocol.budget
        if (
            any(type(value) is not int or value < 0 for value in (proposals, rounds, no_improvement))
            or proposals > limits.unique_proposals or no_improvement > rounds
        ):
            raise ValueError("Formal selection has inconsistent search counters")
        if not (
            reason == "unique_proposals" and proposals == limits.unique_proposals
            or reason == "no_improvement" and no_improvement >= limits.no_improvement_rounds
        ):
            raise ValueError(
                "Formal selection requires a completed search stopped at the unique-proposal limit "
                "or the consecutive-no-improvement limit"
            )

    def restore_frozen(self, path: Path) -> None:
        frozen = read_json(path)
        if frozen["binding"] != self.measurement_binding():
            raise ValueError("Frozen selection configuration differs")
        candidates = [Candidate(**item) for item in frozen["definitions"]]
        if [c.id for c in candidates] != frozen["candidates"] or any(c.method != self.cell.method for c in candidates):
            raise ValueError("Frozen selection identities or method differ")
        if "cell" in frozen and frozen["cell"] != asdict(self.cell):
            raise ValueError("Frozen selection cell differs")
        proposals = frozen["proposals"]
        if (
            not isinstance(proposals, list) or any(not isinstance(key, str) for key in proposals)
            or len(set(proposals)) != len(proposals) or len(proposals) != frozen["budget"]["unique_proposals"]
        ):
            raise ValueError("Formal selection proposal identities and counter differ")
        self._require_formal_stop(
            reason=frozen["stop_reason"], proposals=len(proposals), rounds=frozen["rounds"],
            no_improvement=frozen["no_improvement"], validation=frozen.get("validation", False),
        )
        self.finalists = {c.id: c for c in candidates}
        self.rounds, self.stop_reason = frozen["rounds"], frozen["stop_reason"]
        self.no_improvement = frozen["no_improvement"]
        self.budget.proposals.update(frozen["proposals"])
        self.measured.update(frozen["measured"])
        self.budget.improver_tokens = frozen["budget"]["improver_tokens"]
        source = path.parent.resolve()
        self.restore_timing(source, frozen["budget"]["search_seconds"], path.stat().st_mtime)
        ledger = source / "cost-sources.json"
        sources = [Path(p).resolve() for p in read_json(ledger)] if ledger.is_file() else []
        sources = list(dict.fromkeys([*sources, source]))
        for folder in sources:
            self.restore_selection(folder)
        atomic_json(self.work / "cost-sources.json", [str(p) for p in sources if p != self.work.resolve()])
        self.phase = "selection"

    def run(
        self, *, validation: bool = False, checkpoint: Path | None = None, validation_rounds: int = 1,
        selection_checkpoint: Path | None = None,
    ) -> Candidate:
        if selection_checkpoint is not None and (validation or checkpoint is not None):
            raise ValueError("Frozen selection resume cannot also resume evolve or validate proposals")
        self.validation = validation
        self.validation_rounds = validation_rounds
        selected = H0
        phase = "evolve"
        try:
            if not (self.work / "search-clock.json").exists():
                self.save_timing()
            optimize = optimizer(self.cell.method)
            try:
                local_shortlist = self.work / "shortlist.json"
                shortlist = local_shortlist if self.recovering and local_shortlist.exists() else selection_checkpoint or local_shortlist
                if self.recovering and (validation or not shortlist.exists()):
                    self.restore_round()
                if shortlist.is_file() and not validation:
                    phase = "selection"
                    self.restore_frozen(shortlist)
                elif selection_checkpoint is not None:
                    raise FileNotFoundError(shortlist)
                elif self.cell.method == "ACE":
                    optimize(self, checkpoint=checkpoint)
                else:
                    optimize(self)
            except SearchStopped as error:
                self.stop_reason = str(error)
            if not validation:
                self._require_formal_stop(
                    reason=self.stop_reason, proposals=len(self.budget.proposals), rounds=self.rounds,
                    no_improvement=self.no_improvement, validation=self.validation,
                )
            atomic_json(
                self.work / "shortlist.json",
                {
                    "candidates": list(self.finalists),
                    "stop_reason": self.stop_reason,
                    "rounds": self.rounds,
                    "definitions": [asdict(c) for c in self.finalists.values()],
                    "binding": self.measurement_binding(),
                    "cell": asdict(self.cell),
                    "validation": self.validation,
                    "no_improvement": self.no_improvement,
                    "proposals": sorted(self.budget.proposals),
                    "measured": sorted(self.measured),
                    "budget": self.budget.record(),
                },
            )
            if not validation:
                phase = "selection"
                self.save_timing()
                deployment = self.work / "deployment.json"
                if self.recovering and deployment.is_file():
                    saved = read_json(deployment)
                    if saved["binding"] != self.measurement_binding():
                        raise ValueError("Deployment binding differs")
                    candidates = {H0.id: H0, **self.finalists}
                    selected = candidates[saved["selected"]]
                    self.best = candidates[saved.get("selection_winner", saved["selected"])]
                    self.phase = "deployed"
                    state = self.work / "selection-state.json"
                    atomic_json(state, {**read_json(state), "phase": self.phase})
                else:
                    selected = self._deploy()
        except ContextOverflow:
            self.stop_reason = "context_budget_error"
            raise
        except SelectionIncomplete:
            self.stop_reason = "selection_incomplete"
            raise
        except GradingIssue as error:
            self.stop_reason = error.status
            raise
        except (ApiFailure, CellStopped):
            self.stop_reason = "api_failed"
            raise
        except Exception:
            self.stop_reason = "failed"
            raise
        finally:
            self.save_timing(running=False)
            self.record = self.budget.record()
            if self.stop_reason in {"api_failed", "failed", "context_budget_error", "pending_evaluation", "integrity_failed", "selection_incomplete"}:
                self.record["interrupted_phase"] = phase
                if phase == "evolve":
                    self.record["incomplete_round"] = self.rounds + 1
            self.record.update(
                measured_proposals=len(self.measured),
                nominated_candidates=len(self.finalists),
                completed_rounds=self.rounds,
                consecutive_no_improvement=self.no_improvement,
            )
            integrity_error = None
            try:
                self.record.update(search_costs(self.work))
            except GradingIssue as error:
                integrity_error = error
                self.stop_reason = error.status
                self.record.update(search_costs(self.work, confirmed_only=True), evaluation_total_tokens=None,
                                   interrupted_phase=phase, detail=str(error))
            self.record["phase"] = self.phase
            atomic_json(
                self.work / "search.json",
                {
                    **self.record,
                    "stop_reason": self.stop_reason,
                    "best_candidate": self.best.id if (self.work / "deployment.json").exists() else None,
                },
            )
            if integrity_error is not None:
                raise integrity_error
        return selected
