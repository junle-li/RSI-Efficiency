"""RRSI multi-role harness search on paired evolve tasks."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import asdict, dataclass
from difflib import unified_diff
from functools import partial
from itertools import count
from pathlib import Path
from typing import Sequence

from rsi_efficiency.catalog import TaskRecord
from rsi_efficiency.common import ROOT, atomic_json, digest, read_json
from rsi_efficiency.episodes import InvalidCandidate
from rsi_efficiency.evolution import EVOLVE_GATE_GUIDANCE, Comparison, RoundTasks
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.reflection_context import ContextPages
from rsi_efficiency.methods.rrsi import history
from rsi_efficiency.methods.rrsi.evidence import Evidence, Trace, attribution
from rsi_efficiency.methods.rrsi.policy_worker import (
    allowed_path,
    bundle_files,
    changed_targets,
    fields_for,
    interfaces,
    read_policy,
)
from rsi_efficiency.recovery import bind
from rsi_efficiency.search import Search


@dataclass(frozen=True)
class Schedule:
    variants: int
    repair_rounds: int
    w: int


@dataclass(frozen=True)
class Turns:
    analyst: int
    digester_per_assignment: int
    digests_per_round: int
    proposer_per_variant: int
    repair_per_variant: int
    critic_per_review: int


@dataclass(frozen=True)
class PublicDomain:
    briefs: dict[str, str]
    stages: tuple[str, ...]
    reachable: tuple[str, ...]
    source_exts = {".json", ".py", ".md"}
    critic_patterns = [(r"\btask-[0-9a-f]{12}\b", "an internal evolve alias occurs in the candidate source")]

    def render_trace(self, episode: Trace, detail=False):
        return "\n".join([episode.header(), *episode.lines(detail)])


def _source_diff(old: dict[str, str], new: dict[str, str]) -> str:
    return "\n".join(
        line
        for name in sorted(old.keys() | new.keys())
        for line in unified_diff(
            old.get(name, "").splitlines(),
            new.get(name, "").splitlines(),
            fromfile=f"a/{name}",
            tofile=f"b/{name}",
            lineterm="",
        )
    )


def _revision_source(workspace: Path, stages, bench) -> dict[str, str]:
    # A rejected draft can contain invalid JSON and must still be available for repair.
    files = {}
    for path in sorted(workspace.rglob("*")):
        if path.is_symlink():
            raise ValueError("RRSI revision source contains a link")
        if path.is_file():
            name = path.relative_to(workspace).as_posix()
            if not allowed_path(name, stages, bench):
                raise ValueError(f"Unexpected RRSI revision source {name}")
            files[name] = path.read_text()
    return files


def _restore_revision(workspace: Path, files: dict[str, str], stages, bench) -> None:
    if any(not allowed_path(name, stages, bench) for name in files):
        raise ValueError("Invalid RRSI revision source path")
    shutil.rmtree(workspace)
    workspace.mkdir()
    for name, body in files.items():
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body)


def _contract(bench: str, stages: tuple[str, ...]) -> tuple[tuple[str, ...], str]:
    fields = {
        f"{stage}.{key}": {"component": part, "default": default, "trigger": condition}
        for stage in stages
        for key, (part, default, condition) in fields_for(bench, stage).items()
    }
    kinds = interfaces(bench)
    reachable = tuple(dict.fromkeys([*(x["component"] for x in fields.values()), *kinds]))
    text = "Editable targets (stage JSON files, instruction at most 1000 characters):\n" + json.dumps(fields)
    if kinds:
        text += (
            '\nOptional components.json: {"version":1,"mechanisms":[...]}. A mechanism has id, '
            "interface and stages. A skill has a select function(view), referenced as "
            '"hooks.py:function", and catalog=[{id,path,description}] with bodies in skills/*.md. '
            'A client_tool has run="tools/name.py:function"; function(view) returns {"context": value}. '
            "Memory has update and read refs to hooks.py; update(view,state) returns an episode-local dict, "
            "read(view,state) returns a list of its keys. Declare mechanism.<id> as the edit target. "
            "Only registered task stages receive a mechanism. The stage instruction and rendered context "
            "are paid on every matching call. All sources are reviewed."
        )
    return reachable, text


@dataclass(frozen=True, slots=True)
class Reviewed:
    candidate: Candidate
    workspace: Path
    record: dict


@dataclass(frozen=True, slots=True)
class Evaluated:
    draft: Reviewed
    comparison: Comparison
    feedback: dict


class Evolution:
    def __init__(self, search: Search):
        self.search = search
        self.bench = search.cell.benchmark
        source = ROOT / "configs/rrsi" / self.bench
        config = read_json(source / "search.json")
        self.turns = Turns(**config["search_turns"])
        self.schedule = Schedule(**config["schedule"])
        self.edit_curve = config["edit_budget_curve"]
        self.workspace = source / "harness"
        stages = tuple(p.stem for p in sorted(self.workspace.glob("*.json")))
        reachable, contract = _contract(self.bench, stages)
        self.domain = PublicDomain(read_json(source / "briefs.json"), stages, reachable)
        self.contract = f"{(source / 'SKILL.md').read_text()}\n{EVOLVE_GATE_GUIDANCE}\n\n{contract}"
        self.patterns = (source / "PATTERNS.md").read_text()

        local = str(ROOT / "external/methods/rrsi")
        if local not in sys.path:
            sys.path.insert(0, local)
        from rrsi import analyst, critic, digester, propose

        self.digest = partial(self._run_digest, digester.digest_task)
        self.analyze = partial(
            self._analyze, analyst.analyze,
            max_turns=self.turns.analyst,
            digest_limit=self.turns.digests_per_round,
        )
        self.load_digests = analyst.load_digests
        self.review = partial(critic.review, max_turns=self.turns.critic_per_review)
        bench = self.bench

        class Workspace(propose.Workspace):
            def _safe(self, rel):
                if not allowed_path(rel, stages, bench):
                    raise ValueError("Only registered harness sources can be edited")
                return super()._safe(rel)

            def delete(self, rel):
                self._safe(rel).unlink()
                return f"OK: deleted {rel}"

        self.propose = partial(propose.propose, workspace=Workspace)
        self.native = read_policy(self.workspace, self.bench, stages)
        self.parent = H0
        self.prior = {}
        self.history = []
        self.scoreboard = []
        self.previous_variants = []
        if state := search.cursor:
            self.parent = Candidate(**state["parent"])
            self.workspace = Path(state["workspace"])
            self.prior = state["prior"]
            if state.get("edit_history_scope") == history.HISTORY_SCOPE and all(
                key in state for key in ("edit_history", "edit_attribution", "previous_variants")
            ):
                self.history = state["edit_history"]
                self.scoreboard = state["edit_attribution"]
                self.previous_variants = state["previous_variants"]
            else:
                for number in range(1, search.rounds + 1):
                    folder = search.work / "rrsi" / f"{number:04d}"
                    try:
                        self.remember(folder, history.legacy_round_entries(folder, number))
                    except KeyError as exc:
                        raise ValueError(f"Cannot reconstruct single-edit feedback: missing {exc} in {folder}") from exc
                # An unfinished round may already have used the old prompt windows.
                # Exact replay requires the history that its role requests actually saw.
                frozen = search.work / "rrsi" / f"{search.rounds + 1:04d}" / "evidence.json"
                if frozen.is_file():
                    evidence = read_json(frozen)
                    if (evidence.get("edit_history_sha256") != digest(history.edit_window(self.history))
                            or evidence.get("attribution_sha256") != digest(self.scoreboard)
                            or evidence.get("analyst_prior", {}).get("previous_variants") != self.previous_variants):
                        raise ValueError(
                            f"Unfinished RRSI round has incompatible frozen edit history at {frozen}. "
                            "Complete that round with its original checkout."
                        )
            if self.parent != H0 and read_policy(self.workspace, self.bench, stages) != self.parent.definition:
                raise ValueError("RRSI parent workspace differs from its committed policy")

    def remember(self, folder, entries):
        edits, attribution_rows, self.previous_variants = history.records(folder, entries, self.schedule.variants)
        self.history.extend(edits)
        self.scoreboard = (self.scoreboard + attribution_rows)[-20:]

    def commit(self, improved):
        self.search.cursor = {"parent": asdict(self.parent), "workspace": str(self.workspace),
                              "prior": self.prior, "edit_history_scope": history.HISTORY_SCOPE,
                              "edit_history": self.history, "edit_attribution": self.scoreboard,
                              "previous_variants": self.previous_variants}
        self.search.finish_round(improved)

    def role_calls(self, scope, turns, *, decode=json.loads, final_instruction="", require_first_prompt=False):
        # The assigned digester/variant owns its references and paid turn budget.
        pages = ContextPages(partial(self.search.reflection_fits, temperature=0))

        def generate(prompt, *, system=None, json_only=True, model=None, cache_prefix=None):
            if not generate.turns_left:
                return None
            base = f"{cache_prefix}\n\n{prompt}" if cache_prefix else prompt
            content, instructions = base, system
            while generate.turns_left:
                final = generate.turns_left == 1 and bool(final_instruction)
                attachment = "\n" + final_instruction if final else ""
                if require_first_prompt and generate.turns_left == turns:
                    # A digest may return immediately only after seeing its assigned receipt.
                    attachment = content + attachment
                    content = ""
                content, instructions = pages.fit(content, instructions, attachment, allow_reads=not final)
                generate.turns_left -= 1
                raw = self.search.improve(content, system=instructions, temperature=0, json_mode=json_only, scope=scope)
                try:
                    action = decode(raw)
                except ValueError:
                    return raw
                if not isinstance(action, dict) or action.get("action") != "read_context":
                    return raw
                if not generate.turns_left:
                    return None
                content, instructions = pages.read(action, base, system)
            return None

        # Native scheduling also needs the calls consumed inside read_context.
        generate.turns_left = turns
        return generate

    def _analyze(self, role, *args, **kwargs):
        from rrsi.analysis_actions import decode_action

        return role(*args, **kwargs, digest_fn=self.digest, generate_fn=self.role_calls(
            "analyst", self.turns.analyst, decode=decode_action,
            final_instruction="Final Analyst call. Dispatch is closed. Report using a completed cost digest.",
        ))

    def _run_digest(self, role, rendered, task_id, lens, brief, questions, *, model):
        from rrsi.analysis_actions import decode_action

        turns = self.turns.digester_per_assignment
        return role(rendered, task_id, lens, brief, questions, model=model, max_turns=turns,
                    generate_fn=self.role_calls(f"digester/{task_id}/{lens}", turns, decode=decode_action,
                                                require_first_prompt=True,
                                                final_instruction='Last call. Return {"action":"return","digest":{...}} '
                                                                  "with the assigned findings now."))

    def _variant(
        self,
        folder: Path,
        number: int,
        variant: int,
        parent: Evidence,
        findings: list[dict],
        entries: list[dict],
        untried: list[str],
        prune: list[str],
    ) -> Reviewed | None:
        stages = self.domain.stages
        parent_files = bundle_files(self.workspace, stages, self.bench)
        parent_definition = read_policy(self.workspace, self.bench, stages, files=parent_files)
        work = folder / f"variant-{variant + 1}"
        workspace = work / "harness"
        if workspace.exists() and self.search.recovering:
            # Reapply the journalled proposer turns to the original parent source.
            shutil.rmtree(workspace)
        shutil.copytree(self.workspace, workspace)
        repair_brief = None
        budget = self.edit_curve[min(number - 1, len(self.edit_curve) - 1)]
        reserved = (
            self.search.no_improvement >= self.schedule.w
            and variant == self.schedule.variants - 1
            and bool(untried)
        )
        for repair in range(self.schedule.repair_rounds + 1):
            path = work / f"revision-{repair}.json"
            source = _revision_source(workspace, stages, self.bench)
            binding = digest([self.parent.id, number, variant, repair, source, repair_brief])
            if path.is_file():
                saved = read_json(path)
                if saved["binding"] != binding or saved["source_sha256"] != digest(saved["files"]):
                    raise ValueError("RRSI revision differs from its parent or source")
                _restore_revision(workspace, saved["files"], stages, self.bench)
            else:
                saved = {"phase": "proposing", "binding": binding, "files": source,
                         "source_sha256": digest(source), "proposals": sorted(self.search.budget.proposals)}
                atomic_json(path, saved)
            if not self.search.budget.remaining and saved["phase"] not in {"sent", "reviewed"}:
                return None
            record = {
                "round": number,
                "variant": variant + 1,
                "repair": repair,
                "status": "drafting",
                "adopted": False,
            }
            entries.append(record)
            scope = f"variant-{variant + 1}/repair-{repair}"
            self.search.reflection_scope = scope + "/proposer"
            draft = saved.get("draft")
            if draft is None:
                turns = self.turns.repair_per_variant if repair else self.turns.proposer_per_variant
                draft = self.propose(
                    self.domain, workspace, self.prior, history.edit_window(self.history), self.contract, self.patterns, budget,
                    {"untried": untried}, reserved, prune, traces=parent.traces, per_task=parent.tasks,
                    findings=findings, repair_brief=repair_brief, scoreboard=self.scoreboard,
                    variant_brief=(
                        f"Variant {variant + 1}/{self.schedule.variants}. The parent averages "
                        f"{parent.tokens:.2f} tokens per episode on n. Use a trace alias and one checkable "
                        "cost prediction per edit."
                    ),
                    max_turns=turns, generate_fn=self.role_calls(scope + "/proposer", turns),
                )
                files = _revision_source(workspace, stages, self.bench)
                saved.update(phase="drafted", draft=draft, files=files, source_sha256=digest(files),
                             diff=_source_diff(parent_files, files))
                atomic_json(path, saved)
            atomic_json(work / f"draft-{repair}.json", draft)
            edits = record["edits"] = draft["edits"]
            if draft["status"] != "done" or not edits:
                record["status"] = draft["status"] if draft["status"] != "done" else "no_edits"
                if draft.get("reason"):
                    record["reason"] = draft["reason"]
                return None
            try:
                files = bundle_files(workspace, stages, self.bench)
                definition = read_policy(workspace, self.bench, stages, files=files)
                changes = changed_targets(parent_definition, definition, self.bench, stages)
                if not changes or definition == self.native:
                    record["status"] = "no_new_behavior"
                    return None
                declared = {target for edit in edits for target in edit["targets"]}
                if declared != changes.keys():
                    raise ValueError(
                        f"Edit targets must match the changed fields and mechanisms: {list(changes)}"
                    )
                for edit in edits:
                    edit["components"] = sorted({changes[t] for t in edit["targets"]})
                    edit["component"] = "+".join(edit["components"])
                if reserved and not set(changes.values()).intersection(untried):
                    raise ValueError("The changed source does not implement a reserved component")
            except (ValueError, SyntaxError, RecursionError) as error:
                record.update(status="invalid_source", reason=str(error))
                repair_brief = {"reasons": [str(error)], "declared_edits": edits, "summary": draft.get("summary")}
                continue
            candidate = Candidate("RRSI", definition)
            record.update(candidate=candidate.id, edits=edits, components=sorted(set(changes.values())))
            if saved["phase"] in {"sent", "reviewed"}:
                if (saved["candidate"] != candidate.id
                        or set(saved["proposals"]) != self.search.budget.proposals | {candidate.id}):
                    raise ValueError("RRSI Critic admission differs from the frozen revision")
                self.search.budget.proposals.update(saved["proposals"])
                self.search.measured.update(self.search.dispatched.intersection(saved["proposals"]))
            else:
                if not self.search.propose(candidate):
                    record["status"] = "duplicate"
                    return None
                saved.update(phase="sent", candidate=candidate.id, proposals=sorted(self.search.budget.proposals))
                atomic_json(path, saved)
            aliases = sorted({a for e in edits for a in e["predicted_affected"]})
            receipts = "\n".join(parent.tasks[a].table_row(a) for a in aliases)
            self.search.reflection_scope = scope + "/critic"
            review = saved.get("review")
            if review is None:
                relevant = [d for d in findings if d.get("task_id") in aliases]
                review = self.review(
                    self.domain, _source_diff(parent_files, files), draft["summary"] or "", draft["targets_mode"],
                    edits, state_files=f"{self.contract}\n{receipts}\n{json.dumps(relevant, ensure_ascii=False)}",
                    generate_fn=self.role_calls(scope + "/critic", self.turns.critic_per_review),
                )
                saved.update(phase="reviewed", review=review)
                atomic_json(path, saved)
            atomic_json(work / f"review-{repair}.json", review)
            if review["verdict"] != "accept":
                repair_brief = {**review, "declared_edits": edits, "summary": draft.get("summary")}
                record.update(status="critic_reject", reason=review.get("reasons", []))
                continue
            record["status"] = "critic_accepted"
            return Reviewed(candidate, workspace, record)
        return None

    def _evaluate(self, draft: Reviewed, batch: RoundTasks) -> Evaluated | None:
        results = {"n": None, "m": None, "n+m": None}
        draft.record["batches"] = results
        initial: Comparison | None = None
        try:
            initial = self.search.compare(self.parent, draft.candidate, batch.n, stage="n")
            results["n"] = initial.record()
            comparison, tasks = initial, batch.n
            status = "screen_failed"
            if initial.screen_passed:
                self._feedback(draft, initial, batch.n, "n", "screen_passed")
                extra = self.search.compare(self.parent, draft.candidate, batch.m, stage="m")
                results["m"] = extra.record()
                comparison = initial.combine(extra)
                tasks = batch.all
                results["n+m"] = comparison.record()
                status = "eligible" if comparison.qualified else "expanded_failed"
        except InvalidCandidate as error:
            failed = draft.candidate if error.role == "child" else H0 if error.role == "h0" else self.parent
            self.search.reject(failed, error)
            draft.record.update(
                status="invalid_candidate" if error.role == "child" else "invalid_parent",
                reason=str(error), failure=error.record(),
                child_stage_executed=error.role == "child",
            )
            if initial is not None:
                return self._feedback(draft, initial, batch.n, "n", draft.record["status"])
            return None

        return self._feedback(draft, comparison, tasks, "n+m" if results["n+m"] is not None else "n", status)

    def _feedback(
        self, draft: Reviewed, comparison: Comparison, tasks: Sequence[TaskRecord], stage: str, status: str,
    ) -> Evaluated:
        child = Evidence.collect(comparison.child, tasks)
        parent = Evidence.collect(comparison.parent, tasks)
        baseline = Evidence.collect(comparison.h0, tasks)
        paired, feedback = attribution(parent, child, baseline, draft.record["edits"])
        feedback.update(stage=stage, status=status, parent=parent.record(), child=child.record(), h0=baseline.record())
        if "failure" in draft.record:
            feedback["failure"] = draft.record["failure"]
        atomic_json(draft.workspace.parent / f"feedback-{stage}.json", {"per_task": paired, **feedback})
        atomic_json(draft.workspace.parent / "attribution.json", {"per_task": paired, **feedback})
        draft.record.update(
            status=status,
            feedback_stage=stage,
            evolve=child.record(),
            delta_quality=child.quality - parent.quality,
            delta_tokens=child.tokens - parent.tokens,
        )
        return Evaluated(draft, comparison, feedback)

    def round(self, number: int) -> bool:
        self.search.check_round()
        folder = self.search.work / "rrsi" / f"{number:04d}"
        batch = self.search.round_tasks(number)
        previous = self.parent
        try:
            observed = self.search.parent_evidence(previous, batch.n)
        except InvalidCandidate as error:
            self.search.reject(previous, error)
            atomic_json(folder / "round.json", {
                "incumbent": previous.id, "status": "invalid_parent", "failure": error.record(),
                "variants": [], "child_executed": False, "n": None, "m": None, "n+m": None,
            })
            self.remember(folder, [])
            self.prior = {}
            self.commit(False)
            return False
        parent = Evidence.collect(observed, batch.n, traces=True)
        baseline = Evidence.collect(self.search.evolve(H0, batch.n), batch.n)
        for alias, record in parent.tasks.items():
            if record.seed != self.search.seeds.test or record.seed != baseline.tasks[alias].seed:
                raise ValueError("RRSI proposal table requires identical parent and H0 execution seeds")
            record.h0_quality = baseline.tasks[alias].quality
            record.h0_tokens = baseline.tasks[alias].tokens
        tried = {c for item in self.history if item["stage"] != history.UNASSESSED for c in item["components"]}
        untried = sorted(set(self.domain.reachable) - tried)
        prune = []
        if self.search.no_improvement >= self.schedule.w and previous != H0:
            active = changed_targets(self.native, previous.definition, self.bench, self.domain.stages)
            recent_savings = {
                t
                for row in self.history
                if number - row["round"] <= self.schedule.w and row["result"] in ("inherited", "qualified_runner_up")
                for t in row["targets"]
            }
            prune = sorted(active.keys() - recent_savings)
        entries = []
        context = {key: self.prior.get(key, []) for key in ("failure_modes", "success_habits")}
        context["previous_variants"] = self.previous_variants
        # Each role starts from the same bounded snapshot across both variants and restarts.
        bind(folder / "evidence.json", {
            "parent": previous.id, "seed": self.search.seeds.test, "n": [r.task_id for r in batch.n],
            "aliases": list(parent.traces), "public_sha256": digest([(t.header(), t.events) for t in parent.traces.values()]),
            "context_window": self.search.reflection_window(0),
            "max_output_tokens": self.search.improver_max_output_tokens,
            "analyst_prior": context, "edit_history_sha256": digest(history.edit_window(self.history)),
            "attribution_sha256": digest(self.scoreboard), "untried": untried, "prune": prune,
        })
        frozen = self.search.work / "current" / folder.name / "reviewed.json"
        drafts = []
        next_variant = 0
        if frozen.is_file():
            saved = read_json(frozen)
            if saved["parent"] != previous.id:
                raise ValueError("RRSI reviewed variants belong to another parent")
            self.prior, entries = saved["prior"], saved["entries"]
            next_variant = saved["next_variant"]
            self.search.budget.proposals.update(saved["proposals"])
            self.search.measured.update(self.search.dispatched.intersection(saved["proposals"]))
            for item in saved["drafts"]:
                draft = Reviewed(Candidate(**item["candidate"]), folder / item["path"], entries[item["entry"]])
                if read_policy(draft.workspace, self.bench, self.domain.stages) != draft.candidate.definition:
                    raise ValueError("RRSI reviewed candidate workspace differs")
                drafts.append(draft)
        elif (folder / "analysis_report.json").is_file():
            self.prior = read_json(folder / "analysis_report.json")
        else:
            # Upstream rendering writes ordinary files and skips existing paths.
            # Recreate an interrupted analysis from the journalled role responses.
            analysis = folder / "analysis"
            if self.search.recovering and analysis.is_dir():
                shutil.rmtree(analysis)
            self.search.reflection_scope = "analyst"
            self.prior = self.analyze(
                self.domain, parent.traces, parent.tasks, folder, context
            )
            atomic_json(folder / "analysis_report.json", self.prior)
        if "error" in self.prior:
            raise RuntimeError(f"Incomplete RRSI analysis at {folder}: {self.prior['error']}")
        findings = self.load_digests(folder)

        # Commit each closed review, then settle both variants against the same parent.
        for variant in range(next_variant, self.schedule.variants):
            if not self.search.budget.remaining:
                break
            self.search.reflection_scope = f"variant-{variant + 1}"
            draft = self._variant(folder, number, variant, parent, findings, entries, untried, prune)
            if draft is not None:
                drafts.append(draft)
            atomic_json(frozen, {
                "parent": previous.id, "prior": self.prior, "entries": entries, "next_variant": variant + 1,
                "proposals": sorted(self.search.budget.proposals),
                "drafts": [{"candidate": asdict(d.candidate), "entry": entries.index(d.record),
                            "path": str(d.workspace.relative_to(folder))} for d in drafts],
            })
        evaluated = [result for draft in drafts if (result := self._evaluate(draft, batch)) is not None]
        winner = min(
            (v for v in evaluated if v.draft.record["status"] == "eligible"),
            key=lambda v: (v.comparison.child.tokens, -v.comparison.child.quality, v.draft.candidate.id),
            default=None,
        )
        if winner is not None:
            self.parent = winner.draft.candidate
            self.workspace = winner.draft.workspace
            winner.draft.record["adopted"] = True
            self.search.nominate(self.parent)
        improved = winner is not None
        # Detailed ledgers stay on disk. Roles get evolve outcomes from both variants.
        self.remember(folder, entries)
        atomic_json(
            folder / "round.json",
            {
                "proposal_h0": baseline.record(),
                "previous_parent": parent.record(),
                "incumbent": self.parent.id,
                "variants": entries,
                "analysis_error": self.prior.get("error"),
            },
        )
        self.commit(improved)
        return improved


def optimize(search: Search) -> None:
    evolution = Evolution(search)
    for number in count(search.rounds + 1):
        evolution.round(number)
