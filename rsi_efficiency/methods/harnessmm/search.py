"""HarnessMM grouped TRAIN fit and paired evaluation of frozen callback policies."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING

from rsi_efficiency.catalog import TaskRecord, payload
from rsi_efficiency.common import ROOT, atomic_json, digest, read_json
from rsi_efficiency.evolution import Comparison, EvolveDecision, RoundTasks
from rsi_efficiency.measurement import Measurement
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.episode_pairs import arm, call_usage, paired, public_events
from rsi_efficiency.methods.harnessmm.controller import Pair, fit, group_folds
from rsi_efficiency.methods.harnessmm.feedback import EvidenceRow, FitFeedback, TrainFeedback, evidence_rows
from rsi_efficiency.methods.harnessmm.history import TrainHistory, release
from rsi_efficiency.methods.harnessmm.policy import DEFAULT, STAGES, parse_policy
from rsi_efficiency.methods.harnessmm.proposal import InvalidProposal, dialogue
from rsi_efficiency.methods.harnessmm.routing import route, source_hashes
from rsi_efficiency.methods.harnessmm.training import Population
from rsi_efficiency.recovery import bind

if TYPE_CHECKING:
    from rsi_efficiency.search import Search


Measure = Callable[[Candidate, Sequence[TaskRecord]], Measurement]


@dataclass(frozen=True, slots=True)
class FitResult:
    candidate: Candidate | None
    feedback: FitFeedback


@dataclass(frozen=True, slots=True)
class Settings:
    training_history_rounds: int
    trace_page_characters: int

    @classmethod
    def load(cls) -> Settings:
        return cls(**read_json(ROOT / "configs/harnessmm.json"))


def policy_arm(instruction: str, *, author_only: bool = False) -> Candidate:
    definition = {"instruction": instruction}
    if author_only:
        definition["mode"] = "authorship_only"
    return Candidate("HarnessMM", definition)


def normalize(value: str, domain: str) -> str:
    policy = parse_policy(value)
    if "author_stages" in json.loads(value) and not set(policy["author_stages"]) <= set(STAGES[domain]):
        raise ValueError("Author stage is outside this benchmark")
    policy["author_stages"] = sorted(set(policy["author_stages"]) & set(STAGES[domain]))
    if not policy["author_stages"]:
        policy = {**DEFAULT, "author_stages": []}
    return json.dumps(policy, sort_keys=True, separators=(",", ":"))


def control(domain: str) -> str:
    stages = {"APP": ["initial_action"], "TAU": ["tool_receipt"], "ALF": list(STAGES["ALF"])}
    return normalize(
        json.dumps(
            {
                **DEFAULT,
                "maximum_candidates": 2,
                "maximum_fast_steps": 1,
                "focus": "minimal_bank",
                "author_stages": stages[domain],
            }
        ),
        domain,
    )


def propose(
    search: Search,
    parent: Candidate,
    evidence: list[EvidenceRow],
    history: list[TrainFeedback],
    archive: TrainHistory,
    traces: dict[str, str],
    folder: Path,
    settings: Settings,
    saved: dict | None = None,
) -> str | None:
    domain = search.cell.benchmark
    policy = parent.definition.get("policy", {})
    fields = {
        "eligible_stages": STAGES[domain],
        "parent_instruction": json.loads(policy["instruction"]) if policy else None,
        "parent_router": policy.get("router"), "measured_control_policy": json.loads(control(domain)),
    }
    output, visible = dialogue(search, parent, evidence, history[-settings.training_history_rounds:], archive,
                               traces, folder, settings, fields, saved)
    if set(output) != {"instruction", "supporting_task_ids"}:
        raise InvalidProposal("Expected instruction and supporting_task_ids")
    refs, text = output["supporting_task_ids"], output["instruction"]
    if not isinstance(text, str) or not isinstance(refs, list) or not all(isinstance(r, str) for r in refs):
        raise InvalidProposal("Malformed proposal")
    if not text and not refs:
        return None
    if not text or len(refs) != len(set(refs)) or len(refs) < 2 or not set(refs) <= visible:
        raise InvalidProposal("Citations must refer to at least two distinct visible TRAIN aliases")
    try:
        return normalize(text, domain)
    except ValueError as error:
        raise InvalidProposal(str(error)) from error


def fit_rows(
    tasks: Sequence[TaskRecord], baseline: Measurement, active: Measurement, population: Population
) -> list[Pair]:
    result = []
    for task, (a, b) in zip(tasks, paired(baseline, active), strict=True):
        if a.trial.task_id != task.task_id:
            raise ValueError("Misaligned TRAIN fit measurements")
        result.append(
            Pair(
                task.task_id,
                task.group_id,
                population.features[task.task_id],
                b.trial.quality - a.trial.quality,
                b.trial.total_tokens - a.trial.total_tokens,
            )
        )
    return result


def selection_routes(policy: dict, tasks: Sequence[TaskRecord]) -> dict[str, str]:
    return {r.task_id: route(policy, r, payload(r))[0].id for r in tasks}


def routed_measure(
    policy: dict, tasks: Sequence[TaskRecord], baseline: Measurement, observe: Measure,
    *, routes: dict[str, str] | None = None,
) -> tuple[Measurement, list[dict]]:
    if [r.task_id for r in tasks] != [o.trial.task_id for o in baseline.observations]:
        raise ValueError("H0 does not cover the requested population in order")
    routes = selection_routes(policy, tasks) if routes is None else routes
    enabled = policy_arm(policy["instruction"])
    if set(routes) != {r.task_id for r in tasks} or not set(routes.values()) <= {H0.id, enabled.id}:
        raise ValueError("Routing assignment differs from the frozen policy or tasks")
    active = [r for r in tasks if routes[r.task_id] == enabled.id]
    candidate = Candidate("HarnessMM", {"policy": policy})
    replacements = {}
    if active:
        result = observe(enabled, active)
        if [row.trial.task_id for row in result.observations] != [row.task_id for row in active]:
            raise ValueError("Routed executions do not match the frozen task assignment")
        replacements = {r.trial.task_id: r for r in result.observations}
    routed = Measurement(candidate, [replacements.get(r.trial.task_id, r) for r in baseline.observations])
    ledger = [
        {
            "task_id": a.trial.task_id,
            "seed": a.trial.seed,
            "routed": a.trial.task_id in replacements,
            "h0": arm(a),
            "candidate": arm(b),
        }
        for a, b in paired(baseline, routed)
    ]
    return routed, ledger


def measure_three(measure: Measure, tasks: Sequence[TaskRecord], instruction: str) -> dict[str, Measurement]:
    return {
        name: measure(candidate, tasks)
        for name, candidate in (
            ("h0", H0),
            ("authorship_only", policy_arm(instruction, author_only=True)),
            ("enabled", policy_arm(instruction)),
        )
    }


def panel_feedback(
    tasks: Sequence[TaskRecord], arms: dict[str, Measurement], population: Population
) -> list[EvidenceRow]:
    return evidence_rows(tasks, arms["h0"], arms["authorship_only"], arms["enabled"], population)


def fit_router(
    search: Search,
    measure: Measure,
    population: Population,
    instruction: str,
    folder: Path,
    assignment: dict[str, int] | None = None,
) -> FitResult:
    train = population.records
    base = measure(H0, train)
    can_author = bool(parse_policy(instruction)["author_stages"])
    eligible = [r for r in train if can_author and population.features[r.task_id].key in population.support]
    enabled = measure(policy_arm(instruction), eligible) if eligible else None
    paid = {r.trial.task_id: r for r in enabled.observations} if enabled else {}
    if set(paid) != {r.task_id for r in eligible} or any(r.trial.seed != search.seeds.test for r in base.observations):
        raise ValueError("Incomplete or unpaired TRAIN fit measurements")
    active = Measurement(policy_arm(instruction), [paid.get(r.trial.task_id, r) for r in base.observations])
    pairs = fit_rows(train, base, active, population)
    head, audit = fit(pairs, search.seeds.search, assignment=assignment)
    routed_oof = set(audit.pop("oof_enabled_tasks", ()))
    if tuple(audit["support"]) != population.support:
        raise ValueError("Fit and eligible-arm measurements use different public support")
    feedback: FitFeedback = {
        "tasks": len(train),
        "eligible_tasks": len(eligible),
        "oof_routed": audit["oof_routed"],
        "oof_mean_token_delta": audit["oof_token_delta"] / len(train),
        "oof_mean_quality_delta": audit["oof_mean_quality_delta"],
        "oof_score_delta": audit["oof_score_delta"],
        "eligible_router": head is not None,
    }
    atomic_json(
        folder / "fit.json",
        {
            **audit,
            "h0_total_score": base.score,
            "oof_total_score": base.score + audit["oof_score_delta"],
            "pairs": [
                {
                    "alias": population.aliases[r.task_id],
                    "seed": a.trial.seed, "enabled_executed": r.task_id in paid,
                    "oof_enabled": r.task_id in routed_oof if head is not None else None,
                    "task_id": r.task_id,
                    "group": r.group,
                    "public_key": r.public.key,
                    "supported": r.public.key in population.support,
                    "h0": arm(a),
                    "eligible_arm": arm(b),
                    "dq": r.quality_delta,
                    "dt": r.token_delta,
                }
                for r, (a, b) in zip(pairs, paired(base, active), strict=True)
            ],
        },
    )
    if head is None:
        return FitResult(None, feedback)
    policy = head.freeze(instruction, {**audit, "sources": source_hashes(search.cell.benchmark)})
    return FitResult(Candidate("HarnessMM", {"policy": policy}), feedback)


def promotion(parent: Candidate, child: Candidate, batch: RoundTasks, measure: Measure, folder: Path) -> bool:
    def compare(tasks: Sequence[TaskRecord]) -> tuple[Comparison, list[dict]]:
        baseline = measure(H0, tasks)
        previous = baseline if parent == H0 else routed_measure(
            parent.definition["policy"], tasks, baseline, measure
        )[0]
        result, ledger = routed_measure(child.definition["policy"], tasks, baseline, measure)
        return Comparison(baseline, previous, result), ledger

    first, ledger = compare(batch.n)
    extra = combined = None
    if first.screen_passed:
        extra, extra_ledger = compare(batch.m)
        ledger.extend(extra_ledger)
        combined = first.combine(extra)
    decision = EvolveDecision(first, extra, combined).record()
    atomic_json(
        folder / "promotion.json",
        {
            "policy": child.id,
            "parent": parent.id,
            "passed": decision["accepted"],
            "reason": decision["reason"],
            "pairs": ledger,
            "batches": {label: decision[label] for label in ("n", "m", "n+m")},
        },
    )
    return decision["accepted"]


def _prepare_proposal(
    search: Search,
    measure: Measure,
    population: Population,
    parent: Candidate,
    batch: RoundTasks,
    history: list[TrainFeedback],
    folder: Path,
    settings: Settings,
    archive: TrainHistory,
    *,
    saved: dict | None = None,
) -> tuple[TrainFeedback, str | None, str]:
    default = control(search.cell.benchmark)
    controls = measure_three(measure, batch.n, default)
    evidence = panel_feedback(batch.n, controls, population)
    routes = selection_routes(parent.definition["policy"], batch.n) if parent != H0 else {}
    previous = routed_measure(parent.definition["policy"], batch.n, controls["h0"], measure,
                              routes=routes)[0] if parent != H0 else controls["h0"]
    traces = {}
    for task, row, obs in zip(batch.n, evidence, previous.observations, strict=True):
        if (task.task_id, search.seeds.test) != (obs.trial.task_id, obs.trial.seed):
            raise ValueError("Parent evidence differs from TRAIN task or execution seed")
        row["parent_branch"] = "protocol_h0" if routes.get(task.task_id, H0.id) == H0.id else "enabled"
        alias = row["task"]["task_id"]
        row["parent"] = arm(obs)
        # The episode runner archives only native agent-visible events in this trace.
        trace = {"calls": call_usage(obs), "events": public_events(search.cell.benchmark, obs)}
        traces[alias] = json.dumps(trace, ensure_ascii=False, separators=(",", ":"))
    feedback: TrainFeedback = {"parent": parent.id, "train_evidence": evidence, "control_candidate": policy_arm(default).id}
    if saved is None and (folder / "proposal.json").is_file():
        saved = read_json(folder / "proposal.json")
    try:
        instruction = propose(search, parent, evidence, history, archive, traces, folder, settings, saved)
    except InvalidProposal as error:
        feedback["format_error"] = str(error)
        instruction = None
        status = "format_error"
    else:
        status = "abstained" if instruction is None else "proposed"
    if instruction is not None:
        feedback["instruction"] = instruction
    return feedback, instruction, status


def run_round(
    search: Search, measure: Measure, population: Population, parent: Candidate,
    batch: RoundTasks, history: list[TrainFeedback], folder: Path, settings: Settings,
    *, saved: dict | None = None, archive: TrainHistory | None = None,
) -> Candidate | None:
    if archive is None:
        archive = TrainHistory.restore(search, population)
    if (any((search.work / "current" / f"{search.rounds + 1:04d}").glob("reply-*.json"))
            and not (folder / "evidence.json").exists()):
        raise ValueError("Unfinished HarnessMM round lacks frozen TRAIN evidence; resume with its original checkout")
    checkpoint = folder / "fit-result.json"
    ready = read_json(checkpoint) if checkpoint.is_file() else None
    if ready is None:
        feedback, instruction, status = _prepare_proposal(
            search, measure, population, parent, batch, history, folder, settings, archive, saved=saved)
    else:
        feedback = ready["proposal_feedback"]
        instruction = feedback["instruction"]
        status = "proposed"
    new_parent = None
    if instruction is not None:
        arm_candidate = policy_arm(instruction)
        if not search.propose(arm_candidate):
            if ready is not None:
                raise ValueError("Committed HarnessMM fit duplicates a prior round admission")
            status = "duplicate"
        else:
            fit_tasks = population.excluding(batch.m)
            assignment = group_folds((r.group_id for r in fit_tasks.records), search.seeds.search)
            plan = {"candidate": arm_candidate.id, "instruction": instruction, "seed": search.seeds.search, "parent": parent.id,
                    "n": [r.task_id for r in batch.n], "m": [r.task_id for r in batch.m],
                    "tasks": [r.task_id for r in fit_tasks.records], "group_folds": assignment}
            bind(folder / "fit-plan.json", plan)
            fit_binding = digest(plan)
            if ready is not None:
                if (ready["binding"] != fit_binding or
                        ready["sha256"] != digest({k: v for k, v in ready.items() if k != "sha256"}) or
                        ready["phase"] != ("ready_for_promotion" if ready["candidate"] else "fit_no_threshold")):
                    raise ValueError("Frozen router fit binding differs")
                frozen = Candidate(**ready["candidate"]) if ready["candidate"] is not None else None
                fitted = FitResult(frozen, ready["feedback"])
            else:
                fitted = fit_router(search, measure, fit_tasks, instruction, folder, assignment)
                definition = asdict(fitted.candidate) if fitted.candidate else None
                commit = {"binding": fit_binding, "proposal_feedback": feedback, "feedback": fitted.feedback,
                          "candidate": definition, "phase": "ready_for_promotion" if definition else "fit_no_threshold"}
                atomic_json(checkpoint, {**commit, "sha256": digest(commit)})
            feedback["train_fit"] = fitted.feedback
            frozen = fitted.candidate
            status = "fit_no_threshold"
            if frozen is not None:
                bind(folder / "frozen-policy.json", frozen.definition["policy"])
                accepted = promotion(parent, frozen, batch, measure, folder)
                status = "accepted" if accepted else "promotion_failed"
                if accepted:
                    new_parent = frozen

    feedback["train_status"] = "fit_qualified" if status in {"accepted", "promotion_failed"} else status
    record = release(folder, population, {r.task_id: population.aliases[r.task_id] for r in batch.n},
                     feedback, archive.context, search.rounds + 1)
    bind(folder / "train-history.json", record)
    archive.add(record)
    history.append(feedback)
    del history[: -settings.training_history_rounds]
    atomic_json(
        folder / "decision.json",
        {
            "parent": parent.id,
            "incumbent": new_parent.id if new_parent is not None else parent.id,
            "status": status,
            "train_feedback": feedback,
            "aliases": {population.aliases[r.task_id]: r.task_id for r in batch.n},
        },
    )
    return new_parent


def optimize(search: Search) -> None:
    population = Population.build(search.train, search.seeds.search)
    atomic_json(search.work / "harnessmm/train.json", population.manifest())
    settings = Settings.load()
    history: list[TrainFeedback] = []
    parent = H0
    if state := search.cursor:
        history, parent = state["history"], Candidate(**state["parent"])
    archive = TrainHistory.restore(search, population)
    if state and state.get("train_history_sha256", digest(archive.releases)) != digest(archive.releases):
        raise ValueError("Frozen HarnessMM TRAIN history differs from the committed checkpoint")
    for number in count(search.rounds + 1):
        search.check_round()
        batch = search.round_tasks(number)
        candidate = run_round(
            search,
            search.evolve,
            population,
            parent,
            batch,
            history,
            search.work / "harnessmm" / f"{number:04d}",
            settings, archive=archive,
        )
        if candidate is not None:
            search.nominate(candidate)
            parent = candidate
        search.cursor = {"parent": asdict(parent), "history": history, "train_history_sha256": digest(archive.releases)}
        search.finish_round(candidate is not None)
