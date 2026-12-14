"""ACE Generator, Reflector and atomic Curator edits with reversible inheritance."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from itertools import count
from pathlib import Path
from time import time
from typing import Literal

from rsi_efficiency.api.receipts import reflection_receipt
from rsi_efficiency.common import atomic_json, digest, read_json
from rsi_efficiency.episodes import search_costs
from rsi_efficiency.evolution import EVOLVE_GATE_GUIDANCE
from rsi_efficiency.methods.ace_evidence import TaskView, UsageHistory, alias, freeze_request, usage_rows
from rsi_efficiency.methods.candidate import H0, Candidate
from rsi_efficiency.methods.paired import COST_GUIDANCE, Episode, ProposalEvidence
from rsi_efficiency.methods.prompt_policy import BYTE_LIMIT, CONTRACT, bullet_id
from rsi_efficiency.methods.reflection_context import compact, evidence_page, excerpt, fit_material
from rsi_efficiency.recovery import bind
from rsi_efficiency.search import Search

MAX_BULLETS = 24
ENTRY_BYTES = 360


class InvalidEdit(ValueError):
    """An external Curator response violates the single-edit playbook contract."""


@dataclass(frozen=True, slots=True)
class Edit:
    kind: Literal["ABSTAIN", "ADD", "DELETE", "REPLACE"]
    target: str = ""
    contents: tuple[str, ...] = ()

    @classmethod
    def parse(cls, response: str) -> Edit:
        body = json.loads(response)
        if not isinstance(body, dict) or not isinstance(body.get("operations"), list):
            raise InvalidEdit("Curator must return an operations array")
        operations = body["operations"]
        if not operations:
            return cls("ABSTAIN")
        contents = []
        target = ""
        for op in operations:
            kind = op.get("type") if isinstance(op, dict) else None
            if kind not in ("ADD", "DELETE", "REPLACE") or len(operations) > 1 and kind != "ADD":
                raise InvalidEdit("Expected ADD operations, one DELETE or one REPLACE")
            if kind in ("DELETE", "REPLACE"):
                target = op.get("id")
                if not isinstance(target, str) or not target:
                    raise InvalidEdit("Missing target bullet id")
            if kind != "DELETE":
                content = op.get("content")
                if not isinstance(content, str) or not (content := " ".join(content.split())):
                    raise InvalidEdit("New bullet content must be nonempty text")
                try:
                    size = len(content.encode("utf-8"))
                except UnicodeEncodeError as error:
                    raise InvalidEdit("New entry is not valid UTF-8 text") from error
                if size > ENTRY_BYTES:
                    raise InvalidEdit(f"Each new bullet must contain 1–{ENTRY_BYTES} UTF-8 bytes")
                contents.append(content)
        return cls(kind, target, tuple(contents))

    @property
    def operations(self) -> int:
        return len(self.contents) if self.kind == "ADD" else int(self.kind != "ABSTAIN")

    def apply(self, parent: Candidate) -> Candidate:
        entries = [] if parent == H0 else parent.definition["bullets"].copy()
        if self.kind == "ABSTAIN":
            return parent
        if self.kind == "ADD":
            if len(entries) + len(self.contents) > MAX_BULLETS:
                raise InvalidEdit("The edit exceeds playbook capacity")
            entries.extend(self.contents)
        else:
            ids = [bullet_id(text) for text in entries]
            if self.target not in ids:
                raise InvalidEdit("Target bullet does not exist")
            i = ids.index(self.target)
            if self.kind == "DELETE":
                del entries[i]
            else:
                entries[i] = self.contents[0]
        if len({s.casefold() for s in entries}) != len(entries):
            raise InvalidEdit("Duplicate bullet content")
        return Candidate("ACE", {"bullets": entries}) if entries else H0


def judgements(tags: list, delivered: set[str]) -> dict[str, str]:
    by_id: dict[str, set[str]] = defaultdict(set)
    for tag in tags:
        match tag:
            case {"id": str(identifier), "tag": ("helpful" | "harmful" | "neutral") as judgement} if (
                identifier in delivered
            ):
                by_id[identifier].add(judgement)
    return {key: values.pop() for key, values in by_id.items() if len(values) == 1}


@dataclass(slots=True)
class Cursor:
    parent: Candidate = H0
    history: list[dict] = field(default_factory=list)
    previous_runs: list[Path] = field(default_factory=list)
    usage_sha256: str | None = None

    def record(self):
        return {
            "parent": asdict(self.parent),
            "history": self.history,
            "usage_sha256": self.usage_sha256,
            "previous_runs": [str(p) for p in self.previous_runs],
        }


def _binding(search: Search) -> str:
    return digest(
        [
            "per-task-ace",
            asdict(search.cell),
            asdict(search.seeds),
            asdict(search.protocol),
            search.checkout_sha256,
            search.validation,
            search.reflection_window(1),
            [r.task_id for r in search.train],
            [r.task_id for r in search.selection],
        ]
    )


def _save(search: Search, state: Cursor) -> None:
    search.save_timing()
    atomic_json(
        search.work / "ace/checkpoint.json",
        {
            "binding": _binding(search),
            "rounds": search.rounds,
            "no_improvement": search.no_improvement,
            "parent": asdict(state.parent),
            "author_history": state.history,
            "usage_sha256": state.usage_sha256,
            "previous_runs": [str(p) for p in state.previous_runs],
            "budget": search.budget.record(),
            "proposals": sorted(search.budget.proposals),
            "reflection_number": search.reflection_number,
            "wall_timestamp": time(),
            "finalists": [asdict(c) for c in search.finalists.values()],
            "measured": sorted(search.measured),
            "prior_evaluation_tokens": search.prior_evaluation_tokens,
            "prior_confirmed_tokens": search.prior_confirmed_tokens,
            "phase": search.phase,
        },
    )


def _restore(search: Search, path: Path) -> Cursor:
    data = read_json(path)
    if data["binding"] != _binding(search):
        raise ValueError(
            "ACE checkpoint is incompatible with per-task reflection (version, domain, protocol, seed or assignments)"
        )
    source = path.parent.parent.resolve()
    if source == search.work.resolve():
        raise ValueError("Resume into a new run directory")
    # finish_round commits atomically before the portable ACE checkpoint is refreshed.
    committed = source / "checkpoint.json"
    latest = read_json(committed) if committed.is_file() else None
    if latest and latest["rounds"] > data["rounds"] and "usage_sha256" in latest["method_state"]:
        if latest["binding"] != search.measurement_binding() or latest["validation"] != search.validation:
            raise ValueError("ACE round commit differs from checkpoint configuration")
        state = latest["method_state"]
        data.update(
            {
                k: latest[k]
                for k in (
                    "rounds",
                    "no_improvement",
                    "reflection_number",
                    "proposals",
                    "finalists",
                    "measured",
                )
            },
            parent=state["parent"],
            author_history=state["history"],
            usage_sha256=state["usage_sha256"],
        )
        data["budget"]["improver_tokens"] = latest["improver_tokens"]
    previous = list(dict.fromkeys([*(Path(p).resolve() for p in data["previous_runs"]), source]))
    proposals = list((source / "proposals").glob("*.json"))
    search.budget.proposals.update(data["proposals"])
    search.budget.proposals.update(Candidate(**read_json(p)).id for p in proposals)
    for folder in previous:
        search.restore_evolve(folder)
        search.restore_selection(folder)
    atomic_json(search.work / "cost-sources.json", [str(p) for p in previous])
    later = [p for p in (source / "reflection").glob("*.json") if int(p.stem) > data["reflection_number"]]
    costs = search_costs(search.work)
    search.prior_evaluation_tokens = costs["evaluation_total_tokens"]
    search.prior_confirmed_tokens = costs["evaluation_confirmed_tokens"]
    search.budget.improver_tokens = data["budget"]["improver_tokens"] + sum(
        reflection_receipt(p, recover_reply=True)["counted_total_tokens"] or 0 for p in later
    )
    search.reflection_number = max((int(p.stem) for p in later), default=data["reflection_number"])
    search.restore_timing(source, data["budget"]["search_seconds"], data["wall_timestamp"])
    search.measured.update(data["measured"])
    search.rounds = data["rounds"]
    search.no_improvement = data["no_improvement"]
    for item in data["finalists"]:
        search.nominate(Candidate(**item))
    shortlist = source / "shortlist.json"
    if shortlist.is_file() and not search.validation:
        frozen = read_json(shortlist)
        if frozen["binding"] != search.measurement_binding():
            raise ValueError("Frozen selection configuration differs")
        candidates = [Candidate(**item) for item in frozen["definitions"]]
        if [c.id for c in candidates] != frozen["candidates"] or set(frozen["candidates"]) != set(
            search.finalists
        ):
            raise ValueError("Frozen selection candidate identities differ from the checkpoint")
        search.phase = "deployed" if (source / "deployment.json").is_file() else "selection"
        search.stop_reason = frozen["stop_reason"]
    return Cursor(Candidate(**data["parent"]), data["author_history"], previous, data.get("usage_sha256"))


REPORT_FORMAT = (
    'Return {"conclusion":"brief quality or cost finding with episode evidence",'
    '"bullet_tags":[{"id":"...","tag":"helpful|harmful|neutral","evidence":"specific observation"}]}. '
    "Tag every actually injected entry once. "
)
REFLECTOR = (
    "Examine expensive successes and failures, using this single generator episode. The task contract "
    "states the rules; environment_feedback contains official checks and public results. Use no ground truth. "
    "Finish as soon as the evidence supports a finding. "
    + REPORT_FORMAT
    + 'If essential evidence is missing, return {"read_trace":{"task_id":TASK_ID,"offset":UNREAD_INTEGER},'
    '"notes":"findings so far"}. Use the displayed task_id. page.next_offset continues after the '
    "displayed page and skips previously read intervals. Null means no unread suffix. "
    "read_ranges lists half-open intervals delivered before the current page. "
)
CURATOR = (
    "Create one atomic playbook edit to cut whole-trajectory tokens while preserving official quality. "
    f"{EVOLVE_GATE_GUIDANCE} "
    'Return JSON {"reasoning":"...","operations":[...]}. Choose a group of ADD (type,content), '
    "one DELETE (type,id), one REPLACE (type,id,content), or abstain with []. "
    f"Capacity {MAX_BULLETS} entries. Each new entry must be at most {ENTRY_BYTES} UTF-8 bytes. "
)


def _reflect(search, folder, view, system):
    def fits(prompt):
        return search.reflection_fits(prompt, system)

    message = fit_material(view.first, fits, 1600)
    ranges = []
    for index in count(1):
        freeze_request(folder, index, message, system)
        raw = search.improve(
            compact(message),
            system=system,
            json_mode=True,
            scope=f"ace/{folder.name}/{'page' if ranges else 'reflector'}",
        )
        reply = json.loads(raw)
        if not isinstance(reply, dict):
            raise InvalidEdit("Expected a single-task Reflector report or a read_trace request")
        if "read_trace" not in reply:
            return _report(folder, view, reply)
        action = reply["read_trace"]
        if not isinstance(action, dict) or action.get("task_id") != view.task:
            raise InvalidEdit("Trace reference outside the current Reflector task")
        offset, notes = action.get("offset"), reply.get("notes", "")
        if not isinstance(notes, str):
            raise InvalidEdit("Expected text working notes")
        if (
            type(offset) is not int
            or not 0 <= offset < len(view.text)
            or any(start <= offset < end for start, end in ranges)
        ):
            return _final_report(search, folder, view, index, ranges, message, notes)
        # Random access is legal. Stop at the next delivered interval to avoid paying for overlap.
        following = next((span for span in ranges if span[0] > offset), None)
        message = evidence_page(
            {**view.first(32), "read_ranges": ranges},
            view.text,
            {"task_id": view.task},
            offset,
            24_000,
            notes,
            fits,
            next_read_range=following,
        )
        end = message["page"]["end"]
        merged = []
        for lo, hi in sorted([*ranges, (offset, end)]):
            if merged and lo == merged[-1][1]:
                merged[-1] = (merged[-1][0], hi)
            else:
                merged.append((lo, hi))
        ranges = merged


def _final_report(search, folder, view, index, ranges, previous, notes):
    system = (
        "Finish the single-task ACE reflection now using the supplied public evidence. "
        "Trace reading is closed. " + REPORT_FORMAT + COST_GUIDANCE[search.cell.benchmark]
    )
    error = "The requested offset was already shown or outside the trajectory."
    for attempt in count(1):
        message = fit_material(
            lambda size: {
                **view.first(size),
                "action": "finish_report",
                "reason": error,
                "read_ranges": ranges,
                "previous_notes": excerpt(previous.get("notes", ""), size),
                "notes": excerpt(notes, size),
                "last_page_excerpt": excerpt(previous.get("page", {}).get("text", ""), size),
                "attempt": attempt,
            },
            lambda prompt: search.reflection_fits(prompt, system),
            1600,
        )
        freeze_request(folder, index + attempt, message, system)
        raw = search.improve(
            compact(message), system=system, json_mode=True, scope=f"ace/{folder.name}/final"
        )
        try:
            return _report(folder, view, json.loads(raw))
        except (InvalidEdit, json.JSONDecodeError) as exc:
            error = str(exc)
        # Replay earlier replies on resume. Limit a persistent format failure to one new final
        # attempt per invocation, leaving this round open and its patience untouched.
        marker = folder / f"final-error-{attempt}.json"
        relative = marker.relative_to(search.work)
        failure = {"error": error, "prompt_sha256": digest([system, message]), "reply_sha256": digest(raw)}
        replayed = marker.exists() or any(
            (root / relative).is_file() and read_json(root / relative) == failure
            for root in search.ace_reply_sources
        )
        bind(marker, failure)
        if not replayed:
            raise RuntimeError(f"Incomplete ACE Reflector report at {folder.name}; resume to retry: {error}")


def _report(folder, view, reply):
    if not isinstance(reply, dict):
        raise InvalidEdit("Expected a single-task Reflector report")
    conclusion = reply.get("conclusion") or reply.get("key_insight") or reply.get("reasoning")
    tags = reply.get("bullet_tags")
    if not isinstance(conclusion, str) or not conclusion.strip() or not isinstance(tags, list):
        raise InvalidEdit("A Reflector report needs a conclusion and bullet_tags")
    delivered = set(view.summary["injected_entries"])
    if len(tags) != len(delivered) or judgements(tags, delivered).keys() != delivered:
        raise InvalidEdit("Each delivered content version needs exactly one judgement")
    if any(not isinstance(t.get("evidence"), str) or not t["evidence"].strip() for t in tags):
        raise InvalidEdit("Each judgement needs its task evidence")
    report = {
        "task_id": view.task,
        "quality": view.summary["environment_feedback"]["official_score"],
        "tokens": view.summary["tokens"],
        "h0_quality": view.summary["h0_quality"],
        "h0_tokens": view.summary["h0_tokens"],
        "conclusion": conclusion,
        "bullet_tags": [{"id": t["id"], "tag": t["tag"], "evidence": t["evidence"]} for t in tags],
        "source": f"{folder.parent.name}/{folder.name}/report.json",
    }
    bind(folder / "report.json", {"report": report, "reply": reply})
    return report


def _curate(search, domain, folder, library, reports, counts, history):
    system = CURATOR + COST_GUIDANCE[domain]

    def render(limit):
        versions = {
            bid: {
                **v,
                "examples": {
                    tag: [{**e, "evidence": excerpt(e["evidence"], limit)} for e in examples]
                    for tag, examples in v["examples"].items()
                },
            }
            for bid, v in counts.items()
        }
        trials = [
            {
                **trial,
                "examples": [
                    {
                        "task": e["task"],
                        "quality_vs_parent": e["quality_vs_parent"],
                        "cost_vs_parent": e["cost_vs_parent"],
                        "excerpt": excerpt(
                            compact({k: e[k] for k in ("parent_outcome", "child_outcome", "child_output")}),
                            limit,
                        ),
                    }
                    for e in trial["examples"]
                ],
            }
            for trial in history
        ]
        return {
            "role": "ACE Curator",
            "task_contract": CONTRACT[domain],
            "current_playbook": library,
            "reports": [
                {
                    **r,
                    "bullet_tags": [
                        {**t, "evidence": excerpt(t["evidence"], limit)} for t in r["bullet_tags"]
                    ],
                }
                for r in reports
            ],
            "entry_usage_by_content": versions,
            "recent_author_trials": trials,
            "delivery_byte_cap": BYTE_LIMIT[domain],
        }

    message = fit_material(render, lambda p: search.reflection_fits(p, system), 1600)
    freeze_request(folder / "curator", 1, message, system)
    return search.improve(compact(message), system=system, json_mode=True, scope="ace/curator")


def _proposal(
    search: Search, state: Cursor, evidence: ProposalEvidence, ledger: UsageHistory, folder: Path
) -> dict:
    domain, parent = search.cell.benchmark, state.parent
    library = {bullet_id(b): b for b in parent.definition.get("bullets", [])}
    reports, usage, errors = [], [], []
    tasks = [r.task_id for r in evidence.before]
    binding = {
        "schema": "single_task_reflector",
        "parent": parent.id,
        "tasks": tasks,
        "measurement": search.measurement_binding(),
        "history": digest(state.history),
        "usage": digest(list(ledger.rows.values())),
        "window": search.reflection_window(1),
        "max_output": search.improver_max_output_tokens,
    }
    bind(folder / "evidence.json", binding)
    for index, (obs, ep, h0) in enumerate(
        zip(evidence.parent.observations, evidence.before, evidence.h0, strict=True), 1
    ):
        role_folder = folder / f"reflector-{index:02d}"
        view = TaskView.build(domain, obs, ep, h0, library)
        bind(role_folder / "source.json", {"summary": view.summary, "trajectory_sha256": digest(view.text)})
        report = None
        try:
            report = _reflect(search, role_folder, view, REFLECTOR + COST_GUIDANCE[domain])
            reports.append(report)
        except (InvalidEdit, json.JSONDecodeError) as error:
            errors.append({"task": view.task, "error": str(error)})
        usage.extend(
            usage_rows(
                domain,
                obs,
                ep,
                parent,
                report,
                source=report["source"] if report else f"{folder.name}/{role_folder.name}/source.json",
            )
        )
    detail = {
        "round": search.rounds + 1,
        "parent": parent.id,
        "generator_tasks": tasks,
        "reflection_evidence": reports,
        "parent_usage": usage,
        "operation_count": 0,
    }
    if errors:
        return {**detail, "trial": asdict(parent), "result": "invalid", "errors": errors}
    ledger.add(usage)
    response = _curate(search, domain, folder, library, reports, ledger.counts(), state.history)
    detail["curator_response"] = response
    try:
        edit = Edit.parse(response)
        trial = edit.apply(parent)
        detail.update(edit=asdict(edit), operation_count=edit.operations)
    except (InvalidEdit, json.JSONDecodeError) as error:
        return {**detail, "trial": asdict(parent), "result": "invalid", "error": str(error)}
    if edit.kind == "ABSTAIN":
        result = "abstained"
    elif trial == H0 or trial == parent or trial.id in search.budget.proposals:
        result = "duplicate"
    else:
        result = "pending"
    return {**detail, "trial": asdict(trial), "result": result}


def optimize(search: Search, *, checkpoint: Path | None = None) -> None:
    number = search.rounds + 1
    if (
        any((search.work / "current" / f"{number:04d}").glob("reply-*.json"))
        and not (search.work / "ace" / f"{number:04d}" / "evidence.json").exists()
    ):
        raise ValueError("Unfinished ACE batch lacks single-task evidence; resume with its original checkout")
    if saved_cursor := search.cursor:
        cursor = Cursor(
            Candidate(**saved_cursor["parent"]),
            saved_cursor["history"],
            [Path(p) for p in saved_cursor["previous_runs"]],
            saved_cursor.get("usage_sha256"),
        )
        checkpoint = None
    else:
        cursor = _restore(search, checkpoint) if checkpoint else Cursor()
    if search.phase != "evolve":
        _save(search, cursor)
        return
    pending = None
    if checkpoint is not None or search.recovering:
        saved = (checkpoint.parent if checkpoint is not None else search.work / "ace") / "pending.json"
        if saved.is_file():
            record = read_json(saved)
            if record["round"] == search.rounds + 1 and record["parent"] == cursor.parent.id:
                if "parent_usage" not in record:
                    raise ValueError("Incompatible ACE pending proposal: legacy batch reflection")
                pending = record
                atomic_json(search.work / "ace/pending.json", pending)
    if checkpoint and not search.cursor:
        search.cursor = cursor.record()
        search.save_checkpoint(None)
    search.ace_reply_sources = cursor.previous_runs
    ledger = UsageHistory.load([*cursor.previous_runs, search.work], search.rounds)
    if cursor.usage_sha256 is not None and cursor.usage_sha256 != digest(list(ledger.rows.values())):
        raise ValueError("Committed ACE entry evidence differs from checkpoint")
    _save(search, cursor)
    while True:
        if pending is None:
            search.check_round()
        number = search.rounds + 1
        batch = search.round_tasks(number)
        evidence = ProposalEvidence.load(search, cursor.parent, batch.n)
        folder = search.work / "ace" / f"{number:04d}"
        if pending is None:
            pending = _proposal(search, cursor, evidence, ledger, folder)
            atomic_json(search.work / "ace/pending.json", pending)
        trial = Candidate(**pending["trial"])
        result = pending["result"]
        accepted = False
        usage = list(pending["parent_usage"])
        if result == "pending":
            if trial.id not in search.budget.proposals:
                search.propose(trial)
            decision = search.evaluate(cursor.parent, trial, batch)
            history = evidence.outcome(search.cell.benchmark, decision)
            history["source"] = f"{number:04d}/author-trial.json"
            for example in history["examples"]:
                example["task"] = alias(search.cell.benchmark, example["task"])
            for obs in decision.n.child.observations:
                episode = Episode.collect(search.cell.benchmark, obs)
                usage.extend(
                    usage_rows(search.cell.benchmark, obs, episode, trial, source=f"{number:04d}/usage.json")
                )
            atomic_json(folder / "author-trial.json", history)
            cursor.history = [*cursor.history, history][-3:]
            accepted = decision.accepted
            result = "promoted" if accepted else "rolled_back"
            if accepted:
                search.nominate(trial)
                cursor.parent = trial
        bind(folder / "usage.json", usage)
        ledger.add(usage)
        cursor.usage_sha256 = digest(list(ledger.rows.values()))
        atomic_json(folder / "update.json", {**pending, "trial": trial.id, "result": result})
        search.cursor = cursor.record()
        search.finish_round(accepted)
        _save(search, cursor)
        pending = None
