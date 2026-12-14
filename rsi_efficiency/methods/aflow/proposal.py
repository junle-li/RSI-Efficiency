"""One graph submission with read-only access to this parent's evolve evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from random import Random

from rsi_efficiency.catalog import payload
from rsi_efficiency.common import atomic_json, digest, file_hash, read_json
from rsi_efficiency.evolution import EVOLVE_GATE_GUIDANCE
from rsi_efficiency.methods.aflow.evidence import decisions
from rsi_efficiency.methods.aflow.graph import BUILTINS, STAGES, catalog
from rsi_efficiency.methods.candidate import H0
from rsi_efficiency.methods.episode_pairs import arm, paired
from rsi_efficiency.methods.reflection_context import ContextOverflow, ContextPages, compact, page
from rsi_efficiency.methods.rrsi.evidence import Trace, summarize
from rsi_efficiency.recovery import bind

INSTRUCTIONS = f"""Make one small change to this AFlow graph or its prompts (one to five source lines).
Submit complete <modification>, <graph>, <prompt> fields, with unquoted Python and no fences.
Keep native terminal operators. Use the listed builtins/operators and prompt_custom.NAME constants.
{EVOLVE_GATE_GUIDANCE}
Trigger a change on n and achieve positive attributable net savings on n+m.
Identical main requests earn no credit for random output length.
Reviews are fully paid. The root executes native calls. Stage usage gives calls, input, output, total.
Paid calls list stage/input/output/total in order. Graph branch rows list stage, lines, operators, signals, reviews, hop bound and forced final."""
READ_INSTRUCTIONS = """Before submitting you may reply with a single read-only JSON action. Each read uses a Reflection call.
{"action":"list_traces"}
{"action":"read_trace","task_id":"...","from_step":1,"to_step":2,"offset":0,"limit":8000}
{"action":"list_experience","offset":0,"limit":8000}
{"action":"read_experience","child":"...","view":"summary","offset":0,"limit":8000}
Use view=full for the measured public edge. Offsets count characters. Include 'notes' to carry observations
forward. All n traces are available, including expensive successes. The short table is not a trace."""


NO_PROGRESS_LIMIT = 3
FINAL_SUBMISSION = (
    "FINAL SUBMISSION ONLY. Three consecutive reads returned no new evidence. "
    "This is your last Reflection call this round. Submit one valid graph modification now "
    "using the three XML fields. Any read request or invalid submission closes the round."
)


class StalledReads(ValueError):
    """The final submission opportunity ended without a valid graph."""


@dataclass(frozen=True)
class ReadTarget:
    key: tuple[str, ...]
    text: str
    origin: int = 0
    header: str = ""

    def render(self, offset, limit):
        return self.header + page(self.text, offset, limit)

    def deliver(self, pages, brief, offset, limit, notes):
        # Only fixed evidence can become a read_context reference. Working notes
        # and the actual page travel as an attachment, even when the base is paged.
        while True:
            result = self.render(offset, limit)
            end = min(len(self.text), offset + limit)
            try:
                prompt, _ = pages.fit(
                    brief, None, "\nWorking notes: " + notes + "\n=== READ RESULT ===\n" + result
                )
                return prompt, (self.origin + offset, self.origin + end)
            except ContextOverflow:
                if notes:
                    notes = notes[: len(notes) // 2]
                elif end - offset > 1:
                    limit = (end - offset) // 2
                else:
                    raise


def _new_coverage(covered, key, start, end):
    """Union of actually delivered character ranges in this immutable target."""
    ranges = covered.setdefault(key, [])
    if start == end or any(lo <= start and end <= hi for lo, hi in ranges):
        return False
    merged = []
    for lo, hi in sorted([*ranges, (start, end)]):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    covered[key] = merged
    return True


def _read_action(raw):
    text = raw.strip()
    if text.startswith("```json"):
        text = text[7:].removesuffix("```").strip()
    if not text.startswith(("{", "[")) and not raw.lstrip().startswith("```json"):
        if any(field in text for field in ("<modification", "<graph", "<prompt")):
            return None
        return {"action": "invalid_read_action"}
    try:
        action = json.loads(text)
        if isinstance(action, dict):
            # The read journal must round-trip before this action can run.
            json.dumps(action, ensure_ascii=False, allow_nan=False).encode()
            return action
    except (ValueError, RecursionError):
        pass
    return {"action": "invalid_read_action"}


def _branches(obs):
    rows = decisions(obs)
    if rows:
        return [
            [s.stage, s.lines, s.operators, s.signals, s.reviews, s.hop_bound, s.forced_final] for s in rows
        ]
    return [[call["stage"], "native"] for call in obs.trial.metrics["calls"]]


class ProposalEvidence:
    def __init__(self, search, parent, records, baseline, current, families, folder):
        if baseline.candidate != H0 or current.candidate not in (H0, parent):
            raise ValueError("AFlow requires the paired H0 and generating execution parent")
        self.families = families
        self.children = families.measured(parent.id)
        self.traces = {}
        self.rows = []
        eligible = []
        diagnostics = {}
        domain = search.cell.benchmark
        for task, (h0, obs) in zip(records, paired(baseline, current), strict=True):
            tid = obs.trial.task_id
            if (task.split, task.benchmark, task.task_id, obs.trial.seed) != (
                "evolve",
                domain,
                tid,
                search.seeds.test,
            ) or tid in self.traces:
                raise ValueError("AFlow evidence requires the sampled evolve tasks and execution seed")
            summary = summarize(domain, obs)
            self.traces[tid] = Trace.from_observation(summary, obs)
            metrics = obs.trial.metrics
            self.rows.append(
                {
                    "id": tid,
                    "h0": arm(h0),
                    "parent": arm(obs),
                    "stages": {s: [u.calls, u.input, u.output, u.total] for s, u in summary.stages.items()},
                    "branches": _branches(obs),
                    "calls": [
                        [c["stage"], c.get("prompt_tokens"), c.get("completion_tokens"), c["total_tokens"]]
                        for c in metrics["calls"]
                    ],
                    "steps": len(obs.trace),
                }
            )
            if domain == "IFB":
                strict = metrics.get("strict_all")
                failed = (
                    strict is False
                    if strict is not None
                    else metrics.get("status", "completed") == "completed" and obs.trial.quality == 0
                )
            else:
                f1 = metrics.get("answer_f1")
                failed = f1 is not None and f1 < 0.3
            if failed:
                eligible.append(tid)
                diagnostics[tid] = (task, obs.trial.answer)
        number = search.rounds + 1
        path = folder / "evidence.json"
        binding = {
            "parent_graph": parent.id,
            "context_window": search.reflection_window(1),
            "max_output_tokens": search.improver_max_output_tokens,
            "execution_parent": current.candidate.id,
            "round": number,
            "seed": search.seeds.test,
            "n": list(self.traces),
            "public_sha256": digest([self.rows, [(t.header(), t.events) for t in self.traces.values()]]),
            "children": [[c, r["sha256"]] for c, r in self.children.items()],
        }
        selected = (
            read_json(path)["diagnostics"]
            if path.is_file()
            else Random(digest(["aflow-logs", domain, search.seeds.search, number, parent.id])).sample(
                eligible, min(3, len(eligible))
            )
        )
        if (
            len(set(selected)) != min(3, len(eligible))
            or len(selected) != len(set(selected))
            or set(selected) - set(eligible)
        ):
            raise ValueError("Frozen AFlow diagnostics differ from the eligible parent failures")
        self.logs = []
        for tid in selected:
            task, prediction = diagnostics[tid]
            question = payload(task)["prompt" if domain == "IFB" else "question"]
            self.logs.append(
                {
                    "id": tid,
                    "task": question,
                    "prediction": prediction,
                    "outcome": self.traces[tid].summary.outcome,
                    "trace": self.traces[tid].events,
                }
            )
        bind(path, {**binding, "diagnostics": selected, "logs_sha256": digest(self.logs)})
        self.base = "\n".join(
            [
                INSTRUCTIONS,
                READ_INSTRUCTIONS,
                "=== PARENT GRAPH AND PROMPTS ===",
                compact(
                    {
                        "benchmark": domain,
                        "graph": parent.definition["graph"],
                        "prompt": parent.definition["prompt"],
                        "parent_graph": parent.id,
                        "parent_performance": current.record(),
                    }
                ),
                "=== OPERATORS ===",
                compact({"operators": catalog(domain), "stages": STAGES[domain], "builtins": BUILTINS}),
                "=== PAIRED PARENT TABLE ===",
                compact(self.rows),
            ]
        )
        self.summaries = compact(
            [{k: v for k, v in entry.items() if k != "sha256"} for entry in self.children.values()]
        )
        self.index = compact(
            [{k: entry[k] for k in ("round", "child", "result")} for entry in self.children.values()]
        )

    def initial(self, fits):
        title = "\n=== DIRECT CHILD EXPERIENCE ===\n"
        logs = "\n=== DIAGNOSTIC LOGS ===\n"
        details = logs + compact(self.logs)
        full = self.base + title + self.summaries + details
        if fits(full):
            return full
        base = self.base + title + self.index
        prompt = base + details
        if fits(prompt) or not self.logs:
            return prompt
        # Preserve the selected failures and their public fields. Each trace is independently readable.
        reduced = (
            base
            + logs
            + compact(
                [
                    {**{k: v for k, v in log.items() if k != "trace"}, "trace_ref": log["id"]}
                    for log in self.logs
                ]
            )
        )
        return (
            reduced
            if fits(reduced)
            else base + logs + compact([{"trace_ref": log["id"]} for log in self.logs])
        )

    def target(self, action):
        kind = action.get("action")
        if kind == "list_traces":
            return ReadTarget((kind,), compact(self.rows))
        if kind == "read_trace":
            tid = action.get("task_id")
            trace = self.traces.get(tid)
            if trace is None:
                raise ValueError("Choose a task_id from this round's table")
            start = action.get("from_step", 1)
            last = len(trace.events)
            end = action.get("to_step")
            end = last if end is None else end
            if last == 0 and type(start) is int and start == 1 and action.get("to_step") is None:
                return ReadTarget((kind, tid), trace.header())
            if type(start) is not int or type(end) is not int or not 1 <= start <= last or end < start:
                raise ValueError("Invalid inclusive trace step range")
            end = min(end, last)
            # Use positions in the full rendered trace so different step bounds
            # that return the same text at the same location count as a revisit.
            origin = sum(len(line) + 1 for line in trace.lines(True, 1, start - 1))
            return ReadTarget(
                (kind, tid), "\n".join(trace.lines(True, start, end)), origin, trace.header() + "\n"
            )
        if kind == "list_experience":
            return ReadTarget((kind,), self.summaries)
        if kind == "read_experience":
            child = action.get("child")
            entry = self.children.get(child)
            if entry is None:
                raise ValueError("Choose a measured direct child from this parent's index")
            view = action.get("view", "summary")
            if view not in ("summary", "full"):
                raise ValueError("Choose summary or full")
            return ReadTarget(
                (kind, child, view),
                compact(entry["summary"] if view == "summary" else self.families.full(entry)),
            )
        raise ValueError("Use a listed read action or submit the three XML fields")

    def read(self, action):
        target = self.target(action)
        return target.render(action.get("offset", 0), action.get("limit", 8000))


def propose_graph(search, parent, records, baseline, current, families, folder):
    path = folder / "proposal.json"
    binding = {"parent": parent.id, "proposal_tasks": [r.task_id for r in records]}
    if path.is_file():
        saved = read_json(path)
        if any(saved[k] != v for k, v in binding.items()):
            raise ValueError("Frozen AFlow proposal belongs to another parent or sample")
        if "evidence_sha256" in saved:
            evidence_path = folder / "evidence.json"
            if (
                not evidence_path.is_file()
                or file_hash(evidence_path) != saved["evidence_sha256"]
                or digest(saved["reply"]) != saved["reply_sha256"]
            ):
                raise ValueError(f"Frozen AFlow evidence or final reply differs at {folder}")
            ProposalEvidence(search, parent, records, baseline, current, families, folder)
        if saved.get("exit_reason") == "read_no_progress":
            raise StalledReads(saved["detail"])
        return saved["reply"]
    first_read = folder / "reads/0001.json"
    if first_read.is_file() and "consecutive_no_progress" not in read_json(first_read):
        raise ValueError(
            f"Unfinished legacy AFlow reads at {first_read} lack progress state; resume with the original checkout"
        )
    evidence = ProposalEvidence(search, parent, records, baseline, current, families, folder)
    pages = ContextPages(search.reflection_fits)
    initial = evidence.initial(search.reflection_fits)
    prompt, _ = pages.fit(initial, None)
    brief = evidence.base + "\n=== MEASURED DIRECT CHILD INDEX ===\n" + evidence.index
    reads = consecutive = 0
    covered = {}
    search.reflection_scope = "aflow/proposal"
    while True:
        final_only = consecutive == NO_PROGRESS_LIMIT
        raw = search.improve(prompt)
        action = _read_action(raw)
        if action is None or final_only:
            stalled = final_only and action is not None
            saved = {
                **binding,
                "reply": raw,
                "reads": reads,
                "reply_sha256": digest(raw),
                "evidence_sha256": file_hash(folder / "evidence.json"),
                "consecutive_no_progress": consecutive,
                "final_submission_only": final_only,
                "exit_reason": "read_no_progress" if stalled else "submitted",
            }
            if stalled:
                saved["detail"] = (
                    "Malformed response on the final submission-only call"
                    if action.get("action") == "invalid_read_action"
                    else "Read requested on the final submission-only call"
                )
            atomic_json(path, saved)
            if stalled:
                raise StalledReads(saved["detail"])
            return raw

        reads += 1
        row = {"action": action}
        try:
            if action.get("action") == "read_context":
                ref = action.get("ref")
                if not isinstance(ref, str) or ref not in pages.parts:
                    raise ValueError("Unknown context reference")
                target = ReadTarget(("read_context", ref), pages.parts[ref], header=f"Page {ref}:\n")
            else:
                target = evidence.target(action)
            prompt, span = target.deliver(
                pages, brief, action.get("offset", 0), action.get("limit", 8000), str(action.get("notes", ""))
            )
            progress = _new_coverage(covered, target.key, *span)
            row.update(
                target=list(target.key),
                returned_range=list(span),
                result="new_evidence" if progress else "empty_page" if span[0] == span[1] else "already_read",
            )
        except (ValueError, TypeError) as exc:
            progress = False
            row.update(result="invalid_read", detail=str(exc))
            prompt, _ = pages.fit(brief, None, "\nRead error: " + str(exc))
        consecutive = 0 if progress else consecutive + 1
        final_only = consecutive == NO_PROGRESS_LIMIT
        if final_only:
            final_base = initial.replace(READ_INSTRUCTIONS, "", 1)
            notice = "\n" + FINAL_SUBMISSION
            if not search.reflection_fits(final_base + notice):
                # Prioritize the graph and the paired table over the diagnostic logs.
                final_base = brief.replace(READ_INSTRUCTIONS, "", 1)
            prompt, _ = pages.fit(final_base, None, notice, allow_reads=False)
        bind(
            folder / "reads" / f"{reads:04d}.json",
            {
                **row,
                "consecutive_no_progress": consecutive,
                "final_submission_only": final_only,
                "next_request_sha256": digest([None, prompt]),
            },
        )
