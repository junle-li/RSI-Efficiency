"""Character-addressable public TRAIN dialogue for a single frozen proposal round."""

from __future__ import annotations

import json

from rsi_efficiency.common import digest
from rsi_efficiency.methods.harnessmm.policy import OPTIMIZER_OBJECTIVE
from rsi_efficiency.methods.reflection_context import compact, evidence_page, excerpt, fit_material
from rsi_efficiency.recovery import bind


class InvalidProposal(ValueError):
    pass


def decode(raw):
    try:
        body = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InvalidProposal("Expected a JSON object from the proposer") from exc
    if not isinstance(body, dict):
        raise InvalidProposal("Expected a JSON object from the proposer")
    return body


ACTIONS = (
    'Use {"action":"list_candidates","offset":0}, read_candidate with candidate (ID or canonical instruction), '
    "read_task with task_id (current n alias), read_panel with task_id, read_round with round (recent TRAIN), "
    "or read_trace with task_id. All take character offset, optional positive limit and string notes. "
    "Continue at next_offset. Cite at least two distinct TRAIN aliases actually displayed, or abstain. "
    "Continuation citation_aliases lists previously shown aliases. You may also cite TRAIN task IDs "
    "shown in the current evidence page. "
    "enabled_execution is the paid enabled arm. oof_prediction selects paired outcomes out of fold. "
    "frozen_execution is the measured branch of the frozen policy. protocol_h0 uses paired H0. "
    "A null field means unavailable. Raw arm deltas describe the observed episodes."
)


def compact_row(row, limit):
    # Keep each measured arm and its exact score/cost on the first screen even at the smallest budget.
    if limit < 128:
        return {
            "task": {
                "task_id": row["task"]["task_id"],
                "public_key": row["task"]["public_key"],
                "public_prompt": excerpt(row["task"]["public_prompt"], max(32, limit)),
            },
            "parent_branch": row.get("parent_branch"),
            **{
                k: {
                    m: v
                    for m, v in row[k].items()
                    if m in ("quality", "total_tokens", "calls", "prompt_tokens", "completion_tokens")
                }
                for k in ("parent", "h0", "authorship_only", "enabled")
                if k in row
            },
        }
    return {
        **row,
        "task": {**row["task"], "public_prompt": excerpt(row["task"]["public_prompt"], limit)},
        "visible_native_turns": [
            {**t, "reply": excerpt(t["reply"], limit)} if "reply" in t else t
            for t in row["visible_native_turns"]
        ],
    }


def first_page(base, parent, fixed, panel, history, archive, traces, experiments, fits):
    def render(limit):
        recent = []
        for item in history:
            summary = {k: v for k, v in item.items() if k != "train_evidence"}
            if limit >= 256:
                summary["train_evidence"] = [compact_row(r, limit) for r in item["train_evidence"]]
            else:
                summary["train_tasks"] = len(item["train_evidence"])
            recent.append(summary)
        return {
            **base,
            **parent,
            "measured_control_policy": fixed,
            "training_evidence": [compact_row(r, limit) for r in panel],
            "unfitted_experiments": experiments if limit >= 128 else [],
            "previous_train_decisions": recent,
            "previous_candidates": len(archive.entries),
            "parent_trace_characters": {k: len(v) for k, v in traces.items()},
        }

    return fit_material(render, fits, 1600)


def request_source(action, archive, traces, panel, history):
    kind = action.get("action")
    key = action.get("task_id")
    if kind == "read_trace" and isinstance(key, str) and key in traces:
        return {"kind": kind, "alias": key}, traces[key], ()
    if kind == "read_task" and isinstance(key, str) and key in traces:
        rows = archive.same_task(key)
        return (
            {"kind": kind, "alias": key},
            "\n".join(map(compact, rows)) or "No prior TRAIN candidates.",
            (key,),
        )
    if kind == "read_panel" and isinstance(key, str) and key in traces:
        return {"kind": kind, "alias": key}, compact(panel[key]), (key,)
    if kind == "list_candidates":
        rows = (compact(e["summary"]) for e in archive.entries.values())
        return {"kind": kind}, "\n".join(rows) or "No prior TRAIN candidates.", ()
    if kind == "read_candidate" and isinstance(ref := action.get("candidate"), str):
        if entry := archive.candidate(ref):
            # Detail pages expose the historical public proposal panel. Fit task membership
            # is available only through a lookup on a current n alias.
            head = entry["summary"]
            details = [
                {
                    **r,
                    "candidate_train": entry["fit_rows"].get(r["task"]["task_id"]),
                    "frozen_execution": archive.frozen.get(head["frozen_policy"], {}).get(
                        r["task"]["task_id"]
                    ),
                }
                for r in entry["panel"]
            ]
            return (
                {"kind": kind, "candidate": head["candidate"]},
                "\n".join(map(compact, [head, *details])),
                tuple(r["task"]["task_id"] for r in entry["panel"]),
            )
    if kind == "read_round" and type(number := action.get("round")) is int:
        if item := next((item for item in history if item["round"] == number), None):
            return (
                {"kind": kind, "round": number},
                compact(item),
                tuple(r["task"]["task_id"] for r in item["train_evidence"]),
            )
    raise ValueError("Unknown action or reference in this public TRAIN snapshot")


def lookup_reference(action):
    kind = action.get("action")
    if kind in ("read_trace", "read_task", "read_panel"):
        return [kind, action.get("task_id")]
    if kind == "read_candidate":
        return [kind, action.get("candidate")]
    if kind == "read_round":
        return [kind, action.get("round")]
    return [kind]


def fit_hypotheses(panel, policy_fields, archive):
    """Unfitted, executable experiments supported by contrasts in the public n panel."""
    rows = [row for row in panel if row["task"]["supported"]]
    fixed = policy_fields["measured_control_policy"]
    base = policy_fields["parent_instruction"] or fixed
    hypotheses = []

    def offer(policy, question, examples):
        instruction = json.dumps(policy, sort_keys=True, separators=(",", ":"))
        if archive.candidate(instruction):
            return
        hypotheses.append(
            {
                "question": question,
                "instruction": instruction,
                "fixed_control_examples": [
                    {
                        "task_id": r["task"]["task_id"],
                        "quality_h0_author_enabled": [
                            r[k]["quality"] for k in ("h0", "authorship_only", "enabled")
                        ],
                        "tokens_h0_author_enabled": [
                            r[k]["total_tokens"] for k in ("h0", "authorship_only", "enabled")
                        ],
                        "enabled_author_by_stage": r["enabled"].get("author_by_stage"),
                        "enabled_native_by_stage": r["enabled"].get("native_by_stage"),
                        "confirmed_callbacks": r["replacement_evidence"]["receipt_confirmed_callbacks"],
                    }
                    for r in examples
                ],
            }
        )

    cheaper = [
        r
        for r in rows
        if r["eligible_policy_delta"]["tokens"] < 0 and r["eligible_policy_delta"]["quality"] >= 0
    ]
    adverse = [
        r
        for r in rows
        if r["eligible_policy_delta"]["tokens"] > 0 or r["eligible_policy_delta"]["quality"] < 0
    ]
    if cheaper and adverse:
        offer(
            fixed,
            "Can grouped routing of the measured control isolate lower-cost episodes "
            "while meeting the score floor?",
            [cheaper[0], adverse[0]],
        )

    for stage in policy_fields["eligible_stages"]:
        if [stage] == fixed["author_stages"] or [stage] == base["author_stages"]:
            continue
        opportunity = next(
            (
                r
                for r in rows
                if any(r["enabled"].get(k, {}).get(stage, 0) for k in ("author_by_stage", "native_by_stage"))
            ),
            None,
        )
        if not opportunity:
            continue
        burden = next(
            (
                r
                for r in adverse
                if r is not opportunity
                and any(
                    count
                    for other, count in r["enabled"].get("author_by_stage", {}).items()
                    if other != stage
                )
            ),
            None,
        )
        if burden:
            offer(
                {**base, "author_stages": [stage]},
                f"Does authoring only at {stage} avoid paid work at other stages and retain useful callbacks?",
                [opportunity, burden],
            )
    return hypotheses


FIT_GUIDANCE = (
    "Select one falsifiable instruction for a grouped TRAIN fit. A negative average on the fixed arms "
    "can motivate a narrower stage choice or selective routing with H0 elsewhere. The panel need not "
    "pass the deployment gates. The fitter tests those hypotheses. Panel deltas alone cannot attribute "
    "savings to callback replacements. You may choose, edit or reject the suggested experiments."
)


def dialogue(search, parent, panel, recent, archive, traces, folder, settings, policy_fields, saved):
    base = {
        "benchmark": search.cell.benchmark,
        "execution_seed": search.seeds.test,
        "objective": OPTIMIZER_OBJECTIVE,
        "current_parent": parent.id,
        "eligible_stages": policy_fields["eligible_stages"],
        "queries": ACTIONS,
    }
    parents = {k: policy_fields[k] for k in ("parent_instruction", "parent_router")}
    recent = [{**item, "round": index} for index, item in enumerate(recent, search.rounds + 1 - len(recent))]
    snapshot = {
        "schema": "public_train_dialogue",
        "context": archive.context,
        "parent": parent.id,
        "history": archive.releases,
        "recent_sha256": digest(recent),
        "panel_sha256": digest(panel),
        "trace_sha256": {k: digest(v) for k, v in traces.items()},
        "policy": digest(policy_fields),
        "page_characters": settings.trace_page_characters,
        "window": search.reflection_window(1),
        "max_output": search.improver_max_output_tokens,
    }
    bind(folder / "evidence.json", snapshot)
    snapshot_id = digest(snapshot)
    experiments = fit_hypotheses(panel, policy_fields, archive)
    initial = first_page(
        {**base, "fit_guidance": FIT_GUIDANCE},
        parents,
        policy_fields["measured_control_policy"],
        panel,
        recent,
        archive,
        traces,
        experiments,
        search.reflection_fits,
    )
    if saved is not None:
        if (
            saved.get("snapshot") != snapshot_id
            or digest(initial) != digest(saved["request"])
            or digest({k: v for k, v in saved.items() if k != "sha256"}) != saved.get("sha256")
        ):
            raise ValueError("Incompatible HarnessMM proposal checkpoint or TRAIN evidence")
        return decode(saved["reply"]), set(saved["visible_aliases"])
    message = initial
    visible = set(traces)
    for item in initial["previous_train_decisions"]:
        visible.update(r["task"]["task_id"] for r in item.get("train_evidence", []))
    rows = {r["task"]["task_id"]: r for r in panel}
    transcript = []
    seen = set()
    while True:
        bind(
            folder / "requests" / f"{len(transcript) + 1:04d}.json",
            {"snapshot": snapshot_id, "message": message},
        )
        raw, _ = search.improve_with_usage(
            compact(message),
            json_mode=True,
            scope="harnessmm/" + (transcript[-1]["kind"] if transcript else "proposal"),
        )
        reply = decode(raw)
        if "action" not in reply and "read_trace" not in reply:
            if (
                reply == {"instruction": "", "supporting_task_ids": []}
                and not transcript
                and recent
                and recent[-1].get("train_status") == "abstained"
                and experiments
            ):
                record = {
                    "kind": "review_abstention",
                    "citation_aliases": sorted(visible),
                    "initial_reply": reply,
                }
                message = fit_material(
                    lambda size: {
                        **base,
                        **parents,
                        **record,
                        "fit_guidance": FIT_GUIDANCE,
                        "unfitted_experiments": experiments if size else experiments[:1],
                        "request": "The previous round also abstained. Consider the paired examples below. "
                        "Submit one instruction for TRAIN, query more evidence, or confirm abstention "
                        "with the same empty answer.",
                    },
                    search.reflection_fits,
                    1,
                )
                transcript.append(record)
                continue
            break
        action = (
            reply if "action" in reply else {**reply, "action": "read_trace", "task_id": reply["read_trace"]}
        )
        notes = action.get("notes", "")
        continuation = {**base, "citation_aliases": sorted(visible)}
        # A missing target never reaches pagination. Its offsets, limits and notes have no effect.
        lookup = lookup_reference(action)
        try:
            header, source, aliases = request_source(action, archive, traces, rows, recent)
            # Invalid ranges on the same resolved source yield the same error page.
            lookup = header
            offset, limit = action.get("offset", 0), action.get("limit", settings.trace_page_characters)
            if type(limit) is int:
                limit = min(limit, settings.trace_page_characters)
            if type(limit) is not int or not isinstance(notes, str):
                raise ValueError("Use a positive character limit and text notes")
            message = evidence_page(
                continuation,
                source,
                header,
                offset,
                limit,
                notes,
                search.reflection_fits,
            )
            page = message["page"]
            shown = {alias for alias in aliases if '"task_id":' + compact(alias) in page["text"]}
            visible.update(shown)
            record = {
                **header,
                "offset": offset,
                "end": page["end"],
                "next_offset": page["next_offset"],
                "source_sha256": digest(source),
                "visible_aliases": sorted(shown),
            }
            signature = digest(record)
        except ValueError as error:
            record = {"kind": "error", "error": str(error)}
            signature = digest([lookup, record])
            message = fit_material(
                lambda n: {
                    **continuation,
                    **record,
                    "notes": excerpt(notes, n) if isinstance(notes, str) else "",
                },
                search.reflection_fits,
                8000,
            )
        if signature in seen:
            raise InvalidProposal("Repeated TRAIN page or invalid lookup")
        seen.add(signature)
        transcript.append({**record, "citation_aliases": continuation["citation_aliases"]})
    record = {
        "snapshot": snapshot_id,
        "request": initial,
        "pages_read": transcript,
        "visible_aliases": sorted(visible),
        "reply": raw,
    }
    bind(folder / "proposal.json", {**record, "sha256": digest(record)})
    return reply, visible
