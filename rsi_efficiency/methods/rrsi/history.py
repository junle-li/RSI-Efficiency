"""Project paired outcomes rendered in the pinned RRSI single-edit windows."""

from __future__ import annotations

from rsi_efficiency.common import read_json

UNASSESSED = "未评"
HISTORY_SCOPE = "final_revision_per_variant"


def edit_window(history):
    kept = []
    unmeasured = 0
    for row in reversed(history):
        if row["stage"] == UNASSESSED:
            if unmeasured >= 4:
                continue
            unmeasured += 1
        kept.append(row)
        if len(kept) == 40:
            break
    return kept[::-1]


def stage_result(batch):
    if batch is None:
        return UNASSESSED
    child, parent = batch["child"], batch["parent"]
    return {
        "tasks": batch["tasks"],
        "child_score": child["total_quality"],
        "score_delta_vs_parent": child["total_quality"] - parent["total_quality"],
        "score_delta_vs_h0": child["total_quality"] - batch["h0"]["total_quality"],
        "mean_paid_tokens": child["mean_total_tokens"],
        "mean_paid_token_delta_vs_parent": child["mean_total_tokens"] - parent["mean_total_tokens"],
    }


def legacy_round_entries(folder, number):
    path = folder / "round.json"
    if not path.is_file():
        raise ValueError(
            f"Cannot reconstruct final RRSI variant histories: missing {path}. "
            "The old edit_history may include superseded drafts."
        )
    entries = read_json(path)["variants"]
    if any(row["round"] != number for row in entries):
        raise ValueError(f"RRSI variant outcome belongs to another round in {path}")
    recorded = {(row["variant"], row["repair"]) for row in entries}
    # A compiled draft proves a version existed, even when its final outcome
    # was lost. A revision snapshot in the 'proposing' phase can also be left
    # by the normal quota check, so it alone does not prove a draft existed.
    for source in sorted(folder.glob("variant-*/*.json")):
        name, _, suffix = source.stem.partition("-")
        if name not in ("draft", "revision") or not suffix.isdecimal():
            continue
        key = int(source.parent.name.removeprefix("variant-")), int(suffix)
        if key not in recorded and (name == "draft" or read_json(source).get("draft") is not None):
            raise ValueError(f"Missing RRSI variant outcome in {path} for {source}")
    return entries


def records(folder, entries, variants):
    """Read one finalized round, including both variants and only the last measured stage per edit."""
    history, scoreboard = [], []
    outcomes = {
        i: {
            "variant": i,
            "result": "unmeasured",
            "reason": "no_draft",
            "stages": dict.fromkeys(("n", "m", "n+m"), UNASSESSED),
        }
        for i in range(1, variants + 1)
    }
    final = {}
    for row in entries:
        key = row["round"], row["variant"]
        if key not in final or row["repair"] > final[key]["repair"]:
            final[key] = row
        elif row["repair"] == final[key]["repair"]:
            raise ValueError(f"Ambiguous RRSI revision {row['repair']} for round/variant {key} at {folder}")

    for (number, variant), row in sorted(final.items()):
        repair = row["repair"]
        work = folder / f"variant-{variant}"
        edits = row.get("edits")
        detail = row.get("reason")
        if edits is None:
            # Legacy rows may only carry the declarations inside the final draft.
            draft = work / f"draft-{repair}.json"
            revision = work / f"revision-{repair}.json"
            if draft.is_file():
                declared = read_json(draft)
            elif revision.is_file() and (saved := read_json(revision)).get("draft") is not None:
                declared = saved["draft"]
            elif row["status"] == "no_edits":
                declared = {"edits": []}
            else:
                raise ValueError(
                    f"Cannot reconstruct final RRSI edits: need {draft} or the draft in {revision}"
                )
            edits = declared["edits"]
            detail = detail or declared.get("reason")
        stages = {s: stage_result(row.get("batches", {}).get(s)) for s in ("n", "m", "n+m")}
        stage = next((s for s in ("n+m", "n") if stages[s] != UNASSESSED), UNASSESSED)
        expected = row.get("feedback_stage") or {
            "screen_failed": "n",
            "expanded_failed": "n+m",
            "eligible": "n+m",
        }.get(row["status"])
        if expected and stage != expected:
            raise ValueError(
                f"Missing matching {expected} measurement for RRSI variant {variant} in {folder}/round.json"
            )
        result = "unmeasured"
        feedback = None
        if stage != UNASSESSED:
            result = (
                "inherited"
                if row["adopted"]
                else "qualified_runner_up"
                if row["status"] == "eligible"
                else "failed_gate"
            )
            path = work / f"feedback-{stage}.json"
            if not path.is_file():
                path = work / "attribution.json"
            if not path.is_file():
                raise ValueError(
                    f"Cannot reconstruct RRSI {stage} per-edit attribution: missing {work / f'feedback-{stage}.json'} and {path}"
                )
            feedback = read_json(path)
            if feedback["candidate"] != row["candidate"] or feedback["stage"] != stage:
                raise ValueError(f"RRSI attribution differs from the measured revision at {path}")
        summary = {
            "round": number,
            "variant": variant,
            "revision": repair,
            "candidate": row.get("candidate"),
            "stage": stage,
            "stages": stages,
            "result": result,
            "reason": row["status"],
        }
        outcomes[variant] = {**summary, "changes": [str(e.get("hypothesis", ""))[:160] for e in edits]}
        if detail:
            outcomes[variant]["detail"] = str(detail)[:240]
        predictions = {p["edit"]: p for p in feedback["predictions"]} if feedback else {}
        for edit in edits:
            item = {
                **summary,
                "edit_id": edit["id"],
                "component": edit.get("component"),
                "components": edit.get("components", [edit.get("component")]),
                "targets": edit.get("targets", []),
                "hypothesis": str(edit.get("hypothesis", ""))[:240],
                "bundle_size": len(edits),
                "measurement": "whole_candidate" if len(edits) > 1 else "single_edit",
            }
            history.append(item)
            if feedback:
                pred = predictions[item["edit_id"]]
                hits = pred["saved_tokens"]
                scoreboard.append(
                    {
                        **item,
                        "cost_lever": pred["cost_lever"],
                        "predicted": pred["predicted"],
                        "saved_tokens_on": hits,
                        "hit_rate": len(hits) / len(pred["predicted"]),
                        "observed_deltas": pred["observed_deltas"],
                        "lost_quality": pred["lost_quality"],
                        "unpredicted_regressions": [
                            a
                            for a, d in feedback["per_task"].items()
                            if d["delta_quality"] < 0 and a not in pred["predicted"]
                        ][:12],
                    }
                )
    return history, scoreboard, list(outcomes.values())
