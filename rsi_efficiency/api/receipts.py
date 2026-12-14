"""Per-dispatch broker receipts and their projections into the experiment ledgers."""

from collections.abc import Iterable
from pathlib import Path

from rsi_efficiency.common import atomic_json, digest, read_json
from rsi_efficiency.grading import GradingIssue


def tokens(call: dict) -> int:
    return (call.get("usage") or {}).get("counts", {}).get("total_tokens", 0)


def reflection_directory(path: Path, attempt: int) -> Path:
    return path.with_suffix(".dispatches") / f"{attempt:04d}"


def reconcile(audit: dict, directory: Path) -> tuple[dict, str | None]:
    """Overlay the broker's receipts, including a reply delivered after client death."""
    calls = list(audit["calls"])
    by_id = {c["dispatch_id"]: i for i, c in enumerate(calls) if "dispatch_id" in c}
    inflight = audit.get("inflight")
    confirmed = audit["confirmed_total_tokens"]
    response = None
    observed = set()
    for path in directory.glob("*.json"):
        row = read_json(path)
        identifier = row["dispatch_id"]
        if identifier != path.stem or row["state"] not in {"dispatched", "completed", "failed", "unknown"}:
            raise GradingIssue("integrity_failed", f"Broker dispatch identity differs at {path}")
        observed.add(identifier)
        call = row["call"]
        if call.get("dispatch_id") != identifier:
            raise GradingIssue("integrity_failed", f"Broker call identity differs at {path}")
        if identifier in by_id:
            i = by_id[identifier]
            if i + 1 != row["number"]:
                raise GradingIssue("integrity_failed", f"Broker call order differs at {path}")
            previous = calls[i]
            if (previous.get("status") == "completed" or
                    previous.get("status") == "failed" and not previous.get("outcome_unknown")) and previous != call:
                raise GradingIssue("integrity_failed", f"Confirmed call differs from broker receipt at {path}")
            confirmed += tokens(call) - tokens(calls[i])
            calls[i] = call
        elif inflight and inflight.get("dispatch_id") == identifier and row["number"] == len(calls) + 1:
            calls.append(call)
            confirmed += tokens(call)
        else:
            raise GradingIssue("integrity_failed", f"Broker receipt has no matching dispatch at {path}")
        if row["state"] in {"completed", "failed"} and inflight and inflight.get("dispatch_id") == identifier:
            inflight = None
        elif row["state"] in {"dispatched", "unknown"}:
            inflight = {"dispatch_id": identifier, "call": row["number"], "role": call["role"], "stage": call["stage"]}
        if "response" in row:
            response = row["response"]
    if audit.get("broker_receipts") and any(c.get("status") == "completed" and c.get("dispatch_id") not in observed
                                          for c in calls):
        raise GradingIssue("integrity_failed", f"Missing confirmed broker receipt in {directory}")
    merged = {**audit, "calls": calls, "confirmed_total_tokens": confirmed}
    if inflight is None:
        merged.pop("inflight", None)
    else:
        merged["inflight"] = inflight
    if response is not None:
        merged["status"] = "completed"
    if merged["status"] == "completed":
        merged["counted_total_tokens"] = confirmed
    return merged, response


def attempt_receipt(path: Path, *, materialize: bool = False) -> dict:
    original = read_json(path)
    directory = path.parent / "dispatches"
    if not directory.exists() and not original.get("broker_receipts"):
        return original
    merged, _ = reconcile(original, directory)
    if materialize and original != merged:
        atomic_json(path, merged)
    return merged


def reflection_receipt(path: Path, *, recover_reply: bool = False) -> dict:
    original = read_json(path)
    if "attempts" not in original:
        return original
    merged = {**original, "attempts": []}
    for number, attempt in enumerate(original["attempts"], 1):
        audit, response = reconcile(attempt, reflection_directory(path, number))
        merged["attempts"].append(audit)
        if response is not None and recover_reply:
            merged.update(response=response, counted_total_tokens=audit["counted_total_tokens"])
    if recover_reply and original != merged:
        atomic_json(path, merged)
    return merged


def confirmed_usage(audits: Iterable[dict]) -> int:
    total = 0
    seen = {}
    for audit in audits:
        total += audit["confirmed_total_tokens"]
        for call in audit.get("calls", ()):
            if identifier := call.get("dispatch_id"):
                signature = digest(call)
                if identifier in seen:
                    if seen[identifier] != signature:
                        raise GradingIssue("integrity_failed", f"Conflicting receipts for dispatch {identifier}")
                    total -= tokens(call)
                seen[identifier] = signature
    return total
