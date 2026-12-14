"""Choose the next actor path from the same public conversation the native agent sees."""

import json
import re

from rsi_efficiency.common import digest

_CONFIRM = re.compile(
    r"\b(confirm(?:ation)?|consent|authoriz\w*|approval|approve|permission|go ahead|proceed|agree)\b", re.I
)
_UPDATE = re.compile(
    r"\b(cancel|exchange|return|change|update|modify|purchase|buy|book|pay|charge|remove|add|enable|disable|transfer|upgrade|downgrade)\b",
    re.I,
)


def boundary(public, is_mutating, last_error):
    last = public[-1]
    users = [i for i, m in enumerate(public) if m["role"] == "user"]
    start = users[-1] if users else 0
    user = public[start]["content"] if users else ""
    prior_speech = next(
        (m["content"] for m in reversed(public[:start]) if m["role"] == "assistant" and m["content"]), ""
    )
    consent_turn = bool(
        _CONFIRM.search(user or "") or _UPDATE.search(user or "") or _CONFIRM.search(prior_speech)
    )
    if last["role"] != "tool":
        return "confirmation" if consent_turn else "user_turn"

    # Reconstruct only the public tools in this user epoch. A write breaks continuity of read observations.
    calls = {}
    seen = set()
    kind = "unmatched_receipt"
    for msg in public[start:]:
        if msg["role"] == "assistant":
            calls.update({c["id"]: (c["function"], len(msg["tool_calls"])) for c in msg["tool_calls"] or []})
        elif msg["role"] == "tool":
            root = calls.get(msg["tool_call_id"])
            if root is None:
                kind = "unmatched_receipt"
                continue
            call, turn_size = root
            args = json.loads(call["arguments"])
            signature = digest([call["name"], args, msg["content"]])
            if is_mutating(call["name"]):
                seen.clear()
                kind = "write"
            elif signature in seen:
                kind = "repeated_no_progress"
            elif turn_size != 1:
                kind = "native_multi_action"
            else:
                kind = "read_success"
            seen.add(signature)
    if last_error:
        return "error"
    if kind == "read_success" and (consent_turn or _CONFIRM.search(last["content"] or "")):
        return "confirmation"
    return kind
