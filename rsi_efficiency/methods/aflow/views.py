"""Public candidate API and message invariants."""

import json
import os
import select
import time


class CandidateError(ValueError):
    pass


# Structured provider fields that the model actually sees. Private reasoning
# fields and transport metadata never enter the candidate copy.
MESSAGE_FIELDS = {"role", "content", "name", "tool_calls", "tool_call_id", "function_call", "refusal"}


def public_messages(messages):
    return [{key: value for key, value in message.items() if key in MESSAGE_FIELDS} for message in messages]


def validate_view(domain, original, view):
    if not isinstance(view, list) or not view or len(view) > 4096:
        raise CandidateError("Return a nonempty list of model messages")
    for message in view:
        if not isinstance(message, dict) or set(message) - MESSAGE_FIELDS:
            raise CandidateError("Invalid message fields")
        if message.get("role") not in ("system", "developer", "user", "assistant", "tool", "function"):
            raise CandidateError("Invalid message role")
        if not isinstance(message.get("content"), (str, list, type(None))):
            raise CandidateError("Invalid message content")
        if isinstance(message.get("content"), list) and not all(
            isinstance(part, dict) and isinstance(part.get("type"), str) for part in message["content"]
        ):
            raise CandidateError("Invalid multipart content")
    if view == original:
        return
    if domain == "IFB":
        if (
            len(original) != 1
            or len(view) != 1
            or view[0].get("role") != "user"
            or not isinstance(view[0].get("content"), str)
            or not view[0]["content"].startswith(original[0]["content"])
        ):
            raise CandidateError("IFBench requires the complete original prompt as the prefix")
    for role in ("system", "developer"):
        before = [m for m in original if m["role"] == role]
        after = [m for m in view if m["role"] == role]
        if len(before) != len(after) or any(
            a != b
            and not (
                isinstance(b.get("content"), str)
                and isinstance(a.get("content"), str)
                and a["content"].startswith(b["content"] + "\n\n")
                and {**a, "content": b["content"]} == b
            )
            for a, b in zip(after, before)
        ):
            raise CandidateError("Preserve native policy and role")
    if media(view) != media(original):
        raise CandidateError("Preserve all native multimodal parts in order")


def serialize(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def media(messages):
    return [
        (m["role"], part)
        for m in messages
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if part.get("type") != "text"
    ]


def read_line(process, buffer, seconds, limit=24 * 1024**2):
    deadline = time.monotonic() + seconds
    while b"\n" not in buffer:
        if len(buffer) > limit:
            raise CandidateError("Candidate message exceeds byte limit")
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
            raise TimeoutError("Local subprocess response deadline exceeded")
        chunk = os.read(process.stdout.fileno(), 65536)
        if not chunk:
            raise EOFError("Local subprocess exited")
        buffer.extend(chunk)
    line, _, rest = buffer.partition(b"\n")
    buffer[:] = rest
    return json.loads(line)
