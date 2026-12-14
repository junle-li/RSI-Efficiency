"""One paid author tool compiles to one unchanged native Python block.

No shell commands, task solver, fabricated root or forced successors. The unchanged native controller still owns code extraction and execution.
"""

import json
import re
from dataclasses import dataclass

from .authoring import ProviderAuthorFormatError, author_arguments, visible_envelope

NAME = "author_native_python_action"
PROTOCOL = "appworld-native-python-author/v1"


def wire(policy):
    from .authoring import node_schema

    node = node_schema(policy, ["python"])
    node["properties"]["arguments"] = {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
        "additionalProperties": False,
    }
    return [
        {
            "type": "function",
            "function": {
                "name": NAME,
                "description": "Emit exactly one complete next native Python action and the literal already-decided future actions, or an empty bank. No execution occurs here; the unchanged native controller executes the projected root code.",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "root_response": {
                            "type": "string",
                            "description": "Complete original native response including its Python block(s). Preserve native fences, same action unit and permissions; do not split an action to author a bank.",
                        },
                        "candidates": {
                            "type": "array",
                            "items": node,
                            "maxItems": policy["maximum_candidates"],
                        },
                    },
                    "required": ["root_response", "candidates"],
                },
            },
        }
    ]


@dataclass(frozen=True)
class PythonTurn:
    response: str
    bank: str
    error: str | None


def _native_response(text, bank="", error=None):
    # A visible legacy metadata block is never a second action carrier. Preserve
    # literal tag strings inside native code. Never surface code inside metadata.
    parts = re.split(r"(```[^\n]*\n[\s\S]*?(?:```|\Z)|<CHISEL_PLAN>[\s\S]*?(?:</CHISEL_PLAN>|\Z))", text)
    if any(p.startswith("<CHISEL_PLAN>") for p in parts):
        return PythonTurn(
            "".join(p for p in parts if not p.startswith("<CHISEL_PLAN>")),
            "",
            error or "mixed_structured_and_text_banks",
        )
    return PythonTurn(text, bank, error)


def _visible_root(text, error):
    if not isinstance(text, str):
        return PythonTurn("", "", error)
    try:
        envelope = visible_envelope(text, {"root_response", "candidates"})
    except ProviderAuthorFormatError:
        return PythonTurn("", "", "native_python_author_arguments_invalid")
    if envelope is None:
        return _native_response(text, error=error)
    root = envelope.get("root_response")
    if not isinstance(root, str) or not root.strip():
        return PythonTurn("", "", "native_python_root_invalid")
    return _native_response(root, error="unwrapped_author_envelope")


def project(message) -> PythonTurn:
    calls = message.get("tool_calls")
    fallback = message.get("content")
    if not (
        isinstance(calls, list)
        and len(calls) == 1
        and isinstance(calls[0], dict)
        and isinstance(calls[0].get("function"), dict)
        and calls[0]["function"].get("name") == NAME
    ):
        return _visible_root(fallback, "one_native_python_author_call_required")
    try:
        value = author_arguments(calls[0]["function"].get("arguments"))
    except ProviderAuthorFormatError:
        return _visible_root(fallback, "native_python_author_arguments_invalid")
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("root_response"), str)
        or not value["root_response"].strip()
    ):
        return _visible_root(fallback, "native_python_root_invalid")
    root = value["root_response"]
    if set(value) != {"root_response", "candidates"} or not isinstance(value.get("candidates"), list):
        return _native_response(root, error="invalid_structured_bank")
    bank = {"candidates": value["candidates"]}
    return _native_response(root, "<CHISEL_PLAN>" + json.dumps(bank, ensure_ascii=False) + "</CHISEL_PLAN>")
