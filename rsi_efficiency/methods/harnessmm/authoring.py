"""Structured TAU metadata, projected out before native tool execution.

Provider-facing schema copies carry one controller field. The runtime still
validates root/successors against the original native schemas. Raw provider
responses remain unchanged in raw_data and the physical ledger.
"""

import json
from copy import deepcopy
from dataclasses import dataclass

FIELD = "__hmm_bank"
PROTOCOL = "tau-native-tool-metadata/v1"


TAU_TURN_TOOL = "author_native_tau_turn"
TAU_TURN_PROTOCOL = "tau-native-turn-author/v1"


def node_schema(policy, successors):
    labels = list("ABCDEFGHIJKLMNOP")[: policy["maximum_candidates"]]
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "candidate_id": {"type": "string", "enum": labels},
            "predecessor_id": {"type": "string", "enum": ["root", *labels]},
            "tool": {"type": "string", **({"enum": successors} if successors else {})},
            "arguments": {
                "type": "object",
                "description": "Complete original native arguments only, without __hmm_bank, defaults or placeholders. An unknown identifier requires an empty bank.",
            },
            "guard": {
                "type": "object",
                "properties": {
                    "return_code": {"type": "integer", "enum": [0]},
                    "stdout_contains": {"type": "string"},
                    "stdout_equals": {"type": "string"},
                    "stderr_empty": {"type": "boolean"},
                    "json_equals": {
                        "type": "object",
                        "properties": {"path": {"type": "array", "items": {"type": "string"}}, "value": {}},
                        "required": ["path", "value"],
                        "additionalProperties": False,
                    },
                },
                "required": ["return_code"],
                "additionalProperties": False,
            },
            "required_receipt_fields": {
                "type": "array",
                "items": {"type": "string", "enum": ["return_code", "stdout", "stderr"]},
                "minItems": 1,
            },
            "expected_local_cost": {
                "type": "object",
                "properties": {"selector_upper_tokens": {"type": "integer", "enum": [8192]}},
                "required": ["selector_upper_tokens"],
                "additionalProperties": False,
            },
            "dependency_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 0},
        },
        "required": [
            "candidate_id",
            "predecessor_id",
            "tool",
            "arguments",
            "guard",
            "required_receipt_fields",
            "expected_local_cost",
            "dependency_ids",
        ],
    }


def tau_turn_tools(tools, policy, successors):
    roots = []
    names = []
    definitions = {}
    for index, tool in enumerate(tools):
        f = deepcopy(tool.openai_schema)["function"]
        names.append(f["name"])
        if FIELD in f["parameters"].get("properties", {}):
            raise ValueError("Reserved controller field collides with native schema")
        key = "NativeArguments" + str(index)

        def relocate(node):
            if isinstance(node, list):
                return [relocate(x) for x in node]
            if not isinstance(node, dict):
                return node
            result = {}
            for k, v in node.items():
                if k == "$ref":
                    if not isinstance(v, str) or not v.startswith("#/"):
                        raise ValueError("Nonlocal native schema reference")
                    result[k] = "#/$defs/" + key + v[1:]
                else:
                    result[k] = relocate(v)
            return result

        definitions[key] = relocate(f["parameters"])
        roots.append(
            {
                "type": "object",
                "description": f.get("description", ""),
                "properties": {
                    "name": {"type": "string", "enum": [f["name"]]},
                    "arguments": {"$ref": "#/$defs/" + key},
                },
                "required": ["name", "arguments"],
                "additionalProperties": False,
            }
        )
    if not roots:
        raise ValueError("No native tool catalog")
    successors = sorted(set(successors))
    if not set(successors) <= set(names):
        raise ValueError("Unknown native successor")
    return [
        {
            "type": "function",
            "function": {
                "name": TAU_TURN_TOOL,
                "description": "Emit one JSON object for this native turn. To speak to the user, set assistant_content to the reply and both arrays to []. To use native tools, set assistant_content to null and put exactly one native action in native_tool_calls. Obtain required user confirmation under the domain policy before updates. Use JSON arguments for every tool.",
                "parameters": {
                    "type": "object",
                    "$defs": definitions,
                    "additionalProperties": False,
                    "if": {"properties": {"native_tool_calls": {"minItems": 1}}},
                    "then": {"properties": {"assistant_content": {"enum": [None, ""]}}},
                    "else": {
                        "properties": {
                            "assistant_content": {"type": "string", "pattern": r"\S"},
                            "candidates": {"maxItems": 0},
                        }
                    },
                    "properties": {
                        "assistant_content": {
                            "description": "For airline and retail updates list the details and obtain explicit user confirmation. For telecom follow the public policy including required price confirmation. Speak without a simultaneous action.",
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                        },
                        "native_tool_calls": {
                            "type": "array",
                            "items": {"oneOf": roots},
                            "maxItems": 1,
                            "description": "Exactly one action or an empty array for a user reply.",
                        },
                        "candidates": {
                            "type": "array",
                            "items": node_schema(policy, successors),
                            "maxItems": policy["maximum_candidates"] if successors else 0,
                        },
                    },
                    "required": ["assistant_content", "native_tool_calls", "candidates"],
                },
            },
        }
    ]


class ProviderAuthorFormatError(ValueError):
    """Provider returned no reliably projectable native turn; never execute it."""


def author_arguments(arguments):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ProviderAuthorFormatError("duplicate_author_field")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ProviderAuthorFormatError("nonfinite_author_number")

    try:
        return json.loads(arguments, object_pairs_hook=unique, parse_constant=invalid_constant)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ProviderAuthorFormatError("author_arguments_not_json") from exc


@dataclass(frozen=True)
class TauTurn:
    content: str | None
    calls: list[dict]
    bank: str
    error: str | None


def visible_envelope(text, fields):
    if not isinstance(text, str) or not text.lstrip().startswith("{"):
        return None
    try:
        value = author_arguments(text)
    except ProviderAuthorFormatError:
        if any(json.dumps(k) in text for k in fields):
            raise
        return None
    return value if isinstance(value, dict) and fields.intersection(value) else None


def project_tau_turn(message, callback_id="native") -> TauTurn:
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list) or any(
        not isinstance(c, dict) or not isinstance(c.get("id"), str) or not isinstance(c.get("function"), dict)
        for c in calls
    ):
        raise ProviderAuthorFormatError("invalid_native_tool_call")
    wrapped = [c for c in calls if c["function"].get("name") == TAU_TURN_TOOL]
    envelope = (
        visible_envelope(message.get("content"), {"assistant_content", "native_tool_calls", "candidates"})
        if not calls
        else None
    )
    error = None
    candidates = []
    if wrapped or envelope is not None:
        if wrapped and len(calls) != 1:
            raise ProviderAuthorFormatError("one_native_tau_author_turn_required")
        value = author_arguments(wrapped[0]["function"].get("arguments")) if wrapped else envelope
        if not isinstance(value, dict) or not isinstance(value.get("native_tool_calls"), list):
            raise ProviderAuthorFormatError("native_tau_turn_invalid")
        content, roots = value.get("assistant_content"), value["native_tool_calls"]
        if len(roots) > 1:
            raise ProviderAuthorFormatError("multiple_authored_root_actions")
        prefix = wrapped[0]["id"] if wrapped else callback_id
        ids = [prefix + "-native-" + str(i) for i in range(len(roots))]
        if set(value) != {"assistant_content", "native_tool_calls", "candidates"} or not isinstance(
            value["candidates"], list
        ):
            error = "invalid_structured_bank"
        else:
            candidates = value["candidates"]
        if envelope is not None:
            error = "unwrapped_author_envelope"
    else:
        content = message.get("content")
        if isinstance(content, str) and content.lstrip().startswith(("<tool_call>", "<function=")):
            raise ProviderAuthorFormatError("unprojectable_tool_markup")
        ids = [c["id"] for c in calls]
        roots = [
            {"name": c["function"].get("name"), "arguments": author_arguments(c["function"].get("arguments"))}
            for c in calls
        ]
        error = "missing_author_carrier"
    if content is not None and not isinstance(content, str):
        raise ProviderAuthorFormatError("native_tau_content_invalid")
    projected = []
    for ident, call in zip(ids, roots, strict=True):
        if (
            not isinstance(call, dict)
            or set(call) != {"name", "arguments"}
            or not isinstance(call["name"], str)
            or not isinstance(call["arguments"], dict)
        ):
            raise ProviderAuthorFormatError("native_tau_root_invalid")
        args = dict(call["arguments"])
        if FIELD in args:
            del args[FIELD]
            error = "unexpected_root_metadata"
        projected.append({"id": ident, "name": call["name"], "arguments": args})
    if "<CHISEL_PLAN>" in (content or ""):
        from .runtime import split_bank

        content = split_bank(content)[0]
        error = "unexpected_text_bank"
    if bool((content or "").strip()) == bool(projected) or len(ids) != len(set(ids)):
        raise ProviderAuthorFormatError("invalid_half_duplex_root")
    if len(projected) != 1 and candidates:
        error = "bank_requires_single_root"
    bank = ""
    if len(projected) == 1 and error is None:
        bank = "<CHISEL_PLAN>" + json.dumps({"candidates": candidates}, ensure_ascii=False) + "</CHISEL_PLAN>"
    return TauTurn(content, projected, bank, error)
