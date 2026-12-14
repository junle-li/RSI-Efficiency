"""Decode a single logical action at the read-only analysis boundary."""

import json


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field: " + key)
        result[key] = value
    return result


def decode_action(raw: str) -> dict:
    """Accept repeated complete copies; consume the entire reply before executing anything."""
    decoder = json.JSONDecoder(object_pairs_hook=_unique_fields)
    text = raw.strip(" \r\n\t")
    first, end = decoder.raw_decode(text)
    if not isinstance(first, dict) or not isinstance(first.get("action"), str):
        raise ValueError("Expected one JSON action object")
    # JSON booleans and integers compare equal in Python; they are distinct tool arguments.
    signature = json.dumps(first, sort_keys=True, allow_nan=False)
    while end < len(text):
        while end < len(text) and text[end] in " \r\n\t":
            end += 1
        if end == len(text):
            break
        other, end = decoder.raw_decode(text, end)
        if json.dumps(other, sort_keys=True, allow_nan=False) != signature:
            raise ValueError("Conflicting actions in one reply")
    return first
