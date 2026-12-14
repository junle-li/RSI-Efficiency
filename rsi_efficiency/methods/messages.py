from __future__ import annotations


def merge_system(messages: list[dict], instruction: str) -> list[dict]:
    """Place an intervention before the native leading system policy."""
    if not instruction:
        return messages
    prefix = 0
    while prefix < len(messages) and messages[prefix]["role"] == "system":
        prefix += 1
    if not prefix:
        return [{"role": "system", "content": instruction}, *messages]
    leading = {
        **messages[0],
        "content": "\n\n".join([instruction, *(m["content"] for m in messages[:prefix])]),
    }
    return [leading, *messages[prefix:]]
