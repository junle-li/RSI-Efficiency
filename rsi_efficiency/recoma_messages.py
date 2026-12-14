"""Parse ReCoMa's serialized chat headers without interpreting body substrings.

The native controller emits a role on its own line.  The upstream unanchored
pattern also matches the suffix of ``file_system:\n`` in an assistant answer.
Keep the native content, capitalization support and separators unchanged; only
standalone role header lines may introduce a message.
"""

import json
import re

ROLE_HEADER = re.compile(r"^(USER|ASSISTANT|SYSTEM):\n", re.IGNORECASE | re.MULTILINE)


def extract_role_messages(input_str):
    # Retain the native JSON-message entrypoint, without mistaking a JSON snippet
    # in a serialized conversation for the entire input.
    if input_str.lstrip().startswith("["):
        try:
            messages = json.loads(input_str)
        except json.JSONDecodeError:
            messages = None
        if (
            isinstance(messages, list)
            and messages
            and all(
                isinstance(message, dict) and "role" in message and "content" in message
                for message in messages
            )
        ):
            return messages
    headers = list(ROLE_HEADER.finditer(input_str))
    if not headers or not any(match.group(1).lower() == "assistant" for match in headers):
        return [{"role": "user", "content": input_str}]
    if headers[0].start() != 0:
        raise ValueError("Start of the prompt has no assigned role: " + input_str[: headers[0].start()])
    return [
        {
            "role": match.group(1).lower(),
            "content": input_str[
                match.end() : headers[index + 1].start() if index + 1 < len(headers) else len(input_str)
            ],
        }
        for index, match in enumerate(headers)
    ]
