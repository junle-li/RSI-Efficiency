"""Stage-specific mutations on the public native message boundary."""

import ast
import re

from rsi_efficiency.common import digest


def documentation_call(text):
    if not isinstance(text, str):
        return None
    blocks = re.findall(r"(?ms)^\s*```python[ \t]*\n(.*?)^\s*```[ \t]*$", text)
    if len(blocks) > 1:
        return None
    try:
        tree = ast.parse(blocks[0] if blocks else text.strip())
    except SyntaxError:
        return None
    match tree.body:
        case [
            ast.Expr(
                value=ast.Call(
                    func=ast.Name(id="print"),
                    args=[
                        ast.Call(
                            func=ast.Attribute(
                                value=ast.Attribute(value=ast.Name(id="apis"), attr="api_docs"), attr=name
                            ),
                            args=args,
                            keywords=keywords,
                        )
                    ],
                    keywords=[],
                )
            )
        ]:
            values = [*args, *(item.value for item in keywords)]
            if name.startswith("show_") and all(
                isinstance(x, ast.Constant) and isinstance(x.value, str) for x in values
            ):
                return ast.dump(tree)
    return None


def compact_app(messages):
    """Keep an exact prior document and latest feedback when older calls repeat it."""
    seen = set()
    result = []
    latest = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    compact = "Output: Exact API documentation repeated from an earlier identical call."
    for index, message in enumerate(messages):
        content = message.get("content")
        prior = messages[index - 1] if index else {}
        code = prior.get("content")
        if (
            index < latest
            and message["role"] == "user"
            and isinstance(content, str)
            and len(content) > len(compact)
            and content.lstrip().startswith("Output:")
            and prior.get("role") == "assistant"
        ):
            call = documentation_call(code)
            if not call:
                result.append(message)
                continue
            key = digest([call, content])
            if key in seen:
                message = {**message, "content": compact}
            seen.add(key)
        result.append(message)
    return result


def render_alf(stage_policy, template, values, render):
    native = render(template, **values)
    changes = []
    if stage_policy.get("shorten_example_notes") and "example" in values:
        compact = re.sub(
            r"(?m)^# for example: You have a list of receptacles,.*$",
            "# Example: ask for receptacles in likely order.",
            template,
            count=1,
        )
        if compact != template:
            template = compact
            changes.append("shorten_example_notes")
    if stage_policy.get("recent_feedback_first") and "error_msg" in values:
        feedback = values["error_msg"].splitlines(keepends=True)
        pairs = [
            i
            for i in range(len(feedback) - 1)
            if feedback[i].startswith("Act:") and feedback[i + 1].startswith("Obs:")
        ]
        if pairs:
            failures = [
                i
                for i in pairs
                if re.search(r"nothing happens|cannot|can't|failed|error", feedback[i + 1], re.I)
            ]
            index = (failures or pairs)[-1]
            leading = (
                "Most recent failed action and observation"
                if failures
                else "Most recent action and observation"
            )
            ordered = f"{leading}\n" + "".join(feedback[index : index + 2]) + "\nEarlier context and status\n"
            values = {**values, "error_msg": ordered + "".join(feedback[:index] + feedback[index + 2 :])}
            changes.append("recent_feedback_first")
    return native, render(template, **values), changes


def apply(policy, messages, stage, role):
    if role != "task":
        return messages, []
    stage_policy = policy.get(stage, {})
    output = messages
    changes = []
    if stage_policy.get("abbreviate_exact_documentation_repeats"):
        output = compact_app(output)
        if output != messages:
            changes.append("abbreviate_exact_documentation_repeats")
    text = stage_policy.get("instruction")
    if text:
        changes.append("instruction")
        # Preserve the sole system policy, if present, and every user byte.
        if output[0]["role"] == "system" and isinstance(output[0].get("content"), str):
            output = [{**output[0], "content": output[0]["content"] + "\n\n" + text}, *output[1:]]
        else:
            output = [{"role": "system", "content": text}, *output]
    return output, changes
