"""Render the frozen AppWorld demonstration and typed ReAct history into chat."""

from dataclasses import dataclass

from jinja2 import Environment

from rsi_efficiency.recoma_messages import ROLE_HEADER

Header = tuple[int, str]
TRIMMED = "\n[TRIMMED HISTORY]\n\n"


@dataclass(frozen=True)
class ChatPrompt:
    text: str
    headers: list[Header]

    def messages(self) -> list[dict[str, str]]:
        ends = [offset for offset, _ in self.headers[1:]] + [len(self.text)]
        return [
            {"role": role, "content": self.text[offset + len(role) + 2 : end]}
            for (offset, role), end in zip(self.headers, ends, strict=True)
        ]

    def trim(self, goal_end: int, limit: int) -> "ChatPrompt":
        if goal_end > limit:
            raise ValueError("AppWorld task prefix exceeds the native prompt length limit")
        if len(self.text) <= limit:
            return self
        cutoff = len(self.text) - (limit - goal_end)
        cut = next((pos for pos, role in self.headers if pos >= cutoff and role == "assistant"), cutoff)
        # ReCoMa keeps the goal prefix and a suffix beginning at the next assistant turn.
        # With no such turn, the suffix may begin inside a header or a message body.
        prefix = self.text[:goal_end] + TRIMMED
        headers = [(pos, role) for pos, role in self.headers if pos < goal_end]
        preceding = [(pos, role) for pos, role in self.headers if pos < cut]
        if preceding and cut < len(self.text) and not any(pos == cut for pos, _ in self.headers):
            pos, role = preceding[-1]
            cut = max(cut, pos + len(role) + 2)
            if role != headers[-1][1] and cut < len(self.text):
                headers.append((len(prefix), role))
                prefix += role.upper() + ":\n"
        headers.extend((len(prefix) + pos - cut, role) for pos, role in self.headers if pos >= cut)
        return ChatPrompt(prefix + self.text[cut:], headers)


class ReActTemplate:
    def __init__(self, source: str):
        # Only the versioned template contains trusted textual role declarations.
        prefix, marker, tail = source.partition("{{ input_str }}")
        if not marker or tail or not prefix.endswith("Task: "):
            raise ValueError("Unexpected AppWorld ReAct template task placeholder")
        matches = list(ROLE_HEADER.finditer(prefix))
        if not matches or matches[0].start() != 0 or matches[-1].group(1).lower() != "user":
            raise ValueError("Unexpected AppWorld ReAct template headers")
        env = Environment(keep_trailing_newline=True)
        self.sections = [
            (m.group(1).lower(), env.from_string(prefix[m.end() : end]))
            for m, end in zip(matches, [m.start() for m in matches[1:]] + [len(prefix)], strict=True)
        ]

    def render(self, fields: dict, history_headers: list[Header], limit: int) -> ChatPrompt:
        text = ""
        headers = []
        for role, section in self.sections:
            headers.append((len(text), role))
            text += role.upper() + ":\n" + section.render(fields)
        history = fields["input_str"]
        history_start = len(text)
        headers.extend((history_start + pos, role) for pos, role in history_headers)
        text += history
        newline = text.find("\n", history_start)
        goal_end = len(text) if newline < 0 else newline + 1
        return ChatPrompt(text, headers).trim(goal_end, limit)
