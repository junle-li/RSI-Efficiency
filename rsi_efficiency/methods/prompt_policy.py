"""The deployment surface of the two learned text methods on the fixed native harnesses."""

from __future__ import annotations

import re

from rsi_efficiency.common import digest

STAGES = {
    "IFB": ("generation",),
    "ALF": ("initial_plan", "feedback_repair"),
    "HQA": ("reasoning",),
    "TAU": ("agent_response",),
    "APP": ("code",),
}
CONTRACT = {
    "IFB": "Meet every original quantity, length and formatting constraint.",
    "ALF": "Use the native Python solution(agent, start_from=1) action interface.",
    "HQA": "Return one next retrieval sentence; answer only when supported by evidence.",
    "TAU": "Follow the domain policy, authentication, confirmations and native tool contracts.",
    "APP": "Use the native ReAct code/API interface and verify completion.",
}
# Byte ceilings bound the delivered UTF-8 text without assuming a provider tokenizer.
BYTE_LIMIT = {"IFB": 800, "ALF": 800, "HQA": 1200, "TAU": 800, "APP": 1600}
BULLET_LIMIT = {"IFB": 2, "ALF": 2, "HQA": 3, "TAU": 2, "APP": 3}
LEGACY_BULLET = re.compile(r"^\[[\w-]+\]\s+helpful=\d+\s+harmful=\d+\s*::\s*(.+)$", re.MULTILINE)


def bullet_id(text: str) -> str:
    return "b-" + digest(text)[:12]


def display_bullet(text: str) -> str:
    return f"[{bullet_id(text)}] {text}"


def deploy(messages: list[dict], text: str, benchmark: str, stage: str) -> list[dict]:
    if not text or stage not in STAGES[benchmark]:
        return messages
    block = text + "\n" + CONTRACT[benchmark]
    if messages[0]["role"] == "system":
        return [{**messages[0], "content": messages[0]["content"] + "\n\n" + block}, *messages[1:]]
    return [{"role": "system", "content": block}, *messages]


def choose_bullets(definition: dict, benchmark: str, messages: list[dict], stage: str) -> list[str]:
    if stage not in STAGES[benchmark]:
        return []
    bullets = (
        definition["bullets"] if "bullets" in definition else LEGACY_BULLET.findall(definition["instruction"])
    )
    visible = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    words = set(re.findall(r"\w{3,}", (stage + " " + str(visible)[-1800:]).casefold()))
    ranked = sorted(bullets, key=lambda b: -len(words.intersection(re.findall(r"\w{3,}", b.casefold()))))
    selected = []
    available = BYTE_LIMIT[benchmark]
    for bullet in ranked:
        size = len(display_bullet(bullet).encode()) + int(bool(selected))
        if size <= available:
            selected.append(bullet)
            available -= size
        if len(selected) == BULLET_LIMIT[benchmark]:
            break
    return selected
