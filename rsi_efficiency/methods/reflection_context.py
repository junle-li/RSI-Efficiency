"""Local preflight and request-scoped, character-addressable Reflection pages."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

from rsi_efficiency.common import ROOT, digest, file_hash


def compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


RANKS_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
RANKS_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"


def ranks_file() -> Path:
    directory = os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".cache/tiktoken"))
    if not directory:
        raise ValueError("Unset TIKTOKEN_CACHE_DIR or set it to a writable cache directory")
    # tiktoken keys its local cache by the SHA-1 of the public encoding URL.
    return Path(directory) / "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"


@cache
def offline_encoding():
    import tiktoken

    ranks = ranks_file()
    if not ranks.is_file() or file_hash(ranks) != RANKS_SHA256:
        raise ValueError(f"Missing or invalid ranks at {ranks}. Run rsi prepare tokenizer")
    return tiktoken.get_encoding("cl100k_base")


@dataclass(frozen=True)
class Estimate:
    utf8_bytes: int
    estimated_input_tokens: int
    template_tokens: int
    max_output_tokens: int
    context_window: int
    cl100k_base_tokens: int | None

    @property
    def budget_total(self) -> int:
        proxy = self.cl100k_base_tokens
        inputs = self.estimated_input_tokens if proxy is None else (115 * proxy + 99) // 100
        return inputs + self.template_tokens + self.max_output_tokens

    @property
    def fits(self) -> bool:
        return self.budget_total <= self.context_window

    def record(self) -> dict:
        return {**asdict(self), "quick_total": self.estimated_input_tokens + self.template_tokens + self.max_output_tokens,
                "budget_total": self.budget_total, "fits": self.fits}


def estimate(messages: list[dict], window: int, output: int) -> Estimate:
    # The chat envelope (including the role) is accounted for separately. Repeated text
    # contributes once per occurrence, including messages containing structured tool data.
    parts = [
        value if isinstance(value, str) else compact(value)
        for message in messages
        for key, value in message.items()
        if key != "role" and value is not None
    ]
    size = sum(len(part.encode("utf-8")) for part in parts)
    quick = (2 * size + 4) // 5
    envelope = 3 + 4 * len(messages)
    proxy = None
    if size >= 256_000 or 10 * (quick + envelope + output) >= 9 * window:
        encoding = offline_encoding()
        proxy = sum(len(encoding.encode_ordinary(part)) for part in parts)
    return Estimate(size, quick, envelope, output, window, proxy)


def messages_for(prompt: str, system: str | None) -> list[dict]:
    messages = [{"role": "system", "content": system}] if system else []
    return [*messages, {"role": "user", "content": prompt}]


def page(text: str, offset: int, limit: int) -> str:
    if type(offset) is not int or not 0 <= offset <= len(text) or type(limit) is not int or limit < 1:
        raise ValueError("Use a valid character offset and a positive limit")
    end = min(len(text), offset + limit)
    return (
        f"[chars {offset}:{end}/{len(text)}] "
        + text[offset:end]
        + (f"\n[next offset={end}]" if end < len(text) else "")
    )


class ContextOverflow(ValueError):
    """Even the compact index plus the requested page cannot be dispatched."""


class ContextPages:
    """All references are local to one role/variant. Replaying its receipts recreates the map."""

    def __init__(self, fits):
        self.fits = fits
        self.parts: dict[str, str] = {}

    def fit(self, prompt: str, system: str | None, attachment: str = "", *, allow_reads: bool = True):
        if self.fits(prompt + attachment, system):
            return prompt + attachment, system
        # Keep headings and short sections (including the task table). Pages can contain
        # system text, source, history, reviewer objections, and previous tool results.
        sections = [re.split(r"(?m)(?=^=== [^\n]+ ===\s*$)", body) for body in (system or "", prompt)]
        notice = (
            "\nLong sections are indexed below. Read a page with one JSON action "
            '{"action":"read_context","ref":"...","offset":0,"limit":8000,"notes":"..."}. '
            "Offsets count characters. Carry forward your working notes.\n"
        )

        if not allow_reads:
            notice = "\nLong sections are indexed below.\n"

        def render():
            return "".join(sections[1]) + notice + attachment, "".join(sections[0]) or None

        for _, side, index in sorted(
            ((len(s), side, i) for side, group in enumerate(sections) for i, s in enumerate(group) if s),
            reverse=True,
        ):
            value = sections[side][index]
            ref = ("system-" if side == 0 else "section-") + digest(value)[:16]
            self.parts[ref] = value
            label = value.lstrip().split("\n", 1)[0][:110]
            reference = f"read_context ref={ref}" if allow_reads else f"ref={ref}"
            sections[side][index] = f"\n{label}\n[{reference} chars={len(value)}]\n"
            content, instructions = render()
            if self.fits(content, instructions):
                return content, instructions
        raise ContextOverflow("Reflection context cannot hold the page index and reserved output")

    def read(self, action: dict, base: str, system: str | None):
        # Already-read text is addressable by reference. Only the requested page and
        # current notes accompany the new request. Always check the actual envelope.
        ref = action.get("ref")
        if not isinstance(ref, str) or ref not in self.parts:
            return self.fit(base + "\nUnknown reference. Use an indexed ref from this role.", system)
        value = self.parts[ref]
        offset, limit = action.get("offset", 0), action.get("limit", 8000)
        try:
            chunk = page(value, offset, limit)
        except ValueError as exc:
            return self.fit(base + "\n" + str(exc), system)
        notes = str(action.get("notes", ""))
        while True:
            try:
                return self.fit(base + "\nWorking notes: " + notes, system, f"\nPage {ref}:\n" + chunk)
            except ContextOverflow:
                if limit == 1:
                    raise
                limit = max(1, min(limit, len(value) - offset) // 2)
                chunk = page(value, offset, limit)


def excerpt(text: str, limit: int) -> str:
    """Keep the beginning and outcome. The caller supplies a reference to the full text."""
    if len(text) <= limit:
        return text
    if limit < 3:
        return text[:limit]
    half = limit // 2
    return text[:half] + "…" + text[-(limit - half - 1):]


def fit_material(render, fits, initial: int) -> dict:
    """Shrink optional material, leaving the minimum for the final dispatch check."""
    limit = initial
    while True:
        message = render(limit)
        if fits(compact(message)) or limit == 0:
            return message
        limit //= 2


def evidence_page(
    base: dict,
    source: str,
    header: dict,
    offset: int,
    limit: int,
    notes: str,
    fits,
    *,
    next_read_range: tuple[int, int] | None = None,
) -> dict:
    """Page a frozen string. Adjust notes first, then the actual returned character interval."""
    if type(offset) is not int or not 0 <= offset < len(source) or type(limit) is not int or limit <= 0:
        raise ValueError("Invalid character range")
    size = min(limit, len(source) - offset)
    if next_read_range is not None:
        size = min(size, next_read_range[0] - offset)
    notes = notes[-8000:]
    while True:
        end = offset + size
        following = next_read_range[1] if next_read_range and end == next_read_range[0] else end
        message = {
            **base,
            "notes": notes,
            "page": {
                **header,
                "offset": offset,
                "end": end,
                "characters": len(source),
                "text": source[offset:end],
                "next_offset": following if following < len(source) else None,
            },
        }
        if fits(compact(message)):
            return message
        if len(notes) > 512 or notes and size == 1:
            notes = notes[len(notes) // 2 + 1 :]
        elif size > 1:
            size //= 2
        else:
            return message  # improve_with_usage records the exact rejected minimum and aborts the round.
