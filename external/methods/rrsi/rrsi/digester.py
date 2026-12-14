# Copyright 2026 The rrsi Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Trace digester: a READ-ONLY subagent that inspects one rendered trajectory
on behalf of the analyst, so the analyst's context carries structured
conclusions, never whole traces.

Read-only tools expose the assigned rendered trace. Each digest uses one of
the cost, failure, capability_gap or success lenses.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .analysis_actions import decode_action
from .llm import generate

MAX_TURNS = 15
DIGEST_MAX_CHARS = 6000
TOOL_OUT_CAP = 25_000
SCHEMAS = {
    "cost": """{"task_id":"...","lens":"cost","stage":"...","lever":"calls/input/output",
 "evidence":[{"where":"step or stage receipt","observation":"..."}],
 "opportunity":"what work could be reduced, and how often it repeats",
 "quality_risk":"which successful behavior must survive"}""",
    "failure": """{"task_id": "...", "lens": "failure",
 "blocker": "one sentence: what mechanism lost the points",
 "narrative": "2-5 sentences: how the failure unfolded, concrete",
 "evidence": [{"where": "step 42", "quote": "short exact quote"}],
 "verifier_evidence": "what the grader/verifier itself reported as missed",
 "capability_note": "optional: anything the agent tried but could not do",
 "needed_instead": "1-2 sentences: what the successful path required"}""",
    "capability_gap": """{"task_id": "...", "lens": "capability_gap",
 "wanted": "what the agent was trying to accomplish",
 "why_couldnt": "what stopped it (tool limits, missing info, dead ends)",
 "evidence": [{"where": "step 12", "quote": "..."}],
 "workaround_seen": "optional: any partial workaround it attempted"}""",
    "success": """{"task_id": "...", "lens": "success",
 "habits": [{"habit": "reusable behavior that made this run clean",
             "where_shown": "step range"}],
 "risk_if_removed": "which habit is load-bearing and what breaks without it"}""",
}

SYSTEM_TMPL = """You are a trajectory digester: a read-only investigator that
inspects ONE agent trajectory in depth and returns a compact structured
digest. Another agent (the batch analyst) will rely on your digest without
reading the trace itself, so be precise and evidence-anchored.

{domain_brief}

The rendered trajectory files live in your working directory as <task_id>.txt.

Your lens for this assignment: {lens}
{focus}

You interact via STRICT JSON, one action per turn:
  {{"action": "read_file", "path": "<task_id>.txt", "offset": 1200, "limit": 300}}
      (line-based; omit offset/limit to read from the start; use char_offset to page within the same result)
  {{"action": "glob", "pattern": "*.txt"}}
  {{"action": "grep", "pattern": "regex", "path": "<task_id>.txt", "max_hits": 40}}
      (returns matching lines with line numbers)
  {{"action": "return", "digest": {{...}}}}

The first line of your assigned file is provided below. Follow specific numbered steps in the public trace.
For cost analysis distinguish input, output and repeated calls. Quality is the official episode score.
Use small line ranges for long events; their numbered chunks preserve the event order.

Finish with action "return". The digest MUST follow this schema and MUST be
under {cap} characters total:
{schema}

Rules: quotes must be exact and short; every claim needs a "where"; do not
speculate beyond what the trace shows; no blame attribution to "model vs
harness"."""


def _safe(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError("path escapes the traces dir")
    return p


def _read_file(root: Path, rel: str, offset, limit) -> str:
    p = _safe(root, rel)
    if not p.exists():
        return f"ERROR: no such file {rel}"
    lines = p.read_text().splitlines()
    lo = max(0, (offset or 1) - 1)
    hi = lo + (limit or 400)
    body = "\n".join(f"{i+1}: {line}" for i, line in enumerate(lines[lo:hi], start=lo))
    return body + (f"\n...[file has {len(lines)} lines]" if hi < len(lines) else "")


def _grep(root: Path, pattern: str, rel: str, max_hits: int) -> str:
    p = _safe(root, rel)
    if not p.exists():
        return f"ERROR: no such file {rel}"
    try:
        rx = re.compile(pattern)
    except re.error as e:
        return f"ERROR: bad regex: {e}"
    out = []
    for i, line in enumerate(p.read_text().splitlines(), 1):
        if rx.search(line):
            out.append(f"{i}: {line[:400]}")
            if len(out) >= max_hits:
                out.append("...[max hits reached]")
                break
    return "\n".join(out) if out else "(no matches)"


def digest_task(traces_dir: Path, task_id: str, lens: str, domain_brief: str,
                questions: list | None = None, model: str | None = None, *,
                generate_fn=generate, max_turns=4) -> dict:
    schema = SCHEMAS[lens]
    focus = ""
    if questions:
        focus = "Specific questions from the analyst you MUST answer:\n" + \
            "\n".join(f"- {q}" for q in questions[:5])
    system = SYSTEM_TMPL.format(lens=lens, focus=focus, cap=DIGEST_MAX_CHARS,
                                schema=schema, domain_brief=domain_brief)
    name = f"{task_id}.txt"
    if Path(name).name != name:
        raise ValueError("Expected a trace alias")
    with _safe(traces_dir, name).open() as stream:
        header = stream.readline(TOOL_OUT_CAP).rstrip()
    if not header:
        return {"task_id": task_id, "lens": lens, "error": "Missing episode receipt at line 1"}
    transcript = f"Assigned trace: {name}\n1: {header}"
    for turn in range(max_turns):
        remaining = min(max_turns - turn, getattr(generate_fn, "turns_left", max_turns))
        cue = ("Return the digest now using the observed receipts and tool results. No more reads."
               if remaining == 1 else f"{remaining} calls left including return. Finish once you have evidence.")
        raw = generate_fn(transcript + "\n" + cue, system=system, json_only=True, model=model)
        if raw is None:
            break
        try:
            act = decode_action(raw)
        except ValueError as exc:
            transcript += f"\n[result] ERROR: {exc}. Send exactly one JSON action. Nothing was executed."
            continue
        a = act.get("action")
        if a == "return":
            digest = act.get("digest")
            if not isinstance(digest, dict) or not digest or "error" in digest:
                transcript += "\n[result] digest must be a nonempty finding."
                continue
            if lens == "cost" and not (isinstance(digest.get("opportunity"), str) and digest["opportunity"].strip()):
                transcript += "\n[result] State the observed cost opportunity or why no saving is supported."
                continue
            digest.update(task_id=task_id, lens=lens)
            blob = json.dumps(digest, ensure_ascii=False)
            if len(blob) > DIGEST_MAX_CHARS:
                transcript += (f"\n[you] return ({len(blob)} chars)\n[result] "
                               f"ERROR: digest is {len(blob)} chars, cap is "
                               f"{DIGEST_MAX_CHARS}. Shorten and return again.")
                continue
            return digest
        if remaining == 1 or getattr(generate_fn, "turns_left", None) == 0:
            break
        try:
            if a in ("read_file", "grep") and act.get("path") != f"{task_id}.txt":
                result = "ERROR: the assigned trace is the only readable file"
            elif a == "read_file":
                result = _read_file(traces_dir, act["path"], act.get("offset"),
                                    act.get("limit"))
            elif a == "glob":
                result = "\n".join(sorted(
                    [f"{task_id}.txt"]))
            elif a == "grep":
                result = _grep(traces_dir, act.get("pattern", ""),
                               act.get("path", ""), int(act.get("max_hits", 40)))
            else:
                result = f"ERROR: unknown action {a}"
            offset = act.get("char_offset", 0)
            if type(offset) is not int or not 0 <= offset <= len(result):
                raise ValueError("invalid character offset")
            end = min(len(result), offset + TOOL_OUT_CAP)
            result = result[offset:end] + (f"\n[next char_offset={end}; reuse the same line range]"
                                           if end < len(result) else "")
        except Exception as e:  # noqa: BLE001
            result = f"ERROR: {e}"
        transcript += (f"\n[you] {json.dumps(act)[:600]}\n"
                       f"[result] {result}")
    return {"task_id": task_id, "lens": lens,
            "error": "digester hit max turns without returning"}
