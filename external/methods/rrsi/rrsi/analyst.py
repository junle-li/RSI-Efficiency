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
"""Analyze(H_t, D_evolve) -> F_t  (Algorithm 1, line 1).

The batch analyst never reads raw traces. It dispatches read-only digesters
over the incumbent's own evaluation and aggregates their digests into a
four-lens report:

  failure_modes    what blockers lost points, clustered across tasks
  capability_gaps  what the agent tried to do but could not
  success_habits   what let passing tasks finish cleanly (kept across rounds
                   as a regression guard for the proposer)
  cost_opportunities  which calls or input/output tokens could be saved
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .analysis_actions import decode_action
from .digester import SCHEMAS, digest_task
from .llm import generate

MAX_TURNS = 30
DIGEST_PARALLELISM = 6

SYSTEM_TMPL = """You are the batch analyst in a harness-evolution loop.
Find opportunities to reduce mean confirmed input plus output tokens per episode while retaining
official quality relative to the fixed evolve H0. The table covers every evolve task. Only rows
marked trace=yes can be dispatched. Stage columns are calls/input/output/total, summed per task.
Start with a cost digest of an expensive trace. Compare an expensive success with a cheap
success or a failure when available. Rank cost opportunities by plausible episode-wide savings.
Protect successful habits and identify the risk to official quality.

{domain_brief}

Return exactly one JSON action per turn.
{{"action":"digest_many","requests":[{{"task_id":"<trace alias>","lens":"cost",
"questions":["What repeats at this stage?"]}}]}}
Lenses: cost, success, failure, capability_gap. Use only useful assignments.
{{"action":"report","cost_opportunities":[{{"mode":"...","stage":"...","lever":"input/output/calls",
"affected_tasks":["<alias>"],"evidence":"event or receipt","quality_risk":"..."}}],
"success_habits":[],"failure_modes":[],"capability_gaps":[]}}
Keep every list evidence-based. Report after reading a cost digest. Distinguish observed usage
from an estimate. Bytes and provider tokens have different units. Keep the report compact."""
REPORT_FIELDS = ("cost_opportunities", "failure_modes", "capability_gaps", "success_habits")


def prepare_rendered(domain, traces: dict, rendered_dir: Path) -> None:
    rendered_dir.mkdir(parents=True, exist_ok=True)
    for tid, rec in traces.items():
        out = rendered_dir / f"{tid}.txt"
        if not out.exists():
            out.write_text(domain.render_trace(rec, detail=True))


def task_table(domain, traces: dict, per_task: dict) -> str:
    return "\n".join(row.table_row(alias) + (" trace=yes" if alias in traces else " trace=no")
                     for alias, row in sorted(per_task.items(), key=lambda item: (-item[1].tokens, item[0])))


def analyze(domain, traces: dict, per_task: dict, round_dir: Path,
            prior: dict, model: str | None = None, *, generate_fn=generate, digest_fn=digest_task,
            max_turns=6, digest_limit=3) -> dict:
    rendered_dir = round_dir / "analysis" / "rendered"
    prepare_rendered(domain, traces, rendered_dir)
    digests_dir = round_dir / "analysis" / "digests"
    digests_dir.mkdir(parents=True, exist_ok=True)
    system = SYSTEM_TMPL.format(domain_brief=domain.briefs["analyst"])
    context = "\n\n".join([
        "=== EVOLVE TASK TABLE: alias parent_official_quality parent_total_tokens role/stage=calls/input/output/total | H0=official_quality/total_tokens ===",
        task_table(domain, traces, per_task),
        "=== PREVIOUS EVOLVE REPORT ===", json.dumps(prior, ensure_ascii=False),
        "=== TASK ===",
        "Dispatch digesters, then produce the report. First action:",
    ])
    transcript = ""
    n_digests = 0
    digested = set()
    attempts = []
    failure = "analyst hit max turns"
    for turn in range(max_turns):
        has_cost = any(lens == "cost" for _, lens in digested)
        remaining = digest_limit - n_digests
        if not remaining and not has_cost:
            failure = "digest assignment budget exhausted without a successful cost digest"
            break
        report_only = not remaining or min(max_turns - turn, getattr(generate_fn, "turns_left", max_turns)) <= 1
        if report_only and not has_cost:
            failure = "insufficient Analyst turns left to dispatch and report a cost digest"
            break
        instruction = ("Return the report now. Digest dispatch is closed." if report_only else
                       f"{remaining} assignment attempts left. " + (
                           "You have a cost digest; report when ready." if has_cost else
                           "Request one cost digest first. Other assignments wait until a cost digest succeeds."
                       ))
        prompt = (context + "\n\n=== INTERACTION LOG ===\n" + transcript
                  + "\n" + instruction + " Reply with exactly one JSON action object.")
        raw = generate_fn(prompt, system=system, json_only=True, model=model)
        if raw is None:
            break
        try:
            act = decode_action(raw)
        except ValueError as exc:
            transcript += f"\n[result] ERROR: {exc}. Send one JSON action. Nothing was executed."
            continue
        a = act.get("action")
        if a == "report":
            report = {k: act.get(k, []) for k in REPORT_FIELDS}
            if not all(isinstance(v, list) and all(isinstance(x, dict) for x in v) for v in report.values()):
                transcript += "\n[result] Each report field must be a list of objects."
                continue
            if not has_cost:
                transcript += "\n[result] Dispatch a cost digest of a trace=yes row before reporting."
                continue
            return {**report, "n_digests": n_digests, "successful_digests": len(digested), "assignments": attempts}
        if a == "digest_many":
            if report_only or getattr(generate_fn, "turns_left", None) == 0:
                failure = "Analyst requested another digest when only the report was admissible"
                break
            reqs = act.get("requests")
            if not isinstance(reqs, list):
                transcript += "\n[result] requests must be a list of objects."
                continue
            valid = []
            keys = set()
            for r in reqs:
                if not isinstance(r, dict):
                    continue
                tid, lens = r.get("task_id"), r.get("lens")
                if not isinstance(tid, str) or tid not in traces or not isinstance(lens, str) or lens not in SCHEMAS:
                    continue
                questions = r.get("questions")
                if questions is not None and (
                    not isinstance(questions, list) or any(not isinstance(q, str) for q in questions)
                ):
                    transcript += "\n[result] questions must be a list of strings."
                    continue
                if (tid, lens) not in digested | keys:
                    valid.append(r)
                    keys.add((tid, lens))
            if not has_cost:
                tried = {(d["task_id"], d["lens"]) for d in attempts}
                valid.sort(key=lambda r: (r["lens"] != "cost", (r["task_id"], r["lens"]) in tried))
                if not valid or valid[0]["lens"] != "cost":
                    transcript += "\n[result] Include a cost lens on your first dispatch."
                    continue
            valid = valid[:remaining if has_cost else 1]
            if not valid:
                transcript += "\n[result] No new admissible assignments. Report using the completed cost digest."
                continue

            def run(r):
                d = digest_fn(rendered_dir, r["task_id"], r.get("lens", "failure"),
                                domain.briefs["digester"], r.get("questions"),
                                model=model)
                (digests_dir / f"{r['task_id']}_{r.get('lens', 'failure')}.json"
                 ).write_text(json.dumps(d, ensure_ascii=False))
                return d
            with ThreadPoolExecutor(max_workers=DIGEST_PARALLELISM) as ex:
                digests = list(ex.map(run, valid))
            digested.update((d["task_id"], d["lens"]) for d in digests if "error" not in d)
            n_digests += len(digests)
            attempts.extend({k: d[k] for k in ("task_id", "lens", "error") if k in d} for d in digests)
            result = json.dumps(digests, ensure_ascii=False)
            if len(reqs) - len(valid):
                result += f"\n[{len(reqs) - len(valid)} requests skipped: alias, lens, duplicate or round limit]"
            print(f"[analyst] {len(digests)} digests done (total {n_digests})",
                  flush=True)
            transcript += (f"\n[you] digest_many ({len(valid)} requests)\n"
                           f"[result] {result}")
        else:
            transcript += (f"\n[you] {json.dumps(act)[:300]}\n"
                           f"[result] ERROR: unknown action {a}")
    return {**{key: [] for key in REPORT_FIELDS},
            "error": failure, "n_digests": n_digests, "successful_digests": len(digested), "assignments": attempts}


def load_digests(round_dir: Path) -> list:
    dg = round_dir / "analysis" / "digests"
    if dg.exists():
        rows = (json.loads(p.read_text()) for p in sorted(dg.glob("*.json")))
        return [row for row in rows if "error" not in row]
    return []
