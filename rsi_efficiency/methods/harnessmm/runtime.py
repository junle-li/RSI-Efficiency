"""Native-boundary graph state and write-ahead execution journal.

Unknown in-flight executions are terminal for this engineering episode. Resume
never replays an action to reconstruct state, even when it appeared read-only.
"""

import json
import re
import subprocess
import time
from copy import deepcopy
from pathlib import Path

from rsi_efficiency.common import atomic_json, digest

from .errors import IntegrationError
from .policy import parse_policy, render_policy


def bridge(op, **payload):
    result = subprocess.run(
        ["node", str(Path(__file__).with_name("bridge.mjs"))],
        input=json.dumps({"op": op, **payload}) + "\n",
        text=True,
        capture_output=True,
        timeout=15,
    )
    if result.returncode:
        raise IntegrationError("Official graph bridge failed: " + result.stderr[:1000])
    value = json.loads(result.stdout)
    if not value["ok"]:
        raise IntegrationError(value["error"])
    return value


def schema(name, properties):
    return {
        "name": name,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


class Runtime:
    def __init__(self, context):
        self.ctx = context
        mode = context.request["hmm_mode"]
        if mode not in ("on", "authorship_only"):
            raise ValueError("Unknown HarnessMM execution arm")
        self.enabled = mode == "on"
        self.residual = context.request.get("hmm_instruction", "")
        self.policy = parse_policy(self.residual)
        self.authorship_policy = render_policy(self.policy)
        self.state = {}
        self.messages = []
        self.tools = []
        self.pending = None
        self.sequence = 0
        self.user_epoch = None
        self.last_slow = None
        self.alf_plan = None
        self.alf_action_count = 0
        self.alf_fresh_window = False
        self.alf_bound_nodes = []
        self.author_callback = None
        self.author_stage = None
        self.bank_outcomes = {}
        self.tau_roots = set()
        self.substitution_id = None
        self.path = context.work / "hmm-state.json"
        self.native_time = None
        self.bank = None
        self.counts = {
            "author_calls": 0,
            "author_turn_tokens": 0,
            "author_tokens_by_stage": {},
            "empty_banks": 0,
            "guard_rejections": {},
            "fallback_reasons": {},
            "receipt_kinds": {},
            "alf_window": {"in_plan": 0, "first_receipt": 0, "exact_prompt": 0, "literal_guard_passed": 0},
            "native_slow": 0,
            "substitutions": 0,
            "certificates": 0,
            "nonempty_banks": 0,
            "bad_banks": 0,
            "invalid_roots": 0,
            "native_reissued_roots": 0,
            "author_by_stage": {},
            "native_by_stage": {},
            "format_errors": {},
        }
        if self.path.exists() or any(context.work.glob("action-*.json")):
            raise IntegrationError("Episode already has durable native state; no automatic action replay")
        self.event(
            "hmm/policy-loaded",
            instruction=self.residual,
            sha256=digest(self.residual),
            mode=context.request["hmm_mode"],
        )

    def event(self, kind, **data):
        counter = {
            "hmm/callback-bypassed": "substitutions",
            "sar/substitution-certificate": "certificates",
            "hmm/root-invalid": "invalid_roots",
        }.get(kind)
        if counter:
            self.counts[counter] += 1
        if kind in ("hmm/author-invalid", "hmm/root-invalid"):
            errors = self.counts["format_errors"]
            errors[data["error"]] = errors.get(data["error"], 0) + 1
        if kind == "hmm/root-invalid" and self.author_callback in self.bank_outcomes:
            self.counts[self.bank_outcomes.pop(self.author_callback)] -= 1
        if kind == "hmm/author-invalid":
            self.bank_status(data.get("source_callback", self.author_callback), "bad_banks")
        if kind == "sar/pre-admission":
            for rejection in data["rejected"]:
                if rejection["reason"] in ("guard_false", "guard_unknown"):
                    self.increment("guard_rejections", rejection["reason"])
        if kind == "hmm/fallback":
            self.increment("fallback_reasons", data["reason"])
        self.ctx.event(
            kind,
            benchmark=self.ctx.request["benchmark_id"],
            task=self.ctx.request["task_id"],
            seed=self.ctx.request["seed"],
            episode=self.ctx.request["episode"],
            **data,
        )

    def increment(self, group, key, amount=1):
        bucket = self.counts[group]
        bucket[key] = bucket.get(key, 0) + amount

    def bank_status(self, callback, status):
        if callback is None:
            return
        previous = self.bank_outcomes.get(callback)
        if previous is not None:
            self.counts[previous] -= 1
        self.bank_outcomes[callback] = status
        self.counts[status] += 1

    def paid_author(self, tokens):
        if self.author_stage is not None:
            self.counts["author_turn_tokens"] += tokens
            self.increment("author_tokens_by_stage", self.author_stage, tokens)
            self.author_stage = None

    def author(self, stage, callback):
        enabled = stage in self.policy["author_stages"]
        self.author_callback = callback if enabled else None
        self.author_stage = stage if enabled else None
        if enabled:
            self.bank_status(callback, "empty_banks")
        self.counts["author_calls" if enabled else "native_slow"] += 1
        stages = self.counts["author_by_stage" if enabled else "native_by_stage"]
        stages[stage] = stages.get(stage, 0) + 1
        self.event("hmm/author-stage", stage=stage, author=enabled, callback=callback)
        return enabled

    def save(self):
        atomic_json(
            self.path,
            {
                "state": self.state,
                "messages": self.messages,
                "tools": self.tools,
                "pending": self.pending,
                "sequence": self.sequence,
                "user_epoch": self.user_epoch,
                "instruction_sha256": digest(self.residual),
                "resume": "refuse_uncertain_native_state",
            },
        )

    def invoke(self, op, **payload):
        value = bridge(op, state=self.state, policy=self.policy, **payload)
        self.state = value["state"]
        self.last_bridge_events = value["events"]
        for event in value["events"]:
            event = dict(event)
            kind = event.pop("kind")
            self.event(kind, **event)
        return value["result"]

    def invalidate(self, reason):
        self.event("hmm/invalidated", reason=reason)
        self.messages = []
        self.state = {}
        self.pending = None
        self.alf_plan = None
        self.bank = None
        self.alf_bound_nodes = []
        self.save()

    def callback(self, name):
        self.sequence += 1
        return f"{self.ctx.request['episode']}:{name}:{self.sequence}"

    def instruction(self, tools, extra="", carrier="text"):
        self.tools = tools
        text = bridge("instruction", tools=tools, policy=self.policy, carrier=carrier)["result"]
        # TAU/ARE already send their full native catalogs. No duplicate shell prose.
        text = text + "\n" + extra + "\nFrozen RSI authorship policy:\n" + self.authorship_policy
        self.event("hmm/module-bytes", module="author_instruction", utf8_bytes=len(text.encode()))
        return text

    def slow(self, callback):
        self.invoke("slow", callback=callback)
        self.save()

    def register(self, text, name, args, callback, public, tokens, call_id=None):
        self.tools = deepcopy(self.tools)
        self.bank_catalog_sha256 = digest(self.tools)
        self.event(
            "hmm/module-bytes",
            module="controller_evidence",
            encoding="native-evidence-json/v2",
            public_utf8_bytes=len(public.encode()),
            catalog_utf8_bytes=len(json.dumps(self.tools, ensure_ascii=False).encode()),
            maximum_public_bytes=2097152,
        )
        call = {
            "type": "tool-call",
            "id": call_id or "root_" + digest([callback, name, args])[:20],
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False),
        }
        msg = {"role": "assistant", "content": [{"type": "text", "text": text}, call]}
        self.messages = [{"role": "user", "content": [{"type": "text", "text": public}]}, msg]
        self.pending = call
        try:
            self.bank = self.invoke(
                "register", message=msg, tools=self.tools, callback=callback, tokens=tokens
            )
            if self.bank and self.bank["candidates"]:
                self.bank_status(callback, "nonempty_banks")
        except IntegrationError as exc:
            if not str(exc).startswith("ActorBankContractError:"):
                raise
            self.event("hmm/author-invalid", error=str(exc), source_callback=callback)
            self.messages = []
            self.state = {}
            self.bank = None
            self.pending = None
        self.event("hmm/root", callback=callback, call=call, author_text=text)
        self.save()
        return call

    def decide(self, callback, epoch=None, qualify=None):
        if epoch is not None:
            if self.user_epoch is not None and epoch != self.user_epoch:
                self.invalidate("public_user_or_event_update")
            self.user_epoch = epoch
        if self.bank is not None and digest(self.tools) != self.bank_catalog_sha256:
            self.invalidate("native_tool_contract_changed")
        if not self.enabled:
            self.event("hmm/fallback", callback=callback, reason="authorship_only_control")
            return None
        result = self.invoke("decide", tools=self.tools, messages=self.messages, callback=callback)
        call = result["call"]
        if any(
            row.get("reason") == "guard_unknown"
            for e in self.last_bridge_events
            if e["kind"] == "sar/pre-admission"
            for row in e["rejected"]
        ):
            self.invalidate("guard_unknown")
            call = None
            result["reason"] = "guard_unknown"
        if call and qualify:
            reason = qualify(call)
            if reason:
                self.invalidate(reason)
                call = None
                result["reason"] = reason
        if call:
            self.messages.append({"role": "assistant", "content": [call]})
            self.pending = call
            self.substitution_id = call["id"]
            self.event("hmm/callback-bypassed", callback=callback, call=call)
        else:
            self.event("hmm/fallback", callback=callback, reason=result.get("reason", "no_eligible_graph"))
        self.save()
        return call

    def before_tool(self, name, args, native_id=None):
        if self.pending and (self.pending["name"] != name or json.loads(self.pending["arguments"]) != args):
            self.invalidate("native_action_mismatch")
        ident = (
            native_id
            or (self.pending or {}).get("id")
            or "native_" + digest([self.sequence, name, args, time.time_ns()])[:16]
        )
        journal = self.ctx.work / ("action-" + digest(ident)[:24] + ".json")
        if journal.exists():
            raise IntegrationError("Duplicate or uncertain native execution: " + ident)
        if self.ctx.request["benchmark_id"] == "TAU" and native_id and native_id != self.substitution_id:
            signature = digest([name, args])
            if signature in self.tau_roots:
                self.counts["native_reissued_roots"] += 1
                self.event("hmm/native-reissued-root", native_id=native_id, name=name)
            self.tau_roots.add(signature)
        record = {
            "id": ident,
            "name": name,
            "arguments": args,
            "state": "intent",
            "time": time.time(),
            "callback_sequence": self.sequence,
            "pending": self.pending,
        }
        atomic_json(journal, record)
        self.event("hmm/native-intent", **record)
        return journal, record

    def after_tool(self, ticket, result, error=False, state=None):
        path, record = ticket
        record.update(
            state="executed", result=result, is_error=bool(error), native_state=state, finished=time.time()
        )
        # Durable receipt precedes certificate settlement. A crash in this gap
        # leaves an executed action, never permission to resubmit it.
        atomic_json(path, record)
        self.event("hmm/native-receipt", **record)
        if self.pending:
            call = self.pending
            receipt = {
                "return_code": 1 if error else 0,
                "stdout": result if isinstance(result, str) else json.dumps(result, ensure_ascii=False),
                "stderr": None,
            }
            self.messages.append(
                {
                    "role": "tool",
                    "toolCallId": call["id"],
                    "isError": bool(error),
                    "content": [{"type": "text", "text": json.dumps(receipt, ensure_ascii=False)}],
                }
            )
            if not error:
                self.invoke(
                    "observe",
                    receipt={
                        "call_id": call["id"],
                        "name": call["name"],
                        "arguments": json.loads(call["arguments"]),
                        "result": {"observation": result, "native_state": state},
                    },
                )
            self.pending = None
        self.save()
        if error:
            self.invalidate("native_tool_error")


def split_bank(text):
    tags = re.findall(r"<CHISEL_PLAN>[\s\S]*?</CHISEL_PLAN>", text)
    if len(tags) > 1:
        tags = []
    return re.sub(r"<CHISEL_PLAN>[\s\S]*?</CHISEL_PLAN>", "", text).strip(), "".join(tags)
