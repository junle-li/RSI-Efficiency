"""Execute candidate skill, client-tool and memory components in isolation."""

import json
import os
import signal
import subprocess
import tempfile
from pathlib import Path

from rsi_efficiency.common import digest
from rsi_efficiency.sandbox import python_namespace


def encode(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False).encode()


def bundle(policy):
    return policy.get("_mechanisms", {"version": 1, "mechanisms": [], "sources": {}})


class InvalidMechanism(BaseException):
    """Escape native task-level exception recovery and reject this candidate in the parent."""


def invoke(sources, entry, arguments):
    with tempfile.TemporaryDirectory(prefix="rrsi-module-") as folder:
        root = Path(folder)
        for rel, body in sources.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body)
        command = python_namespace(
            (Path(__file__).with_name("module_worker.py"), "/loader.py"),
            (root, "/harness"),
            directory="/harness",
        )
        command.append("/loader.py")
        # File-backed output inherits the worker's hard file-size limit; hostile
        # writes to fd 1/2 cannot grow an unbounded pipe buffer in the parent.
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            child = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, env={}, start_new_session=True
            )
            try:
                child.communicate(encode({"entry": entry, "arguments": arguments}), timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate()
                raise InvalidMechanism("isolated mechanism time limit") from None
            stdout.seek(0)
            stderr.seek(0)
            output, error = stdout.read(65538), stderr.read(8192)
            if child.returncode and error.startswith(b"bwrap:"):
                raise RuntimeError("Cannot start the mechanism sandbox: " + error.decode(errors="replace"))
            if child.returncode or len(output) > 65537:
                raise InvalidMechanism("isolated mechanism failed: " + error.decode(errors="replace")[-1200:])
            try:
                return json.loads(output)
            except (ValueError, RecursionError) as error:
                raise InvalidMechanism("mechanism returned invalid JSON") from error


class EpisodeModules:
    def __init__(self, policy, work, identity, emit):
        self.data = bundle(policy)
        self.emit = emit
        self.states, self.events, self.receipts, self.occurrences = {}, [], set(), {}

    def call(self, item, action, ref, args, token, stage, request_id):
        result = invoke(self.data["sources"], ref, args)
        self.emit(
            "mechanism_invocation",
            mechanism_id=item["id"],
            action=action,
            stage=stage,
            request_id=request_id,
            invocation_id=digest([item["id"], action, token]),
        )
        return result

    def update(self, view, token, stage, request_id):
        for item in self.data["mechanisms"]:
            if item["interface"] != "memory" or stage not in item["stages"]:
                continue
            before = self.states.get(item["id"], {})
            after = self.call(item, "update", item["update"], [view, before], token, stage, request_id)
            if not isinstance(after, dict) or len(encode(after)) > 65536:
                raise InvalidMechanism("memory update must return a bounded JSON object")
            self.states[item["id"]] = after
            self.emit(
                "mechanism_state",
                mechanism_id=item["id"],
                stage=stage,
                request_id=request_id,
                transition_id=digest([item["id"], token]),
                changed=before != after,
                before_sha256=digest(before),
                after_sha256=digest(after),
                state=after,
            )

    def observe(self, event, stage, request_id):
        if not self.data["mechanisms"]:
            return
        key = digest([request_id, event["event"]])
        count = self.occurrences.get(key, 0)
        self.occurrences[key] = count + 1
        token = [key, count]
        self.events = (self.events + [event])[-128:]
        view = {"stage": stage, "event": event, "messages": [], "events": self.events}
        self.update(view, token, stage, request_id)

    def render(self, messages, stage, request_id):
        if not self.data["mechanisms"]:
            return messages, []
        public = messages
        for message in public:
            if message.get("role") == "tool":
                receipt = digest([message.get("tool_call_id"), message.get("content")])
                if receipt not in self.receipts:
                    self.receipts.add(receipt)
                    self.observe({"event": "public_receipt", "message": message}, stage, request_id)
        view = {
            "stage": stage,
            "messages": public,
            "events": self.events,
            "event": {"event": "before_request"},
        }
        self.update(view, [request_id, "before_request"], stage, request_id)
        context, changed = [], []
        for item in self.data["mechanisms"]:
            if stage not in item["stages"]:
                self.emit(
                    "mechanism_skip",
                    mechanism_id=item["id"],
                    stage=stage,
                    request_id=request_id,
                    reason="different_stage",
                )
                continue
            kind, text = item["interface"], None
            if kind == "skill":
                catalog = [{"id": s["id"], "description": s["description"]} for s in item["catalog"]]
                # Only metadata is exposed first; body bytes are loaded after selection.
                directory = "Skill directory: " + encode(catalog).decode()
                context.append(directory)
                self.emit(
                    "skill_directory",
                    mechanism_id=item["id"],
                    stage=stage,
                    request_id=request_id,
                    catalog=catalog,
                    exposed_bytes=len(directory.encode()),
                )
                selected = self.call(
                    item,
                    "select",
                    item["select"],
                    [{**view, "catalog": catalog}],
                    request_id,
                    stage,
                    request_id,
                )
                by_id = {s["id"]: s for s in item["catalog"]}
                if (
                    not isinstance(selected, list)
                    or any(not isinstance(s, str) or s not in by_id for s in selected)
                    or len(set(selected)) != len(selected)
                ):
                    raise InvalidMechanism("skill selector must return unique catalog IDs")
                for name in selected:
                    skill = by_id[name]
                    body = self.data["sources"][skill["path"]]
                    context.append("Skill " + name + ":\n" + body)
                    self.emit(
                        "skill_load",
                        mechanism_id=item["id"],
                        stage=stage,
                        request_id=request_id,
                        skill_id=name,
                        body_sha256=digest(body),
                        loaded_bytes=len(body.encode()),
                    )
                if selected:
                    changed.append(item["id"])
            elif kind == "client_tool":
                result = self.call(item, "run", item["run"], [view], request_id, stage, request_id)
                if not isinstance(result, dict) or set(result) != {"context"}:
                    raise InvalidMechanism("client_tool returns {context: JSON value}")
                if result["context"] not in (None, "", [], {}):
                    text = encode(result["context"]).decode()
            else:
                state = self.states.get(item["id"], {})
                keys = self.call(item, "read", item["read"], [view, state], request_id, stage, request_id)
                if (
                    not isinstance(keys, list)
                    or any(not isinstance(k, str) or k not in state for k in keys)
                    or len(set(keys)) != len(keys)
                ):
                    raise InvalidMechanism("memory read returns unique stored keys")
                if keys:
                    text = encode({k: state[k] for k in keys}).decode()
                self.emit(
                    "mechanism_read",
                    mechanism_id=item["id"],
                    stage=stage,
                    request_id=request_id,
                    selected_keys=keys,
                    state={k: state[k] for k in keys},
                )
            if text:
                context.append(item["id"] + ": " + text)
                changed.append(item["id"])
        sent = messages
        if context:
            addition = "\n\nCandidate context:\n" + "\n\n".join(context)
            if messages and messages[0]["role"] == "system" and isinstance(messages[0].get("content"), str):
                sent = [{**messages[0], "content": messages[0]["content"] + addition}, *messages[1:]]
            else:
                sent = [{"role": "system", "content": addition.lstrip("\n")}, *messages]
        self.emit(
            "mechanism_render",
            stage=stage,
            request_id=request_id,
            mechanisms=changed,
            messages_changed=sent != messages,
            before_sha256=digest(messages),
            after_sha256=digest(sent),
            added_bytes=len(encode(sent)) - len(encode(messages)),
        )
        return sent, changed
