"""Per-episode callback boundary between native harnesses and the parent model pool."""

from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import Callable

from rsi_efficiency.catalog import TaskRecord
from rsi_efficiency.methods.candidate import Candidate
from rsi_efficiency.methods.messages import merge_system
from rsi_efficiency.protocol import BenchmarkConfig


class EpisodeContext:
    def __init__(
        self,
        record: TaskRecord,
        config: BenchmarkConfig,
        candidate: Candidate,
        work: Path,
        seed: int,
        model: str,
        episode: str,
        capture: bool,
        send: Callable[[str, list[dict], dict, str], dict],
        scope: ExitStack,
        *,
        grading_ready: Callable[[dict], None] | None = None,
        archive_event: Callable[[dict, list[dict] | None], None] | None = None,
    ) -> None:
        self.record = record
        self.config = config
        self.candidate = candidate
        self.work = work
        self.seed = seed
        self.model = model
        self.episode = episode
        self.capture = capture
        self.grading_ready = grading_ready
        self.archive_event = archive_event
        self.send = send
        self.trace: list[dict] = []
        self.calls = 0
        self.last_tokens = 0
        self.hmm = None
        self.workflow = None
        self._completed_workflow_steps = 0
        self.modules = None
        self.stage = ""
        self.public_state: dict = {}
        if candidate.method == "HarnessMM":
            from rsi_efficiency.methods.harnessmm.runtime import Runtime

            self.request = {
                "hmm_mode": candidate.definition.get("mode", "on"),
                "hmm_instruction": candidate.definition["instruction"],
                "benchmark_id": record.benchmark,
                "task_id": record.task_id,
                "seed": seed,
                "episode": episode,
            }
            self.hmm = Runtime(self)
        if candidate.method == "AFlow":
            from rsi_efficiency.methods.aflow.graph import Candidate as Workflow

            self.workflow = scope.enter_context(Workflow(candidate.definition))
        if candidate.method == "RRSI" and "_mechanisms" in candidate.definition:
            from rsi_efficiency.methods.rrsi.modules import EpisodeModules

            self.modules = EpisodeModules(candidate.definition, self.work, self.episode, self.event)

    def event(self, kind: str, **data) -> None:
        row = {"event": kind, **deepcopy(data)}
        if self.archive_event is not None:
            decisions = (
                [step.record() for step in self.workflow.decisions[: self._completed_workflow_steps]]
                if self.workflow is not None else None
            )
            self.archive_event(row, decisions)
        if self.capture or self.workflow is not None:
            self.trace.append(row)
        if self.modules is not None and kind in {
            "environment_action",
            "retrieval",
            "ircot_state",
            "appworld_execution",
        }:
            self.modules.observe(row, self.stage, self.calls)

    def render_alf(self, template, stage, values, render):
        if self.candidate.method == "RRSI":
            from rsi_efficiency.methods.rrsi.policy import render_alf

            native, current, changes = render_alf(
                self.candidate.definition.get(stage, {}), template, values, render
            )
            if changes:
                self.event(
                    "rrsi_alf_context",
                    stage=stage,
                    request_id=self.calls + 1,
                    changes=changes,
                    added_bytes=len(current.encode()) - len(native.encode()),
                )
            return current
        return render(template, **values)

    def complete(self, messages: list[dict], role: str = "task", *, stage: str, **parameters) -> dict:
        parameters = {
            "temperature": self.config.temperature,
            "top_p": 1.0,
            "max_tokens": self.config.decode_tokens,
            "seed": self.seed,
            **parameters,
        }
        parameters["seed"] = self.seed
        if role == "task":
            self.stage = stage
            messages = self._task_messages(messages, stage, parameters)
        return self._request(role, messages, stage, parameters)

    def _task_messages(self, messages: list[dict], stage: str, parameters: dict) -> list[dict]:
        candidate = self.candidate
        domain = self.record.benchmark
        if candidate.method == "Caveman":
            return merge_system(messages, candidate.definition["instruction"])
        if candidate.method in ("GEPA-P", "ACE"):
            from rsi_efficiency.methods.prompt_policy import bullet_id, choose_bullets, deploy, display_bullet

            bullets = choose_bullets(candidate.definition, domain, messages, stage) if candidate.method == "ACE" else []
            instruction = "\n".join(map(display_bullet, bullets)) if candidate.method == "ACE" else candidate.definition["instruction"]
            rendered = deploy(messages, instruction, domain, stage)
            if self.capture and rendered is not messages:
                self.event(
                    "strategy_injection", stage=stage, request_id=self.calls + 1,
                    bullet_ids=[bullet_id(b) for b in bullets],
                    added_bytes=sum(len(m["content"].encode()) for m in rendered if m["role"] == "system")
                    - sum(len(m["content"].encode()) for m in messages if m["role"] == "system"),
                )
            return rendered
        if candidate.method == "RRSI":
            from rsi_efficiency.methods.rrsi.modules import encode
            from rsi_efficiency.methods.rrsi.policy import apply

            stage = "answer" if domain == "IFB" else stage
            output, changes = apply(candidate.definition, messages, stage, "task")
            if self.modules is not None:
                output, modules = self.modules.render(output, stage, self.calls + 1)
                changes.extend(modules)
            if self.capture and output != messages:
                self.event(
                    "rrsi_components",
                    stage=stage,
                    request_id=self.calls + 1,
                    changes=changes,
                    added_bytes=len(encode(output)) - len(encode(messages)),
                )
            return output
        if self.workflow is not None:
            from rsi_efficiency.methods.aflow.graph import render

            return render(
                self.workflow,
                domain,
                messages,
                stage,
                self.public_state,
                self.trace,
                lambda prompt: (
                    self._request("task", prompt, "review", parameters)["data"]["choices"][0]["message"][
                        "content"
                    ]
                    or ""
                ),
                parameters=parameters,
                capture_frame=self.capture,
            )
        return messages

    def _request(self, role: str, messages: list[dict], stage: str, parameters: dict) -> dict:
        reply = self.send(role, messages, parameters, stage)
        self.calls += 1
        self.last_tokens = reply["total_tokens"]
        if self.hmm is not None and role == "task":
            self.hmm.paid_author(self.last_tokens)
        if (self.capture or self.workflow is not None) and role == "task":
            if self.workflow is not None and stage != "review":
                self._completed_workflow_steps = len(self.workflow.decisions)
            message = reply["data"]["choices"][0]["message"]
            metadata = {
                "request_id": self.calls,
                "parameters": {k: v for k, v in parameters.items() if k != "tools"},
            }
            if self.record.benchmark in ("HQA", "IFB"):
                metadata["public_state"] = dict(self.public_state)
            self.event(
                "model",
                stage=stage,
                messages=messages,
                tools=parameters.get("tools"),
                output={key: message[key] for key in ("content", "tool_calls") if key in message},
                total_tokens=self.last_tokens,
                **metadata,
            )
        return {**reply, "usage": reply["data"]["usage"], "request_id": str(self.calls)}

    def text(self, prompt: str, *, stage: str, **parameters) -> str:
        reply = self.complete([{"role": "user", "content": prompt}], stage=stage, **parameters)
        return reply["data"]["choices"][0]["message"].get("content") or ""
