"""Official τ² LLMAgent, user simulator, text orchestrator and reward evaluator."""

from __future__ import annotations

import json
import math

from rsi_efficiency.common import atomic_json, digest
from rsi_efficiency.grading import GradingIssue


class _InvalidAction(Exception):
    def __init__(self, role, reason, reply):
        self.role = role
        self.reason = reason
        self.reply = reply


def _finite_json_number(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _action_calls(items, role, reply):
    from tau2.data_model.message import ToolCall

    calls = []
    for item in items:
        function = item["function"]
        encoded = function.get("arguments")
        if isinstance(encoded, str):
            try:
                args = json.loads(encoded, parse_float=_finite_json_number, parse_constant=_finite_json_number)
            except (ValueError, RecursionError):
                args = None
        else:
            args = None
        if not isinstance(args, dict):
            raise _InvalidAction(role, f"invalid_{role}_tool_arguments", reply)
        calls.append(ToolCall(id=item["id"], name=function["name"], arguments=args))
    return calls


def execute(record, payload, context, *, recorded=None):
    import tau2.utils.llm_utils as llm
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.data_model.simulation import SimulationRun, TerminationReason, TextRunConfig
    from tau2.data_model.tasks import Task
    from tau2.environment.environment import ReplayIntegrityError
    from tau2.evaluator.reply import InvalidJudgeReply
    from tau2.runner.build import build_text_orchestrator
    from tau2.runner.simulation import run_simulation

    from rsi_efficiency.methods.harnessmm.authoring import (
        TAU_TURN_TOOL,
        ProviderAuthorFormatError,
        project_tau_turn,
        tau_turn_tools,
    )
    from rsi_efficiency.methods.harnessmm.hooks import install_tau, tau_generate
    from rsi_efficiency.methods.messages import merge_system

    runtime = context.hmm

    def generate_once(model, messages, tools=None, tool_choice=None, call_name=None, **kwargs):
        llm.validate_message_history(messages)
        role = (
            "task"
            if call_name == "agent_response"
            else "environment"
            if call_name and "user" in call_name
            else "evaluator"
        )
        parameters = {
            key: kwargs[key]
            for key in ("temperature", "top_p", "max_tokens", "stop", "seed", "response_format")
            if key in kwargs and kwargs[key] is not None
        }
        schemas = [tool.openai_schema for tool in tools or []]
        if schemas:
            parameters.update(tools=schemas, tool_choice=tool_choice or "auto")
        public = llm.to_litellm_messages(messages)

        def invoke(instruction=""):
            wire = parameters
            if instruction:
                read_only = [tool.name for tool in tools if not runtime.tau_env._is_mutating_tool(tool.name)]
                wire = {
                    **parameters,
                    "tools": tau_turn_tools(tools, runtime.policy, read_only),
                    "tool_choice": {"type": "function", "function": {"name": TAU_TURN_TOOL}},
                }
                context.event("hmm/author-wire", native_catalog_sha256=digest(schemas))
            completion = context.complete(
                merge_system(public, instruction), role=role, stage=call_name or role, **wire
            )
            data = completion["data"]
            message = data["choices"][0]["message"]
            if instruction:
                from jsonschema import Draft202012Validator

                native = {s["function"]["name"]: s["function"]["parameters"] for s in schemas}
                try:
                    if not (message.get("content") or "").strip() and not message.get("tool_calls"):
                        runtime.event("hmm/root-invalid", error="empty_agent_action")
                        raise _InvalidAction("agent","empty_agent_action",data)
                    turn = project_tau_turn(message, f"{context.episode}-{context.calls}")
                    for item in turn.calls:
                        name, args = item["name"], item["arguments"]
                        if name not in native or not Draft202012Validator(native[name]).is_valid(args):
                            raise ProviderAuthorFormatError("invalid_native_root_arguments")
                except ProviderAuthorFormatError as exc:
                    runtime.event("hmm/root-invalid", error=str(exc))
                    raise _InvalidAction("agent", str(exc), data) from exc
                if turn.error:
                    runtime.event("hmm/author-invalid", error=turn.error)
                content, calls = turn.content, [ToolCall(**item) for item in turn.calls]
            else:
                content = message.get("content")
                items = message.get("tool_calls") or []
                if role == "evaluator" and items:
                    raise InvalidJudgeReply(call_name, "Judge returned tool calls", data)
                actor = "agent" if role == "task" else "user"
                calls = _action_calls(items, actor, data)
            response = AssistantMessage(
                role="assistant",
                content=content,
                tool_calls=calls or None,
                cost=None,
                usage={
                    key: data["usage"][key]
                    for key in ("prompt_tokens", "completion_tokens")
                    if key in data["usage"]
                },
                raw_data=data,
                generation_time_seconds=completion["elapsed_seconds"],
            )
            if role != "evaluator" and not response.has_content() and not response.is_tool_call():
                actor = "agent" if role == "task" else "user"
                raise _InvalidAction(actor, f"empty_{actor}_action", data)

            return response, turn.bank if instruction else ""

        if role == "task" and runtime is not None:
            return tau_generate(runtime, messages, tools or [], invoke)
        return invoke()[0]

    def forbidden(*args, **kwargs):
        raise RuntimeError("τ² provider calls must go through the experiment API pool")

    llm._generate_once = generate_once
    llm.completion = forbidden
    task = Task.model_validate(payload)
    config = TextRunConfig(
        domain=record.stratum,
        agent="llm_agent",
        llm_agent=context.model,
        llm_user=context.model,
        llm_args_agent={"temperature": 0},
        llm_args_user={"temperature": 0},
        language="en",
        seed=context.seed,
        max_steps=200,
        timeout=context.config.episode_seconds,
    )
    orchestrator = build_text_orchestrator(config, task, seed=context.seed, simulation_id=context.episode)
    if runtime is not None:
        runtime.tau_env = orchestrator.environment
        install_tau(runtime)

    failure_reason = None
    native_step = orchestrator.step

    def step():
        nonlocal failure_reason
        try:
            native_step()
        except _InvalidAction as error:
            failure_reason = error.reason
            atomic_json(context.work / "invalid-action.json", {"reason": error.reason, "reply": error.reply})
            orchestrator.done = True
            orchestrator.termination_reason = (
                TerminationReason.USER_ERROR if error.role == "user" else TerminationReason.AGENT_ERROR
            )

    orchestrator.step = step
    def save_trajectory(simulation):
        if runtime is not None:
            metrics = {"harnessmm": runtime.counts, "termination_reason": simulation.termination_reason.value}
            if failure_reason is not None:
                metrics["failure_reason"] = failure_reason
            atomic_json(context.work/"actor-metrics.json",metrics)
        if context.capture:
            atomic_json(context.work / "dialogue-trace.json", context.trace)
        trajectory = simulation.model_dump(mode="json")
        if context.grading_ready is None:
            atomic_json(context.work / "trajectory.json", trajectory)
        else:
            context.grading_ready(trajectory)

    replay = SimulationRun.model_validate(recorded) if recorded is not None else None
    try:
        simulation = run_simulation(
            orchestrator, recorded=replay,
            before_evaluation=save_trajectory if replay is None else None,
        )
    except InvalidJudgeReply as error:
        atomic_json(context.work / "judge-error.json", {
            "stage": error.stage, "error": str(error), "reply": error.raw_reply,
        })
        raise GradingIssue("pending_evaluation", f"{error.stage}: {error}") from error
    except ReplayIntegrityError as error:
        atomic_json(context.work / "replay-error.json", {"error": str(error)})
        raise GradingIssue("integrity_failed", str(error)) from error
    atomic_json(context.work / "simulation.json", simulation.model_dump(mode="json"))
    reward = simulation.reward_info
    metrics = reward.model_dump(mode="json")
    if failure_reason is not None:
        metrics.update(termination_reason=simulation.termination_reason.value, failure_reason=failure_reason)
    return {
        "answer": None,
        "evaluation": {
            "quality": float(reward.reward),
            "metrics": metrics,
            "evaluator": "tau2.evaluate_simulation ALL with native reward_basis",
        },
    }
