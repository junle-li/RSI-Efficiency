"""Original ReCoMa ReAct controller and AppWorld TestTracker grading."""

from __future__ import annotations

import json
import sys
import types

from rsi_efficiency.common import ROOT
from rsi_efficiency.protocol import STATIC_METHODS
from rsi_efficiency.recoma_messages import extract_role_messages

SOURCE = ROOT / "external/benchmarks/appworld"


def execute(record, payload, context):
    sys.path[:0] = [str(SOURCE), str(ROOT / "external/harnesses/recoma")]
    import _jsonnet
    import freezegun

    from rsi_efficiency.methods.harnessmm.hooks import app_generate, install_app

    # ReCoMa registers optional generators eagerly. Only the native dispatcher
    # generator is allowed to reach the provider.
    boundary = types.ModuleType("litellm")

    def forbidden(*args, **kwargs):
        raise RuntimeError("AppWorld provider calls must go through the experiment API pool")

    boundary.completion = forbidden
    boundary.completion_cost = forbidden
    sys.modules["litellm"] = boundary
    clock_exclusions = ["rsi_efficiency", "httpx", "requests", "urllib3", "threading"]
    if context.candidate.method in ("RRSI", "HarnessMM"):
        # Hook subprocess deadlines use monotonic wall time while the AppWorld task clock is frozen.
        clock_exclusions.extend(("subprocess", "selectors"))
    freezegun.configure(extend_ignore_list=clock_exclusions)
    from appworld.environment import AppWorld
    from experiments.code.recoma.appworld_prompted_lm import AppworldPromptedLMModel
    from experiments.code.recoma.appworld_reader import AppWorldExample
    from experiments.code.recoma.singleton_appworld import SingletonAppWorld
    from recoma.models.core.base_model import BaseModel
    from recoma.models.core.generator import GenerationOutputs, LMGenerator
    from recoma.search.search import SearchAlgo

    from rsi_efficiency.h0.appworld_chat import ReActTemplate

    runtime = context.hmm
    if runtime is not None:
        install_app(runtime)
    else:
        native_execute = AppWorld.execute
        seen_docs = set()
        profile = dict(
            code_executions=0,
            observation_bytes=0,
            documentation_requests=0,
            repeated_documentation_requests=0,
        )

        def observed(world, code, *args, **kwargs):
            offset = len(world.requester.requests)
            result = native_execute(world, code, *args, **kwargs)
            profile["code_executions"] += 1
            profile["observation_bytes"] += len(result.encode("utf-8"))
            for request in world.requester.requests[offset:]:
                if request["url"].startswith("/api_docs/"):
                    key = json.dumps(request, sort_keys=True)
                    profile["documentation_requests"] += 1
                    profile["repeated_documentation_requests"] += int(key in seen_docs)
                    seen_docs.add(key)
            context.event("appworld_execution", action=code, observation=result)
            return result

        AppWorld.execute = observed

    @BaseModel.register("rsi_appworld_role_chat")
    class RoleAwareAction(AppworldPromptedLMModel):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.chat_template = ReActTemplate(self.prompt)

        def generate_output(self, state):
            node = state.get_open_node()
            fields = self.populate_template_dictionary(node.input_str, state)
            chat = self.chat_template.render(
                fields, state.data["appworld_history_headers"], self.max_prompt_length
            )
            result = self.generator.generate_messages(chat.messages(), state)
            node.add_input_output_prompt(chat.text, result)
            return result

    @LMGenerator.register("rsi_dispatcher")
    class Generator(LMGenerator):
        extract_role_messages = staticmethod(extract_role_messages)

        def __init__(self, **kwargs):
            kwargs.pop("model")
            kwargs.pop("use_cache")
            super().__init__(**kwargs)

        def generate(self, input_str, current_state):
            return self.generate_messages(extract_role_messages(input_str), current_state)

        def generate_messages(self, messages, current_state):
            def complete(messages, **wire):
                return context.complete(
                    messages, stage="code", temperature=self.generator_params.temperature, **wire
                )

            if runtime is None:
                result = complete(messages)
                answer = result["data"]["choices"][0]["message"].get("content") or ""
            else:
                answer = app_generate(runtime, messages, complete)
            return self.finish_generation(answer, current_state)

        def finish_generation(self, answer, current_state):
            key = f"openai.{context.model}.calls"
            current_state.data[key] = current_state.data.get(key, 0) + 1
            for marker in self.generator_params.stop:
                answer = answer.split(marker)[0]
            return GenerationOutputs(outputs=[answer])

    config = json.loads(
        _jsonnet.evaluate_file(str(SOURCE / "experiments/configs/react_gpt4o_test_normal.jsonnet"))
    )["config"]
    action = config["models"]["action"]
    action["prompt_file"] = str(SOURCE / "experiments/prompts/react.txt")
    if context.candidate.method in (*STATIC_METHODS, "RRSI", "GEPA-P", "ACE", "HarnessMM"):
        action["type"] = "rsi_appworld_role_chat"
    action["generator_params"].update(type="rsi_dispatcher", temperature=context.config.temperature)
    config["search"]["stopping_conditions"] = [
        item for item in config["search"]["stopping_conditions"] if item["type"] != "max_llm_cost"
    ]
    AppWorld.init_defaults.timeout_seconds = 60
    AppWorld.init_defaults.random_seed = context.seed
    AppWorld.init_defaults.experiment_name = str(context.work / "appworld")
    models = {name: BaseModel.from_dict(settings) for name, settings in config["models"].items()}
    search = SearchAlgo.from_dict(
        {
            **config["search"],
            "model_list": models,
            "renderers": [],
            "output_dir": str(context.work / "search"),
        }
    )
    example = AppWorldExample(task_id=record.task_id, task_description="", gold_answer="N/A")
    try:
        prediction = search.predict(example)
        tracker = prediction.final_state.data["test_tracker"]
        success = tracker["success"] if "success" in tracker else not tracker["fail"]
        return {
            "answer": prediction.prediction,
            "evaluation": {
                "quality": float(success),
                "metrics": {**tracker, "appworld_profile": profile} if runtime is None else tracker,
                "evaluator": "AppWorld.evaluate/TestTracker",
            },
        }
    finally:
        singleton = SingletonAppWorld()
        if SingletonAppWorld._shared_world is not None:
            singleton.world.close()
