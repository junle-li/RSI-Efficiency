"""Execute AdaPlanner plans with the native TextWorld action and scoring boundary."""

from __future__ import annotations

import ast
import builtins
import io
import json
import os
import re
import sys
import traceback
from dataclasses import asdict
from functools import partial

from rsi_efficiency.benchmarks.alfworld import ALFWorld
from rsi_efficiency.common import ROOT
from rsi_efficiency.h0.adaplanner_chat import (
    EpisodeStepLimit,
    extract_solution,
    run_episode,
    validate_solution,
)
from rsi_efficiency.h0.alf_actions import bind_action, bind_agent, plan_feedback

SOURCE = ROOT / "external/harnesses/adaplanner/ALFWorld"
MAX_ACTIONS = 50
SAFE_BUILTINS = (
    "range",
    "len",
    "str",
    "int",
    "float",
    "bool",
    "list",
    "dict",
    "set",
    "tuple",
    "enumerate",
    "zip",
    "sorted",
    "reversed",
    "min",
    "max",
    "sum",
    "any",
    "all",
    "abs",
    "print",
    "isinstance",
    "type",
    "Exception",
    "ValueError",
    "AssertionError",
    "RuntimeError",
)


def execute(record, payload, context):
    from rsi_efficiency.methods.harnessmm.hooks import alf_ask, alf_before, alf_plan_selected

    cells = json.loads((ROOT / "configs/alfworld/notebook-cells.json").read_text())
    benchmark = ALFWorld(record)
    steps = 0
    hmm = context.hmm

    def at_step_limit():
        return steps >= MAX_ACTIONS

    class BatchEnv:
        def reset(self):
            return [benchmark.state.feedback], {"extra.gamefile": [str(benchmark.game)]}

        def step(self, actions):
            nonlocal steps
            if at_step_limit():
                raise EpisodeStepLimit()
            logical = actions[0]
            command, placement = bind_action(logical, benchmark.state.get("admissible_commands") or ())
            if hmm is not None:
                # Authored plans name the public action; the receipt records TextWorld feedback.
                ticket = alf_before(hmm, logical)
            benchmark.state, reward, done = benchmark.env.step(command)
            steps += 1
            raw = benchmark.state.feedback
            feedback = plan_feedback(raw, placement)
            won = bool(benchmark.state.get("won"))
            context.event(
                "environment_action",
                action=command,
                logical_action=logical,
                raw_observation=raw,
                observation=ns["process_ob"](feedback),
                won=won,
            )
            if hmm is not None:
                hmm.after_tool(ticket, raw, False, state={"won": won})
            if at_step_limit():
                context.event("episode_step_limit", steps=steps, official_won=won)
                raise EpisodeStepLimit()
            return [feedback], [reward], [done], {"won": [won]}

    ns = {
        "re": re,
        "sys": sys,
        "io": io,
        "traceback": traceback,
        "os": os,
        "literal_eval": ast.literal_eval,
        "env": BatchEnv(),
    }
    exec(compile(cells["2"], "alfworld.ipynb:cell2", "exec"), ns)
    ns.update(
        GPT_MODEL="gpt-3.5",
        MAX_TOKENS=context.config.decode_tokens,
        save_to_folder=str(context.work),
        PR_FILE=str(context.work / "Prompt_Response.txt"),
        LOG_FILE=str(context.work / "interaction_log.txt"),
    )
    for index, kind in ((4, ast.FunctionDef), (5, ast.FunctionDef), (8, ast.ClassDef)):
        tree = ast.parse(cells[str(index)])
        tree.body = [node for node in tree.body if isinstance(node, kind)]
        exec(compile(tree, f"alfworld.ipynb:cell{index}", "exec"), ns)
    exec(compile((SOURCE / "prompt.py").read_bytes(), "prompt.py", "exec"), ns)
    ns["Agent"] = bind_agent(
        ns["Agent"],
        lambda target: benchmark.state.feedback.startswith(
            (f"You arrive at {target}.", "You arrive at loc ")
        ),
    )

    def ask(prompt, purpose=None):
        if at_step_limit():
            raise EpisodeStepLimit()
        stage = purpose or "in_plan"

        def slow(text):
            return context.text(
                text.strip(), stage=stage, temperature=0, frequency_penalty=0.0, presence_penalty=0.0
            ).strip()

        if hmm is not None:
            hmm.alf_purpose = purpose
            parse = partial(extract_solution, allow_prose=stage == "feedback_repair")
            answer = alf_ask(hmm, prompt, slow, parse)
        else:
            answer = slow(prompt)
        context.event("adaplanner_model_output", purpose=stage, answer=answer)
        return answer

    ns["ask"] = ask
    plan_globals = {
        "__builtins__": {name: getattr(builtins, name) for name in SAFE_BUILTINS},
        "ask": ask,
        "literal_eval": ast.literal_eval,
    }

    def execute_plan(code):
        tree = validate_solution(code, restored=True)
        exec(compile(tree, "<adaplanner_solution>", "exec"), plan_globals)
        return plan_globals["solution"]

    def selected(plan):
        if hmm is not None:
            alf_plan_selected(hmm, plan)

    try:
        outcome = run_episode(
            ns,
            ask,
            execute_plan,
            context.event,
            on_plan=selected,
            render_prompt=context.render_alf,
            at_step_limit=at_step_limit,
        )
        evaluation = benchmark.evaluate()
        return {
            "answer": {
                "success": bool(evaluation.quality),
                "steps": steps,
                "refinements": outcome["num_try"],
            },
            "evaluation": asdict(evaluation),
        }
    finally:
        benchmark.close()
