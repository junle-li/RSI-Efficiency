from types import SimpleNamespace

import pytest

from rsi_efficiency.core import Evaluation
from rsi_efficiency.h0 import adaplanner
from rsi_efficiency.h0.adaplanner_chat import parse_plan
from rsi_efficiency.h0.alf_actions import bind_action, plan_feedback


class State(dict):
    def __init__(self, feedback, *, won=False, commands=()):
        super().__init__(won=won, admissible_commands=commands)
        self.feedback = feedback


class Game:
    def __init__(self, work, replies):
        self.game = work / "pick_and_place_simple-fixture/trial/game.tw-pddl"
        self.state = State("Welcome\n\nYou see a desk 1. Your task is to: put a cup on the desk.")
        self.env = self
        self.actions = []
        self.replies = iter(replies)

    def step(self, action):
        self.actions.append(action)
        self.state = next(self.replies)
        return self.state, float(self.state["won"]), self.state["won"]

    def evaluate(self):
        return Evaluation(float(self.state["won"]), {"success": self.state["won"]}, "TextWorld won")

    def close(self):
        pass


def replay(tmp_path, monkeypatch, states, answers):
    game = Game(tmp_path, states)
    prompts, events = [], []

    def text(prompt, *, stage, **parameters):
        prompts.append((stage, prompt))
        return answers[stage]

    context = SimpleNamespace(
        work=tmp_path,
        config=SimpleNamespace(decode_tokens=16384),
        hmm=None,
        text=text,
        render_alf=lambda template, stage, values, render: render(template, **values),
        event=lambda kind, **data: events.append((kind, data)),
    )
    monkeypatch.setattr(adaplanner, "ALFWorld", lambda record: game)
    result = adaplanner.execute(None, {}, context)
    return game.actions, prompts, events, result


def test_native_plan_updates_location_and_inventory_on_success(tmp_path, monkeypatch):
    plan = """def solution(agent, start_from=1):
    agent.goto("desk 1")
    agent.goto("missing 99")
    assert agent.location == "desk 1"
    agent.take(object="missing 99", receptacle="desk 1")
    assert agent.holding is None
    agent.take(object="cup 1", receptacle="desk 1")
    agent.put(object="cup 1", receptacle="missing 99")
    assert agent.holding == "cup 1"
    assert agent.put("cup 1", "desk 1") == "You put the cup 1 in/on the desk 1."
    assert agent.holding is None
"""
    states = [
        State("You arrive at loc 1. On the desk 1, you see a cup 1."),
        State("Nothing happens."),
        State("Nothing happens."),
        State("You pick up the cup 1 from the desk 1.", commands=["move cup 1 to desk 1"]),
        State("Nothing happens.", commands=["move cup 1 to desk 1"]),
        State("You move the cup 1 to the desk 1.", won=True),
    ]
    actions, prompts, events, result = replay(
        tmp_path, monkeypatch, states, {"initial_plan": plan, "code_check": "[Decision] No"}
    )
    assert actions == [
        "go to desk 1",
        "go to missing 99",
        "take missing 99 from desk 1",
        "take cup 1 from desk 1",
        "move cup 1 to missing 99",
        "move cup 1 to desk 1",
    ]
    last = [data for kind, data in events if kind == "environment_action"][-1]
    assert last["logical_action"] == "put cup 1 in/on desk 1"
    assert last["raw_observation"] == "You move the cup 1 to the desk 1."
    assert last["observation"] == "You put the cup 1 in/on the desk 1."
    assert result["evaluation"]["quality"] == 1
    assert [stage for stage, _ in prompts] == ["initial_plan", "code_check"]


@pytest.mark.parametrize("won", [True, False])
def test_fiftieth_step_is_scored_before_stopping_model_calls(tmp_path, monkeypatch, won):
    plan = """def solution(agent, start_from=1):
    for i in range(49):
        agent.goto("desk 1")
    ask("before step 50")
    try:
        agent.goto("desk 1")
    finally:
        ask("after step 50")
"""
    states = [State("You arrive at desk 1.")] * 49 + [State("Final feedback.", won=won)]
    actions, prompts, events, result = replay(
        tmp_path,
        monkeypatch,
        states,
        {"initial_plan": plan, "code_check": "No", "in_plan": "ok"},
    )
    assert len(actions) == 50
    assert prompts[-1] == ("in_plan", "before step 50")
    assert len(prompts) == 3
    assert events[-2][0] == "environment_action"
    assert events[-2][1]["raw_observation"] == "Final feedback."
    assert events[-1] == ("episode_step_limit", {"steps": 50, "official_won": won})
    assert result["answer"] == {"success": won, "steps": 50, "refinements": 0}


def test_repair_feedback_and_restart_requests_match_remaining_attempts(tmp_path, monkeypatch):
    plan = 'def solution(agent, start_from=1):\n    agent.goto("desk 1")'
    repair = f"Prose before\n```python\n{plan}\n```\nProse after"
    actions, prompts, _, result = replay(
        tmp_path,
        monkeypatch,
        [State(f"Feedback {i}") for i in range(6)],
        {"initial_plan": plan, "code_check": "No", "feedback_repair": repair, "restart_step": "1"},
    )
    assert len(actions) == 6
    assert [stage for stage, _ in prompts] == [
        "initial_plan",
        "code_check",
        "feedback_repair",
        "restart_step",
        "feedback_repair",
        "restart_step",
        "feedback_repair",
        "feedback_repair",
        "feedback_repair",
    ]
    latest = prompts[-1][1]
    assert plan in latest
    assert "Recent interactions (action, observation): [('go to desk 1', 'Feedback 2')" in latest
    assert "('go to desk 1', 'Feedback 4')" in latest
    assert result["answer"]["refinements"] == 5
    assert parse_plan(repair).error is not None
    assert parse_plan(repair + repair, allow_prose=True).error is not None
    assert parse_plan(repair.replace('agent.goto("desk 1")', "import os"), allow_prose=True).error is not None


@pytest.mark.parametrize("command", ["move cup 1 to bowl 1", "put cup 1 into bowl 1", "put cup 1 in bowl 1"])
def test_placement_binding_requires_exact_object_and_target(command):
    wire, placement = bind_action("put cup 1 in/on bowl 1", ["move cup 1 to desk 1", command])
    assert wire == command
    assert plan_feedback("PutObject: You put the cup 1 in the bowl 1.", placement) == (
        "You put the cup 1 in/on the bowl 1."
    )
    assert plan_feedback("Nothing happens.", placement) == "Nothing happens."
