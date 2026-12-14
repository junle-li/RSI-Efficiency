"""Bind AdaPlanner's public action and feedback conventions to TextWorld."""

import re
from collections.abc import Collection


def bind_action(action: str, admissible: Collection[str]) -> tuple[str, tuple[str, str] | None]:
    placement = re.fullmatch(r"put (.+) in/on (.+)", action)
    if placement is None:
        return action, None
    obj, target = placement.groups()
    commands = (f"move {obj} to {target}", f"put {obj} into {target}", f"put {obj} in {target}")
    command = next((candidate for candidate in commands if candidate in admissible), commands[0])
    return command, (obj, target)


def plan_feedback(raw: str, placement: tuple[str, str] | None) -> str:
    if placement is None:
        return raw
    obj, target = placement
    sentence = raw.strip().split(": ", 1)[-1]
    if sentence in (f"You move the {obj} to the {target}.", f"You put the {obj} in the {target}."):
        return f"You put the {obj} in/on the {target}."
    return raw


def bind_agent(native, arrived):
    class Agent(native):
        def goto(self, receptacle):
            observation = self.observation(f"go to {receptacle}")
            if arrived(receptacle):
                self.location = receptacle
            return observation

        def take(self, object, receptacle):
            if self.holding is not None:
                return None
            observation = self.observation(f"take {object} from {receptacle}")
            sentence = observation.strip().split(": ", 1)[-1]
            if sentence in (
                f"You pick up the {object} from the {receptacle}.",
                f"You pick up the {object}.",
            ):
                self.holding = object
            return observation

        def put(self, object, receptacle):
            if self.holding != object:
                return None
            observation = self.observation(f"put {object} in/on {receptacle}")
            if observation.strip() == f"You put the {object} in/on the {receptacle}.":
                self.holding = None
            return observation

    return Agent
