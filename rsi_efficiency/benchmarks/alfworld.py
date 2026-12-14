from __future__ import annotations

from rsi_efficiency.benchmarks.alf_planner import load_library
from rsi_efficiency.catalog import TaskRecord
from rsi_efficiency.common import ROOT
from rsi_efficiency.core import Evaluation


class ALFWorld:
    def __init__(self, record: TaskRecord):
        import fast_downward
        import textworld
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

        fast_downward.load_lib = load_library
        self.game = (ROOT / record.source).with_name("game.tw-pddl")
        self.env = textworld.start(
            str(self.game),
            request_infos=textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"]),
            wrappers=[AlfredDemangler(shuffle=False), AlfredInfos],
        )
        self.state = self.env.reset()

    def evaluate(self) -> Evaluation:
        won = bool(self.state.get("won", False))
        return Evaluation(float(won), {"success": won}, "ALFWorld TextWorld won")

    def close(self) -> None:
        self.env.close()
