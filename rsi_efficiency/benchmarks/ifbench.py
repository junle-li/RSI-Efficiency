from __future__ import annotations

import evaluation_lib

from rsi_efficiency.benchmarks.base import BaseBenchmark, Task
from rsi_efficiency.core import Evaluation


class IFBench(BaseBenchmark):
    def evaluate(self, task: Task, answer: str) -> Evaluation:
        payload = task.private["payload"]
        aliases = {"custom:keywords_specific_position": "words:keywords_specific_position"}
        example = evaluation_lib.InputExample(
            key=task.task_id,
            instruction_id_list=[aliases.get(key, key) for key in payload["instruction_id_list"]],
            prompt=task.prompt,
            kwargs=[dict(item) for item in payload["kwargs"]],
        )
        result = evaluation_lib.test_instruction_following_strict(example, {task.prompt: answer})
        return Evaluation(
            float(result.follow_all_instructions),
            {"strict_all": result.follow_all_instructions, "instructions": result.follow_instruction_list},
            "IFBench.test_instruction_following_strict",
        )
