from __future__ import annotations

from dataclasses import dataclass

from rsi_efficiency.catalog import TaskRecord


@dataclass
class Task:
    task_id: str
    prompt: str
    private: dict


class BaseBenchmark:
    def load(self, record: TaskRecord, payload: dict) -> Task:
        prompt = payload.get("question", payload.get("prompt", ""))
        return Task(record.task_id, prompt, {"payload": payload})
