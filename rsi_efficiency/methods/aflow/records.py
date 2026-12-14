"""Execution evidence shared by the graph host and attribution, with one JSON boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class ExecutionFrame:
    state: dict
    native_messages: list[dict] | None
    parameters: dict | None
    event_count: int


@dataclass(slots=True)
class WorkflowStep:
    stage: str
    changed: bool
    request: str
    native_request: str
    reviews: int
    review_requests: list[str]
    lines: list[int]
    operators: list[str]
    signals: list[object]
    context: dict | None = None
    hop_bound: int | None = None
    forced_final: bool = False
    continuation_depth: int | None = None
    frame: ExecutionFrame | None = None
    input_history: str | None = None

    def record(self) -> dict:
        return asdict(self)

    @classmethod
    def parse(cls, value: dict) -> WorkflowStep:
        row = dict(value)
        frame = row.pop("frame", None)
        if frame is not None:
            if (
                not isinstance(frame, dict) or not isinstance(frame["state"], dict)
                or type(frame["event_count"]) is not int or frame["event_count"] < 0
                or frame["native_messages"] is not None and not isinstance(frame["native_messages"], list)
                or frame["parameters"] is not None and not isinstance(frame["parameters"], dict)
            ):
                raise ValueError("Invalid AFlow execution frame")
            frame = ExecutionFrame(**frame)
        step = cls(**row, frame=frame)
        if (
            step.stage not in {"generation", "reasoning", "final"}
            or type(step.changed) is not bool or type(step.forced_final) is not bool
            or not isinstance(step.request, str) or not isinstance(step.native_request, str)
            or type(step.reviews) is not int or not 0 <= step.reviews <= 2
            or not isinstance(step.review_requests, list)
            or any(not isinstance(r, str) for r in step.review_requests)
            or not isinstance(step.lines, list) or any(type(n) is not int for n in step.lines)
            or not isinstance(step.operators, list) or any(not isinstance(n, str) for n in step.operators)
            or not isinstance(step.signals, list)
            or step.input_history is not None and not isinstance(step.input_history, str)
            or step.continuation_depth is not None and type(step.continuation_depth) is not int
        ):
            raise ValueError("Invalid AFlow execution step")
        return step


def public_history(events: list[dict] | tuple[dict, ...]) -> list[dict]:
    # Include every graph-visible field: even paid token counts or event counters
    # can be read by a branch, so dropping them would assert a false common state.
    return list(events)
