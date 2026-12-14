"""Same-task, same-seed measurements for workflow and callback search."""

from collections.abc import Iterator

from rsi_efficiency.core import Observation
from rsi_efficiency.measurement import Measurement


def paired(left: Measurement, right: Measurement) -> Iterator[tuple[Observation, Observation]]:
    for a, b in zip(left.observations, right.observations, strict=True):
        if (a.trial.task_id, a.trial.seed) != (b.trial.task_id, b.trial.seed):
            raise ValueError("Different tasks or execution seeds in paired evidence")
        yield a, b


def arm(row: Observation) -> dict:
    t = row.trial
    calls = t.metrics.get("calls")
    count = t.metrics.get("model_calls", len(calls) if calls is not None else None)
    result = {
        "quality": t.quality,
        "total_tokens": t.total_tokens,
        "calls": count,
    }
    if (
        calls is not None
        and len(calls) == count
        and all(isinstance(c.get("total_tokens"), int) for c in calls)
        and sum(c["total_tokens"] for c in calls) == t.total_tokens
    ):
        for key in ("prompt_tokens", "completion_tokens"):
            if all(type(c.get(key)) is int for c in calls):
                result[key] = sum(c[key] for c in calls)
    return result


def public_events(domain, observation):
    if domain != "TAU":
        return observation.trace
    events = []
    for event in observation.trace:
        kind = event["event"]
        if kind == "strategy_injection" or kind == "model" and event["stage"] == "agent_response":
            events.append(event)
        elif kind.startswith(("hmm/", "sar/")):
            # Runtime events carry native TAU identifiers with private scenario names.
            events.append(
                {
                    k: event[k]
                    for k in ("event", "stage", "author", "module", "utf8_bytes", "reason", "name")
                    if k in event
                }
            )
    return tuple(events)


def call_usage(observation):
    return [
        {
            k: c[k]
            for k in ("role", "stage", "prompt_tokens", "completion_tokens", "total_tokens", "finish_reason")
            if k in c
        }
        for c in observation.trial.metrics.get("calls", ())
    ]
