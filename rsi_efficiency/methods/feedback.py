from __future__ import annotations

import json

from rsi_efficiency.core import Observation


def excerpt(observation: Observation, *, events: int = 6, chars: int = 2400) -> dict:
    trial = observation.trial
    trace = observation.trace[:1] + observation.trace[-events:]
    return {
        "quality": trial.quality,
        "total_tokens": trial.total_tokens,
        "events": [json.dumps(event, ensure_ascii=False)[:chars] for event in trace],
    }
