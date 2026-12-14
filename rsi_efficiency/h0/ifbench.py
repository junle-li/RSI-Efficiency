"""Original IFBench prompt generation and strict instruction checker."""

from __future__ import annotations

import sys
from dataclasses import asdict

from rsi_efficiency.common import ROOT


def execute(record, payload, context):
    sys.path.insert(0, str(ROOT / "external/benchmarks/ifbench"))
    from generate_responses import generate_response

    class Response:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    class Transport:
        def post(self, url, *, json, headers, timeout):
            parameters = {key: value for key, value in json.items() if key not in ("model", "messages")}
            return Response(context.complete(json["messages"], stage="generation", **parameters)["data"])

    answer = generate_response(
        Transport(),
        "local",
        context.model,
        payload["prompt"],
        context.config.temperature,
        context.config.decode_tokens,
        None,
        context.seed,
    )
    # The upstream grader initializes NLTK resources on import. Load it only
    # after a successful generation, so failed calls never trigger downloads.
    from rsi_efficiency.benchmarks.ifbench import IFBench

    benchmark = IFBench()
    task = benchmark.load(record, payload)
    return {"answer": answer or "", "evaluation": asdict(benchmark.evaluate(task, answer or ""))}
