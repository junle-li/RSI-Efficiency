"""Isolated native benchmark episode. The parent is the only API client."""

from __future__ import annotations

import importlib
import json
import os
import random
import sys
from contextlib import ExitStack
from pathlib import Path

from rsi_efficiency.catalog import TaskRecord
from rsi_efficiency.grading import GradingIssue
from rsi_efficiency.h0.context import EpisodeContext
from rsi_efficiency.methods.aflow.views import CandidateError
from rsi_efficiency.methods.candidate import Candidate
from rsi_efficiency.methods.rrsi.modules import InvalidMechanism
from rsi_efficiency.protocol import BenchmarkConfig


def main() -> None:
    # Native libraries may print through stdout independently of Python.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as outbound:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def send(row: dict) -> None:
            outbound.write(json.dumps(row, ensure_ascii=True, allow_nan=False, default=str) + "\n")
            outbound.flush()

        def complete(role: str, messages: list[dict], parameters: dict, stage: str) -> dict:
            send(
                {
                    "type": "completion",
                    "role": role,
                    "messages": messages,
                    "parameters": parameters,
                    "stage": stage,
                }
            )
            return json.loads(sys.stdin.readline())

        def archive_event(event: dict, decisions: list[dict] | None) -> None:
            # Hand off each completed event before continuing, including when a later turn times out.
            row = {"type": "trace_event", "event": event}
            if decisions is not None:
                row["aflow_decisions"] = decisions
            send(row)
            json.loads(sys.stdin.readline())

        def grading_ready(trajectory: dict) -> None:
            send({"type": "grading_ready", "trajectory": trajectory})
            json.loads(sys.stdin.readline())

        request = json.loads(sys.stdin.readline())
        record = TaskRecord.parse(request["record"])
        candidate = Candidate(**request["candidate"])
        config = BenchmarkConfig(**request["config"])
        random.seed(request["seed"])
        with ExitStack() as scope:
            try:
                context = EpisodeContext(
                    record,
                    config,
                    candidate,
                    Path.cwd(),
                    request["seed"],
                    request["model"],
                    request["episode"],
                    request["capture"],
                    complete,
                    scope,
                    grading_ready=grading_ready,
                    archive_event=archive_event if request["capture"] else None,
                )
                execute = importlib.import_module(f"rsi_efficiency.h0.{config.harness}").execute
                if "recorded" in request:
                    result = execute(record, request["payload"], context, recorded=request["recorded"])
                else:
                    result = execute(record, request["payload"], context)
            except GradingIssue as error:
                send({"type": error.status, "error": str(error)})
            except (CandidateError, InvalidMechanism) as error:
                send({"type": "invalid_candidate", "error": str(error)})
            except Exception:
                # Closing the protocol pipe can let the parent reap this process
                # before Python's outer exception hook writes the native traceback.
                import traceback

                traceback.print_exc(file=sys.stderr)
                raise
            else:
                if context.workflow is not None:
                    result["evaluation"]["metrics"]["aflow_decisions"] = [step.record() for step in context.workflow.decisions]
                if context.hmm is not None:
                    result["evaluation"]["metrics"]["harnessmm"] = context.hmm.counts
                send(
                    {
                        "type": "result",
                        "evaluation": result["evaluation"],
                        "answer": result["answer"],
                        "trace": [],
                    }
                )


if __name__ == "__main__":
    main()
