"""Replay completed TASK calls from api.json through an isolated broker on the checkout filesystem.

Run with PYTHONPATH=. python tests/replay_broker_receipts.py path/to/api.json
Only usage frames and their recorded call duration are replayed. No provider credentials are used.
"""

import argparse
import asyncio
import json
import math
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic
from unittest.mock import patch
from uuid import uuid4

import httpx

from rsi_efficiency.api import ApiPool, ApiSettings, CellGate, Endpoint, control
from rsi_efficiency.api.broker import Broker
from rsi_efficiency.api.streaming import UsageTracker
from rsi_efficiency.api.types import TOKEN_FIELDS
from rsi_efficiency.common import ROOT, read_json
from rsi_efficiency.protocol import load_protocol


class RecordedUsage(httpx.AsyncByteStream):
    def __init__(self, call):
        self.call = call

    async def __aiter__(self):
        increments = self.call["usage"]["increments"]
        counts = dict.fromkeys(TOKEN_FIELDS, 0)
        started = monotonic()
        for index, delta in enumerate(increments):
            due = started + self.call["elapsed_seconds"] * index / len(increments)
            await asyncio.sleep(max(0, due - monotonic()))
            for name, amount in zip(TOKEN_FIELDS, delta, strict=True):
                counts[name] += amount
            row = {"choices": [{"index": 0, "delta": {"content": "x"}}], "usage": counts}
            yield f"data: {json.dumps(row)}\n\n".encode()
        await asyncio.sleep(max(0, started + self.call["elapsed_seconds"] - monotonic()))
        final = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": self.call["usage"]["counts"]}
        yield f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode()


def replay(calls, directory, concurrency):
    address = f"\0rsi-receipt-replay-{uuid4().hex}"
    ready = Future()
    protocol = load_protocol()
    endpoint = Endpoint("0", "https://replay.invalid/chat/completions", "offline", protocol.task_model, concurrency)
    settings = ApiSettings((endpoint,), (), 120)
    stop = Event()
    latencies = []

    def provider(request):
        index = int(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=RecordedUsage(calls[index]))

    async def serve():
        broker = Broker(transport=httpx.MockTransport(provider))
        task = asyncio.create_task(broker.serve(address))
        await broker.ready.wait()
        ready.set_result(None)
        await task

    def probe():
        while not stop.is_set():
            started = monotonic()
            control("status", address=address)
            latencies.append(monotonic() - started)
            stop.wait(0.1)

    def run_call(index):
        with pool.attempt(CellGate(), role="task") as attempt:
            attempt.receipt_directory = directory / str(index) / "dispatches"
            messages = [{"role": "user", "content": str(index)}]
            reply = attempt.complete("task", messages, {}, lambda: None)
            attempt.finish()
        expected = calls[index]["usage"]
        assert reply.usage.counts == expected["counts"] and reply.usage.increments == expected["increments"]

    with ThreadPoolExecutor(concurrency + 2) as threads:
        server = threads.submit(asyncio.run, serve())
        ready.result(10)
        pool = ApiPool(settings, protocol, name="receipt-replay", address=address)
        try:
            started = monotonic()
            polling = threads.submit(probe)
            try:
                list(threads.map(run_call, range(len(calls))))
            finally:
                elapsed = monotonic() - started
                stop.set()
                polling.result()
        finally:
            pool.close()
            control("shutdown", address=address)
            server.result()
    latencies.sort()
    return {"calls": len(calls), "concurrency": concurrency, "wall_seconds": round(elapsed, 3),
            "status_queries": len(latencies), "status_ms": {
                name: round(1000 * latencies[math.ceil(q * len(latencies)) - 1], 3)
                for name, q in (("p50", .5), ("p95", .95), ("max", 1))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="+", type=Path)
    parser.add_argument("--concurrency", type=int, default=28)
    args = parser.parse_args()
    calls = [c for p in args.receipts for c in read_json(p)["calls"] if c["status"] == "completed"]
    if args.concurrency < 1 or not calls:
        parser.error("Supply completed TASK calls and positive concurrency")
    snapshots = writes = 0
    lock = Lock()
    snapshot, replace = UsageTracker.snapshot, os.replace

    def count_snapshot(self, **kwargs):
        nonlocal snapshots
        snapshots += 1
        return snapshot(self, **kwargs)

    def count_replace(src, dst):
        nonlocal writes
        replace(src, dst)
        if Path(dst).parent.name == "dispatches":
            with lock:
                writes += 1

    scratch = ROOT / ".tmp"
    scratch.mkdir(exist_ok=True)
    with (TemporaryDirectory(dir=scratch) as folder, patch.object(UsageTracker, "snapshot", count_snapshot),
          patch.object(os, "replace", count_replace)):
        result = replay(calls, Path(folder), args.concurrency)
    print(json.dumps({**result, "usage_increments": sum(len(c["usage"]["increments"]) for c in calls),
                      "snapshots": snapshots, "receipt_replacements": writes}))


if __name__ == "__main__":
    main()
