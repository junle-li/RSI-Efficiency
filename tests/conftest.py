from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from uuid import uuid4

import httpx
import pytest

from rsi_efficiency.api import ApiPool, control
from rsi_efficiency.api.broker import Broker
from rsi_efficiency.api.scheduler import RoutingLimits


class LocalBroker:
    def __init__(self, path: str, cleanup: ExitStack):
        self.path = path
        self.cleanup = cleanup

    def register(self, settings, protocol, *, name="test"):
        pool = ApiPool(settings, protocol, name=name, address=self.path)
        self.cleanup.callback(pool.close)
        return pool

    def control(self, action="status", **fields):
        return control(action, address=self.path, **fields)


@pytest.fixture
def api_broker():
    with ExitStack() as cleanup:

        def start(handler, *, limits=RoutingLimits()):
            path = f"\0rsi-api-test-{uuid4().hex}"
            ready = Future()

            async def serve():
                broker = Broker(transport=httpx.MockTransport(handler), limits=limits)
                serving = asyncio.create_task(broker.serve(path))
                listening = asyncio.create_task(broker.ready.wait())
                await asyncio.wait((serving, listening), return_when=asyncio.FIRST_COMPLETED)
                if serving.done():
                    ready.set_exception(serving.exception())
                else:
                    ready.set_result(None)
                await serving

            thread = cleanup.enter_context(ThreadPoolExecutor(max_workers=1))
            daemon = thread.submit(asyncio.run, serve())
            ready.result(timeout=5)

            def stop():
                control("shutdown", address=path)
                daemon.result(timeout=5)

            cleanup.callback(stop)
            return LocalBroker(path, cleanup)

        yield start


def write_episodes(work, observations):
    """Persist replay observations using the native batch layout for cross-round reuse."""
    from dataclasses import asdict

    from rsi_efficiency.common import atomic_json, digest

    for index, obs in enumerate(observations, 1):
        path = work / f"{index:04d}-{digest(obs.trial.task_id)[:10]}"
        atomic_json(path / "result.json", asdict(obs.trial))
        atomic_json(path / "public-trace.json", obs.trace)


@pytest.fixture
def router_inputs(monkeypatch, request):
    """Exercise routing on deterministic public inputs without downloading task databases."""
    from rsi_efficiency import catalog, episodes
    from rsi_efficiency.methods.harnessmm import feedback, routing, search, training

    def data(task):
        return {"instruction": "Find the most recent message in the inbox."}

    def public(task, _):
        return {
            "task_id": task.task_id, "unit_id": task.group_id,
            "public_prompt": f"Follow the public policy for {task.benchmark} {task.stratum}.",
        }

    for module in (catalog, episodes, training, feedback, search, request.module):
        if hasattr(module, "payload"):
            monkeypatch.setattr(module, "payload", data)
    for module in (routing, feedback):
        monkeypatch.setattr(module, "public_task", public)
