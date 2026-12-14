import asyncio
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rsi_efficiency.api.dispatch import Dispatch
from rsi_efficiency.api.streaming import UsageTracker
from rsi_efficiency.api.types import Completion
from rsi_efficiency.common import read_json


def test_per_dispatch_clock_limits_snapshots_and_replacements(tmp_path, monkeypatch):
    snapshots = defaultdict(list)
    replacements = defaultdict(list)
    snapshot, replace = UsageTracker.snapshot, os.replace

    def count_snapshot(self, **kwargs):
        result = snapshot(self, **kwargs)
        snapshots[id(self)].append(result.known_total)
        return result

    def count_replace(src, dst):
        replace(src, dst)
        record = read_json(dst)
        replacements[Path(dst).stem].append((record["state"], record["call"]["usage"]["counts"].get("total_tokens")))

    monkeypatch.setattr(UsageTracker, "snapshot", count_snapshot)
    monkeypatch.setattr(os, "replace", count_replace)

    async def exercise(writers):
        loop = asyncio.get_running_loop()
        now = 100.0
        monkeypatch.setattr(loop, "time", lambda: now)
        first, second, short = [Dispatch(tmp_path / f"{key}.json", 1, "task", "answer", "cumulative", writers)
                                for key in ("first", "second", "short")]

        async def settle_writes():
            # Let due TimerHandles run, wait for their actual replacements and deliver completion callbacks.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            for dispatch in (first, second, short):
                if dispatch._pending is not None:
                    await dispatch._pending
            await asyncio.sleep(0)

        def frames(dispatch, last):
            for total in range(1, last + 1):
                dispatch.meter.observe({"total_tokens": total})

        def completion(dispatch):
            usage = dispatch.meter.snapshot(finished=True, allow_incremental=True)
            data = {"choices": [{"finish_reason": "stop"}], "usage": usage.counts}
            return Completion(data, usage.known_total, 1, "0", usage)

        await first.start()
        first.meter.observe({"total_tokens": 0})
        first.meter.observe({})
        assert snapshots[id(first.meter)] == [None]
        frames(first, 200)
        assert snapshots[id(first.meter)] == [None, 1]
        await settle_writes()
        now = 104
        await second.start()
        frames(second, 300)
        await settle_writes()
        now = 109.999
        await settle_writes()
        assert snapshots[id(first.meter)] == snapshots[id(second.meter)] == [None, 1]

        now = 110
        await settle_writes()  # The stream has paused since t=100.
        assert replacements["first"][-1] == ("dispatched", 200)
        assert len(replacements["second"]) == 2
        now = 114
        await settle_writes()
        assert replacements["second"][-1] == ("dispatched", 300)
        now = 150
        first.meter.observe({"total_tokens": 200}, final=True)
        await settle_writes()
        assert len(snapshots[id(first.meter)]) == len(replacements["first"]) == 3
        assert len(snapshots[id(second.meter)]) == len(replacements["second"]) == 3
        second.meter.observe({"total_tokens": 299}, final=True)
        await settle_writes()
        assert replacements["second"][-1] == ("dispatched", 299)

        await short.start()
        frames(short, 500)
        now += 3
        await short.finish(completion(short), None)
        for dispatch in (first, second):
            await dispatch.finish(completion(dispatch), None)
        now += 20
        await settle_writes()
        for name, dispatch, total in (("first", first, 200), ("second", second, 300), ("short", short, 500)):
            expected = [("dispatched", None), ("dispatched", 1)]
            if dispatch is not short:
                expected.append(("dispatched", total))
            if dispatch is second:
                expected.append(("dispatched", 299))
            expected.append(("completed", 299 if dispatch is second else total))
            assert replacements[name] == expected
            assert snapshots[id(dispatch.meter)] == [tokens for _, tokens in expected]
            assert len(read_json(dispatch.path)["call"]["usage"]["increments"]) == total

    with ThreadPoolExecutor(2) as writers:
        asyncio.run(exercise(writers))
