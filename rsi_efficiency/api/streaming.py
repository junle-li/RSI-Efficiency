"""Reassemble chat completions and settle provider-reported usage."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from time import monotonic

import httpx

from rsi_efficiency.api.settings import Endpoint, UsageMode
from rsi_efficiency.api.types import TOKEN_FIELDS, ApiFailure, Completion, Failure, FailureKind, Usage
from rsi_efficiency.protocol import Role

_LINE_END = re.compile(rb"\r\n?|\n")


class StreamError(ValueError):
    pass


class ProviderError(ValueError):
    def __init__(self, code: str | int):
        self.code = code
        super().__init__(str(code))


def _counts(value: dict) -> dict[str, int]:
    counts = {name: value[name] for name in TOKEN_FIELDS if name in value and value[name] is not None}
    if any(type(count) is not int or count < 0 for count in counts.values()):
        raise StreamError("invalid_usage")
    return counts


def _with_total(counts: dict[str, int]) -> dict[str, int]:
    if "total_tokens" not in counts and {"prompt_tokens", "completion_tokens"} <= counts.keys():
        return {**counts, "total_tokens": counts["prompt_tokens"] + counts["completion_tokens"]}
    return counts


@dataclass
class UsageTracker:
    mode: UsageMode
    counts: dict[str, int] = field(default_factory=dict)
    increments: list[tuple[int, int, int]] = field(default_factory=list)
    final: dict[str, int] | None = None
    final_fields: dict = field(default_factory=dict)
    on_usage: Callable[[], None] | None = None

    def observe(self, value: dict, *, final: bool = False, delta: bool = False) -> None:
        counts = _counts(value)
        increments = {}
        for name in TOKEN_FIELDS[:2]:
            old = self.counts.get(name, 0)
            new = counts.get(name)
            if new is not None:
                amount = new if delta else max(0, new - old)
                self.counts[name] = old + amount
                increments[name] = amount

        old_total = self.counts.get("total_tokens", 0)
        reported = counts.get("total_tokens")
        if reported is not None:
            new_total = old_total + reported if delta else reported
        elif delta and "total_tokens" in self.counts:
            new_total = old_total + sum(increments.values())
        elif {"prompt_tokens", "completion_tokens"} <= self.counts.keys():
            new_total = self.counts["prompt_tokens"] + self.counts["completion_tokens"]
        else:
            new_total = None
        if new_total is not None:
            self.counts["total_tokens"] = max(old_total, new_total)
            increments["total_tokens"] = max(0, new_total - old_total)
        changed = any(increments.values())
        if changed:
            self.increments.append(
                (
                    increments.get("prompt_tokens", 0),
                    increments.get("completion_tokens", 0),
                    increments.get("total_tokens", 0),
                )
            )
        final_counts = _with_total(counts)
        if final and "total_tokens" in final_counts:
            # A provider's final bill can correct an earlier estimate downwards.
            previous_counts = self.final if self.final is not None else self.counts
            changed = changed or (bool(self.increments) and final_counts != previous_counts)
            self.final = final_counts
            self.final_fields = value
        if changed and self.on_usage is not None:
            self.on_usage()

    def snapshot(self, *, finished: bool = False, allow_incremental: bool = False,
                 include_increments: bool = True) -> Usage:
        increments = self.increments.copy() if include_increments else []
        if finished and self.final is not None:
            return Usage("final", self.final, increments)
        # Explicit terminal usage remains auditable when the output itself was lost.
        counts = self.final if self.final is not None else _with_total(self.counts)
        settlement = (
            "incremental" if finished and allow_incremental and "total_tokens" in counts else "unsettled"
        )
        return Usage(settlement, counts.copy(), increments)


@dataclass
class Choice:
    message: dict = field(default_factory=lambda: {"role": "assistant"})
    calls: dict[int, dict] = field(default_factory=dict)
    finish_reason: str | None = None
    has_message: bool = False

    def consume(self, entry: dict) -> None:
        delta = entry.get("delta", {})
        if not isinstance(delta, dict):
            raise StreamError("invalid_delta")
        role = delta.get("role")
        if role is not None:
            if not isinstance(role, str):
                raise StreamError("invalid_delta")
            self.has_message = True
            self.message["role"] = role
        for name in ("content", "reasoning_content", "reasoning", "refusal"):
            value = delta.get(name)
            if value is not None:
                if not isinstance(value, str):
                    raise StreamError("invalid_delta")
                self.has_message = True
                self.message[name] = self.message.get(name, "") + value
        calls = delta.get("tool_calls")
        if calls is not None and not isinstance(calls, list):
            raise StreamError("invalid_tool_call")
        for call in calls or []:
            if not isinstance(call, dict) or type(call.get("index")) is not int:
                raise StreamError("invalid_tool_call")
            target = self.calls.setdefault(call["index"], {})
            _append_fragment(target, call, "id")
            kind = call.get("type")
            if kind is not None:
                if not isinstance(kind, str):
                    raise StreamError("invalid_tool_call")
                target["type"] = kind
            _append_function(target, call)
            self.has_message = True
        if delta.get("function_call") is not None:
            _append_function(self.message, delta, "function_call")
            self.has_message = True
        reason = entry.get("finish_reason")
        if reason is not None and not isinstance(reason, str):
            raise StreamError("invalid_finish_reason")
        if reason is not None:
            self.finish_reason = reason

    def row(self, index: int) -> dict:
        message = {"content": None, **self.message}
        if self.calls:
            message["tool_calls"] = [self.calls[i] for i in sorted(self.calls)]
        return {"index": index, "message": message, "finish_reason": self.finish_reason}


def _append_function(target: dict, delta: dict, key: str = "function") -> None:
    function = delta.get(key)
    if function is None:
        return
    if not isinstance(function, dict):
        raise StreamError("invalid_tool_call")
    current = target.setdefault(key, {})
    for name in ("name", "arguments"):
        _append_fragment(current, function, name)


def _append_fragment(target: dict, delta: dict, key: str) -> None:
    value = delta.get(key)
    if value is not None:
        if not isinstance(value, str):
            raise StreamError("invalid_tool_call")
        target[key] = target.get(key, "") + value


@dataclass
class ChatStream:
    meter: UsageTracker
    choices: dict[int, Choice] = field(default_factory=lambda: defaultdict(Choice))
    metadata: dict = field(default_factory=dict)
    done: bool = False

    def consume(self, data: dict) -> None:
        _raise_provider_error(data)
        choices = data.get("choices", [])
        if not isinstance(choices, list):
            raise StreamError("invalid_choices")
        for entry in choices:
            if not isinstance(entry, dict) or type(entry.get("index", 0)) is not int:
                raise StreamError("invalid_choice")
            self.choices[entry.get("index", 0)].consume(entry)
        for name in ("id", "created", "model", "system_fingerprint"):
            if name in data:
                self.metadata[name] = data[name]

        delta = _usage_field(data, "usage_delta")
        if delta is not None:
            self.meter.observe(delta, delta=True)
        usage = _usage_field(data, "usage")
        if usage is not None:
            # A usage-only frame after output, or cumulative usage on the
            # finishing choice, is the provider's final settlement.
            final = self.finished and (not choices or self.meter.mode == "cumulative")
            self.meter.observe(usage, final=final, delta=not final and self.meter.mode == "delta")

    @property
    def finished(self) -> bool:
        return bool(self.choices) and (
            self.done or all(choice.finish_reason is not None for choice in self.choices.values())
        )

    def result(self) -> dict | None:
        if not self.finished or not self.choices[min(self.choices)].has_message:
            return None
        return {
            **self.metadata,
            "object": "chat.completion",
            "choices": [choice.row(index) for index, choice in sorted(self.choices.items())],
        }


async def _lines(response: httpx.Response) -> AsyncIterator[bytes]:
    pending = b""
    async for chunk in response.aiter_bytes():
        data = pending + chunk
        offset = 0
        # A CR at the end of a packet can be the first half of CRLF.
        end = len(data) - data.endswith(b"\r")
        for newline in _LINE_END.finditer(data, 0, end):
            yield data[offset : newline.start()]
            offset = newline.end()
        pending = data[offset:]
    if pending:
        yield pending.removesuffix(b"\r")


async def _events(response: httpx.Response) -> AsyncIterator[bytes]:
    data: list[bytes] = []
    async for line in _lines(response):
        if not line:
            if data:
                yield b"\n".join(data)
                data.clear()
        elif line.startswith(b"data:"):
            data.append(line[5:].removeprefix(b" "))
    if data:
        yield b"\n".join(data)


def _object(raw: bytes | str) -> dict:
    try:
        data = json.loads(raw)
    except ValueError as error:
        raise StreamError("invalid_json") from error
    if not isinstance(data, dict):
        raise StreamError("invalid_completion")
    return data


def _usage_field(data: dict, name: str) -> dict | None:
    value = data.get(name)
    if value is not None and not isinstance(value, dict):
        raise StreamError("invalid_usage")
    return value


def _error_code(data: dict, default: str | int) -> str | int:
    error = data.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    return code if type(code) in (str, int) else default


def _raise_provider_error(data: dict) -> None:
    if data.get("error") is not None:
        raise ProviderError(_error_code(data, "provider_error"))


def _network_code(error: httpx.RequestError) -> str | int:
    cause = error.__cause__
    while cause is not None:
        if isinstance(cause, OSError) and cause.errno is not None:
            return cause.errno
        cause = cause.__cause__
    return type(error).__name__


def _http_kind(status: int) -> FailureKind:
    if status in {401, 403, 404, 408, 425, 429} or status >= 500:
        return "endpoint"
    return "request"


async def complete_http(
    client: httpx.AsyncClient,
    endpoint: Endpoint,
    role: Role,
    messages: list[dict],
    parameters: dict,
    effort: str | None,
    timeout: float,
    meter: UsageTracker,
    dispatch_id: str | None = None,
) -> Completion:
    options = {"include_usage": True}
    if role != "improver" and endpoint.continuous_usage:
        options["continuous_usage_stats"] = True
    body = {
        **parameters,
        "model": endpoint.model,
        "messages": messages,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": options,
    }
    if endpoint.enable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": True}
    if endpoint.token_limit_field == "max_completion_tokens" and "max_tokens" in body:
        body["max_completion_tokens"] = body.pop("max_tokens")

    started = monotonic()
    status = None
    stream = ChatStream(meter)
    result = None

    def failure(code: str | int, kind: FailureKind = "endpoint", *, unknown: bool = False) -> ApiFailure:
        return ApiFailure(Failure(endpoint.slot, role, status, code, kind, monotonic(), meter.snapshot(), unknown))

    try:
        async with client.stream(
            "POST",
            endpoint.url,
            json=body,
            headers={"Authorization": f"Bearer {endpoint.key}",
                     **({"X-Client-Request-Id": dispatch_id} if dispatch_id else {})},
            timeout=timeout,
        ) as response:
            status = response.status_code
            if not response.is_success:
                raw = await response.aread()
                try:
                    error_data = _object(raw)
                except StreamError:
                    error_data = {}
                raise failure(_error_code(error_data, status), _http_kind(status))
            if "text/event-stream" in response.headers.get("content-type", "").lower():
                async for event in _events(response):
                    if event.strip() == b"[DONE]":
                        stream.done = True
                        break
                    stream.consume(_object(event))
                result = stream.result()
            else:
                data = _object(await response.aread())
                _raise_provider_error(data)
                usage = _usage_field(data, "usage")
                if usage is not None:
                    meter.observe(usage, final=True)
                choices = data.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    if isinstance(choices[0].get("message"), dict):
                        result = data
    except httpx.RequestError as error:
        result = result if result is not None else stream.result()
        usage = meter.snapshot(finished=result is not None, allow_incremental=role != "improver")
        if usage.settlement == "unsettled":
            unsent = isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
            unknown = not unsent and not usage.counts and (status is None or 200 <= status < 300)
            raise failure(_network_code(error), unknown=unknown) from error
    except ProviderError as error:
        raise failure(error.code) from error
    except StreamError as error:
        raise failure(str(error)) from error

    if result is None:
        raise failure("incomplete_completion")
    usage = meter.snapshot(finished=True, allow_incremental=role != "improver")
    total = usage.known_total
    if total is None or usage.settlement == "unsettled":
        raise failure("missing_final_usage" if role == "improver" else "missing_usage")
    result["usage"] = {**meter.final_fields, **usage.counts}
    return Completion(result, total, monotonic() - started, endpoint.slot, usage)
