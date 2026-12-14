from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import httpx
from dotenv import dotenv_values

from rsi_efficiency.protocol import Protocol

TASK_SLOTS = ("0", "2", "3", "4", "5", "6")
REFLECTION_SLOTS = ("OPT", "OPT_spare")
SLOTS = TASK_SLOTS + REFLECTION_SLOTS
PoolName = Literal["task", "reflection"]
UsageMode = Literal["cumulative", "delta"]
TokenLimitField = Literal["max_tokens", "max_completion_tokens"]


def parse_slots(value: str, pool: PoolName) -> tuple[str, ...]:
    allowed = TASK_SLOTS if pool == "task" else REFLECTION_SLOTS
    slots = tuple(part.strip() for part in value.split(","))
    if not set(slots) <= set(allowed) or len(set(slots)) != len(slots):
        raise ValueError(f"Select distinct {pool} slots from {', '.join(allowed)}")
    return slots


@dataclass(frozen=True)
class Endpoint:
    slot: str
    url: str = field(repr=False)
    key: str = field(repr=False)
    model: str
    capacity: int
    usage_mode: UsageMode = "cumulative"
    continuous_usage: bool = True
    enable_thinking: bool = False
    token_limit_field: TokenLimitField = "max_tokens"
    default_temperature_only: bool = False

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.url, self.key, self.model.casefold()


@dataclass(frozen=True)
class ApiSettings:
    tasks: tuple[Endpoint, ...]
    reflections: tuple[Endpoint, ...]
    timeout: float
    standby: tuple[Endpoint, ...] = ()
    reflection_windows: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        env_file: Path,
        protocol: Protocol,
        *,
        needs_improver: bool,
        task_slots: str | None = None,
        reflection_slots: str | None = None,
    ) -> ApiSettings:
        if not env_file.is_file():
            raise FileNotFoundError(f"API environment file is missing: {env_file}")
        values = dotenv_values(env_file, interpolate=False)

        def has_credentials(slot: str) -> bool:
            return all(values.get(f"{name}_{slot}") for name in ("BASE_URL", "API_KEY", "MODEL"))

        task_choice = task_slots if task_slots is not None else values.get("TASK_SLOTS")
        selected_tasks = (
            parse_slots(task_choice, "task")
            if task_choice is not None
            else tuple(slot for slot in TASK_SLOTS if has_credentials(slot))
        )
        if not selected_tasks:
            raise ValueError("Configure and select at least one TASK slot")
        reflection_choice = reflection_slots
        if reflection_choice is None:
            reflection_choice = values.get("REFLECTION_SLOTS") or values.get("IMPROVER_SLOT")
        selected_reflection = ()
        if needs_improver or reflection_slots is not None:
            selected_reflection = (
                parse_slots(reflection_choice, "reflection")
                if reflection_choice is not None
                else tuple(slot for slot in REFLECTION_SLOTS if has_credentials(slot))
            )
            if not selected_reflection:
                raise ValueError("Configure and select at least one Reflection slot for search")

        def endpoint(slot: str) -> Endpoint:
            url, key, model = (values.get(f"{name}_{slot}") for name in ("BASE_URL", "API_KEY", "MODEL"))
            if not url or not key or not model:
                raise ValueError(
                    f"Set BASE_URL_{slot}, API_KEY_{slot} and MODEL_{slot} in the environment file"
                )
            try:
                parsed = httpx.URL(url)
            except httpx.InvalidURL as error:
                raise ValueError(f"Invalid chat endpoint URL in BASE_URL_{slot}") from error
            if (
                parsed.scheme not in {"https", "http"}
                or not parsed.host
                or parsed.query
                or parsed.fragment
                or parsed.userinfo
            ):
                raise ValueError(f"Invalid chat endpoint URL in BASE_URL_{slot}")
            reflection = slot in REFLECTION_SLOTS
            canonical_model = protocol.improver_model if reflection else protocol.task_model
            if model.casefold() != canonical_model.casefold():
                raise ValueError(f"MODEL_{slot} must serve {canonical_model}")
            capacity = int(values.get(f"MAX_CONCURRENCY_{slot}") or values.get("MAX_CONCURRENCY") or 4)
            if capacity < 1:
                raise ValueError(f"MAX_CONCURRENCY_{slot} must be positive")
            mode = values.get(f"TASK_USAGE_MODE_{slot}") or "cumulative"
            if mode not in {"cumulative", "delta"}:
                raise ValueError(f"TASK_USAGE_MODE_{slot} must be cumulative or delta")
            continuous = values.get(f"TASK_CONTINUOUS_USAGE_{slot}") or "true"
            if continuous.lower() not in {"true", "false"}:
                raise ValueError(f"TASK_CONTINUOUS_USAGE_{slot} must be true or false")
            openai_reflection = reflection and parsed.host == "api.openai.com"
            token_field = "max_completion_tokens" if openai_reflection else "max_tokens"
            if reflection:
                token_field = values.get(f"REFLECTION_TOKEN_LIMIT_FIELD_{slot}") or token_field
                if token_field not in {"max_tokens", "max_completion_tokens"}:
                    raise ValueError(f"Invalid REFLECTION_TOKEN_LIMIT_FIELD_{slot}")
            base = url.rstrip("/")
            target = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
            return Endpoint(
                slot,
                target,
                key,
                model,
                capacity,
                mode,
                not reflection and continuous.lower() == "true",
                slot in protocol.task_thinking_slots,
                token_field,
                openai_reflection,
            )

        timeout = float(values.get("REQUEST_TIMEOUT_SECONDS") or 480)
        if not 0 < timeout < float("inf"):
            raise ValueError("REQUEST_TIMEOUT_SECONDS must be finite and positive")
        selected = set(selected_tasks + selected_reflection)
        endpoints = {slot: endpoint(slot) for slot in selected}
        standby = []
        for slot in SLOTS:
            if slot in selected or not has_credentials(slot):
                continue
            canonical = protocol.task_model if slot in TASK_SLOTS else protocol.improver_model
            if values[f"MODEL_{slot}"].casefold() == canonical.casefold():
                standby.append(endpoint(slot))
        windows = {slot: int(values[f"REFLECTION_CONTEXT_WINDOW_{slot}"]) for slot in REFLECTION_SLOTS
                   if values.get(f"REFLECTION_CONTEXT_WINDOW_{slot}")}
        if any(limit <= 0 for limit in windows.values()):
            raise ValueError("Reflection endpoint context windows must be positive")
        return cls(
            tuple(endpoints[slot] for slot in selected_tasks),
            tuple(endpoints[slot] for slot in selected_reflection),
            timeout,
            tuple(standby),
            windows,
        )
