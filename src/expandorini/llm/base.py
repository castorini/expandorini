"""Backbone-agnostic LLM contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Usage:
        data = data or {}
        input_tokens = int(data.get("input_tokens", 0))
        output_tokens = int(data.get("output_tokens", 0))
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=int(data.get("total_tokens", input_tokens + output_tokens)),
            cost_usd=float(data.get("cost_usd", 0.0)),
        )


@dataclass(frozen=True)
class ChatResult:
    text: str
    usage: Usage
    latency_seconds: float
    cached: bool = False


class LLMError(RuntimeError):
    ...


@runtime_checkable
class LLMClient(Protocol):
    model: str

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        bust_cache: bool = False,
    ) -> ChatResult: ...

    def complete_n(
        self,
        messages: list[dict[str, str]],
        n: int,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
    ) -> list[ChatResult]: ...


def fold_messages(messages: list[dict[str, str]]) -> tuple[str, str]:
    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    turns = [m for m in messages if m.get("role") != "system"]
    system_prompt = "\n\n".join(part for part in system_parts if part)
    if len(turns) == 1 and turns[0].get("role") == "user":
        return system_prompt, turns[0]["content"]
    labels = {"user": "User", "assistant": "Assistant"}
    blocks = [f"{labels.get(m.get('role', 'user'), 'User')}: {m['content']}" for m in turns]
    return system_prompt, "\n\n".join(blocks)
