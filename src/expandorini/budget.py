"""Budget accounting: tokens, FLOPs, latency, dollars."""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

from expandorini.config import model_name
from expandorini.jsonl import read_jsonl


def _load_model_registry(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    if path is not None:
        text = Path(path).read_text(encoding="utf-8")
    else:
        text = files("expandorini.config").joinpath("models.yaml").read_text(encoding="utf-8")
    payload = yaml.safe_load(text) or {}
    return {str(k).lower(): dict(v or {}) for k, v in (payload.get("models") or {}).items()}


def model_params(model: str, *, registry_path: Path | str | None = None) -> float | None:
    bare = model_name(model).lower()
    for pattern, entry in _load_model_registry(registry_path).items():
        if fnmatch.fnmatch(bare, pattern):
            params = entry.get("params")
            return float(params) if params is not None else None
    return None


def flops_estimate(input_tokens: int, output_tokens: int, n_params: float) -> float:
    return 2.0 * n_params * (input_tokens + output_tokens)


@dataclass
class BudgetReport:
    rows: int = 0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0
    by_model: dict[str, dict[str, float]] = field(default_factory=dict)

    def flops(self, *, n_params: float | None = None, model: str | None = None) -> float | None:
        params = n_params if n_params is not None else (model_params(model) if model else None)
        if params is None:
            return None
        return flops_estimate(self.input_tokens, self.output_tokens, params)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "latency_seconds": round(self.latency_seconds, 3),
            "by_model": self.by_model,
        }


def report(paths: list[Path | str]) -> BudgetReport:
    out = BudgetReport()
    for path in paths:
        for row in read_jsonl(path):
            usage = row.get("usage")
            if not isinstance(usage, dict):
                continue
            input_tokens = int(usage.get("input_tokens", 0))
            output_tokens = int(usage.get("output_tokens", 0))
            out.rows += 1
            out.calls += int(row.get("n_llm_calls", 1))
            out.input_tokens += input_tokens
            out.output_tokens += output_tokens
            out.total_tokens += int(usage.get("total_tokens", input_tokens + output_tokens))
            out.cost_usd += float(usage.get("cost_usd", 0.0))
            out.latency_seconds += float(row.get("latency_seconds", 0.0))
            model = str(row.get("model", "")) or "(unknown)"
            per = out.by_model.setdefault(model, {"rows": 0, "input_tokens": 0, "output_tokens": 0, "flops": 0.0})
            per["rows"] += 1
            per["input_tokens"] += input_tokens
            per["output_tokens"] += output_tokens
            params = model_params(model) if model != "(unknown)" else None
            if params is not None:
                per["flops"] += flops_estimate(input_tokens, output_tokens, params)
    return out
