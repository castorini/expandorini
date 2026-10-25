"""Typed configuration for expandorini."""

from __future__ import annotations

import dataclasses
import os
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Union, get_args, get_origin, get_type_hints

import yaml

DEFAULT_BACKBONE = "pi"
DEFAULT_MODEL = "openai-codex/gpt-5.5"
DEFAULT_THINKING = "minimal"
DEFAULT_TIMEOUT_SECONDS = 900.0
DEFAULT_SEED = 13
DEFAULT_RETRIES = 2
DEFAULT_CONCURRENCY = 8

DEFAULT_CACHE_DIR = Path(".cache/expandorini")
CACHE_DIR_ENV = "EXPANDORINI_CACHE_DIR"


def default_cache_dir() -> Path:
    override = os.environ.get(CACHE_DIR_ENV)
    return Path(override) if override else DEFAULT_CACHE_DIR


def model_name(model: str) -> str:
    return model.split("/", 1)[1] if "/" in model else model


def is_gpt5_model(model: str) -> bool:
    return model_name(model).lower().startswith("gpt-5")


def _unwrap_optional(hint: Any) -> Any:
    if get_origin(hint) in (Union, types.UnionType):
        non_none = [arg for arg in get_args(hint) if arg is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return hint


def _coerce(hint: Any, value: Any) -> Any:
    if value is None:
        return None
    base = _unwrap_optional(hint)
    if isinstance(base, type) and issubclass(base, BaseConfig):
        if isinstance(value, base):
            return value
        return base.from_mapping(value)
    if base is Path:
        return value if isinstance(value, Path) else Path(value)
    if base is float:
        return float(value)
    if base is int and not isinstance(value, bool):
        return int(value)
    if base is bool and isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return value


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class BaseConfig:
    _required: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]):
        hints = get_type_hints(cls)
        field_names = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]  # subclasses are dataclasses
        kwargs = {key: _coerce(hints[key], value) for key, value in data.items() if key in field_names}
        return cls(**kwargs)

    @classmethod
    def from_layers(cls, *layers: Mapping[str, Any] | None):
        merged: dict[str, Any] = {}
        for layer in layers:
            if layer:
                merged = deep_merge(merged, layer)
        return cls.from_mapping(merged)

    def validate(self) -> None:
        missing = [name for name in self._required if getattr(self, name) is None]
        if missing:
            flags = ", ".join(f"--{name.replace('_', '-')}" for name in missing)
            raise SystemExit(f"missing required configuration: {flags} (set via flag or config file)")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            value = getattr(self, f.name)
            if isinstance(value, BaseConfig):
                value = value.to_dict()
            elif isinstance(value, Path):
                value = str(value)
            out[f.name] = value
        return out


@dataclass
class LLMConfig(BaseConfig):
    backbone: str = DEFAULT_BACKBONE
    model: str = DEFAULT_MODEL
    thinking: str = DEFAULT_THINKING
    temperature: float | None = None
    seed: int | None = None
    max_tokens: int | None = None
    base_url: str | None = None
    api_key: str | None = None
    agent_binary: str = "pi"
    agent_state_dir: Path | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    retries: int = DEFAULT_RETRIES
    cache_dir: Path | None = None
    max_workers: int = 1


@dataclass
class RetrievalConfig(BaseConfig):
    searcher: str = "castorini"
    index: str | None = None
    base_url: str | None = None
    k: int = 1000
    context_k: int = 10
    k1: float = 0.9
    b: float = 0.4
    rm3: bool = False
    rocchio: bool = False
    num_threads: int = 8
    collapse_segments: bool = False
    language: str | None = None
    cache_dir: Path | None = None
    encoder: str | None = None


@dataclass
class TranslationConfig(BaseConfig):
    target_lang: str | None = None
    source_lang: str = "en"
    provider: str = "llm"
    prompt_id: str = "translate.query.v1"
    temperature: float = 0.0
    max_tokens: int = 256
    llm: dict[str, Any] = field(default_factory=dict)


@dataclass
class MethodConfig(BaseConfig):
    name: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    seed: int = DEFAULT_SEED
    concurrency: int = DEFAULT_CONCURRENCY


def load_yaml(path: Path | str) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: config file must contain a top-level mapping")
    return data


def common_config() -> dict[str, Any]:
    from importlib.resources import files

    text = files("expandorini.config").joinpath("common.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise RuntimeError("packaged common.yaml must contain a mapping")
    return data


def method_layer(package: str) -> dict[str, Any]:
    from importlib.resources import files

    resource = files(package).joinpath("config.yaml")
    if not resource.is_file():
        return {}
    data = yaml.safe_load(resource.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise RuntimeError(f"{package}/config.yaml must contain a mapping")
    return data


def resolve_method_config(
    name: str,
    package: str,
    *,
    config_file: Path | str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> MethodConfig:
    user_layer = load_yaml(config_file) if config_file else {}
    cfg = MethodConfig.from_layers(
        common_config(),
        method_layer(package),
        user_layer,
        overrides,
        {"name": name},
    )
    return cfg


def load_env_file(path: Path | str = Path(".env")) -> None:
    path = Path(path)
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
