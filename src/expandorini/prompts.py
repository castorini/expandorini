"""Prompt bank aggregating each method's own ``prompts.yaml``."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

_ROLE_ORDER = ("system", "user", "assistant")
_PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")

Messages = list[dict[str, str]]


def placeholder_fields(template_text: str) -> list[str]:
    return sorted(set(_PLACEHOLDER.findall(template_text)))


def substitute(template_text: str, vars: dict[str, Any]) -> str:
    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in vars:
            raise KeyError(name)
        return str(vars[name])

    return _PLACEHOLDER.sub(repl, template_text)


@dataclass(frozen=True)
class PromptSpec:
    id: str
    method: str
    version: int
    template: dict[str, str]
    meta: dict[str, Any] = field(default_factory=dict)


class PromptBank:
    def __init__(self, *, packages: Iterable[str] = (), paths: Iterable[Path | str] = ()):
        self._specs: dict[str, PromptSpec] = {}
        for package in packages:
            resource = files(package).joinpath("prompts.yaml")
            if resource.is_file():
                self._load(resource.read_text(encoding="utf-8"), origin=package)
        for path in paths:
            self._load(Path(path).read_text(encoding="utf-8"), origin=str(path))

    def _load(self, text: str, *, origin: str) -> None:
        entries = yaml.safe_load(text) or []
        if not isinstance(entries, list):
            raise ValueError(f"{origin}: prompts.yaml must contain a list of prompt entries")
        for entry in entries:
            spec = PromptSpec(
                id=str(entry["id"]),
                method=str(entry.get("method", "")),
                version=int(entry.get("version", 1)),
                template=_normalize_template(entry, origin=origin),
                meta=dict(entry.get("meta", {})),
            )
            if spec.id in self._specs:
                raise ValueError(f"{origin}: duplicate prompt id {spec.id!r}")
            self._specs[spec.id] = spec

    def list(self) -> list[str]:
        return sorted(self._specs)

    def get(self, prompt_id: str) -> PromptSpec:
        try:
            return self._specs[prompt_id]
        except KeyError:
            raise KeyError(f"unknown prompt id {prompt_id!r}; known: {', '.join(self.list())}") from None

    def render(self, prompt_id: str, **vars: Any) -> Messages:
        spec = self.get(prompt_id)
        messages: Messages = []
        for key in ordered_template_keys(spec.template):
            role = key.split(".", 1)[1] if "." in key else key
            template = spec.template[key]
            try:
                content = substitute(template, vars)
            except KeyError as exc:
                raise KeyError(f"prompt {prompt_id!r} ({key}) needs placeholder {exc}") from None
            messages.append({"role": role, "content": content})
        return messages


def ordered_template_keys(template: dict[str, str]) -> list[str]:
    if any("." in key for key in template):
        return sorted(template, key=lambda key: int(key.split(".", 1)[0]))
    return [role for role in _ROLE_ORDER if role in template]


def _normalize_template(entry: dict[str, Any], *, origin: str) -> dict[str, str]:
    if "messages" in entry:
        return {f"{i}.{m['role']}": str(m["content"]) for i, m in enumerate(list(entry["messages"]))}
    if "template" in entry:
        return {role: str(text) for role, text in dict(entry["template"]).items()}
    raise ValueError(f"{origin}: prompt entry {entry.get('id')!r} needs a 'template' or 'messages' block")
