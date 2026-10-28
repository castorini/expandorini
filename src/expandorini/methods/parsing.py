"""Robust parsers for LLM output shared across methods."""

from __future__ import annotations

import json
import re
from typing import Any

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*(.+)$")
_QUOTED = re.compile(r'"([^"]+)"')


def clean_text(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def parse_keywords(text: str, *, max_keywords: int = 20) -> list[str]:
    items: list[str] = []
    lines = [line for line in text.splitlines() if line.strip()]
    bullet_lines = [m.group(1) for line in lines if (m := _BULLET.match(line))]
    if bullet_lines:
        candidates = bullet_lines
    elif len(lines) > 1 and not any("," in line for line in lines):
        candidates = lines
    else:
        candidates = re.split(r"[,;]", " ".join(lines))
    seen: set[str] = set()
    for candidate in candidates:
        keyword = clean_text(candidate).strip(" .;,")
        key = keyword.lower()
        if keyword and key not in seen:
            seen.add(key)
            items.append(keyword)
        if len(items) >= max_keywords:
            break
    return items


def strip_think(text: str) -> str:
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return text.strip()


def parse_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
                return value if isinstance(value, dict) else None
    return None


def extract_quoted_sentences(text: str) -> list[str]:
    quoted = [match.strip() for match in _QUOTED.findall(text)]
    if quoted:
        return quoted
    return [m.group(1).strip() for line in text.splitlines() if (m := _BULLET.match(line))]


def numbered_block(passages: list[str]) -> str:
    return "\n".join(f"{i}. {p.strip()}" for i, p in enumerate(passages, start=1))


def cap_passages(passages: list[str], max_chars: int) -> list[str]:
    if max_chars <= 0:
        return list(passages)
    return [p[:max_chars] for p in passages]
