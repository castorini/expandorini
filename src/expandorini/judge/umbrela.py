"""UMBRELA relevance grading (Upadhyay et al., arXiv:2406.06519)."""

from __future__ import annotations

import re

from expandorini.judge.store import JudgeStore
from expandorini.llm.base import ChatResult, LLMClient
from expandorini.llm.cache import cache_key
from expandorini.methods.parsing import parse_json_object
from expandorini.prompts import PromptBank

GRADE_MIN, GRADE_MAX = 0, 3
MODES = ("listwise", "pointwise")

_NUMBERED_GRADE = re.compile(r"^\s*\[?(\d+)\]?\s*[:.=-]\s*(\d)\s*$", re.MULTILINE)
_LAST_GRADE = re.compile(r"\b([0-3])\b")


def mean_grade(grades: dict[str, int]) -> float:
    return sum(grades.values()) / len(grades) if grades else 0.0


def count_geq(grades: dict[str, int], threshold: int) -> int:
    return sum(1 for grade in grades.values() if grade >= threshold)


def _clamp(value: object) -> int:
    try:
        grade = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return GRADE_MIN
    return max(GRADE_MIN, min(GRADE_MAX, grade))


def parse_grades(text: str, n: int) -> list[int]:
    parsed = parse_json_object(text)
    if isinstance(parsed, dict) and parsed:
        return [_clamp(parsed.get(str(i), GRADE_MIN)) for i in range(1, n + 1)]
    pairs = {int(num): _clamp(grade) for num, grade in _NUMBERED_GRADE.findall(text)}
    if pairs:
        return [pairs.get(i, GRADE_MIN) for i in range(1, n + 1)]
    bare = re.findall(r"\b[0-3]\b", text)
    if len(bare) >= n:
        return [_clamp(g) for g in bare[:n]]
    return [GRADE_MIN] * n


def parse_grade_pointwise(text: str) -> int:
    for line in reversed([line.strip() for line in text.splitlines() if line.strip()]):
        match = _LAST_GRADE.search(line)
        if match:
            return _clamp(match.group(1))
    return GRADE_MIN


class UmbrelaJudge:
    def __init__(
        self,
        llm: LLMClient,
        prompts: PromptBank,
        *,
        store: JudgeStore | None = None,
        mode: str = "listwise",
        prompt_id: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        batch_size: int = 10,
        max_doc_chars: int = 2000,
        workers: int = 1,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown judge mode {mode!r}; expected one of {MODES}")
        self.llm = llm
        self.prompts = prompts
        self.store = store if store is not None else JudgeStore()
        self.mode = mode
        self.prompt_id = prompt_id or ("judge.umbrela.v1" if mode == "listwise" else "judge.umbrela.pointwise.v1")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.batch_size = int(batch_size)
        self.max_doc_chars = int(max_doc_chars)
        self.workers = max(1, int(workers))

    def _key(self, query: str, docid: str, snippet: str) -> str:
        return cache_key("umbrela", self.llm.model, self.mode, self.prompt_id, query, docid, snippet)

    def grade(self, query: str, docs: list[tuple[str, str]]) -> tuple[dict[str, int], list[ChatResult]]:
        grades: dict[str, int] = {}
        missing: list[tuple[str, str, str]] = []
        for docid, text in docs:
            snippet = (text or "")[: self.max_doc_chars]
            key = self._key(query, docid, snippet)
            cached = self.store.get(key)
            if cached is not None:
                grades[docid] = _clamp(cached.get("grade"))
            else:
                missing.append((docid, snippet, key))
        chat_results: list[ChatResult] = []
        if self.mode == "pointwise":
            def _grade_one(item: tuple[str, str, str]) -> tuple[str, int, ChatResult]:
                docid, snippet, key = item
                messages = self.prompts.render(self.prompt_id, query=query, passage=snippet)
                result = self.llm.complete(messages, temperature=self.temperature, max_tokens=self.max_tokens)
                grade = parse_grade_pointwise(result.text)
                self.store.put(key, {"grade": grade}, kind="umbrela")
                return docid, grade, result

            if self.workers > 1 and len(missing) > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=min(self.workers, len(missing))) as pool:
                    scored = list(pool.map(_grade_one, missing))
            else:
                scored = [_grade_one(item) for item in missing]
            for docid, grade, result in scored:
                grades[docid] = grade
                chat_results.append(result)
            return grades, chat_results
        for start in range(0, len(missing), self.batch_size):
            chunk = missing[start : start + self.batch_size]
            passages = "\n".join(f"{i}. {snippet}" for i, (_docid, snippet, _key) in enumerate(chunk, start=1))
            messages = self.prompts.render(self.prompt_id, query=query, passages=passages)
            result = self.llm.complete(messages, temperature=self.temperature, max_tokens=self.max_tokens)
            chat_results.append(result)
            for (docid, _snippet, key), grade in zip(chunk, parse_grades(result.text, len(chunk)), strict=True):
                grades[docid] = grade
                self.store.put(key, {"grade": grade}, kind="umbrela")
        return grades, chat_results
