"""UMBRELA relevance grading (Upadhyay et al., arXiv:2406.06519)."""

from __future__ import annotations

import json
import re

from expandorini.judge.store import JudgeStore
from expandorini.llm.base import ChatResult, LLMClient, LLMError
from expandorini.llm.cache import cache_key
from expandorini.prompts import PromptBank

GRADE_MIN, GRADE_MAX = 0, 3
MODES = ("listwise", "pointwise")

_NUMBERED_GRADE = re.compile(r"\s*(?:\[(\d+)\]|(\d+))\s*[:.=-]\s*(\S+)\s*")
_FINAL_GRADE = re.compile(r"(?:(?:#+\s*)?final\s+score\s*:\s*)?([+-]?\d+(?:\.\d+)?)", re.IGNORECASE)


def mean_grade(grades: dict[str, int]) -> float:
    return sum(grades.values()) / len(grades) if grades else 0.0


def count_geq(grades: dict[str, int], threshold: int) -> int:
    return sum(1 for grade in grades.values() if grade >= threshold)


def _grade_value(value: object) -> int:
    if type(value) is int and GRADE_MIN <= value <= GRADE_MAX:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-3]", value.strip()):
        return int(value)
    raise LLMError(f"Expected an integer relevance grade from 0 to 3, got {value!r}")


def parse_grades(text: str, n: int) -> list[int]:
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced[1]
    if text.startswith("{"):
        try:
            pairs = json.loads(text, object_pairs_hook=list)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Invalid judgment JSON: {exc}") from exc
        if len(pairs) != n or {key for key, _ in pairs} != {str(i) for i in range(1, n + 1)}:
            raise LLMError(f"Expected exactly one judgment for each passage from 1 to {n}")
        grades = dict(pairs)
        return [_grade_value(grades[str(i)]) for i in range(1, n + 1)]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    matches = [_NUMBERED_GRADE.fullmatch(line) for line in lines]
    if lines and all(matches):
        pairs = [(int(match[1] or match[2]), match[3]) for match in matches]
        if len(pairs) != n or {key for key, _ in pairs} != set(range(1, n + 1)):
            raise LLMError(f"Expected exactly one judgment for each passage from 1 to {n}")
        grades = dict(pairs)
        return [_grade_value(grades[i]) for i in range(1, n + 1)]
    values = text.split()
    if len(values) != n:
        raise LLMError(f"Expected {n} relevance grades, got an invalid judgment response")
    return [_grade_value(value) for value in values]


def parse_grade_pointwise(text: str) -> int:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    matches = [_FINAL_GRADE.fullmatch(line) for line in lines]
    if not matches or matches[-1] is None or sum(match is not None for match in matches) != 1:
        raise LLMError("Expected one unambiguous relevance grade on the final line")
    return _grade_value(matches[-1][1])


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
                try:
                    grades[docid] = _grade_value(cached.get("grade"))
                except LLMError as exc:
                    raise LLMError(f"Invalid cached {self.mode} judgment for document {docid!r}: {exc}") from exc
            else:
                missing.append((docid, snippet, key))
        chat_results: list[ChatResult] = []
        if self.mode == "pointwise":
            def _grade_one(item: tuple[str, str, str]) -> tuple[str, int, ChatResult]:
                docid, snippet, key = item
                messages = self.prompts.render(self.prompt_id, query=query, passage=snippet)
                result = self.llm.complete(messages, temperature=self.temperature, max_tokens=self.max_tokens)
                try:
                    grade = parse_grade_pointwise(result.text)
                except LLMError as exc:
                    raise LLMError(f"Invalid pointwise judgment for document {docid!r}: {exc}") from exc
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
            try:
                parsed = parse_grades(result.text, len(chunk))
            except LLMError as exc:
                docids = [docid for docid, _, _ in chunk]
                raise LLMError(f"Invalid listwise judgments for documents {docids}: {exc}") from exc
            for (docid, _snippet, key), grade in zip(chunk, parsed, strict=True):
                grades[docid] = grade
                self.store.put(key, {"grade": grade}, kind="umbrela")
        return grades, chat_results
