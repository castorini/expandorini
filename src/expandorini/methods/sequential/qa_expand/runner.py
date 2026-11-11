"""QA-Expand / AMD — dialogic multi-question answer generation with reflective feedback (Seo, An & Lee, arXiv:2502.08557)."""

from __future__ import annotations

import json
import re
from typing import ClassVar

from expandorini.llm.base import LLMError
from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.registry import register


@register("qa_expand", "sequential")
class QAExpand(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({
        "answer_prompt_id", "feedback_include_questions", "feedback_prompt_id", "max_tokens",
        "question_prompt_id", "repeats", "temperature"
    })

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        temperature = self.param("temperature", 0.5)
        max_tokens = self.param("max_tokens", 512)

        questions_raw = self._chat(
            self.param("question_prompt_id", "qa_expand.questions.v2"),
            temperature=temperature,
            max_tokens=max_tokens,
            query=query.text,
        )[0].text
        questions = _json_values(questions_raw, prefix="question", stage="questions", qid=query.qid)
        self._record_round(label="questions", questions=questions)

        answers_raw = self._chat(
            self.param("answer_prompt_id", "qa_expand.answers.v2"),
            temperature=temperature,
            max_tokens=max_tokens,
            questions="\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1)),
        )[0].text
        answers = _json_values(
            answers_raw, prefix="answer", stage="answers", qid=query.qid, count=len(questions),
        )
        self._record_round(label="answers", answers=answers)

        if self.param("feedback_include_questions", True):
            pairs = {
                f"pair{i}": {"question": questions[i - 1], "answer": a}
                for i, a in enumerate(answers, start=1)
            }
            payload = json.dumps({"query": query.text, "qa_pairs": pairs}, ensure_ascii=False)
        else:
            payload = json.dumps(
                {"query": query.text, "answers": {f"answer{i}": a for i, a in enumerate(answers, start=1)}},
                ensure_ascii=False,
            )
        refined_raw = self._chat(
            self.param("feedback_prompt_id", "qa_expand.feedback.v2"),
            temperature=temperature,
            max_tokens=max_tokens,
            payload=payload,
        )[0].text
        refined = _json_values(
            refined_raw, prefix="answer", stage="feedback", qid=query.qid,
            count=len(answers), allow_empty=True,
        )

        expanded = self._compose(
            query.text,
            refined,
            strategy="query_repeat_plus_generated",
            repeats=self.param("repeats", 3),
        )
        self._record_round(label="feedback", query=expanded, kept=refined)
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=refined,
            metadata={"questions": questions, "n_answers": len(answers), "n_kept": len(refined)},
        )


def _json_values(
    text: str, *, prefix: str, stage: str, qid: str,
    count: int | None = None, allow_empty: bool = False,
) -> list[str]:
    context = f"qa_expand query {qid!r}, {stage} stage"
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), flags=re.DOTALL)
    try:
        payload = json.loads(fenced[1] if fenced else text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"{context}: invalid JSON response: {exc}") from exc
    if not isinstance(payload, dict) or any(
        not re.fullmatch(rf"{prefix}[1-9][0-9]*", key) or not isinstance(value, str)
        for key, value in payload.items()
    ):
        raise LLMError(f"{context}: expected a JSON object with numbered {prefix} keys and string values")
    if count is not None:
        expected = {f"{prefix}{i}" for i in range(1, count + 1)}
        if not payload.keys() <= expected or (not allow_empty and payload.keys() != expected):
            raise LLMError(f"{context}: response keys must {'be a subset of' if allow_empty else 'match'} {sorted(expected)}")
    if not allow_empty and (not payload or any(not value.strip() for value in payload.values())):
        raise LLMError(f"{context}: expected nonempty {prefix} values")
    keys = sorted(payload, key=lambda key: int(key[len(prefix):]))
    values = [payload[key].strip() for key in keys]
    return [v for v in values if v]
