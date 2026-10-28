"""QA-Expand / AMD — dialogic multi-question answer generation with reflective feedback (Seo, An & Lee, arXiv:2502.08557)."""

from __future__ import annotations

import json
from typing import ClassVar

from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import parse_json_object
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
        questions = _json_values(questions_raw, prefix="question") or [query.text]
        self._record_round(label="questions", questions=questions)

        answers_raw = self._chat(
            self.param("answer_prompt_id", "qa_expand.answers.v2"),
            temperature=temperature,
            max_tokens=max_tokens,
            questions="\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1)),
        )[0].text
        answers = _json_values(answers_raw, prefix="answer")
        self._record_round(label="answers", answers=answers)

        refined = answers
        if answers:
            if self.param("feedback_include_questions", True):
                pairs = {
                    f"pair{i}": {"question": (questions[i - 1] if i <= len(questions) else ""), "answer": a}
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
            refined = _json_values(refined_raw, prefix="answer") or answers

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


def _json_values(text: str, *, prefix: str) -> list[str]:
    payload = parse_json_object(text)
    if not payload:
        return []
    keys = sorted((k for k in payload if k.startswith(prefix)), key=lambda k: (len(k), k))
    values = [str(payload[k]).strip() for k in keys]
    return [v for v in values if v]
