"""ADORE — retrieval-grounded iterative expansion (Bigdeli et al., arXiv:2606.13905)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from expandorini.config import MethodConfig
from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import clean_text
from expandorini.prompts import PromptBank
from expandorini.registry import register

if TYPE_CHECKING:
    from expandorini.llm.base import LLMClient
    from expandorini.retrieval.base import Searcher
    from expandorini.translate.base import Translator

_EVIDENCE_CHARS = {3: 1200, 2: 800, 1: 400, 0: 400}


@register("adore", "sequential")
class ADORE(BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({
        "alpha", "iter_prompt_id", "judge_depth", "judge_llm", "judge_max_tokens", "judge_mode",
        "judge_prompt_id", "judge_store", "judge_temperature", "judge_workers", "k_pseudo_refs", "max_rounds",
        "max_tokens", "round1_prompt_id", "saturation_consecutive_rounds", "saturation_min_new_docs",
        "snippet_chars", "temperature"
    })

    needs_searcher: ClassVar[bool] = True

    def __init__(
        self,
        config: MethodConfig,
        llm: LLMClient | None,
        prompts: PromptBank,
        searcher: Searcher | None = None,
        translator: Translator | None = None,
    ):
        super().__init__(config, llm, prompts, searcher=searcher, translator=translator)
        from expandorini.judge import JudgeStore, UmbrelaJudge
        from expandorini.llm import build_aux_llm

        judge_llm = build_aux_llm(config.llm, self.param("judge_llm"), llm)
        if judge_llm is None:
            raise ValueError("adore needs an LLM backbone (judge and generator)")
        store_path = self.param("judge_store")
        self._judge = UmbrelaJudge(
            judge_llm,
            prompts,
            store=JudgeStore(store_path) if store_path else JudgeStore(),
            mode=str(self.param("judge_mode", "pointwise")),
            prompt_id=self.param("judge_prompt_id", "judge.umbrela.bing.v1"),
            temperature=float(self.param("judge_temperature", 0.0)),
            max_tokens=int(self.param("judge_max_tokens", 256)),
            max_doc_chars=int(self.param("snippet_chars", 2000)),
            workers=int(self.param("judge_workers", 1)),
        )

    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        max_rounds = int(self.param("max_rounds", 5))
        n_pseudo = int(self.param("k_pseudo_refs", 5))
        alpha = int(self.param("alpha", 5))
        judge_depth = int(self.param("judge_depth", 10))
        min_new_docs = int(self.param("saturation_min_new_docs", 1))
        consecutive_needed = int(self.param("saturation_consecutive_rounds", 2))
        temperature = self.param("temperature", 1.0)
        max_tokens = self.param("max_tokens", 128)
        if self.searcher is None and not contexts:
            raise ValueError("adore requires a searcher (--index/--dataset) or pre-retrieved contexts")

        pool_grades: dict[str, int] = {}
        pool_texts: dict[str, str] = {}
        units: list[str] = []
        expanded = query.text
        low_novelty_streak = 0
        stop_reason = "max_rounds"
        rounds_run = 0
        for round_idx in range(1, max_rounds + 1):
            if round_idx == 1:
                results = self._chat(
                    self.param("round1_prompt_id", "mugi.zeroshot.v1"),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    n=n_pseudo,
                    query=query.text,
                )
            else:
                results = self._chat(
                    self.param("iter_prompt_id", "adore.iter.v1"),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    n=n_pseudo,
                    q0=query.text,
                    **_score_blocks(pool_texts, pool_grades),
                )
            round_units = [clean_text(r.text) for r in results if r.text.strip()]
            units.extend(round_units)
            rounds_run = round_idx
            expanded = self._compose(query.text, round_units, strategy="adaptive_query_repeat", adaptive_times=alpha)
            self._record_round(label="adapt", query=expanded, generations=round_units)
            docs = self._retrieve(expanded, contexts, judge_depth)
            contexts = None
            new_docs = [(docid, text) for docid, text in docs if docid not in pool_grades]
            grades_new, judge_calls = self._judge.grade(query.text, new_docs)
            self._track(judge_calls)
            pool_grades.update(grades_new)
            pool_texts.update(new_docs)
            n_new = len(new_docs)
            top_grades = [pool_grades.get(docid, 0) for docid, _text in docs]
            quality = sum(top_grades) / len(top_grades) if top_grades else 0.0
            self._record_round(
                label="evaluate",
                query=expanded,
                docids=[docid for docid, _text in docs],
                grades=grades_new,
                mean_grade=quality,
                new_docs=n_new,
            )
            if self.searcher is None:
                stop_reason = "no_searcher"
                break
            if top_grades and all(grade == 3 for grade in top_grades):
                stop_reason = "quality_saturation"
                break
            low_novelty_streak = low_novelty_streak + 1 if n_new < min_new_docs else 0
            if low_novelty_streak >= consecutive_needed:
                stop_reason = "coverage_saturation"
                break
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded,
            generated=units,
            metadata={
                "iter_prompt_id": self.param("iter_prompt_id", "adore.iter.v1"),
                "rounds": rounds_run,
                "stop_reason": stop_reason,
            },
        )

    def _retrieve(self, expanded: str, contexts: list[str] | None, k: int) -> list[tuple[str, str]]:
        if contexts:
            return [(f"ctx{i}", text) for i, text in enumerate(contexts[:k], start=1)]
        assert self.searcher is not None
        hits = self.searcher.search(expanded, k=k)
        return [(hit.docid, hit.content) for hit in hits if hit.content]


def _score_blocks(texts: dict[str, str], grades: dict[str, int]) -> dict[str, str]:
    tiers: dict[int, list[str]] = {3: [], 2: [], 1: [], 0: []}
    for docid, text in texts.items():
        grade = grades.get(docid, 0)
        cap = _EVIDENCE_CHARS[grade]
        snippet = (text or "").strip()
        if len(snippet) > cap:
            snippet = snippet[: cap - 1] + "..."
        tiers[grade].append(snippet)
    return {f"score{g}_block": "\n".join(snippets) if snippets else "(none)" for g, snippets in tiers.items()}
