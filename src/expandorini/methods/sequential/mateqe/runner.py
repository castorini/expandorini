"""MATE-QE — Multilingual Adaptive Thinking and Evaluation for query expansion (ours)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, ClassVar

from expandorini.config import MethodConfig
from expandorini.methods.base import BaseMethodRunner, ExpansionResult, Query
from expandorini.methods.parsing import numbered_block, strip_think
from expandorini.methods.sequential.adore.runner import _score_blocks
from expandorini.methods.xlingual import XLingualMixin
from expandorini.prompts import PromptBank
from expandorini.registry import register

if TYPE_CHECKING:
    from expandorini.llm.base import LLMClient
    from expandorini.retrieval.base import Searcher
    from expandorini.translate.base import Translator

_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    "cyrillic": ((0x0400, 0x04FF), (0x0500, 0x052F)),
    "han": ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF)),
}
_LANG_SCRIPT = {"fa": "arabic", "ru": "cyrillic", "zh": "han"}

_AXES = ("target", "source")


def _script_ratio(text: str, script: str) -> float:
    ranges = _SCRIPT_RANGES[script]
    in_script = 0
    letters = 0
    for ch in text:
        if not ch.isalpha():
            continue
        letters += 1
        code = ord(ch)
        if any(lo <= code <= hi for lo, hi in ranges):
            in_script += 1
    return in_script / letters if letters else 0.0


@register("mateqe", "sequential")
class MateQE(XLingualMixin, BaseMethodRunner):
    PARAMS: ClassVar[frozenset[str]] = frozenset({
        "alpha", "axis", "delta", "epsilon", "floor", "guard_min", "guard_mode", "guard_rel", "harm_margin",
        "harm_min", "harm_mode", "harm_rel", "judge_llm", "judge_max_tokens", "judge_mode", "judge_prompt_id",
        "judge_store", "judge_temperature", "judge_workers", "k_verify", "kappa", "keep_passage_num",
        "keep_prob", "m_candidates", "max_evidence_docs", "max_rounds", "max_tokens", "memory", "oracle_qrels",
        "passage_chars", "prompt_id", "random_keep_seed", "saturation_consecutive_rounds", "saturation_depth",
        "saturation_min_new_docs", "script_guard", "select", "snippet_chars", "source_guard",
        "stop_on_no_accept", "temperature", "trace_full_text", "verify"
    })

    handles_translation: ClassVar[bool] = True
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
            raise ValueError("mateqe needs an LLM backbone (generator and judge)")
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
        self._qrels: dict[str, dict[str, int]] | None = None


    def _grade(self, docid: str, axis: str, pool: dict[str, dict[str, int]]) -> int:
        return pool[axis].get(docid, 0)

    def _utility(self, docids: list[str], axis: str, pool: dict[str, dict[str, int]], k: int) -> float:
        total = 0.0
        for i, docid in enumerate(docids[:k], start=1):
            if axis == "min":
                grade = min(self._grade(docid, "target", pool), self._grade(docid, "source", pool))
            else:
                grade = self._grade(docid, axis, pool)
            total += (2**grade - 1) / math.log2(i + 1)
        return total

    def _oracle_utility(self, qid: str, docids: list[str], k: int) -> float:
        assert self._qrels is not None
        gains = self._qrels.get(qid, {})
        return sum((2 ** gains.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(docids[:k], start=1))

    def _load_qrels(self, path: str) -> dict[str, dict[str, int]]:
        qrels: dict[str, dict[str, int]] = {}
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) != 4:
                    continue
                qid, _q0, docid, gain = parts
                qrels.setdefault(qid, {})[docid] = max(0, int(gain))
        return qrels


    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:  # noqa: C901
        if self.searcher is None:
            raise ValueError("mateqe requires a searcher (--index/--dataset): verification is retrieval")

        q_s = query.text
        working = self._xlingual_query(query)
        q_L = working.text
        _, lang_name = self._language()
        code, _ = self._language()

        max_rounds = int(self.param("max_rounds", 3))
        m_candidates = int(self.param("m_candidates", 2))
        keep = int(self.param("keep_passage_num", 5))
        k_verify = int(self.param("k_verify", 20))
        k_explore = max(int(self.cfg.retrieval.context_k or 0), k_verify)
        epsilon = float(self.param("epsilon", 0.0))
        delta = self.param("delta", 1.0)
        source_guard = bool(self.param("source_guard", True))
        axis = str(self.param("axis", "target"))
        do_verify = bool(self.param("verify", True))
        memory = str(self.param("memory", "accepted"))
        select = str(self.param("select", "best"))
        harm_mode = str(self.param("harm_mode", "absolute"))
        harm_rel = float(self.param("harm_rel", 0.15))
        harm_min = float(self.param("harm_min", 0.5))
        guard_mode = str(self.param("guard_mode", "absolute"))
        guard_rel = float(self.param("guard_rel", 0.25))
        guard_min = float(self.param("guard_min", 0.5))
        use_floor = bool(self.param("floor", False))
        stop_on_no_accept = bool(self.param("stop_on_no_accept", True))
        script_guard = bool(self.param("script_guard", True))
        trace_full_text = bool(self.param("trace_full_text", False))
        alpha = int(self.param("alpha", 5))
        passage_chars = int(self.param("passage_chars", 1200))
        max_evidence_docs = int(self.param("max_evidence_docs", 20))
        sat_depth = int(self.param("saturation_depth", 10))
        min_new = int(self.param("saturation_min_new_docs", 1))
        consec_needed = int(self.param("saturation_consecutive_rounds", 2))
        temperature = self.param("temperature", 0.7)
        max_tokens = self.param("max_tokens", 512)
        guard_off = delta in (False, "off", None)
        delta_val = 0.0 if guard_off else float(delta)

        oracle_path = self.param("oracle_qrels")
        if oracle_path and self._qrels is None:
            self._qrels = self._load_qrels(str(oracle_path))

        target_script = _LANG_SCRIPT.get(code)

        pool: dict[str, dict[str, int]] = {"target": {}, "source": {}}
        doc_text: dict[str, str] = {}
        accepted: list[str] = []
        surviving: list[str] = []
        seen: set[str] = set()
        judge_completions = 0
        judge_lookups = 0
        n_accepts = 0
        low_novelty_streak = 0
        stop_reason = "max_rounds"
        rounds_run = 0
        floor_best: tuple[bool, float, str] | None = None
        floor_used = False

        def composition_facets() -> list[str]:
            if memory == "all":
                return surviving
            if memory == "latest":
                return accepted[-1:]
            return accepted

        def judge_docs(docids: list[str]) -> int:
            nonlocal judge_completions, judge_lookups
            new_target = [(d, doc_text.get(d, "")) for d in docids if d not in pool["target"]]
            n_new = len(new_target)
            for ax, ax_query in (("target", q_L), ("source", q_s)):
                missing = [(d, doc_text.get(d, "")) for d in docids if d not in pool[ax]]
                judge_lookups += len(docids)
                if not missing:
                    continue
                grades, calls = self._judge.grade(ax_query, missing)
                self._track(calls)
                judge_completions += len(calls)
                pool[ax].update(grades)
            return n_new

        for round_idx in range(1, max_rounds + 1):
            rounds_run = round_idx
            facets = composition_facets()
            s_t = self._compose(q_L, facets, strategy="adaptive_query_repeat", adaptive_times=alpha)

            explore_hits = self.searcher.search(s_t, k=k_explore)
            for hit in explore_hits:
                if hit.content:
                    doc_text.setdefault(hit.docid, hit.content)
            fresh = [h for h in explore_hits if h.content and h.docid not in seen][:keep]
            seen.update(h.docid for h in fresh)
            passages = [h.content[:passage_chars] for h in fresh]
            pool_docids = sorted(
                (d for d in pool["target"] if d in doc_text),
                key=lambda d: pool["target"][d],
                reverse=True,
            )[:max_evidence_docs]
            evidence_texts = {d: doc_text[d][:passage_chars] for d in pool_docids}
            score_blocks = _score_blocks(evidence_texts, pool["target"])
            accepted_block = numbered_block(accepted) if accepted else "(none yet)"
            gen = self._chat(
                self.param("prompt_id", "mateqe.explore.v1"),
                temperature=temperature,
                max_tokens=max_tokens,
                n=m_candidates,
                q_s=q_s,
                q_L=q_L,
                passages=numbered_block(passages) if passages else "(none)",
                accepted=accepted_block,
                language=lang_name,
                **score_blocks,
            )
            raw_candidates = [strip_think(r.text) for r in gen if strip_think(r.text)]

            candidates: list[str] = []
            script_verdicts: list[dict[str, Any]] = []
            for text in raw_candidates:
                ratio = _script_ratio(text, target_script) if target_script else 1.0
                ok = (not script_guard) or target_script is None or ratio >= 0.5
                script_verdicts.append({"ratio": round(ratio, 3), "ok": ok, "text": text[:120]})
                if ok:
                    candidates.append(text)
            if not candidates:
                self._record_round(
                    label="explore", query=s_t, docids=[h.docid for h in fresh],
                    candidates=script_verdicts, accept=None, stop="script",
                )
                stop_reason = "script"
                break

            if not do_verify:
                surviving.extend(candidates)
                accepted.extend(candidates)
                n_accepts += len(candidates)
                self._record_round(
                    label="explore", query=s_t, docids=[h.docid for h in fresh],
                    candidates=script_verdicts, verify=False, accept="all",
                )
                continue

            surviving.extend(candidates)
            cur_docids = [h.docid for h in explore_hits][:k_verify]
            cand_rankings: list[list[str]] = []
            union: set[str] = set(cur_docids)
            for cand in candidates:
                s_tj = self._compose(q_L, facets + [cand], strategy="adaptive_query_repeat", adaptive_times=alpha)
                hits = self.searcher.search(s_tj, k=k_verify)
                for hit in hits:
                    if hit.content:
                        doc_text.setdefault(hit.docid, hit.content)
                ranking = [h.docid for h in hits]
                cand_rankings.append(ranking)
                union.update(ranking)
            n_new_docs = judge_docs(sorted(union))

            if oracle_path:
                u_cur_primary = self._oracle_utility(query.qid, cur_docids, k_verify)
            else:
                u_cur_primary = self._utility(cur_docids, axis, pool, k_verify)
            u_cur_source = self._utility(cur_docids, "source", pool, k_verify)
            guard_slack = (
                max(guard_rel * u_cur_source, guard_min) if guard_mode == "relative" else delta_val
            )
            evals: list[dict[str, Any]] = []
            passers: list[tuple[float, int]] = []
            for j, (cand, ranking) in enumerate(zip(candidates, cand_rankings, strict=True)):
                if oracle_path:
                    u_primary = self._oracle_utility(query.qid, ranking, k_verify)
                else:
                    u_primary = self._utility(ranking, axis, pool, k_verify)
                u_source = self._utility(ranking, "source", pool, k_verify)
                passes_primary = u_primary > u_cur_primary + epsilon
                passes_guard = (not source_guard) or (u_source >= u_cur_source - guard_slack)
                passes = passes_primary and passes_guard
                ev = {
                    "text": cand[:120], "u_primary": round(u_primary, 4), "u_source": round(u_source, 4),
                    "gain": round(u_primary - u_cur_primary, 4), "passes_primary": passes_primary,
                    "passes_guard": passes_guard, "accepted": False,
                }
                if trace_full_text:
                    ev["text_full"] = cand
                evals.append(ev)
                if passes:
                    passers.append((u_primary - u_cur_primary, j))
                key = (bool(passes_guard), u_primary - u_cur_primary)
                if floor_best is None or key > (floor_best[0], floor_best[1]):
                    floor_best = (bool(passes_guard), u_primary - u_cur_primary, cand)

            accept_idx: int | None = None
            accepted_this_round = False
            if select == "keep_improving":
                for j in range(len(candidates)):
                    if evals[j]["passes_primary"] and evals[j]["passes_guard"]:
                        evals[j]["accepted"] = True
                        accepted.append(candidates[j])
                        n_accepts += 1
                        accepted_this_round = True
            elif select == "random_keep":
                import hashlib
                import random as _random

                keep_prob = float(self.param("keep_prob", 0.9))
                seed_base = int(self.param("random_keep_seed", 13))
                rng = _random.Random(
                    seed_base + int(hashlib.sha1(f"{query.qid}:{round_idx}".encode()).hexdigest()[:8], 16)
                )
                for j in range(len(candidates)):
                    if rng.random() < keep_prob:
                        evals[j]["accepted"] = True
                        accepted.append(candidates[j])
                        n_accepts += 1
                        accepted_this_round = True
            elif select == "keep_unharmful":
                harm_margin = float(self.param("harm_margin", 1.0))
                harm_slack = (
                    max(harm_rel * u_cur_primary, harm_min) if harm_mode == "relative" else harm_margin
                )
                kappa = self.param("kappa")
                qualifying = [
                    j for j in range(len(candidates))
                    if evals[j]["passes_guard"] and evals[j]["u_primary"] >= u_cur_primary - harm_slack
                ]
                if kappa is not None:
                    qualifying.sort(key=lambda j: evals[j]["u_primary"] - u_cur_primary, reverse=True)
                    qualifying = qualifying[: int(kappa)]
                for j in qualifying:
                    evals[j]["accepted"] = True
                    accepted.append(candidates[j])
                    n_accepts += 1
                    accepted_this_round = True
            elif passers:
                accept_idx = max(passers, key=lambda p: p[0])[1]
                evals[accept_idx]["accepted"] = True
                accepted.append(candidates[accept_idx])
                n_accepts += 1
                accepted_this_round = True

            self._record_round(
                label="verify", query=s_t, docids=[h.docid for h in fresh],
                candidates=script_verdicts, u_cur_primary=round(u_cur_primary, 4),
                u_cur_source=round(u_cur_source, 4), evals=evals,
                accept=(candidates[accept_idx][:120] if accept_idx is not None
                        else ("kept_unharmful" if accepted_this_round else None)),
                new_docs=n_new_docs, axis=axis, epsilon=epsilon,
                delta=(None if guard_off and guard_mode != "relative" else round(guard_slack, 4)),
            )

            if accept_idx is not None and select == "greedy_seq":
                self._greedy_followups(
                    q_L, alpha, k_verify, axis, epsilon, delta_val, source_guard, oracle_path,
                    query.qid, candidates, [j for _g, j in passers if j != accept_idx],
                    accepted, pool, doc_text, judge_docs,
                )

            if not accepted_this_round and memory != "all" and stop_on_no_accept:
                stop_reason = "no_improvement"
                break
            top = cur_docids[:sat_depth]
            if top and all(pool["target"].get(d, 0) == 3 for d in top):
                stop_reason = "quality_saturation"
                break
            low_novelty_streak = low_novelty_streak + 1 if n_new_docs < min_new else 0
            if low_novelty_streak >= consec_needed:
                stop_reason = "coverage_saturation"
                break

        if use_floor and not accepted:
            if select == "random_keep" and surviving:
                import hashlib
                import random as _random

                seed_base = int(self.param("random_keep_seed", 13))
                rng = _random.Random(seed_base + int(hashlib.sha1(query.qid.encode()).hexdigest()[:8], 16))
                accepted.append(rng.choice(surviving))
                n_accepts += 1
                floor_used = True
            elif floor_best is not None:
                accepted.append(floor_best[2])
                n_accepts += 1
                floor_used = True

        final_facets = composition_facets()
        expanded = self._compose(q_L, final_facets, strategy="adaptive_query_repeat", adaptive_times=alpha)
        return ExpansionResult(
            qid=query.qid,
            query=query.text,
            expanded=expanded if final_facets else q_L,
            generated=list(accepted if memory != "all" else surviving),
            metadata={
                "prompt_id": self.param("prompt_id", "mateqe.explore.v1"),
                "language": code,
                "translate_first": bool(self.param("translate_first", True)),
                "rounds": rounds_run,
                "stop_reason": stop_reason,
                "n_accepts": n_accepts,
                "verify": do_verify,
                "memory": memory,
                "select": select,
                "axis": axis,
                "source_guard": source_guard,
                "harm_mode": harm_mode,
                "guard_mode": guard_mode,
                "floor": use_floor,
                "floor_used": floor_used,
                "oracle_qrels": bool(oracle_path),
                "alpha": alpha,
                "judge_completions": judge_completions,
                "judge_lookups": judge_lookups,
                "judge_cache_hits": judge_lookups - judge_completions,
            },
        )

    def _greedy_followups(  # noqa: PLR0913
        self, q_L: str, alpha: int, k_verify: int, axis: str, epsilon: float, delta_val: float,
        source_guard: bool, oracle_path: Any, qid: str, candidates: list[str], remaining: list[int],
        accepted: list[str], pool: dict[str, dict[str, int]], doc_text: dict[str, str],
        judge_docs: Any,
    ) -> None:
        for j in remaining:
            s_cur = self._compose(q_L, accepted, strategy="adaptive_query_repeat", adaptive_times=alpha)
            cur = [h.docid for h in self.searcher.search(s_cur, k=k_verify)]  # type: ignore[union-attr]
            s_cand = self._compose(q_L, accepted + [candidates[j]], strategy="adaptive_query_repeat", adaptive_times=alpha)
            hits = self.searcher.search(s_cand, k=k_verify)  # type: ignore[union-attr]
            for hit in hits:
                if hit.content:
                    doc_text.setdefault(hit.docid, hit.content)
            cand = [h.docid for h in hits]
            judge_docs(sorted(set(cur) | set(cand)))
            if oracle_path:
                u_cur = self._oracle_utility(qid, cur, k_verify)
                u_cand = self._oracle_utility(qid, cand, k_verify)
            else:
                u_cur = self._utility(cur, axis, pool, k_verify)
                u_cand = self._utility(cand, axis, pool, k_verify)
            guard_ok = (not source_guard) or (
                self._utility(cand, "source", pool, k_verify) >= self._utility(cur, "source", pool, k_verify) - delta_val
            )
            if u_cand > u_cur + epsilon and guard_ok:
                accepted.append(candidates[j])

    def _chat(
        self, prompt_id: str, *, temperature: float | None = None, max_tokens: int | None = None,
        n: int = 1, **vars: Any,
    ) -> list[Any]:
        if "language" not in vars:
            _, name = self._language()
            if name:
                vars["language"] = name
        return super()._chat(prompt_id, temperature=temperature, max_tokens=max_tokens, n=n, **vars)
