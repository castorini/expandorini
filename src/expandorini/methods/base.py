"""Uniform method API."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from tqdm import tqdm

from expandorini.config import MethodConfig
from expandorini.llm.base import ChatResult, LLMClient, Usage
from expandorini.methods.compose import compose
from expandorini.prompts import PromptBank

if TYPE_CHECKING:
    from expandorini.retrieval.base import Searcher
    from expandorini.translate.base import Translator


@dataclass
class Query:
    qid: str
    text: str


@dataclass
class RoundRecord:
    index: int
    label: str = ""
    query: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)
    n_llm_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "label": self.label,
            "query": self.query,
            "data": self.data,
            "usage": self.usage.to_dict(),
            "n_llm_calls": self.n_llm_calls,
        }

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> RoundRecord:
        return cls(
            index=int(row.get("index", 0)),
            label=str(row.get("label", "")),
            query=row.get("query"),
            data=dict(row.get("data", {})),
            usage=Usage.from_dict(row.get("usage")),
            n_llm_calls=int(row.get("n_llm_calls", 0)),
        )


@dataclass
class ExpansionResult:
    qid: str
    query: str
    expanded: str
    generated: list[str]
    method: str = ""
    usage: Usage = field(default_factory=Usage)
    latency_seconds: float = 0.0
    n_llm_calls: int = 0
    rounds: list[RoundRecord] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "query": self.query,
            "expanded": self.expanded,
            "generated": self.generated,
            "method": self.method,
            "usage": self.usage.to_dict(),
            "latency_seconds": self.latency_seconds,
            "n_llm_calls": self.n_llm_calls,
            "rounds": [record.to_dict() for record in self.rounds],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> ExpansionResult:
        return cls(
            qid=str(row["qid"]),
            query=str(row.get("query", "")),
            expanded=str(row.get("expanded", "")),
            generated=[str(g) for g in row.get("generated", [])],
            method=str(row.get("method", "")),
            usage=Usage.from_dict(row.get("usage")),
            latency_seconds=float(row.get("latency_seconds", 0.0)),
            n_llm_calls=int(row.get("n_llm_calls", 0)),
            rounds=[RoundRecord.from_dict(r) for r in row.get("rounds", [])],
            metadata=dict(row.get("metadata", {})),
        )


class BaseMethodRunner:
    name: ClassVar[str] = ""
    category: ClassVar[str] = ""
    requires_context: ClassVar[bool] = False
    needs_llm: ClassVar[bool] = True
    handles_translation: ClassVar[bool] = False
    needs_searcher: ClassVar[bool] = False
    PARAMS: ClassVar[frozenset[str]] = frozenset({"cap_tokens", "composition"})

    @classmethod
    def known_params(cls) -> frozenset[str]:
        return frozenset().union(*(vars(c).get("PARAMS", frozenset()) for c in cls.__mro__))

    def __init__(
        self,
        config: MethodConfig,
        llm: LLMClient | None,
        prompts: PromptBank,
        searcher: Searcher | None = None,
        translator: Translator | None = None,
    ):
        unknown = set(config.params) - self.known_params()
        if unknown:
            raise ValueError(
                f"unknown {self.name!r} param(s): {sorted(unknown)}; known: {sorted(self.known_params())}"
            )
        self.cfg = config
        self.llm = llm
        self.prompts = prompts
        self.searcher = searcher
        self.translator = translator
        self._local = threading.local()


    def _expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        raise NotImplementedError


    def expand(self, query: Query, contexts: list[str] | None = None) -> ExpansionResult:
        ledger: list[ChatResult] = []
        rounds: list[RoundRecord] = []
        self._local.ledger = ledger
        self._local.rounds = rounds
        self._local.round_mark = 0
        source_text = query.text
        translator = None if self.handles_translation else self.translator
        started = time.perf_counter()
        try:
            if translator is not None:
                query = self._pre_translate(query)
            if self.requires_context and not contexts:
                contexts = self.retrieve_contexts(query)
            result = self._expand(query, contexts)
        finally:
            self._local.ledger = None
            self._local.rounds = None
        result.method = self.name
        result.query = source_text
        result.usage = sum((r.usage for r in ledger), Usage())
        result.latency_seconds = time.perf_counter() - started
        result.n_llm_calls = len(ledger)
        if translator is not None:
            result.metadata.setdefault("translation", {"text": query.text, **translator.info()})
        if not rounds or rounds[-1].query != result.expanded:
            tail = ledger[getattr(self._local, "round_mark", 0) :]
            rounds.append(
                RoundRecord(
                    index=len(rounds),
                    label="final",
                    query=result.expanded,
                    data={"generated": list(result.generated)},
                    usage=sum((r.usage for r in tail), Usage()),
                    n_llm_calls=len(tail),
                )
            )
        result.rounds = rounds
        return result

    def expand_batch(
        self,
        queries: list[Query],
        ctx_map: dict[str, list[str]] | None = None,
        *,
        progress: bool = True,
        on_error: str = "raise",
    ) -> list[ExpansionResult]:
        from expandorini.llm.base import LLMError

        if on_error not in ("raise", "fallback"):
            raise ValueError(f"on_error must be 'raise' or 'fallback', got {on_error!r}")
        iterator = tqdm(queries, desc=self.name, disable=not progress)
        results = []
        for query in iterator:
            contexts = ctx_map.get(query.qid) if ctx_map else None
            try:
                results.append(self.expand(query, contexts))
            except LLMError as exc:
                if on_error == "raise":
                    raise
                results.append(
                    ExpansionResult(
                        qid=query.qid,
                        query=query.text,
                        expanded=query.text,
                        generated=[],
                        method=self.name,
                        metadata={"fallback": True, "error": str(exc)},
                    )
                )
        return results

    def retrieve_contexts(self, query: Query) -> list[str]:
        if self.searcher is None:
            raise ValueError(
                f"method {self.name!r} requires contexts: pass ctx_map/contexts or configure a searcher+index"
            )
        hits = self.searcher.search(query.text, k=self.cfg.retrieval.context_k)
        return [hit.content for hit in hits if hit.content]

    def _pre_translate(self, query: Query) -> Query:
        if self.translator is None:
            raise RuntimeError("_pre_translate needs a translator (expand() only calls it with one)")
        translation = self.translator.translate(query.text)
        self._track(translation.chat_results)
        self._record_round("translate", query=translation.text, source=query.text, translator=self.translator.info())
        return Query(query.qid, translation.text)


    def param(self, key: str, default: Any = None) -> Any:
        return self.cfg.params.get(key, default)

    def _track(self, results: list[ChatResult]) -> None:
        ledger = getattr(self._local, "ledger", None)
        if ledger is not None:
            ledger.extend(results)

    def _chat(
        self,
        prompt_id: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        n: int = 1,
        **vars: Any,
    ) -> list[ChatResult]:
        if self.llm is None:
            raise RuntimeError(f"method {self.name!r} has no LLM client (needs_llm=False methods must not call _chat)")
        messages = self.prompts.render(prompt_id, **vars)
        temp = self.cfg.llm.temperature if self.cfg.llm.temperature is not None else temperature
        tokens = self.cfg.llm.max_tokens if self.cfg.llm.max_tokens is not None else max_tokens
        if n <= 1:
            results = [self.llm.complete(messages, temperature=temp, max_tokens=tokens)]
        else:
            results = self.llm.complete_n(messages, n, temperature=temp, max_tokens=tokens)
        self._track(results)
        return results

    def _record_round(self, label: str = "", query: str | None = None, **data: Any) -> None:
        rounds = getattr(self._local, "rounds", None)
        if rounds is None:
            return
        ledger: list[ChatResult] = getattr(self._local, "ledger", None) or []
        mark = getattr(self._local, "round_mark", 0)
        new_calls = ledger[mark:]
        self._local.round_mark = len(ledger)
        rounds.append(
            RoundRecord(
                index=len(rounds),
                label=label,
                query=query,
                data=dict(data),
                usage=sum((r.usage for r in new_calls), Usage()),
                n_llm_calls=len(new_calls),
            )
        )

    def _compose(self, query: str, generated: list[str], strategy: str | None = None, **kw: Any) -> str:
        kw.setdefault("cap_tokens", self.param("cap_tokens"))
        return compose(strategy or self.param("composition", "query_repeat_plus_generated"), query, generated, **kw)
