"""Segment-to-document collapsing (max-passage)."""

from __future__ import annotations

from expandorini.retrieval.base import Hit


def collapse_hits(hits: list[Hit], *, depth: int | None = None, sep: str = "#") -> list[Hit]:
    best: dict[str, Hit] = {}
    for hit in hits:
        docid = hit.docid.split(sep, 1)[0]
        current = best.get(docid)
        if current is None or hit.score > current.score:
            best[docid] = Hit(docid=docid, score=hit.score, content=hit.content)
    ranked = sorted(best.values(), key=lambda h: h.score, reverse=True)
    if depth is not None:
        ranked = ranked[:depth]
    return [Hit(docid=h.docid, score=h.score, content=h.content, rank=r) for r, h in enumerate(ranked, start=1)]


def collapse_run(
    run: dict[str, dict[str, float]], *, depth: int | None = None, sep: str = "#"
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for qid, docs in run.items():
        best: dict[str, float] = {}
        for docid, score in docs.items():
            root = docid.split(sep, 1)[0]
            if root not in best or score > best[root]:
                best[root] = score
        if depth is not None:
            kept = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:depth]
            best = dict(kept)
        out[qid] = best
    return out
