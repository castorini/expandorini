"""TREC runfile IO. Run dicts are ``{qid: {docid: score}}`` throughout."""

from __future__ import annotations

from pathlib import Path

from expandorini.retrieval.base import Hit

Run = dict[str, dict[str, float]]


def run_from_hits(hits_by_qid: dict[str, list[Hit]]) -> Run:
    return {qid: {hit.docid: hit.score for hit in hits} for qid, hits in hits_by_qid.items()}


def write_run(path: Path | str, run: Run, *, tag: str = "expandorini") -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = 0
    with path.open("w", encoding="utf-8") as handle:
        for qid in sorted(run, key=str):
            ranked = sorted(run[qid].items(), key=lambda kv: (-kv[1], kv[0]))
            for rank, (docid, score) in enumerate(ranked, start=1):
                handle.write(f"{qid} Q0 {docid} {rank} {score:.6f} {tag}\n")
                lines += 1
    return lines


def read_run(path: Path | str) -> Run:
    run: Run = {}
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 6:
            raise ValueError(f"{path}:{lineno}: expected 6-column TREC run line")
        qid, _q0, docid, _rank, score = parts[0], parts[1], parts[2], parts[3], parts[4]
        run.setdefault(qid, {})[docid] = float(score)
    return run
