"""On-disk round dumps: one ``round_XXX/`` directory per method round."""

from __future__ import annotations

from pathlib import Path

from expandorini.jsonl import write_jsonl
from expandorini.methods.base import ExpansionResult, RoundRecord


def write_rounds(results: list[ExpansionResult], out_dir: Path | str) -> list[Path]:
    by_round: dict[int, list[tuple[str, RoundRecord]]] = {}
    for result in results:
        for record in result.rounds:
            by_round.setdefault(record.index, []).append((result.qid, record))

    out = Path(out_dir)
    directories: list[Path] = []
    for index in sorted(by_round):
        directory = out / f"round_{index:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        entries = sorted(by_round[index], key=lambda item: item[0])
        write_jsonl(directory / "round.jsonl", [{"qid": qid, **record.to_dict()} for qid, record in entries])
        queries = [(qid, record.query) for qid, record in entries if record.query]
        if queries:
            with (directory / "queries.tsv").open("w", encoding="utf-8") as handle:
                for qid, query in queries:
                    handle.write(f"{qid}\t{_single_line(query)}\n")
        directories.append(directory)
    return directories


def _single_line(query: str) -> str:
    return " ".join(query.split())
