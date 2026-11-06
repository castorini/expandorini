from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def _measure(name: str):
    match = re.fullmatch(r"(nDCG|AP|R|RR|P|Judged)(?:\(rel=(\d+)\))?(?:@(\d+))?", name)
    if match is None:
        raise ValueError(f"Unsupported Pyserini metric {name!r}; select ir_measures for other measures")
    metric, relevance, cutoff = match.groups()
    if cutoff is not None and int(cutoff) <= 0:
        raise ValueError(f"Metric cutoff must be positive: {name}")
    if metric in ("nDCG", "Judged") and relevance is not None:
        raise ValueError(f"{metric} does not accept a binary relevance threshold")
    if metric in ("R", "P", "Judged") and cutoff is None:
        raise ValueError(f"Pyserini metric requires a cutoff: {name}")
    options = ("-l", relevance) if relevance is not None else ()
    if metric == "RR" and cutoff is not None:
        options += ("-M", cutoff)
    if metric == "AP":
        native = "map" if cutoff is None else f"map_cut.{cutoff}"
    elif metric == "RR":
        native = "recip_rank"
    elif metric == "nDCG":
        native = "ndcg" if cutoff is None else f"ndcg_cut.{cutoff}"
    else:
        native = {"R": "recall", "P": "P", "Judged": "judged"}[metric] + f".{cutoff}"
    return options, native, native.replace(".", "_")


def evaluate(measures, qrels, run, *, per_query=False):
    groups = {}
    for name in measures:
        options, native, label = _measure(name)
        if per_query and native.startswith("judged."):
            raise ValueError("Pyserini Judged is run-level only; select ir_measures for per-query Judged")
        groups.setdefault(options, {})[label] = (name, native)
    if not any(run.values()):
        raise ValueError("Pyserini evaluation requires a nonempty run")
    scores = {}
    with TemporaryDirectory(prefix="expandorini-eval-") as directory:
        qrels_path = Path(directory) / "qrels.txt"
        run_path = Path(directory) / "run.txt"
        with qrels_path.open("w", encoding="utf-8") as handle:
            for qid, docs in qrels.items():
                for docid, relevance in docs.items():
                    handle.write(f"{qid} 0 {docid} {relevance}\n")
        with run_path.open("w", encoding="utf-8") as handle:
            for qid, docs in run.items():
                for rank, (docid, score) in enumerate(docs.items(), 1):
                    handle.write(f"{qid} Q0 {docid} {rank} {score:.17g} expandorini\n")
        for options, mapping in groups.items():
            command = [sys.executable, "-m", "pyserini.eval.trec_eval", "-c", *options]
            if per_query:
                command.append("-q")
            native_measures = {}
            for _, native in mapping.values():
                family, _, cutoff = native.partition(".")
                native_measures.setdefault(family, [])
                if cutoff:
                    native_measures[family].append(cutoff)
            for family, cutoffs in native_measures.items():
                command.extend(("-m", family + ("." + ",".join(cutoffs) if cutoffs else "")))
            command.extend(("-m", "num_ret", str(qrels_path), str(run_path)))
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"Pyserini evaluation failed ({result.returncode}): {result.stderr.strip()}")
            rows = {label: {} for label in (*mapping, "num_ret")}
            for line in result.stdout.splitlines():
                fields = line.split()
                if len(fields) != 3 or fields[0] not in rows:
                    raise ValueError(f"Unexpected Pyserini evaluation output: {line!r}")
                label, qid, value = fields
                value = float(value)
                if not math.isfinite(value) or qid in rows[label]:
                    raise ValueError(f"Invalid Pyserini evaluation output: {line!r}")
                rows[label][qid] = value
            present = set(qrels).intersection(qid for qid, docs in run.items() if docs)
            expected = present | {"all"} if per_query else {"all"}
            for label, values in rows.items():
                if set(values) != expected:
                    raise ValueError(f"Incomplete Pyserini evaluation output for {label}: expected {sorted(expected)}, got {sorted(values)}")
            for label, (name, _) in mapping.items():
                scores[name] = rows[label]
                if per_query:
                    scores[name].update({qid: 0.0 for qid in set(qrels) - present})
    return scores
