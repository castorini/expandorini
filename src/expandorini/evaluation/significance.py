"""Stdlib significance and correlation tests for per-query metric tables."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence


def paired_diffs(a: Mapping[str, float], b: Mapping[str, float]) -> list[float]:
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise ValueError("paired test needs at least one shared query id")
    return [float(a[qid]) - float(b[qid]) for qid in shared]


def paired_randomization_test(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    n_permutations: int = 100_000,
    seed: int = 13,
) -> tuple[float, float]:
    diffs = paired_diffs(a, b)
    observed = sum(diffs) / len(diffs)
    threshold = abs(sum(diffs))
    rng = random.Random(seed)
    hits = 0
    for _ in range(int(n_permutations)):
        total = 0.0
        for d in diffs:
            total += d if rng.random() < 0.5 else -d
        if abs(total) >= threshold - 1e-12:
            hits += 1
    return observed, hits / int(n_permutations)


def holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * pvals[idx]
        running = max(running, min(1.0, value))
        adjusted[idx] = running
    return adjusted


def cohens_d_paired(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    diffs = paired_diffs(a, b)
    n = len(diffs)
    mean = sum(diffs) / n
    if n < 2:
        return float("nan")
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    if var <= 0.0:
        return float("nan") if mean == 0.0 else math.copysign(float("inf"), mean)
    return mean / math.sqrt(var)

