"""Retrieval metrics (Recall@k, nDCG@k) and bootstrap confidence intervals."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def recall_at_k(ranking: list[str], relevant: set[str], k: int = 10) -> float:
    """Share of the gold abstracts found in the top k."""
    return len(set(ranking[:k]) & relevant) / len(relevant)


def ndcg_at_k(ranking: list[str], relevant: set[str], k: int = 10) -> float:
    """Normalized discounted cumulative gain: hits ranked higher count more (binary relevance)."""
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranking[:k]) if d in relevant)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg


@dataclass
class RunScores:
    """Per-claim scores of a run (in the order of the qrels) and their means."""

    recall: list[float]
    ndcg: list[float]

    @property
    def mean_recall(self) -> float:
        return float(np.mean(self.recall))

    @property
    def mean_ndcg(self) -> float:
        return float(np.mean(self.ndcg))


def evaluate_run(run: dict[str, list[str]], qrels: dict[str, set[str]], k: int = 10) -> RunScores:
    """Recall@k and nDCG@k of every claim in `qrels`."""
    return RunScores([recall_at_k(run[q], qrels[q], k) for q in qrels],
                     [ndcg_at_k(run[q], qrels[q], k) for q in qrels])


def paired_bootstrap(a, b, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Difference of means a - b over the same claims, with a 95% bootstrap confidence interval.

    Each resample draws the same claims for a and b (paired), so claim difficulty cancels out.
    """
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    return float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def group_bootstrap(values, in_group, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Difference of means between two groups of claims (unpaired), with a 95% bootstrap interval.

    Each group is resampled separately, since the two groups contain different claims.
    """
    values, in_group = np.asarray(values), np.asarray(in_group, dtype=bool)
    a, b = values[in_group], values[~in_group]
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
