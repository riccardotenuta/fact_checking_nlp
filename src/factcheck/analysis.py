"""Analysis of the language gap: claim groups, word overlap with the gold abstract, failures, figures."""

from __future__ import annotations

import numpy as np
import pandas as pd


def overlap(tokens: list[str], gold_docs: set[str], doc_terms: dict[str, set[str]]) -> float:
    """Share of the claim's normalized words that also appear in its gold abstract(s)."""
    gold_words = set().union(*(doc_terms[d] for d in gold_docs))
    return len(set(tokens) & gold_words) / max(len(set(tokens)), 1)


def claim_group_table(per_claim: dict, groups: list[str], retrievers: list[str]) -> pd.DataFrame:
    """Mean nDCG@10 per claim group for EN, IT and IT2EN, and the share of the English score kept in IT."""
    parts = []
    for r in retrievers:
        df = pd.DataFrame({"group": groups, "EN": per_claim["EN", r], "IT": per_claim["IT", r],
                           "IT2EN": per_claim["IT2EN", r]})
        g = df.groupby("group").agg(n=("EN", "size"), EN=("EN", "mean"), IT=("IT", "mean"), IT2EN=("IT2EN", "mean"))
        g["IT kept %"] = 100 * g["IT"] / g["EN"]
        g.insert(0, "retriever", r)
        parts.append(g)
    return pd.concat(parts)


def overlap_table(overlaps: list[float], scores: dict[str, list[float]], edges=(-0.01, 0, 0.2, 1.0),
                  labels=("0", "0-0.2", ">0.2")) -> pd.DataFrame:
    """Mean score of each retriever for claims grouped by word overlap."""
    df = pd.DataFrame({"bin": pd.cut(overlaps, list(edges), labels=list(labels)), **scores})
    agg = {"n": (next(iter(scores)), "size"), **{name: (name, "mean") for name in scores}}
    return df.groupby("bin", observed=True).agg(**agg)


def rank_of(ranking: list[str], gold_docs: set[str]) -> int:
    """Best rank (from 1) of a gold abstract in a ranking; 999 if none is in it."""
    return min([ranking.index(d) + 1 for d in gold_docs if d in ranking] or [999])


def lost_claims(run_en: dict, run_it: dict, qrels: dict, ids: list[str]) -> list[str]:
    """Claims with a gold abstract in the top 3 for the English query but not in the top 10 for the Italian one."""
    return [q for q in ids if rank_of(run_en[q], qrels[q]) <= 3 and rank_of(run_it[q], qrels[q]) > 10]


def error_sample(lost: list[str], n: int = 40, seed: int = 0) -> list[str]:
    """The fixed random sample of failures used for the manual error analysis."""
    rng = np.random.default_rng(seed)
    return sorted(str(q) for q in rng.choice(lost, size=n, replace=False))


def plot_retrieval(results: pd.DataFrame, conditions: list[str], path: str | None = None):
    """Figure 1: nDCG@10 of each retriever for each query condition."""
    import matplotlib.pyplot as plt

    nd = results.pivot(index="condition", columns="retriever", values="nDCG@10").loc[conditions]
    ax = nd.plot(kind="bar", figsize=(7, 3.5), rot=0)
    ax.set_ylabel("nDCG@10"); ax.set_xlabel(""); ax.set_ylim(0, 0.8)
    ax.legend(title="", ncol=3, loc="upper center")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=200)
    return ax


def plot_overlap(table: pd.DataFrame, path: str | None = None):
    """Figure 2: Italian claims, nDCG@10 of BM25 and Dense by word overlap with the gold abstract."""
    import matplotlib.pyplot as plt

    ax = table[["BM25", "Dense"]].plot(kind="bar", figsize=(5, 3.5), rot=0)
    ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(table.index, table["n"])])
    ax.set_xlabel("share of claim words found in the gold abstract (IT)"); ax.set_ylabel("nDCG@10 (IT)")
    ax.set_ylim(0, 1); ax.legend(loc="upper left")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=200)
    return ax
