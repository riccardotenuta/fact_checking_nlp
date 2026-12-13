"""Retrievers: BM25 (lexical), multilingual-e5 (dense) and their reciprocal rank fusion (hybrid).

A *run* maps each claim id to its ranking: the ids of the top-k abstracts, best first.
"""

from __future__ import annotations

import os

import numpy as np

Run = dict[str, list[str]]


class BM25Retriever:
    """BM25 over normalized tokens (rank_bm25.BM25Okapi), standard settings k1 = 1.2, b = 0.75.

    The corpus is normalized with an English TextNormalizer; each query can be normalized with the
    normalizer of its own language (e.g. Italian lemmas and stop words for Italian claims).
    """

    def __init__(self, normalizer, k1: float = 1.2, b: float = 0.75):
        self.normalizer = normalizer
        self.k1, self.b = k1, b
        self.doc_ids: list[str] = []
        self.doc_terms: list[list[str]] = []
        self.bm25 = None

    def index(self, corpus: dict[str, str]) -> "BM25Retriever":
        """Normalize all abstracts and compute the BM25 statistics (TF, IDF, lengths)."""
        from rank_bm25 import BM25Okapi

        self.doc_ids = list(corpus)
        self.doc_terms = self.normalizer.many(corpus[d] for d in self.doc_ids)
        self.bm25 = BM25Okapi(self.doc_terms, k1=self.k1, b=self.b)
        return self

    def search_tokens(self, tokens: list[str], k: int = 100) -> list[str]:
        """Top-k abstract ids for a query that is already normalized."""
        scores = self.bm25.get_scores(tokens)
        return [self.doc_ids[i] for i in np.argsort(-scores)[:k]]

    def search_all(self, queries: dict[str, str], normalizer=None, k: int = 100) -> Run:
        """Rank the corpus for every query; `normalizer` defaults to the corpus one (English)."""
        normalizer = normalizer or self.normalizer
        return {q: self.search_tokens(normalizer(text), k) for q, text in queries.items()}


class DenseRetriever:
    """Dense retrieval with a sentence-transformers encoder (default: multilingual-e5-small).

    Claims and abstracts become normalized vectors; the score is their cosine similarity.
    e5 expects the prefixes "query: " and "passage: ". Abstract vectors can be cached in a .npy file.
    """

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: str | None = None,
                 cache_path: str | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.cache_path = cache_path
        self.batch_size = batch_size
        self.doc_ids: list[str] = []
        self.doc_emb = None

    def _encode(self, texts: list[str], progress: bool = False):
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=progress)

    def index(self, corpus: dict[str, str]) -> "DenseRetriever":
        """Encode the abstracts (or load them from the cache file)."""
        self.doc_ids = list(corpus)
        if self.cache_path and os.path.exists(self.cache_path):
            self.doc_emb = np.load(self.cache_path)
        else:
            self.doc_emb = self._encode(["passage: " + corpus[d] for d in self.doc_ids], progress=True)
            if self.cache_path:
                os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
                np.save(self.cache_path, self.doc_emb)
        if len(self.doc_emb) != len(self.doc_ids):
            raise ValueError("cached embeddings do not match the corpus")
        return self

    def search_all(self, queries: dict[str, str], k: int = 100) -> Run:
        """Rank the corpus for every query by cosine similarity."""
        ids = list(queries)
        q_emb = self._encode(["query: " + queries[q] for q in ids])
        scores = q_emb @ self.doc_emb.T                        # (queries x abstracts)
        return {q: [self.doc_ids[i] for i in np.argsort(-scores[n])[:k]] for n, q in enumerate(ids)}


def reciprocal_rank_fusion(run_a: Run, run_b: Run, k: int = 60, depth: int = 100) -> Run:
    """Hybrid run: each abstract scores sum(1 / (k + rank)) over the two rankings (rank from 1)."""
    fused = {}
    for q in run_a:
        score: dict[str, float] = {}
        for ranking in (run_a[q], run_b[q]):
            for r, d in enumerate(ranking[:depth]):
                score[d] = score.get(d, 0) + 1 / (k + r + 1)
        fused[q] = sorted(score, key=score.get, reverse=True)[:depth]
    return fused
