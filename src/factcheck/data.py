"""Data loading: SciFact (BEIR format), the four query conditions and the gold verdict labels."""

from __future__ import annotations

import json
import os
import tarfile
import urllib.request
from dataclasses import dataclass

import pandas as pd

CONDITIONS = ["EN", "IT-MT", "IT", "IT2EN"]
"""Query conditions: original English, raw machine translation, post-edited Italian, back-translated."""

SCIFACT_RELEASE = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"


@dataclass
class SciFact:
    """SciFact test set in BEIR format.

    Attributes
    ----------
    corpus : abstract id -> "title. abstract text" (5,183 abstracts)
    queries : claim id -> English claim (all 1,109 claims)
    qrels : claim id -> set of gold abstract ids, for the 300 test claims
    """

    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, set[str]]

    @property
    def test_ids(self) -> list[str]:
        """The 300 test claim ids, in the fixed order used everywhere (bootstrap resamples by position)."""
        return list(self.qrels)


def load_scifact() -> SciFact:
    """Download SciFact from the Hugging Face copies of BEIR and return the test set."""
    from datasets import load_dataset

    corpus_ds = load_dataset("BeIR/scifact", "corpus")["corpus"]
    queries_ds = load_dataset("BeIR/scifact", "queries")["queries"]
    qrels_ds = load_dataset("BeIR/scifact-qrels")["test"]

    corpus = {str(d["_id"]): d["title"] + ". " + d["text"] for d in corpus_ds}
    queries = {str(d["_id"]): d["text"] for d in queries_ds}
    qrels: dict[str, set[str]] = {}
    for row in qrels_ds:
        qrels.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))
    return SciFact(corpus, queries, qrels)


def load_conditions(path: str, ids: list[str]) -> dict[str, dict[str, str]]:
    """Read the four query conditions from the Excel file built in scripts/translate_claims.py.

    Returns condition -> {claim id -> claim text}. Checks that the file covers exactly `ids`.
    """
    table = pd.read_excel(path, dtype={"id": str})
    claims = {c: dict(zip(table["id"], table[c])) for c in CONDITIONS}
    if set(claims["IT"]) != set(ids):
        raise ValueError("the claims file does not contain exactly the test claims")
    return claims


def load_gold_labels(ids: list[str], cache_dir: str = "cache") -> dict[str, str]:
    """Gold verdict of each test claim from the original SciFact release: SUPPORT, CONTRADICT or NEI.

    BEIR's test claims are SciFact's dev claims (same ids). A claim without evidence is NEI;
    otherwise its label is the most frequent label of its evidence (almost always a single one).
    """
    folder = os.path.join(cache_dir, "scifact_orig")
    if not os.path.exists(folder):
        os.makedirs(cache_dir, exist_ok=True)
        archive = os.path.join(cache_dir, "scifact_data.tar.gz")
        urllib.request.urlretrieve(SCIFACT_RELEASE, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter="data")

    labels: dict[str, str] = {}
    for root, _, files in os.walk(folder):
        if "claims_dev.jsonl" in files:
            with open(os.path.join(root, "claims_dev.jsonl"), encoding="utf-8") as f:
                for line in f:
                    claim = json.loads(line)
                    found = [s["label"] for ev in claim["evidence"].values() for s in ev]
                    labels[str(claim["id"])] = max(set(found), key=found.count) if found else "NEI"
    return {q: labels[q] for q in ids}
