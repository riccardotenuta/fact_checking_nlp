"""Claim types: tokens that are likely to stay identical when a claim is translated into Italian."""

from __future__ import annotations

import re
from collections import Counter

NUMBER = re.compile(r"\d")                                    # "30%", "2-fold", "0.5 mg"
ACRONYM = re.compile(r"\b[A-Z]{2,}[0-9]*\b")                  # "HIV", "ADHD", "BRCA1"
GENE_LIKE = re.compile(r"\b[A-Za-z]+[0-9]+[A-Za-z0-9]*\b")    # "p53", "CD4", "IL6"
NEGATION = re.compile(r"\b(not|no|never|without|fails?|cannot)\b", re.I)

SURVIVING = {"number", "acronym", "gene_like"}


def tag_claim(text: str) -> set[str]:
    """Return the types of a claim; "other" if it contains none of them."""
    tags = set()
    if NUMBER.search(text):
        tags.add("number")
    if ACRONYM.search(text):
        tags.add("acronym")
    if GENE_LIKE.search(text):
        tags.add("gene_like")
    if NEGATION.search(text):
        tags.add("negation")
    return tags or {"other"}


def group_of(tags: set[str]) -> str:
    """Two groups for the analysis: claims with at least one surviving token, and the others."""
    return "surviving tokens" if SURVIVING & tags else "other"


def count_types(claims: dict[str, str]) -> Counter:
    """How many claims have each type (a claim can have several)."""
    counts = Counter()
    for text in claims.values():
        counts.update(tag_claim(text))
    return counts
