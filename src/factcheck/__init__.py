"""Cross-lingual retrieval for scientific fact-checking (SciFact, English evidence, Italian claims).

Modules
-------
data            load SciFact, the four query conditions and the gold verdict labels
preprocessing   spaCy text normalization (lemmas, no stop words, no punctuation)
claim_types     tag claims by the tokens likely to survive translation
retrieval       BM25, dense (multilingual-e5) and hybrid (reciprocal rank fusion) retrievers
translation     MarianMT translation (opus-mt), used once to build the Italian conditions
evaluation      Recall@k, nDCG@k and bootstrap confidence intervals
analysis        claim-type and word-overlap analysis, failure examples, figures
verification    NLI verifier and verdict metrics
"""

from .utils import get_device

__all__ = ["get_device"]
