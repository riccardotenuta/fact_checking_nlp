"""Verdict prediction with a pretrained NLI cross-encoder, and verdict metrics.

The verifier always reads the ORIGINAL ENGLISH claim, so differences between runs come from retrieval.
"""

from __future__ import annotations

import re

import numpy as np

LABELS = ["SUPPORT", "CONTRADICT", "NEI"]
TO_VERDICT = {"entailment": "SUPPORT", "contradiction": "CONTRADICT", "neutral": "NEI"}


def split_sentences(text: str) -> list[str]:
    """Split an abstract into sentences (after . ! ?), skipping pieces of three words or fewer."""
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) > 3]


class NLIVerifier:
    """Zero-shot NLI verifier (default: cross-encoder/nli-deberta-v3-small).

    level="abstract": the premise is the whole abstract; level="sentence": each sentence is a premise.
    The most confident entailment/contradiction over everything read gives the verdict; otherwise NEI.
    """

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small", level: str = "sentence",
                 device: str | None = None, batch_size: int | None = None, max_length: int = 512):
        from sentence_transformers import CrossEncoder

        if level not in ("abstract", "sentence"):
            raise ValueError("level must be 'abstract' or 'sentence'")
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)   # cut long inputs at 512 tokens
        self.id2label = {int(k): v.lower() for k, v in self.model.model.config.id2label.items()}
        self.level = level
        # whole abstracts are long (up to 512 tokens): small batches keep memory low on a laptop
        self.batch_size = batch_size or (8 if level == "abstract" else 32)

    def premises(self, abstract: str) -> list[str]:
        return [abstract] if self.level == "abstract" else split_sentences(abstract)

    def predict_pairs(self, pairs, corpus: dict[str, str], claims_en: dict[str, str]) -> dict:
        """Probabilities for every (claim id, abstract id) pair, computed in one batched call."""
        inputs, owner = [], []
        for q, d in pairs:
            for premise in self.premises(corpus[d]):
                inputs.append((premise, claims_en[q]))
                owner.append((q, d))
        probs = self.model.predict(inputs, apply_softmax=True, batch_size=self.batch_size, show_progress_bar=True)
        out: dict = {}
        for o, p in zip(owner, probs):
            out.setdefault(o, []).append(p)
        return out

    def verdict(self, q: str, docs: list[str], probs: dict) -> str:
        """Verdict for claim q from the abstracts `docs`, given the probabilities of predict_pairs."""
        best, best_p = "NEI", 0.0
        for d in docs:
            for p in probs.get((q, d), []):
                k = int(np.argmax(p))
                label = TO_VERDICT[self.id2label[k]]
                if label != "NEI" and p[k] > best_p:
                    best, best_p = label, p[k]
        return best


def verdict_scores(pred: dict, gold: dict, top3: dict, qrels: dict, ids: list[str]) -> dict:
    """Verdict metrics of one setup.

    macro F1 over all claims (3 classes); accuracy on the claims labelled SUPPORT/CONTRADICT, where the
    verdict needs the evidence; share of those claims with a gold abstract among the abstracts read.
    """
    from sklearn.metrics import f1_score

    decided = [q for q in ids if gold[q] != "NEI"]
    found = {q: bool(set(top3[q]) & qrels[q]) for q in ids}
    return {
        "gold in top-3 %": 100 * np.mean([found[q] for q in decided]),
        "macro F1 (300)": f1_score([gold[q] for q in ids], [pred[q] for q in ids], labels=LABELS,
                                   average="macro", zero_division=0),
        "acc S/C (188)": np.mean([pred[q] == gold[q] for q in decided]),
        "acc S/C | gold found": np.mean([pred[q] == gold[q] for q in decided if found[q]] or [np.nan]),
        "NEI predicted %": 100 * np.mean([pred[q] == "NEI" for q in ids]),
    }
