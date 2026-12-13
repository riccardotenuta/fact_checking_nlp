"""Text normalization with spaCy, as in lesson L0.2: lowercase lemmas without stop words and punctuation."""

from __future__ import annotations

MODELS = {"en": "en_core_web_sm", "it": "it_core_news_sm"}
"""spaCy model for each language (install with: python -m spacy download <name>)."""


class TextNormalizer:
    """Turns a text into a list of normalized tokens for BM25.

    Example (English): "Metformin reduces IL-6 levels by 30%." -> ['metformin', 'reduce', 'il-6', 'level', '30']
    """

    def __init__(self, language: str = "en"):
        import spacy

        self.language = language
        self.nlp = spacy.load(MODELS[language], disable=["parser", "ner"])  # only tokens and lemmas are needed

    @staticmethod
    def _normalize(doc) -> list[str]:
        return [t.lemma_.lower() for t in doc if not (t.is_space or t.is_punct or t.is_stop)]

    def __call__(self, text: str) -> list[str]:
        """Normalize one text."""
        return self._normalize(self.nlp(text))

    def many(self, texts, batch_size: int = 200) -> list[list[str]]:
        """Normalize many texts at once (much faster than calling one by one)."""
        return [self._normalize(doc) for doc in self.nlp.pipe(texts, batch_size=batch_size)]
