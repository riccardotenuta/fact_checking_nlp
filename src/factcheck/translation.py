"""Machine translation with MarianMT (opus-mt), used once to build the Italian query conditions."""

from __future__ import annotations


class Translator:
    """Translate sentences with a pretrained MarianMT model, e.g. "Helsinki-NLP/opus-mt-en-it"."""

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 16, num_beams: int = 4):
        from transformers import MarianMTModel, MarianTokenizer

        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name)
        self.device = device or "cpu"
        self.model.to(self.device)
        self.batch_size, self.num_beams = batch_size, num_beams

    def translate(self, texts: list[str]) -> list[str]:
        """Translate a list of sentences with beam search (4 beams by default)."""
        import torch

        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(texts[i:i + self.batch_size], return_tensors="pt",
                                   padding=True, truncation=True).to(self.device)
            with torch.no_grad():
                generated = self.model.generate(**batch, num_beams=self.num_beams, max_new_tokens=64)
            out += self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return out
