"""A small, CPU-only bigram language model used as the watermark base model.

Real LLM text watermarks (KGW, SynthID-Text, ...) bias the *logits* of a large
autoregressive model at generation time.  For a benchmark that must run in
seconds on a laptop with no GPU and no network, we replace the base LLM with a
bigram language model trained on a news corpus.  The watermark *mechanism*
(green-list logit bias + statistical z-test detection) is identical to the real
one; only the base model's capacity differs.  :mod:`markstrip.hf_watermark`
provides the same watermark on top of a real Hugging Face causal LM for
cross-model validation.

The model stores, for every word, a distribution over its successors
(``_trans``) plus a global unigram distribution (``_global``) used as a backoff
for unseen contexts.  This is enough to (a) provide a next-token candidate table
for watermarked sampling and (b) compute a bigram perplexity used as an
intrinsic text-quality metric.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .tokenizer import tokenize


class BigramLM:
    """Bigram language model with unigram backoff.

    Parameters
    ----------
    corpus:
        Iterable of raw text documents to train on.  May be empty when the model
        is going to be populated from a serialized file via :meth:`load`.
    min_count:
        Drop transitions / vocabulary entries observed fewer than ``min_count``
        times.
    """

    def __init__(self, corpus: list[str] | None = None, min_count: int = 1) -> None:
        self._trans: dict[str, dict[str, int]] = {}
        self._global: dict[str, int] = {}
        self._total = 0
        self._vocab: list[str] = []
        if corpus:
            self._train(corpus, min_count)

    # ------------------------------------------------------------------ train
    def _train(self, corpus: list[str], min_count: int) -> None:
        for text in corpus:
            words = tokenize(text)
            if not words:
                continue
            for w in words:
                self._global[w] = self._global.get(w, 0) + 1
                self._total += 1
            for a, b in zip(words, words[1:]):
                d = self._trans.setdefault(a, {})
                d[b] = d.get(b, 0) + 1
        self._trans = {
            a: {b: c for b, c in d.items() if c >= min_count}
            for a, d in self._trans.items()
            if d
        }
        self._global = {w: c for w, c in self._global.items() if c >= min_count}
        self._vocab = [w for w, c in self._global.items() if c >= min_count]

    # ------------------------------------------------------------- properties
    @property
    def vocab(self) -> list[str]:
        return self._vocab

    def __len__(self) -> int:
        return len(self._vocab)

    # ------------------------------------------------------------- inference
    def candidates(self, prev: str, top_k: int = 256) -> list[tuple[str, int]]:
        """Return up to ``top_k`` ``(next_word, count)`` successor candidates.

        Falls back to the global unigram distribution for contexts never seen in
        training, which guarantees that *any* prompt can be continued.
        """
        d = self._trans.get(prev)
        if d:
            return sorted(d.items(), key=lambda kv: -kv[1])[:top_k]
        return sorted(self._global.items(), key=lambda kv: -kv[1])[:top_k]

    def perplexity(self, text: str) -> float:
        """Bigram perplexity ``exp(-1/T * sum log P(w_i | w_{i-1}))``.

        Unseen transitions back off to a smoothed unigram probability so that any
        text (including adversarially rewritten text) has a finite perplexity.
        Lower is better / more fluent under this reference model.
        """
        words = tokenize(text)
        if len(words) < 2:
            return float("inf")
        logp, n = 0.0, 0
        for a, b in zip(words, words[1:]):
            d = self._trans.get(a)
            if d:
                total = sum(d.values())
                c = d.get(b, 0)
                if c > 0:
                    logp += math.log(c / total)
                    n += 1
                    continue
            g = self._global.get(b, 0)
            logp += math.log((g + 1e-9) / (self._total + 1e-9))
            n += 1
        return math.exp(-logp / n) if n else float("inf")

    # --------------------------------------------------------- serialization
    def to_dict(self) -> dict:
        return {
            "_trans": self._trans,
            "_global": self._global,
            "_total": self._total,
            "_vocab": self._vocab,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BigramLM":
        obj = cls.__new__(cls)
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj._trans = data["_trans"]
        obj._global = data["_global"]
        obj._total = data["_total"]
        obj._vocab = data["_vocab"]
        return obj


def load_default_lm() -> BigramLM:
    """Load the bundled bigram model shipped under ``data/bigram.json``."""
    here = Path(__file__).resolve().parent.parent
    return BigramLM.load(here / "data" / "bigram.json")
