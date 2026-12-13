"""KGW green-list watermark: generator and model-free statistical detector.

Implements the Kirchenbauer et al. (2023) "A Watermark for Large Language
Models" green-list scheme on top of the :class:`~markstrip.bigram_lm.BigramLM`
base model.

Generation
----------
At each step, with previous token ``v_{t-1}`` as context, a pseudo-random
function keyed by ``secret_key`` picks an offset that partitions the hashed
vocabulary ``[0, V)`` into a contiguous *green* block of size ``gamma * V`` and a
*red* remainder.  Candidate next words whose id lands in the green block get a
positive logit bias ``delta`` before temperature softmax sampling.  Green tokens
are therefore systematically over-represented in watermarked text.

Detection
---------
The detector needs no model.  For every adjacent pair ``(v_{t-1}, v_t)`` it
recomputes green-list membership with the same PRF and key and counts green
hits ``g`` out of ``T`` scored tokens.  Under the null hypothesis (unbiased
text), the green-hit rate is ``gamma``, so the one-sided z-statistic

    z = (g - gamma * T) / sqrt(T * gamma * (1 - gamma))

is large for watermarked text.  ``score`` returns this z; the higher, the more
likely the text is watermarked.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .bigram_lm import BigramLM
from .tokenizer import VOCAB_SIZE, tokenize, word2id

DEFAULT_CONFIG = {
    "secret_key": 15485863,
    "gamma": 0.5,
    "delta": 1.0,
    "prefix_length": 1,
    "z_threshold": 4.0,
    "vocab_size": VOCAB_SIZE,
    "temperature": 0.8,
    "max_new_tokens": 256,
    "seed": 42,
}


def build_config(**overrides) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


class GreenListScorer:
    """Shared green-list membership test for both generation and detection."""

    def __init__(
        self,
        secret_key: int,
        gamma: float = 0.5,
        prefix_length: int = 1,
        vocab_size: int = VOCAB_SIZE,
    ) -> None:
        self.secret_key = int(secret_key)
        self.gamma = float(gamma)
        self.prefix_length = int(prefix_length)
        self.vocab_size = int(vocab_size)
        self.green_size = int(self.vocab_size * self.gamma)

    def _prf(self, prev_id: int) -> int:
        """PRF(secret_key, prev_token) -> offset in [0, V) via SHA-256."""
        h = hashlib.sha256(f"{self.secret_key}|{prev_id}".encode("utf-8")).digest()
        return int.from_bytes(h[:8], "big") % self.vocab_size

    def is_green(self, prev_token: str, cur_token: str) -> bool:
        prev_id = word2id(prev_token, self.vocab_size)
        cur_id = word2id(cur_token, self.vocab_size)
        offset = self._prf(prev_id)
        return (cur_id - offset) % self.vocab_size < self.green_size

    def score(self, text: str) -> tuple[float, int, int]:
        """Return ``(z_score, green_count, num_scored)`` for ``text``."""
        tokens = tokenize(text)
        if len(tokens) <= self.prefix_length:
            return 0.0, 0, 0
        green = 0
        for i in range(self.prefix_length, len(tokens)):
            if self.is_green(tokens[i - 1], tokens[i]):
                green += 1
        t = len(tokens) - self.prefix_length
        denom = math.sqrt(t * self.gamma * (1.0 - self.gamma))
        z = (green - self.gamma * t) / denom if denom > 0 else 0.0
        return z, green, t


class KGWWatermark:
    """KGW green-list watermark over a bigram base model."""

    def __init__(self, lm: BigramLM, config: dict | None = None) -> None:
        self.lm = lm
        self.cfg = build_config(**(config or {}))
        self.scorer = GreenListScorer(
            secret_key=self.cfg["secret_key"],
            gamma=self.cfg["gamma"],
            prefix_length=self.cfg["prefix_length"],
            vocab_size=self.cfg["vocab_size"],
        )

    # -------------------------------------------------------------- generate
    def generate(
        self,
        prompt: str,
        watermarked: bool = True,
        seed: int | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        """Continue ``prompt`` for ``max_new_tokens`` tokens.

        When ``watermarked`` is True a logit bias ``delta`` is added to green
        candidates before sampling; otherwise the text is a plain base-model
        sample.  Both paths share the same RNG seed, so the *only* difference
        between the watermarked and unwatermarked sample for a given prompt is
        the watermark bias -- any quality gap is attributable to the watermark.
        """
        rng = np.random.default_rng(self.cfg["seed"] if seed is None else seed)
        mnt = int(max_new_tokens or self.cfg["max_new_tokens"])
        tokens = tokenize(prompt) or ["the"]
        out = list(tokens)
        delta = self.cfg["delta"] if watermarked else 0.0
        temp = self.cfg["temperature"]
        for _ in range(mnt):
            prev = out[-1]
            cands = self.lm.candidates(prev)
            logits, words = [], []
            for w, cnt in cands:
                logit = math.log(cnt + 1e-12)
                if delta > 0 and self.scorer.is_green(prev, w):
                    logit += delta
                logits.append(logit / temp)
                words.append(w)
            p = np.exp(np.asarray(logits, dtype=np.float64))
            p /= p.sum()
            out.append(words[int(rng.choice(len(words), p=p))])
        return " ".join(out)

    def generate_unwatermarked(self, prompt: str, seed: int | None = None) -> str:
        return self.generate(prompt, watermarked=False, seed=seed)

    # ---------------------------------------------------------------- detect
    def score(self, text: str) -> float:
        return self.scorer.score(text)[0]

    def detect(self, text: str) -> dict:
        """Return ``{"is_watermarked": bool, "score": float}`` (score = z)."""
        z, _green, _t = self.scorer.score(text)
        return {"is_watermarked": bool(z > self.cfg["z_threshold"]), "score": float(z)}


# ------------------------------------------------------- Unigram & OIU-Mark
OIU_DEFAULT_CONFIG = {
    "secret_key": 15485863,
    "gamma": 0.5,
    "delta": 2.0,
    "z_threshold": 4.0,
    "vocab_size": VOCAB_SIZE,
    "temperature": 0.8,
    "max_new_tokens": 256,
    "seed": 42,
    "unique_only": True,
}


class UnigramScorer:
    """Context-free (fixed green-list) scorer supporting raw and unique-token z-tests.

    Unlike :class:`GreenListScorer`, a word's green-list membership depends
    *only* on the word itself and ``secret_key`` (Zhao et al., ICLR 2024).
    When ``unique_only=True`` (the **OIU-Mark** variant), each distinct word
    type is counted once so that:

    1. Adjacent-pair swaps and arbitrary word reorderings change zero scored
       units (exact order invariance);
    2. Deleting a repeated word changes zero scored units;
    3. Substituting a word with a synonym changes at most one scored unit
       (vs. two pairs for KGW);
    4. High-frequency / repeated words in natural text do not inflate the
       null variance and trigger false alarms.
    """

    def __init__(
        self,
        secret_key: int,
        gamma: float = 0.5,
        vocab_size: int = VOCAB_SIZE,
        unique_only: bool = True,
    ) -> None:
        self.secret_key = int(secret_key)
        self.gamma = float(gamma)
        self.vocab_size = int(vocab_size)
        self.green_size = int(self.vocab_size * self.gamma)
        self.unique_only = bool(unique_only)
        self._offset = self._global_offset()

    def _global_offset(self) -> int:
        h = hashlib.sha256(f"{self.secret_key}|unigram-global".encode("utf-8")).digest()
        return int.from_bytes(h[:8], "big") % self.vocab_size

    def is_green(self, cur_token: str, _prev_token: str | None = None) -> bool:
        cur_id = word2id(cur_token, self.vocab_size)
        return (cur_id - self._offset) % self.vocab_size < self.green_size

    def score(self, text: str) -> tuple[float, int, int]:
        """Return ``(z_score, green_count, num_scored)`` for ``text``."""
        tokens = tokenize(text)
        if not tokens:
            return 0.0, 0, 0
        units = list(dict.fromkeys(tokens)) if self.unique_only else tokens
        t = len(units)
        green = sum(1 for w in units if self.is_green(w))
        denom = math.sqrt(t * self.gamma * (1.0 - self.gamma))
        z = (green - self.gamma * t) / denom if denom > 0 else 0.0
        return z, green, t


class UnigramWatermark:
    """Context-free Unigram watermark (Zhao et al., ICLR 2024) on BigramLM.

    By default counts every token occurrence (``unique_only=False``) to serve
    as the direct ablation baseline against :class:`OIUMarkWatermark`.
    """

    scheme_name = "unigram"

    def __init__(self, lm: BigramLM, config: dict | None = None) -> None:
        self.lm = lm
        cfg = dict(OIU_DEFAULT_CONFIG)
        cfg["unique_only"] = False
        cfg.update({k: v for k, v in (config or {}).items() if v is not None})
        self.cfg = cfg
        self.scorer = UnigramScorer(
            secret_key=self.cfg["secret_key"],
            gamma=self.cfg["gamma"],
            vocab_size=self.cfg["vocab_size"],
            unique_only=bool(self.cfg["unique_only"]),
        )

    def generate(
        self,
        prompt: str,
        watermarked: bool = True,
        seed: int | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        rng = np.random.default_rng(self.cfg["seed"] if seed is None else seed)
        mnt = int(max_new_tokens or self.cfg["max_new_tokens"])
        tokens = tokenize(prompt) or ["the"]
        out = list(tokens)
        delta = self.cfg["delta"] if watermarked else 0.0
        temp = self.cfg["temperature"]
        for _ in range(mnt):
            prev = out[-1]
            cands = self.lm.candidates(prev)
            logits, words = [], []
            for w, cnt in cands:
                logit = math.log(cnt + 1e-12)
                if delta > 0 and self.scorer.is_green(w):
                    logit += delta
                logits.append(logit / temp)
                words.append(w)
            p = np.exp(np.asarray(logits, dtype=np.float64))
            p /= p.sum()
            out.append(words[int(rng.choice(len(words), p=p))])
        return " ".join(out)

    def generate_unwatermarked(self, prompt: str, seed: int | None = None) -> str:
        return self.generate(prompt, watermarked=False, seed=seed)

    def score(self, text: str) -> float:
        return self.scorer.score(text)[0]

    def detect(self, text: str) -> dict:
        z, _green, _t = self.scorer.score(text)
        return {"is_watermarked": bool(z > self.cfg["z_threshold"]), "score": float(z)}


class OIUMarkWatermark(UnigramWatermark):
    """Order-Invariant Unigram watermark (OIU-Mark) with unique-word counting.

    Combines a context-free fixed green list with unique-token deduplication at
    detection time, eliminating order-sensitivity and false-positive inflation
    from repeated words.
    """

    scheme_name = "oiu_mark"

    def __init__(self, lm: BigramLM, config: dict | None = None) -> None:
        cfg = dict(OIU_DEFAULT_CONFIG)
        cfg["unique_only"] = True
        cfg.update({k: v for k, v in (config or {}).items() if v is not None})
        super().__init__(lm, cfg)


WATERMARK_SCHEMES = {
    "kgw": KGWWatermark,
    "unigram": UnigramWatermark,
    "oiu_mark": OIUMarkWatermark,
}


def build_watermark(scheme: str, lm: BigramLM, config: dict | None = None):
    """Instantiate a bigram watermark scheme by name (``kgw``, ``unigram``, ``oiu_mark``)."""
    key = scheme.lower().strip()
    if key not in WATERMARK_SCHEMES:
        raise KeyError(f"unknown scheme {scheme!r}; available: {sorted(WATERMARK_SCHEMES)}")
    return WATERMARK_SCHEMES[key](lm, config=config)
