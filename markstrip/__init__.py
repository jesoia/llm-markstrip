"""MarkStrip -- a reproducible benchmark and attack toolkit for evaluating the
robustness of LLM text watermarks (KGW green-list family) against
de-watermarking attacks.

Three independent capabilities:

1. ``markstrip.watermark`` / ``markstrip.hf_watermark`` -- KGW green-list
   watermark **generation and model-free detection**, on a fast bigram base
   model or on a real Hugging Face causal LM.
2. ``markstrip.attacks`` -- a pluggable **suite of de-watermarking attacks**
   (word-level local edits and LLM paraphrase / back-translation).
3. ``markstrip.evaluate`` / ``markstrip.metrics`` / ``markstrip.report`` --
   **evaluation and reporting**: detection AUC, TPR@FPR, attack success rate,
   semantic preservation and fluency, config sweeps and figures.
"""
from __future__ import annotations

__version__ = "0.2.0"

from .bigram_lm import BigramLM, load_default_lm
from .watermark import (
    DEFAULT_CONFIG,
    OIU_DEFAULT_CONFIG,
    GreenListScorer,
    KGWWatermark,
    OIUMarkWatermark,
    UnigramScorer,
    UnigramWatermark,
    build_watermark,
)
from .tokenizer import tokenize, word2id, VOCAB_SIZE

__all__ = [
    "__version__",
    "BigramLM",
    "load_default_lm",
    "KGWWatermark",
    "UnigramWatermark",
    "OIUMarkWatermark",
    "GreenListScorer",
    "UnigramScorer",
    "build_watermark",
    "DEFAULT_CONFIG",
    "OIU_DEFAULT_CONFIG",
    "tokenize",
    "word2id",
    "VOCAB_SIZE",
]
