"""Deterministic word-level tokenizer and vocabulary hashing.

This module defines the word-level tokenization and the ``word -> id`` hash that
are shared by *both* the watermark generator and the watermark detector.  Keeping
a single, deterministic mapping is what makes the KGW green-list test
*reproducible without the base model*: any word -- including words that an
attacker introduces by rewriting -- is mapped into the same ``[0, VOCAB_SIZE)``
token-id space, so the detector can recompute the green-list membership of every
adjacent token pair.

The tokenizer intentionally lowercases and strips punctuation.  Word-level
tokenization (rather than BPE sub-words) is a faithful, model-free stand-in for
the "fixed vocabulary partition" used by KGW-style watermarks and is the setting
used throughout this benchmark.
"""
from __future__ import annotations

import hashlib

#: Size of the hashed token-id space.  Matches the course KGW baseline (4096).
VOCAB_SIZE = 4096

_PUNCT = ".,;:!?\"'()[]{}<>\\/|`~@#$%^&*_+=-\t\n"
_PUNCT_TRANS = str.maketrans(_PUNCT, " " * len(_PUNCT))


def tokenize(text: str) -> list[str]:
    """Split ``text`` into a list of lower-cased words, dropping punctuation.

    Examples
    --------
    >>> tokenize("The quick, brown FOX!")
    ['the', 'quick', 'brown', 'fox']
    """
    if not text:
        return []
    words = text.translate(_PUNCT_TRANS).lower().split()
    return [w for w in words if w]


def word2id(word: str, vocab_size: int = VOCAB_SIZE) -> int:
    """Deterministically hash a word to an id in ``[0, vocab_size)``.

    Uses MD5 so that the mapping is stable across processes and machines and so
    that generator and detector agree on every token id.  This is the model-free
    analogue of a fixed token-id vocabulary.
    """
    h = hashlib.md5(word.encode("utf-8"), usedforsecurity=False).hexdigest()
    return int(h[:8], 16) % vocab_size


def detokenize(tokens: list[str]) -> str:
    """Join tokens back into a single space-separated string."""
    return " ".join(tokens)
