"""Ablation attacks that isolate single word-level edits.

These exist so the benchmark can attribute de-watermarking power to each edit
type in :class:`~markstrip.attacks.local_edit.LocalEditAttack` independently.
"""
from __future__ import annotations

from .local_edit import LocalEditAttack


class SynonymSubstitution(LocalEditAttack):
    """Synonym substitution only (no swaps, no deletion)."""

    name = "synonym"

    def __init__(self, synonym_ratio: float = 1.0, seed: int = 42, **kw) -> None:
        super().__init__(
            synonym_ratio=synonym_ratio, swap_ratio=0.0, delete_ratio=0.0, seed=seed
        )


class AdjacentSwap(LocalEditAttack):
    """Adjacent word-pair swaps only."""

    name = "swap"

    def __init__(self, swap_ratio: float = 0.25, seed: int = 42, **kw) -> None:
        super().__init__(
            synonym_ratio=0.0, swap_ratio=swap_ratio, delete_ratio=0.0, seed=seed
        )


class WordDeletion(LocalEditAttack):
    """Random interior word deletion only."""

    name = "deletion"

    def __init__(self, delete_ratio: float = 0.05, seed: int = 42, **kw) -> None:
        super().__init__(
            synonym_ratio=0.0, swap_ratio=0.0, delete_ratio=delete_ratio, seed=seed
        )


class PairBreakingSynonymAttack(LocalEditAttack):
    """Pair-Breaking Synonym Attack (PBSA).

    Pushes surface-overlap gaming to its theoretical extreme: replaces all
    in-lexicon synonyms (``synonym_ratio=1.0``), deterministically swaps
    *every* disjoint adjacent pair ``(2k, 2k+1)`` so no original bigram
    survives, and deletes nothing (``delete_ratio=0.0``).

    Because the synonym-normalized word multiset and text length are preserved
    exactly, surface-overlap proxies assign a near-perfect similarity score
    (~1.0) even though word order and fluency are destroyed -- exposing a
    critical failure mode of non-semantic robustness benchmarks.
    """

    name = "pbsa"

    def __init__(self, synonym_ratio: float = 1.0, seed: int = 42, **kw) -> None:
        super().__init__(
            synonym_ratio=synonym_ratio, swap_ratio=0.5, delete_ratio=0.0, seed=seed
        )

    def _substitute(self, out: list[str], rng) -> None:
        from ..synonyms import normalize_syn

        repl_idx = [i for i, w in enumerate(out) if w in self.word_group]
        if not repl_idx:
            return
        n = int(round(len(repl_idx) * self.synonym_ratio))
        n = max(0, min(n, len(repl_idx)))
        if n == 0:
            return
        chosen = rng.choice(repl_idx, size=n, replace=False)
        for i in chosen:
            group = self.word_group[out[i]]
            head = normalize_syn([out[i]])[0]
            cands = [
                w for w in group
                if w != out[i] and "_" not in w and normalize_syn([w])[0] == head
            ]
            if cands:
                out[i] = cands[int(rng.integers(len(cands)))]

    def _swap(self, out: list[str], rng) -> None:  # noqa: ARG002
        for i in range(0, len(out) - 1, 2):
            out[i], out[i + 1] = out[i + 1], out[i]
