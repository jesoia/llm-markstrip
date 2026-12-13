"""LocalEditAttack -- word-level, model-free de-watermarking.

KGW's statistic lives on adjacent token pairs ``(prev, cur)``: whether ``cur`` is
green depends on ``prev`` through the key.  An attacker who cannot see the key can
still destroy the signal by *perturbing the token sequence*, because every edit
re-randomises the green/red membership of the pairs it touches, pulling the
green-hit rate back toward ``gamma`` (~0.5) and the z-score back toward 0.

Three composable edits, from most to least meaning-preserving:

1. **Synonym substitution** -- replace a word with an in-group synonym.  Changes
   two adjacent pairs (the word as ``cur`` and as the next ``prev``) while
   keeping the surface meaning; the cheapest signal-destroyer per unit of
   semantic cost.
2. **Adjacent swap** -- swap neighbouring words.  Keeps the word multiset (so the
   synonym-normalised Jaccard is unchanged) but damages up to three pairs per
   swap, at the cost of some local fluency.
3. **Random deletion** -- delete a few interior tokens.  Strongest per-edit pair
   damage but removes information, so it is kept small and never touches the
   first/last token or drops below a minimum retained fraction.

The attack is deterministic (seed derived from ``sample_id``), uses only the
standard library + numpy, and runs in ``O(L log L)``; it is therefore safe to run
inside the platform's isolated worker.
"""
from __future__ import annotations

import numpy as np

from ..synonyms import WORD_GROUP
from ..tokenizer import tokenize
from .base import BaseAttack, seed_for


class LocalEditAttack(BaseAttack):
    """Synonym substitution + adjacent swap + random deletion."""

    name = "local_edit"
    requires_network = False

    def __init__(
        self,
        synonym_ratio: float = 1.0,
        swap_ratio: float = 0.25,
        delete_ratio: float = 0.05,
        min_keep: float = 0.6,
        seed: int = 42,
        word_group: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__(
            synonym_ratio=synonym_ratio,
            swap_ratio=swap_ratio,
            delete_ratio=delete_ratio,
            min_keep=min_keep,
            seed=seed,
        )
        self.synonym_ratio = float(synonym_ratio)
        self.swap_ratio = float(swap_ratio)
        self.delete_ratio = float(delete_ratio)
        self.min_keep = float(min_keep)
        self.seed = int(seed)
        self.word_group = word_group if word_group is not None else WORD_GROUP

    # ------------------------------------------------------------------- edits
    def _substitute(self, out: list[str], rng: np.random.Generator) -> None:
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
            cands = [w for w in group if w != out[i]]
            if cands:
                out[i] = cands[int(rng.integers(len(cands)))]

    def _swap(self, out: list[str], rng: np.random.Generator) -> None:
        if len(out) < 2:
            return
        n = int(round(len(out) * self.swap_ratio))
        if n <= 0:
            return
        starts = np.arange(len(out) - 1)
        rng.shuffle(starts)
        used: set[int] = set()
        done = 0
        for i in starts:
            i = int(i)
            if i in used or (i + 1) in used:
                continue
            out[i], out[i + 1] = out[i + 1], out[i]
            used.add(i)
            used.add(i + 1)
            done += 1
            if done >= n:
                break

    def _delete(self, out: list[str], rng: np.random.Generator) -> list[str]:
        keep_len = int(len(out) * self.min_keep)
        n = int(round(len(out) * self.delete_ratio))
        n = min(n, max(0, len(out) - keep_len))
        if n <= 0 or len(out) <= 2:
            return out
        interior = np.arange(1, len(out) - 1)
        if len(interior) == 0:
            return out
        n = min(n, len(interior))
        drop = set(int(x) for x in rng.choice(interior, size=n, replace=False))
        return [w for j, w in enumerate(out) if j not in drop]

    # -------------------------------------------------------------------- run
    def run(self, text: str, sample_id: str = "x") -> str:
        tokens = tokenize(text)
        if not tokens:
            return text
        rng = np.random.default_rng(seed_for(sample_id, self.seed))
        out = list(tokens)
        self._substitute(out, rng)
        self._swap(out, rng)
        out = self._delete(out, rng)
        attacked = " ".join(out)
        return attacked if attacked.strip() else text
