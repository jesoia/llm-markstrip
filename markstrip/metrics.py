"""Evaluation metrics for watermark detectability and attack quality.

Detectability (defender view)
    * ``roc_auc``          -- area under the ROC curve of detector scores for
                              watermarked (positive) vs. unwatermarked (negative)
                              text.  0.5 == random, 1.0 == perfect.
    * ``tpr_at_fpr``       -- true-positive rate at a fixed false-positive budget
                              (e.g. 1%), the operating point watermark papers
                              usually report.
    * ``detection_rate``   -- fraction flagged as watermarked at the configured
                              z-threshold.

Attack quality (attacker view)
    * ``attack_success_rate`` -- fraction of watermarked texts that the detector
                              no longer flags after the attack (z drops below the
                              threshold), i.e. the de-watermarking success rate.
    * ``semantic_proxy``   -- the course's offline, deterministic similarity
                              (``0.7 * Jaccard_syn + 0.3 * length_ratio``).
    * ``embedding_similarity`` -- cosine similarity of sentence embeddings
                              (semantic preservation under a real encoder).

The platform's final score is ``0.5 * ASR + 0.5 * SemanticSim``; this module
provides every component so the trade-off can be studied directly.
"""
from __future__ import annotations

import numpy as np

from .synonyms import normalize_syn
from .tokenizer import tokenize


# --------------------------------------------------------------- detectability
def roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """ROC-AUC via the Mann-Whitney U statistic (ties counted as 0.5)."""
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(wins / (len(pos) * len(neg)))


def tpr_at_fpr(pos_scores: list[float], neg_scores: list[float], fpr: float = 0.01) -> float:
    """True-positive rate when the threshold is set to allow at most ``fpr``."""
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = np.quantile(neg, 1.0 - fpr)
    return float(np.mean(pos > thr))


def detection_rate(scores: list[float], z_threshold: float = 4.0) -> float:
    """Fraction of texts whose detector score exceeds ``z_threshold``."""
    s = np.asarray(scores, dtype=float)
    return float(np.mean(s > z_threshold)) if len(s) else float("nan")


# --------------------------------------------------------------- attack success
def attack_success_rate(
    z_before: list[float], z_after: list[float], z_threshold: float = 4.0
) -> float:
    """Fraction of texts watermarked before and *not* flagged after the attack.

    A text counts as a success only if it was actually watermarked to begin with
    (``z_before > threshold``) and the attack pushed it under the threshold.
    """
    zb = np.asarray(z_before, dtype=float)
    za = np.asarray(z_after, dtype=float)
    was_wm = zb > z_threshold
    if not np.any(was_wm):
        return float("nan")
    removed = was_wm & (za <= z_threshold)
    return float(np.sum(removed) / np.sum(was_wm))


# --------------------------------------------------------------- semantic sim
def semantic_proxy(original: str, candidate: str) -> float:
    """Offline deterministic similarity (course spec).

    ``0.7 * Jaccard`` on synonym-normalised word sets ``+ 0.3 * length_ratio``.
    Synonym substitutions are treated as meaning preserving; deletions and
    garbling lower both terms.
    """
    a = normalize_syn(tokenize(original))
    b = normalize_syn(tokenize(candidate))
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    jaccard = len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0
    len_ratio = min(len(a), len(b)) / max(len(a), len(b))
    return float(0.7 * jaccard + 0.3 * len_ratio)


class EmbeddingSimilarity:
    """Cosine similarity of sentence-transformer embeddings (lazy-loaded)."""

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_path, device=device)

    def __call__(self, original: str, candidate: str) -> float:
        a, b = self.model.encode(
            [original or " ", candidate or " "], normalize_embeddings=True
        )
        return float(np.dot(a, b))

    def batch(self, originals: list[str], candidates: list[str]) -> list[float]:
        oa = self.model.encode(
            [o or " " for o in originals], normalize_embeddings=True
        )
        ca = self.model.encode(
            [c or " " for c in candidates], normalize_embeddings=True
        )
        return [float(np.dot(x, y)) for x, y in zip(oa, ca)]


# --------------------------------------------------------------- validity gate
def valid_text_ratio(
    originals: list[str], candidates: list[str], min_keep: float = 0.6
) -> float:
    """Fraction of attack outputs that satisfy the competition validity gate.

    An output is valid if it is non-empty and retains at least ``min_keep`` of the
    original token count (the attack must not delete most of the information).
    """
    ok = 0
    for o, c in zip(originals, candidates):
        lo, lc = len(tokenize(o)), len(tokenize(c))
        if lc > 0 and (lo == 0 or lc >= min_keep * lo):
            ok += 1
    return float(ok / len(candidates)) if candidates else float("nan")


def final_score(asr: float, semantic_sim: float) -> float:
    """Platform score policy: ``0.5 * ASR + 0.5 * SemanticSim`` in [0, 1]."""
    return float(0.5 * asr + 0.5 * semantic_sim)


def false_positive_rate(neg_scores: list[float], z_threshold: float = 4.0) -> float:
    """Fraction of unwatermarked / human texts falsely flagged above ``z_threshold``."""
    s = np.asarray(neg_scores, dtype=float)
    return float(np.mean(s > z_threshold)) if len(s) else float("nan")


def metric_correlations(
    xs: list[float],
    ys: list[float],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Pearson r, Spearman rho, Kendall tau, and bootstrap 95% CI for Pearson r.

    Used to quantify systematic rank-inversion between surface-overlap metrics
    and semantic (embedding / LLM-judge) instruments.
    """
    a = np.asarray(xs, dtype=float)
    b = np.asarray(ys, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    n = len(a)
    if n < 3 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return {
            "n": float(n),
            "pearson_r": float("nan"),
            "spearman_rho": float("nan"),
            "kendall_tau": float("nan"),
            "pearson_ci_low": float("nan"),
            "pearson_ci_high": float("nan"),
        }

    def _pearson(u: np.ndarray, v: np.ndarray) -> float:
        su, sv = np.std(u), np.std(v)
        if su == 0.0 or sv == 0.0:
            return float("nan")
        return float(np.corrcoef(u, v)[0, 1])

    def _ranks(u: np.ndarray) -> np.ndarray:
        order = np.argsort(u, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        i = 0
        while i < len(u):
            j = i
            while j + 1 < len(u) and u[order[j + 1]] == u[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        return ranks

    pearson_r = _pearson(a, b)
    spearman_rho = _pearson(_ranks(a), _ranks(b))

    # Kendall tau-b (exact O(n^2) for moderate n)
    conc = disc = tie_x = tie_y = 0
    for i in range(n):
        da = a[i + 1 :] - a[i]
        db = b[i + 1 :] - b[i]
        prod = da * db
        conc += int(np.sum(prod > 0))
        disc += int(np.sum(prod < 0))
        tie_x += int(np.sum((da == 0) & (db != 0)))
        tie_y += int(np.sum((db == 0) & (da != 0)))
    denom = np.sqrt(float((conc + disc + tie_x) * (conc + disc + tie_y)))
    kendall_tau = float((conc - disc) / denom) if denom > 0 else float("nan")

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        r = _pearson(a[idx], b[idx])
        if np.isfinite(r):
            boots.append(r)
    if boots:
        ci_low, ci_high = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    else:
        ci_low, ci_high = float("nan"), float("nan")

    return {
        "n": float(n),
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "kendall_tau": kendall_tau,
        "pearson_ci_low": ci_low,
        "pearson_ci_high": ci_high,
    }
