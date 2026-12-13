"""Sentence-level Centered Multi-Hyperplane LSH watermarking (Semantic Channel).

Implements the semantic channel of **Sem-OIU** (Dual-Channel Lexical + Semantic
Watermarking):

1. **Anisotropy centering**: Raw transformer sentence embeddings lie in a narrow
   cone; subtracting the corpus mean vector ``mu`` and re-normalizing maps
   embeddings isotropically onto the unit sphere ``S^{d-1}``, restoring exact
   ``P(r^T e > 0) = 0.5`` under the null hypothesis ``H_0``.
2. **Orthogonal multi-hyperplane LSH**: Generates ``n_planes`` orthonormal
   secret vectors ``R in R^{B x d}`` deterministically from ``secret_key`` via
   SHA-256 + QR orthogonalization.  A sentence is *semantically green* iff
   ``r_j^T e_tilde > 0`` for every ``j = 1..B``, yielding exact null green rate
   ``gamma_sem = 2^{-B}`` (e.g. 0.25 for ``B=2``).
3. **Margin-maximizing rejection sampling**: During generation, among ``K``
   candidate continuations that fall in the green region, choosing the one with
   maximum margin ``min_j (r_j^T e_tilde)`` maximizes survival under
   meaning-preserving paraphrasing (by Goemans-Williamson hyperplane geometry,
   ``P[sign preserved] = 1 - theta / pi``) without altering the null
   distribution of the binary detector.
4. **Exact Stouffer combination**: Combines lexical ``z_lex`` and semantic
   ``z_sem`` as ``(w_lex * z_lex + w_sem * z_sem) / sqrt(w_lex^2 + w_sem^2)``,
   which remains exact ``N(0, 1)`` under ``H_0`` for independent keys.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Callable

import numpy as np


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|(?<=[.!?])\n+|\n{2,}")


def split_sentences(text: str, min_words: int = 4) -> list[str]:
    """Split ``text`` into clean sentence units for semantic LSH scoring."""
    if not text or not text.strip():
        return []
    raw_parts = _SENT_SPLIT_RE.split(text.strip())
    sents = [p.strip() for p in raw_parts if len(p.strip().split()) >= min_words]
    if not sents:
        # Fallback: split by punctuation or fixed word chunks if punctuation is absent
        alt = [p.strip() for p in re.split(r"[.!?]+", text.strip()) if len(p.strip().split()) >= min_words]
        if alt:
            return alt
        words = text.strip().split()
        if len(words) >= min_words:
            chunk = max(12, min(25, len(words) // 4 or len(words)))
            return [" ".join(words[i : i + chunk]) for i in range(0, len(words), chunk) if len(words[i : i + chunk]) >= min_words]
    return sents


def stouffer_combine(
    z_lex: float,
    z_sem: float,
    w_lex: float = 0.55,
    w_sem: float = 0.835,
) -> float:
    """Weighted Stouffer z-combination preserving unit variance under H_0."""
    denom = math.sqrt(w_lex * w_lex + w_sem * w_sem)
    if denom <= 0.0:
        return 0.0
    return float((w_lex * z_lex + w_sem * z_sem) / denom)


class SentenceLSHScorer:
    """Secret-keyed centered multi-hyperplane LSH scorer over sentence embeddings."""

    def __init__(
        self,
        embed_dim: int,
        secret_key: int = 982451653,
        n_planes: int = 2,
        corpus_mean: np.ndarray | None = None,
        dedup_cosine: float = 0.96,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.secret_key = int(secret_key)
        self.n_planes = int(n_planes)
        self.gamma = float(0.5 ** self.n_planes)
        self.dedup_cosine = float(dedup_cosine)
        self.corpus_mean = (
            np.asarray(corpus_mean, dtype=np.float64).reshape(-1)
            if corpus_mean is not None
            else np.zeros(self.embed_dim, dtype=np.float64)
        )
        self.planes = self._build_orthogonal_planes()

    def _build_orthogonal_planes(self) -> np.ndarray:
        """Deterministically sample ``n_planes`` orthonormal vectors in R^d."""
        digest = hashlib.sha256(f"{self.secret_key}|sem-lsh-planes".encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big") % (2**32)
        rng = np.random.default_rng(seed)
        mat = rng.standard_normal((self.embed_dim, self.n_planes))
        q, _ = np.linalg.qr(mat)
        return q.T.astype(np.float64)  # shape: (n_planes, embed_dim)

    def set_corpus_mean(self, embeddings: np.ndarray) -> None:
        """Calibrate isotropy by storing the mean embedding of unwatermarked sentences."""
        arr = np.asarray(embeddings, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] > 0:
            self.corpus_mean = np.mean(arr, axis=0)

    def center_and_normalize(self, embeddings: np.ndarray) -> np.ndarray:
        arr = np.asarray(embeddings, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        centered = arr - self.corpus_mean[None, :]
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        out = centered / norms
        return out[0] if single else out

    def margins(self, embeddings: np.ndarray) -> np.ndarray:
        """Return signed min-margin ``min_j (r_j^T e_tilde)`` for each embedding.

        A positive margin means the sentence lies strictly inside the green
        semantic region; larger margins indicate greater distance from every
        decision hyperplane (higher paraphrase robustness).
        """
        normed = self.center_and_normalize(embeddings)
        if normed.ndim == 1:
            normed = normed[None, :]
        projs = normed @ self.planes.T  # (N, n_planes)
        return np.min(projs, axis=1)

    def is_green(self, embedding: np.ndarray) -> bool:
        return bool(self.margins(embedding)[0] > 0.0)

    def score_embeddings(self, embeddings: np.ndarray) -> tuple[float, int, int]:
        """Compute ``(z_sem, green_count, num_unique_sentences)`` with near-duplicate dedup."""
        arr = np.asarray(embeddings, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return 0.0, 0, 0
        normed = self.center_and_normalize(arr)
        # Deduplicate near-identical sentences so repeated boilerplate cannot inflate z_sem
        kept: list[np.ndarray] = []
        for vec in normed:
            if any(float(np.dot(vec, prev)) >= self.dedup_cosine for prev in kept):
                continue
            kept.append(vec)
        if not kept:
            return 0.0, 0, 0
        mat = np.stack(kept, axis=0)
        m = np.min(mat @ self.planes.T, axis=1)
        green = int(np.sum(m > 0.0))
        t = len(kept)
        denom = math.sqrt(t * self.gamma * (1.0 - self.gamma))
        z = (green - self.gamma * t) / denom if denom > 0 else 0.0
        return float(z), green, t

    def score_text(self, text: str, encode_fn: Callable[[list[str]], np.ndarray]) -> tuple[float, int, int]:
        sents = split_sentences(text)
        if not sents:
            return 0.0, 0, 0
        embs = encode_fn(sents)
        return self.score_embeddings(embs)


class Qwen3Embedder:
    """Dense sentence embedder for Qwen3-Embedding-0.6B (last-token pooling, L2-normalized)."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        max_length: int = 512,
        revision: str = "main",
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.max_length = int(max_length)
        self.tok = AutoTokenizer.from_pretrained(
            model_path, revision=revision, padding_side="left", local_files_only=True
        )
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = (
            AutoModel.from_pretrained(
                model_path, revision=revision, dtype=dtype, local_files_only=True
            )
            .to(device)
            .eval()
        )
        self.embed_dim = int(self.model.config.hidden_size)

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        torch = self.torch
        if not texts:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        outs = []
        clean_texts = [t if (t and t.strip()) else " " for t in texts]
        with torch.no_grad():
            for i in range(0, len(clean_texts), batch_size):
                batch = clean_texts[i : i + batch_size]
                enc = self.tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**enc).last_hidden_state
                # Left-padded last-token pooling (official Qwen3-Embedding pooling)
                vec = hidden[:, -1, :].float()
                vec = torch.nn.functional.normalize(vec, p=2, dim=-1)
                outs.append(vec.cpu().numpy())
        return np.concatenate(outs, axis=0)

    def similarity_batch(self, originals: list[str], candidates: list[str]) -> list[float]:
        ea = self.encode(originals)
        eb = self.encode(candidates)
        return [float(np.dot(x, y)) for x, y in zip(ea, eb)]

