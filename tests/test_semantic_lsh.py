"""Tests for Sem-OIU semantic LSH channel, Stouffer combination, and adaptive repair."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from markstrip.attacks.paraphrase import (
    AdaptiveLexicalRepairAttack,
    find_surviving_content_words,
)
from markstrip.hf_watermark import canonical_surface
from markstrip.semantic_lsh import SentenceLSHScorer, split_sentences, stouffer_combine


def test_split_sentences_handles_multi_sentence_prose():
    txt = "The council approved a major budget plan. Engineers inspected the bridge yesterday! Did residents welcome the funding?"
    sents = split_sentences(txt)
    assert len(sents) == 3


def test_canonical_surface_unifies_bpe_variants():
    assert canonical_surface(" policy") == canonical_surface("Policy") == canonical_surface("policy")


def test_semantic_lsh_planes_are_orthonormal_and_calibrated():
    scorer = SentenceLSHScorer(embed_dim=64, secret_key=982451653, n_planes=2)
    gram = scorer.planes @ scorer.planes.T
    assert np.allclose(gram, np.eye(2), atol=1e-6)
    # Monte Carlo null check: isotropic Gaussian embeddings have green rate ~0.25 and unit variance
    rng = np.random.default_rng(7)
    zs = []
    for _ in range(300):
        embs = rng.standard_normal((12, 64))
        z, _, t = scorer.score_embeddings(embs)
        assert t == 12
        zs.append(z)
    assert abs(float(np.mean(zs))) < 0.2
    assert 0.80 < float(np.std(zs)) < 1.20


def test_semantic_lsh_deduplicates_near_identical_sentences():
    scorer = SentenceLSHScorer(embed_dim=16, secret_key=42, n_planes=2, dedup_cosine=0.95)
    v = np.ones(16, dtype=float)
    v /= np.linalg.norm(v)
    embs = np.stack([v] * 10, axis=0)
    _, _, t = scorer.score_embeddings(embs)
    assert t == 1


def test_stouffer_combine_preserves_unit_variance():
    rng = np.random.default_rng(123)
    z1 = rng.standard_normal(2000)
    z2 = rng.standard_normal(2000)
    fused = np.array([stouffer_combine(a, b, 0.55, 0.835) for a, b in zip(z1, z2)])
    assert abs(float(np.mean(fused))) < 0.08
    assert 0.92 < float(np.std(fused)) < 1.08


def test_adaptive_lexical_repair_reduces_both_bigrams_and_content_words():
    class _FakeLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, temperature=0.4):
            self.calls += 1
            if self.calls == 1:
                return "municipal engineers approved construction of a large bridge over the wide river"
            return "city planners authorized building a massive span above the broad waterway"

    orig = "engineers approved construction of a large bridge across the river"
    atk = AdaptiveLexicalRepairAttack(client=_FakeLLM())
    out = atk(orig, "s_lex")
    assert atk.last_stats["content_frac_p2"] < atk.last_stats["content_frac_p1"]
    assert len(find_surviving_content_words(orig, out)) == 0
