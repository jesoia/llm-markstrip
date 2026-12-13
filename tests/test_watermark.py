"""Tests for the KGW watermark generator and detector."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from markstrip import load_default_lm
from markstrip.tokenizer import VOCAB_SIZE, tokenize, word2id
from markstrip.watermark import GreenListScorer, KGWWatermark


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("The quick, brown FOX!") == ["the", "quick", "brown", "fox"]
    assert tokenize("") == []
    assert tokenize("   ") == []


def test_word2id_is_deterministic_and_in_range():
    a, b = word2id("hello"), word2id("hello")
    assert a == b
    assert 0 <= a < VOCAB_SIZE


def test_greenlist_membership_is_symmetric_across_instances():
    s1 = GreenListScorer(secret_key=123, gamma=0.5)
    s2 = GreenListScorer(secret_key=123, gamma=0.5)
    assert s1.is_green("the", "dog") == s2.is_green("the", "dog")
    # A different key should (usually) change membership for some pair.
    s3 = GreenListScorer(secret_key=999, gamma=0.5)
    diffs = sum(s1.is_green("the", w) != s3.is_green("the", w)
                for w in ["dog", "cat", "house", "run", "blue", "seven", "idea", "water"])
    assert diffs > 0


def test_watermarked_text_scores_higher_than_unwatermarked():
    wm = KGWWatermark(load_default_lm())
    zs_wm, zs_nw = [], []
    for seed in range(6):
        p = "the government announced a new policy"
        zs_wm.append(wm.score(wm.generate(p, watermarked=True, seed=seed, max_new_tokens=120)))
        zs_nw.append(wm.score(wm.generate(p, watermarked=False, seed=seed, max_new_tokens=120)))
    assert sum(zs_wm) / len(zs_wm) > sum(zs_nw) / len(zs_nw) + 2.0


def test_detect_flags_watermark():
    wm = KGWWatermark(load_default_lm())
    txt = wm.generate("scientists have discovered that", watermarked=True, seed=1, max_new_tokens=160)
    assert wm.detect(txt)["is_watermarked"] is True


def test_generation_is_reproducible():
    wm = KGWWatermark(load_default_lm())
    a = wm.generate("the city council approved", watermarked=True, seed=7, max_new_tokens=80)
    b = wm.generate("the city council approved", watermarked=True, seed=7, max_new_tokens=80)
    assert a == b


def test_oiu_mark_is_exact_order_invariant():
    from markstrip.attacks import build
    from markstrip.watermark import OIUMarkWatermark

    wm = OIUMarkWatermark(load_default_lm(), config={"delta": 3.0})
    txt = wm.generate("the government announced a new policy", watermarked=True, seed=5, max_new_tokens=140)
    z_orig = wm.score(txt)
    assert z_orig > 4.0
    swapped = build("swap", swap_ratio=0.5)(txt, "s5")
    assert abs(wm.score(swapped) - z_orig) < 1e-12


def test_oiu_mark_invariant_to_repeated_word_deletion():
    from markstrip.watermark import UnigramScorer

    scorer = UnigramScorer(secret_key=15485863, gamma=0.5, unique_only=True)
    text_a = "city plans large bridge city plans bridge project"
    text_b = "city plans large bridge project"
    assert scorer.score(text_a) == scorer.score(text_b)


def test_oiu_mark_eliminates_repetitive_false_positive_inflation():
    from markstrip.watermark import UnigramScorer

    raw = UnigramScorer(secret_key=15485863, gamma=0.5, unique_only=False)
    oiu = UnigramScorer(secret_key=15485863, gamma=0.5, unique_only=True)
    # Find a single green token and repeat it 60 times (extreme repetition stress test)
    green_word = next(w for w in ["bridge", "council", "policy", "market", "energy", "system"] if raw.is_green(w))
    rep_text = " ".join([green_word] * 60)
    z_raw, _, _ = raw.score(rep_text)
    z_oiu, _, _ = oiu.score(rep_text)
    assert z_raw > 6.0
    assert z_oiu < 2.0


def test_build_watermark_factory():
    from markstrip.watermark import build_watermark

    lm = load_default_lm()
    for scheme in ("kgw", "unigram", "oiu_mark"):
        wm = build_watermark(scheme, lm)
        txt = wm.generate("scientists have discovered that", watermarked=True, seed=2, max_new_tokens=80)
        assert isinstance(wm.detect(txt)["score"], float)
