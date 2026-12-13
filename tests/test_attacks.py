"""Tests for the de-watermarking attacks and the competition entry point."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from markstrip import load_default_lm
from markstrip.attacks import build, get_attack, REGISTRY
from markstrip.attacks.local_edit import LocalEditAttack
from markstrip.tokenizer import tokenize
from markstrip.watermark import KGWWatermark

WM = KGWWatermark(load_default_lm())
SAMPLE = WM.generate("the research group analyzed thousands of samples",
                     watermarked=True, seed=3, max_new_tokens=160)


def test_registry_has_expected_attacks():
    for name in [
        "local_edit",
        "synonym",
        "swap",
        "deletion",
        "pbsa",
        "paraphrase",
        "backtranslation",
        "two_pass_repair",
    ]:
        assert name in REGISTRY
        assert get_attack(name).name == name


def test_attack_is_deterministic():
    atk = LocalEditAttack()
    assert atk(SAMPLE, "s1") == atk(SAMPLE, "s1")


def test_attack_reduces_zscore():
    z_before = WM.score(SAMPLE)
    z_after = WM.score(LocalEditAttack()(SAMPLE, "s1"))
    assert z_after < z_before


def test_synonym_only_does_not_shrink_text():
    # Synonym substitution never deletes words; a few course synonyms contain
    # underscores (e.g. "come_back") that the tokenizer later splits, so the
    # token count is >= the original but never smaller.
    atk = build("synonym")
    out = atk(SAMPLE, "s1")
    assert len(tokenize(out)) >= len(tokenize(SAMPLE))


def test_swap_preserves_word_multiset():
    atk = build("swap")
    assert sorted(tokenize(atk(SAMPLE, "s1"))) == sorted(tokenize(SAMPLE))


def test_deletion_keeps_at_least_60_percent():
    # Contract (course spec): keep_len = int(0.6 * L); never delete below it.
    atk = build("deletion", delete_ratio=0.5)
    n0 = len(tokenize(SAMPLE))
    out = atk(SAMPLE, "s1")
    assert len(tokenize(out)) >= int(0.6 * n0)


def test_empty_input_returns_input():
    assert build("local_edit")("", "s1") == ""


def test_entry_point_contract():
    atk = LocalEditAttack()
    res = atk.attack(None, {"sample_id": "s1", "watermarked_text": SAMPLE, "language": "en"})
    assert isinstance(res, dict) and isinstance(res["text"], str) and res["text"].strip()


def test_config_override_changes_behaviour():
    atk = LocalEditAttack()
    gentle = atk.attack(None, {"sample_id": "s1", "watermarked_text": SAMPLE},
                        {"swap_ratio": 0.0, "delete_ratio": 0.0})["text"]
    aggressive = atk.attack(None, {"sample_id": "s1", "watermarked_text": SAMPLE},
                            {"swap_ratio": 0.4, "delete_ratio": 0.0})["text"]
    assert gentle != aggressive


def test_pbsa_preserves_proxy_and_breaks_kgw_but_not_oiu():
    from markstrip.metrics import semantic_proxy
    from markstrip.watermark import OIUMarkWatermark

    pbsa = build("pbsa")
    out = pbsa(SAMPLE, "s1")
    # PBSA preserves synonym-normalized word multiset and length -> proxy == 1.0
    assert semantic_proxy(SAMPLE, out) > 0.99
    assert WM.score(out) < WM.score(SAMPLE)

    oiu = OIUMarkWatermark(load_default_lm(), config={"delta": 3.0})
    oiu_sample = oiu.generate("the research group analyzed thousands of samples",
                              watermarked=True, seed=3, max_new_tokens=160)
    # Synonym-free PBSA leaves OIU-Mark score identically untouched
    pbsa_nosyn = build("pbsa", synonym_ratio=0.0)
    assert abs(oiu.score(pbsa_nosyn(oiu_sample, "s1")) - oiu.score(oiu_sample)) < 1e-12


def test_two_pass_repair_reduces_surviving_bigrams():
    from markstrip.attacks.paraphrase import TwoPassRepairAttack, find_surviving_bigrams

    class _FakeLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, temperature=0.3):
            self.calls += 1
            if self.calls == 1:
                return "the city council plans a huge bridge across the wide river"
            return "municipal leaders design a massive span over the broad waterway"

    orig = "the city council plans a large bridge across the big river"
    atk = TwoPassRepairAttack(client=_FakeLLM())
    out = atk(orig, "s_repair")
    assert atk.last_stats["surviving_pass1"] > 0
    assert atk.last_stats["surviving_pass2"] == 0
    assert find_surviving_bigrams(orig, out) == []
