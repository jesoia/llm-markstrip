"""Tests for evaluation metrics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from markstrip import metrics as M


def test_roc_auc_perfect_separation():
    assert M.roc_auc([5, 6, 7], [0, 1, 2]) == 1.0


def test_roc_auc_random_is_half():
    assert abs(M.roc_auc([1, 2, 3], [1, 2, 3]) - 0.5) < 1e-9


def test_tpr_at_fpr_bounds():
    v = M.tpr_at_fpr([5, 6, 7, 8], [0, 1, 2, 3], fpr=0.01)
    assert 0.0 <= v <= 1.0


def test_attack_success_rate_counts_only_removed_watermarks():
    # two were watermarked (z>4); the attack removed one of them.
    asr = M.attack_success_rate([5.0, 6.0, 1.0], [1.0, 5.0, 0.5], z_threshold=4.0)
    assert abs(asr - 0.5) < 1e-9


def test_semantic_proxy_identity_is_one():
    assert M.semantic_proxy("the quick brown fox", "the quick brown fox") == 1.0


def test_semantic_proxy_synonyms_score_high():
    s = M.semantic_proxy("the big house", "the large house")  # big~large share a group
    assert s > 0.9


def test_valid_text_ratio_penalises_heavy_deletion():
    r = M.valid_text_ratio(["a b c d e f g h i j"], ["a b"], min_keep=0.6)
    assert r == 0.0


def test_final_score_is_mean():
    assert abs(M.final_score(0.8, 0.9) - 0.85) < 1e-9


def test_false_positive_rate_and_correlations():
    fpr = M.false_positive_rate([0.5, 1.2, 4.5, -0.3], z_threshold=4.0)
    assert abs(fpr - 0.25) < 1e-9
    corr = M.metric_correlations([1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0, 1.0], n_bootstrap=200)
    assert corr["pearson_r"] < -0.99
    assert corr["spearman_rho"] < -0.99
    assert corr["kendall_tau"] < -0.99


def test_cli_compare_smoke(capsys):
    from markstrip.cli import main

    main(["compare", "--schemes", "kgw,oiu_mark", "--attacks", "swap,pbsa", "--n", "3", "--max-new-tokens", "60"])
    out = capsys.readouterr().out
    assert '"kgw"' in out and '"oiu_mark"' in out
