"""Example third-party integration: automated watermark robustness CI check.

Demonstrates how external software (e.g., an AI-governance audit pipeline or
benchmark runner) can import ``markstrip`` as a library to compare candidate
watermarking defenses (KGW vs. OIU-Mark) against standard and adversarial
de-watermarking attacks without any GPU or external API dependency.

Usage:
    python examples/third_party_pipeline.py --n 12
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from markstrip import build_watermark, load_default_lm
from markstrip.attacks import build as build_attack
from markstrip.dataset import DEFAULT_PROMPTS, build_testset
from markstrip.evaluate import run_attack_eval


def run_audit(n: int = 12, max_new_tokens: int = 140) -> dict:
    """Run an offline attack-defense robustness regression check."""
    lm = load_default_lm()
    defenses = [
        ("kgw", {"delta": 1.0}),
        ("unigram", {"delta": 2.0}),
        ("oiu_mark", {"delta": 2.0}),
    ]
    attack_names = ["synonym", "swap", "local_edit", "pbsa"]
    report: dict[str, dict] = {}
    for scheme, cfg in defenses:
        wm = build_watermark(scheme, lm, config=cfg)
        samples = build_testset(wm, prompts=DEFAULT_PROMPTS[:n], max_new_tokens=max_new_tokens)
        report[scheme] = {}
        for atk_name in attack_names:
            res, _ = run_attack_eval(wm, samples, build_attack(atk_name), lm=lm)
            report[scheme][atk_name] = {
                "auc_before": round(res.auc_before, 4),
                "auc_after": round(res.auc_after, 4),
                "asr": round(res.asr, 4),
                "z_before": round(res.z_wm_before, 2),
                "z_after": round(res.z_wm_after, 2),
                "sem_proxy": round(res.sem_proxy, 4),
            }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=140)
    args = ap.parse_args()
    out = run_audit(n=args.n, max_new_tokens=args.max_new_tokens)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
