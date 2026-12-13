"""Full benchmark for the paper.

Experiment A (main): bigram-KGW watermark, 40 paired samples, all attacks, every
metric (detectability + semantic preservation via proxy / embedding / LLM judge
+ fluency).  Produces the main results table, per-sample records and figures.

Experiment B (cross-model): the same attacks against a *real* GPT-2 KGW
watermark, to check that the conclusions transfer from the toy base model to a
genuine LLM.

Experiment C (sweep): local-edit ratio sweep for the ASR vs. semantic-similarity
Pareto frontier.

All LLM calls (paraphrase / back-translation / judge) are cached on disk, so the
whole script is cheap to re-run and fully reproducible.

Usage:
    ARK_API_KEY=... python experiments/run_experiments.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from markstrip import load_default_lm
from markstrip.attacks import build
from markstrip.attacks.local_edit import LocalEditAttack
from markstrip.attacks.paraphrase import BackTranslationAttack, LLMParaphraseAttack
from markstrip.dataset import DEFAULT_PROMPTS, build_testset
from markstrip.evaluate import run_attack_eval
from markstrip.judge import LLMJudge
from markstrip.llm_client import LLMClient
from markstrip.metrics import EmbeddingSimilarity
from markstrip.watermark import KGWWatermark
from markstrip import report as R

RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)
EMBED_MODEL = os.environ.get("MARKSTRIP_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GPT2 = os.environ.get("MARKSTRIP_GPT2_MODEL", "gpt2")
CACHE = str(RESULTS / "llm_cache")


def attack_set(client):
    """All attacks used in the main table (name -> attack instance)."""
    return [
        ("none", _Identity()),
        ("synonym", build("synonym", synonym_ratio=1.0)),
        ("swap", build("swap", swap_ratio=0.25)),
        ("deletion", build("deletion", delete_ratio=0.15)),
        ("local_edit", LocalEditAttack(1.0, 0.25, 0.05)),
        ("local_edit_tuned", LocalEditAttack(1.0, 0.10, 0.0)),
        ("paraphrase", LLMParaphraseAttack(client=client)),
        ("backtranslation", BackTranslationAttack(client=client, pivot="French")),
    ]


class _Identity(LocalEditAttack):
    name = "none"

    def __init__(self):
        super().__init__(0.0, 0.0, 0.0)

    def run(self, text, sample_id="x"):
        return text


def run_block(wm, samples, attacks, emb, judge, lm, tag):
    results, records_by_attack, all_records = [], {}, []
    for name, atk in attacks:
        atk.name = name
        res, recs = run_attack_eval(wm, samples, atk, embed_sim=emb, judge=judge, lm=lm)
        # attach per-sample judge/embed for the proxy-vs-judge figure
        wm_texts = [s.watermarked_text for s in samples]
        at_texts = [r["attacked_text"] for r in recs]
        if judge is not None:
            js = judge.batch(wm_texts, at_texts)
            for r, j in zip(recs, js):
                r["sem_judge"] = j
                r["attack"] = name
        results.append(res)
        records_by_attack[name] = recs
        all_records.extend(recs)
        print(f"[{tag}] {name:18s} ASR={res.asr if res.asr==res.asr else float('nan'):.3f} "
              f"AUC {res.auc_before:.3f}->{res.auc_after:.3f} "
              f"proxy={res.sem_proxy:.3f} embed={res.sem_embed:.3f} judge={res.sem_judge:.3f} "
              f"PPL {res.ppl_before:.0f}->{res.ppl_after:.0f} z {res.z_wm_before:.2f}->{res.z_wm_after:.2f}",
              flush=True)
    R.save_json(results, RESULTS / f"results_{tag}.json")
    (RESULTS / f"records_{tag}.json").write_text(
        json.dumps(records_by_attack, ensure_ascii=False, indent=1), encoding="utf-8")
    (RESULTS / f"table_{tag}.md").write_text(R.results_table(results), encoding="utf-8")
    return results, records_by_attack, all_records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes for a fast dry run")
    ap.add_argument("--skip-gpt2", action="store_true")
    ap.add_argument("--skip-sweep", action="store_true")
    args = ap.parse_args()

    n = 8 if args.quick else 40
    mnt = 120 if args.quick else 160
    client = LLMClient(cache_dir=CACHE)
    judge = LLMJudge(LLMClient(cache_dir=CACHE, temperature=0.0))
    emb = EmbeddingSimilarity(EMBED_MODEL)
    lm = load_default_lm()

    # ---------------------------------------------------------- Experiment A
    print("== Experiment A: bigram-KGW ==", flush=True)
    wm = KGWWatermark(lm)
    samples = build_testset(wm, prompts=DEFAULT_PROMPTS[:n], max_new_tokens=mnt)
    resA, recsA, flatA = run_block(wm, samples, attack_set(client), emb, judge, lm, "bigram")

    # figures (Experiment A)
    attacked_only = {k: v for k, v in recsA.items() if k != "none"}
    R.fig_zscore_distributions(attacked_only, FIGS / "fig_zscore.png", z_threshold=4.0)
    R.fig_auc_bars([r for r in resA if r.attack != "none"], FIGS / "fig_auc.png")
    R.fig_pareto([r for r in resA if r.attack != "none"], FIGS / "fig_pareto_embed.png",
                 sem_key="sem_embed", score_label="embedding cosine")
    R.fig_pareto([r for r in resA if r.attack != "none"], FIGS / "fig_pareto_judge.png",
                 sem_key="sem_judge", score_label="LLM judge")
    R.fig_proxy_vs_judge([r for r in flatA if r.get("sem_judge") == r.get("sem_judge")],
                         FIGS / "fig_proxy_vs_judge.png")
    print("figures A written", flush=True)

    # ---------------------------------------------------------- Experiment B
    if not args.skip_gpt2 and Path(GPT2).exists():
        print("== Experiment B: GPT-2-KGW ==", flush=True)
        from markstrip.hf_watermark import HFKGWWatermark

        ng = 6 if args.quick else 16
        mg = 80 if args.quick else 128
        gwm = HFKGWWatermark(GPT2, device="cpu")
        gsamples = build_testset(gwm, prompts=DEFAULT_PROMPTS[:ng], max_new_tokens=mg)
        gatt = [
            ("none", _Identity()),
            ("synonym", build("synonym", synonym_ratio=1.0)),
            ("swap", build("swap", swap_ratio=0.25)),
            ("local_edit", LocalEditAttack(1.0, 0.25, 0.05)),
            ("paraphrase", LLMParaphraseAttack(client=client)),
            ("backtranslation", BackTranslationAttack(client=client, pivot="French")),
        ]
        run_block(gwm, gsamples, gatt, emb, judge, None, "gpt2")
        print("Experiment B done", flush=True)

    # ---------------------------------------------------------- Experiment C
    if not args.skip_sweep:
        print("== Experiment C: local-edit sweep ==", flush=True)
        sweep = []
        for sr in [0.0, 0.25, 0.5, 0.75, 1.0]:
            for wr in [0.0, 0.1, 0.25]:
                for dr in [0.0, 0.05]:
                    atk = LocalEditAttack(sr, wr, dr)
                    res, _ = run_attack_eval(wm, samples, atk, embed_sim=emb, lm=lm)
                    row = res.to_dict()
                    row.update(synonym_ratio=sr, swap_ratio=wr, delete_ratio=dr)
                    sweep.append(row)
                    print(f"  syn={sr} swap={wr} del={dr} ASR={res.asr:.3f} "
                          f"embed={res.sem_embed:.3f} proxy={res.sem_proxy:.3f}", flush=True)
        (RESULTS / "sweep_bigram.json").write_text(json.dumps(sweep, indent=2), encoding="utf-8")
        print("sweep written", flush=True)

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
