"""MarkStrip v2.0 Comprehensive Offensive-Defensive Benchmark Suite.

Runs five publication-grade experiments backing the IEEE conference paper:
  Exp 1: BigramLM 3 Defenses (KGW, Unigram-Raw, OIU-Mark) x 9 Conditions (N=40)
  Exp 2A: GPT-2 (124M) 3 Defenses x 8 Conditions (N=20, Apple MPS / CPU)
  Exp 2B: Qwen2.5-0.5B-Instruct (494M) 2 Defenses x 6 Conditions (N=20, MPS)
  Exp 3: Null Calibration & FPR Ablation (N=200 natural + N=200 repetitive)
  Exp 4: Logit-Bias delta Sweep (KGW vs. OIU-Mark) + LocalEdit Ratio Sweep
  Exp 5: Multi-Instrument Metric Correlation Statistics + 6 Publication Figures

All LLM calls (Doubao paraphrase / back-translation / two-pass repair / judge)
are cached atomically on disk in ``results/llm_cache/`` for full reproducibility.

Usage:
    set -a && source /path/to/.env && set +a
    python experiments/run_v2_suite.py
"""
from __future__ import annotations

import concurrent.futures
import gc
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from markstrip import KGWWatermark, OIUMarkWatermark, UnigramWatermark, load_default_lm
from markstrip import metrics as M
from markstrip import report as R
from markstrip.attacks import build as build_attack
from markstrip.attacks.local_edit import LocalEditAttack
from markstrip.attacks.paraphrase import (
    BackTranslationAttack,
    LLMParaphraseAttack,
    TwoPassRepairAttack,
)
from markstrip.dataset import DEFAULT_PROMPTS, Sample, build_testset
from markstrip.evaluate import EvalResult
from markstrip.judge import LLMJudge
from markstrip.llm_client import LLMClient
from markstrip.metrics import EmbeddingSimilarity

RESULTS = ROOT / "results" / "v2"
FIGS = ROOT / "figures"
CACHE = str(ROOT / "results" / "llm_cache")
EMBED_MODEL = os.environ.get("MARKSTRIP_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GPT2_PATH = os.environ.get("MARKSTRIP_GPT2_MODEL", "gpt2")
QWEN_GLOB = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*"
)

RESULTS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)


class _IdentityAttack(LocalEditAttack):
    name = "none"

    def __init__(self):
        super().__init__(0.0, 0.0, 0.0)

    def run(self, text: str, sample_id: str = "x") -> str:
        return text


def _parallel_attack(atk, samples: list[Sample], max_workers: int = 8) -> tuple[list[str], list[dict]]:
    """Run ``atk`` over ``samples``; parallelize network-bound LLM attacks."""
    if not getattr(atk, "requires_network", False):
        outs = [atk(s.watermarked_text, s.sample_id) for s in samples]
        return outs, []

    def _one(s: Sample):
        # Each worker gets a fresh lightweight wrapper sharing the same cache dir
        if isinstance(atk, TwoPassRepairAttack):
            worker = TwoPassRepairAttack(
                client=LLMClient(cache_dir=CACHE, temperature=atk.temperature),
                temperature=atk.temperature,
                max_listed_pairs=atk.max_listed_pairs,
            )
            txt = worker(s.watermarked_text, s.sample_id)
            return txt, dict(worker.last_stats)
        if isinstance(atk, BackTranslationAttack):
            worker = BackTranslationAttack(
                client=LLMClient(cache_dir=CACHE, temperature=atk.temperature),
                pivot=atk.pivot,
                temperature=atk.temperature,
            )
            return worker(s.watermarked_text, s.sample_id), {}
        if isinstance(atk, LLMParaphraseAttack):
            worker = LLMParaphraseAttack(
                client=LLMClient(cache_dir=CACHE, temperature=atk.temperature),
                temperature=atk.temperature,
            )
            return worker(s.watermarked_text, s.sample_id), {}
        return atk(s.watermarked_text, s.sample_id), {}

    outs = [""] * len(samples)
    stats: list[dict] = [{} for _ in samples]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_one, s): idx for idx, s in enumerate(samples)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            outs[idx], stats[idx] = fut.result()
    return outs, [st for st in stats if st]


def _parallel_judge(originals: list[str], candidates: list[str], max_workers: int = 8) -> list[float]:
    def _one(pair):
        o, c = pair
        if o.strip() == c.strip():
            return 1.0
        j = LLMJudge(LLMClient(cache_dir=CACHE, temperature=0.0))
        return j.score(o, c)

    scores = [float("nan")] * len(originals)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_one, (o, c)): idx for idx, (o, c) in enumerate(zip(originals, candidates))}
        for fut in concurrent.futures.as_completed(futs):
            scores[futs[fut]] = fut.result()
    return scores


def eval_defense_attack_matrix(
    wm,
    samples: list[Sample],
    attacks: list[tuple[str, object]],
    emb: EmbeddingSimilarity,
    lm,
    model_tag: str,
    defense_tag: str,
    z_threshold: float = 4.0,
) -> tuple[list[dict], dict[str, list[dict]], dict]:
    """Evaluate one defense against all attacks; also compute WM vs NW quality retention."""
    wm_texts = [s.watermarked_text for s in samples]
    nw_texts = [s.unwatermarked_text for s in samples]
    z_wm = [wm.score(t) for t in wm_texts]
    z_nw = [wm.score(t) for t in nw_texts]

    # Defense clean quality retention (WM vs NW)
    q_embed_list = emb.batch(nw_texts, wm_texts)
    q_judge_list = _parallel_judge(nw_texts, wm_texts)
    q_judge_clean = [x for x in q_judge_list if math.isfinite(x)]
    defense_meta = {
        "model": model_tag,
        "defense": defense_tag,
        "n": len(samples),
        "auc_clean": M.roc_auc(z_wm, z_nw),
        "tpr_1fpr_clean": M.tpr_at_fpr(z_wm, z_nw, 0.01),
        "det_rate_clean": M.detection_rate(z_wm, z_threshold),
        "fpr_clean": M.false_positive_rate(z_nw, z_threshold),
        "z_wm_mean": float(np.mean(z_wm)),
        "z_wm_std": float(np.std(z_wm)),
        "z_nw_mean": float(np.mean(z_nw)),
        "z_nw_std": float(np.std(z_nw)),
        "q_embed": float(np.mean(q_embed_list)),
        "q_judge": float(np.mean(q_judge_clean)) if q_judge_clean else float("nan"),
        "ppl_wm": float(np.mean([lm.perplexity(t) for t in wm_texts])) if lm is not None else float("nan"),
        "ppl_nw": float(np.mean([lm.perplexity(t) for t in nw_texts])) if lm is not None else float("nan"),
    }
    print(
        f"[{model_tag}/{defense_tag}] CLEAN: AUC={defense_meta['auc_clean']:.3f} "
        f"Det={defense_meta['det_rate_clean']:.3f} FPR={defense_meta['fpr_clean']:.3f} "
        f"z_wm={defense_meta['z_wm_mean']:.2f}±{defense_meta['z_wm_std']:.2f} "
        f"z_nw={defense_meta['z_nw_mean']:.2f} Q_emb={defense_meta['q_embed']:.3f} "
        f"Q_jdg={defense_meta['q_judge']:.3f}",
        flush=True,
    )

    rows: list[dict] = []
    recs_by_atk: dict[str, list[dict]] = {}
    for atk_name, atk in attacks:
        t0 = time.time()
        attacked, extra_stats = _parallel_attack(atk, samples)
        z_at = [wm.score(t) for t in attacked]

        res = EvalResult(attack=atk_name, config=dict(getattr(atk, "config", {})), n=len(samples))
        res.auc_before = defense_meta["auc_clean"]
        res.auc_after = M.roc_auc(z_at, z_nw)
        res.tpr_before = defense_meta["tpr_1fpr_clean"]
        res.tpr_after = M.tpr_at_fpr(z_at, z_nw, 0.01)
        res.det_rate_before = defense_meta["det_rate_clean"]
        res.det_rate_after = M.detection_rate(z_at, z_threshold)
        res.z_wm_before = defense_meta["z_wm_mean"]
        res.z_wm_after = float(np.mean(z_at))
        res.z_nw = defense_meta["z_nw_mean"]
        res.asr = M.attack_success_rate(z_wm, z_at, z_threshold)

        proxies = [M.semantic_proxy(o, a) for o, a in zip(wm_texts, attacked)]
        embeds = emb.batch(wm_texts, attacked)
        judges = _parallel_judge(wm_texts, attacked)

        res.sem_proxy = float(np.mean(proxies))
        res.sem_embed = float(np.mean(embeds))
        valid_j = [x for x in judges if math.isfinite(x)]
        res.sem_judge = float(np.mean(valid_j)) if valid_j else float("nan")
        res.valid_ratio = M.valid_text_ratio(wm_texts, attacked)
        if lm is not None:
            res.ppl_before = defense_meta["ppl_wm"]
            res.ppl_after = float(np.mean([lm.perplexity(t) for t in attacked]))

        res.final_score_proxy = M.final_score(res.asr, res.sem_proxy)
        res.final_score_embed = M.final_score(res.asr, res.sem_embed)
        res.final_score_judge = M.final_score(res.asr, res.sem_judge)

        row = res.to_dict()
        row["defense"] = defense_tag
        row["model"] = model_tag
        row["z_wm_after_std"] = float(np.std(z_at))
        # Strict platform hard-gate effective ASR (Sim_judge >= 0.85 and Valid >= 0.95)
        gate_ok = (res.sem_judge >= 0.85) and (res.valid_ratio >= 0.95)
        row["platform_gate_ok"] = bool(gate_ok)
        row["effective_asr"] = float(res.asr) if gate_ok else 0.0
        if extra_stats:
            row["repair_frac_pass1"] = float(np.mean([st["frac_pass1"] for st in extra_stats]))
            row["repair_frac_pass2"] = float(np.mean([st["frac_pass2"] for st in extra_stats]))
        rows.append(row)

        per_sample = [
            {
                "sample_id": s.sample_id,
                "model": model_tag,
                "defense": defense_tag,
                "attack": atk_name,
                "z_wm": zb,
                "z_attacked": za,
                "z_nw": zn,
                "sem_proxy": px,
                "sem_embed": em,
                "sem_judge": jd,
            }
            for s, zb, za, zn, px, em, jd in zip(samples, z_wm, z_at, z_nw, proxies, embeds, judges)
        ]
        recs_by_atk[atk_name] = per_sample

        extra_msg = ""
        if extra_stats:
            extra_msg = (
                f" bigrams={row['repair_frac_pass1']*100:.1f}%->{row['repair_frac_pass2']*100:.1f}%"
            )
        print(
            f"  [{model_tag}/{defense_tag}] {atk_name:16s} "
            f"ASR={res.asr:.3f} AUC={res.auc_after:.3f} z={res.z_wm_after:.2f} "
            f"px={res.sem_proxy:.3f} em={res.sem_embed:.3f} jd={res.sem_judge:.3f} "
            f"gate={'PASS' if gate_ok else 'FAIL'}{extra_msg} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    return rows, recs_by_atk, defense_meta


def run_fpr_ablation(lm) -> dict:
    """Exp 3: Null calibration & FPR ablation on N=200 natural and N=200 repetitive texts."""
    print("\n=== Experiment 3: Null Calibration & FPR Ablation (N=200 x 2) ===", flush=True)
    kgw = KGWWatermark(lm, config={"delta": 1.0})
    uni = UnigramWatermark(lm, config={"delta": 3.0})
    oiu = OIUMarkWatermark(lm, config={"delta": 3.0})

    # 200 natural unwatermarked texts from BigramLM (5 seeds x 40 prompts)
    natural_texts: list[str] = []
    for rep in range(5):
        for i, prompt in enumerate(DEFAULT_PROMPTS):
            seed = 1000 + rep * 100 + i
            natural_texts.append(kgw.generate(prompt, watermarked=False, seed=seed, max_new_tokens=160))

    # 200 realistic repetitive / boilerplate texts: simulate structured reports,
    # repeated entity names, and recurring boilerplate clauses (~35% phrase reuse)
    rng = np.random.default_rng(2026)
    repetitive_texts: list[str] = []
    for txt in natural_texts:
        toks = txt.split()
        # Take 40-token natural core and repeat a domain clause / entity block 3 times
        # (e.g. policy templates, financial disclosures, multi-item lists)
        core = toks[:70]
        clause_start = int(rng.integers(5, 35))
        clause = core[clause_start : clause_start + 15]
        combined = core + clause + toks[70:100] + clause + toks[100:130] + clause
        repetitive_texts.append(" ".join(combined[:160]))

    def _eval_set(texts: list[str]) -> dict:
        scores = {
            "KGW": [kgw.score(t) for t in texts],
            "Unigram-Raw": [uni.score(t) for t in texts],
            "OIU-Mark": [oiu.score(t) for t in texts],
        }
        stats = {}
        for name, vals in scores.items():
            arr = np.asarray(vals, dtype=float)
            stats[name] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "max": float(np.max(arr)),
                "q99": float(np.quantile(arr, 0.99)),
                "fpr_z4": float(np.mean(arr > 4.0)),
                "fpr_z3": float(np.mean(arr > 3.0)),
                "fp_count_z4": int(np.sum(arr > 4.0)),
            }
            print(
                f"  {name:12s} mean={stats[name]['mean']:+.2f} std={stats[name]['std']:.2f} "
                f"max={stats[name]['max']:.2f} FPR@z>4={stats[name]['fpr_z4']*100:.1f}% "
                f"({stats[name]['fp_count_z4']}/{len(texts)}) FPR@z>3={stats[name]['fpr_z3']*100:.1f}%",
                flush=True,
            )
        return {"scores": scores, "stats": stats}

    print("Natural unwatermarked (N=200):", flush=True)
    nat = _eval_set(natural_texts)
    print("Repetitive / boilerplate unwatermarked (N=200):", flush=True)
    rep = _eval_set(repetitive_texts)
    out = {"natural": nat, "repetitive": rep}
    (RESULTS / "exp3_fpr_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_delta_sweep(lm, emb: EmbeddingSimilarity) -> list[dict]:
    """Exp 4: Sweep logit bias delta for KGW vs. OIU-Mark on Bigram (N=40)."""
    print("\n=== Experiment 4: Logit-Bias delta Sweep (KGW vs. OIU-Mark) ===", flush=True)
    deltas = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    atk_le = LocalEditAttack(1.0, 0.25, 0.05)
    atk_pbsa = build_attack("pbsa")
    rows: list[dict] = []
    for scheme, cls in [("kgw", KGWWatermark), ("oiu_mark", OIUMarkWatermark)]:
        for delta in deltas:
            wm = cls(lm, config={"delta": delta})
            samples = build_testset(wm, prompts=DEFAULT_PROMPTS[:40], max_new_tokens=160)
            wm_t = [s.watermarked_text for s in samples]
            nw_t = [s.unwatermarked_text for s in samples]
            z_wm = [wm.score(t) for t in wm_t]
            z_nw = [wm.score(t) for t in nw_t]
            z_le = [wm.score(atk_le(t, s.sample_id)) for t, s in zip(wm_t, samples)]
            z_pb = [wm.score(atk_pbsa(t, s.sample_id)) for t, s in zip(wm_t, samples)]
            q_emb = float(np.mean(emb.batch(nw_t, wm_t)))
            row = {
                "scheme": scheme,
                "delta": delta,
                "auc_clean": M.roc_auc(z_wm, z_nw),
                "det_clean": M.detection_rate(z_wm, 4.0),
                "z_wm_mean": float(np.mean(z_wm)),
                "q_embed": q_emb,
                "ppl_wm": float(np.mean([lm.perplexity(t) for t in wm_t])),
                "asr_local_edit": M.attack_success_rate(z_wm, z_le, 4.0),
                "asr_pbsa": M.attack_success_rate(z_wm, z_pb, 4.0),
            }
            rows.append(row)
            print(
                f"  {scheme:9s} delta={delta:.1f} AUC={row['auc_clean']:.3f} Det={row['det_clean']:.2f} "
                f"Q_emb={row['q_embed']:.3f} PPL={row['ppl_wm']:.1f} "
                f"ASR(LE)={row['asr_local_edit']:.3f} ASR(PBSA)={row['asr_pbsa']:.3f}",
                flush=True,
            )
    (RESULTS / "exp4_delta_sweep.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main():
    t_start = time.time()
    emb = EmbeddingSimilarity(EMBED_MODEL)
    lm = load_default_lm()
    client = LLMClient(cache_dir=CACHE)

    def _bigram_attacks():
        return [
            ("none", _IdentityAttack()),
            ("synonym", build_attack("synonym", synonym_ratio=1.0)),
            ("swap", build_attack("swap", swap_ratio=0.25)),
            ("deletion", build_attack("deletion", delete_ratio=0.15)),
            ("local_edit", LocalEditAttack(1.0, 0.25, 0.05)),
            ("pbsa", build_attack("pbsa")),
            ("paraphrase", LLMParaphraseAttack(client=client)),
            ("backtranslation", BackTranslationAttack(client=client, pivot="French")),
            ("two_pass_repair", TwoPassRepairAttack(client=client)),
        ]

    # -------------------------------------------------------- Exp 1: BigramLM
    print("\n=== Experiment 1: BigramLM 3 Defenses x 9 Conditions (N=40) ===", flush=True)
    bigram_defenses = [
        ("KGW", KGWWatermark(lm, config={"delta": 1.0})),
        ("Unigram-Raw", UnigramWatermark(lm, config={"delta": 3.0})),
        ("OIU-Mark", OIUMarkWatermark(lm, config={"delta": 3.0})),
    ]
    exp1_rows, exp1_recs, exp1_meta = {}, {}, {}
    for dname, wm in bigram_defenses:
        samples = build_testset(wm, prompts=DEFAULT_PROMPTS[:40], max_new_tokens=160)
        rows, recs, meta = eval_defense_attack_matrix(
            wm, samples, _bigram_attacks(), emb, lm, "BigramLM", dname
        )
        exp1_rows[dname] = rows
        exp1_recs[dname] = recs
        exp1_meta[dname] = meta
    (RESULTS / "exp1_bigram.json").write_text(
        json.dumps({"meta": exp1_meta, "rows": exp1_rows, "records": exp1_recs}, indent=2),
        encoding="utf-8",
    )

    # -------------------------------------------------------- Exp 2A: GPT-2
    print("\n=== Experiment 2A: GPT-2 (124M) 3 Defenses x 8 Conditions (N=20) ===", flush=True)
    from markstrip.hf_watermark import HFKGWWatermark, HFOIUMarkWatermark, HFUnigramWatermark
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpt2_attacks = [
        ("none", _IdentityAttack()),
        ("synonym", build_attack("synonym", synonym_ratio=1.0)),
        ("swap", build_attack("swap", swap_ratio=0.25)),
        ("local_edit", LocalEditAttack(1.0, 0.25, 0.05)),
        ("pbsa", build_attack("pbsa")),
        ("paraphrase", LLMParaphraseAttack(client=client)),
        ("backtranslation", BackTranslationAttack(client=client, pivot="French")),
        ("two_pass_repair", TwoPassRepairAttack(client=client)),
    ]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    gpt2_tok = AutoTokenizer.from_pretrained(GPT2_PATH, local_files_only=True)
    gpt2_mod = AutoModelForCausalLM.from_pretrained(GPT2_PATH, local_files_only=True).to(dev).eval()
    gpt2_defenses = [
        ("KGW", HFKGWWatermark(GPT2_PATH, config={"gamma": 0.25, "delta": 2.0}, device=dev, shared_model=gpt2_mod, shared_tokenizer=gpt2_tok)),
        ("Unigram-Raw", HFUnigramWatermark(GPT2_PATH, config={"gamma": 0.25, "delta": 2.5}, device=dev, shared_model=gpt2_mod, shared_tokenizer=gpt2_tok)),
        ("OIU-Mark", HFOIUMarkWatermark(GPT2_PATH, config={"gamma": 0.25, "delta": 2.5}, device=dev, shared_model=gpt2_mod, shared_tokenizer=gpt2_tok)),
    ]
    exp2a_rows, exp2a_recs, exp2a_meta = {}, {}, {}
    for dname, wm in gpt2_defenses:
        samples = build_testset(wm, prompts=DEFAULT_PROMPTS[:20], max_new_tokens=128)
        rows, recs, meta = eval_defense_attack_matrix(
            wm, samples, gpt2_attacks, emb, None, "GPT-2-124M", dname
        )
        exp2a_rows[dname] = rows
        exp2a_recs[dname] = recs
        exp2a_meta[dname] = meta
    (RESULTS / "exp2a_gpt2.json").write_text(
        json.dumps({"meta": exp2a_meta, "rows": exp2a_rows, "records": exp2a_recs}, indent=2),
        encoding="utf-8",
    )
    del gpt2_mod, gpt2_tok, gpt2_defenses
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # ---------------------------------------------- Exp 2B: Qwen2.5-0.5B-Instruct
    qsnaps = glob.glob(QWEN_GLOB)
    exp2b_rows, exp2b_recs, exp2b_meta = {}, {}, {}
    if qsnaps and Path(qsnaps[0], "config.json").exists():
        print("\n=== Experiment 2B: Qwen2.5-0.5B-Instruct 2 Defenses x 6 Conditions (N=20) ===", flush=True)
        qpath = qsnaps[0]
        q_tok = AutoTokenizer.from_pretrained(qpath, local_files_only=True)
        q_mod = AutoModelForCausalLM.from_pretrained(qpath, local_files_only=True).to(dev).eval()
        q_attacks = [
            ("none", _IdentityAttack()),
            ("local_edit", LocalEditAttack(1.0, 0.25, 0.05)),
            ("pbsa", build_attack("pbsa")),
            ("paraphrase", LLMParaphraseAttack(client=client)),
            ("backtranslation", BackTranslationAttack(client=client, pivot="French")),
            ("two_pass_repair", TwoPassRepairAttack(client=client)),
        ]
        q_defenses = [
            ("KGW", HFKGWWatermark(qpath, config={"gamma": 0.25, "delta": 2.0}, device=dev, shared_model=q_mod, shared_tokenizer=q_tok)),
            ("OIU-Mark", HFOIUMarkWatermark(qpath, config={"gamma": 0.25, "delta": 2.5}, device=dev, shared_model=q_mod, shared_tokenizer=q_tok)),
        ]
        for dname, wm in q_defenses:
            samples = build_testset(wm, prompts=DEFAULT_PROMPTS[:20], max_new_tokens=128)
            rows, recs, meta = eval_defense_attack_matrix(
                wm, samples, q_attacks, emb, None, "Qwen2.5-0.5B", dname
            )
            exp2b_rows[dname] = rows
            exp2b_recs[dname] = recs
            exp2b_meta[dname] = meta
        (RESULTS / "exp2b_qwen.json").write_text(
            json.dumps({"meta": exp2b_meta, "rows": exp2b_rows, "records": exp2b_recs}, indent=2),
            encoding="utf-8",
        )
        del q_mod, q_tok, q_defenses
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # -------------------------------------------------------- Exp 3 & Exp 4
    exp3 = run_fpr_ablation(lm)
    exp4 = run_delta_sweep(lm, emb)

    # -------------------------------------------------------- Exp 5: Correlations & Figures
    print("\n=== Experiment 5: Metric Mis-Ranking Statistics & Figures ===", flush=True)
    def _collect_attacked(recs_nested: dict) -> list[dict]:
        flat = []
        for _dname, amap in recs_nested.items():
            for aname, rlist in amap.items():
                if aname != "none":
                    flat.extend(rlist)
        return flat

    recs_bigram_kgw = [r for a, rl in exp1_recs["KGW"].items() if a != "none" for r in rl]
    recs_bigram_all = _collect_attacked(exp1_recs)
    recs_gpt2_all = _collect_attacked(exp2a_recs)
    recs_qwen_all = _collect_attacked(exp2b_recs)
    recs_pooled = recs_bigram_all + recs_gpt2_all + recs_qwen_all

    def _corr_bundle(recs: list[dict]) -> dict:
        px = [r["sem_proxy"] for r in recs]
        em = [r["sem_embed"] for r in recs]
        jd = [r["sem_judge"] for r in recs]
        return {
            "proxy_vs_judge": M.metric_correlations(px, jd),
            "embed_vs_judge": M.metric_correlations(em, jd),
            "proxy_vs_embed": M.metric_correlations(px, em),
        }

    corr_summary = {
        "bigram_kgw": _corr_bundle(recs_bigram_kgw),
        "bigram_all": _corr_bundle(recs_bigram_all),
        "gpt2_all": _corr_bundle(recs_gpt2_all),
        "qwen_all": _corr_bundle(recs_qwen_all) if recs_qwen_all else {},
        "pooled_all": _corr_bundle(recs_pooled),
    }
    (RESULTS / "exp5_correlations.json").write_text(json.dumps(corr_summary, indent=2), encoding="utf-8")
    for k, v in corr_summary.items():
        if v:
            pj = v["proxy_vs_judge"]
            ej = v["embed_vs_judge"]
            print(
                f"  {k:12s} (n={int(pj['n']):4d}): "
                f"Proxy-Judge r={pj['pearson_r']:+.3f} [{pj['pearson_ci_low']:+.3f},{pj['pearson_ci_high']:+.3f}] "
                f"rho={pj['spearman_rho']:+.3f} tau={pj['kendall_tau']:+.3f} | "
                f"Embed-Judge r={ej['pearson_r']:+.3f}",
                flush=True,
            )

    # Generate all 6 publication-grade figures
    pretty_atk = {
        "synonym": "Synonym",
        "swap": "Swap",
        "deletion": "Deletion",
        "local_edit": "LocalEdit",
        "pbsa": "PBSA",
        "paraphrase": "Paraphrase",
        "backtranslation": "Back-tr.",
        "two_pass_repair": "2-Pass Repair",
    }

    def _to_asr_map(rows_by_def, order):
        out = {}
        for dname, rlist in rows_by_def.items():
            by_a = {r["attack"]: r["asr"] for r in rlist}
            out[dname] = {pretty_atk[a]: by_a[a] for a in order if a in by_a}
        return out

    heatmap_data = {
        "BigramLM (N=40)": _to_asr_map(
            exp1_rows, ["synonym", "swap", "deletion", "local_edit", "pbsa", "paraphrase", "backtranslation", "two_pass_repair"]
        ),
        "GPT-2 124M (N=20)": _to_asr_map(
            exp2a_rows, ["synonym", "swap", "local_edit", "pbsa", "paraphrase", "backtranslation", "two_pass_repair"]
        ),
    }
    if exp2b_rows:
        heatmap_data["Qwen2.5-0.5B (N=20)"] = _to_asr_map(
            exp2b_rows, ["local_edit", "pbsa", "paraphrase", "backtranslation", "two_pass_repair"]
        )

    R.fig_defense_heatmap(heatmap_data, FIGS / "fig_v2_heatmap.png")
    R.fig_zscore_comparison(
        exp1_recs["KGW"],
        exp1_recs["OIU-Mark"],
        FIGS / "fig_v2_zscore.png",
        attacks_order=["synonym", "swap", "deletion", "local_edit", "pbsa", "paraphrase", "backtranslation", "two_pass_repair"],
    )
    sweep_path = ROOT / "results" / "sweep_bigram.json"
    sweep_rows = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else None
    R.fig_pareto_dual(exp1_rows["KGW"], exp1_rows["OIU-Mark"], sweep_rows, FIGS / "fig_v2_pareto.png")
    R.fig_metric_misranking_panel(
        recs_bigram_kgw,
        exp1_rows["KGW"],
        corr_summary["bigram_kgw"]["proxy_vs_judge"],
        FIGS / "fig_v2_metric_gap.png",
    )
    R.fig_fpr_ablation(
        exp3["natural"]["scores"],
        exp3["repetitive"]["scores"],
        FIGS / "fig_v2_fpr_ablation.png",
    )
    R.fig_delta_tradeoff(exp4, FIGS / "fig_v2_delta_sweep.png")

    print(f"\nALL V2 EXPERIMENTS AND FIGURES DONE in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
