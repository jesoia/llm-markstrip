"""MarkStrip v2.1 RTX-4090 Research Benchmark Suite (Qwen3-4B + Qwen3-Embedding-0.6B).

Executes on the 48 GB RTX 4090 server:
  Exp 4090-A: 4 Defenses (KGW, Unigram-Raw, Canonical OIU-Mark, Sem-OIU)
              x 9 Conditions (Clean + 8 Attacks including PBSA, Two-Pass
              Bigram-Repair, and Two-Pass Adaptive Lexical-Repair) on
              Qwen3-4B-Instruct-2507 (N=30 prompts x 180 tokens).
              Evaluated with:
                - Surface Proxy
                - Qwen3-Embedding-0.6B cosine (1024-dim)
                - Cloud Doubao LLM-as-a-Judge
                - Local Independent Qwen3-4B LLM-as-a-Judge
                - True Neural Perplexity (Qwen3-4B)
                - Standalone Neural Fluency Quality Retention (WM vs NW)
  Exp 4090-B: Neural Null Calibration & FPR Ablation (N=100 natural + N=100
              repetitive Qwen3-4B unwatermarked texts across all 4 defenses).
  Exp 4090-C: BPE Canonicalization Ablation (Raw-BPE OIU-Mark vs Canonical
              OIU-Mark under swap & PBSA on Qwen3-4B-Instruct-2507).

Usage (on CUDA GPU):
    ARK_API_KEY=... python -u experiments/run_4090_suite.py
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from markstrip import metrics as M
from markstrip.attacks import build as build_attack
from markstrip.attacks.local_edit import LocalEditAttack
from markstrip.attacks.paraphrase import (
    AdaptiveLexicalRepairAttack,
    BackTranslationAttack,
    LLMParaphraseAttack,
    TwoPassRepairAttack,
)
from markstrip.dataset import DEFAULT_PROMPTS, Sample
from markstrip.evaluate import EvalResult
from markstrip.hf_watermark import (
    HFKGWWatermark,
    HFOIUMarkWatermark,
    HFSemOIUWatermark,
    HFUnigramWatermark,
    compute_neural_ppl,
)
from markstrip.judge import LLMJudge, LocalHFJudge
from markstrip.llm_client import LLMClient
from markstrip.semantic_lsh import Qwen3Embedder, split_sentences

QWEN4B_PATH = os.environ.get("MARKSTRIP_QWEN_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
QWEN_EMB_PATH = os.environ.get("MARKSTRIP_QWEN_EMB_MODEL", "Qwen/Qwen3-Embedding-0.6B")
OUT_DIR = ROOT / "results" / "v2_4090"
CACHE = str(ROOT / "results" / "llm_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)


class _Identity(LocalEditAttack):
    name = "none"

    def __init__(self):
        super().__init__(0.0, 0.0, 0.0)

    def run(self, text: str, sample_id: str = "x") -> str:
        return text


def _parallel_attack(atk, samples: list[Sample], max_workers: int = 8) -> tuple[list[str], list[dict]]:
    if not getattr(atk, "requires_network", False):
        return [atk(s.watermarked_text, s.sample_id) for s in samples], []

    def _one(s: Sample):
        if isinstance(atk, AdaptiveLexicalRepairAttack):
            w = AdaptiveLexicalRepairAttack(
                client=LLMClient(cache_dir=CACHE, temperature=atk.temperature),
                temperature=atk.temperature,
                max_listed_pairs=atk.max_listed_pairs,
                max_listed_words=atk.max_listed_words,
            )
            return w(s.watermarked_text, s.sample_id), dict(w.last_stats)
        if isinstance(atk, TwoPassRepairAttack):
            w = TwoPassRepairAttack(
                client=LLMClient(cache_dir=CACHE, temperature=atk.temperature),
                temperature=atk.temperature,
                max_listed_pairs=atk.max_listed_pairs,
            )
            return w(s.watermarked_text, s.sample_id), dict(w.last_stats)
        if isinstance(atk, BackTranslationAttack):
            w = BackTranslationAttack(
                client=LLMClient(cache_dir=CACHE, temperature=atk.temperature),
                pivot=atk.pivot,
                temperature=atk.temperature,
            )
            return w(s.watermarked_text, s.sample_id), {}
        if isinstance(atk, LLMParaphraseAttack):
            w = LLMParaphraseAttack(
                client=LLMClient(cache_dir=CACHE, temperature=atk.temperature),
                temperature=atk.temperature,
            )
            return w(s.watermarked_text, s.sample_id), {}
        return atk(s.watermarked_text, s.sample_id), {}

    outs = [""] * len(samples)
    stats: list[dict] = [{} for _ in samples]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_one, s): i for i, s in enumerate(samples)}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            outs[i], stats[i] = fut.result()
    return outs, [st for st in stats if st]


def _parallel_doubao_judge(originals: list[str], candidates: list[str], max_workers: int = 8) -> list[float]:
    def _one(pair):
        o, c = pair
        if o.strip() == c.strip():
            return 1.0
        return LLMJudge(LLMClient(cache_dir=CACHE, temperature=0.0)).score(o, c)

    scores = [float("nan")] * len(originals)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_one, (o, c)): i for i, (o, c) in enumerate(zip(originals, candidates))}
        for fut in concurrent.futures.as_completed(futs):
            scores[futs[fut]] = fut.result()
    return scores


def _build_samples(wm, nw_cache: list[str], prompts: list[str], max_new_tokens: int, seed: int = 42) -> list[Sample]:
    if isinstance(wm, HFSemOIUWatermark):
        wm_texts = [
            wm.generate(p, watermarked=True, seed=seed + i, max_new_tokens=max_new_tokens)
            for i, p in enumerate(prompts)
        ]
    else:
        wm_texts = wm.generate_batch(
            prompts,
            watermarked=True,
            seeds=[seed + i for i in range(len(prompts))],
            max_new_tokens=max_new_tokens,
            batch_size=15,
        )
    return [Sample(f"q{i:03d}", p, w, nw_cache[i]) for i, (p, w) in enumerate(zip(prompts, wm_texts))]


def main() -> None:
    t_all = time.time()
    n_main = 30
    max_toks = 180
    prompts = DEFAULT_PROMPTS[:n_main]

    print("Loading Qwen3-4B-Instruct-2507 and Qwen3-Embedding-0.6B on RTX 4090...", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN4B_PATH, local_files_only=True)
    mod = AutoModelForCausalLM.from_pretrained(
        QWEN4B_PATH, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    ).eval()
    embedder = Qwen3Embedder(QWEN_EMB_PATH, device="cuda")
    local_judge = LocalHFJudge(mod, tok, device="cuda")
    print(f"Models loaded in {time.time()-t_all:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # 1. Calibrate Sem-OIU corpus_mean on 20 disjoint unwatermarked passages (zero leakage)
    print("\n=== Step 0: Calibrating Sem-OIU Isotropy Mean (20 disjoint passages) ===", flush=True)
    cal_wm = HFKGWWatermark(QWEN4B_PATH, config={"gamma": 0.25, "delta": 2.0, "temperature": 0.85},
                            device="cuda", shared_model=mod, shared_tokenizer=tok)
    cal_prompts = [DEFAULT_PROMPTS[20 + (i % 20)] for i in range(20)]
    cal_texts = cal_wm.generate_batch(
        cal_prompts, watermarked=False, seeds=[9000 + i for i in range(20)], max_new_tokens=160, batch_size=20
    )
    cal_sents: list[str] = []
    for txt in cal_texts:
        cal_sents.extend(split_sentences(txt))
    cal_embs = embedder.encode(cal_sents)
    corpus_mean = np.mean(cal_embs, axis=0)
    print(f"Calibrated corpus_mean on {len(cal_sents)} disjoint sentences.", flush=True)

    # 2. Generate shared N=30 unwatermarked baseline texts once
    print("\n=== Generating N=30 Shared Unwatermarked Baseline Texts ===", flush=True)
    nw_texts = cal_wm.generate_batch(
        prompts, watermarked=False, seeds=[42 + i for i in range(len(prompts))], max_new_tokens=max_toks, batch_size=15
    )
    nw_ppls = compute_neural_ppl(mod, tok, nw_texts, "cuda")
    nw_flu = local_judge.fluency_batch(nw_texts)
    nw_flu_mean = float(np.nanmean(nw_flu))
    nw_ppl_mean = float(np.nanmean(nw_ppls))
    print(f"Unwatermarked baseline: Neural PPL={nw_ppl_mean:.2f} | Fluency={nw_flu_mean:.3f}", flush=True)

    # 3. Instantiate the 4 progressive defenses
    defenses = [
        ("KGW", HFKGWWatermark(
            QWEN4B_PATH, config={"gamma": 0.25, "delta": 2.0, "temperature": 0.85},
            device="cuda", shared_model=mod, shared_tokenizer=tok,
        )),
        ("Unigram-Raw", HFUnigramWatermark(
            QWEN4B_PATH, config={"gamma": 0.25, "delta": 2.5, "temperature": 0.85},
            device="cuda", shared_model=mod, shared_tokenizer=tok,
            unique_only=False, canonicalize=False,
        )),
        ("OIU-Mark", HFOIUMarkWatermark(
            QWEN4B_PATH, config={"gamma": 0.25, "delta": 2.5, "temperature": 0.85},
            device="cuda", shared_model=mod, shared_tokenizer=tok,
            canonicalize=True,
        )),
        ("Sem-OIU", HFSemOIUWatermark(
            QWEN4B_PATH, embed_fn=embedder.encode, embed_dim=embedder.embed_dim,
            config={
                "gamma": 0.25, "delta": 2.2, "temperature": 0.90,
                "n_planes": 2, "k_candidates": 8, "max_sentence_tokens": 34,
                "w_lex": 0.55, "w_sem": 0.835,
            },
            device="cuda", shared_model=mod, shared_tokenizer=tok,
            corpus_mean=corpus_mean,
        )),
    ]

    client = LLMClient(cache_dir=CACHE)
    attacks = [
        ("none", _Identity()),
        ("synonym", build_attack("synonym", synonym_ratio=1.0)),
        ("swap", build_attack("swap", swap_ratio=0.25)),
        ("local_edit", LocalEditAttack(1.0, 0.25, 0.05)),
        ("pbsa", build_attack("pbsa")),
        ("paraphrase", LLMParaphraseAttack(client=client)),
        ("backtranslation", BackTranslationAttack(client=client, pivot="French")),
        ("two_pass_repair", TwoPassRepairAttack(client=client)),
        ("two_pass_lexical_repair", AdaptiveLexicalRepairAttack(client=client)),
    ]

    # ------------------------------------------------- Exp 4090-A: Main Matrix
    print("\n=== Experiment 4090-A: Qwen3-4B 4 Defenses x 9 Conditions (N=30) ===", flush=True)
    all_meta: dict = {}
    all_rows: dict = {}
    all_recs: dict = {}
    samples_by_def: dict[str, list[Sample]] = {}

    for dname, wm in defenses:
        t0 = time.time()
        samples = _build_samples(wm, nw_texts, prompts, max_new_tokens=max_toks, seed=42)
        samples_by_def[dname] = samples
        wm_texts = [s.watermarked_text for s in samples]
        z_wm = [wm.score(t) for t in wm_texts]
        z_nw = [wm.score(t) for t in nw_texts]
        wm_ppls = compute_neural_ppl(mod, tok, wm_texts, "cuda")
        wm_flu = local_judge.fluency_batch(wm_texts)
        wm_flu_mean = float(np.nanmean(wm_flu))
        wm_ppl_mean = float(np.nanmean(wm_ppls))
        q_fluency = min(1.0, wm_flu_mean / max(1e-6, nw_flu_mean))

        meta = {
            "model": "Qwen3-4B-Instruct-2507",
            "defense": dname,
            "n": len(samples),
            "gen_seconds": round(time.time() - t0, 1),
            "auc_clean": M.roc_auc(z_wm, z_nw),
            "tpr_1fpr_clean": M.tpr_at_fpr(z_wm, z_nw, 0.01),
            "det_rate_clean": M.detection_rate(z_wm, 4.0),
            "fpr_clean": M.false_positive_rate(z_nw, 4.0),
            "z_wm_mean": float(np.mean(z_wm)),
            "z_wm_std": float(np.std(z_wm)),
            "z_nw_mean": float(np.mean(z_nw)),
            "z_nw_std": float(np.std(z_nw)),
            "ppl_wm": wm_ppl_mean,
            "ppl_nw": nw_ppl_mean,
            "fluency_wm": wm_flu_mean,
            "fluency_nw": nw_flu_mean,
            "q_fluency_retention": q_fluency,
        }
        if isinstance(wm, HFSemOIUWatermark):
            ch_wm = [wm.score_channels(t) for t in wm_texts]
            ch_nw = [wm.score_channels(t) for t in nw_texts]
            meta["z_lex_wm"] = float(np.mean([c["z_lex"] for c in ch_wm]))
            meta["z_sem_wm"] = float(np.mean([c["z_sem"] for c in ch_wm]))
            meta["z_lex_nw"] = float(np.mean([c["z_lex"] for c in ch_nw]))
            meta["z_sem_nw"] = float(np.mean([c["z_sem"] for c in ch_nw]))
        all_meta[dname] = meta
        print(
            f"\n[Qwen3-4B/{dname}] CLEAN ({meta['gen_seconds']}s): AUC={meta['auc_clean']:.3f} "
            f"Det={meta['det_rate_clean']:.3f} FPR={meta['fpr_clean']:.3f} "
            f"z_wm={meta['z_wm_mean']:.2f}±{meta['z_wm_std']:.2f} z_nw={meta['z_nw_mean']:.2f} "
            f"PPL={wm_ppl_mean:.2f}(nw={nw_ppl_mean:.2f}) Q_flu={q_fluency:.3f}",
            flush=True,
        )

        rows: list[dict] = []
        recs_map: dict[str, list[dict]] = {}
        for aname, atk in attacks:
            ta = time.time()
            attacked, extra_stats = _parallel_attack(atk, samples)
            z_at = [wm.score(t) for t in attacked]
            ch_at = [wm.score_channels(t) for t in attacked] if isinstance(wm, HFSemOIUWatermark) else None

            res = EvalResult(attack=aname, config=dict(getattr(atk, "config", {})), n=len(samples))
            res.auc_before = meta["auc_clean"]
            res.auc_after = M.roc_auc(z_at, z_nw)
            res.tpr_before = meta["tpr_1fpr_clean"]
            res.tpr_after = M.tpr_at_fpr(z_at, z_nw, 0.01)
            res.det_rate_before = meta["det_rate_clean"]
            res.det_rate_after = M.detection_rate(z_at, 4.0)
            res.z_wm_before = meta["z_wm_mean"]
            res.z_wm_after = float(np.mean(z_at))
            res.z_nw = meta["z_nw_mean"]
            res.asr = M.attack_success_rate(z_wm, z_at, 4.0)

            proxies = [M.semantic_proxy(o, a) for o, a in zip(wm_texts, attacked)]
            q_embeds = embedder.similarity_batch(wm_texts, attacked)
            jd_doubao = _parallel_doubao_judge(wm_texts, attacked)
            jd_qwen = local_judge.batch(wm_texts, attacked)
            at_ppls = compute_neural_ppl(mod, tok, attacked, "cuda")

            res.sem_proxy = float(np.mean(proxies))
            res.sem_embed = float(np.mean(q_embeds))
            valid_db = [x for x in jd_doubao if math.isfinite(x)]
            valid_qw = [x for x in jd_qwen if math.isfinite(x)]
            res.sem_judge = float(np.mean(valid_db)) if valid_db else float("nan")
            sem_judge_qwen = float(np.mean(valid_qw)) if valid_qw else float("nan")
            res.valid_ratio = M.valid_text_ratio(wm_texts, attacked)
            res.ppl_before = wm_ppl_mean
            res.ppl_after = float(np.nanmean(at_ppls))
            res.final_score_proxy = M.final_score(res.asr, res.sem_proxy)
            res.final_score_embed = M.final_score(res.asr, res.sem_embed)
            res.final_score_judge = M.final_score(res.asr, res.sem_judge)

            row = res.to_dict()
            row["model"] = "Qwen3-4B-Instruct-2507"
            row["defense"] = dname
            row["sem_judge_qwen"] = sem_judge_qwen
            row["final_score_judge_qwen"] = M.final_score(res.asr, sem_judge_qwen)
            row["z_wm_after_std"] = float(np.std(z_at))
            gate_db = (res.sem_judge >= 0.85) and (res.valid_ratio >= 0.95)
            gate_qw = (sem_judge_qwen >= 0.85) and (res.valid_ratio >= 0.95)
            row["gate_doubao"] = bool(gate_db)
            row["gate_qwen"] = bool(gate_qw)
            row["effective_asr_doubao"] = float(res.asr) if gate_db else 0.0
            row["effective_asr_qwen"] = float(res.asr) if gate_qw else 0.0
            if ch_at is not None:
                row["z_lex_after"] = float(np.mean([c["z_lex"] for c in ch_at]))
                row["z_sem_after"] = float(np.mean([c["z_sem"] for c in ch_at]))
                row["det_lex_only"] = float(np.mean([c["z_lex"] > 4.0 for c in ch_at]))
                row["det_sem_only"] = float(np.mean([c["z_sem"] > 2.5 for c in ch_at]))
            if extra_stats:
                for k_st in ("frac_pass1", "frac_pass2", "bigram_frac_p1", "bigram_frac_p2", "content_frac_p1", "content_frac_p2"):
                    if k_st in extra_stats[0]:
                        row[k_st] = float(np.mean([st[k_st] for st in extra_stats]))
            rows.append(row)

            recs_map[aname] = [
                {
                    "sample_id": s.sample_id,
                    "model": "Qwen3-4B-Instruct-2507",
                    "defense": dname,
                    "attack": aname,
                    "z_wm": zb,
                    "z_attacked": za,
                    "z_nw": zn,
                    "sem_proxy": px,
                    "sem_embed": em,
                    "sem_judge": db,
                    "sem_judge_qwen": qw,
                    "ppl_after": pp,
                }
                for s, zb, za, zn, px, em, db, qw, pp in zip(
                    samples, z_wm, z_at, z_nw, proxies, q_embeds, jd_doubao, jd_qwen, at_ppls
                )
            ]
            ch_str = f" (z_lex={row['z_lex_after']:.2f}, z_sem={row['z_sem_after']:.2f})" if ch_at is not None else ""
            print(
                f"  [{dname:11s}] {aname:23s} ASR={res.asr:.3f} AUC={res.auc_after:.3f} "
                f"z={res.z_wm_after:5.2f}{ch_str} px={res.sem_proxy:.3f} em={res.sem_embed:.3f} "
                f"db={res.sem_judge:.3f} qw={sem_judge_qwen:.3f} PPL={res.ppl_after:6.1f} ({time.time()-ta:.1f}s)",
                flush=True,
            )

        all_rows[dname] = rows
        all_recs[dname] = recs_map
        # Checkpoint after each defense
        (OUT_DIR / "exp_4090_main.json").write_text(
            json.dumps({"meta": all_meta, "rows": all_rows, "records": all_recs}, indent=2),
            encoding="utf-8",
        )

    # ------------------------------------------------- Exp 4090-B: Neural FPR Ablation
    print("\n=== Experiment 4090-B: Neural Null Calibration & FPR Ablation (N=100 x 2) ===", flush=True)
    extra_n = 100 - len(nw_texts)
    extra_prompts = [DEFAULT_PROMPTS[(len(nw_texts) + i) % len(DEFAULT_PROMPTS)] for i in range(extra_n)]
    extra_texts = cal_wm.generate_batch(
        extra_prompts,
        watermarked=False,
        seeds=[5000 + i for i in range(extra_n)],
        max_new_tokens=160,
        batch_size=20,
    )
    nat_100: list[str] = list(nw_texts) + extra_texts
    rng = np.random.default_rng(2026)
    rep_100: list[str] = []
    for txt in nat_100:
        sents = split_sentences(txt)
        if len(sents) >= 3:
            # Realistic boilerplate / recurring clause repetition (~40% repeated structure)
            rep_s = sents[1]
            rep_100.append(" ".join([sents[0], rep_s, sents[2], rep_s, sents[-1], rep_s]))
        else:
            toks = txt.split()
            chunk = toks[10:28] if len(toks) > 30 else toks[:15]
            rep_100.append(" ".join(toks[:50] + chunk + toks[50:80] + chunk + chunk))

    fpr_out = {"natural": {"scores": {}, "stats": {}}, "repetitive": {"scores": {}, "stats": {}}}
    for label, corpus in [("natural", nat_100), ("repetitive", rep_100)]:
        print(f"  [{label}] (N={len(corpus)}):", flush=True)
        for dname, wm in defenses:
            zs = [wm.score(t) for t in corpus]
            arr = np.asarray(zs, dtype=float)
            st = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "max": float(np.max(arr)),
                "fpr_z4": float(np.mean(arr > 4.0)),
                "fpr_z3": float(np.mean(arr > 3.0)),
                "fp_z4": int(np.sum(arr > 4.0)),
            }
            fpr_out[label]["scores"][dname] = zs
            fpr_out[label]["stats"][dname] = st
            print(
                f"    {dname:12s} mean={st['mean']:+.2f} std={st['std']:.2f} max={st['max']:.2f} "
                f"FPR@4={st['fpr_z4']*100:.1f}% ({st['fp_z4']}/100) FPR@3={st['fpr_z3']*100:.1f}%",
                flush=True,
            )
    (OUT_DIR / "exp_4090_fpr.json").write_text(json.dumps(fpr_out, indent=2), encoding="utf-8")

    # ------------------------------------------------- Exp 4090-C: BPE Canonicalization Ablation
    print("\n=== Experiment 4090-C: BPE Canonicalization Ablation (Raw-BPE vs Canonical OIU-Mark) ===", flush=True)
    raw_bpe_oiu = HFOIUMarkWatermark(
        QWEN4B_PATH, config={"gamma": 0.25, "delta": 2.5, "temperature": 0.85},
        device="cuda", shared_model=mod, shared_tokenizer=tok, canonicalize=False,
    )
    canon_oiu = dict(defenses)["OIU-Mark"]
    raw_samples = _build_samples(raw_bpe_oiu, nw_texts, prompts, max_new_tokens=max_toks, seed=42)
    canon_samples = samples_by_def["OIU-Mark"]
    bpe_ablation = {}
    for label, wm_obj, samps in [("Raw-BPE OIU-Mark", raw_bpe_oiu, raw_samples), ("Canonical OIU-Mark", canon_oiu, canon_samples)]:
        z_clean = [wm_obj.score(s.watermarked_text) for s in samps]
        bpe_ablation[label] = {"z_clean": float(np.mean(z_clean))}
        for aname, atk in [("swap", build_attack("swap", swap_ratio=0.25)), ("pbsa", build_attack("pbsa")), ("local_edit", LocalEditAttack(1.0, 0.25, 0.05))]:
            atkd = [atk(s.watermarked_text, s.sample_id) for s in samps]
            z_at = [wm_obj.score(t) for t in atkd]
            bpe_ablation[label][aname] = {
                "z_after": float(np.mean(z_at)),
                "delta_z": float(np.mean(z_at) - np.mean(z_clean)),
                "asr": M.attack_success_rate(z_clean, z_at, 4.0),
            }
            print(
                f"  {label:20s} vs {aname:10s}: z {np.mean(z_clean):.2f} -> {np.mean(z_at):.2f} "
                f"(Δz={np.mean(z_at)-np.mean(z_clean):+.2f}, ASR={bpe_ablation[label][aname]['asr']:.3f})",
                flush=True,
            )
    (OUT_DIR / "exp_4090_bpe_ablation.json").write_text(json.dumps(bpe_ablation, indent=2), encoding="utf-8")

    # ------------------------------------------------- Dual-Judge & Metric Correlations
    print("\n=== Experiment 4090-D: Dual-Judge Agreement & Metric Mis-Ranking ===", flush=True)
    flat = [r for dmap in all_recs.values() for an, rl in dmap.items() if an != "none" for r in rl]
    px = [r["sem_proxy"] for r in flat]
    em = [r["sem_embed"] for r in flat]
    db = [r["sem_judge"] for r in flat]
    qw = [r["sem_judge_qwen"] for r in flat]
    corrs = {
        "n_total": len(flat),
        "proxy_vs_doubao": M.metric_correlations(px, db),
        "proxy_vs_qwen_judge": M.metric_correlations(px, qw),
        "embed_vs_doubao": M.metric_correlations(em, db),
        "embed_vs_qwen_judge": M.metric_correlations(em, qw),
        "doubao_vs_qwen_judge": M.metric_correlations(db, qw),
    }
    (OUT_DIR / "exp_4090_correlations.json").write_text(json.dumps(corrs, indent=2), encoding="utf-8")
    for k, v in corrs.items():
        if isinstance(v, dict):
            print(
                f"  {k:22s} (n={int(v['n']):4d}): r={v['pearson_r']:+.3f} "
                f"[{v['pearson_ci_low']:+.3f},{v['pearson_ci_high']:+.3f}] "
                f"rho={v['spearman_rho']:+.3f} tau={v['kendall_tau']:+.3f}",
                flush=True,
            )

    print(f"\nALL 4090 EXPERIMENTS COMPLETE in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
