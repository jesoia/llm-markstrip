"""Estimate the server-side (LLM-judged) SemanticSim for harness outputs, and
compare it with the offline proxy and embedding cosine, across a few attack
configs.  Writes results/judge_calibration.json."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from markstrip.judge import LLMJudge
from markstrip.llm_client import LLMClient
from markstrip.metrics import (EmbeddingSimilarity, attack_success_rate,
                               final_score, semantic_proxy, valid_text_ratio)

PUBLIC = Path(os.environ.get("MARKSTRIP_PUBLIC_HARNESS", "./public"))
sys.path.insert(0, str(PUBLIC))

from assemble_harness import (assemble_attack, build_reference_defense,  # noqa: E402
                              DEFAULT_PROMPTS, load_dataset_module)

CONFIGS = {
    "weak_ref(0.1/0/0)": {"synonym_ratio": 0.1, "swap_ratio": 0.0, "delete_ratio": 0.0},
    "default(1.0/0.25/0.05)": {},
    "synonym_only(1.0)": {"synonym_ratio": 1.0, "swap_ratio": 0.0, "delete_ratio": 0.0},
    "syn+lightswap(1.0/0.1/0.0)": {"synonym_ratio": 1.0, "swap_ratio": 0.1, "delete_ratio": 0.0},
    "syn+medswap(1.0/0.15/0.02)": {"synonym_ratio": 1.0, "swap_ratio": 0.15, "delete_ratio": 0.02},
}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    mnt = 160
    dataset = load_dataset_module(PUBLIC)
    attack_mod = assemble_attack(Path(__file__).resolve().parent.parent.parent / "submission" / "blank.py", PUBLIC)
    _m, wm = build_reference_defense(PUBLIC, dataset)

    emb = EmbeddingSimilarity(os.environ.get("MARKSTRIP_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    judge = LLMJudge(LLMClient(cache_dir="results/llm_cache", temperature=0.0))

    prompts = (DEFAULT_PROMPTS * ((n // len(DEFAULT_PROMPTS)) + 1))[:n]
    # Generate WM / NW once (independent of attack config).
    base = []
    for i, p in enumerate(prompts):
        s = 42 + i
        wtext = wm.generate(p, watermarked=True, seed=s, max_new_tokens=mnt)
        ntext = wm.generate(p, watermarked=False, seed=s, max_new_tokens=mnt)
        base.append((f"s{i:03d}", wtext, ntext))
    z_nw = [wm.score(n_) for _, _, n_ in base]

    out = {}
    for name, cfg in CONFIGS.items():
        attacked, z_wm, z_at = [], [], []
        for sid, wtext, _ in base:
            a = attack_mod.attack(None, {"sample_id": sid, "watermarked_text": wtext, "language": "en"},
                                  cfg or None)["text"]
            attacked.append(a)
            z_wm.append(wm.score(wtext)); z_at.append(wm.score(a))
        wm_texts = [w for _, w, _ in base]
        asr = attack_success_rate(z_wm, z_at, 4.0)
        proxy = sum(semantic_proxy(o, a) for o, a in zip(wm_texts, attacked)) / n
        embs = emb.batch(wm_texts, attacked); emb_m = sum(embs) / n
        js = [judge.score(o, a) for o, a in zip(wm_texts, attacked)]
        js = [x for x in js if x == x]; judge_m = sum(js) / len(js) if js else float("nan")
        out[name] = {
            "config": cfg, "asr": asr, "valid_ratio": valid_text_ratio(wm_texts, attacked),
            "sem_proxy": proxy, "sem_embed": emb_m, "sem_judge": judge_m,
            "z_wm": sum(z_wm) / n, "z_at": sum(z_at) / n,
            "final_proxy": final_score(asr, proxy), "final_embed": final_score(asr, emb_m),
            "final_judge": final_score(asr, judge_m),
        }
        print(f"{name:28s} ASR={asr:.3f} proxy={proxy:.3f} embed={emb_m:.3f} judge={judge_m:.3f} "
              f"z {sum(z_wm)/n:.2f}->{sum(z_at)/n:.2f} final(judge)={out[name]['final_judge']:.3f}")
    Path("results/judge_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
