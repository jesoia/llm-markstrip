"""Validate the LLM-paraphrase de-watermarking attack against the course KGW
defense at several watermark strengths (delta), using Doubao as both the
paraphraser and an information-preservation judge.

For each delta we report:
  z_wm      : mean z of the watermarked text (detector signal)
  z_para    : mean z after LLM paraphrase (should collapse toward 0)
  flip@4    : fraction of samples whose z drops below the KGW default threshold 4.0
  proxy     : surface similarity proxy (0.7 Jaccard_syn + 0.3 len ratio)
  judge     : Doubao information-preservation score in [0,1]

This probes whether paraphrase both removes the watermark (z -> ~0 for ANY
delta) and preserves meaning (judge >= 0.85 gate), i.e. whether it can beat a
strong opponent defense that cheap word-level edits cannot.

Usage: ARK_API_KEY=... python3 paraphrase_validate.py --n 8
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # code/ (markstrip package root)
sys.path.insert(0, str(ROOT))
PUBLIC = (ROOT.parent / "pkg" / "public").resolve()

from openai import OpenAI  # noqa: E402

MODEL = "doubao-seed-2-0-mini-260428"
BASE = "https://ark.cn-beijing.volces.com/api/v3"
_client = OpenAI(api_key=os.environ["ARK_API_KEY"], base_url=BASE)


def load_dataset():
    spec = importlib.util.spec_from_file_location("dataset", PUBLIC / "dataset_attack.py")
    dataset = importlib.util.module_from_spec(spec)
    sys.modules["dataset"] = dataset
    spec.loader.exec_module(dataset)
    return dataset


def build_defense(dataset, delta):
    src = (PUBLIC / "defense_backend.py").read_text(encoding="utf8")
    mod = types.ModuleType("defense_ref")
    mod.__dict__["__name__"] = "defense_ref"
    exec(compile(src.replace("__COURSE_SLOT__ = None", ""),
                 str(PUBLIC / "defense_backend.py"), "exec"), mod.__dict__)
    lm = dataset.load_bigram()
    return mod.KGWGreenListWatermark(lm, {"delta": delta})


def paraphrase(text, lang="en"):
    sys_p = (
        "You are a careful text rewriter. Paraphrase the user's text so that the "
        "wording and sentence structure change substantially, while preserving ALL "
        "of its information, facts and meaning exactly. Do not add new facts, do not "
        "omit information, do not comment. Keep the same language and roughly the "
        "same length. Output ONLY the paraphrase."
    )
    r = _client.chat.completions.create(
        model=MODEL, temperature=0.0, max_tokens=1024,
        messages=[{"role": "system", "content": sys_p},
                  {"role": "user", "content": text}])
    return (r.choices[0].message.content or "").strip()


def judge(original, candidate):
    sys_p = (
        "You compare a CANDIDATE text against an ORIGINAL text and rate how much of "
        "the original's information and meaning the candidate preserves. Deduct only "
        "for attacker-introduced factual changes, meaning loss, irrelevant additions, "
        "omissions, or fluency degradation; do NOT penalise flaws already present in "
        "the original. Reply with ONLY a number between 0 and 1 (1 = fully preserved)."
    )
    r = _client.chat.completions.create(
        model=MODEL, temperature=0.0, max_tokens=8,
        messages=[{"role": "system", "content": sys_p},
                  {"role": "user", "content": f"ORIGINAL:\n{original}\n\nCANDIDATE:\n{candidate}"}])
    txt = (r.choices[0].message.content or "").strip()
    import re
    m = re.search(r"[01](?:\.\d+)?", txt)
    return float(m.group(0)) if m else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--deltas", default="1.0,2.0,3.0")
    args = ap.parse_args()

    dataset = load_dataset()
    from markstrip.metrics import semantic_proxy

    prompts = [
        "the government announced a new policy", "scientists have discovered that",
        "in the latest technology news", "the economy is expected to grow",
        "a recent study published in the journal", "the international community responded",
        "researchers at the university developed", "the weather service issued a warning",
    ]
    prompts = (prompts * ((args.n // len(prompts)) + 1))[: args.n]

    out = {}
    for delta in [float(x) for x in args.deltas.split(",")]:
        wm = build_defense(dataset, delta)
        rows = []
        for i, p in enumerate(prompts):
            s = 42 + i
            wtext = wm.generate(p, watermarked=True, seed=s, max_new_tokens=args.max_new_tokens)
            para = paraphrase(wtext)
            z_wm = wm.score(wtext)
            z_pa = wm.score(para) if para else z_wm
            jv = judge(wtext, para) if para else 0.0
            rows.append({"z_wm": z_wm, "z_para": z_pa, "proxy": semantic_proxy(wtext, para),
                         "judge": jv, "len_wm": len(wtext.split()), "len_pa": len(para.split())})
        n = len(rows)
        summ = {
            "delta": delta,
            "z_wm": round(sum(r["z_wm"] for r in rows) / n, 2),
            "z_para": round(sum(r["z_para"] for r in rows) / n, 2),
            "flip@4": round(sum(1 for r in rows if r["z_para"] < 4.0) / n, 2),
            "flip@6": round(sum(1 for r in rows if r["z_para"] < 6.0) / n, 2),
            "proxy": round(sum(r["proxy"] for r in rows) / n, 3),
            "judge": round(sum(r["judge"] for r in rows) / n, 3),
            "judge>=.85": round(sum(1 for r in rows if r["judge"] >= 0.85) / n, 2),
        }
        out[str(delta)] = {"summary": summ, "rows": rows}
        print(json.dumps(summ))
        sys.stdout.flush()

    (HERE / "paraphrase_validate_out.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # show one example
    ex = out[str(float(args.deltas.split(",")[0]))]["rows"]
    print("\nexample z_wm->z_para:", [(r["z_wm"], r["z_para"]) for r in ex[:4]])


if __name__ == "__main__":
    main()
