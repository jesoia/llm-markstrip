"""Local reproduction of the platform's AST-assembly + evaluation.

Given a student ``blank.py`` and the course public framework (attack_backend.py,
defense_backend.py, dataset_attack.py, bigram.json), this harness:

1. assembles ``blank.py`` into ``attack_backend.py`` exactly like the course
   bootstrap (replace the ``__COURSE_SLOT__`` statement, inject as module
   ``attack``);
2. builds the reference KGW defense from ``defense_backend.py``;
3. generates watermarked texts, runs the student attack, and reports ASR, the
   offline semantic proxy, the validity ratio and the z-score drop.

This lets us test and tune the submission offline before sending it to the
server (the only thing it cannot reproduce is the server's real-LLM semantic
judge).

Usage:
    python assemble_harness.py --blank ../../submission/blank.py --public <dir> \
        --n 40 --max-new-tokens 160 [--synonym-ratio ... --swap-ratio ... --delete-ratio ...]
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root (markstrip)


def load_dataset_module(public: Path):
    spec = importlib.util.spec_from_file_location("dataset", public / "dataset_attack.py")
    dataset = importlib.util.module_from_spec(spec)
    sys.modules["dataset"] = dataset
    spec.loader.exec_module(dataset)
    return dataset


def assemble_attack(blank_path: Path, public: Path):
    """Reproduce the course bootstrap assembly of blank.py -> attack module."""
    source = Path(blank_path).read_text(encoding="utf-8-sig")
    student = ast.parse(source, str(blank_path))
    for node in ast.walk(student):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) \
                and isinstance(node.exc.func, ast.Name) \
                and node.exc.func.id == "NotImplementedError":
            raise ValueError("Complete every submission slot before submitting")
    backend = ast.parse((public / "attack_backend.py").read_text(encoding="utf8"))
    slot = [i for i, n in enumerate(backend.body)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__COURSE_SLOT__" for t in n.targets)]
    assert len(slot) == 1, "expected exactly one __COURSE_SLOT__"
    futures = [n for n in student.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    statements = [n for n in student.body if n not in futures]
    backend.body[slot[0]:slot[0] + 1] = statements
    backend_futures = [n for n in backend.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    backend.body = futures + backend_futures + [n for n in backend.body if n not in backend_futures]
    module = types.ModuleType("attack")
    module.__file__ = str(blank_path)
    sys.modules["attack"] = module
    exec(compile(ast.fix_missing_locations(backend), str(blank_path), "exec"), module.__dict__)
    return module


def build_reference_defense(public: Path, dataset):
    """Load the reference KGW defense classes from defense_backend.py."""
    src = (public / "defense_backend.py").read_text(encoding="utf8")
    # defense_backend imports `from dataset import ...`; dataset is already in sys.modules
    mod = types.ModuleType("defense_ref")
    mod.__dict__["__name__"] = "defense_ref"
    exec(compile(src.replace("__COURSE_SLOT__ = None", ""), str(public / "defense_backend.py"), "exec"), mod.__dict__)
    lm = dataset.load_bigram()
    wm = mod.KGWGreenListWatermark(lm)
    return mod, wm


DEFAULT_PROMPTS = [
    "the government announced a new policy", "scientists have discovered that",
    "in the latest technology news", "the economy is expected to grow",
    "a recent study published in the journal", "the international community responded",
    "researchers at the university developed", "the weather service issued a warning",
    "the stock market reacted sharply", "health officials recommend that",
    "the new software update improves", "during the conference the director",
    "the city council approved a plan", "engineers tested the prototype",
    "the report highlights several problems", "according to the survey most customers",
    "the team of experts concluded", "a spokesperson for the organization",
    "the museum opened a new exhibition", "farmers in the region are struggling",
    "the company plans to expand", "students across the country are learning",
    "the court ruled that the decision", "energy providers are investing",
    "the hospital introduced a program", "travelers were advised to avoid",
    "the committee reviewed the proposal", "developers released an application",
    "the research group analyzed thousands of samples", "local residents expressed concern",
    "the bank reported strong earnings", "a new law requires that all vehicles",
    "the documentary explores how climate change", "the factory adopted new machinery",
    "investigators believe the incident", "the author argues that modern society",
    "the startup raised millions in funding", "officials confirmed that the project",
    "the library digitized its collection", "analysts predict that demand",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blank", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--z-threshold", type=float, default=4.0)
    ap.add_argument("--synonym-ratio", type=float, default=None)
    ap.add_argument("--swap-ratio", type=float, default=None)
    ap.add_argument("--delete-ratio", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    public = Path(args.public).resolve()
    dataset = load_dataset_module(public)
    attack_mod = assemble_attack(Path(args.blank).resolve(), public)
    _defmod, wm = build_reference_defense(public, dataset)

    cfg = {}
    for k, v in [("synonym_ratio", args.synonym_ratio), ("swap_ratio", args.swap_ratio),
                 ("delete_ratio", args.delete_ratio)]:
        if v is not None:
            cfg[k] = v

    prompts = (DEFAULT_PROMPTS * ((args.n // len(DEFAULT_PROMPTS)) + 1))[: args.n]
    from markstrip.metrics import (attack_success_rate, roc_auc, semantic_proxy,
                                    valid_text_ratio)

    z_wm, z_at, z_nw, sims, recs = [], [], [], [], []
    wm_texts, at_texts = [], []
    for i, p in enumerate(prompts):
        sid = f"s{i:03d}"
        s = 42 + i
        wtext = wm.generate(p, watermarked=True, seed=s, max_new_tokens=args.max_new_tokens)
        ntext = wm.generate(p, watermarked=False, seed=s, max_new_tokens=args.max_new_tokens)
        task = {"sample_id": sid, "watermarked_text": wtext, "language": "en"}
        atext = attack_mod.attack(None, task, cfg or None)["text"]
        zb, za, zn = wm.score(wtext), wm.score(atext), wm.score(ntext)
        sp = semantic_proxy(wtext, atext)
        z_wm.append(zb); z_at.append(za); z_nw.append(zn); sims.append(sp)
        wm_texts.append(wtext); at_texts.append(atext)
        recs.append({"sample_id": sid, "z_wm": zb, "z_attacked": za, "z_nw": zn,
                     "sem_proxy": sp, "watermarked_text": wtext, "attacked_text": atext})

    asr = attack_success_rate(z_wm, z_at, args.z_threshold)
    summary = {
        "n": args.n, "config": cfg,
        "asr": asr,
        "sem_proxy": sum(sims) / len(sims),
        "valid_ratio": valid_text_ratio(wm_texts, at_texts),
        "z_wm_mean": sum(z_wm) / len(z_wm),
        "z_attacked_mean": sum(z_at) / len(z_at),
        "z_nw_mean": sum(z_nw) / len(z_nw),
        "auc_before": roc_auc(z_wm, z_nw),
        "auc_after": roc_auc(z_at, z_nw),
        "final_score_proxy": 0.5 * asr + 0.5 * (sum(sims) / len(sims)),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "records": recs},
                                             ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
