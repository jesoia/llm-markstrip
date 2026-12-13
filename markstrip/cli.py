"""Command-line interface for MarkStrip.

Subcommands
-----------
    generate   Generate watermarked (and unwatermarked) text from a prompt.
    detect     Score a text file / stdin with the KGW detector.
    attack     Run a named de-watermarking attack on a text.
    eval       Run one attack over the default test set and print metrics.
    sweep      Sweep local-edit ratios and dump a results JSON.

Examples
--------
    markstrip generate --prompt "The council approved" --max-new-tokens 80
    echo "some text" | markstrip detect
    markstrip attack --name local_edit --infile wm.txt
    markstrip eval --attack synonym --n 40
"""
from __future__ import annotations

import argparse
import json
import sys


def _load_wm(args):
    from .bigram_lm import load_default_lm
    from .watermark import build_watermark

    cfg = {}
    if getattr(args, "delta", None) is not None:
        cfg["delta"] = float(args.delta)
    if getattr(args, "gamma", None) is not None:
        cfg["gamma"] = float(args.gamma)
    scheme = getattr(args, "scheme", "kgw")
    return build_watermark(scheme, load_default_lm(), config=cfg)


def cmd_generate(args):
    wm = _load_wm(args)
    txt = wm.generate(args.prompt, watermarked=not args.no_watermark,
                      seed=args.seed, max_new_tokens=args.max_new_tokens)
    d = wm.detect(txt)
    sys.stderr.write(f"[scheme={args.scheme} z={d['score']:.2f} is_watermarked={d['is_watermarked']}]\n")
    print(txt)


def cmd_detect(args):
    wm = _load_wm(args)
    if args.infile:
        with open(args.infile, encoding="utf-8") as fh:
            text = fh.read()
    else:
        text = sys.stdin.read()
    print(json.dumps(wm.detect(text), indent=2))


def cmd_attack(args):
    from .attacks import build

    if args.infile:
        with open(args.infile, encoding="utf-8") as fh:
            text = fh.read()
    else:
        text = sys.stdin.read()
    atk = build(args.name)
    print(atk(text, args.sample_id))


def cmd_eval(args):
    from .attacks import build
    from .dataset import DEFAULT_PROMPTS, build_testset
    from .evaluate import run_attack_eval

    wm = _load_wm(args)
    lm = wm.lm
    samples = build_testset(wm, prompts=DEFAULT_PROMPTS[: args.n], max_new_tokens=args.max_new_tokens)
    emb = None
    if args.embed_model:
        from .metrics import EmbeddingSimilarity

        emb = EmbeddingSimilarity(args.embed_model)
    res, _ = run_attack_eval(wm, samples, build(args.attack), embed_sim=emb, lm=lm)
    print(json.dumps(res.to_dict(), indent=2))


def cmd_compare(args):
    """Compare multiple defense schemes against a list of attacks."""
    from .attacks import build
    from .bigram_lm import load_default_lm
    from .dataset import DEFAULT_PROMPTS, build_testset
    from .evaluate import run_attack_eval
    from .watermark import build_watermark

    lm = load_default_lm()
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    summary = {}
    for scheme in schemes:
        cfg = {"delta": 2.0} if scheme in ("unigram", "oiu_mark") else {"delta": 1.0}
        wm = build_watermark(scheme, lm, config=cfg)
        samples = build_testset(wm, prompts=DEFAULT_PROMPTS[: args.n], max_new_tokens=args.max_new_tokens)
        summary[scheme] = {}
        for atk_name in attacks:
            res, _ = run_attack_eval(wm, samples, build(atk_name), lm=lm)
            summary[scheme][atk_name] = {
                "asr": round(res.asr, 4),
                "auc_after": round(res.auc_after, 4),
                "z_before": round(res.z_wm_before, 2),
                "z_after": round(res.z_wm_after, 2),
                "sem_proxy": round(res.sem_proxy, 4),
            }
    print(json.dumps(summary, indent=2))


def cmd_sweep(args):
    from .attacks import LocalEditAttack
    from .dataset import DEFAULT_PROMPTS, build_testset
    from .evaluate import run_attack_eval

    wm = _load_wm(args)
    samples = build_testset(wm, prompts=DEFAULT_PROMPTS[: args.n], max_new_tokens=args.max_new_tokens)
    emb = None
    if args.embed_model:
        from .metrics import EmbeddingSimilarity

        emb = EmbeddingSimilarity(args.embed_model)
    out = []
    for sr in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for wr in [0.0, 0.1, 0.25]:
            for dr in [0.0, 0.05]:
                atk = LocalEditAttack(synonym_ratio=sr, swap_ratio=wr, delete_ratio=dr)
                res, _ = run_attack_eval(wm, samples, atk, embed_sim=emb, lm=wm.lm)
                row = res.to_dict()
                row["synonym_ratio"], row["swap_ratio"], row["delete_ratio"] = sr, wr, dr
                out.append(row)
                print(f"syn={sr} swap={wr} del={dr} ASR={res.asr:.3f} "
                      f"proxy={res.sem_proxy:.3f} embed={res.sem_embed:.3f}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)


def _add_wm_args(parser):
    parser.add_argument("--scheme", default="kgw", choices=["kgw", "unigram", "oiu_mark"])
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)


def build_parser():
    p = argparse.ArgumentParser(prog="markstrip", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate watermarked text")
    _add_wm_args(g)
    g.add_argument("--prompt", required=True)
    g.add_argument("--max-new-tokens", type=int, default=120)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--no-watermark", action="store_true")
    g.set_defaults(func=cmd_generate)

    d = sub.add_parser("detect", help="detect watermark in text")
    _add_wm_args(d)
    d.add_argument("--infile")
    d.set_defaults(func=cmd_detect)

    a = sub.add_parser("attack", help="run a de-watermarking attack")
    a.add_argument("--name", default="local_edit")
    a.add_argument("--infile")
    a.add_argument("--sample-id", default="x")
    a.set_defaults(func=cmd_attack)

    e = sub.add_parser("eval", help="evaluate an attack on the default test set")
    _add_wm_args(e)
    e.add_argument("--attack", default="local_edit")
    e.add_argument("--n", type=int, default=20)
    e.add_argument("--max-new-tokens", type=int, default=160)
    e.add_argument("--embed-model", default=None)
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("compare", help="compare defenses against attacks")
    c.add_argument("--schemes", default="kgw,unigram,oiu_mark")
    c.add_argument("--attacks", default="synonym,swap,local_edit,pbsa")
    c.add_argument("--n", type=int, default=20)
    c.add_argument("--max-new-tokens", type=int, default=160)
    c.set_defaults(func=cmd_compare)

    s = sub.add_parser("sweep", help="sweep local-edit ratios")
    _add_wm_args(s)
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--max-new-tokens", type=int, default=160)
    s.add_argument("--embed-model", default=None)
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_sweep)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
