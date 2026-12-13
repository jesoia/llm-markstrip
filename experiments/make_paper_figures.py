"""Build all publication-grade 300-DPI IEEE figures and verified summary stats
from the saved Bigram (N=40), GPT-2 (N=20), and RTX-4090 Qwen3-4B (N=30) JSONs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "results" / "v2"
V4090 = ROOT / "results" / "v2_4090"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#332288"]

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 9.5,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def make_heatmap(exp1, exp2a, exp4090) -> None:
    pretty = {
        "synonym": "Syn.",
        "swap": "Swap",
        "deletion": "Del.",
        "local_edit": "LocEdit",
        "pbsa": "PBSA",
        "paraphrase": "Para.",
        "backtranslation": "BackTr.",
        "two_pass_repair": "2P-Bi",
        "two_pass_lexical_repair": "2P-Lex",
    }

    panels = [
        ("BigramLM (N=40)", exp1["rows"], ["KGW", "Unigram\n(Raw)", "OIU-Mark"],
         ["KGW", "Unigram-Raw", "OIU-Mark"],
         ["synonym", "swap", "deletion", "local_edit", "pbsa", "paraphrase", "backtranslation", "two_pass_repair"]),
        ("GPT-2 124M (N=20)", exp2a["rows"], ["KGW", "Unigram\n(Raw)", "OIU-Mark"],
         ["KGW", "Unigram-Raw", "OIU-Mark"],
         ["synonym", "swap", "local_edit", "pbsa", "paraphrase", "backtranslation", "two_pass_repair"]),
        ("Qwen3-4B-Instruct (N=30)", exp4090["rows"], ["KGW", "Unigram\n(Raw)", "OIU-Mark", "Sem-OIU"],
         ["KGW", "Unigram-Raw", "OIU-Mark", "Sem-OIU"],
         ["synonym", "swap", "local_edit", "pbsa", "paraphrase", "backtranslation", "two_pass_repair", "two_pass_lexical_repair"]),
    ]

    fig, axes = plt.subplots(
        1, 3, figsize=(13.8, 3.5),
        gridspec_kw={"width_ratios": [1.05, 0.92, 1.15], "wspace": 0.45},
    )
    im = None
    for ax, (title, rows_map, ylabels, defs, atks) in zip(axes, panels):
        grid = np.zeros((len(defs), len(atks)))
        for i, d in enumerate(defs):
            by_a = {r["attack"]: r["asr"] * 100.0 for r in rows_map[d]}
            for j, a in enumerate(atks):
                grid[i, j] = by_a.get(a, np.nan)
        im = ax.imshow(grid, cmap="RdYlGn_r", vmin=0.0, vmax=100.0, aspect="auto")
        ax.set_xticks(range(len(atks)))
        ax.set_xticklabels([pretty[a] for a in atks], rotation=32, ha="right", fontsize=8.0)
        ax.set_yticks(range(len(defs)))
        ax.set_yticklabels(ylabels, fontsize=8.4, fontweight="bold")
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=7)
        ax.grid(False)
        for i in range(len(defs)):
            for j in range(len(atks)):
                v = grid[i, j]
                if np.isfinite(v):
                    col = "white" if (v < 22 or v > 76) else "#111111"
                    ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                            fontsize=7.2, fontweight="bold", color=col)
    cbar = fig.colorbar(im, ax=axes.tolist(), shrink=0.86, pad=0.025)
    cbar.set_label("Attack Success Rate (ASR %) ↓ stronger defense", fontsize=8.5)
    fig.suptitle("De-watermarking ASR Matrix Across Three Model Scales, Four Defenses, and Eight Attacks",
                 fontsize=11.0, fontweight="bold", y=1.03)
    fig.savefig(FIGS / "fig_v2_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def make_bpe_and_semoiu(bpe_ablation, exp4090) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65), gridspec_kw={"width_ratios": [0.95, 1.25]})

    # (a) BPE Canonicalization Ablation
    atks = ["swap", "local_edit", "pbsa"]
    labels = ["Swap\n(25%)", "LocalEdit\n(Baseline)", "PBSA\n(100% Pair-Swap)"]
    raw_asr = [bpe_ablation["Raw-BPE OIU-Mark"][a]["asr"] * 100 for a in atks]
    can_asr = [bpe_ablation["Canonical OIU-Mark"][a]["asr"] * 100 for a in atks]
    raw_dz = [bpe_ablation["Raw-BPE OIU-Mark"][a]["delta_z"] for a in atks]
    can_dz = [bpe_ablation["Canonical OIU-Mark"][a]["delta_z"] for a in atks]

    x = np.arange(len(atks))
    w = 0.35
    b1 = ax1.bar(x - w / 2, raw_asr, w, label="Raw-BPE OIU-Mark", color=PALETTE[3], alpha=0.88)
    b2 = ax1.bar(x + w / 2, can_asr, w, label="Canonical OIU-Mark (ours)", color=PALETTE[2], alpha=0.90)
    for rect, dz in zip(b1, raw_dz):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.1f}%\n(Δz={dz:+.2f})",
                 ha="center", va="bottom", fontsize=7.0, color="#8B0000", fontweight="bold")
    for rect, dz in zip(b2, can_dz):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.1f}%\n(Δz={dz:+.2f})",
                 ha="center", va="bottom", fontsize=7.0, color="#00664B", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Attack Success Rate — ASR (%) ↓", fontsize=9.0)
    ax1.set_ylim(0, 88)
    ax1.set_title("(a) BPE Canonicalization Ablation (Qwen3-4B)", fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=8.0, loc="upper left")

    # (b) Sem-OIU Dual-Channel Signal Decomposition
    sem_rows = {r["attack"]: r for r in exp4090["rows"]["Sem-OIU"]}
    order = ["none", "swap", "pbsa", "backtranslation", "paraphrase", "two_pass_lexical_repair", "two_pass_repair"]
    xlabs = ["Clean", "Swap", "PBSA", "BackTr.", "Para.", "2P-Lex", "2P-Bi"]
    z_lex = [sem_rows[a]["z_lex_after"] for a in order]
    z_sem = [sem_rows[a]["z_sem_after"] for a in order]
    z_dual = [sem_rows[a]["z_wm_after"] for a in order]

    x2 = np.arange(len(order))
    w2 = 0.26
    ax2.bar(x2 - w2, z_lex, w2, label="Lexical channel ($z_{lex}$)", color=PALETTE[0], alpha=0.88)
    ax2.bar(x2, z_sem, w2, label="Semantic LSH ($z_{sem}$)", color=PALETTE[1], alpha=0.90)
    ax2.bar(x2 + w2, z_dual, w2, label="Stouffer fused ($z_{dual}$)", color=PALETTE[2], alpha=0.92)
    ax2.axhline(4.0, ls="--", color="#222222", lw=1.0, label="Threshold z* = 4.0")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(xlabs, fontsize=8.2)
    ax2.set_ylabel("Mean Detector z-score ↑", fontsize=9.0)
    ax2.set_ylim(0, 6.2)
    ax2.set_title("(b) Sem-OIU Dual-Channel Complementarity (Qwen3-4B)", fontsize=9.5, fontweight="bold")
    ax2.legend(fontsize=7.5, ncol=2, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIGS / "fig_v2_bpe_and_semoiu.png", bbox_inches="tight")
    plt.close(fig)


def make_pareto_qwen(exp4090) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.05), sharey=True)
    pretty = {
        "synonym": "Synonym",
        "swap": "Swap",
        "local_edit": "LocalEdit",
        "pbsa": "PBSA",
        "paraphrase": "Paraphrase",
        "backtranslation": "Back-tr.",
        "two_pass_repair": "2P-Bigram",
        "two_pass_lexical_repair": "2P-Lexical",
    }
    colors = {
        "synonym": PALETTE[0],
        "swap": PALETTE[1],
        "local_edit": PALETTE[3],
        "pbsa": "#8B0000",
        "paraphrase": PALETTE[2],
        "backtranslation": PALETTE[4],
        "two_pass_repair": "#111111",
        "two_pass_lexical_repair": PALETTE[6],
    }
    markers = {
        "synonym": "o", "swap": "s", "local_edit": "D", "pbsa": "X",
        "paraphrase": "*", "backtranslation": "P", "two_pass_repair": "h", "two_pass_lexical_repair": "^",
    }

    offsets_by_def = {
        "KGW": {
            "pbsa": (-18, -26),
            "local_edit": (32, -2),
            "swap": (10, -4),
            "synonym": (-46, -18),
            "two_pass_repair": (-72, 10),
            "two_pass_lexical_repair": (-78, -16),
            "paraphrase": (-76, 16),
            "backtranslation": (-70, -18),
        },
        "Sem-OIU": {
            "pbsa": (-20, 18),
            "local_edit": (14, -22),
            "swap": (10, -6),
            "synonym": (-56, 16),
            "two_pass_repair": (-78, 12),
            "two_pass_lexical_repair": (-82, -2),
            "paraphrase": (-76, -24),
            "backtranslation": (-64, 10),
        },
    }

    for ax, dname, title in [
        (ax1, "KGW", "(a) Target: KGW (h=1, Qwen3-4B)"),
        (ax2, "Sem-OIU", "(b) Target: Sem-OIU Dual-Channel (Qwen3-4B)"),
    ]:
        ax.axvspan(0.85, 1.04, color="#E8F8F5", alpha=0.65, zorder=0)
        ax.axvline(0.85, ls="--", color="#009E73", lw=1.1)
        ax.text(0.858, 0.015, "Valid Meaning Zone\n(Judge ≥ 0.85)", fontsize=7.0, color="#00664B", fontweight="bold")
        offsets = offsets_by_def[dname]
        for r in exp4090["rows"][dname]:
            a = r["attack"]
            if a == "none":
                continue
            x = 0.5 * (r["sem_judge"] + r["sem_judge_qwen"])
            y = r["asr"]
            sz = 140 if a in ("paraphrase", "pbsa", "two_pass_repair", "two_pass_lexical_repair") else 80
            ax.scatter(x, y, s=sz, marker=markers[a], color=colors[a], edgecolor="white", lw=0.7, zorder=4)
            dx, dy = offsets[a]
            use_arrow = abs(dx) > 25 or abs(dy) > 15
            ax.annotate(
                pretty[a],
                (x, y),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=7.6,
                fontweight="bold" if a in ("pbsa", "paraphrase", "two_pass_repair", "two_pass_lexical_repair") else "normal",
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.65, shrinkA=0, shrinkB=4) if use_arrow else None,
            )
        ax.set_xlabel("Dual-Judge Semantic Preservation (Mean of Doubao & Qwen3-4B) ↑", fontsize=8.4)
        ax.set_title(title, fontsize=9.6, fontweight="bold")
        ax.set_xlim(0.0, 1.04)
        ax.set_ylim(-0.04, 1.08)

    # Overlay OIU-Mark high-fidelity rewrite points on panel (b) with open markers + dotted arrows
    oiu_by_a = {r["attack"]: r for r in exp4090["rows"]["OIU-Mark"]}
    sem_by_a = {r["attack"]: r for r in exp4090["rows"]["Sem-OIU"]}
    for a in ("paraphrase", "backtranslation", "two_pass_lexical_repair"):
        xo = 0.5 * (oiu_by_a[a]["sem_judge"] + oiu_by_a[a]["sem_judge_qwen"])
        yo = oiu_by_a[a]["asr"]
        xs = 0.5 * (sem_by_a[a]["sem_judge"] + sem_by_a[a]["sem_judge_qwen"])
        ys = sem_by_a[a]["asr"]
        ax2.scatter(xo, yo, s=62, facecolors="none", edgecolors=colors[a], lw=1.3, zorder=3)
        ax2.annotate("", xy=(xs, ys + 0.03), xytext=(xo, yo - 0.03),
                     arrowprops=dict(arrowstyle="->", color=colors[a], lw=1.1, ls=":"))
    ax2.scatter([], [], s=58, facecolors="none", edgecolors="#444", lw=1.2, label="OIU-Mark (lexical-only) → Sem-OIU drop")
    ax2.legend(fontsize=7.3, loc="lower left")

    ax1.set_ylabel("Attack Success Rate (ASR) ↑", fontsize=9.5)
    fig.suptitle("Attack Success vs. Meaning Preservation Frontier on Qwen3-4B-Instruct", fontsize=10.6, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_v2_pareto_qwen.png", bbox_inches="tight")
    plt.close(fig)


def make_metric_misranking(exp4090, corrs4090) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9), gridspec_kw={"width_ratios": [1.12, 1.05]})

    word_edits = {"synonym", "swap", "local_edit", "pbsa"}
    gen_rewrites = {"paraphrase", "backtranslation", "two_pass_repair", "two_pass_lexical_repair"}
    recs = [r for dmap in exp4090["records"].values() for an, rl in dmap.items() if an != "none" for r in rl]

    wx, wy, gx, gy = [], [], [], []
    for r in recs:
        px = r["sem_proxy"]
        jd = 0.5 * (r["sem_judge"] + r["sem_judge_qwen"])
        if not (np.isfinite(px) and np.isfinite(jd)):
            continue
        if r["attack"] in gen_rewrites:
            gx.append(px); gy.append(jd)
        elif r["attack"] in word_edits:
            wx.append(px); wy.append(jd)

    ax1.scatter(wx, wy, s=13, alpha=0.42, color=PALETTE[3], label="Word-level edits & PBSA (n=480)")
    ax1.scatter(gx, gy, s=16, alpha=0.45, color=PALETTE[2], marker="^", label="LLM rewriting & 2-Pass Repair (n=480)")
    ax1.plot([0, 1], [0, 1], ls="--", color="#555555", lw=1.0)
    ax1.set_xlim(0.28, 1.03)
    ax1.set_ylim(-0.02, 1.04)
    ax1.set_xlabel("Surface-Overlap Proxy Similarity", fontsize=9.0)
    ax1.set_ylabel("Dual-Judge Semantic Similarity (Doubao & Qwen3-4B)", fontsize=8.8)
    r_db = corrs4090["proxy_vs_doubao"]["pearson_r"]
    r_qw = corrs4090["proxy_vs_qwen_judge"]["pearson_r"]
    r_jj = corrs4090["doubao_vs_qwen_judge"]["pearson_r"]
    ax1.set_title(
        f"(a) Per-Sample Proxy vs. Dual Judge (n=960)\nProxy–Doubao r={r_db:.2f} | Proxy–Qwen r={r_qw:.2f} | Judge–Judge r=+{r_jj:.2f}",
        fontsize=8.4, fontweight="bold",
    )
    ax1.legend(fontsize=7.6, loc="lower left")

    # (b) Attack Score Ranking Inversion on Qwen3-4B KGW
    rows = [r for r in exp4090["rows"]["KGW"] if r["attack"] != "none"]
    for r in rows:
        r["dual_score"] = 0.5 * r["asr"] + 0.5 * (0.5 * (r["sem_judge"] + r["sem_judge_qwen"]))
    by_p = sorted(rows, key=lambda d: d["final_score_proxy"], reverse=True)
    by_j = sorted(rows, key=lambda d: d["dual_score"], reverse=True)
    rp = {d["attack"]: i + 1 for i, d in enumerate(by_p)}
    rj = {d["attack"]: i + 1 for i, d in enumerate(by_j)}
    pretty = {
        "synonym": "Synonym", "swap": "Swap", "local_edit": "LocalEdit", "pbsa": "PBSA",
        "paraphrase": "Paraphrase", "backtranslation": "Back-tr.",
        "two_pass_repair": "2P-Bigram", "two_pass_lexical_repair": "2P-Lexical",
    }
    for d in rows:
        a = d["attack"]
        c = PALETTE[2] if a in gen_rewrites else PALETTE[3]
        lw = 2.3 if a in ("pbsa", "local_edit", "two_pass_repair", "two_pass_lexical_repair", "paraphrase") else 1.2
        ax2.plot([0, 1], [rp[a], rj[a]], "-o", color=c, lw=lw, markersize=5)
        ax2.text(-0.04, rp[a], f"#{rp[a]} {pretty[a]} ({d['final_score_proxy']:.2f})",
                 ha="right", va="center", fontsize=7.6, color=c, fontweight="bold" if lw > 1.5 else "normal")
        ax2.text(1.04, rj[a], f"#{rj[a]} {pretty[a]} ({d['dual_score']:.2f})",
                 ha="left", va="center", fontsize=7.6, color=c, fontweight="bold" if lw > 1.5 else "normal")

    ax2.set_xlim(-0.92, 1.98)
    ax2.set_ylim(len(rows) + 0.6, 0.4)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Ranked by\nSurface Proxy", "Ranked by\nDual LLM Judge"], fontsize=8.4, fontweight="bold")
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.grid(False)
    ax2.set_title("(b) Attack Score Ranking Inversion (Qwen3-4B KGW)", fontsize=8.8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIGS / "fig_v2_metric_gap.png", bbox_inches="tight")
    plt.close(fig)


def make_fpr_ablation(exp3_bigram, fpr4090) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)

    # Panel (a): BigramLM Repetitive (N=200)
    s1 = ["KGW", "Unigram-Raw", "OIU-Mark"]
    c1 = [PALETTE[0], PALETTE[3], PALETTE[2]]
    arr1 = [exp3_bigram["repetitive"]["scores"][s] for s in s1]
    bp1 = ax1.boxplot(arr1, tick_labels=s1, patch_artist=True, widths=0.5,
                      medianprops={"color": "black", "lw": 1.3},
                      flierprops={"marker": "o", "markersize": 3.0, "alpha": 0.6})
    for patch, col in zip(bp1["boxes"], c1):
        patch.set_facecolor(col); patch.set_alpha(0.65)
    ax1.axhline(4.0, ls="--", color="#B22222", lw=1.0, label="z* = 4.0")
    for idx, s in enumerate(s1, start=1):
        st = exp3_bigram["repetitive"]["stats"][s]
        ax1.text(idx, max(st["max"] + 0.35, 4.35),
                 f"FPR={st['fpr_z4']*100:.1f}%\nσ={st['std']:.2f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                 color="#B22222" if st["fpr_z4"] > 0 else "#006400")
    ax1.set_title("(a) BigramLM Repetitive Unwatermarked (N=200)", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Null Detector z-score", fontsize=9.3)
    ax1.legend(fontsize=7.8, loc="lower right")

    # Panel (b): Qwen3-4B Repetitive (N=100)
    s2 = ["KGW", "Unigram-Raw", "OIU-Mark", "Sem-OIU"]
    c2 = [PALETTE[0], PALETTE[3], PALETTE[2], PALETTE[4]]
    arr2 = [fpr4090["repetitive"]["scores"][s] for s in s2]
    bp2 = ax2.boxplot(arr2, tick_labels=s2, patch_artist=True, widths=0.5,
                      medianprops={"color": "black", "lw": 1.3},
                      flierprops={"marker": "o", "markersize": 3.0, "alpha": 0.6})
    for patch, col in zip(bp2["boxes"], c2):
        patch.set_facecolor(col); patch.set_alpha(0.65)
    ax2.axhline(4.0, ls="--", color="#B22222", lw=1.0)
    for idx, s in enumerate(s2, start=1):
        st = fpr4090["repetitive"]["stats"][s]
        ax2.text(idx, max(st["max"] + 0.35, 4.35),
                 f"FPR={st['fpr_z4']*100:.1f}%\nσ={st['std']:.2f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                 color="#B22222" if st["fpr_z4"] > 0 else "#006400")
    ax2.set_title("(b) Qwen3-4B Repetitive Unwatermarked (N=100)", fontsize=9.2, fontweight="bold")
    ax2.set_ylim(-3.6, 6.8)

    fig.suptitle("Null Calibration & Variance Inflation Ablation: Deduplication Restores Exact Unit Variance (0% FPR)",
                 fontsize=10.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_v2_fpr_ablation.png", bbox_inches="tight")
    plt.close(fig)


def make_delta_sweep(delta_rows) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.5))
    for scheme, label, col, ls in [
        ("kgw", "KGW (h=1)", PALETTE[3], "--"),
        ("oiu_mark", "OIU-Mark", PALETTE[2], "-"),
    ]:
        rows = sorted([r for r in delta_rows if r["scheme"] == scheme], key=lambda r: r["delta"])
        ds = [r["delta"] for r in rows]
        ax1.plot(ds, [(1.0 - r["asr_local_edit"]) * 100 for r in rows], marker="o", lw=2.0, ls=ls, color=col, label=f"{label} vs LocalEdit")
        ax1.plot(ds, [(1.0 - r["asr_pbsa"]) * 100 for r in rows], marker="s", lw=1.5, ls=":", color=col, alpha=0.85, label=f"{label} vs PBSA")
        ax2.plot(ds, [r["auc_clean"] for r in rows], marker="^", lw=1.8, ls=ls, color=col, label=f"{label} Clean AUC")
        ax2.plot(ds, [r["q_ppl_retention"] for r in rows], marker="o", lw=1.5, ls=":", color=col, alpha=0.85, label=f"{label} PPL Q")

    ax1.set_xlabel("Logit Bias δ", fontsize=9.0)
    ax1.set_ylabel("Post-Attack Survival Rate (1 − ASR, %) ↑", fontsize=8.8)
    ax1.set_title("(a) Edit Robustness vs. Bias δ (BigramLM, N=40)", fontsize=9.3, fontweight="bold")
    ax1.set_ylim(-5, 108)
    ax1.legend(fontsize=7.6, loc="center right")

    ax2.axhline(0.90, ls="--", color="#D55E00", lw=0.95, label="Quality gate (0.90)")
    ax2.set_xlabel("Logit Bias δ", fontsize=9.0)
    ax2.set_ylabel("Clean AUC / Fluency Retention Q ↑", fontsize=8.8)
    ax2.set_title("(b) Clean Detectability & Quality Retention vs. δ", fontsize=9.3, fontweight="bold")
    ax2.set_ylim(0.80, 1.02)
    ax2.legend(fontsize=7.4, loc="lower right", ncol=1)

    fig.tight_layout()
    fig.savefig(FIGS / "fig_v2_delta_sweep.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    exp1 = json.loads((V2 / "exp1_bigram.json").read_text())
    exp2a = json.loads((V2 / "exp2a_gpt2.json").read_text())
    exp3 = json.loads((V2 / "exp3_fpr_ablation.json").read_text())
    exp4 = json.loads((V2 / "exp4_delta_sweep.json").read_text())
    exp4090 = json.loads((V4090 / "exp_4090_main.json").read_text())
    fpr4090 = json.loads((V4090 / "exp_4090_fpr.json").read_text())
    bpe4090 = json.loads((V4090 / "exp_4090_bpe_ablation.json").read_text())
    corrs4090 = json.loads((V4090 / "exp_4090_correlations.json").read_text())

    make_heatmap(exp1, exp2a, exp4090)
    make_bpe_and_semoiu(bpe4090, exp4090)
    make_pareto_qwen(exp4090)
    make_metric_misranking(exp4090, corrs4090)
    make_fpr_ablation(exp3, fpr4090)
    make_delta_sweep(exp4)

    # Also compute pooled 3-model correlations (Bigram + GPT-2 + Qwen3-4B)
    from markstrip import metrics as M
    r1 = [r for dm in exp1["records"].values() for a, rl in dm.items() if a != "none" for r in rl]
    r2 = [r for dm in exp2a["records"].values() for a, rl in dm.items() if a != "none" for r in rl]
    r3 = [r for dm in exp4090["records"].values() for a, rl in dm.items() if a != "none" for r in rl]
    pooled = r1 + r2 + r3
    for label, subset in [("Bigram (n=960)", r1), ("GPT-2 (n=420)", r2), ("Qwen3-4B (n=960)", r3), ("Pooled 3-Model (n=2340)", pooled)]:
        c = M.metric_correlations([x["sem_proxy"] for x in subset], [x["sem_judge"] for x in subset])
        ce = M.metric_correlations([x["sem_embed"] for x in subset], [x["sem_judge"] for x in subset])
        print(f"{label:24s}: Proxy-Judge r={c['pearson_r']:+.3f} [{c['pearson_ci_low']:+.3f},{c['pearson_ci_high']:+.3f}] rho={c['spearman_rho']:+.3f} tau={c['kendall_tau']:+.3f} | Embed-Judge r={ce['pearson_r']:+.3f}")

    # Also print exact two-pass repair bigram/content reduction stats on Qwen3-4B
    print("\n=== Two-Pass Repair Lexical Reduction Stats (Qwen3-4B) ===")
    for dname in ("KGW", "Unigram-Raw", "OIU-Mark", "Sem-OIU"):
        for r in exp4090["rows"][dname]:
            if r["attack"] in ("two_pass_repair", "two_pass_lexical_repair"):
                print(dname, r["attack"], {k: round(v, 3) for k, v in r.items() if "frac" in k})

    print("\nGenerated all 6 data figures successfully!")


if __name__ == "__main__":
    main()
