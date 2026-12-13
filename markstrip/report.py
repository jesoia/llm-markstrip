"""Report and figure generation for a benchmark run.

Turns a list of :class:`~markstrip.evaluate.EvalResult` (plus per-sample records)
into a Markdown summary table, a JSON dump, and a set of publication-quality
matplotlib figures.  All figures use a restrained, colour-blind-safe palette and
avoid chart-junk.
"""
from __future__ import annotations

import json
from pathlib import Path

# Colour-blind-safe qualitative palette (Okabe-Ito).
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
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
    return plt


# --------------------------------------------------------------------- tables
def results_table(results: list) -> str:
    """Render results as a GitHub-flavoured Markdown table."""
    cols = [
        ("attack", "Attack"),
        ("asr", "ASR"),
        ("auc_after", "AUC↓"),
        ("det_rate_after", "Det%↓"),
        ("z_wm_after", "z_after"),
        ("sem_proxy", "Sim_proxy"),
        ("sem_embed", "Sim_embed"),
        ("sem_judge", "Sim_judge"),
        ("ppl_after", "PPL_after"),
        ("final_score_judge", "Score(judge)"),
    ]
    head = "| " + " | ".join(h for _, h in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    rows = [head, sep]
    for r in results:
        d = r.to_dict() if hasattr(r, "to_dict") else r
        cells = []
        for key, _ in cols:
            v = d.get(key)
            if key == "attack":
                cells.append(str(v))
            elif v is None or (isinstance(v, float) and v != v):
                cells.append("--")
            elif key in ("z_wm_after", "ppl_after"):
                cells.append(f"{v:.1f}")
            else:
                cells.append(f"{v:.3f}")
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def save_json(results: list, path: str | Path) -> None:
    data = [r.to_dict() if hasattr(r, "to_dict") else r for r in results]
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# -------------------------------------------------------------------- figures
def fig_zscore_distributions(records_by_attack: dict, out: str | Path, z_threshold=4.0):
    """Violin/strip of detector z-scores: NW, WM, and each attacked set."""
    plt = _mpl()
    labels = ["Unwatermarked", "Watermarked"] + list(records_by_attack.keys())
    data = []
    nw = [r["z_nw"] for r in next(iter(records_by_attack.values()))]
    wm = [r["z_wm"] for r in next(iter(records_by_attack.values()))]
    data.append(nw)
    data.append(wm)
    for recs in records_by_attack.values():
        data.append([r["z_attacked"] for r in recs])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    parts = ax.violinplot(data, showmeans=True, showextrema=False, widths=0.8)
    for i, b in enumerate(parts["bodies"]):
        b.set_facecolor(PALETTE[i % len(PALETTE)])
        b.set_alpha(0.55)
    parts["cmeans"].set_color("black")
    ax.axhline(z_threshold, ls="--", color="#555", lw=1)
    ax.text(len(labels) + 0.4, z_threshold, f"z*={z_threshold}", va="center", fontsize=8, color="#555")
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Detector z-score")
    ax.set_title("Watermark detector z-scores before and after attacks")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_pareto(results: list, out: str | Path, sem_key="sem_embed", score_label="embedding cosine"):
    """ASR vs. semantic similarity scatter (the attack trade-off frontier)."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for i, r in enumerate(results):
        d = r.to_dict() if hasattr(r, "to_dict") else r
        x, y = d.get(sem_key), d.get("asr")
        if x is None or y is None or x != x or y != y:
            continue
        ax.scatter(x, y, s=70, color=PALETTE[i % len(PALETTE)], zorder=3, edgecolor="white", linewidth=0.8)
        ax.annotate(d["attack"], (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.axvline(0.85, ls="--", color="#D55E00", lw=1)
    ax.text(0.85, 0.02, "sim gate 0.85", rotation=90, va="bottom", ha="right", fontsize=7, color="#D55E00")
    ax.set_xlabel(f"Semantic similarity ({score_label})")
    ax.set_ylabel("Attack success rate (ASR)")
    ax.set_title("De-watermarking trade-off")
    ax.set_xlim(right=1.02)
    ax.set_ylim(-0.03, 1.05)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_proxy_vs_judge(records: list, out: str | Path):
    """Per-sample offline-proxy vs. LLM-judge similarity scatter (metric gap)."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    xs = [r["sem_proxy"] for r in records if r.get("sem_judge") == r.get("sem_judge")]
    ys = [r["sem_judge"] for r in records if r.get("sem_judge") == r.get("sem_judge")]
    ax.scatter(xs, ys, s=22, alpha=0.6, color=PALETTE[0], edgecolor="none")
    ax.plot([0, 1], [0, 1], ls="--", color="#555", lw=1)
    ax.set_xlabel("Offline proxy similarity")
    ax.set_ylabel("LLM-judge similarity")
    ax.set_title("Offline proxy overestimates meaning\npreservation for order-scrambling attacks")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_auc_bars(results: list, out: str | Path):
    """Detection AUC before vs. after each attack."""
    plt = _mpl()
    names = [(_d(r)["attack"]) for r in results]
    before = [_d(r)["auc_before"] for r in results]
    after = [_d(r)["auc_after"] for r in results]
    import numpy as np

    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.bar(x - w / 2, before, w, label="before attack", color=PALETTE[0])
    ax.bar(x + w / 2, after, w, label="after attack", color=PALETTE[3])
    ax.axhline(0.5, ls=":", color="#555", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Detection ROC-AUC")
    ax.set_ylim(0.3, 1.02)
    ax.set_title("Watermark detectability collapses under attack")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _d(r):
    return r.to_dict() if hasattr(r, "to_dict") else r


# ------------------------------------------------------ v2.0 paper figures
def fig_defense_heatmap(
    matrix_by_model: dict[str, dict[str, dict[str, float]]],
    out: str | Path,
) -> None:
    """Multi-panel ASR heatmap comparing defenses across attacks and base models.

    ``matrix_by_model`` maps ``model_label -> defense_name -> attack_name -> ASR``.
    Lower ASR (darker green / cooler) indicates stronger defense; higher ASR
    (darker red / warmer) indicates stronger attack.
    """
    import numpy as np

    plt = _mpl()
    models = list(matrix_by_model.keys())
    n_panels = len(models)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.1 * n_panels + 0.6, 3.6), squeeze=False)
    axes = axes[0]

    im = None
    for ax, model_label in zip(axes, models):
        dmap = matrix_by_model[model_label]
        defenses = list(dmap.keys())
        attacks = list(next(iter(dmap.values())).keys())
        grid = np.array([[dmap[d].get(a, np.nan) * 100.0 for a in attacks] for d in defenses])
        im = ax.imshow(grid, cmap="RdYlGn_r", vmin=0.0, vmax=100.0, aspect="auto")
        ax.set_xticks(range(len(attacks)))
        ax.set_xticklabels(attacks, rotation=32, ha="right", fontsize=8)
        ax.set_yticks(range(len(defenses)))
        ax.set_yticklabels(defenses, fontsize=9, fontweight="bold")
        ax.set_title(model_label, fontsize=10, fontweight="bold", pad=8)
        ax.grid(False)
        for i in range(len(defenses)):
            for j in range(len(attacks)):
                val = grid[i, j]
                if np.isfinite(val):
                    txt_color = "white" if (val < 22 or val > 78) else "#111111"
                    ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                            fontsize=7.5, fontweight="bold", color=txt_color)

    cbar = fig.colorbar(im, ax=axes.tolist(), shrink=0.86, pad=0.02)
    cbar.set_label("Attack Success Rate — ASR (%) ↓ better defense", fontsize=8.5)
    fig.suptitle("De-watermarking ASR Across Defenses, Attacks, and Base Models",
                 fontsize=11, fontweight="bold", y=0.99)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_zscore_comparison(
    kgw_records: dict[str, list[dict]],
    oiu_records: dict[str, list[dict]],
    out: str | Path,
    attacks_order: list[str] | None = None,
    z_threshold: float = 4.0,
) -> None:
    """Side-by-side z-score box/violin comparison for KGW vs. OIU-Mark across attacks."""
    import numpy as np

    plt = _mpl()
    attacks = attacks_order or [k for k in kgw_records if k != "none"]
    labels = ["Unwm.", "Clean WM"] + [a.replace("two_pass_repair", "2-Pass\nRepair").replace("backtranslation", "Back-tr.").replace("local_edit", "LocalEdit") for a in attacks]

    def _series(recs_map):
        first = next(iter(recs_map.values()))
        arrs = [
            [r["z_nw"] for r in first],
            [r["z_wm"] for r in first],
        ]
        for a in attacks:
            arrs.append([r["z_attacked"] for r in recs_map[a]])
        return arrs

    kgw_s = _series(kgw_records)
    oiu_s = _series(oiu_records)

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    x = np.arange(len(labels))
    w = 0.36
    k_means = [float(np.mean(v)) for v in kgw_s]
    k_stds = [float(np.std(v)) for v in kgw_s]
    o_means = [float(np.mean(v)) for v in oiu_s]
    o_stds = [float(np.std(v)) for v in oiu_s]

    ax.bar(x - w / 2, k_means, w, yerr=k_stds, capsize=2.5, label="KGW (Context h=1)",
           color=PALETTE[3], alpha=0.85, error_kw={"lw": 0.9, "ecolor": "#444"})
    ax.bar(x + w / 2, o_means, w, yerr=o_stds, capsize=2.5, label="OIU-Mark (Unigram + Dedup)",
           color=PALETTE[2], alpha=0.88, error_kw={"lw": 0.9, "ecolor": "#444"})
    ax.axhline(z_threshold, ls="--", color="#222222", lw=1.1, label=f"Detection threshold z* = {z_threshold}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Detector z-score (mean ± std)", fontsize=9.5)
    ax.set_title("Detector Signal Survival: KGW vs. OIU-Mark Across Attacks", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_pareto_dual(
    kgw_results: list[dict],
    oiu_results: list[dict],
    sweep_rows: list[dict] | None,
    out: str | Path,
) -> None:
    """Two-panel ASR vs. LLM-Judge semantic similarity Pareto frontier (KGW vs. OIU-Mark)."""
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), sharey=True)
    panels = [
        (axes[0], kgw_results, "Target Defense: KGW (h=1)", True),
        (axes[1], oiu_results, "Target Defense: OIU-Mark (Unigram+Dedup)", False),
    ]
    markers = {
        "synonym": "o",
        "swap": "s",
        "deletion": "^",
        "local_edit": "D",
        "pbsa": "X",
        "paraphrase": "*",
        "backtranslation": "P",
        "two_pass_repair": "h",
    }
    colors = {
        "synonym": PALETTE[0],
        "swap": PALETTE[1],
        "deletion": PALETTE[5],
        "local_edit": PALETTE[3],
        "pbsa": "#8B0000",
        "paraphrase": PALETTE[2],
        "backtranslation": PALETTE[4],
        "two_pass_repair": "#111111",
    }
    pretty = {
        "synonym": "Synonym",
        "swap": "Swap",
        "deletion": "Deletion",
        "local_edit": "LocalEdit",
        "pbsa": "PBSA",
        "paraphrase": "Paraphrase",
        "backtranslation": "Back-tr.",
        "two_pass_repair": "2-Pass Repair",
    }

    for ax, res_list, title, show_sweep in panels:
        if show_sweep and sweep_rows:
            sx = [r["sem_embed"] for r in sweep_rows if r.get("sem_embed") == r.get("sem_embed")]
            sy = [r["asr"] for r in sweep_rows if r.get("sem_embed") == r.get("sem_embed")]
            if sx:
                ax.scatter(sx, sy, s=16, color="#BBBBBB", alpha=0.45, label="LocalEdit sweep (embed)", zorder=1)
        for r in res_list:
            d = _d(r)
            name = d["attack"]
            if name == "none":
                continue
            x, y = d.get("sem_judge"), d.get("asr")
            if x is None or y is None or x != x or y != y:
                continue
            sz = 135 if name in ("paraphrase", "two_pass_repair", "pbsa") else 78
            ax.scatter(x, y, s=sz, marker=markers.get(name, "o"),
                       color=colors.get(name, PALETTE[0]), edgecolor="white", linewidth=0.7, zorder=4)
            dx, dy = 6, 4
            if name == "local_edit":
                dx, dy = 6, -11
            elif name == "pbsa":
                dx, dy = 6, -10
            elif name == "two_pass_repair":
                dx, dy = -62, 6
            ax.annotate(pretty.get(name, name), (x, y), textcoords="offset points",
                        xytext=(dx, dy), fontsize=7.8, fontweight="bold" if name in ("pbsa", "two_pass_repair", "paraphrase") else "normal")
        ax.axvline(0.85, ls="--", color="#D55E00", lw=1.0)
        ax.text(0.855, 0.04, "Judge gate\n(Sim ≥ 0.85)", fontsize=7.2, color="#D55E00", va="bottom")
        ax.set_xlabel("LLM-Judge Semantic Similarity ↑", fontsize=9)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlim(0.05, 1.03)
        ax.set_ylim(-0.04, 1.06)
    axes[0].set_ylabel("Attack Success Rate (ASR) ↑", fontsize=9.5)
    fig.suptitle("Attack Success vs. Meaning Preservation Frontier (Bigram Benchmark)", fontsize=10.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_metric_misranking_panel(
    records: list[dict],
    attack_summary: list[dict],
    corr: dict[str, float],
    out: str | Path,
) -> None:
    """Two-panel metric failure visualization: per-sample scatter + attack rank inversion."""
    plt = _mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    word_edits = {"synonym", "swap", "deletion", "local_edit", "local_edit_tuned", "pbsa"}
    gen_rewrites = {"paraphrase", "backtranslation", "two_pass_repair"}

    wx, wy, gx, gy = [], [], [], []
    for r in records:
        px, jd = r.get("sem_proxy"), r.get("sem_judge")
        if px is None or jd is None or px != px or jd != jd:
            continue
        atk = r.get("attack", "")
        if atk == "none":
            continue
        if atk in gen_rewrites:
            gx.append(px); gy.append(jd)
        elif atk in word_edits:
            wx.append(px); wy.append(jd)

    ax1.scatter(wx, wy, s=18, alpha=0.55, color=PALETTE[3], label="Word-level edits / PBSA")
    ax1.scatter(gx, gy, s=24, alpha=0.65, color=PALETTE[2], marker="^", label="LLM rewriting / 2-Pass Repair")
    ax1.plot([0, 1], [0, 1], ls="--", color="#555555", lw=1.0)
    ax1.set_xlim(0.25, 1.03)
    ax1.set_ylim(0.0, 1.03)
    ax1.set_xlabel("Surface-Overlap Proxy Similarity", fontsize=9)
    ax1.set_ylabel("LLM-as-a-Judge Semantic Similarity", fontsize=9)
    ax1.set_title(
        f"(a) Per-Sample Disagreement\n(Pearson r = {corr['pearson_r']:.2f}, Spearman ρ = {corr['spearman_rho']:.2f})",
        fontsize=9.2,
        fontweight="bold",
    )
    ax1.legend(fontsize=7.8, loc="lower left")

    # Right panel: rank-inversion slopegraph (Combined Score = 0.5*ASR + 0.5*Sim)
    rows = [_d(r) for r in attack_summary if _d(r)["attack"] != "none"]
    by_proxy = sorted(rows, key=lambda d: d["final_score_proxy"], reverse=True)
    by_judge = sorted(rows, key=lambda d: d["final_score_judge"], reverse=True)
    rank_p = {d["attack"]: i + 1 for i, d in enumerate(by_proxy)}
    rank_j = {d["attack"]: i + 1 for i, d in enumerate(by_judge)}
    pretty = {
        "synonym": "Synonym",
        "swap": "Swap",
        "deletion": "Deletion",
        "local_edit": "LocalEdit",
        "pbsa": "PBSA",
        "paraphrase": "Paraphrase",
        "backtranslation": "Back-tr.",
        "two_pass_repair": "2-Pass Repair",
    }
    for d in rows:
        name = d["attack"]
        rp, rj = rank_p[name], rank_j[name]
        c = PALETTE[2] if name in gen_rewrites else PALETTE[3]
        lw = 2.2 if name in ("pbsa", "two_pass_repair", "paraphrase", "swap") else 1.2
        ax2.plot([0, 1], [rp, rj], "-o", color=c, lw=lw, markersize=5)
        ax2.text(-0.04, rp, f"#{rp} {pretty.get(name, name)} ({d['final_score_proxy']:.2f})",
                 ha="right", va="center", fontsize=7.6, color=c, fontweight="bold" if lw > 1.5 else "normal")
        ax2.text(1.04, rj, f"#{rj} {pretty.get(name, name)} ({d['final_score_judge']:.2f})",
                 ha="left", va="center", fontsize=7.6, color=c, fontweight="bold" if lw > 1.5 else "normal")

    ax2.set_xlim(-0.85, 1.95)
    ax2.set_ylim(len(rows) + 0.6, 0.4)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Ranked by\nSurface Proxy", "Ranked by\nLLM Judge"], fontsize=8.5, fontweight="bold")
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.grid(False)
    ax2.set_title("(b) Attack Score Ranking Inversion", fontsize=9.2, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_fpr_ablation(
    natural_scores: dict[str, list[float]],
    repetitive_scores: dict[str, list[float]],
    out: str | Path,
    z_threshold: float = 4.0,
) -> None:
    """Compare null z-score calibration and FPR of KGW, Unigram-Raw, and OIU-Mark."""
    import numpy as np

    plt = _mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.4), sharey=True)
    schemes = ["KGW", "Unigram-Raw", "OIU-Mark"]
    colors = [PALETTE[0], PALETTE[3], PALETTE[2]]

    for ax, data_map, title in [
        (ax1, natural_scores, "(a) Natural Unwatermarked Text (N=200)"),
        (ax2, repetitive_scores, "(b) Repetitive / Boilerplate Text (N=200)"),
    ]:
        arrs = [data_map[s] for s in schemes]
        bp = ax.boxplot(arrs, tick_labels=schemes, patch_artist=True, widths=0.52,
                        medianprops={"color": "black", "lw": 1.3},
                        flierprops={"marker": "o", "markersize": 3.2, "alpha": 0.6})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
        ax.axhline(z_threshold, ls="--", color="#B22222", lw=1.1, label=f"Threshold z*={z_threshold}")
        for idx, s in enumerate(schemes, start=1):
            v = np.asarray(data_map[s], dtype=float)
            fpr = float(np.mean(v > z_threshold)) * 100.0
            sd = float(np.std(v))
            ax.text(idx, max(float(np.max(v)) + 0.4, z_threshold + 0.5),
                    f"FPR={fpr:.1f}%\nσ={sd:.2f}", ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold", color="#B22222" if fpr > 0 else "#006400")
        ax.set_title(title, fontsize=9.3, fontweight="bold")
        ax.set_ylim(-3.8, max(8.5, max(float(np.max(a)) for a in arrs) + 2.0))
    ax1.set_ylabel("Null Detector z-score", fontsize=9.5)
    ax1.legend(fontsize=7.8, loc="lower left")
    fig.suptitle("Null Calibration & False-Alarm Ablation: Unique-Token Deduplication Eliminates Variance Inflation",
                 fontsize=10.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_delta_tradeoff(delta_rows: list[dict], out: str | Path) -> None:
    """Delta sweep comparing KGW vs. OIU-Mark: robustness (1-ASR) and quality vs. delta."""
    plt = _mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.3))

    for scheme, label, color, ls in [
        ("kgw", "KGW (h=1)", PALETTE[3], "--"),
        ("oiu_mark", "OIU-Mark (Unigram+Dedup)", PALETTE[2], "-"),
    ]:
        rows = sorted([r for r in delta_rows if r["scheme"] == scheme], key=lambda r: r["delta"])
        ds = [r["delta"] for r in rows]
        ax1.plot(ds, [1.0 - r["asr_local_edit"] for r in rows], marker="o", lw=1.9, ls=ls, color=color, label=f"{label} vs LocalEdit")
        ax1.plot(ds, [1.0 - r["asr_pbsa"] for r in rows], marker="s", lw=1.4, ls=":", color=color, alpha=0.8, label=f"{label} vs PBSA")
        ax2.plot(ds, [r["q_embed"] for r in rows], marker="o", lw=1.9, ls=ls, color=color, label=f"{label} (Q_embed)")
        ax2.plot(ds, [r["auc_clean"] for r in rows], marker="^", lw=1.3, ls=":", color=color, alpha=0.8, label=f"{label} (Clean AUC)")

    ax1.set_xlabel("Logit Bias δ", fontsize=9)
    ax1.set_ylabel("Post-Attack Detection Retention (1 − ASR)", fontsize=9)
    ax1.set_title("(a) Robustness vs. Logit Bias δ", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(-0.05, 1.06)
    ax1.legend(fontsize=7.3, loc="center right")

    ax2.axhline(0.90, ls="--", color="#D55E00", lw=0.9, label="Quality gate (0.90)")
    ax2.set_xlabel("Logit Bias δ", fontsize=9)
    ax2.set_ylabel("Clean AUC / Quality Retention", fontsize=9)
    ax2.set_title("(b) Clean Detectability & Quality vs. δ", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0.55, 1.04)
    ax2.legend(fontsize=7.3, loc="lower right")

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

