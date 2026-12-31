"""Generate the master 2x3 summary figure for Experiment 5 (3-seed results)."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.paths import results_dir


OUT = results_dir('exp5_semantic_shifts')


def _load(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def _bar_panel(ax, summary: dict, order: list, labels: dict, title: str, show_legend: bool = False) -> None:
    ms = [m for m in order if m in summary]
    x = np.arange(len(ms))
    w = 0.37
    mu_l = [summary[m]["all4_mean"] for m in ms]
    sd_l = [summary[m]["all4_std"] for m in ms]
    mu_f = [summary[m]["forgetting_mean"] for m in ms]
    sd_f = [summary[m]["forgetting_std"] for m in ms]
    ax.bar(x - w / 2, mu_l, width=w, yerr=sd_l, capsize=2.5, label="All-4 Loss", color="#0275d8", alpha=0.88)
    ax.bar(x + w / 2, mu_f, width=w, yerr=sd_f, capsize=2.5, label="Forgetting (d0-d2)", color="#d9534f", alpha=0.80)
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(m, m) for m in ms], fontsize=7.5, rotation=22, ha="right")
    ax.set_ylabel("nats", fontsize=8.5)
    ax.set_title(title, fontsize=10.0, fontweight="bold")
    ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax.grid(True, axis="y", alpha=0.3)
    y_hi = max(max(mu_l[i] + sd_l[i] for i in range(len(ms))), max(mu_f[i] + sd_f[i] for i in range(len(ms))))
    y_lo = min(0.0, min(mu_f[i] - sd_f[i] for i in range(len(ms))))
    span = max(0.3, y_hi - y_lo)
    ax.set_ylim(y_lo - 0.08 * span, y_hi + 0.25 * span)
    for i, m in enumerate(ms):
        txt = f"{mu_l[i]:.2f}"
        if m.startswith("auction_"):
            txt += f"\n{summary[m]['overhead_pct']:.1f}%"
        ax.text(i - w / 2, mu_l[i] + sd_l[i] + 0.02 * span, txt, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#024d8c")
    if show_legend:
        ax.legend(fontsize=7.3, loc="upper right")


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser(description="Generate Experiment 5 2x3 summary figure.")
    ap.add_argument("--out-dir", type=str, default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.out_dir)

    diag = _load("diag_semantic_separation.json")["benchmarks"]
    f_seq = _load("exp5_facts_seq_3seed.json")["runs"]["same_style_facts__sequential"]["summary"]
    f_gj = _load("exp5_facts_gj_3seed.json")["runs"]["same_style_facts__gradual_junk"]["summary"]
    g_seq = _load("exp5_gut_clean_seq_3seed.json")["runs"]["real_gutenberg_4_clean__sequential"]["summary"]
    e4_s = _load("exp5_exp4reg_3seed.json")["runs"]["exp4_real_text__sequential"]["summary"]
    e4_g = _load("exp5_exp4reg_3seed.json")["runs"]["exp4_real_text__gradual_junk"]["summary"]

    labels = {
        "dense": "dense",
        "std_moe_lb": "std_moe_lb",
        "auction_bigram": "bigram\n(preq_mad)",
        "auction_s0_proto": "s0_proto\n(L3 mahal)",
        "auction_neural_full": "neural_full\n(all-reg NLL)",
        "auction_hybrid": "hybrid\n(bi+loss)",
        "joint_oracle": "joint_oracle",
        "oracle_region": "oracle_reg",
    }

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.6))

    # (0, 0): Pre-training Cohen-d separation across all 4 benchmarks
    ax = axes[0, 0]
    bms = ["exp4_real_text", "same_style_facts", "real_gutenberg_4_clean", "real_py_stdlib"]
    b_lbls = ["exp4\n(distinct)", "facts\n(4g=.998)", "gutenberg4\n(2g=.798)", "py_stdlib\n(2g=.642)"]
    x = np.arange(len(bms))
    w = 0.25
    s_bi = [diag[b]["bigram_r0_cohen_d_mean"] for b in bms]
    s_s0 = [diag[b]["s0_proto"]["L3_full_mahal"]["mean_cohen_d"] for b in bms]
    s_nl = [diag[b]["r0_nll_cohen_d_mean"] for b in bms]
    for i, (nm, vals, col) in enumerate([("Bigram (preq_mad)", s_bi, "#d9534f"), ("S0-L3 full_mahal", s_s0, "#9b59b6"), ("R0 LM NLL", s_nl, "#0275d8")]):
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, alpha=0.88, label=nm)
        for bx, v in zip(bars, vals):
            y_pos = v + 0.15 if v >= 0 else v - 0.15
            va = "bottom" if v >= 0 else "top"
            ax.text(bx.get_x() + bx.get_width() / 2, y_pos, f"{v:.1f}", ha="center", va=va, fontsize=6.0)
    ax.axhline(0.0, color="black", lw=0.7)
    ax.axhline(1.5, color="black", ls="--", lw=0.8, alpha=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(b_lbls, fontsize=8.0)
    ax.set_ylabel("Mean Cohen's d (d0 vs d1..d3)")
    ax.set_ylim(-1.6, 10.6)
    ax.set_title("A. Stage-0 Separation (Bigram vs Neural)", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    # (0, 1): same_style_facts sequential (n=3)
    _bar_panel(
        axes[0, 1], f_seq,
        ["dense", "std_moe_lb", "auction_bigram", "auction_s0_proto", "auction_neural_full", "auction_hybrid", "joint_oracle", "oracle_region"],
        labels, "B. same_style_facts — sequential (n=3)", show_legend=True,
    )

    # (0, 2): same_style_facts gradual_junk (n=3)
    _bar_panel(
        axes[0, 2], f_gj,
        ["dense", "auction_bigram", "auction_neural_full", "auction_hybrid", "joint_oracle"],
        labels, "C. same_style_facts — gradual_junk (n=3)",
    )

    # (1, 0): real_gutenberg_4_clean sequential (n=3)
    _bar_panel(
        axes[1, 0], g_seq,
        ["dense", "auction_bigram", "auction_hybrid", "oracle_region", "joint_oracle"],
        labels, "D. real_gutenberg_4_clean — seq (n=3, boundary)",
    )

    # (1, 1): exp4_real_text regression (seq & gradual_junk, n=3)
    ax = axes[1, 1]
    groups = [("seq\nbigram", e4_s["auction_bigram"]), ("seq\nhybrid", e4_s["auction_hybrid"]), ("grad_junk\nbigram", e4_g["auction_bigram"]), ("grad_junk\nhybrid", e4_g["auction_hybrid"])]
    xg = np.arange(len(groups))
    ml = [g[1]["all4_mean"] for g in groups]
    sl = [g[1]["all4_std"] for g in groups]
    bars = ax.bar(xg, ml, width=0.58, yerr=sl, capsize=3, color=["#e67e22", "#0275d8", "#e67e22", "#0275d8"], alpha=0.88)
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax.set_ylabel("All-4 Final Loss (nats)", fontsize=8.5)
    ax.set_ylim(4.5, 5.25)
    ax.set_title("E. exp4_real_text Regression (n=3, Lexical)", fontsize=10.0, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    for bx, g in zip(bars, groups):
        sm = g[1]
        ax.text(bx.get_x() + bx.get_width() / 2, sm["all4_mean"] + sm["all4_std"] + 0.015,
                f"{sm['all4_mean']:.2f}\nNMI={sm['nmi_mean']:.2f}\n{sm['overhead_pct']:.1f}% ovh",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    # (1, 2): Overhead % vs NMI tradeoff for auction_hybrid across all 4 regimes
    ax = axes[1, 2]
    pts = [
        ("exp4 seq", e4_s["auction_hybrid"]["overhead_pct"], e4_s["auction_hybrid"]["nmi_mean"], "#2ca02c"),
        ("exp4 gj", e4_g["auction_hybrid"]["overhead_pct"], e4_g["auction_hybrid"]["nmi_mean"], "#17becf"),
        ("facts seq", f_seq["auction_hybrid"]["overhead_pct"], f_seq["auction_hybrid"]["nmi_mean"], "#0275d8"),
        ("facts gj", f_gj["auction_hybrid"]["overhead_pct"], f_gj["auction_hybrid"]["nmi_mean"], "#1f77b4"),
        ("gut4 seq", g_seq["auction_hybrid"]["overhead_pct"], g_seq["auction_hybrid"]["nmi_mean"], "#ff7f0e"),
        ("facts seq\n(neural_full)", f_seq["auction_neural_full"]["overhead_pct"], f_seq["auction_neural_full"]["nmi_mean"], "#9b59b6"),
        ("facts seq\n(bigram)", f_seq["auction_bigram"]["overhead_pct"], f_seq["auction_bigram"]["nmi_mean"], "#d9534f"),
    ]
    for lbl, ov, nm, col in pts:
        ax.scatter(ov, nm, s=95, color=col, edgecolor="black", linewidth=0.6, zorder=4)
        dx, dy = 0.7, -0.02
        if "exp4" in lbl:
            dy = -0.05 if "gj" in lbl else 0.02
        if "facts seq\n(neural_full)" in lbl:
            dx, dy = -6.5, -0.08
        if "facts seq\n(bigram)" in lbl:
            dx, dy = 0.8, 0.02
        if "facts gj" in lbl:
            dx, dy = 0.8, -0.05
        if "facts seq" == lbl:
            dx, dy = 0.8, -0.04
        ax.text(ov + dx, nm + dy, lbl, fontsize=6.7, color=col, fontweight="bold")
    ax.set_xlabel("Exact Billed Routing Overhead (%)", fontsize=8.5)
    ax.set_ylabel("Final Routing NMI", fontsize=8.5)
    ax.set_xlim(-1.0, 32.5)
    ax.set_ylim(-0.08, 1.12)
    ax.grid(True, alpha=0.3)
    ax.set_title("F. Overhead % vs Routing NMI (n=3)", fontsize=10.0, fontweight="bold")

    fig.suptitle(
        "Experiment 5: Subtle Same-Style Semantic Shifts — Falsifying Bigrams & Validating Lazy Neural-Loss Hybrid",
        fontsize=12.8, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.5, w_pad=1.8)
    out_png = OUT / "exp5_master_summary.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
