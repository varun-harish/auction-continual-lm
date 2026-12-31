"""
Publication-style summary plots for Experiment 2 (Messy Continual Streams).

Produces a multi-panel PNG summarizing all 3 scenarios:
  Row 1 (bars): Final All-4 Mean Loss & Mean Forgetting per method (mean ± std across seeds)
  Row 2 (heatmaps): Seed-0 routing confusion matrices for baseline vs bigram_v2 auction_moe
                    (including the junk audit row for gradual_junk!).
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "dense": "#d9534f",
    "std_moe_lb": "#f0ad4e",
    "auction_moe": "#e67e22",
    "auction_bigram_v2": "#0275d8",
    "auction_bigram_v2_skipj": "#17a2b8",
    "auction_fullcov_emb": "#9b59b6",
    "joint_oracle": "#5cb85c",
}

LABELS = {
    "dense": "dense",
    "std_moe_lb": "std_moe_lb",
    "auction_moe": "auction\n(baseline)",
    "auction_bigram_v2": "auction\n(bigram_v2)",
    "auction_bigram_v2_skipj": "auction\n(bigram+skipj)",
    "auction_fullcov_emb": "auction\n(fullcov_emb)",
    "joint_oracle": "joint_oracle",
}


def plot_messy_suite(data: Dict[str, Any], out_png: Path, title: str) -> None:
    scenarios = list(data["scenarios"].keys())
    n_sc = len(scenarios)
    fig, axes = plt.subplots(2, n_sc, figsize=(5.8 * n_sc, 9.0))
    if n_sc == 1:
        axes = axes.reshape(2, 1)

    for col, sc in enumerate(scenarios):
        sc_data = data["scenarios"][sc]
        results = sc_data["results"]
        dom_names = sc_data["domain_names"]
        methods = list(dict.fromkeys(r["method"] for r in results))

        # Row 0: All-4 Mean Loss & Forgetting
        ax = axes[0, col]
        x = np.arange(len(methods))
        w = 0.37
        all4_mu = [np.mean([r["final_mean_loss"] for r in results if r["method"] == m]) for m in methods]
        all4_sd = [
            np.std([r["final_mean_loss"] for r in results if r["method"] == m], ddof=1)
            if sum(1 for r in results if r["method"] == m) > 1 else 0.0
            for m in methods
        ]
        fgt_mu = [np.mean([r["mean_forgetting"] for r in results if r["method"] == m]) for m in methods]
        fgt_sd = [
            np.std([r["mean_forgetting"] for r in results if r["method"] == m], ddof=1)
            if sum(1 for r in results if r["method"] == m) > 1 else 0.0
            for m in methods
        ]
        ax.bar(x - w / 2, all4_mu, width=w, yerr=all4_sd, capsize=3,
               label="All-4 Final Loss", color="#0275d8", alpha=0.88)
        ax.bar(x + w / 2, fgt_mu, width=w, yerr=fgt_sd, capsize=3,
               label="Mean Forgetting (d0-d2)", color="#d9534f", alpha=0.82)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(m, m) for m in methods], fontsize=8, rotation=16, ha="right")
        ax.set_ylabel("Loss / Forgetting (nats)")
        sep = sc_data.get("separation", {})
        d_str = f" (Mahal {sep['offdiag_cohen_d_mean']:.1f}σ)" if "offdiag_cohen_d_mean" in sep else ""
        ax.set_title(f"{sc}{d_str}", fontsize=11, fontweight="bold")
        ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
        ax.grid(True, axis="y", alpha=0.3)
        if col == 0:
            ax.legend(fontsize=8, loc="upper right")

        # Annotate region counts above All-4 bars with clean headroom
        y_hi = max(
            max(all4_mu[i] + all4_sd[i] for i in range(len(methods))),
            max(fgt_mu[i] + fgt_sd[i] for i in range(len(methods))),
        )
        y_lo = min(0.0, min(fgt_mu[i] - fgt_sd[i] for i in range(len(methods))))
        y_span = max(0.5, y_hi - y_lo)
        ax.set_ylim(bottom=y_lo - 0.06 * y_span, top=y_hi + 0.20 * y_span)
        for i, m in enumerate(methods):
            if "auction" in m:
                nreg = np.mean([r["n_regions_final"] for r in results if r["method"] == m])
                ax.text(i - w / 2, all4_mu[i] + all4_sd[i] + 0.03 * y_span, f"R={nreg:.1f}",
                        ha="center", va="bottom", fontsize=7.5, color="#025aa5", fontweight="bold")

        # Row 1: Confusion Matrix heatmap for auction_bigram_v2 (fallback auction_moe)
        ax = axes[1, col]
        pick = None
        for cand in ("auction_bigram_v2", "auction_moe"):
            c_runs = [r for r in results if r["method"] == cand]
            if c_runs:
                pick = sorted(c_runs, key=lambda r: r["seed"])[0]
                break
        if pick is not None:
            cm = np.asarray(pick["final_conf_mat"], dtype=np.float64)
            row_labels = list(dom_names[:4])
            if sc == "gradual_junk" and pick.get("final_junk_routes") is not None:
                jr = np.asarray(pick["final_junk_routes"], dtype=np.float64)[None, :]
                cm = np.vstack([cm, jr])
                row_labels.append("junk (audit)")
            cm_norm = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
            ax.set_xticks(range(cm.shape[1]))
            ax.set_xticklabels([f"R{i}" for i in range(cm.shape[1])])
            ax.set_yticks(range(len(row_labels)))
            ax.set_yticklabels(row_labels)
            ax.set_xlabel("Auto-Spawned Region")
            ax.set_ylabel("True Hidden Domain")
            reuse_t = (
                f", R0_reuse={pick['r0_reuse_frac']*100:.0f}%"
                if pick.get("r0_reuse_frac") is not None else ""
            )
            ax.set_title(
                f"{pick['method']} seed={pick['seed']}\n"
                f"NMI={pick['final_nmi']:.3f}, R={pick['n_regions_final']}{reuse_t}",
                fontsize=9.5,
            )
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    v = cm_norm[i, j]
                    ax.text(j, i, f"{v*100:.0f}%", ha="center", va="center",
                            color=("white" if v > 0.5 else "black"),
                            fontsize=8.5, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_baseline_vs_fixed(data: Dict[str, Any], out_png: Path, title: str) -> None:
    """Side-by-side confusion matrices comparing baseline auction_moe vs auction_bigram_v2."""
    scenarios = list(data["scenarios"].keys())
    n_sc = len(scenarios)
    fig, axes = plt.subplots(2, n_sc, figsize=(5.2 * n_sc, 7.6))
    if n_sc == 1:
        axes = axes.reshape(2, 1)

    for col, sc in enumerate(scenarios):
        sc_data = data["scenarios"][sc]
        dom_names = sc_data["domain_names"]
        for row_i, mname in enumerate(["auction_moe", "auction_bigram_v2"]):
            ax = axes[row_i, col]
            runs = [r for r in sc_data["results"] if r["method"] == mname]
            if not runs:
                ax.set_visible(False)
                continue
            pick = sorted(runs, key=lambda r: r["seed"])[0]
            cm = np.asarray(pick["final_conf_mat"], dtype=np.float64)
            rlabels = list(dom_names[:4])
            if sc == "gradual_junk" and pick.get("final_junk_routes") is not None:
                cm = np.vstack([cm, np.asarray(pick["final_junk_routes"], dtype=np.float64)[None, :]])
                rlabels.append("junk")
            cm_norm = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
            ax.set_xticks(range(cm.shape[1]))
            ax.set_xticklabels([f"R{i}" for i in range(cm.shape[1])])
            ax.set_yticks(range(len(rlabels)))
            ax.set_yticklabels(rlabels)
            ax.set_title(
                f"{sc} | {mname}\nAll-4={pick['final_mean_loss']:.2f}, "
                f"fgt={pick['mean_forgetting']:+.2f}, NMI={pick['final_nmi']:.3f}, R={pick['n_regions_final']}",
                fontsize=9,
            )
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    v = cm_norm[i, j]
                    ax.text(j, i, f"{v*100:.0f}%", ha="center", va="center",
                            color=("white" if v > 0.5 else "black"), fontsize=8, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    jp = Path(sys.argv[1])
    data = json.loads(jp.read_text())
    plot_messy_suite(data, jp.with_suffix(".png"), f"Experiment 2: Messy Continual Streams ({jp.stem})")
    plot_baseline_vs_fixed(data, jp.with_name(jp.stem + "_routing_diff.png"),
                           f"Routing Comparison: baseline vs bigram_v2 ({jp.stem})")
