"""Generate Figure 4: Scaled-up 12-domain L4/d128/T128/V4096 (7.43 MB base) + 2-pass reuse summary."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.paths import results_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot scaled 12-domain L4/d128/T128/V4096 summary.")
    ap.add_argument("--out-dir", type=str, default=str(results_dir("track_a_zero_replay_deltas")))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    base_d = json.loads((out_dir / "scale12_v4k_T128_baselines_s0.json").read_text())
    zr_d = json.loads((out_dir / "scale12_v4k_T128_probe_s0.json").read_text())
    runs = base_d["results"] + zr_d["results"]
    order = ["dense", "dense_ewc", "dense_lwf", "dense_er_5pct", "zr_delta_shU16_r8", "joint_oracle"]
    by_m = {r["method"]: r for r in runs}
    runs_ord = [by_m[m] for m in order if m in by_m]

    labels = ["dense", "EWC\n(oracle)", "LwF\n(oracle)", "ER-5%\n(replay)", "ZR-shU16+r8\n(0% replay)", "joint\n(IID)"]
    colors = ["#7f8c8d", "#d9534f", "#e67e22", "#17a2b8", "#1e8449", "#000000"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel 1: Honest End-to-End Byte Breakdown (MB)
    ax = axes[0]
    xs = np.arange(len(runs_ord))
    b_base = np.array([r["bytes"]["base_lm_bytes"] / 1e6 for r in runs_ord])
    b_del = np.array([r["bytes"]["delta_only_bytes"] / 1e6 for r in runs_ord])
    b_trk = np.array([(r["bytes"]["tracker_frozen_bytes"] + r["bytes"]["ood_buf_bytes"]) / 1e6 for r in runs_ord])
    b_ext = np.array([r["bytes"]["extra_model_bytes"] / 1e6 for r in runs_ord])
    b_rep = np.array([r["bytes"]["replay_bytes"] / 1e6 for r in runs_ord])
    ax.bar(xs, b_base, color="#34495e", label="Base LM (fp32)", width=0.64)
    ax.bar(xs, b_del, bottom=b_base, color="#27ae60", label="11 Child Δ weights", width=0.64)
    ax.bar(xs, b_trk, bottom=b_base + b_del, color="#f39c12", label="CMM + OOD buf (5.6% Δ)", width=0.64)
    ax.bar(xs, b_ext, bottom=b_base + b_del + b_trk, color="#d9534f", label="EWC/LwF aux state", width=0.64)
    ax.bar(xs, b_rep, bottom=b_base + b_del + b_trk + b_ext, color="#9b59b6", label="Replay uint16", width=0.64)
    tot = b_base + b_del + b_trk + b_ext + b_rep
    for i, v in enumerate(tot):
        ax.text(i, v + 0.4, f"{v:.2f}M", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, tot.max() * 1.15)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Honest End-to-End Bytes (MB)")
    ax.set_title("Scaled 12-Dom Storage (Base = 7.43 MB)", fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Final 12-Domain Loss
    ax = axes[1]
    losses = [r["final_mean_loss"] for r in runs_ord]
    ax.bar(xs, losses, color=colors, width=0.62, alpha=0.9)
    for i, v in enumerate(losses):
        ax.text(i, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(4.0, 7.65)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Final 12-Domain Test Loss (nats)")
    ax.set_title("Final Loss (L=4, d=128, T=128, V=4096)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Mean Forgetting (excl. joint IID oracle)
    ax = axes[2]
    r_f = runs_ord[:-1]
    l_f = labels[:-1]
    c_f = colors[:-1]
    xf = np.arange(len(r_f))
    fgts = [r["mean_forgetting"] for r in r_f]
    ax.bar(xf, fgts, color=c_f, width=0.62, alpha=0.9)
    for i, v in enumerate(fgts):
        ax.text(i, v + 0.03, f"{v:+.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, 1.85)
    ax.set_xticks(xf)
    ax.set_xticklabels(l_f, fontsize=8.0)
    ax.set_ylabel("Mean Forgetting (nats)")
    ax.set_title("Forgetting (10/11 ZR domains ≤ +0.013)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Scaled Held-Out Interleaved 12-Domain Real Text (V=4096, T=128, L=4, d=128, st=60, seed=0, Locked Thresholds)",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_p = out_dir / "fig4_scale12_v4k_T128.png"
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
