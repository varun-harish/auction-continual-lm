"""Generate Figure 1: Before/After audit of Exp 6/7 vs Track A (Goals 1 & 2)."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import t as t_dist

from core.paths import results_dir


def ci95(vals):
    a = np.asarray(vals, dtype=np.float64)
    if len(a) < 2:
        return 0.0
    return float(t_dist.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))


def exp7_honest_bytes(runs):
    """Honest fp32 byte accounting of Exp 7: LM + int32 indices + bidders + H=262141 trackers."""
    base, delta, idx, bid, trk = [], [], [], [], []
    for r in runs:
        p = r["params"]
        n_reg = r["n_regions_final"]
        base.append(p["base_r0_params"] * 4 / 1e6)
        delta.append((p["total_lm_params"] - p["base_r0_params"]) * 4 / 1e6)
        idx.append(p["total_index_int32"] * 4 / 1e6)
        bid.append(p["total_bidder_params"] * 4 / 1e6)
        trk.append(n_reg * (262141 + 2 * 2048) * 4 / 1e6)
    return dict(
        base=np.mean(base),
        delta=np.mean(delta),
        idx=np.mean(idx),
        bid=np.mean(bid),
        trk=np.mean(trk),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot Exp 6/7 vs Track A honest-byte and forgetting audit.")
    ap.add_argument("--out-dir", type=str, default=str(results_dir("track_a_zero_replay_deltas")))
    ap.add_argument("--exp6-json", type=str, default=str(results_dir("exp6_cl_baselines", "exp6_merged.json")))
    ap.add_argument("--exp7-json", type=str, default=str(results_dir("exp7_transfer_compression", "exp7_3seed_merged.json")))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    exp6 = json.loads(Path(args.exp6_json).read_text())
    exp7 = json.loads(Path(args.exp7_json).read_text())
    dev4 = json.loads((out_dir / "dev4_5seed.json").read_text())

    e7_res = exp7["scenarios"]["real_v2048"]["results"]
    e7_fw = [r for r in e7_res if r["method"] == "full_warm"]
    e7_d32 = [r for r in e7_res if r["method"] == "delta_eh_shU32_hb_r8"]
    e7_d16 = [r for r in e7_res if r["method"] == "delta_eh_shU16_hb_r8"]

    ta_res = dev4["results"]
    ta_fw = [r for r in ta_res if r["method"] == "zr_full_warm"]
    ta_d32 = [r for r in ta_res if r["method"] == "zr_delta_shU32_r8"]
    ta_d16 = [r for r in ta_res if r["method"] == "zr_delta_shU16_r8"]

    labels = [
        "Exp 7\nfull_warm",
        "Track A\nfull_warm",
        "Exp 7\nshU32+r8",
        "Track A\nshU32+r8",
        "Exp 7\nshU16+r8",
        "Track A\nshU16+r8",
    ]
    groups = [e7_fw, ta_fw, e7_d32, ta_d32, e7_d16, ta_d16]
    is_ta = [False, True, False, True, False, True]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0))

    # Panel 1: Honest End-to-End Byte Breakdown
    ax = axes[0]
    xs = np.arange(len(labels))
    b_base, b_del, b_bid, b_trk, b_ood = [], [], [], [], []
    for g, ta in zip(groups, is_ta):
        if not ta:
            hb = exp7_honest_bytes(g)
            b_base.append(hb["base"])
            b_del.append(hb["delta"] + hb["idx"])
            b_bid.append(hb["bid"])
            b_trk.append(hb["trk"])
            b_ood.append(0.0)
        else:
            b_base.append(np.mean([r["bytes"]["base_lm_bytes"] / 1e6 for r in g]))
            b_del.append(np.mean([(r["bytes"]["delta_only_bytes"] + r["bytes"]["index_bytes"]) / 1e6 for r in g]))
            b_bid.append(np.mean([r["bytes"]["bidder_bytes"] / 1e6 for r in g]))
            b_trk.append(np.mean([r["bytes"]["tracker_frozen_bytes"] / 1e6 for r in g]))
            b_ood.append(np.mean([r["bytes"]["ood_buf_bytes"] / 1e6 for r in g]))
    b_base, b_del, b_bid, b_trk, b_ood = map(np.array, (b_base, b_del, b_bid, b_trk, b_ood))
    ax.bar(xs, b_base, color="#34495e", label="Base LM (fp32)", width=0.66)
    ax.bar(xs, b_del, bottom=b_base, color="#27ae60", label="Child Δ weights", width=0.66)
    ax.bar(xs, b_bid, bottom=b_base + b_del, color="#f39c12", label="Bidder heads", width=0.66)
    ax.bar(xs, b_trk, bottom=b_base + b_del + b_bid, color="#d9534f", label="Density trackers", width=0.66)
    ax.bar(xs, b_ood, bottom=b_base + b_del + b_bid + b_trk, color="#9b59b6", label="OOD buf (uint16)", width=0.66)
    tot = b_base + b_del + b_bid + b_trk + b_ood
    for i, v in enumerate(tot):
        ax.text(i, v + 0.18, f"{v:.2f}M", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, tot.max() * 1.16)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Honest End-to-End Bytes (MB)")
    ax.set_title("Goal 1: Hidden Tracker Bloat Eliminated", fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Mean Forgetting (Before vs After, incl. max seed marker)
    ax = axes[1]
    f_mu = [np.mean([r["mean_forgetting"] for r in g]) for g in groups]
    f_ci = [ci95([r["mean_forgetting"] for r in g]) for g in groups]
    f_mx = [np.max([r["mean_forgetting"] for r in g]) for g in groups]
    cols = ["#d9534f" if not t else "#27ae60" for t in is_ta]
    ax.bar(xs, f_mu, yerr=f_ci, color=cols, alpha=0.88, capsize=4, width=0.62)
    ax.scatter(xs, f_mx, color="#111111", marker="^", s=42, zorder=5, label="Worst single seed")
    ax.axhline(0.02, color="#2c3e50", ls="--", lw=1.0, alpha=0.7, label="Target ≤ 0.02")
    ax.legend(
        handles=[
            Patch(color="#d9534f", alpha=0.88, label="Exp 7 (n=3)"),
            Patch(color="#27ae60", alpha=0.88, label="Track A (n=5)"),
            plt.Line2D([], [], color="#111111", marker="^", ls="None", markersize=6.5, label="Worst single seed"),
            plt.Line2D([], [], color="#2c3e50", ls="--", lw=1.0, label="Target ≤ 0.02"),
        ],
        fontsize=7.4,
        loc="upper right",
    )
    ax.set_ylim(-0.36, 0.60)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Mean Forgetting (nats)")
    ax.set_title("Goal 2: Warm-Start Routing Aliasing Fixed", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Loss vs Honest End-to-End Bytes (real4_v2048, incl. Exp 6 baselines)
    ax = axes[2]
    e6_seq = exp6["scenarios"]["sequential"]["summary"]
    for bm, lbl, col, mk in [
        ("dense", "Dense", "#7f8c8d", "s"),
        ("dense_ewc", "EWC", "#d9534f", "s"),
        ("dense_lwf", "LwF", "#e67e22", "s"),
        ("dense_er_5pct", "ER-5%", "#17a2b8", "o"),
        ("dense_er_10pct", "ER-10%", "#0275d8", "o"),
        ("joint_oracle", "Joint", "#000000", "*"),
    ]:
        if bm not in e6_seq:
            continue
        s = e6_seq[bm]
        raw_b = s["stored_raw_seqs"] * 65 * 2 / 1e6
        e2e = s["total_stored_floats_mean"] * 4 / 1e6 + raw_b
        ax.scatter(e2e, s["all4_mean"], color=col, marker=mk, s=95 if mk != "*" else 160, zorder=4)
        ax.annotate(lbl, (e2e, s["all4_mean"]), xytext=(4, 2), textcoords="offset points", fontsize=7.6)

    for g, lbl, col in [
        (e7_fw, "Exp7 fw", "#c0392b"),
        (e7_d32, "Exp7 shU32", "#e74c3c"),
        (ta_fw, "TA fw", "#1e8449"),
        (ta_d32, "TA shU32", "#27ae60"),
        (ta_d16, "TA shU16", "#2ecc71"),
    ]:
        if lbl.startswith("Exp7"):
            hb = exp7_honest_bytes(g)
            x_v = hb["base"] + hb["delta"] + hb["idx"] + hb["bid"] + hb["trk"]
        else:
            x_v = np.mean([r["bytes"]["total_bytes_end_to_end"] / 1e6 for r in g])
        y_v = np.mean([r["final_mean_loss"] for r in g])
        ax.scatter(x_v, y_v, color=col, marker="D", s=85, zorder=5)
        ax.annotate(
            lbl,
            (x_v, y_v),
            xytext=(4, -9 if "shU32" in lbl and "TA" in lbl else 3),
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold" if lbl.startswith("TA") else "normal",
        )
    ax.set_xlim(1.2, 12.6)
    ax.set_xlabel("Honest End-to-End Bytes (MB, fp32 + uint16/uint4)")
    ax.set_ylabel("Final All-4 Test Loss (nats)")
    ax.set_title("Loss vs Honest Bytes (real4_v2048)", fontweight="bold")
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Track A Audit Fix: Exp 7 (n=3, H=262k + Bidder) vs Track A (n=5, CMM 2x16381 u4, Zero Bidder/Replay)",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_p = out_dir / "fig1_goal12_exp7_vs_tracka.png"
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
