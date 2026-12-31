"""Generate Figure 3: Honest 1-pass long-stream & fixed-byte-budget ER crossover (no extrapolations)."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.paths import results_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot honest 1-pass ER crossover vs Track A zero-replay deltas.")
    ap.add_argument("--out-dir", type=str, default=str(results_dir("track_a_zero_replay_deltas")))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    sources = [
        out_dir / "crossover_st40_s0.json",
        out_dir / "main12_v2k_T64_5seed.json",
        out_dir / "crossover_st80_extra_s0.json",
        out_dir / "crossover_st160_s0.json",
        out_dir / "crossover_st320_s0.json",
    ]
    by_m_st = {}
    for p in sources:
        d = json.loads(p.read_text())
        for r in d["results"]:
            if r["seed"] != 0:
                continue
            m = r["method"]
            if m not in (
                "dense_er_1pct",
                "dense_er_5pct",
                "dense_er_10pct",
                "dense_er_20pct",
                "dense_er_bytematched",
                "zr_delta_shU16_r8",
            ):
                continue
            st = int(r["steps_per_stage"])
            by_m_st.setdefault(m, {}).setdefault(st, []).append(r)

    styles = {
        "dense_er_1pct": ("ER-1%", "#f39c12", ":", "s"),
        "dense_er_5pct": ("ER-5%", "#17a2b8", "--", "o"),
        "dense_er_10pct": ("ER-10%", "#0275d8", "--", "o"),
        "dense_er_20pct": ("ER-20%", "#004085", "-", "^"),
        "dense_er_bytematched": ("ER byte-matched (4.29 MB)", "#9b59b6", "-", "v"),
        "zr_delta_shU16_r8": ("ZR-shU16+r8 (0% replay)", "#1e8449", "-", "D"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1))
    for m, (lbl, col, ls, mk) in styles.items():
        if m not in by_m_st:
            continue
        sts = sorted(by_m_st[m].keys())
        xs = np.array([st * 12 * 32 * 64 / 1e6 for st in sts])
        mb = np.array([np.mean([r["bytes"]["total_bytes_end_to_end"] / 1e6 for r in by_m_st[m][st]]) for st in sts])
        ls_v = np.array([np.mean([r["final_mean_loss"] for r in by_m_st[m][st]]) for st in sts])
        fg_v = np.array([np.mean([r["mean_forgetting"] for r in by_m_st[m][st]]) for st in sts])
        lw = 2.6 if "zr_delta" in m or "bytematched" in m else 1.7
        axes[0].plot(xs, mb, label=lbl, color=col, ls=ls, marker=mk, lw=lw, markersize=7)
        axes[1].plot(xs, fg_v, label=lbl, color=col, ls=ls, marker=mk, lw=lw, markersize=7)
        axes[2].plot(xs, ls_v, label=lbl, color=col, ls=ls, marker=mk, lw=lw, markersize=7)

    axes[0].axhline(4.288, color="#1e8449", ls=":", lw=1.0, alpha=0.5)
    axes[0].annotate(
        "ER-20% crosses\nZR-shU16 (4.86 > 4.29 MB)",
        xy=(7.86, 4.857),
        xytext=(4.45, 3.55),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#004085", alpha=0.92, lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#004085", lw=1.1),
        fontsize=7.6,
        color="#004085",
        fontweight="bold",
    )
    axes[0].set_ylim(1.5, 5.25)
    axes[0].set_xlabel("1-Pass Stream Length (M tokens, 12 real domains)")
    axes[0].set_ylabel("Honest End-to-End Bytes (MB)")
    axes[0].set_title("Storage Scaling (Real Measured Points)", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.2, loc="lower left")

    axes[1].axhline(0.0, color="black", ls="--", lw=0.8, alpha=0.5)
    axes[1].annotate(
        "st=40 < cooldown=45\n(R=6 boundary)",
        xy=(0.98, 0.506),
        xytext=(1.55, 0.88),
        arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.0),
        fontsize=7.3,
        color="#1e8449",
    )
    axes[1].set_xlabel("1-Pass Stream Length (M tokens, 12 real domains)")
    axes[1].set_ylabel("Mean Forgetting (nats)")
    axes[1].set_title("Forgetting vs Stream Length", fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel("1-Pass Stream Length (M tokens, 12 real domains)")
    axes[2].set_ylabel("Final 12-Domain Test Loss (nats)")
    axes[2].set_title("Final Loss vs Stream Length", fontweight="bold")
    axes[2].set_ylim(3.9, 6.9)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(
        "Honest 1-Pass Long-Stream & Fixed-Byte-Budget ER Crossover (seed=0, No Extrapolations; V=2048, T=64, L=3, d=64)",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_p = out_dir / "fig3_er_crossover.png"
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
