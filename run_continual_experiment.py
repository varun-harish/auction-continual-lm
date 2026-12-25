"""
CLI runner for the 4-Stage Zero-Replay Continual Scaling & Autonomous Spawning benchmark.

Stages (0% replay of earlier domains):
  Stage 0: 100% stories -> Stage 1: 100% python -> Stage 2: 100% math -> Stage 3: 100% json_sql
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel
import torch

from continual_brain import ContinualRunConfig, run_continual_experiment
from data import DOMAIN_NAMES, load_or_build_dataset
from flops import ModelConfig


ALL_METHODS = ["dense", "std_moe_lb", "std_moe_spawn", "auction_moe", "joint_oracle"]


def summarize_continual(results: List[Dict[str, Any]], methods: List[str]) -> Dict[str, Any]:
    by_m: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    for r in results:
        by_m[r["method"]].append(r)

    summary: Dict[str, Any] = {}
    print("\n" + "=" * 124)
    print(
        f"{'Method':<14} | {'All-4 Mean':>13} | {'Worst Dom':>10} | {'Forgetting':>11} | "
        f"{'d0/d1/d2/d3 Final Loss':>27} | {'Reg':>4} | {'NMI':>6} | {'Pur':>6} | {'Ovh%':>5}"
    )
    print("-" * 124)

    for m in methods:
        runs = by_m[m]
        if not runs:
            continue
        all4 = np.array([r["final_mean_loss"] for r in runs])
        worst = np.array([r["final_max_loss"] for r in runs])
        fgt = np.array([r["mean_forgetting"] for r in runs])
        per_d = np.mean([r["final_per_domain"] for r in runs], axis=0)
        nreg = np.mean([r["n_regions_final"] for r in runs])
        nmi = np.mean([r["final_nmi"] for r in runs])
        pur = np.mean([r["final_purity"] for r in runs])
        ovh = np.mean([100.0 * r["flops"]["overhead_frac"] for r in runs])
        sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0

        summary[m] = {
            "n_seeds": len(runs),
            "all4_mean": float(all4.mean()),
            "all4_std": sd(all4),
            "worst_mean": float(worst.mean()),
            "forgetting_mean": float(fgt.mean()),
            "forgetting_std": sd(fgt),
            "per_domain_mean": per_d.tolist(),
            "n_regions_mean": float(nreg),
            "nmi_mean": float(nmi),
            "purity_mean": float(pur),
            "overhead_pct": float(ovh),
        }
        d_str = "/".join(f"{v:.2f}" for v in per_d)
        print(
            f"{m:<14} | {all4.mean():6.3f}±{sd(all4):5.3f} | {worst.mean():10.3f} | "
            f"{fgt.mean():+11.4f} | {d_str:>27} | {nreg:4.1f} | {nmi:6.3f} | "
            f"{pur*100:5.1f}% | {ovh:4.1f}%"
        )

    print("=" * 124)

    # Print auto-spawn events and confusion matrix for auction_moe
    auc_runs = by_m.get("auction_moe", [])
    if auc_runs:
        print("\nAutonomous Spawn Events (auction_moe — zero stage notifications):")
        for r in auc_runs:
            ev_str = ", ".join(
                f"R{e['new_region']}@step{e['global_step']}(stage={e['true_stage']}, bid={e.get('win_bid', e.get('win_bid_ema'))})"
                for e in r["spawn_events"]
            )
            print(f"  seed={r['seed']} (final regions={r['n_regions_final']}): {ev_str}")
        print("\nFinal Routing Confusion Matrix (auction_moe, seed 0):")
        cm = np.asarray(auc_runs[0]["final_conf_mat"])
        for d_i, row in enumerate(cm):
            print(f"  {DOMAIN_NAMES[d_i]:<9}: {row.tolist()}")

    sp_runs = by_m.get("std_moe_spawn", [])
    if sp_runs:
        print("\nFinal Routing Confusion Matrix (std_moe_spawn [oracle-notified], seed 0):")
        cm = np.asarray(sp_runs[0]["final_conf_mat"])
        for d_i, row in enumerate(cm):
            print(f"  {DOMAIN_NAMES[d_i]:<9}: {row.tolist()}")

    if "auction_moe" in by_m and len(by_m["auction_moe"]) >= 2:
        a_runs = sorted(by_m["auction_moe"], key=lambda r: r["seed"])
        a_vals = np.array([r["final_mean_loss"] for r in a_runs])
        print("\nPaired comparisons on Final All-4 Loss (auction_moe - baseline; negative = auction better):")
        summary["paired_tests"] = {}
        for base in ("dense", "std_moe_lb", "std_moe_spawn", "joint_oracle"):
            if base in by_m and len(by_m[base]) == len(a_runs):
                b_runs = sorted(by_m[base], key=lambda r: r["seed"])
                b_vals = np.array([r["final_mean_loss"] for r in b_runs])
                diff = a_vals - b_vals
                t_stat, p_val = ttest_rel(a_vals, b_vals)
                summary["paired_tests"][base] = {
                    "diff_mean": float(diff.mean()),
                    "diff_std": float(diff.std(ddof=1)),
                    "t_stat": float(t_stat),
                    "p_val": float(p_val),
                }
                print(
                    f"  auction_moe vs {base:<13}: delta = {diff.mean():+.4f} ± {diff.std(ddof=1):.4f} "
                    f"(t = {t_stat:+.2f}, p = {p_val:.4f})"
                )

    return summary


def plot_continual(
    results: List[Dict[str, Any]],
    methods: List[str],
    out_png: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    x = np.arange(len(methods))
    w = 0.36

    # Panel 1: Final All-4 Mean Loss & Forgetting
    ax = axes[0]
    all4 = [np.mean([r["final_mean_loss"] for r in results if r["method"] == m]) for m in methods]
    fgt = [np.mean([r["mean_forgetting"] for r in results if r["method"] == m]) for m in methods]
    ax.bar(x - w / 2, all4, width=w, label="Final All-4 Mean Loss", color="#0275d8", alpha=0.85)
    ax.bar(x + w / 2, fgt, width=w, label="Mean Forgetting (d0-d2)", color="#d9534f", alpha=0.80)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=18, ha="right")
    ax.set_ylabel("Cross-Entropy Loss (nats)")
    ax.set_title("Zero-Replay Continual Scaling (Equal FLOPs)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    # Panel 2: Per-Domain Final Loss across all 4 sequential domains
    ax = axes[1]
    dom_x = np.arange(4)
    colors = {
        "dense": "#d9534f",
        "std_moe_lb": "#f0ad4e",
        "std_moe_spawn": "#9b59b6",
        "auction_moe": "#0275d8",
        "joint_oracle": "#5cb85c",
    }
    for m in methods:
        runs = [r for r in results if r["method"] == m]
        if not runs:
            continue
        mu = np.mean([r["final_per_domain"] for r in runs], axis=0)
        ls = "--" if m == "joint_oracle" else "-"
        ax.plot(dom_x, mu, marker="o", lw=2, ls=ls, color=colors.get(m, "black"), label=m)
    ax.set_xticks(dom_x)
    ax.set_xticklabels([f"S{i}: {DOMAIN_NAMES[i]}" for i in range(4)], rotation=12)
    ax.set_ylabel("Final Test Loss after Stage 3 (nats)")
    ax.set_title("Retention Across All 4 Sequential Stages")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Autonomous Brain Routing Map (auction_moe, seed 0)
    ax = axes[2]
    auc_runs = [r for r in results if r["method"] == "auction_moe"]
    if auc_runs:
        cm = np.asarray(auc_runs[0]["final_conf_mat"], dtype=np.float64)
        cm_norm = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(cm.shape[1]))
        ax.set_xticklabels([f"R{i}" for i in range(cm.shape[1])])
        ax.set_yticks(range(4))
        ax.set_yticklabels(DOMAIN_NAMES[:4])
        ax.set_xlabel("Auto-Spawned Brain Region")
        ax.set_ylabel("True Hidden Domain")
        ax.set_title(f"auction_moe Autonomous Routing (NMI={auc_runs[0]['final_nmi']:.3f})")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm_norm[i, j]
                ax.text(
                    j, i, f"{val*100:.0f}%",
                    ha="center", va="center",
                    color=("white" if val > 0.5 else "black"),
                    fontsize=9, fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-Stage Zero-Replay Continual Brain Benchmark")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--methods", type=str, nargs="+", default=ALL_METHODS)
    parser.add_argument("--steps-per-stage", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--attn-lora-rank", type=int, default=0)
    parser.add_argument("--attn-lora-alpha", type=float, default=None)
    parser.add_argument("--attn-lora-init", type=str, default="normal", choices=["normal", "kaiming"])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out-dir", type=str, default="/Volumes/Extreme SSD/bids_experiments")
    parser.add_argument("--tag", type=str, default="continual_v1")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_or_build_dataset(cache_dir=str(out_dir / "data_cache"))
    model_cfg = ModelConfig(vocab_size=int(bundle["vocab_size"]), seq_len=int(bundle["seq_len"]))

    print(
        f"4-Stage Zero-Replay Continual Brain | seeds={args.seeds} | "
        f"{args.steps_per_stage} steps/stage (4 stages = {4*args.steps_per_stage} total, B={args.batch_size})"
    )

    all_results: List[Dict[str, Any]] = []
    for seed in args.seeds:
        for method in args.methods:
            rcfg = ContinualRunConfig(
                method=method,
                seed=seed,
                batch_size=args.batch_size,
                steps_per_stage=args.steps_per_stage,
                attn_lora_rank=args.attn_lora_rank,
                attn_lora_alpha=args.attn_lora_alpha,
                attn_lora_init=args.attn_lora_init,
            )
            res = run_continual_experiment(bundle, model_cfg, rcfg)
            all_results.append(res)
            d_str = "/".join(f"{v:.2f}" for v in res["final_per_domain"])
            print(
                f"  seed={seed} {method:<13} | all4={res['final_mean_loss']:.4f} "
                f"fgt={res['mean_forgetting']:+.4f} [{d_str}] | "
                f"reg={res['n_regions_final']} NMI={res['final_nmi']:.3f} "
                f"pur={res['final_purity']*100:5.1f}% ovh={res['flops']['overhead_frac']*100:4.2f}% "
                f"({res['wall_sec']:.1f}s)",
                flush=True,
            )

    summary = summarize_continual(all_results, args.methods)
    json_path = out_dir / f"{args.tag}.json"
    with open(json_path, "w") as f:
        json.dump({"args": vars(args), "summary": summary, "results": all_results}, f, indent=2)

    png_path = out_dir / f"{args.tag}.png"
    plot_continual(
        all_results,
        args.methods,
        png_path,
        title=f"4-Stage Zero-Replay Continual Scaling ({len(args.seeds)} seed(s), Equal FLOPs)",
    )
    print(f"\nSaved logs: {json_path}")
    print(f"Saved plot: {png_path}")


if __name__ == "__main__":
    main()
