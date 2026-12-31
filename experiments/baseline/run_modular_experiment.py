"""
CLI runner for the Modular Brain ("Auction-Routed Regions") single-model benchmark.

Evaluates 4 architectures at exact equal total FLOPs across 2 phases:
  - Phase 1 (Unsupervised Organization): 3 hidden domains [stories, python, math], E=3 regions.
  - Phase 2 (Independent Scaling): Unseen 4th domain [json_sql] enters stream; modular models
    freeze Phase 1 backbone & regions 0..2 and spawn Region 3.

Methods:
  1. dense        : Standard single-FFN SmallGPT (equal active FLOPs)
  2. std_moe      : Top-1 learned linear router, NO load-balance loss (collapse baseline)
  3. std_moe_lb   : Top-1 learned linear router + Switch load-balance loss (MoE baseline)
  4. auction_moe  : Bottom-up embedded region bidders + primal-dual budget shadow prices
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

from core.paths import results_dir
from core.data import DOMAIN_NAMES, load_or_build_dataset
from core.flops import ModelConfig
from core.modular_brain import ModularRunConfig, run_modular_experiment


ALL_METHODS = ["dense", "std_moe", "std_moe_lb", "auction_moe"]


def summarize_modular(results: List[Dict[str, Any]], methods: List[str]) -> Dict[str, Any]:
    by_m: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    for r in results:
        by_m[r["method"]].append(r)

    summary: Dict[str, Any] = {}
    print("\n" + "=" * 124)
    print(
        f"{'Method':<12} | {'P1 OldLoss':>13} | {'P1 NMI':>7} | {'P1 Pur':>7} | {'Act':>3} | "
        f"{'P2 OldLoss':>10} | {'Forget':>8} | {'P2 New(d3)':>13} | {'P2 All4':>13} | "
        f"{'P2 NMI':>6} | {'d3->R3':>6} | {'Ovh%':>5}"
    )
    print("-" * 124)

    for m in methods:
        runs = by_m[m]
        if not runs:
            continue
        p1_old = np.array([r["phase1"]["old_mean_loss"] for r in runs])
        p1_nmi = np.array([r["phase1"]["nmi"] for r in runs])
        p1_pur = np.array([r["phase1"]["purity"] for r in runs])
        p1_act = np.array([r["phase1"]["active_regions"] for r in runs])

        p2_old = np.array([r["phase2"]["old_mean_loss"] for r in runs])
        forget = np.array([r["phase2"]["forgetting"] for r in runs])
        p2_new = np.array([r["phase2"]["new_domain_loss"] for r in runs])
        p2_all = np.array([r["phase2"]["all4_mean_loss"] for r in runs])
        p2_nmi = np.array([r["phase2"]["nmi_all4"] for r in runs])
        d3_r3 = np.array([r["phase2"]["new_to_new_frac"] for r in runs])
        ovh = np.array(
            [
                100.0
                * (r["phase1"]["flops"]["overhead_flops"] + r["phase2"]["flops"]["overhead_flops"])
                / (r["phase1"]["flops"]["total_flops"] + r["phase2"]["flops"]["total_flops"])
                for r in runs
            ]
        )

        sd = lambda arr: float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        summary[m] = {
            "n_seeds": len(runs),
            "p1_old_mean": float(p1_old.mean()),
            "p1_old_std": sd(p1_old),
            "p1_nmi_mean": float(p1_nmi.mean()),
            "p1_purity_mean": float(p1_pur.mean()),
            "p1_active_mean": float(p1_act.mean()),
            "p2_old_mean": float(p2_old.mean()),
            "forgetting_mean": float(forget.mean()),
            "p2_new_mean": float(p2_new.mean()),
            "p2_new_std": sd(p2_new),
            "p2_all4_mean": float(p2_all.mean()),
            "p2_all4_std": sd(p2_all),
            "p2_nmi_mean": float(p2_nmi.mean()),
            "d3_to_r3_mean": float(d3_r3.mean()),
            "overhead_pct_mean": float(ovh.mean()),
        }
        print(
            f"{m:<12} | {p1_old.mean():6.4f}±{sd(p1_old):5.4f} | {p1_nmi.mean():7.3f} | "
            f"{p1_pur.mean()*100:6.1f}% | {p1_act.mean():3.1f} | "
            f"{p2_old.mean():10.4f} | {forget.mean():+8.4f} | {p2_new.mean():6.4f}±{sd(p2_new):5.4f} | "
            f"{p2_all.mean():6.4f}±{sd(p2_all):5.4f} | {p2_nmi.mean():6.3f} | "
            f"{d3_r3.mean()*100:5.1f}% | {ovh.mean():4.1f}%"
        )

    print("=" * 124)

    # Print sample routing confusion matrix (seed 0) for each modular method
    print("\nPhase 2 Routing Confusion Matrices (seed 0; rows=domains [stories,python,math,json_sql], cols=regions):")
    for m in methods:
        runs = by_m[m]
        if not runs or m == "dense":
            continue
        cm = np.asarray(runs[0]["phase2"]["conf_mat"])
        print(f"  [{m}] (NMI={runs[0]['phase2']['nmi_all4']:.3f}, Purity={runs[0]['phase2']['purity_all4']*100:.1f}%):")
        for d_i, row in enumerate(cm):
            print(f"    {DOMAIN_NAMES[d_i]:<9}: {row.tolist()}")

    # Paired t-tests on Phase 2 All-4 Mean Loss
    if "auction_moe" in by_m and len(by_m["auction_moe"]) >= 2:
        a_runs = sorted(by_m["auction_moe"], key=lambda r: r["seed"])
        a_all = np.array([r["phase2"]["all4_mean_loss"] for r in a_runs])
        print("\nPaired comparisons on Phase 2 All-4 Loss (auction_moe - baseline; negative = auction better):")
        summary["paired_tests_all4"] = {}
        for base in ("dense", "std_moe", "std_moe_lb"):
            if base in by_m and len(by_m[base]) == len(a_runs):
                b_runs = sorted(by_m[base], key=lambda r: r["seed"])
                b_all = np.array([r["phase2"]["all4_mean_loss"] for r in b_runs])
                diff = a_all - b_all
                t_stat, p_val = ttest_rel(a_all, b_all)
                summary["paired_tests_all4"][base] = {
                    "diff_mean": float(diff.mean()),
                    "diff_std": float(diff.std(ddof=1)),
                    "t_stat": float(t_stat),
                    "p_val": float(p_val),
                }
                print(
                    f"  auction_moe vs {base:<10}: delta = {diff.mean():+.4f} ± {diff.std(ddof=1):.4f} "
                    f"(t = {t_stat:+.2f}, p = {p_val:.4f})"
                )

    return summary


def plot_modular(
    results: List[Dict[str, Any]],
    methods: List[str],
    out_png: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x = np.arange(len(methods))
    w = 0.35

    # Panel 1: Phase 2 All-4 Loss vs New Domain Loss
    ax = axes[0]
    all4 = [np.mean([r["phase2"]["all4_mean_loss"] for r in results if r["method"] == m]) for m in methods]
    newd = [np.mean([r["phase2"]["new_domain_loss"] for r in results if r["method"] == m]) for m in methods]
    ax.bar(x - w / 2, all4, width=w, label="All 4 Domains Mean", color="#0275d8", alpha=0.85)
    ax.bar(x + w / 2, newd, width=w, label="New Domain (json_sql)", color="#5cb85c", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.set_ylabel("Held-Out Test Loss (nats)")
    ax.set_title("Phase 2 Final Loss (Equal FLOPs)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    # Panel 2: Specialization (NMI) & Forgetting
    ax = axes[1]
    nmi1 = [np.mean([r["phase1"]["nmi"] for r in results if r["method"] == m]) for m in methods]
    nmi2 = [np.mean([r["phase2"]["nmi_all4"] for r in results if r["method"] == m]) for m in methods]
    ax.bar(x - w / 2, nmi1, width=w, label="Phase 1 NMI (3 doms)", color="#f0ad4e", alpha=0.85)
    ax.bar(x + w / 2, nmi2, width=w, label="Phase 2 NMI (4 doms)", color="#6f42c1", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.set_ylabel("Domain-Region NMI (0..1)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Unsupervised Brain-Like Organization")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    # Panel 3: Heatmap of auction_moe Phase 2 routing confusion matrix (seed 0)
    ax = axes[2]
    auc_runs = [r for r in results if r["method"] == "auction_moe"]
    if auc_runs:
        cm = np.asarray(auc_runs[0]["phase2"]["conf_mat"], dtype=np.float64)
        cm_norm = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(cm.shape[1]))
        ax.set_xticklabels([f"R{i}" for i in range(cm.shape[1])])
        ax.set_yticks(range(4))
        ax.set_yticklabels(DOMAIN_NAMES[:4])
        ax.set_xlabel("Winning Brain Region")
        ax.set_ylabel("True Hidden Domain")
        ax.set_title("auction_moe Routing Map (Phase 2)")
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
    parser = argparse.ArgumentParser(description="Run Modular Brain Equal-FLOP Experiments")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--methods", type=str, nargs="+", default=ALL_METHODS)
    parser.add_argument("--phase1-steps", type=int, default=220)
    parser.add_argument("--phase2-steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--phase2-new-frac", type=float, default=0.85)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default=str(results_dir()))
    parser.add_argument("--tag", type=str, default="modular_v1")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_or_build_dataset(cache_dir=str(out_dir / "data_cache"))
    model_cfg = ModelConfig(vocab_size=int(bundle["vocab_size"]), seq_len=int(bundle["seq_len"]))

    print(
        f"Modular Brain Experiment | seeds={args.seeds} | P1={args.phase1_steps} steps, "
        f"P2={args.phase2_steps} steps (new_frac={args.phase2_new_frac:.2f}) | B={args.batch_size}"
    )

    all_results: List[Dict[str, Any]] = []
    for seed in args.seeds:
        for method in args.methods:
            rcfg = ModularRunConfig(
                method=method,
                seed=seed,
                batch_size=args.batch_size,
                phase1_steps_equiv=args.phase1_steps,
                phase2_steps_equiv=args.phase2_steps,
                phase2_new_frac=args.phase2_new_frac,
            )
            res = run_modular_experiment(bundle, model_cfg, rcfg)
            all_results.append(res)
            p1, p2 = res["phase1"], res["phase2"]
            print(
                f"  seed={seed} {method:<11} | P1 old={p1['old_mean_loss']:.4f} NMI={p1['nmi']:.3f} "
                f"pur={p1['purity']*100:4.1f}% act={p1['active_regions']} | "
                f"P2 old={p2['old_mean_loss']:.4f} (fgt={p2['forgetting']:+.4f}) "
                f"new={p2['new_domain_loss']:.4f} all4={p2['all4_mean_loss']:.4f} "
                f"NMI={p2['nmi_all4']:.3f} d3->R3={p2['new_to_new_frac']*100:4.1f}% ({res['wall_sec']:.1f}s)",
                flush=True,
            )

    summary = summarize_modular(all_results, args.methods)
    json_path = out_dir / f"{args.tag}.json"
    with open(json_path, "w") as f:
        json.dump({"args": vars(args), "summary": summary, "results": all_results}, f, indent=2)

    png_path = out_dir / f"{args.tag}.png"
    plot_modular(
        all_results,
        args.methods,
        png_path,
        title=f"Modular Brain Regions Benchmark ({len(args.seeds)} seed(s), Equal FLOPs)",
    )
    print(f"\nSaved logs: {json_path}")
    print(f"Saved plot: {png_path}")


if __name__ == "__main__":
    main()
