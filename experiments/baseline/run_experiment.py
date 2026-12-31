"""
CLI runner for the Data Networks equal-FLOP falsification experiments.

Runs all 5 allocation baselines across seeds and regimes ('disjoint' and 'overlap'),
prints statistical summaries + diagnostics, and saves full JSON logs & plots to SSD.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel
import torch

from core.paths import results_dir
from core.allocators import RunConfig, run_single_experiment
from core.data import get_target_splits, load_or_build_dataset
from core.flops import ModelConfig, gpt_train_flops_per_seq


ALL_METHODS = ["uniform", "loss_filter", "indep_cheap", "auction", "oracle"]


def summarize_results(results: List[Dict[str, Any]], methods: List[str]) -> Dict[str, Any]:
    by_method: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    for r in results:
        by_method[r["method"]].append(r)

    summary: Dict[str, Any] = {}
    print("\n" + "=" * 112)
    print(
        f"{'Method':<13} | {'Test Mean':>14} | {'Test Max':>14} | {'GenGap':>8} | "
        f"{'Purity':>7} | {'WMatch':>7} | {'JunkAcc':>7} | {'Ovh%':>6} | {'Wall(s)':>7}"
    )
    print("-" * 112)

    for m in methods:
        runs = by_method[m]
        if not runs:
            continue
        t_mean = np.array([r["final_test_mean"] for r in runs])
        t_max = np.array([r["final_test_max"] for r in runs])
        gap = np.array([r["final_gen_gap"] for r in runs])
        pur = np.array([r["purity_mean"] for r in runs])
        wm = np.array([r["weighted_match_mean"] for r in runs])
        junk = np.array([r["junk_accept_rate"] for r in runs])
        ovh = np.array([100.0 * r["flops"]["overhead_frac"] for r in runs])
        wall = np.array([r["wall_sec"] for r in runs])

        summary[m] = {
            "n_seeds": len(runs),
            "test_mean_avg": float(t_mean.mean()),
            "test_mean_std": float(t_mean.std(ddof=1)) if len(runs) > 1 else 0.0,
            "test_max_avg": float(t_max.mean()),
            "test_max_std": float(t_max.std(ddof=1)) if len(runs) > 1 else 0.0,
            "gen_gap_avg": float(gap.mean()),
            "purity_avg": float(pur.mean()),
            "weighted_match_avg": float(wm.mean()),
            "junk_accept_avg": float(junk.mean()),
            "overhead_pct_avg": float(ovh.mean()),
            "wall_sec_avg": float(wall.mean()),
        }
        print(
            f"{m:<13} | {t_mean.mean():6.4f} ± {summary[m]['test_mean_std']:5.4f} | "
            f"{t_max.mean():6.4f} ± {summary[m]['test_max_std']:5.4f} | "
            f"{gap.mean():+8.4f} | {pur.mean()*100:6.1f}% | {wm.mean()*100:6.1f}% | "
            f"{junk.mean()*100:6.1f}% | {ovh.mean():5.2f}% | {wall.mean():7.1f}"
        )

    print("=" * 112)

    # Off-policy bidder audit diagnostics
    for m in ("indep_cheap", "auction"):
        runs = by_method.get(m, [])
        audits = [r["final_audit"] for r in runs if r.get("final_audit") is not None]
        if audits:
            r2 = np.mean([a["r2"] for a in audits])
            rho = np.mean([a["spearman_all"] for a in audits])
            rw = np.mean([a["spearman_won"] for a in audits])
            rl = np.mean([a["spearman_lost"] for a in audits])
            mw = np.mean([a["mae_won"] for a in audits])
            ml = np.mean([a["mae_lost"] for a in audits])
            av = np.mean([r["alpha_log_std"] for r in runs])
            print(
                f"[Audit {m:<11}] R^2={r2:+.3f} | Spearman all={rho:+.3f} "
                f"(won={rw:+.3f}, lost={rl:+.3f}) | MAE won={mw:.3f} vs lost={ml:.3f} | "
                f"alpha_log_std={av:.3f}"
            )
            summary[m]["audit"] = {
                "r2": float(r2),
                "spearman_all": float(rho),
                "spearman_won": float(rw),
                "spearman_lost": float(rl),
                "mae_won": float(mw),
                "mae_lost": float(ml),
                "alpha_log_std": float(av),
            }

    # Paired t-tests (auction vs each non-oracle baseline) when >= 2 seeds
    if "auction" in by_method and len(by_method["auction"]) >= 2:
        a_runs = sorted(by_method["auction"], key=lambda r: r["seed"])
        a_vals = np.array([r["final_test_mean"] for r in a_runs])
        print("\nPaired comparisons (auction - baseline; negative = auction better):")
        summary["paired_tests"] = {}
        for base in ("uniform", "loss_filter", "indep_cheap"):
            if base in by_method and len(by_method[base]) == len(a_runs):
                b_runs = sorted(by_method[base], key=lambda r: r["seed"])
                b_vals = np.array([r["final_test_mean"] for r in b_runs])
                diff = a_vals - b_vals
                t_stat, p_val = ttest_rel(a_vals, b_vals)
                summary["paired_tests"][base] = {
                    "diff_mean": float(diff.mean()),
                    "diff_std": float(diff.std(ddof=1)),
                    "t_stat": float(t_stat),
                    "p_val": float(p_val),
                }
                print(
                    f"  auction vs {base:<11}: delta = {diff.mean():+.4f} ± {diff.std(ddof=1):.4f} "
                    f"(t = {t_stat:+.2f}, p = {p_val:.4f})"
                )

    return summary


def plot_curves(
    results: List[Dict[str, Any]],
    methods: List[str],
    out_png: Path,
    title: str,
) -> None:
    colors = {
        "uniform": "#6c757d",
        "loss_filter": "#d9534f",
        "indep_cheap": "#f0ad4e",
        "auction": "#0275d8",
        "oracle": "#5cb85c",
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Test Mean Loss vs Total Cumulative FLOPs (GFLOPs)
    ax = axes[0]
    for m in methods:
        runs = [r for r in results if r["method"] == m]
        if not runs:
            continue
        # Interpolate onto common FLOP grid
        max_f = min(r["curve"][-1]["flops"] for r in runs)
        grid = np.linspace(0.0, max_f, 50)
        ys = []
        for r in runs:
            fx = np.array([c["flops"] for c in r["curve"]])
            fy = np.array([c["test_mean"] for c in r["curve"]])
            ys.append(np.interp(grid, fx, fy))
        ys = np.stack(ys, axis=0)
        mu = ys.mean(axis=0)
        sd = ys.std(axis=0)
        ax.plot(grid / 1e9, mu, label=m, color=colors.get(m, "black"), lw=2)
        if len(runs) > 1:
            ax.fill_between(grid / 1e9, mu - sd, mu + sd, color=colors.get(m, "black"), alpha=0.15)
    ax.set_xlabel("Total Cumulative FLOPs (GFLOPs, incl. bidding & overhead)")
    ax.set_ylabel("Mean Held-Out Test Loss (nats)")
    ax.set_title("Test Loss at Equal Total FLOPs")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 2: Final Test Mean vs Worst-Model Loss bar chart
    ax = axes[1]
    x_pos = np.arange(len(methods))
    means = [np.mean([r["final_test_mean"] for r in results if r["method"] == m]) for m in methods]
    maxs = [np.mean([r["final_test_max"] for r in results if r["method"] == m]) for m in methods]
    w = 0.36
    ax.bar(x_pos - w / 2, means, width=w, label="Mean across 4 models", color="#0275d8", alpha=0.85)
    ax.bar(x_pos + w / 2, maxs, width=w, label="Worst model", color="#d9534f", alpha=0.75)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylabel("Final Test Loss (nats)")
    ax.set_title("Final Mean & Worst-Model Loss")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    # Panel 3: Routing Purity & Junk Acceptance Rate
    ax = axes[2]
    purs = [100.0 * np.mean([r["purity_mean"] for r in results if r["method"] == m]) for m in methods]
    junks = [100.0 * np.mean([r["junk_accept_rate"] for r in results if r["method"] == m]) for m in methods]
    ax.bar(x_pos - w / 2, purs, width=w, label="Target Purity (%)", color="#5cb85c", alpha=0.85)
    ax.bar(x_pos + w / 2, junks, width=w, label="Junk Accepted (%)", color="#f0ad4e", alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Allocation Quality (Hidden Ground Truth)")
    ax.set_ylim(0, 105)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Data Networks Equal-FLOP Experiments")
    parser.add_argument("--regime", type=str, default="disjoint", choices=["disjoint", "overlap", "asymmetric"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--methods", type=str, nargs="+", default=ALL_METHODS)
    parser.add_argument(
        "--budget-rounds",
        type=int,
        default=250,
        help="FLOP budget expressed as equivalent uniform rounds (n_models * batch_size seqs/round)",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pool-size", type=int, default=80)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(results_dir()),
    )
    parser.add_argument("--tag", type=str, default="run")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_or_build_dataset(cache_dir=str(out_dir / "data_cache"))
    model_cfg = ModelConfig(vocab_size=int(bundle["vocab_size"]), seq_len=int(bundle["seq_len"]))
    flop_budget = float(args.budget_rounds) * 4.0 * float(args.batch_size) * gpt_train_flops_per_seq(model_cfg)

    print(
        f"Data Networks Experiment | regime={args.regime} | seeds={args.seeds} | "
        f"budget={flop_budget/1e9:.2f} GFLOPs ({args.budget_rounds} uniform-eq rounds) | "
        f"vocab={model_cfg.vocab_size}, T={model_cfg.seq_len}"
    )

    all_results: List[Dict[str, Any]] = []
    for seed in args.seeds:
        probe_toks, test_toks, target_w = get_target_splits(bundle, regime=args.regime, seed=seed)
        for method in args.methods:
            rcfg = RunConfig(
                method=method,
                regime=args.regime,
                seed=seed,
                batch_size=args.batch_size,
                pool_size=args.pool_size,
                flop_budget=flop_budget,
            )
            res = run_single_experiment(bundle, probe_toks, test_toks, target_w, model_cfg, rcfg)
            all_results.append(res)
            audit_str = ""
            if res["final_audit"]:
                a = res["final_audit"]
                audit_str = f" | R2={a['r2']:+.2f} rho={a['spearman_all']:+.2f}"
            print(
                f"  seed={seed} {method:<12} -> test_mean={res['final_test_mean']:.4f} "
                f"max={res['final_test_max']:.4f} gap={res['final_gen_gap']:+.4f} "
                f"purity={res['purity_mean']*100:5.1f}% junk={res['junk_accept_rate']*100:4.1f}% "
                f"ovh={res['flops']['overhead_frac']*100:4.2f}% ({res['wall_sec']:.1f}s){audit_str}",
                flush=True,
            )

    summary = summarize_results(all_results, args.methods)

    json_path = out_dir / f"{args.tag}_{args.regime}.json"
    with open(json_path, "w") as f:
        json.dump({"args": vars(args), "flop_budget": flop_budget, "summary": summary, "results": all_results}, f, indent=2)

    png_path = out_dir / f"{args.tag}_{args.regime}.png"
    plot_curves(
        all_results,
        args.methods,
        png_path,
        title=f"Data Networks Equal-FLOP Benchmark ({args.regime} regime, {len(args.seeds)} seed(s))",
    )
    print(f"\nSaved logs: {json_path}")
    print(f"Saved plot: {png_path}")


if __name__ == "__main__":
    main()
