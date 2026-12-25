"""
Experiment 1: Per-Region Attention LoRA Adapters (qkv + proj) on the 4-Stage
Zero-Replay Continual Brain Benchmark (strict equal-FLOP comparison).

Compares:
  - dense          (baseline, no adapters)
  - std_moe_spawn  (oracle-notified control, rank = 0, 8, 16, ...)
  - auction_moe    (autonomous brain, rank = 0, 8, 16, ...)
  - joint_oracle   (4-domain joint upper bound, no adapters)
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel
import torch

from continual_brain import ContinualRunConfig, run_continual_experiment
from data import DOMAIN_NAMES, load_or_build_dataset
from flops import ModelConfig, attn_lora_train_flops_per_seq, gpt_train_flops_per_seq


def build_arms(
    ranks: List[int],
    include_baselines: bool = True,
    alpha_mult: Optional[float] = None,
    init: str = "normal",
    include_std_moe: bool = True,
) -> List[Dict[str, Any]]:
    arms: List[Dict[str, Any]] = []
    if include_baselines:
        arms.append(
            {
                "label": "dense",
                "method": "dense",
                "rank": 0,
                "alpha": None,
                "init": "normal",
            }
        )
    if include_std_moe:
        for r in ranks:
            alpha = (alpha_mult * r) if (alpha_mult is not None and r > 0) else None
            suffix = f"r{r}" if r > 0 else "r0"
            if alpha is not None:
                suffix += f"_a{alpha:g}"
            if r > 0 and init != "normal":
                suffix += f"_{init}"
            arms.append(
                {
                    "label": f"std_moe_spawn_{suffix}",
                    "method": "std_moe_spawn",
                    "rank": r,
                    "alpha": alpha,
                    "init": init,
                }
            )
    for r in ranks:
        alpha = (alpha_mult * r) if (alpha_mult is not None and r > 0) else None
        suffix = f"r{r}" if r > 0 else "r0"
        if alpha is not None:
            suffix += f"_a{alpha:g}"
        if r > 0 and init != "normal":
            suffix += f"_{init}"
        arms.append(
            {
                "label": f"auction_moe_{suffix}",
                "method": "auction_moe",
                "rank": r,
                "alpha": alpha,
                "init": init,
            }
        )
    if include_baselines:
        arms.append(
            {
                "label": "joint_oracle",
                "method": "joint_oracle",
                "rank": 0,
                "alpha": None,
                "init": "normal",
            }
        )
    return arms


def summarize(results: List[Dict[str, Any]], labels: List[str]) -> Dict[str, Any]:
    by_lbl: Dict[str, List[Dict[str, Any]]] = {lbl: [] for lbl in labels}
    for r in results:
        by_lbl[r["label"]].append(r)

    sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0
    summary: Dict[str, Any] = {}

    print("\n" + "=" * 144)
    print(
        f"{'Arm':<24} | {'All-4 Mean':>13} | {'Worst':>6} | {'Forgetting':>10} | "
        f"{'d0/d1/d2/d3 Loss':>23} | {'Reg':>4} | {'NMI':>5} | {'Steps':>5} | "
        f"{'Budg%':>6} | {'LoRA%':>5} | {'Ovh%':>5}"
    )
    print("-" * 144)

    for lbl in labels:
        runs = by_lbl[lbl]
        if not runs:
            continue
        all4 = np.array([r["final_mean_loss"] for r in runs])
        worst = np.array([r["final_max_loss"] for r in runs])
        fgt = np.array([r["mean_forgetting"] for r in runs])
        per_d = np.mean([r["final_per_domain"] for r in runs], axis=0)
        nreg = np.mean([r["n_regions_final"] for r in runs])
        nmi = np.mean([r["final_nmi"] for r in runs])
        pur = np.mean([r["final_purity"] for r in runs])
        steps = np.mean([r["global_steps"] for r in runs])
        budg = np.mean([100.0 * r["flops"]["budget_util"] for r in runs])
        lora_pct = np.mean([100.0 * r["flops"]["attn_lora_frac"] for r in runs])
        ovh = np.mean([100.0 * r["flops"]["overhead_frac"] for r in runs])

        # Mean relative Frobenius norm of LoRA updates (if present)
        qkv_rel_mean = 0.0
        proj_rel_mean = 0.0
        if runs[0]["attn_lora_rank"] > 0:
            q_vals, p_vals = [], []
            for r in runs:
                for layer in r["attn_lora_rel_norms"]:
                    for reg in layer:
                        q_vals.append(reg["qkv_rel"])
                        p_vals.append(reg["proj_rel"])
            if q_vals:
                qkv_rel_mean = float(np.mean(q_vals))
                proj_rel_mean = float(np.mean(p_vals))

        summary[lbl] = {
            "method": runs[0]["method"],
            "attn_lora_rank": runs[0]["attn_lora_rank"],
            "attn_lora_alpha": runs[0]["attn_lora_alpha"],
            "attn_lora_init": runs[0]["attn_lora_init"],
            "n_seeds": len(runs),
            "all4_mean": float(all4.mean()),
            "all4_std": sd(all4),
            "worst_mean": float(worst.mean()),
            "forgetting_mean": float(fgt.mean()),
            "forgetting_std": sd(fgt),
            "per_domain_mean": per_d.tolist(),
            "per_domain_std": [sd(np.array([r["final_per_domain"][d] for r in runs])) for d in range(4)],
            "n_regions_mean": float(nreg),
            "nmi_mean": float(nmi),
            "purity_mean": float(pur),
            "steps_mean": float(steps),
            "budget_util_pct": float(budg),
            "attn_lora_pct": float(lora_pct),
            "overhead_pct": float(ovh),
            "qkv_rel_norm_mean": qkv_rel_mean,
            "proj_rel_norm_mean": proj_rel_mean,
        }
        d_str = "/".join(f"{v:.2f}" for v in per_d)
        print(
            f"{lbl:<24} | {all4.mean():6.3f}±{sd(all4):5.3f} | {worst.mean():6.3f} | "
            f"{fgt.mean():+10.4f} | {d_str:>23} | {nreg:4.1f} | {nmi:5.3f} | {steps:5.1f} | "
            f"{budg:5.2f}% | {lora_pct:4.2f}% | {ovh:4.2f}%"
        )

    print("=" * 144)

    # Paired t-tests (when >= 2 seeds)
    paired: Dict[str, Any] = {}
    def add_pair(a_lbl: str, b_lbl: str) -> None:
        if a_lbl not in by_lbl or b_lbl not in by_lbl:
            return
        a_runs = sorted(by_lbl[a_lbl], key=lambda r: r["seed"])
        b_runs = sorted(by_lbl[b_lbl], key=lambda r: r["seed"])
        if len(a_runs) < 2 or len(a_runs) != len(b_runs):
            return
        a_vals = np.array([r["final_mean_loss"] for r in a_runs])
        b_vals = np.array([r["final_mean_loss"] for r in b_runs])
        diff = a_vals - b_vals
        t_stat, p_val = ttest_rel(a_vals, b_vals)
        key = f"{a_lbl}__vs__{b_lbl}"
        paired[key] = {
            "diff_mean": float(diff.mean()),
            "diff_std": float(diff.std(ddof=1)),
            "t_stat": float(t_stat),
            "p_val": float(p_val),
        }
        print(
            f"  {a_lbl:<24} - {b_lbl:<24}: delta = {diff.mean():+.4f} ± {diff.std(ddof=1):.4f} "
            f"(t = {t_stat:+.2f}, p = {p_val:.4f})"
        )

    if any(len(by_lbl[l]) >= 2 for l in labels):
        print("\nPaired t-tests on Final All-4 Mean Loss (negative = first arm better):")
        auc_r0 = next((l for l in labels if l == "auction_moe_r0"), None)
        std_r0 = next((l for l in labels if l == "std_moe_spawn_r0"), None)
        for lbl in labels:
            if lbl.startswith("auction_moe_") and lbl != "auction_moe_r0":
                if auc_r0:
                    add_pair(lbl, auc_r0)
                if "joint_oracle" in by_lbl:
                    add_pair(lbl, "joint_oracle")
                corr_std = lbl.replace("auction_moe_", "std_moe_spawn_")
                if corr_std in by_lbl:
                    add_pair(lbl, corr_std)
            if lbl.startswith("std_moe_spawn_") and lbl != "std_moe_spawn_r0" and std_r0:
                add_pair(lbl, std_r0)
        if auc_r0 and "joint_oracle" in by_lbl:
            add_pair(auc_r0, "joint_oracle")
        if auc_r0 and std_r0:
            add_pair(auc_r0, std_r0)

    # Print spawn summary & LoRA delta norms for attention-LoRA arms
    lora_lbls = [l for l in labels if by_lbl[l] and by_lbl[l][0]["attn_lora_rank"] > 0]
    if lora_lbls:
        print("\nAttention LoRA Diagnostics (mean ||B A||_F / ||W||_F across layers & regions):")
        for lbl in lora_lbls:
            s = summary[lbl]
            print(
                f"  {lbl:<24}: qkv_rel={s['qkv_rel_norm_mean']:.4f}, "
                f"proj_rel={s['proj_rel_norm_mean']:.4f}"
            )

    auc_lbls = [l for l in labels if l.startswith("auction_moe_")]
    if auc_lbls:
        print("\nAutonomous Spawn Events (auction_moe):")
        for lbl in auc_lbls:
            for r in by_lbl[lbl]:
                ev_str = ", ".join(
                    f"R{e['new_region']}@s{e['global_step']}(S{e['true_stage']})"
                    for e in r["spawn_events"]
                )
                print(f"  {lbl:<24} seed={r['seed']} (reg={r['n_regions_final']}, NMI={r['final_nmi']:.3f}): {ev_str}")

    summary["paired_tests"] = paired
    return summary


def plot_results(
    summary: Dict[str, Any],
    labels: List[str],
    out_png: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    # Panel 1: Final All-4 Mean Loss with error bars
    ax = axes[0]
    plot_lbls = [l for l in labels if l in summary and l != "dense"]
    means = [summary[l]["all4_mean"] for l in plot_lbls]
    stds = [summary[l]["all4_std"] for l in plot_lbls]
    colors = []
    for l in plot_lbls:
        if l.startswith("auction_moe"):
            colors.append("#0275d8")
        elif l.startswith("std_moe_spawn"):
            colors.append("#9b59b6")
        elif l == "joint_oracle":
            colors.append("#5cb85c")
        else:
            colors.append("#777777")
    x = np.arange(len(plot_lbls))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.88, edgecolor="black", lw=0.6)
    if "joint_oracle" in summary:
        ax.axhline(summary["joint_oracle"]["all4_mean"], color="#3d8b3d", ls="--", lw=1.2, alpha=0.8)
    y_pad = 0.025 * max(means)
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + y_pad, f"{m:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.14)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_lbls, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylabel("Final All-4 Mean Loss (nats)")
    title_p1 = "Equal-FLOP All-4 Loss (dense omitted)"
    if "dense" in summary:
        title_p1 = f"Equal-FLOP All-4 Loss (dense={summary['dense']['all4_mean']:.2f})"
    ax.set_title(title_p1)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Per-Domain Final Test Loss zoomed on auction_moe vs joint_oracle
    ax = axes[1]
    dom_x = np.arange(4)
    line_styles = {
        "r0": ("-", "o"),
        "r8": ("--", "s"),
        "r16": ("-.", "^"),
        "r32": (":", "D"),
    }
    zoom_lbls = [l for l in plot_lbls if l.startswith("auction_moe") or l == "joint_oracle"]
    if not zoom_lbls:
        zoom_lbls = plot_lbls
    for l in zoom_lbls:
        if l == "joint_oracle":
            ax.plot(
                dom_x, summary[l]["per_domain_mean"],
                color="#3d8b3d", ls=":", marker="*", markersize=9, lw=2.2, label="joint_oracle"
            )
            continue
        r = summary[l]["attn_lora_rank"]
        ls, mk = line_styles.get(f"r{r}", ("-", "o"))
        color = "#0275d8"
        if r == 8:
            color = "#014c8c"
        elif r == 16:
            color = "#3fa9f5"
        mu = np.array(summary[l]["per_domain_mean"])
        sd = np.array(summary[l]["per_domain_std"])
        ax.errorbar(
            dom_x, mu, yerr=sd, capsize=3,
            color=color, ls=ls, marker=mk, lw=1.9, label=l
        )
    ax.set_xticks(dom_x)
    ax.set_xticklabels([f"S{i}: {DOMAIN_NAMES[i]}" for i in range(4)], rotation=12)
    ax.set_ylabel("Final Test Loss after Stage 3 (nats)")
    ax.set_title("Per-Domain Loss: auction_moe vs joint_oracle")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 3: Strict Equal-FLOP Breakdown (% of FLOP budget)
    ax = axes[2]
    b_lbls = [l for l in labels if l in summary]
    bx = np.arange(len(b_lbls))
    base_pct = []
    lora_pct = []
    ovh_pct = []
    for l in b_lbls:
        budg = summary[l]["budget_util_pct"]
        lf = summary[l]["attn_lora_pct"] / 100.0
        of = summary[l]["overhead_pct"] / 100.0
        lora_pct.append(budg * lf)
        ovh_pct.append(budg * of)
        base_pct.append(budg * (1.0 - lf - of))
    base_pct = np.array(base_pct)
    lora_pct = np.array(lora_pct)
    ovh_pct = np.array(ovh_pct)
    ax.bar(bx, base_pct, color="#6c757d", alpha=0.85, label="Backbone + Emb/Head")
    ax.bar(bx, lora_pct, bottom=base_pct, color="#0275d8", alpha=0.9, label="Attn LoRA (fwd+bwd)")
    ax.bar(bx, ovh_pct, bottom=base_pct + lora_pct, color="#f0ad4e", alpha=0.9, label="Router/Bidder Ovh")
    ax.axhline(100.0, color="red", ls="--", lw=1.1, label="FLOP Budget (100%)")
    for i, l in enumerate(b_lbls):
        ax.text(i, base_pct[i] / 2, f"{summary[l]['steps_mean']:.0f}st", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels(b_lbls, rotation=24, ha="right", fontsize=8)
    ax.set_ylabel("% of Equal Total FLOP Budget")
    ax.set_ylim(0, 112)
    ax.set_title("Strict Equal-FLOP Billing (<= 100%)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: Per-Region Attention LoRA Adapters")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--ranks", type=int, nargs="+", default=[0, 8, 16])
    parser.add_argument("--steps-per-stage", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--alpha-mult", type=float, default=None, help="If set, alpha = alpha_mult * rank")
    parser.add_argument("--init", type=str, default="normal", choices=["normal", "kaiming"])
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--no-std-moe", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/Volumes/Extreme SSD/bids_experiments/exp1_attn_adapters",
    )
    parser.add_argument("--tag", type=str, default="exp1_attn_lora")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_or_build_dataset(cache_dir=str(out_dir / "data_cache"))
    model_cfg = ModelConfig(vocab_size=int(bundle["vocab_size"]), seq_len=int(bundle["seq_len"]))
    arms = build_arms(
        ranks=args.ranks,
        include_baselines=not args.no_baselines,
        alpha_mult=args.alpha_mult,
        init=args.init,
        include_std_moe=not args.no_std_moe,
    )
    labels = [a["label"] for a in arms]

    base_f = gpt_train_flops_per_seq(model_cfg)
    print(
        f"Exp 1: Per-Region Attention LoRA | seeds={args.seeds} | "
        f"{args.steps_per_stage} steps/stage (B={args.batch_size}, threads={args.threads})"
    )
    for r in args.ranks:
        if r > 0:
            hs = (args.alpha_mult is not None and args.alpha_mult != 1.0)
            lf = attn_lora_train_flops_per_seq(model_cfg, r, has_scale=hs)
            print(f"  LoRA rank={r}: {lf/1e6:.3f}M FLOPs/seq fwd+bwd ({100*lf/base_f:.2f}% of SmallGPT train)")

    all_results: List[Dict[str, Any]] = []
    for seed in args.seeds:
        for arm in arms:
            rcfg = ContinualRunConfig(
                method=arm["method"],
                seed=seed,
                batch_size=args.batch_size,
                steps_per_stage=args.steps_per_stage,
                attn_lora_rank=arm["rank"],
                attn_lora_alpha=arm["alpha"],
                attn_lora_init=arm["init"],
            )
            res = run_continual_experiment(bundle, model_cfg, rcfg)
            res["label"] = arm["label"]
            all_results.append(res)
            d_str = "/".join(f"{v:.2f}" for v in res["final_per_domain"])
            print(
                f"  seed={seed} {arm['label']:<22} | all4={res['final_mean_loss']:.4f} "
                f"fgt={res['mean_forgetting']:+.4f} [{d_str}] | "
                f"reg={res['n_regions_final']} NMI={res['final_nmi']:.3f} "
                f"st={res['global_steps']} budg={res['flops']['budget_util']*100:5.2f}% "
                f"lora={res['flops']['attn_lora_frac']*100:4.2f}% "
                f"ovh={res['flops']['overhead_frac']*100:4.2f}% ({res['wall_sec']:.1f}s)",
                flush=True,
            )

    summary = summarize(all_results, labels)
    json_path = out_dir / f"{args.tag}.json"
    with open(json_path, "w") as f:
        json.dump(
            {
                "args": vars(args),
                "arms": arms,
                "summary": summary,
                "results": all_results,
            },
            f,
            indent=2,
        )

    png_path = out_dir / f"{args.tag}.png"
    plot_results(
        summary,
        labels,
        png_path,
        title=(
            f"Exp 1: Per-Region Attention LoRA Adapters "
            f"({len(args.seeds)} seed(s), {args.steps_per_stage} steps/stage, Equal FLOPs)"
        ),
    )
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved plot: {png_path}")


if __name__ == "__main__":
    main()
