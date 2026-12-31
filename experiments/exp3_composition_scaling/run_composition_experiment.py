"""
CLI runner for Experiment 3:
  - Part A: Top-2 Cross-Region Composition vs. Top-1, Dense, and Switch MoE
  - Part B: Demand-Driven Asymmetric Capacity Scaling (fixed total FFN width=1024)
  - Optional capacity curve probe: L_d(d_ff) for each pure domain at d_ff in [64, 128, 256, 512]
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
from experiments.exp3_composition_scaling.composition_scaling import (
    PartAConfig,
    PartBConfig,
    build_hybrid_test_sets,
    run_domain_capacity_curve,
    run_part_a_variant,
    run_part_b_variant,
)
from core.data import DOMAIN_NAMES, load_or_build_dataset
from core.flops import ModelConfig


PART_A_VARIANTS = [
    "dense",
    "std_moe_lb_top1",
    "std_moe_lb_top2_half",
    "auction_top1",
    "auction_top2_half",
    "auction_top2_full",
]

PART_B_VARIANTS = [
    "dense",
    "uniform_std_moe_lb",
    "uniform_auction",
    "asym_loss_auction",
    "asym_grad_auction",
    "asym_inverted_auction",
    "uniform_oracle",
    "asym_fixed_oracle",
]


def _pick_mode(res: Dict[str, Any], mode_pref: str) -> Dict[str, Any]:
    evals = res["evals"]
    if mode_pref in evals:
        return evals[mode_pref]
    return evals["default"]


def summarize_part_a(results: List[Dict[str, Any]], tau_show: float = 0.5, adapt_m: float = 0.6) -> Dict[str, Any]:
    # Rows to display: (label, variant, eval_mode)
    rows_spec = [
        ("dense", "dense", "default"),
        ("std_moe_lb (T1)", "std_moe_lb_top1", "top1"),
        ("std_moe_lb (T1->T2 zs)", "std_moe_lb_top1", f"top2_tau{tau_show}"),
        ("std_moe_lb (T1->T2 τ=1)", "std_moe_lb_top1", "top2_tau1.0"),
        ("std_moe_lb T2-half", "std_moe_lb_top2_half", f"top2_tau{tau_show}"),
        ("auction (T1)", "auction_top1", "top1"),
        (f"auction (T1->T2 τ={tau_show})", "auction_top1", f"top2_tau{tau_show}"),
        ("auction (T1->T2 τ=1.0)", "auction_top1", "top2_tau1.0"),
        (f"auction (T1->T2 adp)", "auction_top1", f"top2_adapt_m{adapt_m}"),
        ("auction T1->T2 noad", "auction_top1", "top2_tau0.5_noad"),
        (f"auction T2-half", "auction_top2_half", f"top2_tau{tau_show}"),
        (f"auction T2-half adp", "auction_top2_half", f"top2_adapt_m{adapt_m}"),
        (f"auction T2-full (2x)", "auction_top2_full", f"top2_tau{tau_show}"),
    ]

    by_v: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_v.setdefault(r["variant"], []).append(r)

    print("\n" + "=" * 138)
    print("PART A: Cross-Region Composition Summary (Equal Total Training FLOPs; Pure-Domain Training -> Pure + Hybrid Test)")
    print("-" * 138)
    print(
        f"{'Row':<24} | {'Pure':>11} | {'Cat All6':>11} | {'Cat py+m':>8} | {'Cat st+js':>9} | "
        f"{'Int All6':>11} | {'PairRec':>7} | {'ActFLOP':>7} | {'T2%P/H':>9} | {'NMI':>5} | {'Ovh%':>5}"
    )
    print("-" * 138)

    summary: Dict[str, Any] = {}
    for label, var, mode in rows_spec:
        runs = by_v.get(var, [])
        if not runs or (mode not in runs[0]["evals"] and mode != "default"):
            continue
        sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0
        pure = np.array([_pick_mode(r, mode)["pure_mean_loss"] for r in runs])
        cat_all = np.array([_pick_mode(r, mode)["hybrid"]["concat"]["mean_loss"] for r in runs])
        cat_pm = np.array([_pick_mode(r, mode)["hybrid"]["concat"]["per_pair_loss"]["python+math"] for r in runs])
        cat_sj = np.array([_pick_mode(r, mode)["hybrid"]["concat"]["per_pair_loss"]["stories+json_sql"] for r in runs])
        int_all = np.array([_pick_mode(r, mode)["hybrid"]["interleaved"]["mean_loss"] for r in runs])
        rec = np.array([_pick_mode(r, mode)["hybrid"]["concat"]["mean_pair_recall"] for r in runs])
        act_fl = np.array([_pick_mode(r, mode)["hybrid"]["concat"]["active_flop_ratio"] for r in runs])
        t2_p = np.array([_pick_mode(r, mode)["pure_top2_fire_rate"] for r in runs])
        t2_h = np.array([_pick_mode(r, mode)["hybrid"]["concat"]["top2_fire_rate"] for r in runs])
        nmi = np.array([_pick_mode(r, mode)["nmi"] for r in runs])
        ovh = np.array([100.0 * r["flops"]["overhead_frac"] for r in runs])

        summary[label] = {
            "variant": var,
            "mode": mode,
            "n_seeds": len(runs),
            "pure_mean": float(pure.mean()),
            "pure_std": sd(pure),
            "cat_all6_mean": float(cat_all.mean()),
            "cat_all6_std": sd(cat_all),
            "cat_py_math_mean": float(cat_pm.mean()),
            "cat_stories_jsonsql_mean": float(cat_sj.mean()),
            "int_all6_mean": float(int_all.mean()),
            "int_all6_std": sd(int_all),
            "pair_recall_mean": float(rec.mean()),
            "active_flop_ratio": float(act_fl.mean()),
            "pure_top2_rate": float(t2_p.mean()),
            "hybrid_top2_rate": float(t2_h.mean()),
            "nmi_mean": float(nmi.mean()),
            "overhead_pct": float(ovh.mean()),
            "total_ffn_params": runs[0]["total_ffn_params"],
            "steps_mean": float(np.mean([r["steps"] for r in runs])),
            "total_flops_mean": float(np.mean([r["flops"]["total"] for r in runs])),
        }
        print(
            f"{label:<24} | {pure.mean():5.3f}±{sd(pure):4.3f} | {cat_all.mean():5.3f}±{sd(cat_all):4.3f} | "
            f"{cat_pm.mean():8.3f} | {cat_sj.mean():9.3f} | {int_all.mean():5.3f}±{sd(int_all):4.3f} | "
            f"{rec.mean()*100:6.1f}% | {act_fl.mean():6.2f}x | {t2_p.mean()*100:3.0f}%/{t2_h.mean()*100:3.0f}% | "
            f"{nmi.mean():5.3f} | {ovh.mean():4.1f}%"
        )
    print("=" * 138)

    # Paired t-tests on Concat All-6 & Interleaved All-6 vs auction (T1)
    if "auction_top1" in by_v and len(by_v["auction_top1"]) >= 2:
        t1_runs = sorted(by_v["auction_top1"], key=lambda r: r["seed"])
        t1_cat = np.array([r["evals"]["top1"]["hybrid"]["concat"]["mean_loss"] for r in t1_runs])
        t1_pure = np.array([r["evals"]["top1"]["pure_mean_loss"] for r in t1_runs])
        print("\nPaired tests vs auction (T1) on Concat All-6 Hybrid Loss (negative = better than Top-1):")
        summary["paired_vs_auction_t1"] = {}
        checks = [
            (f"auction_t1->t2_tau{tau_show}", "auction_top1", f"top2_tau{tau_show}"),
            ("auction_t1->t2_tau1.0", "auction_top1", "top2_tau1.0"),
            (f"auction_t1->t2_adp", "auction_top1", f"top2_adapt_m{adapt_m}"),
            ("auction_t2_half", "auction_top2_half", f"top2_tau{tau_show}"),
            ("auction_t2_full", "auction_top2_full", f"top2_tau{tau_show}"),
            ("std_moe_lb_t1", "std_moe_lb_top1", "top1"),
            ("std_moe_lb_t2_half", "std_moe_lb_top2_half", f"top2_tau{tau_show}"),
            ("dense", "dense", "default"),
        ]
        for name, var, mode in checks:
            runs = sorted(by_v.get(var, []), key=lambda r: r["seed"])
            if len(runs) == len(t1_runs) and (mode in runs[0]["evals"] or mode == "default"):
                c_vals = np.array([_pick_mode(r, mode)["hybrid"]["concat"]["mean_loss"] for r in runs])
                p_vals = np.array([_pick_mode(r, mode)["pure_mean_loss"] for r in runs])
                d_cat = c_vals - t1_cat
                d_pure = p_vals - t1_pure
                t_c, p_c = ttest_rel(c_vals, t1_cat)
                t_p, p_p = ttest_rel(p_vals, t1_pure)
                summary["paired_vs_auction_t1"][name] = {
                    "cat_diff": float(d_cat.mean()),
                    "cat_p": float(p_c),
                    "pure_diff": float(d_pure.mean()),
                    "pure_p": float(p_p),
                }
                print(
                    f"  {name:<22}: d_hybrid={d_cat.mean():+.4f} (p={p_c:.4f}) | "
                    f"d_pure={d_pure.mean():+.4f} (p={p_p:.4f})"
                )

    return summary


def summarize_part_b(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_v: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_v.setdefault(r["variant"], []).append(r)

    print("\n" + "=" * 138)
    print("PART B: Demand-Driven Asymmetric Capacity Scaling (Fixed Total FFN Width=1024; Exact Equal Total FLOPs)")
    print("-" * 138)
    print(
        f"{'Variant':<22} | {'MeanLoss':>12} | {'MaxDom':>7} | {'st/py/ma/js Loss':>23} | "
        f"{'st/py/ma/js Width (s0)':>22} | {'ActFLOP':>7} | {'NMI':>5} | {'Ovh%':>5}"
    )
    print("-" * 138)

    summary: Dict[str, Any] = {}
    for var in PART_B_VARIANTS:
        runs = by_v.get(var, [])
        if not runs:
            continue
        sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0
        mean_l = np.array([r["final_mean_loss"] for r in runs])
        max_l = np.array([r["final_max_loss"] for r in runs])
        per_d = np.mean([r["final_per_domain"] for r in runs], axis=0)
        act_fl = np.array([r["eval_active_flop_ratio"] for r in runs])
        nmi = np.array([r["nmi"] for r in runs])
        ovh = np.array([100.0 * r["flops"]["overhead_frac"] for r in runs])
        r0 = sorted(runs, key=lambda r: r["seed"])[0]
        w_s0 = [r0["domain_widths"][DOMAIN_NAMES[d]] for d in range(4)]

        summary[var] = {
            "n_seeds": len(runs),
            "mean_loss": float(mean_l.mean()),
            "mean_loss_std": sd(mean_l),
            "max_loss": float(max_l.mean()),
            "per_domain_mean": per_d.tolist(),
            "domain_widths_mean": {
                DOMAIN_NAMES[d]: float(np.mean([r["domain_widths"][DOMAIN_NAMES[d]] for r in runs]))
                for d in range(4)
            },
            "eval_active_flop_ratio": float(act_fl.mean()),
            "nmi_mean": float(nmi.mean()),
            "overhead_pct": float(ovh.mean()),
            "total_flops_mean": float(np.mean([r["flops"]["total"] for r in runs])),
            "n_realloc_mean": float(np.mean([len(r["realloc_events"]) for r in runs])),
        }
        d_str = "/".join(f"{v:.2f}" for v in per_d)
        w_str = "/".join(f"{w:3d}" for w in w_s0) if var != "dense" else "256 (shared)"
        print(
            f"{var:<22} | {mean_l.mean():6.4f}±{sd(mean_l):5.4f} | {max_l.mean():7.4f} | "
            f"{d_str:>23} | {w_str:>22} | {act_fl.mean():6.2f}x | {nmi.mean():5.3f} | {ovh.mean():4.1f}%"
        )
    print("=" * 138)

    if "uniform_auction" in by_v and len(by_v["uniform_auction"]) >= 2:
        u_runs = sorted(by_v["uniform_auction"], key=lambda r: r["seed"])
        u_mean = np.array([r["final_mean_loss"] for r in u_runs])
        u_math = np.array([r["final_per_domain"][2] for r in u_runs])
        print("\nPaired tests vs uniform_auction (negative = better than uniform [256,256,256,256]):")
        summary["paired_vs_uniform"] = {}
        for var in PART_B_VARIANTS:
            if var == "uniform_auction":
                continue
            runs = sorted(by_v.get(var, []), key=lambda r: r["seed"])
            if len(runs) == len(u_runs):
                m_v = np.array([r["final_mean_loss"] for r in runs])
                ma_v = np.array([r["final_per_domain"][2] for r in runs])
                dm = m_v - u_mean
                dma = ma_v - u_math
                _, p_m = ttest_rel(m_v, u_mean)
                _, p_ma = ttest_rel(ma_v, u_math)
                summary["paired_vs_uniform"][var] = {
                    "mean_diff": float(dm.mean()),
                    "mean_p": float(p_m),
                    "math_diff": float(dma.mean()),
                    "math_p": float(p_ma),
                }
                print(
                    f"  {var:<22}: d_mean={dm.mean():+.4f} (p={p_m:.4f}) | "
                    f"d_math={dma.mean():+.4f} (p={p_ma:.4f})"
                )

    return summary


def plot_part_a(summary: Dict[str, Any], out_png: Path, title: str) -> None:
    keys = [k for k in summary.keys() if k != "paired_vs_auction_t1"]
    if not keys:
        return
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    x = np.arange(len(keys))
    w = 0.27

    pure = [summary[k]["pure_mean"] for k in keys]
    cat = [summary[k]["cat_all6_mean"] for k in keys]
    inter = [summary[k]["int_all6_mean"] for k in keys]

    ax = axes[0]
    ax.bar(x - w, pure, width=w, label="Pure Domains Mean", color="#5cb85c", alpha=0.88)
    ax.bar(x, cat, width=w, label="Hybrid Concat (All 6)", color="#0275d8", alpha=0.88)
    ax.bar(x + w, inter, width=w, label="Hybrid Interleaved (All 6)", color="#f0ad4e", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Held-Out Loss (nats)")
    ax.set_title("Pure vs. Hybrid Cross-Region Loss")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    pm = [summary[k]["cat_py_math_mean"] for k in keys]
    sj = [summary[k]["cat_stories_jsonsql_mean"] for k in keys]
    ax.bar(x - 0.18, pm, width=0.36, label="python + math", color="#6f42c1", alpha=0.88)
    ax.bar(x + 0.18, sj, width=0.36, label="stories + json_sql", color="#17a2b8", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Concat Hybrid Loss (nats)")
    ax.set_title("Key Skill-Blend Pairs (Equal Train FLOPs)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    rec = [summary[k]["pair_recall_mean"] * 100.0 for k in keys]
    fl = [summary[k]["active_flop_ratio"] for k in keys]
    ax.bar(x, rec, width=0.55, color="#0275d8", alpha=0.75, label="Top-2 Pair Recall (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Top-2 Pair Recall (%)", color="#0275d8")
    ax.set_ylim(0, 108)
    ax.set_title("Pair Recall & Eval Active FLOP Ratio")
    ax.grid(True, axis="y", alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(x, fl, color="#d9534f", marker="o", lw=2, label="Active FLOPs / dense")
    ax2.axhline(1.0, color="#d9534f", ls="--", lw=1, alpha=0.5)
    ax2.set_ylabel("Active Eval FLOP Ratio (vs dense)", color="#d9534f")
    ax2.set_ylim(0, 2.5)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_part_b(
    results: List[Dict[str, Any]],
    summary: Dict[str, Any],
    cap_curve: Dict[str, Dict[str, float]],
    out_png: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))

    # Panel 1: Capacity elasticity curve per pure domain
    ax = axes[0]
    if cap_curve:
        colors = {"stories": "#5cb85c", "python": "#0275d8", "math": "#d9534f", "json_sql": "#f0ad4e"}
        for dname, dmap in cap_curve.items():
            ws = sorted(int(k) for k in dmap.keys())
            ls = [dmap[str(w)] if str(w) in dmap else dmap[w] for w in ws]
            ax.plot(ws, ls, marker="o", lw=2, color=colors.get(dname, "black"), label=dname)
        ax.set_xscale("log", base=2)
        ax.set_xticks([64, 128, 256, 512])
        ax.set_xticklabels(["64", "128", "256", "512"])
        ax.set_xlabel("Single-Domain FFN Width (d_ff)")
        ax.set_ylabel("Held-Out Test Loss (nats)")
        ax.set_title("Domain Capacity Elasticity Curve")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    # Panel 2: Final Mean & Math Loss across Part B variants
    ax = axes[1]
    vars_present = [v for v in PART_B_VARIANTS if v in summary]
    x = np.arange(len(vars_present))
    w = 0.36
    mean_ls = [summary[v]["mean_loss"] for v in vars_present]
    math_ls = [summary[v]["per_domain_mean"][2] for v in vars_present]
    ax.bar(x - w / 2, mean_ls, width=w, label="All-4 Mean Loss", color="#0275d8", alpha=0.88)
    ax.bar(x + w / 2, math_ls, width=w, label="Math Loss (hardest)", color="#d9534f", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(vars_present, rotation=26, ha="right", fontsize=8)
    ax.set_ylabel("Held-Out Test Loss (nats)")
    ax.set_title("Equal-Budget Asymmetric Scaling (sum d_ff = 1024)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Reallocated widths per TRUE domain (mean across seeds)
    ax = axes[2]
    show_v = [v for v in ["uniform_auction", "asym_loss_auction", "asym_grad_auction", "asym_inverted_auction", "asym_fixed_oracle"] if v in summary]
    if show_v:
        xd = np.arange(len(show_v))
        bw = 0.19
        d_cols = ["#5cb85c", "#0275d8", "#d9534f", "#f0ad4e"]
        for di, dname in enumerate(DOMAIN_NAMES[:4]):
            vals = [summary[v]["domain_widths_mean"][dname] for v in show_v]
            ax.bar(xd + (di - 1.5) * bw, vals, width=bw, color=d_cols[di], alpha=0.88, label=dname)
        ax.axhline(256, color="black", ls="--", lw=1, alpha=0.5)
        ax.set_xticks(xd)
        ax.set_xticklabels(show_v, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("Allocated FFN Width (d_ff)")
        ax.set_title("Final Width Assigned per True Domain")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 3: Composition & Asymmetric Capacity Scaling")
    parser.add_argument("--part", type=str, choices=["a", "b", "curve", "all"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--part-a-variants", type=str, nargs="+", default=PART_A_VARIANTS)
    parser.add_argument("--part-b-variants", type=str, nargs="+", default=PART_B_VARIANTS)
    parser.add_argument("--part-a-steps", type=int, default=320)
    parser.add_argument("--part-b-steps", type=int, default=440)
    parser.add_argument("--curve-steps", type=int, default=100)
    parser.add_argument("--curve-json", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hybrid-train-frac", type=float, default=0.0)
    parser.add_argument("--eval-adapt-margin", type=float, default=0.6)
    parser.add_argument("--realloc-delta", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default=str(results_dir('exp3_composition_scaling')))
    parser.add_argument("--tag", type=str, default="exp3_v1")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.tag}.json"

    bundle = load_or_build_dataset(cache_dir=str(out_dir / "data_cache"))
    model_cfg = ModelConfig(vocab_size=int(bundle["vocab_size"]), seq_len=int(bundle["seq_len"]))
    hybrid_sets = build_hybrid_test_sets(bundle["test_tokens"], n_per_pair=256, seed=12345)

    payload: Dict[str, Any] = {"args": vars(args)}

    # Optional capacity curve
    cap_curve: Dict[str, Dict[str, float]] = {}
    if args.curve_json and Path(args.curve_json).exists():
        with open(args.curve_json) as f:
            prev = json.load(f)
        cap_curve = prev.get("capacity_curve", {})
        if cap_curve:
            payload["capacity_curve"] = cap_curve
            print(f"[Curve] Loaded capacity curve from {args.curve_json}", flush=True)
    elif args.part in ("curve", "b", "all"):
        print(f"\n[Curve] Running pure-domain single-model capacity elasticity probe (d_ff in [64,128,256,512], steps={args.curve_steps})...", flush=True)
        raw_curve = run_domain_capacity_curve(
            bundle, model_cfg, widths=[64, 128, 256, 512],
            steps_per_domain=args.curve_steps, batch_size=args.batch_size, seed=0,
        )
        cap_curve = {d: {str(w): float(v) for w, v in wm.items()} for d, wm in raw_curve.items()}
        payload["capacity_curve"] = cap_curve
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)

    # Part A
    if args.part in ("a", "all"):
        print(f"\n[Part A] seeds={args.seeds} | steps_equiv={args.part_a_steps} | B={args.batch_size} | hybrid_train_frac={args.hybrid_train_frac}", flush=True)
        part_a_results: List[Dict[str, Any]] = []
        for seed in args.seeds:
            for var in args.part_a_variants:
                rcfg = PartAConfig(
                    variant=var,
                    seed=seed,
                    batch_size=args.batch_size,
                    steps_equiv=args.part_a_steps,
                    eval_adapt_margin=args.eval_adapt_margin,
                    hybrid_train_frac=args.hybrid_train_frac,
                )
                res = run_part_a_variant(bundle, model_cfg, hybrid_sets, rcfg)
                part_a_results.append(res)
                if var == "dense":
                    ev = res["evals"]["default"]
                    print(
                        f"  s={seed} {var:<21} | steps={res['steps']:3d} pure={ev['pure_mean_loss']:.3f} "
                        f"cat6={ev['hybrid']['concat']['mean_loss']:.3f} int6={ev['hybrid']['interleaved']['mean_loss']:.3f} "
                        f"({res['wall_sec']:.1f}s)",
                        flush=True,
                    )
                else:
                    e1 = res["evals"]["top1"]
                    e2 = res["evals"]["top2_tau0.5"]
                    print(
                        f"  s={seed} {var:<21} | steps={res['steps']:3d} NMI={e1['nmi']:.3f} | "
                        f"T1 pure={e1['pure_mean_loss']:.3f} cat6={e1['hybrid']['concat']['mean_loss']:.3f} | "
                        f"T2 pure={e2['pure_mean_loss']:.3f} cat6={e2['hybrid']['concat']['mean_loss']:.3f} "
                        f"rec={e2['hybrid']['concat']['mean_pair_recall']*100:4.1f}% ({res['wall_sec']:.1f}s)",
                        flush=True,
                    )
        sum_a = summarize_part_a(part_a_results, tau_show=0.5, adapt_m=args.eval_adapt_margin)
        payload["part_a"] = {"summary": sum_a, "results": part_a_results}
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)
        png_a = out_dir / f"{args.tag}_part_a.png"
        plot_part_a(sum_a, png_a, f"Exp 3 Part A: Top-2 Cross-Region Composition ({len(args.seeds)} seed(s), Equal Train FLOPs)")
        print(f"Saved Part A plot: {png_a}", flush=True)

    # Part B
    if args.part in ("b", "all"):
        print(f"\n[Part B] seeds={args.seeds} | steps_equiv={args.part_b_steps} | B={args.batch_size} | delta={args.realloc_delta}", flush=True)
        part_b_results: List[Dict[str, Any]] = []
        for seed in args.seeds:
            for var in args.part_b_variants:
                rcfg = PartBConfig(
                    variant=var,
                    seed=seed,
                    batch_size=args.batch_size,
                    steps_equiv=args.part_b_steps,
                    realloc_delta=args.realloc_delta,
                )
                res = run_part_b_variant(bundle, model_cfg, rcfg)
                part_b_results.append(res)
                d_str = "/".join(f"{v:.2f}" for v in res["final_per_domain"])
                w_str = "/".join(f"{res['domain_widths'][DOMAIN_NAMES[d]]}" for d in range(4))
                print(
                    f"  s={seed} {var:<21} | steps={res['steps']:3d} mean={res['final_mean_loss']:.4f} "
                    f"[{d_str}] | widths=[{w_str}] NMI={res['nmi']:.3f} "
                    f"reallocs={len(res['realloc_events'])} ({res['wall_sec']:.1f}s)",
                    flush=True,
                )
        sum_b = summarize_part_b(part_b_results)
        payload["part_b"] = {"summary": sum_b, "results": part_b_results}
        png_b = out_dir / f"{args.tag}_part_b.png"
        plot_part_b(part_b_results, sum_b, cap_curve, png_b, f"Exp 3 Part B: Asymmetric Capacity Scaling ({len(args.seeds)} seed(s), sum d_ff=1024)")
        print(f"Saved Part B plot: {png_b}", flush=True)

    json_path = out_dir / f"{args.tag}.json"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved JSON: {json_path}", flush=True)


if __name__ == "__main__":
    main()
