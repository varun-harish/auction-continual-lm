"""
Experiment 6 Runner & Plotting Suite: Continual-Learning Baselines Head-to-Head
(EWC, LwF, Reservoir Experience Replay 2%/5%/10%) vs. Exp 4 autonomous modular brain
(auction_full_eh_ln preq_adapt / preq_mad) at strict equal total FLOPs on real public
text (V=2048, T=64: prose -> python -> math_gsm8k -> sql).

Reuses cached real public-text tensors read-only from --out-dir/real_data_cache.
Never modifies existing repo files.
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

from core.paths import results_dir
from experiments.exp6_cl_baselines.cl_baselines import CLRunConfig, run_cl_experiment
from core.flops import ModelConfig
from experiments.exp4_real_text_emb_ln.real_data import load_or_build_real_dataset


EXP4_REF_DIR = results_dir('exp4_real_text_emb_ln')


def _normalize_exp4_record(r: Dict[str, Any], source_file: str) -> Dict[str, Any]:
    """Attach CL-comparison metadata (exact parameter, tracker-state, and raw-data accounting)."""
    rec = dict(r)
    m = rec["method"]
    p = dict(rec["params"])
    tot_lm = int(p["total_lm_params"])
    tot_bid = int(p.get("total_bidder_params", 0))
    n_reg = int(rec.get("n_regions_final", 1))
    extra_floats = tot_bid
    if m.startswith("auction_"):
        # Honest accounting of frozen/active hashed bigram tracker tables (H=262141, V=2048)
        n_buckets = 16381 if "orig16k" in m else 262141
        extra_floats += n_reg * (n_buckets + 2 * 2048)
    p["stored_extra_state_floats"] = int(extra_floats)
    p["total_stored_floats"] = int(tot_lm + extra_floats)
    rec["params"] = p
    rec["uses_oracle_boundary"] = False
    rec["storage"] = {
        "stored_raw_seqs": 0,          # Zero raw-sequence replay buffer for the LM!
        "stored_raw_tokens": 0,
        "stored_raw_bytes_uint16": 0,
        "stored_raw_bytes_int64": 0,
        "er_pct_of_stream": 0.0,
        "er_domain_stats": None,
        "note": (
            "0% LM replay; transient active-region bidder buffer (<=192 (x,-loss) pairs, "
            "frozen/unused for LM) and transient OOD buffer (<=192 seqs, cleared on spawn)."
            if m.startswith("auction_")
            else "No replay or external memory."
        ),
    }
    rec["source_ref"] = source_file
    return rec


def load_exp4_references(scenario: str) -> List[Dict[str, Any]]:
    refs: List[Dict[str, Any]] = []
    if scenario == "sequential":
        p = EXP4_REF_DIR / "partB_3seed_merged.json"
        if p.exists():
            data = json.loads(p.read_text())
            keep = {
                "dense",
                "std_moe_lb",
                "auction_full_eh_ln_preqadapt",
                "auction_full_eh_ln_v3unified",
                "joint_oracle",
            }
            for r in data["scenarios"]["sequential"]["results"]:
                if r["method"] in keep:
                    refs.append(_normalize_exp4_record(r, str(p)))
    elif scenario == "gradual_junk":
        p = EXP4_REF_DIR / "partB_stress_merged.json"
        if p.exists():
            data = json.loads(p.read_text())
            if "gradual_junk" in data["scenarios"]:
                for r in data["scenarios"]["gradual_junk"]["results"]:
                    refs.append(_normalize_exp4_record(r, str(p)))
    return refs


def summarize_table(results: List[Dict[str, Any]], scenario: str, primary: str = "auction_full_eh_ln_preqadapt") -> Dict[str, Any]:
    order_pref = [
        "dense",
        "std_moe_lb",
        "dense_ewc",
        "dense_lwf",
        "dense_er_1pct",
        "dense_er_2pct",
        "dense_er_5pct",
        "dense_er_10pct",
        "auction_full_eh_ln_preqadapt",
        "auction_full_eh_ln_preqmad",
        "auction_full_eh_ln_v3unified",
        "joint_oracle",
    ]
    present = list(dict.fromkeys(r["method"] for r in results))
    methods = [m for m in order_pref if m in present] + [m for m in present if m not in order_pref]
    by_m = {m: [r for r in results if r["method"] == m] for m in methods}
    sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0

    print("\n" + "=" * 158)
    print(f"EXP 6 SCENARIO: {scenario} (equal total FLOPs, real public text V=2048 T=64)")
    print(
        f"{'Method':<29} | {'n':>2} | {'All-4 Loss':>13} | {'Forgetting':>10} | {'d0/d1/d2/d3':>23} | "
        f"{'Oracle?':>7} | {'RawSeq':>6} | {'LM Param':>8} | {'TotFloat':>9} | {'Ovh%':>5}"
    )
    print("-" * 158)
    summary: Dict[str, Any] = {}
    for m in methods:
        runs = by_m[m]
        all4 = np.array([r["final_mean_loss"] for r in runs])
        fgt = np.array([r["mean_forgetting"] for r in runs])
        per_d = np.mean([r["final_per_domain"] for r in runs], axis=0)
        oracle = any(r.get("uses_oracle_boundary", False) for r in runs)
        raw_s = float(np.mean([r.get("storage", {}).get("stored_raw_seqs", 0) for r in runs]))
        lm_p = float(np.mean([r["params"]["total_lm_params"] for r in runs]))
        act_p = float(np.mean([r["params"]["active_lm_params_per_seq"] for r in runs]))
        tot_f = float(np.mean([r["params"].get("total_stored_floats", r["params"]["total_lm_params"]) for r in runs]))
        ovh = float(np.mean([100.0 * r["flops"]["overhead_frac"] for r in runs]))
        steps = float(np.mean([r["global_steps"] for r in runs]))
        tot_flops = float(np.mean([r["flops"]["total"] for r in runs]))
        d_str = "/".join(f"{v:.2f}" for v in per_d)
        junk_note = None
        if raw_s > 0:
            jfs = [
                r["storage"]["er_domain_stats"]["junk_frac"]
                for r in runs
                if r.get("storage", {}).get("er_domain_stats") is not None
            ]
            if jfs:
                junk_note = float(np.mean(jfs))
        print(
            f"{m:<29} | {len(runs):>2} | {all4.mean():6.3f}±{sd(all4):5.3f} | {fgt.mean():+10.4f} | "
            f"{d_str:>23} | {'YES' if oracle else 'no':>7} | {raw_s:6.0f} | {lm_p/1e6:7.3f}M | "
            f"{tot_f/1e6:8.3f}M | {ovh:4.2f}%"
        )
        summary[m] = {
            "n_seeds": len(runs),
            "all4_mean": float(all4.mean()),
            "all4_std": sd(all4),
            "forgetting_mean": float(fgt.mean()),
            "forgetting_std": sd(fgt),
            "per_domain_mean": per_d.tolist(),
            "uses_oracle_boundary": bool(oracle),
            "stored_raw_seqs": raw_s,
            "stored_raw_pct": float(np.mean([r.get("storage", {}).get("er_pct_of_stream", 0.0) for r in runs])),
            "er_junk_frac_mean": junk_note,
            "lm_params_mean": lm_p,
            "active_lm_params_mean": act_p,
            "total_stored_floats_mean": tot_f,
            "steps_mean": steps,
            "total_flops_mean": tot_flops,
            "overhead_pct": ovh,
        }
    print("=" * 158)

    if primary not in by_m:
        for cand in ("auction_full_eh_ln_preqadapt", "auction_full_eh_ln_preqmad", "auction_full_eh_ln_v3unified"):
            if cand in by_m:
                primary = cand
                break

    if primary in by_m and len(by_m[primary]) >= 2:
        p_by_seed = {int(r["seed"]): r for r in by_m[primary]}
        summary["paired_tests"] = {"primary": primary, "vs": {}}
        print(f"\nPaired t-tests on Final All-4 Loss ({primary} - baseline):")
        for base in methods:
            if base == primary:
                continue
            b_by_seed = {int(r["seed"]): r for r in by_m[base]}
            common = sorted(set(p_by_seed.keys()) & set(b_by_seed.keys()))
            if len(common) < 2:
                continue
            a_vals = np.array([p_by_seed[s]["final_mean_loss"] for s in common])
            b_vals = np.array([b_by_seed[s]["final_mean_loss"] for s in common])
            diff = a_vals - b_vals
            t_s, p_v = (0.0, 1.0) if np.allclose(diff, 0.0) else ttest_rel(a_vals, b_vals)
            # Also forgetting paired test
            af = np.array([p_by_seed[s]["mean_forgetting"] for s in common])
            bf = np.array([b_by_seed[s]["mean_forgetting"] for s in common])
            df = af - bf
            tf_s, pf_v = (0.0, 1.0) if np.allclose(df, 0.0) else ttest_rel(af, bf)
            summary["paired_tests"]["vs"][base] = {
                "seeds": common,
                "loss_diff_mean": float(diff.mean()),
                "loss_diff_std": sd(diff),
                "loss_t": float(t_s),
                "loss_p": float(p_v),
                "fgt_diff_mean": float(df.mean()),
                "fgt_t": float(tf_s),
                "fgt_p": float(pf_v),
            }
            print(
                f"  vs {base:<28}: loss Δ={diff.mean():+.4f}±{sd(diff):.4f} (t={t_s:+.2f}, p={p_v:.4f}) | "
                f"fgt Δ={df.mean():+.4f} (p={pf_v:.4f})"
            )

    return summary


def plot_pareto_suite(
    seq_summary: Dict[str, Any],
    gj_summary: Optional[Dict[str, Any]],
    out_png: Path,
) -> None:
    """
    Publication-grade 2x2 Pareto comparison figure:
      (0,0) Sequential: All-4 Loss vs. Mean Forgetting (marker size ~ stored total floats)
      (0,1) Sequential: All-4 Loss vs. Stored Raw Replay Sequences (0% replay highlighted)
      (1,0) Bar comparison across Sequential & Gradual+20% Junk (where available)
      (1,1) Per-domain final loss on Sequential (prose / python / gsm8k / sql)
    """
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2))

    label_map = {
        "dense": "dense",
        "std_moe_lb": "std_moe_lb",
        "dense_ewc": "EWC\n(oracle bnd.)",
        "dense_lwf": "LwF\n(oracle bnd.)",
        "dense_er_1pct": "ER 1%\n(154 seq)",
        "dense_er_2pct": "ER 2%\n(307 seq)",
        "dense_er_5pct": "ER 5%\n(768 seq)",
        "dense_er_10pct": "ER 10%\n(1536 seq)",
        "auction_full_eh_ln_preqadapt": "Ours: full_eh_ln\n(preq_adapt, 0% ER)",
        "auction_full_eh_ln_preqmad": "Ours: full_eh_ln\n(preq_mad, 0% ER)",
        "auction_full_eh_ln_v3unified": "Ours: full_eh_ln\n(v3_unified, 0% ER)",
        "joint_oracle": "joint_oracle\n(upper bound)",
    }

    color_map = {
        "dense": "#7f8c8d",
        "std_moe_lb": "#95a5a6",
        "dense_ewc": "#d9534f",
        "dense_lwf": "#e67e22",
        "dense_er_1pct": "#f1c40f",
        "dense_er_2pct": "#3498db",
        "dense_er_5pct": "#2980b9",
        "dense_er_10pct": "#1b4f72",
        "auction_full_eh_ln_preqadapt": "#2ecc71",
        "auction_full_eh_ln_preqmad": "#27ae60",
        "auction_full_eh_ln_v3unified": "#16a085",
        "joint_oracle": "#8e44ad",
    }

    marker_map = {
        "dense": "s",
        "std_moe_lb": "D",
        "dense_ewc": "^",
        "dense_lwf": "v",
        "dense_er_1pct": "o",
        "dense_er_2pct": "o",
        "dense_er_5pct": "o",
        "dense_er_10pct": "o",
        "auction_full_eh_ln_preqadapt": "*",
        "auction_full_eh_ln_preqmad": "*",
        "auction_full_eh_ln_v3unified": "P",
        "joint_oracle": "X",
    }

    methods_seq = [m for m in seq_summary if m != "paired_tests"]

    # Panel (0,0): All-4 Loss vs Forgetting
    ax = axes[0, 0]
    offset_map = {
        "joint_oracle": (6, -13, "left"),
        "auction_full_eh_ln_preqadapt": (-12, -8, "right"),
        "auction_full_eh_ln_v3unified": (-12, 8, "right"),
        "dense_er_10pct": (6, -13, "left"),
        "dense_er_5pct": (8, 4, "left"),
        "dense_er_2pct": (7, -11, "left"),
        "dense_lwf": (7, -10, "left"),
        "dense_ewc": (7, 5, "left"),
        "std_moe_lb": (-10, -10, "right"),
        "dense_er_1pct": (-8, 6, "right"),
        "dense": (-8, -11, "right"),
    }
    for m in methods_seq:
        s = seq_summary[m]
        sz = 70 + 180 * (s["total_stored_floats_mean"] / 1.5e6)
        if m.startswith("auction_"):
            sz *= 1.5
        ax.errorbar(
            s["forgetting_mean"], s["all4_mean"],
            yerr=s["all4_std"], xerr=s["forgetting_std"],
            fmt="none", ecolor=color_map.get(m, "#333333"), alpha=0.45, lw=1.0, capsize=2,
        )
        ax.scatter(
            s["forgetting_mean"], s["all4_mean"],
            s=sz, c=color_map.get(m, "#333333"), marker=marker_map.get(m, "o"),
            edgecolors="black", linewidths=0.8, zorder=4,
            label=label_map.get(m, m).replace("\n", " "),
        )
        short = m.replace("auction_full_eh_ln_", "ours:").replace("dense_", "")
        dx_pt, dy_pt, ha_s = offset_map.get(m, (7, 5, "left"))
        ax.annotate(short, (s["forgetting_mean"], s["all4_mean"]), xytext=(dx_pt, dy_pt),
                    textcoords="offset points", ha=ha_s, fontsize=7.0, alpha=0.95)
    ax.axvline(0.0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.set_xlabel("Mean Forgetting on d0–d2 (nats, lower = better)")
    ax.set_ylabel("Final All-4 Test Loss (nats, lower = better)")
    ax.set_title("Sequential: Loss vs. Forgetting (size ∝ stored floats)", fontsize=10.8, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel (0,1): All-4 Loss vs Stored Raw Replay Sequences
    ax = axes[0, 1]
    raw_offset_map = {
        "auction_full_eh_ln_preqadapt": (9, -8),
        "auction_full_eh_ln_v3unified": (9, 2),
        "joint_oracle": (9, -4),
        "dense_er_10pct": (-6, 9),
    }
    for m in methods_seq:
        s = seq_summary[m]
        raw_s = s["stored_raw_seqs"]
        ax.errorbar(
            raw_s, s["all4_mean"], yerr=s["all4_std"],
            fmt="none", ecolor=color_map.get(m, "#333333"), alpha=0.5, lw=1.0, capsize=2,
        )
        ax.scatter(
            raw_s, s["all4_mean"],
            s=180 if m.startswith("auction_") else 95,
            c=color_map.get(m, "#333333"), marker=marker_map.get(m, "o"),
            edgecolors="black", linewidths=0.8, zorder=4,
        )
        short = m.replace("auction_full_eh_ln_", "ours:").replace("dense_", "")
        dx_r, dy_r = raw_offset_map.get(m, (8, 2))
        ha_r = "right" if dx_r < 0 else "left"
        ax.annotate(f"{short} ({s['all4_mean']:.2f})", (raw_s, s["all4_mean"]),
                    xytext=(dx_r, dy_r), textcoords="offset points", ha=ha_r, fontsize=7.0, alpha=0.95)
    ax.axvline(0.0, color="#27ae60", lw=1.2, ls=":", alpha=0.7)
    ax.set_xlim(left=-120, right=max(1750, max(seq_summary[m]["stored_raw_seqs"] for m in methods_seq) * 1.18))
    ax.set_xlabel("Stored Raw Private Training Sequences in Replay Buffer")
    ax.set_ylabel("Final All-4 Test Loss (nats, lower = better)")
    ax.set_title("Sequential: Loss vs. Raw-Data Replay Footprint", fontsize=10.8, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel (1,0): Grouped bar Sequential vs Gradual+20% Junk
    ax = axes[1, 0]
    bar_order = [
        "dense", "std_moe_lb", "dense_ewc", "dense_lwf",
        "dense_er_2pct", "dense_er_5pct", "dense_er_10pct",
        "auction_full_eh_ln_preqadapt", "auction_full_eh_ln_preqmad", "joint_oracle",
    ]
    bar_ms = [m for m in bar_order if (m in seq_summary or (gj_summary and m in gj_summary))]
    x = np.arange(len(bar_ms))
    if gj_summary is not None:
        w = 0.38
        s_mu = [seq_summary[m]["all4_mean"] if m in seq_summary else np.nan for m in bar_ms]
        s_sd = [seq_summary[m]["all4_std"] if m in seq_summary else 0.0 for m in bar_ms]
        g_mu = [gj_summary[m]["all4_mean"] if m in gj_summary else np.nan for m in bar_ms]
        g_sd = [gj_summary[m]["all4_std"] if m in gj_summary else 0.0 for m in bar_ms]
        ax.bar(x - w / 2, [0 if np.isnan(v) else v for v in s_mu], width=w, yerr=s_sd, capsize=2,
               color="#2980b9", alpha=0.88, label="sequential")
        ax.bar(x + w / 2, [0 if np.isnan(v) else v for v in g_mu], width=w, yerr=g_sd, capsize=2,
               color="#e67e22", alpha=0.85, label="gradual_junk (20% junk)")
        ax.legend(fontsize=8, loc="upper right")
    else:
        s_mu = [seq_summary[m]["all4_mean"] for m in bar_ms]
        s_sd = [seq_summary[m]["all4_std"] for m in bar_ms]
        cols = [color_map.get(m, "#2980b9") for m in bar_ms]
        ax.bar(x, s_mu, yerr=s_sd, capsize=3, color=cols, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([label_map.get(m, m).replace("Ours: full_eh_ln\n", "ours\n") for m in bar_ms],
                       fontsize=6.8, rotation=24, ha="right")
    ax.set_ylabel("Final All-4 Test Loss (nats)")
    ax.set_ylim(bottom=4.0, top=6.75)
    ax.set_title("Sequential vs. Gradual+20% Junk (No Clean Boundaries)", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel (1,1): Per-domain Final Loss on Sequential
    ax = axes[1, 1]
    dom_names = ["prose", "python", "math_gsm8k", "sql"]
    pick_ms = [
        m for m in [
            "dense", "dense_ewc", "dense_lwf", "dense_er_2pct",
            "dense_er_10pct", "auction_full_eh_ln_preqadapt", "joint_oracle",
        ] if m in seq_summary
    ]
    xd = np.arange(4)
    wd = 0.82 / max(1, len(pick_ms))
    for i, m in enumerate(pick_ms):
        vals = seq_summary[m]["per_domain_mean"]
        ax.bar(
            xd + (i - (len(pick_ms) - 1) / 2.0) * wd,
            vals, width=wd, color=color_map.get(m, "#333333"), alpha=0.88,
            label=m.replace("auction_full_eh_ln_", "ours:").replace("dense_", ""),
        )
    ax.set_xticks(xd)
    ax.set_xticklabels(dom_names, fontsize=9.5)
    ax.set_ylabel("Final Test Loss (nats)")
    ax.set_ylim(bottom=3.5, top=7.45)
    ax.set_title("Sequential: Per-Domain Final Test Loss", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.3, ncol=2, loc="upper right", framealpha=0.92)

    fig.suptitle(
        "Experiment 6: Dedicated Continual-Learning Baselines vs. Autonomous Modular Brain\n"
        "(Strict Equal Total FLOPs, Real Public Text V=2048 T=64)",
        fontsize=12.6, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_storage_pareto(
    seq_summary: Dict[str, Any],
    gj_summary: Optional[Dict[str, Any]],
    out_png: Path,
) -> None:
    """
    2-panel focused Pareto view highlighting ALL 4 axes requested by reviewers:
      (0) All-4 Loss vs. Total Stored Floats (LM params + Fisher/teacher/bidder/hash tables)
      (1) Mean Forgetting vs. Stored Raw Replay Sequences (showing exact 0%-replay gap)
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    color_map = {
        "dense": "#7f8c8d", "std_moe_lb": "#95a5a6",
        "dense_ewc": "#d9534f", "dense_lwf": "#e67e22",
        "dense_er_1pct": "#f1c40f", "dense_er_2pct": "#3498db",
        "dense_er_5pct": "#2980b9", "dense_er_10pct": "#1b4f72",
        "auction_full_eh_ln_preqadapt": "#2ecc71",
        "auction_full_eh_ln_preqmad": "#27ae60",
        "auction_full_eh_ln_v3unified": "#16a085",
        "joint_oracle": "#8e44ad",
    }
    marker_map = {
        "dense": "s", "std_moe_lb": "D", "dense_ewc": "^", "dense_lwf": "v",
        "dense_er_1pct": "o", "dense_er_2pct": "o", "dense_er_5pct": "o", "dense_er_10pct": "o",
        "auction_full_eh_ln_preqadapt": "*", "auction_full_eh_ln_preqmad": "*",
        "auction_full_eh_ln_v3unified": "P", "joint_oracle": "X",
    }
    methods = [m for m in seq_summary if m != "paired_tests"]

    # Panel 0: All-4 Loss vs Total Stored Floats (M)
    ax = axes[0]
    offs0 = {
        "dense": (8, -6, "left"),
        "dense_er_1pct": (8, 4, "left"),
        "dense_er_2pct": (8, 4, "left"),
        "dense_er_5pct": (8, 4, "left"),
        "dense_er_10pct": (8, -2, "left"),
        "joint_oracle": (8, -10, "left"),
        "dense_lwf": (8, 2, "left"),
        "std_moe_lb": (8, 2, "left"),
        "dense_ewc": (8, 2, "left"),
        "auction_full_eh_ln_preqadapt": (-8, -14, "right"),
        "auction_full_eh_ln_v3unified": (-8, 8, "right"),
    }
    for m in methods:
        s = seq_summary[m]
        xm = s["total_stored_floats_mean"] / 1e6
        ax.errorbar(xm, s["all4_mean"], yerr=s["all4_std"], fmt="none",
                    ecolor=color_map.get(m, "#333333"), alpha=0.5, capsize=2)
        ax.scatter(xm, s["all4_mean"], s=170 if m.startswith("auction_") else 90,
                   c=color_map.get(m, "#333333"), marker=marker_map.get(m, "o"),
                   edgecolors="black", linewidths=0.8, zorder=4)
        short = m.replace("auction_full_eh_ln_", "ours:").replace("dense_", "")
        dx, dy, ha = offs0.get(m, (8, 2, "left"))
        ax.annotate(short, (xm, s["all4_mean"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, fontsize=7.2)
    ax.set_xlabel("Total Stored Floats / Params (Millions: LM + Fisher/Teacher/Tables)")
    ax.set_ylabel("Sequential Final All-4 Loss (nats, lower = better)")
    ax.set_xlim(left=0.15, right=3.55)
    ax.set_title("Loss vs. Total Stored Model/State Memory", fontsize=10.8, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel 1: Mean Forgetting vs Stored Raw Replay Sequences (Sequential + Gradual+Junk)
    ax = axes[1]
    for m in methods:
        s = seq_summary[m]
        xr = s["stored_raw_seqs"]
        ax.errorbar(xr, s["forgetting_mean"], yerr=s["forgetting_std"], fmt="none",
                    ecolor=color_map.get(m, "#333333"), alpha=0.5, capsize=2)
        ax.scatter(xr, s["forgetting_mean"], s=170 if m.startswith("auction_") else 90,
                   c=color_map.get(m, "#333333"), marker=marker_map.get(m, "o"),
                   edgecolors="black", linewidths=0.8, zorder=4, label=None)
        short = m.replace("auction_full_eh_ln_", "ours:").replace("dense_", "")
        dy = -11 if m == "auction_full_eh_ln_preqadapt" else (7 if m == "auction_full_eh_ln_v3unified" else 3)
        dx = -6 if m == "dense_er_10pct" else 8
        ha = "right" if dx < 0 else "left"
        if m == "dense_er_1pct":
            dx, dy, ha = 8, -7, "left"
        elif m == "dense":
            dx, dy, ha = 8, 5, "left"
        elif m == "dense_ewc":
            dx, dy, ha = 8, -6, "left"
        elif m == "dense_lwf":
            dx, dy, ha = 8, -4, "left"
        ax.annotate(f"{short} ({s['forgetting_mean']:+.2f})", (xr, s["forgetting_mean"]),
                    xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.0)
    if gj_summary is not None:
        # Overlay gradual_junk hollow markers for ER & ours
        for m in ("dense_er_2pct", "dense_er_5pct", "dense_er_10pct", "auction_full_eh_ln_preqmad"):
            if m in gj_summary:
                sg = gj_summary[m]
                ax.scatter(sg["stored_raw_seqs"], sg["forgetting_mean"], s=95,
                           facecolors="none", edgecolors=color_map.get(m, "#333333"),
                           marker=marker_map.get(m, "o"), linewidths=1.6, zorder=5)
        ax.scatter([], [], facecolors="none", edgecolors="black", s=80, linewidths=1.4, label="gradual_junk (hollow)")
        ax.scatter([], [], c="black", s=80, label="sequential (filled)")
        ax.legend(fontsize=7.8, loc="upper right")
    ax.axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.55)
    ax.axvline(0.0, color="#27ae60", lw=1.2, ls=":", alpha=0.7)
    ax.set_xlim(left=-130, right=1800)
    ax.set_xlabel("Stored Raw Private Training Sequences in Replay Buffer")
    ax.set_ylabel("Mean Forgetting on d0–d2 (nats, 0 = none)")
    ax.set_title("Forgetting vs. Raw-Data Replay Footprint", fontsize=10.8, fontweight="bold")
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Experiment 6: 4-Axis Pareto Tradeoff — Quality, Forgetting, Raw Replay, and Stored Memory",
        fontsize=12.0, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_sweep(sweep_results: List[Dict[str, Any]], out_png: Path, title: str) -> None:
    ewc_r = [r for r in sweep_results if r["base_method"] == "dense_ewc"]
    lwf_r = [r for r in sweep_results if r["base_method"] == "dense_lwf"]
    er_r = [r for r in sweep_results if r["base_method"].startswith("dense_er_")]

    n_panels = sum(1 for grp in (ewc_r, lwf_r, er_r) if grp)
    if n_panels == 0:
        return
    fig, axes = plt.subplots(1, n_panels, figsize=(4.8 * n_panels, 4.3))
    if n_panels == 1:
        axes = [axes]
    idx = 0
    if ewc_r:
        ax = axes[idx]; idx += 1
        modes = list(dict.fromkeys((r["hparams"]["ewc_mode"], r["hparams"]["fisher_mode"]) for r in ewc_r))
        for mode, fm in modes:
            sub = sorted([r for r in ewc_r if r["hparams"]["ewc_mode"] == mode and r["hparams"]["fisher_mode"] == fm],
                         key=lambda r: r["hparams"]["ewc_lambda"])
            xs = [r["hparams"]["ewc_lambda"] for r in sub]
            ys = [r["final_mean_loss"] for r in sub]
            fs = [r["mean_forgetting"] for r in sub]
            ax.plot(xs, ys, "-o", label=f"All-4 ({mode},{fm})")
            ax.plot(xs, fs, "--s", alpha=0.7, label=f"Fgt ({mode},{fm})")
        ax.set_xscale("log")
        ax.set_xlabel("lambda_ewc")
        ax.set_ylabel("Loss / Forgetting (nats)")
        ax.set_title("EWC Hyperparameter Sweep (seed 0)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    if lwf_r:
        ax = axes[idx]; idx += 1
        temps = sorted(set(r["hparams"]["lwf_temp"] for r in lwf_r))
        for T in temps:
            sub = sorted([r for r in lwf_r if r["hparams"]["lwf_temp"] == T],
                         key=lambda r: r["hparams"]["lwf_alpha"])
            xs = [r["hparams"]["lwf_alpha"] for r in sub]
            ys = [r["final_mean_loss"] for r in sub]
            ax.plot(xs, ys, "-o", label=f"All-4 (T={T})")
        ax.set_xlabel("lwf_alpha")
        ax.set_ylabel("Final All-4 Loss (nats)")
        ax.set_title("LwF Hyperparameter Sweep (seed 0)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)
    if er_r:
        ax = axes[idx]; idx += 1
        lbls = [r["method"] for r in er_r]
        ys = [r["final_mean_loss"] for r in er_r]
        fs = [r["mean_forgetting"] for r in er_r]
        x = np.arange(len(lbls))
        ax.bar(x - 0.18, ys, width=0.35, label="All-4 Loss")
        ax.bar(x + 0.18, fs, width=0.35, label="Forgetting")
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, rotation=20, ha="right", fontsize=8)
        ax.set_title("ER Mix Ratio Check (seed 0)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5)

    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6 CL Baselines Runner")
    parser.add_argument("--mode", choices=["sweep", "bench", "plot_only"], required=True)
    parser.add_argument("--scenarios", type=str, nargs="+", default=["sequential"])
    parser.add_argument("--methods", type=str, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default=str(results_dir('exp6_cl_baselines')))
    parser.add_argument("--tag", type=str, required=True)

    # Shared training setup (identical to Exp 4 Part B)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--train-per-domain", type=int, default=6000)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps-per-stage", type=int, default=120)
    parser.add_argument("--ramp-steps", type=int, default=30)
    parser.add_argument("--junk-frac", type=float, default=0.20)
    parser.add_argument("--lr-lm", type=float, default=3e-3)

    # Tuned CL defaults (updated after sweep)
    parser.add_argument("--ewc-mode", type=str, default="online", choices=["online", "classic"])
    parser.add_argument("--ewc-lambda", type=float, default=100.0)
    parser.add_argument("--ewc-gamma", type=float, default=1.0)
    parser.add_argument("--fisher-mode", type=str, default="true", choices=["true", "empirical"])
    parser.add_argument("--n-fisher-seqs", type=int, default=256)
    parser.add_argument("--ewc-rolling-period", type=int, default=0)
    parser.add_argument("--lwf-alpha", type=float, default=1.0)
    parser.add_argument("--lwf-temp", type=float, default=2.0)
    parser.add_argument("--lwf-rolling-period", type=int, default=0)
    parser.add_argument("--er-mix-frac", type=float, default=0.50)

    # Sweep grids
    parser.add_argument("--ewc-lambdas", type=float, nargs="+", default=[10.0, 50.0, 200.0, 1000.0, 5000.0])
    parser.add_argument("--lwf-alphas", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0, 4.0])
    parser.add_argument("--lwf-temps", type=float, nargs="+", default=[2.0])
    parser.add_argument("--er-mix-grid", type=float, nargs="+", default=[0.25, 0.50])
    parser.add_argument("--sweep-parts", type=str, nargs="+", default=["ewc", "lwf", "er"])

    # Plot merge inputs
    parser.add_argument("--merge-jsons", type=str, nargs="*", default=[])
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.tag}.json"

    if args.mode == "plot_only":
        by_sc: Dict[str, List[Dict[str, Any]]] = {}
        for jp in args.merge_jsons:
            d = json.loads(Path(jp).read_text())
            for sc, sc_d in d.get("scenarios", {}).items():
                by_sc.setdefault(sc, [])
                existing = {(r["method"], int(r["seed"])) for r in by_sc[sc]}
                for r in sc_d.get("results", []):
                    if (r["method"], int(r["seed"])) not in existing:
                        by_sc[sc].append(r)
                        existing.add((r["method"], int(r["seed"])))
        merged_out: Dict[str, Any] = {"args": vars(args), "scenarios": {}}
        for sc in ("sequential", "gradual_junk"):
            if sc not in by_sc:
                continue
            existing = {(r["method"], int(r["seed"])) for r in by_sc[sc]}
            for rr in load_exp4_references(sc):
                if (rr["method"], int(rr["seed"])) not in existing:
                    by_sc[sc].append(rr)
                    existing.add((rr["method"], int(rr["seed"])))
            summ = summarize_table(by_sc[sc], sc)
            merged_out["scenarios"][sc] = {"summary": summ, "results": by_sc[sc]}
        json_path.write_text(json.dumps(merged_out, indent=2))
        png_path = out_dir / f"{args.tag}_pareto.png"
        gj_s = merged_out["scenarios"]["gradual_junk"]["summary"] if "gradual_junk" in merged_out["scenarios"] else None
        plot_pareto_suite(merged_out["scenarios"]["sequential"]["summary"], gj_s, png_path)
        sp_png = out_dir / f"{args.tag}_storage_pareto.png"
        plot_storage_pareto(merged_out["scenarios"]["sequential"]["summary"], gj_s, sp_png)
        print(f"\nSaved merged JSON: {json_path}\nSaved Pareto plot: {png_path}\nSaved storage plot: {sp_png}")
        return

    cache_dir = str(out_dir / "real_data_cache")
    bundle = load_or_build_real_dataset(
        cache_dir=cache_dir,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        train_per_domain=args.train_per_domain,
    )
    model_cfg = ModelConfig(
        vocab_size=int(bundle["vocab_size"]),
        seq_len=int(bundle["seq_len"]),
        n_layers=args.n_layers,
        d_model=args.d_model,
        n_heads=4,
        d_ff=args.d_ff,
    )

    if json_path.exists():
        full_out = json.loads(json_path.read_text())
        print(f"Resuming checkpoint: {json_path}", flush=True)
    else:
        full_out = {"args": vars(args), "scenarios": {}}

    if args.mode == "sweep":
        sc = args.scenarios[0]
        prev_res = list(full_out["scenarios"].get(sc, {}).get("results", []))
        done = {(r["method"], int(r["seed"])) for r in prev_res}
        cfgs: List[CLRunConfig] = []

        if "ewc" in args.sweep_parts:
            for fm in [args.fisher_mode]:
                for lam in args.ewc_lambdas:
                    cfgs.append(CLRunConfig(
                        scenario=sc, method="dense_ewc", seed=args.seeds[0],
                        batch_size=args.batch_size, steps_per_stage=args.steps_per_stage,
                        ramp_steps=args.ramp_steps, junk_frac=args.junk_frac, lr_lm=args.lr_lm,
                        ewc_mode=args.ewc_mode, ewc_lambda=lam, ewc_gamma=args.ewc_gamma,
                        fisher_mode=fm, n_fisher_seqs=args.n_fisher_seqs,
                        ewc_rolling_period=args.ewc_rolling_period,
                        label_override=f"ewc_{args.ewc_mode}_{fm}_l{lam:g}",
                    ))
        if "lwf" in args.sweep_parts:
            for T in args.lwf_temps:
                for a in args.lwf_alphas:
                    cfgs.append(CLRunConfig(
                        scenario=sc, method="dense_lwf", seed=args.seeds[0],
                        batch_size=args.batch_size, steps_per_stage=args.steps_per_stage,
                        ramp_steps=args.ramp_steps, junk_frac=args.junk_frac, lr_lm=args.lr_lm,
                        lwf_alpha=a, lwf_temp=T, lwf_rolling_period=args.lwf_rolling_period,
                        label_override=f"lwf_T{T:g}_a{a:g}",
                    ))
        if "er" in args.sweep_parts:
            for mf in args.er_mix_grid:
                cfgs.append(CLRunConfig(
                    scenario=sc, method="dense_er_5pct", seed=args.seeds[0],
                    batch_size=args.batch_size, steps_per_stage=args.steps_per_stage,
                    ramp_steps=args.ramp_steps, junk_frac=args.junk_frac, lr_lm=args.lr_lm,
                    er_mix_frac=mf,
                    label_override=f"er5_mix{int(round(mf*100))}",
                ))

        print(f"\n=== EXP 6 SWEEP | {sc} | {len(cfgs)} configs | threads={args.threads} ===", flush=True)
        for ccfg in cfgs:
            lbl = ccfg.label_override or ccfg.method
            if (lbl, int(ccfg.seed)) in done:
                print(f"  {lbl:<28} | SKIP (checkpointed)", flush=True)
                continue
            res = run_cl_experiment(bundle, model_cfg, ccfg)
            prev_res.append(res)
            done.add((res["method"], int(res["seed"])))
            full_out["scenarios"][sc] = {"summary": {}, "results": prev_res}
            json_path.write_text(json.dumps(full_out, indent=2))
            d_str = "/".join(f"{v:.2f}" for v in res["final_per_domain"])
            f_extra = ""
            if res["fisher_history"]:
                f_mu = res["fisher_history"][0]["mean"]
                f_extra = f" F0_mu={f_mu:.2e}"
            print(
                f"  {res['method']:<28} | all4={res['final_mean_loss']:.4f} fgt={res['mean_forgetting']:+.4f} "
                f"[{d_str}] st={res['global_steps']} ovh={res['flops']['overhead_frac']*100:4.2f}% "
                f"({res['wall_sec']:.1f}s){f_extra}",
                flush=True,
            )
        png_path = out_dir / f"{args.tag}.png"
        plot_sweep(prev_res, png_path, f"Exp 6 Sweep ({sc}, {args.tag})")
        print(f"\nSaved sweep JSON: {json_path}\nSaved sweep plot: {png_path}")
        return

    # Benchmark mode
    methods = args.methods or ["dense_ewc", "dense_lwf", "dense_er_2pct", "dense_er_5pct", "dense_er_10pct"]
    for sc in args.scenarios:
        prev_res = list(full_out["scenarios"].get(sc, {}).get("results", []))
        done = {(r["method"], int(r["seed"])) for r in prev_res}
        print(f"\n=== EXP 6 BENCH | {sc} | seeds={args.seeds} | methods={methods} | threads={args.threads} ===", flush=True)
        for seed in args.seeds:
            for m in methods:
                if (m, int(seed)) in done:
                    print(f"  seed={seed} {m:<24} | SKIP (checkpointed)", flush=True)
                    continue
                ccfg = CLRunConfig(
                    scenario=sc, method=m, seed=seed,
                    batch_size=args.batch_size, steps_per_stage=args.steps_per_stage,
                    ramp_steps=args.ramp_steps, junk_frac=args.junk_frac, lr_lm=args.lr_lm,
                    ewc_mode=args.ewc_mode, ewc_lambda=args.ewc_lambda, ewc_gamma=args.ewc_gamma,
                    fisher_mode=args.fisher_mode, n_fisher_seqs=args.n_fisher_seqs,
                    ewc_rolling_period=args.ewc_rolling_period,
                    lwf_alpha=args.lwf_alpha, lwf_temp=args.lwf_temp,
                    lwf_rolling_period=args.lwf_rolling_period,
                    er_mix_frac=args.er_mix_frac,
                )
                res = run_cl_experiment(bundle, model_cfg, ccfg)
                prev_res.append(res)
                done.add((res["method"], int(res["seed"])))
                full_out["scenarios"][sc] = {"summary": {}, "results": prev_res}
                json_path.write_text(json.dumps(full_out, indent=2))
                d_str = "/".join(f"{v:.2f}" for v in res["final_per_domain"])
                er_j = ""
                if res["storage"]["er_domain_stats"] is not None:
                    er_j = f" buf_j={res['storage']['er_domain_stats']['junk_frac']*100:.1f}%"
                print(
                    f"  seed={seed} {res['method']:<24} | all4={res['final_mean_loss']:.4f} "
                    f"fgt={res['mean_forgetting']:+.4f} [{d_str}] st={res['global_steps']} "
                    f"ovh={res['flops']['overhead_frac']*100:4.2f}% totF={res['flops']['total']:.3e}{er_j} "
                    f"({res['wall_sec']:.1f}s)",
                    flush=True,
                )

        # Combine with Exp 4 refs for summary printout (keep JSON pure or separate merged file)
        combined = list(prev_res)
        seen_c = {(r["method"], int(r["seed"])) for r in combined}
        for rr in load_exp4_references(sc):
            if (rr["method"], int(rr["seed"])) not in seen_c:
                combined.append(rr)
                seen_c.add((rr["method"], int(rr["seed"])))
        summ = summarize_table(combined, sc)
        full_out["scenarios"][sc]["summary"] = summ
        json_path.write_text(json.dumps(full_out, indent=2))

    if "sequential" in full_out["scenarios"]:
        seq_s = full_out["scenarios"]["sequential"]["summary"]
        gj_s = full_out["scenarios"]["gradual_junk"]["summary"] if "gradual_junk" in full_out["scenarios"] else None
        png_path = out_dir / f"{args.tag}_pareto.png"
        plot_pareto_suite(seq_s, gj_s, png_path)
        print(f"\nSaved JSON: {json_path}\nSaved plot: {png_path}")


if __name__ == "__main__":
    main()
