"""
Experiment 8A Analysis, Merging, Statistical Testing & Publication-Quality Plotting.

Merges one or more run_exp8a.py JSON files (e.g., main3seed_real.json, main3seed_overlap.json,
main3seed_xref400.json), prints complete tables + paired t-tests, and generates 5 figures:
  1. <out_prefix>_loss_breakdown.png     : Pure vs Concat-2 vs Interleaved-4 (+ FLOP ratio)
  2. <out_prefix>_boundary_curve.png     : Boundary-relative loss curve (Shared vs Isolated vs Reset vs Oracle)
  3. <out_prefix>_router_ablation.png    : Sliding Window vs Causal Huberized CUSUM (FSW-post-t4, lag, loss)
  4. <out_prefix>_cross_ref.png          : End-to-end 3-seed Cross-Ref + Real shared_ctx transfer proof
  5. <out_prefix>_induction_mech.png     : Mechanistic diagnostic (warm vs cold vs delta vs shared_emb/ln1)
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel

from core.paths import results_dir


def _sd(arr: List[float]) -> float:
    return float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0


def _merge_jsons(paths: List[Path]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {"sources": [str(p) for p in paths], "benchmarks": {}}
    by_bm: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {}
    meta_bm: Dict[str, Dict[str, Any]] = {}
    for p in paths:
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for bm, bmd in d.get("benchmarks", {}).items():
            by_bm.setdefault(bm, {})
            meta_bm[bm] = {k: v for k, v in bmd.items() if k != "runs"}
            for r in bmd.get("runs", []):
                by_bm[bm][(r["model"], int(r["seed"]))] = r
    for bm, rmap in by_bm.items():
        runs = sorted(rmap.values(), key=lambda x: (x["model"], int(x["seed"])))
        entry = dict(meta_bm[bm])
        entry["runs"] = runs
        merged["benchmarks"][bm] = entry
    return merged


def _get_pol(run: Dict[str, Any], pname: str) -> Optional[Dict[str, Any]]:
    for pr in run["policies"]:
        if pr["policy"] == pname:
            return pr
    return None


def _runs_for(bmd: Dict[str, Any], model: str) -> List[Dict[str, Any]]:
    return sorted([r for r in bmd["runs"] if r["model"] == model], key=lambda x: int(x["seed"]))


def _collect_metric(
    bmd: Dict[str, Any], model: str, policy: str, getter
) -> Tuple[List[int], List[float]]:
    seeds, vals = [], []
    for r in _runs_for(bmd, model):
        pr = _get_pol(r, policy)
        if pr is None:
            continue
        v = getter(pr)
        if v is not None and not np.isnan(v):
            seeds.append(int(r["seed"]))
            vals.append(float(v))
    return seeds, vals


def _paired_test(
    bmd: Dict[str, Any],
    m1: str, p1: str,
    m2: str, p2: str,
    getter,
) -> Optional[Dict[str, float]]:
    s1, v1 = _collect_metric(bmd, m1, p1, getter)
    s2, v2 = _collect_metric(bmd, m2, p2, getter)
    d1 = dict(zip(s1, v1))
    d2 = dict(zip(s2, v2))
    common = sorted(set(d1) & set(d2))
    if len(common) < 2:
        return None
    a1 = np.array([d1[s] for s in common])
    a2 = np.array([d2[s] for s in common])
    diff = a1 - a2
    if np.allclose(diff, 0.0):
        t_s, p_v = 0.0, 1.0
    else:
        t_s, p_v = ttest_rel(a1, a2)
    return {
        "n": len(common),
        "m1_mean": float(a1.mean()),
        "m2_mean": float(a2.mean()),
        "diff_mean": float(diff.mean()),
        "diff_std": _sd(diff.tolist()),
        "t_stat": float(t_s),
        "p_val": float(p_v),
    }


def summarize_benchmark(bm: str, bmd: Dict[str, Any], primary_span: str = "cusum_shared_k0.5_T8") -> Dict[str, Any]:
    print("\n" + "=" * 150)
    print(f"BENCHMARK: {bm} | V={bmd['model_cfg']['vocab_size']} T={bmd['model_cfg']['seq_len']}")
    print(
        f"{'Model / Policy':<42} | {'Pure':>11} | {'FSW/p4%':>9} | {'Concat-2':>11} | "
        f"{'Inter4-Q':>11} | {'Lag':>4} | {'ShRef':>6} | {'XRef (Acc)':>12} | {'FLOPx':>5}"
    )
    print("-" * 150)

    rows = [
        ("dense", "dense"),
        ("std_moe_lb", "std_moe_lb"),
        ("joint_oracle", "joint_oracle"),
        ("full_warm", "seq_top1"),
        ("full_warm", "seq_top2_gap_m2.5_prob"),
        ("full_warm", "seq_top2_always_prob"),
        ("full_warm", "span_shared_W8_h0.5"),
        ("full_warm", "span_shared_W8_h1.0"),
        ("full_warm", "span_shared_W16_h0.5"),
        ("full_warm", "span_shared_W16_h1.0"),
        ("full_warm", "span_shared_W32_h0.5"),
        ("full_warm", "cusum_shared_k0.5_T6"),
        ("full_warm", "cusum_shared_k0.5_T8"),
        ("full_warm", "cusum_isolated_k0.5_T8"),
        ("full_warm", "cusum_reset_k0.5_T8"),
        ("full_warm", "cusum_shared_k0.5_T12"),
        ("full_warm", "cusum_shared_k1.0_T8"),
        ("full_warm", "cusum_shared_k1.0_T12"),
        ("full_warm", "cusum_isolated_k1.0_T12"),
        ("full_warm", "cusum_reset_k1.0_T12"),
        ("full_warm", "cusum_shared_k1.0_T16"),
        ("full_warm", "oracle_shared_kv"),
        ("full_warm", "oracle_isolated_kv"),
        ("full_warm", "oracle_reset_kv"),
        ("full_cold", "seq_top1"),
        ("full_cold", "cusum_shared_k0.5_T8"),
        ("full_cold", "cusum_isolated_k0.5_T8"),
        ("full_cold", "oracle_shared_kv"),
        ("full_cold", "oracle_isolated_kv"),
        ("delta_eh_shU32_hb_r8", "seq_top1"),
        ("delta_eh_shU32_hb_r8", "cusum_shared_k0.5_T8"),
        ("delta_eh_shU32_hb_r8", "cusum_isolated_k0.5_T8"),
        ("delta_eh_shU32_hb_r8", "cusum_reset_k0.5_T8"),
        ("delta_eh_shU32_hb_r8", "oracle_shared_kv"),
        ("delta_eh_shU32_hb_r8", "oracle_isolated_kv"),
    ]
    tbl: Dict[str, Any] = {}
    for m, p in rows:
        _, pu = _collect_metric(bmd, m, p, lambda x: x["pure"]["mean_loss"])
        if not pu:
            continue
        _, fsw = _collect_metric(bmd, m, p, lambda x: 100.0 * x["pure"]["false_switch_rate"])
        _, fp4 = _collect_metric(bmd, m, p, lambda x: 100.0 * x["pure"].get("false_switch_post_t4", x["pure"]["false_switch_rate"]))
        _, c2 = _collect_metric(bmd, m, p, lambda x: x["concat2"]["mean_loss"])
        _, i4 = _collect_metric(bmd, m, p, lambda x: x["inter4_quad"]["mean_loss"])
        _, lag = _collect_metric(bmd, m, p, lambda x: x["concat2"].get("switch_lag_mean"))
        _, fl = _collect_metric(bmd, m, p, lambda x: x["concat2"]["total_flop_ratio"])
        _, sh = _collect_metric(bmd, m, p, lambda x: (x["shared_ctx"] or {}).get("ref_loss"))
        _, xr = _collect_metric(bmd, m, p, lambda x: (x["cross_ref"] or {}).get("ref_loss"))
        _, xa = _collect_metric(bmd, m, p, lambda x: 100.0 * x["cross_ref"]["ref_top1_acc"] if x.get("cross_ref") else None)

        lbl = f"{m}" if m == p else f"{m}:{p}"
        lag_s = f"{np.mean(lag):4.1f}" if lag else "   -"
        sh_s = f"{np.mean(sh):6.3f}" if sh else "     -"
        xr_s = f"{np.mean(xr):4.2f} ({np.mean(xa):4.1f}%)" if xr else "           -"
        print(
            f"{lbl:<42} | {np.mean(pu):5.3f}±{_sd(pu):.3f} | {np.mean(fsw):4.1f}/{np.mean(fp4):4.1f} | "
            f"{np.mean(c2):5.3f}±{_sd(c2):.3f} | {np.mean(i4):5.3f}±{_sd(i4):.3f} | "
            f"{lag_s} | {sh_s} | {xr_s:>12} | {np.mean(fl):5.3f}"
        )
        tbl[lbl] = {
            "n": len(pu),
            "pure_mean": float(np.mean(pu)), "pure_std": _sd(pu),
            "fsw_pct": float(np.mean(fsw)),
            "fsw_post_t4_pct": float(np.mean(fp4)),
            "c2_mean": float(np.mean(c2)), "c2_std": _sd(c2),
            "i4q_mean": float(np.mean(i4)), "i4q_std": _sd(i4),
            "lag_mean": float(np.mean(lag)) if lag else None,
            "flop_ratio": float(np.mean(fl)),
            "shared_ctx_ref_loss": float(np.mean(sh)) if sh else None,
            "xref_ref_loss": float(np.mean(xr)) if xr else None,
            "xref_ref_acc_pct": float(np.mean(xa)) if xa else None,
        }
    print("=" * 150)

    # Model-level metadata summary (NMI, purity, forgetting, drift, parents)
    print(f"\nContinual Training Summary ({bm}):")
    for m in ("dense", "std_moe_lb", "joint_oracle", "full_warm", "full_cold", "delta_eh_shU32_hb_r8"):
        runs = _runs_for(bmd, m)
        if not runs:
            continue
        nmis = [r["train_meta"]["final_nmi"] for r in runs]
        purs = [100.0 * r["train_meta"]["final_purity"] for r in runs]
        fgts = [r["train_meta"]["mean_forgetting"] for r in runs]
        drifts = [r["train_meta"]["max_frozen_drift_all"] for r in runs]
        ovhs = [r["train_meta"]["train_ovh_pct"] for r in runs]
        regs = [r["train_meta"]["n_regions"] for r in runs]
        pars = [r["train_meta"].get("parent_ids", []) for r in runs]
        print(
            f"  {m:<22}: n={len(runs)} reg={np.mean(regs):.1f} NMI={np.mean(nmis):.3f}±{_sd(nmis):.3f} "
            f"pur={np.mean(purs):5.1f}% fgt={np.mean(fgts):+.4f}±{_sd(fgts):.4f} "
            f"max_drift={max(drifts):.1e} tr_ovh={np.mean(ovhs):.2f}% parents={pars}"
        )

    iso_p = primary_span.replace("shared", "isolated")
    rst_p = primary_span.replace("shared", "reset")
    tests = {}
    comparisons = [
        ("c2_vs_seq_top1", "full_warm", primary_span, "full_warm", "seq_top1", lambda x: x["concat2"]["mean_loss"]),
        ("i4q_vs_seq_top1", "full_warm", primary_span, "full_warm", "seq_top1", lambda x: x["inter4_quad"]["mean_loss"]),
        ("c2_vs_top2_gap", "full_warm", primary_span, "full_warm", "seq_top2_gap_m2.5_prob", lambda x: x["concat2"]["mean_loss"]),
        ("i4q_vs_top2_gap", "full_warm", primary_span, "full_warm", "seq_top2_gap_m2.5_prob", lambda x: x["inter4_quad"]["mean_loss"]),
        ("c2_vs_top2_always", "full_warm", primary_span, "full_warm", "seq_top2_always_prob", lambda x: x["concat2"]["mean_loss"]),
        ("i4q_vs_top2_always", "full_warm", primary_span, "full_warm", "seq_top2_always_prob", lambda x: x["inter4_quad"]["mean_loss"]),
        ("c2_vs_dense", "full_warm", primary_span, "dense", "dense", lambda x: x["concat2"]["mean_loss"]),
        ("c2_vs_std_moe", "full_warm", primary_span, "std_moe_lb", "std_moe_lb", lambda x: x["concat2"]["mean_loss"]),
        ("c2_vs_isolated", "full_warm", primary_span, "full_warm", iso_p, lambda x: x["concat2"]["mean_loss"]),
        ("c2_vs_reset", "full_warm", primary_span, "full_warm", rst_p, lambda x: x["concat2"]["mean_loss"]),
        ("oracle_c2_sh_vs_iso", "full_warm", "oracle_shared_kv", "full_warm", "oracle_isolated_kv", lambda x: x["concat2"]["mean_loss"]),
        ("oracle_i4q_vs_joint", "full_warm", "oracle_shared_kv", "joint_oracle", "joint_oracle", lambda x: x["inter4_quad"]["mean_loss"]),
        ("cusum_vs_window_pure", "full_warm", primary_span, "full_warm", "span_shared_W8_h0.5", lambda x: x["pure"]["mean_loss"]),
        ("cusum_vs_window_c2", "full_warm", primary_span, "full_warm", "span_shared_W8_h0.5", lambda x: x["concat2"]["mean_loss"]),
        ("pure_vs_seq_top1", "full_warm", primary_span, "full_warm", "seq_top1", lambda x: x["pure"]["mean_loss"]),
        ("shctx_sh_vs_iso", "full_warm", "oracle_shared_kv", "full_warm", "oracle_isolated_kv", lambda x: (x["shared_ctx"] or {}).get("ref_loss")),
        ("shctx_warm_vs_cold", "full_warm", "oracle_shared_kv", "full_cold", "oracle_shared_kv", lambda x: (x["shared_ctx"] or {}).get("ref_loss")),
        ("xref_cusum_sh_vs_iso", "full_warm", primary_span, "full_warm", iso_p, lambda x: (x["cross_ref"] or {}).get("ref_loss")),
        ("xref_oracle_sh_vs_iso", "full_warm", "oracle_shared_kv", "full_warm", "oracle_isolated_kv", lambda x: (x["cross_ref"] or {}).get("ref_loss")),
        ("xref_warm_vs_cold", "full_warm", "oracle_shared_kv", "full_cold", "oracle_shared_kv", lambda x: (x["cross_ref"] or {}).get("ref_loss")),
        ("delta_c2_vs_seq_top1", "delta_eh_shU32_hb_r8", primary_span, "delta_eh_shU32_hb_r8", "seq_top1", lambda x: x["concat2"]["mean_loss"]),
        ("delta_xref_sh_vs_iso", "delta_eh_shU32_hb_r8", primary_span, "delta_eh_shU32_hb_r8", iso_p, lambda x: (x["cross_ref"] or {}).get("ref_loss")),
    ]
    print(f"\nPaired t-tests ({bm}, primary={primary_span}):")
    for name, m1, p1, m2, p2, fn in comparisons:
        res = _paired_test(bmd, m1, p1, m2, p2, fn)
        if res is not None:
            tests[name] = res
            print(
                f"  {name:<26}: delta={res['diff_mean']:+.4f}±{res['diff_std']:.4f} "
                f"(t={res['t_stat']:+.2f}, p={res['p_val']:.4f}, n={res['n']})"
            )
    return {"table": tbl, "paired_tests": tests}


def plot_loss_breakdown(merged: Dict[str, Any], out_png: Path, primary_span: str) -> None:
    bms = list(merged["benchmarks"].keys())
    fig, axes = plt.subplots(1, len(bms), figsize=(6.5 * len(bms), 5.1), squeeze=False)
    specs = [
        ("dense", "dense", "dense"),
        ("std_moe_lb", "std_moe_lb", "std_moe_lb"),
        ("full_warm", "seq_top1", "seq_top1"),
        ("full_warm", "seq_top2_gap_m2.5_prob", "seq_top2_gap"),
        ("full_warm", primary_span, "CUSUM\nshared_kv"),
        ("full_warm", primary_span.replace("shared", "reset"), "CUSUM\nreset_kv"),
        ("full_warm", "oracle_shared_kv", "oracle\nshared_kv"),
        ("delta_eh_shU32_hb_r8", primary_span, "ΔshU32\nCUSUM sh"),
        ("joint_oracle", "joint_oracle", "joint_oracle"),
    ]
    for col, bm in enumerate(bms):
        ax = axes[0, col]
        bmd = merged["benchmarks"][bm]
        avail = []
        for m, p, lbl in specs:
            _, pu = _collect_metric(bmd, m, p, lambda x: x["pure"]["mean_loss"])
            if pu:
                _, c2 = _collect_metric(bmd, m, p, lambda x: x["concat2"]["mean_loss"])
                _, i4 = _collect_metric(bmd, m, p, lambda x: x["inter4_quad"]["mean_loss"])
                _, fl = _collect_metric(bmd, m, p, lambda x: x["concat2"]["total_flop_ratio"])
                avail.append((lbl, np.mean(pu), _sd(pu), np.mean(c2), _sd(c2), np.mean(i4), _sd(i4), np.mean(fl)))
        x = np.arange(len(avail))
        w = 0.27
        ax.bar(x - w, [a[1] for a in avail], w, yerr=[a[2] for a in avail], capsize=2, label="Pure (single domain)", color="#3498db")
        ax.bar(x, [a[3] for a in avail], w, yerr=[a[4] for a in avail], capsize=2, label="Concat-2 (32+32)", color="#27ae60")
        ax.bar(x + w, [a[5] for a in avail], w, yerr=[a[6] for a in avail], capsize=2, label="Interleaved-4 (4×16)", color="#e67e22")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a[0]}\n({a[7]:.2f}×)" for a in avail], fontsize=7.0, rotation=24, ha="right")
        ax.set_ylabel("Test Cross-Entropy Loss (nats)")
        ax.set_title(f"{bm} (V={bmd['model_cfg']['vocab_size']})", fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, fontsize=8.8, frameon=True)
    fig.suptitle("Exp 8A (3-Seed): Pure vs. Mid-Sequence Hybrid Loss at Matched FLOPs", fontsize=12.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_boundary_curves(merged: Dict[str, Any], out_png: Path, primary_span: str) -> None:
    bms = list(merged["benchmarks"].keys())
    fig, axes = plt.subplots(1, len(bms), figsize=(6.3 * len(bms), 4.7), squeeze=False)
    curves = [
        ("full_warm", "seq_top1", "seq_top1", "#d9534f", "--", 1.7),
        ("full_warm", primary_span.replace("shared", "isolated"), "CUSUM isolated_kv", "#e74c3c", "-.", 1.9),
        ("full_warm", primary_span.replace("shared", "reset"), "CUSUM reset_kv", "#f39c12", ":", 1.9),
        ("full_warm", primary_span, "CUSUM shared_kv", "#27ae60", "-", 2.3),
        ("full_warm", "oracle_shared_kv", "oracle shared_kv", "#16a085", "-", 1.7),
        ("full_warm", "oracle_isolated_kv", "oracle isolated_kv", "#8e44ad", "--", 1.4),
        ("dense", "dense", "dense (seq)", "#7f8c8d", ":", 1.4),
        ("joint_oracle", "joint_oracle", "joint_oracle", "#2c3e50", "--", 1.4),
    ]
    for col, bm in enumerate(bms):
        ax = axes[0, col]
        bmd = merged["benchmarks"][bm]
        T = bmd["model_cfg"]["seq_len"]
        half = T // 2
        rel_x = np.arange(T) - half
        win = (rel_x >= -12) & (rel_x <= 24)
        for m, p, lbl, clr, ls, lw in curves:
            arrs = []
            for r in _runs_for(bmd, m):
                pr = _get_pol(r, p)
                if pr is not None and "pos_loss_curve" in pr["concat2"]:
                    arrs.append(np.asarray(pr["concat2"]["pos_loss_curve"]))
            if not arrs:
                continue
            mat = np.stack(arrs, axis=0)
            mu = mat.mean(axis=0)[win]
            ax.plot(rel_x[win], mu, label=lbl, color=clr, linestyle=ls, lw=lw)
            if mat.shape[0] > 1:
                sd = mat.std(axis=0, ddof=1)[win]
                ax.fill_between(rel_x[win], mu - sd, mu + sd, color=clr, alpha=0.10)
        ax.axvline(0, color="black", lw=1.2, ls="--", alpha=0.7)
        ax.axvspan(0, 24, color="#27ae60", alpha=0.04)
        ax.set_xlabel("Token Position Relative to Handoff (t − 32)")
        if col == 0:
            ax.set_ylabel("Mean Token NLL (nats)")
        ax.set_title(f"{bm}: Concat-2 Boundary Curve", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        if col == len(bms) - 1:
            ax.legend(fontsize=7.2, loc="upper right")
    fig.suptitle("Exp 8A: Shared-KV vs. Isolated-KV & Reset-KV Across Mid-Sequence Handoff", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_router_ablation(merged: Dict[str, Any], out_png: Path) -> None:
    bms = [bm for bm in merged["benchmarks"] if any(r["model"] == "full_warm" for r in merged["benchmarks"][bm]["runs"])]
    fig, axes = plt.subplots(len(bms), 2, figsize=(12.6, 4.1 * len(bms)), squeeze=False)
    for row, bm in enumerate(bms):
        bmd = merged["benchmarks"][bm]
        # Panel 0: Pareto Pure Loss vs Concat-2 Loss (Window vs CUSUM vs Seq Top-1 vs Oracle)
        ax = axes[row, 0]
        pts = [
            ("seq_top1", "seq_top1", "#d9534f", "X", 9),
            ("span_shared_W8_h0.5", "W8 h0.5", "#9b59b6", "s", 7),
            ("span_shared_W8_h1.0", "W8 h1.0", "#9b59b6", "s", 7),
            ("span_shared_W16_h0.5", "W16 h0.5", "#8e44ad", "^", 7),
            ("span_shared_W16_h1.0", "W16 h1.0", "#8e44ad", "^", 7),
            ("span_shared_W32_h0.5", "W32 h0.5", "#7f8c8d", "v", 7),
            ("cusum_shared_k0.5_T6", "CUSUM k0.5 T6", "#27ae60", "o", 8),
            ("cusum_shared_k0.5_T8", "CUSUM k0.5 T8", "#27ae60", "o", 8),
            ("cusum_shared_k0.5_T12", "CUSUM k0.5 T12", "#2ecc71", "o", 8),
            ("cusum_shared_k1.0_T8", "CUSUM k1.0 T8", "#0275d8", "D", 7),
            ("cusum_shared_k1.0_T12", "CUSUM k1.0 T12", "#0275d8", "D", 7),
            ("cusum_shared_k1.0_T16", "CUSUM k1.0 T16", "#0275d8", "D", 7),
            ("oracle_shared_kv", "oracle", "#16a085", "*", 12),
        ]
        for pn, lbl, clr, mk, ms in pts:
            _, pu = _collect_metric(bmd, "full_warm", pn, lambda z: z["pure"]["mean_loss"])
            _, c2 = _collect_metric(bmd, "full_warm", pn, lambda z: z["concat2"]["mean_loss"])
            if pu and c2:
                ax.plot(np.mean(pu), np.mean(c2), marker=mk, markersize=ms, color=clr, zorder=4)
                ax.annotate(lbl, (np.mean(pu), np.mean(c2)), xytext=(4, 2), textcoords="offset points", fontsize=6.6)
        ax.set_xlabel("Pure Single-Domain Loss (nats; lower=better)")
        ax.set_ylabel("Concat-2 Loss (nats; lower=better)")
        ax.set_title(f"{bm}: Pure vs. Hybrid Pareto (Window vs. CUSUM)", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)

        # Panel 1: Post-t4 False-Switch Rate (%) vs Switch Lag (tokens); for cross_ref (all 0% FSW), plot Concat-2 vs Lag
        ax = axes[row, 1]
        is_zero_fsw = bm == "cross_ref"
        for idx_p, (pn, lbl, clr, mk, ms) in enumerate(pts):
            if pn in ("seq_top1", "oracle_shared_kv"):
                continue
            if is_zero_fsw:
                _, yv = _collect_metric(bmd, "full_warm", pn, lambda z: z["concat2"]["mean_loss"])
            else:
                _, yv = _collect_metric(bmd, "full_warm", pn, lambda z: 100.0 * z["pure"].get("false_switch_post_t4", z["pure"]["false_switch_rate"]))
            _, lag = _collect_metric(bmd, "full_warm", pn, lambda z: z["concat2"].get("switch_lag_mean"))
            if yv and lag:
                ax.plot(np.mean(lag), np.mean(yv), marker=mk, markersize=ms, color=clr, zorder=4)
                dy = (6 if idx_p % 2 == 0 else -9) if is_zero_fsw else 2
                ax.annotate(lbl, (np.mean(lag), np.mean(yv)), xytext=(4, dy), textcoords="offset points", fontsize=6.4)
        ax.set_xlabel("Concat-2 Switch Lag (tokens; lower=faster)")
        ax.set_ylabel("Concat-2 Loss (nats; FSW=0.0% for all)" if is_zero_fsw else "Pure Post-t4 False-Switch Rate (%)")
        ax.set_title(
            f"{bm}: Concat-2 Loss vs. Switch Lag (FSW=0%)" if is_zero_fsw else f"{bm}: Stability vs. Responsiveness (Window vs. CUSUM)",
            fontsize=10.5, fontweight="bold",
        )
        ax.grid(True, alpha=0.3)

    fig.suptitle("Exp 8A: Sliding-Window vs. Huberized Causal CUSUM Router Ablation", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_cross_ref(merged: Dict[str, Any], out_png: Path, primary_span: str) -> None:
    has_xref = "cross_ref" in merged["benchmarks"]
    real_bms = [bm for bm in ("real_v2048", "overlap_hard") if bm in merged["benchmarks"]]
    n_panels = (1 if has_xref else 0) + (1 if real_bms else 0)
    if n_panels == 0:
        return
    fig, axes = plt.subplots(1, n_panels, figsize=(7.2 * n_panels, 5.0), squeeze=False)
    col = 0
    if has_xref:
        ax = axes[0, col]
        col += 1
        bmd = merged["benchmarks"]["cross_ref"]
        chance_nll = bmd.get("xref_chance_nll", 3.047)
        chance_acc = 100.0 * bmd.get("xref_chance_acc", 0.0495)
        items = [
            ("dense", "dense", "dense", "#7f8c8d"),
            ("std_moe_lb", "std_moe_lb", "std_moe_lb", "#e67e22"),
            ("full_warm", "seq_top1", "warm seq_top1\n(c2=6.07!)", "#d9534f"),
            ("full_warm", primary_span.replace("shared", "isolated"), "warm\nisolated_kv", "#e74c3c"),
            ("full_warm", primary_span, "warm\nshared_kv", "#27ae60"),
            ("full_warm", "oracle_shared_kv", "warm\noracle_sh", "#16a085"),
            ("full_cold", "oracle_shared_kv", "cold\noracle_sh", "#f39c12"),
            ("delta_eh_shU32_hb_r8", primary_span, "ΔshU32\nshared_kv", "#0275d8"),
            ("delta_eh_shU32_hb_r8", "oracle_isolated_kv", "ΔshU32\nisolated_kv", "#8e44ad"),
            ("joint_oracle", "joint_oracle", "joint\noracle", "#2c3e50"),
        ]
        avail = []
        for m, p, lbl, clr in items:
            _, nl = _collect_metric(bmd, m, p, lambda x: (x["cross_ref"] or {}).get("ref_loss"))
            _, ac = _collect_metric(bmd, m, p, lambda x: 100.0 * x["cross_ref"]["ref_top1_acc"] if x.get("cross_ref") else None)
            if nl:
                avail.append((lbl, np.mean(nl), _sd(nl), np.mean(ac), clr))
        x = np.arange(len(avail))
        bars = ax.bar(x, [a[1] for a in avail], yerr=[a[2] for a in avail], capsize=3, color=[a[4] for a in avail], alpha=0.9)
        ax.axhline(chance_nll, color="black", ls="--", lw=1.2, label=f"Uniform chance ({chance_nll:.2f} nats / {chance_acc:.1f}%)")
        for b, a in zip(bars, avail):
            ax.text(
                b.get_x() + b.get_width() / 2.0, a[1] + a[2] + 0.08,
                f"{a[3]:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold"
            )
        ax.set_xticks(x)
        ax.set_xticklabels([a[0] for a in avail], fontsize=7.4, rotation=20, ha="right")
        ax.set_ylabel("Referenced Entity-Slot NLL (nats; lower=better)")
        ax.set_title("Cross-Boundary Entity Binding (End-to-End 3-Seed, Top-1 Acc %)", fontsize=10.2, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper right")

    if real_bms:
        ax = axes[0, col]
        pols = [
            ("seq_top1", "seq_top1", "#d9534f"),
            (primary_span.replace("shared", "isolated"), "CUSUM isolated_kv", "#e74c3c"),
            (primary_span.replace("shared", "reset"), "CUSUM reset_kv", "#f39c12"),
            (primary_span, "CUSUM shared_kv", "#27ae60"),
            ("oracle_isolated_kv", "oracle isolated_kv", "#8e44ad"),
            ("oracle_shared_kv", "oracle shared_kv", "#16a085"),
        ]
        x = np.arange(len(real_bms))
        w = 0.13
        for idx, (pn, lbl, clr) in enumerate(pols):
            mus, sds = [], []
            for bm in real_bms:
                _, vs = _collect_metric(merged["benchmarks"][bm], "full_warm", pn, lambda z: (z["shared_ctx"] or {}).get("ref_loss"))
                mus.append(float(np.mean(vs)) if vs else 0.0)
                sds.append(_sd(vs) if vs else 0.0)
            ax.bar(x + (idx - (len(pols) - 1) / 2.0) * w, mus, w, yerr=sds, capsize=2, label=lbl, color=clr, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(real_bms, fontsize=9.5)
        ax.set_ylabel("Repeated Content-Token NLL in Span 2 (nats)")
        ax.set_title("Natural Cross-Boundary Repeated-Token Transfer (full_warm)", fontsize=10.2, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.2, ncol=2, loc="best")

    fig.suptitle("Exp 8A: Cross-Region Shared-KV Context Transfer", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_induction_mech(diag_path: Optional[Path], out_png: Path) -> None:
    if diag_path is None or not diag_path.exists():
        return
    d = json.loads(diag_path.read_text())
    order = ["full_warm", "delta_eh_shU32_hb_r8", "shared_emb_only", "shared_emb_ln1", "full_cold", "joint_oracle"]
    order = [k for k in order if k in d]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel 0: Mean 6-pair Cross-Region Top-1 Acc (Shared-KV vs Isolated-KV) + Same-Domain Mean Acc
    ax = axes[0]
    x = np.arange(len(order))
    w = 0.26
    same_acc = [100.0 * float(np.mean(d[k]["same_d_acc"])) for k in order]
    sh_acc = [100.0 * d[k]["xref_shared_acc"] for k in order]
    iso_acc = [100.0 * d[k]["xref_iso_acc"] for k in order]
    ax.bar(x - w, same_acc, w, label="Within-region copy acc", color="#3498db")
    ax.bar(x, sh_acc, w, label="Cross-region Shared-KV acc", color="#27ae60")
    ax.bar(x + w, iso_acc, w, label="Cross-region Isolated-KV acc", color="#e74c3c")
    ax.axhline(4.95, color="black", ls="--", lw=1.0, label="Uniform chance (4.95%)")
    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=7.6, rotation=20, ha="right")
    ax.set_ylabel("Entity-Binding Top-1 Accuracy (%)")
    ax.set_title("Within- vs. Cross-Region Induction Transfer (steps=400)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 128)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper left", ncol=2)
    for i in range(len(order)):
        ax.text(x[i], sh_acc[i] + 1.8, f"{sh_acc[i]:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e8449")

    # Panel 1: Per-pair heatmap of Shared-KV Top-1 Accuracy (%)
    ax = axes[1]
    pairs = list(d[order[0]]["per_pair"].keys())
    mat = np.array([[100.0 * d[k]["per_pair"][p]["sh_acc"] for p in pairs] for k in order])
    im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=100.0, aspect="auto")
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([p.replace("spec_", "").replace("_query", "").replace("_calc", "").replace("_impl", "") for p in pairs], fontsize=7.6, rotation=22, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=8.0)
    ax.set_title("Per-Pair Zero-Shot Shared-KV Accuracy (%)", fontsize=10.5, fontweight="bold")
    for i in range(len(order)):
        for j in range(len(pairs)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", color=("white" if v > 55 else "black"), fontsize=8.0, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Exp 8A Mechanistic Diagnostic: Parent-Lineage Alignment Unlocks Zero-Shot Shared-KV Induction", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge & Plot Exp 8A Results")
    ap.add_argument("--inputs", type=str, nargs="+", required=True)
    ap.add_argument("--diag-json", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(results_dir('exp8a_span_kv_handoff')))
    ap.add_argument("--out-prefix", type=str, default="exp8a_merged_3seed")
    ap.add_argument("--primary-span", type=str, default="cusum_shared_k0.5_T8")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = _merge_jsons([Path(p) for p in args.inputs])
    summaries = {}
    for bm, bmd in merged["benchmarks"].items():
        summaries[bm] = summarize_benchmark(bm, bmd, primary_span=args.primary_span)
    merged["summaries"] = summaries

    out_json = out_dir / f"{args.out_prefix}.json"
    out_json.write_text(json.dumps(merged, indent=2))

    p1 = out_dir / f"{args.out_prefix}_loss_breakdown.png"
    p2 = out_dir / f"{args.out_prefix}_boundary_curve.png"
    p3 = out_dir / f"{args.out_prefix}_router_ablation.png"
    p4 = out_dir / f"{args.out_prefix}_cross_ref.png"
    p5 = out_dir / f"{args.out_prefix}_induction_mech.png"
    plot_loss_breakdown(merged, p1, args.primary_span)
    plot_boundary_curves(merged, p2, args.primary_span)
    plot_router_ablation(merged, p3)
    plot_cross_ref(merged, p4, args.primary_span)
    plot_induction_mech(Path(args.diag_json) if args.diag_json else None, p5)
    print(f"\nSaved merged JSON: {out_json}\nSaved plots:\n  {p1}\n  {p2}\n  {p3}\n  {p4}")
    if args.diag_json:
        print(f"  {p5}")


if __name__ == "__main__":
    main()
