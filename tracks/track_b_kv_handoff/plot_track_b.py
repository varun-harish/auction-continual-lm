"""
Generate publication-grade figures for Track B (Mid-Sequence Causal Specialist Switching
with Locked-Threshold HMM/CUSUM Routing and Layer-0 Head-Gated Shared-KV Handoff).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.paths import results_dir


OUT_DIR = results_dir('track_b_kv_handoff')

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
})

PALETTE = {
    "dense": "#7f7f7f",
    "joint_oracle": "#2ca02c",
    "seq_top1": "#d62728",
    "seq_top2_gap_m2.5": "#ff7f0e",
    "old_excess_W8_h0.5_sh": "#8c564b",
    "old_excess_cusum_T8_sh": "#c49c94",
    "locked_cusum_l0hg": "#9467bd",
    "locked_hmm_shared": "#1f77b4",
    "locked_hmm_isolated": "#7fa8d1",
    "locked_hmm_l0hg": "#0b4f8a",
    "oracle_shared": "#17becf",
    "oracle_isolated": "#aec7e8",
    "oracle_l0hg": "#008080",
}


def fig1_router_pareto(locked: Dict, summary: Optional[Dict]) -> None:
    ct = locked["calib_traces"]
    hmm_r = ct["hmm_rows"]
    cu_r = ct["cusum_rows"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Calibration Pareto (warm FSW vs unpred_sw1 lag, colored by family)
    ax = axes[0]
    ax.axvspan(0, 5.0, color="#2ca02c", alpha=0.09, label="<5% FSW target zone")
    ax.axvline(3.0, color="#2ca02c", ls="--", lw=1.0, alpha=0.7, label="Calib lock cap (3%)")
    hx = [r["warm_fsw"] * 100 for r in hmm_r]
    hy = [r["switch_lag_mean"] for r in hmm_r]
    ax.plot(hx, hy, "-o", color="#0b4f8a", lw=2, ms=6, label="Raw-LLR HMM (Bayesian)")
    for k_val, col in [(0.5, "#c5b0d5"), (1.0, "#9467bd"), (1.5, "#5e3c99")]:
        sub = [r for r in cu_r if r["kappa"] == k_val]
        ax.plot([r["warm_fsw"] * 100 for r in sub], [r["switch_lag_mean"] for r in sub],
                "--s", color=col, lw=1.4, ms=4.5, label=f"Raw-LLR CUSUM (k={k_val})")
    # Mark locked HMM and CUSUM
    l_h = next(r for r in hmm_r if r["p_switch"] == locked["hmm"]["p_switch"])
    l_c = next(r for r in cu_r if r["kappa"] == locked["cusum"]["kappa"] and r["threshold"] == locked["cusum"]["threshold"])
    ax.scatter([l_h["warm_fsw"] * 100], [l_h["switch_lag_mean"]], s=170, marker="*", color="#ffdd00", edgecolor="#0b4f8a", lw=1.2, zorder=6, label="Locked HMM")
    ax.scatter([l_c["warm_fsw"] * 100], [l_c["switch_lag_mean"]], s=150, marker="*", color="#ffdd00", edgecolor="#5e3c99", lw=1.2, zorder=6, label="Locked CUSUM")
    ax.set_xlabel("Pure-Stream Warm False-Switch Rate (%) [calib split]")
    ax.set_ylabel("Mean Switch Detection Lag (tokens)")
    ax.set_title("A. Calib-Split Stability vs. Lag Pareto (T=128)")
    ax.set_xlim(-0.5, 48)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: Held-out Test False-Switch Rate (Before vs After Fix)
    ax = axes[1]
    real_sum = summary.get("real_sum") if summary else None
    if real_sum and "real_v2048_T128" in real_sum and "full_warm" in real_sum["real_v2048_T128"]["models"]:
        pols = real_sum["real_v2048_T128"]["models"]["full_warm"]["policies"]
        items = [
            ("Old Excess\nW8 h=0.5", "old_excess_W8_h0.5_sh"),
            ("Old Excess\nCUSUM T=8", "old_excess_cusum_T8_sh"),
            ("Locked Raw\nCUSUM+G", "locked_cusum_l0hg"),
            ("Locked Raw\nHMM+G", "locked_hmm_l0hg"),
        ]
        items = [(lbl, k) for lbl, k in items if k in pols]
        xs = np.arange(len(items))
        warm_m = [pols[k]["pure_warm_fsw"]["mean"] * 100 for _, k in items]
        warm_ci = [pols[k]["pure_warm_fsw"]["ci95"] * 100 for _, k in items]
        cold_m = [pols[k]["pure_cold_p8_fsw"]["mean"] * 100 for _, k in items]
        cold_ci = [pols[k]["pure_cold_p8_fsw"]["ci95"] * 100 for _, k in items]
        w = 0.36
        b1 = ax.bar(xs - w/2, warm_m, w, yerr=warm_ci, capsize=3, color="#0b4f8a", label="Warm-stream FSW (any t>=1)")
        b2 = ax.bar(xs + w/2, cold_m, w, yerr=cold_ci, capsize=3, color="#ff9896", edgecolor="#d62728", lw=0.7, label="Cold-start post-t8 switches")
        ax.axhline(5.0, color="#2ca02c", ls="--", lw=1.2, label="5% target")
        for r in b1:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width()/2, h + 2.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
        ax.set_xticks(xs); ax.set_xticklabels([lbl for lbl, _ in items], fontsize=8.5)
        ax.set_ylabel("Pure-Stream Switch Rate (%)")
        ax.set_title("B. Held-Out real_v2048_T128 False Switches (5 seeds)")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(OUT_DIR / "fig1_router_pareto_fix.png")
    plt.close(fig)


def fig2_kv_mechanism_and_gate() -> None:
    d2_p = OUT_DIR / "diag2_results.json"
    d3_p = OUT_DIR / "diag3_selective_kv.json"
    if not (d2_p.exists() and d3_p.exists()):
        return
    d2 = json.loads(d2_p.read_text())
    d3 = json.loads(d3_p.read_text())

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel A: Layer-by-layer max_cross - max_self logit gap
    ax = axes[0]
    layers = [0, 1, 2]
    xs = np.arange(len(layers))
    w = 0.20
    real_g = [np.mean(l["logit_gap_all_s2"]) for l in d2["kv_audit"]["stats"]["real_v2048"]["layers"]]
    ovlp_g = [np.mean(l["logit_gap_all_s2"]) for l in d2["kv_audit"]["stats"]["overlap_hard"]["layers"]]
    xr_ref = [np.mean(l["logit_gap_ref"]) for l in d2["kv_audit"]["stats"]["cross_ref_400"]["layers"]]
    xr_nr = [np.mean(l["logit_gap_nonref"]) for l in d2["kv_audit"]["stats"]["cross_ref_400"]["layers"]]
    ax.bar(xs - 1.5*w, xr_ref, w, color="#008080", label="Cross-Ref target tokens")
    ax.bar(xs - 0.5*w, xr_nr, w, color="#98df8a", label="Cross-Ref non-ref tokens")
    ax.bar(xs + 0.5*w, real_g, w, color="#ff7f0e", label="real_v2048 unrelated switch")
    ax.bar(xs + 1.5*w, ovlp_g, w, color="#d62728", label="overlap_hard unrelated switch")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axhline(0.5, color="#0b4f8a", ls="--", lw=1.0, label="Gate margin m=0.5")
    ax.set_xticks(xs); ax.set_xticklabels([f"Layer {i}" for i in layers])
    ax.set_ylabel("Mean Attention Logit Gap (max cross − max self)")
    ax.set_title("A. Cross-Region Retrieval Is Localized in Layer 0")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Pollution vs Cross-Ref Acc Pareto across zero-retraining gates
    ax = axes[1]
    iso_real = d3["isolated"]["real_v2048"]["loss"]
    families = [
        ("Shared (all layers)", ["shared"], "o", "#d62728"),
        ("Isolated", ["isolated"], "X", "#7f7f7f"),
        ("Share L0 only", ["shareL0_only"], "D", "#17becf"),
        ("Key-Gate (L0)", ["key_gate_m0.0_L0", "key_gate_m0.3_L0", "key_gate_m0.5_L0", "key_gate_m0.8_L0"], "^", "#9467bd"),
        ("Head-Gate (L0)", ["head_gate_m0.5_L0", "head_gate_m0.8_L0"], "*", "#0b4f8a"),
        ("Soft Head-Gate (all)", ["head_gate_m0.5_s4"], "s", "#2ca02c"),
    ]
    for lbl, keys, mk, col in families:
        xs_p = [(d3[k]["real_v2048"]["loss"] - iso_real) * 1000 for k in keys if k in d3]
        ys_p = [d3[k]["cross_ref_400"]["ref_acc"] * 100 for k in keys if k in d3]
        if not xs_p:
            continue
        sz = 150 if mk == "*" else 75
        ax.scatter(xs_p, ys_p, s=sz, marker=mk, color=col, edgecolor="black", lw=0.5, label=lbl, zorder=5)
        if len(xs_p) > 1:
            ax.plot(xs_p, ys_p, color=col, lw=1.2, alpha=0.7)
    ax.annotate("m=0.5\n(96% poll. cut,\n92% acc kept)", xy=((d3["head_gate_m0.5_L0"]["real_v2048"]["loss"] - iso_real)*1000, d3["head_gate_m0.5_L0"]["cross_ref_400"]["ref_acc"]*100),
                xytext=(12, 26), arrowprops=dict(arrowstyle="->", color="#0b4f8a"), fontsize=8, color="#0b4f8a", fontweight="bold")
    ax.set_xlabel("Unrelated-Switch Pollution vs. Isolated KV (milli-nats, real_v2048)")
    ax.set_ylabel("Cross-Ref Entity Top-1 Accuracy (%)")
    ax.set_title("B. Selective KV Gating Eliminates Pollution")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    fig.savefig(OUT_DIR / "fig2_kv_mechanism_and_gate.png")
    plt.close(fig)


def fig3_main_5seed(summary: Dict) -> None:
    bms = [bm for bm in ("real_v2048_T128", "overlap_hard") if bm in summary]
    if not bms:
        return
    fig, axes = plt.subplots(1, len(bms), figsize=(6.2 * len(bms), 4.7))
    if len(bms) == 1:
        axes = [axes]
    pol_order = [
        ("dense", "dense", "Dense"),
        ("joint_oracle", "joint_oracle", "Joint\nOracle"),
        ("full_warm", "seq_top1", "Seq\nTop-1"),
        ("full_warm", "seq_top2_gap_m2.5", "Seq Top-2\n(~1.4x)"),
        ("full_warm", "old_excess_cusum_T8_sh", "Old Exc.\nCUSUM"),
        ("full_warm", "locked_cusum_l0hg", "Locked\nCUSUM+G"),
        ("full_warm", "locked_hmm_l0hg", "Locked\nHMM+G"),
        ("full_warm", "oracle_l0hg", "Oracle\nL0-HG"),
    ]
    for ax, bm in zip(axes, bms):
        models = summary[bm]["models"]
        labels, p_m, p_ci, sw_m, sw_ci, mq_m, mq_ci = [], [], [], [], [], [], []
        for m, pn, lbl in pol_order:
            if m in models and pn in models[m]["policies"]:
                p = models[m]["policies"][pn]
                labels.append(lbl)
                p_m.append(p["pure_warm_loss"]["mean"]); p_ci.append(p["pure_warm_loss"]["ci95"])
                sw_m.append(p["sw1_loss"]["mean"]); sw_ci.append(p["sw1_loss"]["ci95"])
                mq_m.append(p["mq_loss"]["mean"]); mq_ci.append(p["mq_loss"]["ci95"])
        xs = np.arange(len(labels)); w = 0.26
        ax.bar(xs - w, p_m, w, yerr=p_ci, capsize=2, color="#2ca02c", alpha=0.85, label="Pure (warm)")
        ax.bar(xs, sw_m, w, yerr=sw_ci, capsize=2, color="#0b4f8a", alpha=0.90, label="Unpred. 1-Switch")
        ax.bar(xs + w, mq_m, w, yerr=mq_ci, capsize=2, color="#ff7f0e", alpha=0.88, label="Multi-Switch 4-Way")
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7.6)
        ax.set_ylabel("Cross-Entropy Loss (nats)")
        title_s = "real_v2048_T128 (L=4, d=128, 5 seeds)" if bm == "real_v2048_T128" else "overlap_hard (T=64, zero-shot lock, 5 seeds)"
        ax.set_title(title_s)
        ax.set_ylim(0, 7.9 if bm == "real_v2048_T128" else 3.75)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(OUT_DIR / "fig3_main_5seed_scaled.png")
    plt.close(fig)


def fig4_xref_and_doccode(xref_sum: Optional[Dict], real_sum: Optional[Dict]) -> None:
    has_xr = bool(xref_sum and "full_warm" in xref_sum["models"])
    has_dc = bool(
        real_sum and "real_v2048_T128" in real_sum
        and "full_warm" in real_sum["real_v2048_T128"]["models"]
        and any("doc_code" in p for p in real_sum["real_v2048_T128"]["models"]["full_warm"]["policies"].values())
    )
    if not (has_xr or has_dc):
        return
    n_p = int(has_xr) + int(has_dc)
    fig, axes = plt.subplots(1, n_p, figsize=(6.4 * n_p, 4.7))
    if n_p == 1:
        axes = [axes]
    idx = 0
    if has_xr:
        ax = axes[idx]; idx += 1
        pols = xref_sum["models"]["full_warm"]["policies"]
        jo = xref_sum["models"].get("joint_oracle", {}).get("policies", {}).get("dense")
        items = [
            ("Seq\nTop-1", "seq_top1", "#d62728"),
            ("CUSUM\nIsolated", "locked_cusum_isolated", "#c5b0d5"),
            ("CUSUM\nL0-HG", "locked_cusum_l0hg", "#7b41a1"),
            ("HMM\nIsolated", "locked_hmm_isolated", "#aec7e8"),
            ("HMM\nShared", "locked_hmm_shared", "#1f77b4"),
            ("HMM\nL0-HG", "locked_hmm_l0hg", "#0b4f8a"),
            ("Oracle\nIsolated", "oracle_isolated", "#c7c7c7"),
            ("Oracle\nShareL0", "oracle_shareL0", "#17becf"),
            ("Oracle\nL0-HG", "oracle_l0hg", "#008080"),
        ]
        items = [it for it in items if it[1] in pols]
        xs = np.arange(len(items))
        xr_m = [pols[k]["xr_ref_loss"]["mean"] for _, k, _ in items]
        xr_ci = [pols[k]["xr_ref_loss"]["ci95"] for _, k, _ in items]
        accs = [pols[k]["xr_ref_acc"]["mean"] * 100 for _, k, _ in items]
        bars = ax.bar(xs, xr_m, 0.68, yerr=xr_ci, capsize=2.5, color=[c for _, _, c in items], edgecolor="black", lw=0.5)
        for b_i, ac, ci in zip(bars, accs, xr_ci):
            ax.text(b_i.get_x() + b_i.get_width()/2, b_i.get_height() + ci + 0.08, f"{ac:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.axhline(3.047, color="#d62728", ls=":", lw=1.1, label="Uniform chance (3.05, 5%)")
        if jo:
            ax.axhline(jo["xr_ref_loss"]["mean"], color="#2ca02c", ls="--", lw=1.1, label=f"Joint oracle ({jo['xr_ref_loss']['mean']:.2f}, {jo['xr_ref_acc']['mean']*100:.0f}%)")
        ax.set_xticks(xs); ax.set_xticklabels([l for l, _, _ in items], fontsize=7.3)
        ax.set_ylabel("Cross-Ref Entity Target NLL (nats, lower better)")
        ax.set_title("A. cross_ref (st=400, 5 seeds; labels = Top-1 acc)")
        ax.set_ylim(0, 7.5)
        ax.legend(fontsize=7.3, loc="upper right", ncol=2)
        ax.grid(axis="y", alpha=0.25)

    if has_dc:
        ax = axes[idx]
        pols = real_sum["real_v2048_T128"]["models"]["full_warm"]["policies"]
        dk = "py_docstring_to_code"
        items = [
            ("Old Exc.\nW8+Sh", "old_excess_W8_h0.5_sh"),
            ("Locked\nCUSUM+G", "locked_cusum_l0hg"),
            ("HMM\nIsolated", "locked_hmm_isolated"),
            ("HMM\nL0-HG", "locked_hmm_l0hg"),
            ("Oracle\nIsolated", "oracle_isolated"),
            ("Oracle\nL0-HG", "oracle_l0hg"),
        ]
        items = [(l, k) for l, k in items if k in pols and "doc_code" in pols[k] and dk in pols[k]["doc_code"]]
        xs = np.arange(len(items)); w = 0.36
        mm = [pols[k]["doc_code"][dk]["matched_ref_loss"]["mean"] for _, k in items]
        mc = [pols[k]["doc_code"][dk]["matched_ref_loss"]["ci95"] for _, k in items]
        xm = [pols[k]["doc_code"][dk]["mismatched_ref_loss"]["mean"] for _, k in items]
        xc = [pols[k]["doc_code"][dk]["mismatched_ref_loss"]["ci95"] for _, k in items]
        ax.bar(xs - w/2, mm, w, yerr=mc, capsize=2.5, color="#0b4f8a", label="Matched Docstring")
        ax.bar(xs + w/2, xm, w, yerr=xc, capsize=2.5, color="#cccccc", edgecolor="#555555", lw=0.7, label="Mismatched Counterfactual")
        ax.set_xticks(xs); ax.set_xticklabels([l for l, _ in items], fontsize=7.8)
        ax.set_ylabel("Shared Real-Identifier NLL (nats)")
        ax.set_title("B. Held-Out Python Docstring→Code (69 pairs, 5 seeds)")
        lo = min(min(mm) - max(mc), min(xm) - max(xc)) - 0.08
        hi = max(max(mm) + max(mc), max(xm) + max(xc)) + 0.08
        ax.set_ylim(lo, hi)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    fig.savefig(OUT_DIR / "fig4_xref_and_doccode.png")
    plt.close(fig)


def fig5_boundary_curves(full_data: Dict) -> None:
    if "real_v2048_T128" not in full_data["benchmarks"]:
        return
    runs = [r for r in full_data["benchmarks"]["real_v2048_T128"]["runs"] if r["model"] == "full_warm"]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    show = [
        ("seq_top1", "Seq Top-1", "#d62728", "--"),
        ("old_excess_W8_h0.5_sh", "Old Excess W8 h=0.5 (Shared)", "#8c564b", ":"),
        ("locked_hmm_shared", "Locked HMM (Shared)", "#1f77b4", "-"),
        ("locked_hmm_l0hg", "Locked HMM + L0-HeadGate", "#0b4f8a", "-"),
        ("oracle_l0hg", "Oracle + L0-HeadGate", "#008080", "-."),
    ]
    for pn, lbl, col, ls in show:
        curves = []
        offs = None
        for r in runs:
            p = next((x for x in r["policies"] if x["policy"] == pn), None)
            if p and "boundary_curve" in p["unpred_sw1"]:
                offs = np.array(p["unpred_sw1"]["boundary_offsets"])
                curves.append(np.array([np.nan if v is None else v for v in p["unpred_sw1"]["boundary_curve"]]))
        if not curves or offs is None:
            continue
        arr = np.stack(curves, axis=0)
        mu = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mu)
        lw = 2.4 if pn == "locked_hmm_l0hg" else 1.7
        ax.plot(offs, mu, ls=ls, color=col, lw=lw, label=lbl)
        if arr.shape[0] > 1:
            ax.fill_between(offs, mu - sd, mu + sd, color=col, alpha=0.10)
    ax.axvline(0, color="black", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Tokens Relative to Unpredictable Switch Point (t − s)")
    ax.set_ylabel("Mean Cross-Entropy Loss (nats)")
    ax.set_title("Boundary-Aligned Loss Recovery on real_v2048_T128 (L=4, d=128, 5 seeds)")
    ax.legend(fontsize=8.2)
    ax.grid(alpha=0.25)
    fig.savefig(OUT_DIR / "fig5_boundary_curves.png")
    plt.close(fig)


def main() -> None:
    global OUT_DIR
    ap = argparse.ArgumentParser(description="Generate publication figures for Track B.")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()
    OUT_DIR = Path(args.out_dir)

    locked = json.loads((OUT_DIR / "locked_config.json").read_text())
    real_p = OUT_DIR / "track_b_realT128_5seed.json"
    real_sp = OUT_DIR / "track_b_realT128_5seed_summary.json"
    ovlp_sp = OUT_DIR / "track_b_ovlp_5seed_summary.json"
    xref_sp = OUT_DIR / "track_b_xref400_5seed_summary.json"

    real_data = json.loads(real_p.read_text()) if real_p.exists() else {"benchmarks": {}}
    real_sum = json.loads(real_sp.read_text()) if real_sp.exists() else {}
    ovlp_sum = json.loads(ovlp_sp.read_text()) if ovlp_sp.exists() else {}
    xref_sum = json.loads(xref_sp.read_text()) if xref_sp.exists() else None
    merged_sum = {**real_sum, **ovlp_sum}

    fig1_router_pareto(locked, {"real_sum": real_sum})
    fig2_kv_mechanism_and_gate()
    if merged_sum:
        fig3_main_5seed(merged_sum)
    fig4_xref_and_doccode(xref_sum, real_sum)
    fig5_boundary_curves(real_data)
    print("Generated all 5 Track B plots in:", OUT_DIR)


if __name__ == "__main__":
    main()
