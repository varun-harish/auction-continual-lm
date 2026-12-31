"""
Merge Experiment 7 seed-0 diagnostics and seed-1/2 runs into unified 3-seed JSONs,
print full statistical summaries (including paired t-tests on early @20/@40/@60 transfer
AND final All-4 loss), print analytical (R, V) scaling table, and generate
publication-grade plots.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel

from core.paths import results_dir
from experiments.exp7_transfer_compression.run_exp7 import (
    EARLY_OFFSETS,
    _extract_dom_curve,
    _palette_for,
    plot_parent_heatmap,
    summarize_results,
)


def _merge_runs(files: List[Path], benchmark: str, keep_methods: List[str], seeds: List[int]) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    dom_names: List[str] = []
    model_cfg: Dict[str, Any] = {}
    for fp in files:
        if not fp.exists():
            continue
        d = json.loads(fp.read_text())
        if benchmark not in d.get("scenarios", {}):
            continue
        sc_d = d["scenarios"][benchmark]
        dom_names = list(sc_d["domain_names"])
        model_cfg = dict(sc_d["model_cfg"])
        for r in sc_d["results"]:
            key = (r["method"], int(r["seed"]))
            if r["method"] in keep_methods and int(r["seed"]) in seeds:
                by_key[key] = r
    ordered = []
    for m in keep_methods:
        for s in seeds:
            if (m, s) in by_key:
                ordered.append(by_key[(m, s)])
    return ordered, dom_names, model_cfg


def _early_paired_tests(results: List[Dict[str, Any]], ref: str, offset: int = 20) -> Dict[str, Any]:
    methods = list(dict.fromkeys(r["method"] for r in results))
    by_m = {m: sorted([r for r in results if r["method"] == m], key=lambda x: x["seed"]) for m in methods}
    if ref not in by_m or len(by_m[ref]) < 2:
        return {}
    def run_early(r: Dict[str, Any]) -> float:
        vals = [v for v in (_extract_dom_curve(r, d, offset, "child_loss") for d in (1, 2, 3)) if v is not None]
        return float(np.mean(vals)) if vals else float("nan")
    ref_v = np.array([run_early(r) for r in by_m[ref]])
    out: Dict[str, Any] = {}
    sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0
    print(f"\nPaired t-tests on Early-Stage @{offset} Child Loss (method - {ref}):")
    for m in methods:
        if m == ref or len(by_m[m]) != len(by_m[ref]):
            continue
        mv = np.array([run_early(r) for r in by_m[m]])
        diff = mv - ref_v
        t_s, p_v = (0.0, 1.0) if np.allclose(diff, 0.0) else ttest_rel(mv, ref_v)
        out[m] = {"diff_mean": float(diff.mean()), "diff_std": sd(diff), "t_stat": float(t_s), "p_val": float(p_v)}
        print(f"  {m:<26} - {ref:<10}: delta={diff.mean():+.4f}±{sd(diff):.4f} (t={t_s:+.2f}, p={p_v:.4f})")
    return out


def _plot_merged_transfer_curves(merged: Dict[str, Any], out_png: Path) -> None:
    bms = list(merged["scenarios"].keys())
    fig, axes = plt.subplots(len(bms), 3, figsize=(16.0, 4.7 * len(bms)), squeeze=False)
    nice_lbl = {
        "full_cold": "full_cold (random init)",
        "exp4_clone_r0": "exp4_clone_r0 (Exp 4 main)",
        "full_rand_parent": "full_rand_parent (control)",
        "full_warm": "full_warm (best loss)",
        "full_warm_bid": "full_warm_bid (best bid)",
        "delta_eh_shU32_hb_r8": "delta_shU32_hb_r8 (~45% cold)",
        "delta_eh_shU16_hb_r8": "delta_shU16_hb_r8 (~38% cold)",
        "delta_eh_shU16_hb_r16": "delta_shU16_hb_r16 (~49% cold)",
        "delta_freq_K256_hb_r16": "delta_freq_K256_hb_r16 (sparse)",
        "delta_freq_K64_hb_r8": "delta_freq_K64_hb_r8 (sparse)",
    }
    for row, bm in enumerate(bms):
        sc_d = merged["scenarios"][bm]
        results = sc_d["results"]
        dom_names = sc_d["domain_names"]
        methods = list(dict.fromkeys(r["method"] for r in results))
        for col, d in enumerate((1, 2, 3)):
            ax = axes[row, col]
            for m in methods:
                runs = [r for r in results if r["method"] == m]
                color, ls = _palette_for(m)
                xs, ym, ys = [], [], []
                for off in EARLY_OFFSETS:
                    vals = [v for v in (_extract_dom_curve(r, d, off, "child_loss") for r in runs) if v is not None]
                    if vals:
                        xs.append(off)
                        ym.append(float(np.mean(vals)))
                        ys.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                if xs:
                    xa, ya, sa = np.asarray(xs), np.asarray(ym), np.asarray(ys)
                    ax.plot(xa, ya, label=nice_lbl.get(m, m), color=color, linestyle=ls, marker="o", markersize=3.3, lw=2.0)
                    if len(runs) > 1:
                        ax.fill_between(xa, ya - sa, ya + sa, color=color, alpha=0.12)
            ax.set_title(f"{bm} — d{d}: {dom_names[d]}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Steps after spawn")
            if col == 0:
                ax.set_ylabel("Test Loss (nats)")
            ax.grid(True, alpha=0.3)
            if col == 2:
                ax.legend(fontsize=7.4, loc="upper right")
    fig.suptitle("Experiment 7: Positive Forward Transfer Learning Curves (3 seeds, 0.00e+00 drift, 0% replay)", fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _plot_merged_pareto(merged: Dict[str, Any], s0_extras: Dict[str, List[Dict[str, Any]]], out_png: Path) -> None:
    bms = list(merged["scenarios"].keys())
    fig, axes = plt.subplots(len(bms), 2, figsize=(14.0, 5.2 * len(bms)), squeeze=False)
    for row, bm in enumerate(bms):
        sc_d = merged["scenarios"][bm]
        summ = sc_d["summary"]
        methods = [m for m in summ if m not in ("paired_tests", "early_paired_tests_vs_cold")]
        ref_p = summ["full_cold"]["total_stored_fp32_equiv_mean"] if "full_cold" in summ else 1.0

        # Col 0: Accuracy vs Stored Params (% of full_cold), with 3-seed stars + seed-0 ablations faded
        ax = axes[row, 0]
        # Normalize n=1 seed-0 ablations against R=4 full_cold (same region count as those runs)
        ref_r4 = summ["full_cold"]["base_r0_params"] + 3.0 * (
            (summ["full_cold"]["total_stored_fp32_equiv_mean"] - summ["full_cold"]["base_r0_params"])
            / max(1.0, summ["full_cold"]["n_regions_mean"] - 1.0)
        )
        ex_labels = {
            "delta_eh_full_r16": (-36, -12, "eh_full_r16 (n=1)"),
            "delta_eh_lr16_hb_r16": (6, -11, "lr16_hb_r16 (n=1)"),
            "delta_eh_shU24_hb_r16": (6, 2, "shU24_hb_r16 (n=1)"),
            "delta_hyb_freq_lr8_K128_hb_r16": (6, 13, "hyb_lr8_K128 (n=1)"),
            "delta_eh_lr8_hb_r8": (-10, 6, "lr8_hb_r8 (n=1)"),
            "delta_eh_lr16_r16": (5, -2, "lr16_r16 (n=1)"),
            "delta_salgrad_K512_r16": (5, -2, "salgrad_K512 (n=1)"),
            "delta_freq_K256_r16": (-12, -10, "freq/sal_K256 (n=1)"),
            "delta_eh_shU8_hb_r8": (5, 2, "shU8_hb_r8 (n=1)"),
            "delta_eh_shU16_hb_r16": (5, 4, "shU16_hb_r16 (n=1)"),
        }
        seen_ex = set()
        for ex in s0_extras.get(bm, []):
            em = ex["method"]
            if em in methods or em in seen_ex:
                continue
            seen_ex.add(em)
            xp = 100.0 * ex["params"]["total_stored_fp32_equiv"] / ref_r4
            yp = ex["final_mean_loss"]
            ax.scatter([xp], [yp], marker="x", s=40, color="#95a5a6", alpha=0.85, zorder=2)
            if em in ex_labels:
                dx, dy, short_t = ex_labels[em]
                ax.annotate(short_t, (xp, yp), xytext=(dx, dy), textcoords="offset points", fontsize=6.4, color="#6c757d", alpha=0.95)

        offsets = {
            "full_cold": (-58, 7),
            "exp4_clone_r0": (-72, 5 if bm == "overlap_hard" else -1),
            "full_rand_parent": (-85, -3 if bm == "overlap_hard" else 8),
            "full_warm": (-62, -12),
            "full_warm_bid": (-78, -14),
            "delta_eh_shU32_hb_r8": (6, -12),
            "delta_eh_shU16_hb_r8": (-18, -19),
            "delta_freq_K256_hb_r16": (6, 4),
            "delta_freq_K64_hb_r8": (6, 4),
        }
        for m in methods:
            s = summ[m]
            color, _ = _palette_for(m)
            xp = 100.0 * s["total_stored_fp32_equiv_mean"] / ref_p
            yp = s["all4_mean"]
            ye = s["all4_std"]
            marker = "s" if (m.startswith("full_") or m == "exp4_clone_r0") else "o"
            ax.errorbar(xp, yp, yerr=ye, fmt=marker, color=color, markersize=8.5, capsize=3.5, elinewidth=1.5, zorder=4)
            dx, dy = offsets.get(m, (5, 2))
            ax.annotate(m, (xp, yp), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, fontweight="bold", color=color)

        if "full_warm" in summ:
            ax.axhline(summ["full_warm"]["all4_mean"], color="#0275d8", ls=":", lw=1.2, alpha=0.65, label="full_warm (100% params)")
        if "full_cold" in summ:
            ax.axhline(summ["full_cold"]["all4_mean"], color="#7f8c8d", ls="--", lw=1.0, alpha=0.55, label="full_cold (100% params)")
        ax.axvline(50.0, color="#27ae60", ls="--", lw=1.0, alpha=0.5, label="50% cold params")
        ax.axvline(40.0, color="#16a085", ls=":", lw=1.0, alpha=0.5, label="40% cold params")
        ax.set_xlabel("Stored Params (% of full_cold, fp32-equiv incl. int32 indices)")
        ax.set_ylabel("Final All-4 Test Loss (nats)")
        ax.set_title(f"{bm}: Accuracy vs Stored Params (3-seed + n=1 ablations)", fontsize=11, fontweight="bold")
        ax.set_xlim(32, 108)
        ylo, yhi = ax.get_ylim()
        pad = 0.08 * (yhi - ylo)
        ax.set_ylim(ylo - pad, yhi + 0.05 * (yhi - ylo))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3, loc="upper right")

        # Col 1: Parameter Growth Projection R=1..20 (multiples of single-region R0)
        ax = axes[row, 1]
        rs = np.arange(1, 21)
        for m in methods:
            if m in ("exp4_clone_r0", "full_rand_parent", "full_warm", "full_warm_bid"):
                continue
            s = summ[m]
            base = s["base_r0_params"]
            avg_child = (s["total_stored_fp32_equiv_mean"] - base) / max(1.0, s["n_regions_mean"] - 1.0)
            mults = (base + (rs - 1) * avg_child) / base
            color, ls = _palette_for(m)
            ax.plot(rs, mults, color=color, linestyle=ls, lw=2.2, label=f"{m} (R4={mults[3]:.2f}×, R20={mults[-1]:.1f}×)")
        ax.set_xlabel("Number of Regions (R)")
        ax.set_ylabel("Total Stored Params / Single Region (×R0)")
        ax.set_title(f"{bm}: Sub-Linear Parameter Scaling (R=1..20)", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8, loc="upper left")

    fig.suptitle("Experiment 7: Accuracy-vs-Memory Pareto Frontier & R=20 Scaling (0.00e+00 drift, equal FLOPs)", fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _print_vocab_scaling_table() -> None:
    print("\n" + "=" * 105)
    print("ANALYTICAL VOCABULARY & REGION SCALING TABLE (d=64, L=3, d_ff=256)")
    print(f"{'V':>6} | {'R0 Base':>10} | {'Full R4':>10} | {'shU32 R4 (%Full)':>18} | {'Full R20':>11} | {'shU32 R20 (%Full)':>20} | {'shU16 R20 (%Full)':>18}")
    print("-" * 105)
    d, L, d_ff, T = 64, 3, 256, 64
    attn = L * (4 * d * d)
    pos = T * d
    ffn = L * (2 * d * d_ff + d_ff + d)
    ln = (2 * L + 1) * 2 * d
    lora8 = L * (2 * 8 * (d + d_ff) + d_ff + d)
    for V in (512, 2048, 8192, 32000):
        eh = 2 * V * d
        r0 = eh + ffn + ln + attn + pos
        c_full = eh + ffn + ln
        c_shu32 = V * 32 + 2 * 32 * d + V + lora8 + ln
        c_shu16 = V * 16 + 2 * 16 * d + V + lora8 + ln
        f4, f20 = r0 + 3 * c_full, r0 + 19 * c_full
        s32_4, s32_20 = r0 + 3 * c_shu32, r0 + 19 * c_shu32
        s16_20 = r0 + 19 * c_shu16
        print(
            f"{V:>6} | {r0:>10,} | {f4:>10,} | {s32_4:>10,} ({s32_4/f4*100:4.1f}%) | "
            f"{f20:>11,} | {s32_20:>11,} ({s32_20/f20*100:4.1f}%) | {s16_20:>10,} ({s16_20/f20*100:4.1f}%)"
        )
    print("=" * 105)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=str(results_dir('exp7_transfer_compression')))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    real_files = [
        out_dir / "diag_pA_s0.json",
        out_dir / "diag_pB_v2_s0.json",
        out_dir / "diag_pB_shU_real_s0.json",
        out_dir / "main_real_s12.json",
    ]
    oh_files = [
        out_dir / "diag_pA_s0.json",
        out_dir / "diag_oh_shU32_s0.json",
        out_dir / "diag_pB_shU_oh_s0.json",
        out_dir / "main_oh_s12.json",
    ]

    real_keep = [
        "full_cold", "exp4_clone_r0", "full_rand_parent", "full_warm",
        "delta_eh_shU32_hb_r8", "delta_eh_shU16_hb_r8", "delta_freq_K256_hb_r16",
    ]
    oh_keep = [
        "full_cold", "exp4_clone_r0", "full_rand_parent", "full_warm", "full_warm_bid",
        "delta_eh_shU32_hb_r8", "delta_freq_K64_hb_r8",
    ]
    seeds = [0, 1, 2]

    merged: Dict[str, Any] = {"scenarios": {}}
    for bm, files, keep in [("real_v2048", real_files, real_keep), ("overlap_hard", oh_files, oh_keep)]:
        res, doms, mcfg = _merge_runs(files, bm, keep, seeds)
        if not res:
            continue
        summ = summarize_results(res, doms, bm)
        early_t = {
            "step_20": _early_paired_tests(res, "full_cold", 20),
            "step_40": _early_paired_tests(res, "full_cold", 40),
            "step_60": _early_paired_tests(res, "full_cold", 60),
        }
        summ["early_paired_tests_vs_cold"] = early_t
        merged["scenarios"][bm] = {
            "domain_names": doms,
            "model_cfg": mcfg,
            "summary": summ,
            "results": res,
        }

    # Collect seed-0 ablations for Pareto scatter overlay
    s0_extras: Dict[str, List[Dict[str, Any]]] = {"real_v2048": [], "overlap_hard": []}
    for fp, bm in [
        (out_dir / "diag_pB_real_s0.json", "real_v2048"),
        (out_dir / "diag_pB_v2_s0.json", "real_v2048"),
        (out_dir / "diag_pB_shU_real_s0.json", "real_v2048"),
        (out_dir / "diag_pB_shU_oh_s0.json", "overlap_hard"),
    ]:
        if fp.exists():
            d = json.loads(fp.read_text())
            if bm in d.get("scenarios", {}):
                s0_extras[bm].extend(d["scenarios"][bm]["results"])

    out_json = out_dir / "exp7_3seed_merged.json"
    out_json.write_text(json.dumps(merged, indent=2))
    _print_vocab_scaling_table()

    p_curves = out_dir / "exp7_3seed_transfer_curves.png"
    p_pareto = out_dir / "exp7_3seed_pareto.png"
    p_parent = out_dir / "exp7_3seed_parents.png"
    _plot_merged_transfer_curves(merged, p_curves)
    _plot_merged_pareto(merged, s0_extras, p_pareto)
    plot_parent_heatmap(merged, p_parent, "Experiment 7: Automatic Parent Selection (3 seeds)")
    print(f"\nSaved merged JSON: {out_json}\nSaved curves     : {p_curves}\nSaved pareto     : {p_pareto}\nSaved parents    : {p_parent}")


if __name__ == "__main__":
    main()
