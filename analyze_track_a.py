"""
Statistical summary & publication-quality plotting for Track A experiments.
Computes means, stds, 95% t-intervals, paired t-tests, and generates honest
end-to-end byte/FLOP/forgetting/loss figures (zero extrapolations!).
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as t_dist, ttest_rel


COLORS = {
    "dense": "#7f8c8d",
    "std_moe_lb": "#95a5a6",
    "dense_ewc": "#d9534f",
    "dense_lwf": "#e67e22",
    "dense_er_1pct": "#f39c12",
    "dense_er_2pct": "#f1c40f",
    "dense_er_5pct": "#17a2b8",
    "dense_er_10pct": "#0275d8",
    "dense_er_20pct": "#004085",
    "dense_er_bytematched": "#9b59b6",
    "zr_full_cold": "#34495e",
    "zr_full_warm": "#2c3e50",
    "zr_delta_shU32_r8": "#1e8449",
    "zr_delta_shU16_r8": "#27ae60",
    "zr_delta_globU32_lc1_r8": "#16a085",
    "zr_delta_globU32_svd_r8": "#1abc9c",
    "zr_delta_globU32_lc1_K64_r8": "#2ecc71",
    "zr_delta_globU32_lc1_K128_r8": "#2ecc71",
    "zr_delta_globU64_svd_r8": "#117a65",
    "joint_oracle": "#000000",
}


def ci95(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 2:
        return 0.0
    se = float(arr.std(ddof=1)) / np.sqrt(float(n))
    return float(t_dist.ppf(0.975, df=n - 1) * se)


def summarize_json(path: Path, primary: str = None) -> Dict[str, Any]:
    data = json.loads(path.read_text())
    results = data["results"]
    methods = list(dict.fromkeys(r["method"] for r in results))
    by_m = {m: [r for r in results if r["method"] == m] for m in methods}

    print(f"\n=== SUMMARY: {path.name} ({data['args']['dataset']} / {data['args']['schedule']}, st={data['args']['steps_per_stage']}) ===")
    print(
        f"{'Method':<28} | {'n':>2} | {'Loss (mean±95%CI)':>19} | {'Forgetting':>14} | "
        f"{'MaxFgt':>7} | {'NMI':>5} | {'R':>4} | {'E2E MB':>7} | {'Rtr%Δ':>6} | {'InfMFL':>6} | {'Ovh%':>5} | {'Drift':>7}"
    )
    print("-" * 145)
    summary: Dict[str, Any] = {}
    for m in methods:
        runs = by_m[m]
        loss = np.array([r["final_mean_loss"] for r in runs])
        fgt = np.array([r["mean_forgetting"] for r in runs])
        mfgt = np.array([r["max_forgetting"] for r in runs])
        nmi = np.array([r["nmi"] for r in runs])
        reg = np.array([r["n_regions"] for r in runs])
        e2e = np.array([r["bytes"]["total_bytes_end_to_end"] / 1e6 for r in runs])
        rtrp = np.array([r["bytes"]["router_pct_of_delta"] for r in runs])
        inf_mf = np.array([r["flops"]["active_inference_per_seq"] / 1e6 for r in runs])
        ovh = np.array([r["flops"]["overhead_frac"] * 100.0 for r in runs])
        drift = max(r["max_frozen_drift_all"] for r in runs)
        print(
            f"{m:<28} | {len(runs):>2} | {loss.mean():6.3f} ± {ci95(loss):5.3f}    | "
            f"{fgt.mean():+6.4f} ± {ci95(fgt):5.4f} | {mfgt.mean():+7.3f} | {nmi.mean():5.3f} | "
            f"{reg.mean():4.1f} | {e2e.mean():7.3f} | {rtrp.mean():5.1f}% | {inf_mf.mean():6.1f} | "
            f"{ovh.mean():4.2f}% | {drift:7.1e}"
        )
        summary[m] = {
            "n": len(runs),
            "loss_mean": float(loss.mean()), "loss_std": float(loss.std(ddof=1)) if len(loss) > 1 else 0.0, "loss_ci95": ci95(loss),
            "fgt_mean": float(fgt.mean()), "fgt_std": float(fgt.std(ddof=1)) if len(fgt) > 1 else 0.0, "fgt_ci95": ci95(fgt),
            "nmi_mean": float(nmi.mean()), "reg_mean": float(reg.mean()),
            "e2e_mb_mean": float(e2e.mean()), "rtr_pct_mean": float(rtrp.mean()),
            "inf_mflops_mean": float(inf_mf.mean()), "ovh_pct_mean": float(ovh.mean()),
            "max_drift": float(drift),
            "bytes_breakdown_mean": {
                k: float(np.mean([
                    (r["bytes"]["base_lm_bytes"] if k == "base_lm_bytes" and r["method"] != "std_moe_lb" else
                     (r["params"]["active_lm_params_per_seq"] * 4 if k == "base_lm_bytes" else
                      ((r["params"]["total_lm_params"] - r["params"]["active_lm_params_per_seq"]) * 4 if k == "delta_only_bytes" and r["method"] == "std_moe_lb" else r["bytes"][k])))
                    for r in runs
                ]))
                for k in ("base_lm_bytes", "delta_only_bytes", "index_bytes", "tracker_frozen_bytes", "ood_buf_bytes", "replay_bytes", "extra_model_bytes", "bidder_bytes")
            },
        }
    print("-" * 145)

    if primary and primary in by_m and len(by_m[primary]) >= 2:
        ps = {int(r["seed"]): r for r in by_m[primary]}
        print(f"\nPaired t-tests ({primary} - baseline):")
        pt_out = {}
        for m in methods:
            if m == primary:
                continue
            bs = {int(r["seed"]): r for r in by_m[m]}
            common = sorted(set(ps) & set(bs))
            if len(common) < 2:
                continue
            al = np.array([ps[s]["final_mean_loss"] for s in common])
            bl = np.array([bs[s]["final_mean_loss"] for s in common])
            af = np.array([ps[s]["mean_forgetting"] for s in common])
            bf = np.array([bs[s]["mean_forgetting"] for s in common])
            dl = al - bl
            df = af - bf
            tl, pl = (0.0, 1.0) if np.allclose(dl, 0.0) else ttest_rel(al, bl)
            tf, pf = (0.0, 1.0) if np.allclose(df, 0.0) else ttest_rel(af, bf)
            print(f"  vs {m:<24} (n={len(common)}): dLoss={dl.mean():+.4f} (p={pl:.4f}) | dFgt={df.mean():+.4f} (p={pf:.4f})")
            pt_out[m] = {"n": len(common), "dloss": float(dl.mean()), "ploss": float(pl), "dfgt": float(df.mean()), "pfgt": float(pf)}
        summary["paired_tests"] = {"primary": primary, "vs": pt_out}

    return {"data": data, "summary": summary}


def plot_12dom_comparison(res_obj: Dict[str, Any], out_png: Path, title: str) -> None:
    summ = res_obj["summary"]
    data = res_obj["data"]
    methods = [m for m in summ if m != "paired_tests"]
    dom_names = data["domain_names"]
    sched = data["results"][0]["schedule"]
    n_dom = data["results"][0]["n_domains"]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))

    # Panel 1: Final Loss vs End-to-End MB
    ax = axes[0]
    for m in methods:
        s = summ[m]
        c = COLORS.get(m, "#333333")
        marker = "D" if m.startswith("zr_") else ("*" if m == "joint_oracle" else "o")
        ax.errorbar(s["e2e_mb_mean"], s["loss_mean"], yerr=s["loss_ci95"], fmt=marker, color=c, markersize=9, capsize=3, lw=1.4)
        ax.annotate(m.replace("zr_delta_", "ZR-").replace("dense_", ""), (s["e2e_mb_mean"], s["loss_mean"]), xytext=(5, 2), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("End-to-End Total Storage (MB, honest)")
    ax.set_ylabel("Final Mean Test Loss (nats, 95% CI)")
    ax.set_title("Loss vs End-to-End Bytes", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel 2: Mean Forgetting vs End-to-End MB
    ax = axes[1]
    for m in methods:
        if m == "joint_oracle":
            continue
        s = summ[m]
        c = COLORS.get(m, "#333333")
        marker = "D" if m.startswith("zr_") else "o"
        ax.errorbar(s["e2e_mb_mean"], s["fgt_mean"], yerr=s["fgt_ci95"], fmt=marker, color=c, markersize=9, capsize=3, lw=1.4)
        ax.annotate(m.replace("zr_delta_", "ZR-").replace("dense_", ""), (s["e2e_mb_mean"], s["fgt_mean"]), xytext=(5, 2), textcoords="offset points", fontsize=7.5)
    ax.axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.set_xlabel("End-to-End Total Storage (MB, honest)")
    ax.set_ylabel("Mean Forgetting (nats, 95% CI)")
    ax.set_title("Forgetting vs End-to-End Bytes", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Panel 3: Stacked End-to-End Byte Breakdown
    ax = axes[2]
    xs = np.arange(len(methods))
    b_keys = [
        ("base_lm_bytes", "Base LM", "#34495e"),
        ("delta_only_bytes", "Child Δ / Basis", "#27ae60"),
        ("index_bytes", "Indices", "#1abc9c"),
        ("tracker_frozen_bytes", "CMM Trackers", "#f39c12"),
        ("ood_buf_bytes", "OOD Buf", "#e67e22"),
        ("extra_model_bytes", "EWC/LwF State", "#d9534f"),
        ("replay_bytes", "Replay uint16", "#9b59b6"),
    ]
    bottom = np.zeros(len(methods))
    for k, lbl, col in b_keys:
        vals = np.array([summ[m]["bytes_breakdown_mean"][k] / 1e6 for m in methods])
        if vals.max() > 1e-4:
            ax.bar(xs, vals, bottom=bottom, color=col, label=lbl, width=0.68)
            bottom += vals
    ax.set_xticks(xs)
    ax.set_xticklabels([m.replace("zr_delta_", "ZR-\n").replace("dense_", "") for m in methods], rotation=35, ha="right", fontsize=7.3)
    ax.set_ylim(0, float(bottom.max()) * 1.12)
    ax.set_ylabel("Total End-to-End Bytes (MB)")
    ax.set_title("Honest Byte Breakdown", fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_er_crossover(json_paths: List[Path], out_png: Path, title: str) -> None:
    pts: Dict[str, List[Dict[str, Any]]] = {}
    seq_len_map: Dict[str, int] = {}
    for p in json_paths:
        d = json.loads(p.read_text())
        T = int(d["model_cfg"]["seq_len"])
        for r in d["results"]:
            m = r["method"]
            pts.setdefault(m, []).append(r)
            seq_len_map[m] = T

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    for m, runs in pts.items():
        by_st: Dict[int, List[Dict[str, Any]]] = {}
        for r in runs:
            by_st.setdefault(int(r["total_stream_seqs"]), []).append(r)
        xs = np.array(sorted(by_st.keys()))
        tok_m = xs * float(seq_len_map[m]) / 1e6
        mb_mu = np.array([np.mean([r["bytes"]["total_bytes_end_to_end"] / 1e6 for r in by_st[x]]) for x in xs])
        l_mu = np.array([np.mean([r["final_mean_loss"] for r in by_st[x]]) for x in xs])
        l_ci = np.array([ci95(np.array([r["final_mean_loss"] for r in by_st[x]])) for x in xs])
        f_mu = np.array([np.mean([r["mean_forgetting"] for r in by_st[x]]) for x in xs])
        f_ci = np.array([ci95(np.array([r["mean_forgetting"] for r in by_st[x]])) for x in xs])

        c = COLORS.get(m, "#333333")
        ls = "-" if m.startswith("zr_") else ("--" if "bytematched" in m else ":")
        axes[0].plot(tok_m, mb_mu, label=m, color=c, linestyle=ls, marker="o", lw=2.0)
        axes[1].errorbar(tok_m, l_mu, yerr=l_ci, label=m, color=c, linestyle=ls, marker="o", capsize=3, lw=2.0)
        axes[2].errorbar(tok_m, f_mu, yerr=f_ci, label=m, color=c, linestyle=ls, marker="o", capsize=3, lw=2.0)

    axes[0].set_xlabel("Stream Length (M tokens)")
    axes[0].set_ylabel("Total End-to-End Bytes (MB)")
    axes[0].set_title("Storage Scaling vs Stream Length", fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.3, loc="upper left")

    axes[1].set_xlabel("Stream Length (M tokens)")
    axes[1].set_ylabel("Final Mean Test Loss (nats, 95% CI)")
    axes[1].set_title("Final Loss vs Stream Length", fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    axes[2].axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.5)
    axes[2].set_xlabel("Stream Length (M tokens)")
    axes[2].set_ylabel("Mean Forgetting (nats, 95% CI)")
    axes[2].set_title("Forgetting vs Stream Length", fontweight="bold")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_parent_heatmap_n(json_path: Path, method: str, out_png: Path, title: str) -> None:
    d = json.loads(json_path.read_text())
    names = d["domain_names"][:12]
    runs = [r for r in d["results"] if r["method"] == method]
    if not runs:
        return
    mat = np.zeros((12, 12), dtype=np.float64)
    for r in runs:
        seen = set()
        for ev in r["spawn_events"]:
            td, pd = int(ev["true_dom"]), int(ev["parent_dom"])
            if td not in seen and 0 <= pd < 12 and 0 <= td < 12:
                mat[td, pd] += 1.0
                seen.add(td)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(range(12)); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(12)); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Chosen Parent Domain (lowest OOD probe loss)")
    ax.set_ylabel("Spawned Child Domain")
    ns = len(runs)
    for i in range(12):
        for j in range(12):
            if mat[i, j] > 0:
                ax.text(j, i, f"{int(mat[i,j])}/{ns}", ha="center", va="center", color=("white" if mat[i, j] > ns * 0.5 else "black"), fontsize=7.5, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=str, nargs="+", required=True)
    ap.add_argument("--primary", type=str, default=None)
    ap.add_argument("--plot-cmp", type=str, default=None)
    ap.add_argument("--plot-crossover", type=str, default=None)
    ap.add_argument("--plot-parents", type=str, default=None)
    ap.add_argument("--title", type=str, default="Track A Results")
    args = ap.parse_args()

    paths = [Path(x) for x in args.inputs]
    objs = [summarize_json(p, primary=args.primary) for p in paths]
    if args.plot_cmp:
        plot_12dom_comparison(objs[0], Path(args.plot_cmp), args.title)
        print(f"Saved {args.plot_cmp}")
    if args.plot_crossover:
        plot_er_crossover(paths, Path(args.plot_crossover), args.title)
        print(f"Saved {args.plot_crossover}")
    if args.plot_parents and args.primary:
        plot_parent_heatmap_n(paths[0], args.primary, Path(args.plot_parents), f"12-Domain Parent Selection ({args.primary})")
        print(f"Saved {args.plot_parents}")


if __name__ == "__main__":
    main()
