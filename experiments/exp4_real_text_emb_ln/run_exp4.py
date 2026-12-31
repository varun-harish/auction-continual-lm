"""
Experiment 4 Benchmark Driver & Plotting Suite.

Runs strict equal-total-FLOP benchmarks with incremental JSON checkpointing,
paired t-tests, parameter/FLOP reporting, and publication-style summary plots.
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
from core.data import load_or_build_dataset
from experiments.exp4_real_text_emb_ln.exp4_variants import Exp4RunConfig, run_exp4_experiment
from core.flops import ModelConfig
from experiments.exp2_messy_streams.messy_data import load_or_build_overlap_dataset
from experiments.exp4_real_text_emb_ln.real_data import load_or_build_real_dataset


def summarize_scenario(
    results: List[Dict[str, Any]], domain_names: List[str], scenario: str, primary: str = "auction_full_eh_ln"
) -> Dict[str, Any]:
    methods = list(dict.fromkeys(r["method"] for r in results))
    by_m = {m: [r for r in results if r["method"] == m] for m in methods}
    sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0

    print("\n" + "=" * 142)
    print(f"SCENARIO: {scenario}")
    print(
        f"{'Method':<26} | {'All-4 Mean':>13} | {'Worst':>6} | {'Forgetting':>10} | "
        f"{'d0/d1/d2/d3 Loss':>24} | {'Reg':>4} | {'NMI':>5} | {'Pur':>6} | {'Steps':>5} | {'Ovh%':>5}"
    )
    print("-" * 142)
    summary: Dict[str, Any] = {}
    for m in methods:
        runs = by_m[m]
        all4 = np.array([r["final_mean_loss"] for r in runs])
        worst = np.array([r["final_max_loss"] for r in runs])
        fgt = np.array([r["mean_forgetting"] for r in runs])
        per_d = np.mean([r["final_per_domain"] for r in runs], axis=0)
        nreg = np.mean([r["n_regions_final"] for r in runs])
        nmi = np.mean([r["final_nmi"] for r in runs])
        pur = np.mean([r["final_purity"] for r in runs])
        steps = np.mean([r["global_steps"] for r in runs])
        ovh = np.mean([100.0 * r["flops"]["overhead_frac"] for r in runs])
        ad_f = np.mean([100.0 * r["flops"].get("adapter_flop_frac", 0.0) for r in runs])
        tot_p = np.mean([r["params"]["total_lm_params"] for r in runs])
        act_p = np.mean([r["params"]["active_lm_params_per_seq"] for r in runs])
        d_str = "/".join(f"{v:.2f}" for v in per_d)
        print(
            f"{m:<26} | {all4.mean():6.3f}±{sd(all4):5.3f} | {worst.mean():6.3f} | "
            f"{fgt.mean():+10.4f} | {d_str:>24} | {nreg:4.1f} | {nmi:5.3f} | "
            f"{pur*100:5.1f}% | {steps:5.0f} | {ovh:4.2f}%"
        )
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
            "steps_mean": float(steps),
            "overhead_pct": float(ovh),
            "adapter_flop_pct": float(ad_f),
            "total_lm_params_mean": float(tot_p),
            "active_lm_params_mean": float(act_p),
        }
        if scenario == "recurring" and all(r["r0_reuse_frac"] is not None for r in runs):
            summary[m]["r0_reuse_frac_mean"] = float(np.mean([r["r0_reuse_frac"] for r in runs]))
        drifts = [r["max_frozen_r0_drift"] for r in runs if r.get("max_frozen_r0_drift") is not None]
        if drifts:
            summary[m]["max_frozen_r0_drift"] = float(max(drifts))
    print("=" * 142)

    for m in methods:
        if m.startswith("auction_"):
            ar = by_m[m]
            print(f"\n{m} spawn events:")
            for r in ar:
                ev_s = ", ".join(
                    f"R{e['new_region']}@s{e['global_step']}(st={e['stage_idx']},d={e['true_dom']},"
                    f"dist={e['min_dist']},mi={e['coh_mi']},L={e['probe_loss']},j={e['junk_in_batch']})"
                    for e in r["spawn_events"]
                )
                extra = f", R0_reuse_s3={r['r0_reuse_frac']*100:.1f}%" if r["r0_reuse_frac"] is not None else ""
                drift = f", max_r0_drift={r['max_frozen_r0_drift']:.2e}" if r.get("max_frozen_r0_drift") is not None else ""
                print(f"  seed={r['seed']} (reg={r['n_regions_final']}{extra}{drift}): {ev_s or 'NONE'}")

    if primary not in by_m:
        aucs = [m for m in methods if m.startswith("auction_")]
        primary = aucs[-1] if aucs else ""

    if primary in by_m and len(by_m[primary]) >= 2:
        ar = sorted(by_m[primary], key=lambda x: x["seed"])
        a_vals = np.array([r["final_mean_loss"] for r in ar])
        summary["paired_tests"] = {"primary": primary, "vs": {}}
        print(f"\nPaired t-tests on Final All-4 Loss ({primary} - baseline):")
        for base in methods:
            if base == primary or len(by_m[base]) != len(ar):
                continue
            br = sorted(by_m[base], key=lambda x: x["seed"])
            b_vals = np.array([r["final_mean_loss"] for r in br])
            diff = a_vals - b_vals
            if np.allclose(diff, 0.0):
                t_s, p_v = 0.0, 1.0
            else:
                t_s, p_v = ttest_rel(a_vals, b_vals)
            summary["paired_tests"]["vs"][base] = {
                "diff_mean": float(diff.mean()),
                "diff_std": sd(diff),
                "t_stat": float(t_s),
                "p_val": float(p_v),
            }
            print(f"  vs {base:<25}: delta={diff.mean():+.4f}±{sd(diff):.4f} (t={t_s:+.2f}, p={p_v:.4f})")

    return summary


def plot_exp4_suite(data: Dict[str, Any], out_png: Path, title: str, primary: str = "auction_full_eh_ln") -> None:
    scenarios = list(data["scenarios"].keys())
    n_sc = len(scenarios)
    fig, axes = plt.subplots(2, n_sc, figsize=(max(8.2, 6.4 * n_sc), 9.6))
    if n_sc == 1:
        axes = axes.reshape(2, 1)

    short_names = {
        "dense": "dense",
        "std_moe_lb": "std_moe_lb",
        "auction_bigram_v2": "bigram_v2\n(r16 adapt)",
        "auction_bigram_v2_orig16k": "orig16k\n(r16 adapt)",
        "auction_full_eh_ln_orig16k": "orig16k\n(full_eh_ln)",
        "auction_bigram_v2_preqadapt": "preq_adapt\n(r16 adapt)",
        "auction_full_eh_ln_preqadapt": "preq_adapt\n(full_eh_ln)",
        "auction_full_eh_ln_preqmad": "preq_mad\n(full_eh_ln)",
        "auction_full_eh_ln_v3unified": "v3_unified\n(full_eh_ln)",
        "auction_full_eh_ln_pos_preqadapt": "preq_adapt\n(+pos)",
        "auction_full_eh": "full_eh\n(shared LN)",
        "auction_full_eh_ln": "full_eh_ln\n(+per-reg LN)",
        "auction_full_eh_ln_pos": "full_eh_ln_pos\n(+pos_emb)",
        "joint_oracle": "joint_oracle",
    }

    for col, sc in enumerate(scenarios):
        sc_data = data["scenarios"][sc]
        results = sc_data["results"]
        dom_names = sc_data["domain_names"]
        methods = list(dict.fromkeys(r["method"] for r in results))

        ax = axes[0, col]
        x = np.arange(len(methods))
        w = 0.37
        all4_mu = [np.mean([r["final_mean_loss"] for r in results if r["method"] == m]) for m in methods]
        all4_sd = [
            np.std([r["final_mean_loss"] for r in results if r["method"] == m], ddof=1)
            if sum(1 for r in results if r["method"] == m) > 1 else 0.0
            for m in methods
        ]
        fgt_mu = [np.mean([r["mean_forgetting"] for r in results if r["method"] == m]) for m in methods]
        fgt_sd = [
            np.std([r["mean_forgetting"] for r in results if r["method"] == m], ddof=1)
            if sum(1 for r in results if r["method"] == m) > 1 else 0.0
            for m in methods
        ]
        ax.bar(x - w / 2, all4_mu, width=w, yerr=all4_sd, capsize=3,
               label="All-4 Final Loss", color="#0275d8", alpha=0.88)
        ax.bar(x + w / 2, fgt_mu, width=w, yerr=fgt_sd, capsize=3,
               label="Mean Forgetting (d0-d2)", color="#d9534f", alpha=0.80)
        ax.set_xticks(x)
        ax.set_xticklabels([short_names.get(m, m.replace("auction_", "")) for m in methods], fontsize=7.8, rotation=20, ha="right")
        ax.set_ylabel("Loss / Forgetting (nats)")
        ax.set_title(sc, fontsize=11.5, fontweight="bold")
        ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
        ax.grid(True, axis="y", alpha=0.3)
        if col == 0:
            ax.legend(fontsize=8, loc="upper right")

        y_hi = max(
            max(all4_mu[i] + all4_sd[i] for i in range(len(methods))),
            max(fgt_mu[i] + fgt_sd[i] for i in range(len(methods))),
        )
        y_lo = min(0.0, min(fgt_mu[i] - fgt_sd[i] for i in range(len(methods))))
        y_span = max(0.5, y_hi - y_lo)
        ax.set_ylim(bottom=y_lo - 0.06 * y_span, top=y_hi + 0.22 * y_span)
        for i, m in enumerate(methods):
            if m.startswith("auction_"):
                nreg = np.mean([r["n_regions_final"] for r in results if r["method"] == m])
                ax.text(
                    i - w / 2, all4_mu[i] + all4_sd[i] + 0.025 * y_span,
                    f"{all4_mu[i]:.2f}\nR={nreg:.1f}",
                    ha="center", va="bottom", fontsize=7, color="#025aa5", fontweight="bold"
                )
            elif m == "joint_oracle":
                ax.text(
                    i - w / 2, all4_mu[i] + all4_sd[i] + 0.025 * y_span,
                    f"{all4_mu[i]:.2f}",
                    ha="center", va="bottom", fontsize=7, color="#2d7a2d", fontweight="bold"
                )

        # Row 1: Confusion matrix of primary method
        ax = axes[1, col]
        pick = None
        for cand in [primary, "auction_full_eh_ln_preqmad", "auction_full_eh_ln_preqadapt", "auction_full_eh_ln", "auction_bigram_v2"]:
            c_runs = [r for r in results if r["method"] == cand]
            if c_runs:
                pick = sorted(c_runs, key=lambda r: r["seed"])[0]
                break
        if pick is not None:
            cm = np.asarray(pick["final_conf_mat"], dtype=np.float64)
            rlabels = list(dom_names[:4])
            if sc == "gradual_junk" and pick.get("final_junk_routes") is not None:
                cm = np.vstack([cm, np.asarray(pick["final_junk_routes"], dtype=np.float64)[None, :]])
                rlabels.append("junk (audit)")
            cm_norm = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
            ax.set_xticks(range(cm.shape[1]))
            ax.set_xticklabels([f"R{i}" for i in range(cm.shape[1])])
            ax.set_yticks(range(len(rlabels)))
            ax.set_yticklabels(rlabels)
            ax.set_xlabel("Auto-Spawned Region")
            ax.set_ylabel("True Hidden Domain")
            reuse_t = f", R0_reuse={pick['r0_reuse_frac']*100:.0f}%" if pick.get("r0_reuse_frac") is not None else ""
            ax.set_title(
                f"{pick['method']} (seed={pick['seed']})\n"
                f"NMI={pick['final_nmi']:.3f}, pur={pick['final_purity']*100:.1f}%, R={pick['n_regions_final']}{reuse_t}",
                fontsize=9.2,
            )
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    v = cm_norm[i, j]
                    ax.text(j, i, f"{v*100:.0f}%", ha="center", va="center",
                            color=("white" if v > 0.5 else "black"), fontsize=8.5, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=2.6)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_per_domain_gap(data: Dict[str, Any], out_png: Path, title: str) -> None:
    """Compare per-domain final loss: bigram_v2 (r16) vs full_eh_ln vs joint_oracle."""
    scenarios = list(data["scenarios"].keys())
    n_sc = len(scenarios)
    fig, axes = plt.subplots(1, n_sc, figsize=(max(8.2, 5.8 * n_sc), 4.7))
    if n_sc == 1:
        axes = [axes]
    palette = {
        "auction_bigram_v2_orig16k": ("#d9534f", "orig16k (r16, n=1)"),
        "auction_bigram_v2": ("#e67e22", "bigram_v2 (r16)"),
        "auction_bigram_v2_preqadapt": ("#e67e22", "preq_adapt (r16)"),
        "auction_full_eh": ("#9b59b6", "full_eh (shared LN)"),
        "auction_full_eh_ln": ("#0275d8", "full_eh_ln (+per-reg LN)"),
        "auction_full_eh_ln_preqadapt": ("#0275d8", "preq_adapt (full_eh_ln)"),
        "auction_full_eh_ln_preqmad": ("#0275d8", "preq_mad (full_eh_ln)"),
        "auction_full_eh_ln_v3unified": ("#17a2b8", "v3_unified (full_eh_ln)"),
        "auction_full_eh_ln_pos": ("#17a2b8", "full_eh_ln_pos (+pos)"),
        "auction_full_eh_ln_pos_preqadapt": ("#17a2b8", "preq_adapt (+pos)"),
        "joint_oracle": ("#5cb85c", "joint_oracle"),
    }
    for col, sc in enumerate(scenarios):
        ax = axes[col]
        sc_data = data["scenarios"][sc]
        dom_names = sc_data["domain_names"][:4]
        summ = sc_data["summary"]
        show_m = [m for m in palette if m in summ]
        x = np.arange(4)
        w = 0.80 / max(1, len(show_m))
        for i, m in enumerate(show_m):
            color, lbl = palette[m]
            vals = summ[m]["per_domain_mean"]
            ax.bar(x + (i - (len(show_m) - 1) / 2.0) * w, vals, width=w, color=color, alpha=0.88, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(dom_names, fontsize=9.5)
        ax.set_ylabel("Final Test Loss (nats)")
        ax.set_title(sc, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        if col == 0:
            ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4 Runner")
    parser.add_argument("--part", choices=["A", "B"], required=True)
    parser.add_argument("--scenarios", type=str, nargs="+", default=None)
    parser.add_argument("--methods", type=str, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps-per-stage", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ramp-steps", type=int, default=30)
    parser.add_argument("--junk-frac", type=float, default=0.20)
    parser.add_argument("--lr-lm", type=float, default=3e-3)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--eh-init-mode", type=str, default="clone_r0", choices=["clone_r0", "fresh"])
    parser.add_argument("--check-freeze", action="store_true")
    # Real-text options (Part B)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--train-per-domain", type=int, default=6000)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--d-ff", type=int, default=256)
    # Tracker / buffer overrides (for principled Part B ablations)
    parser.add_argument("--tracker-type", type=str, default="hashed_bigram")
    parser.add_argument("--bigram-buckets", type=int, default=16381)
    parser.add_argument("--bigram-alpha", type=float, default=2.0)
    parser.add_argument("--warmup-seqs", type=int, default=64)
    parser.add_argument("--purify-until-seqs", type=int, default=192)
    parser.add_argument("--buf-capacity", type=int, default=96)
    parser.add_argument("--min-buf", type=int, default=32)
    parser.add_argument("--min-coherent", type=int, default=16)
    parser.add_argument("--min-mi-gain", type=float, default=0.80)
    parser.add_argument("--min-spawn-ood-frac", type=float, default=0.0)
    parser.add_argument("--ood-gamma", type=float, default=4.0)
    parser.add_argument("--ood-margin", type=float, default=0.50)
    parser.add_argument("--spawn-dist-thresh", type=float, default=1.50)
    parser.add_argument("--spawn-loss-thresh", type=float, default=1.40)
    parser.add_argument("--spawn-cooldown", type=int, default=45)
    parser.add_argument("--label-suffix", type=str, default="")
    parser.add_argument("--out-dir", type=str, default=str(results_dir('exp4_real_text_emb_ln')))
    parser.add_argument("--tag", type=str, required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.tag}.json"

    if args.part == "A":
        scenarios = args.scenarios or ["recurring", "gradual_junk", "overlap_hard"]
        methods = args.methods or ["dense", "std_moe_lb", "auction_bigram_v2", "auction_full_eh_ln", "joint_oracle"]
    else:
        scenarios = args.scenarios or ["sequential"]
        methods = args.methods or ["dense", "std_moe_lb", "auction_bigram_v2", "auction_full_eh_ln", "joint_oracle"]

    if json_path.exists():
        try:
            full_out = json.loads(json_path.read_text())
            print(f"Resuming existing checkpoint: {json_path}")
        except Exception:
            full_out = {"args": vars(args), "scenarios": {}}
    else:
        full_out = {"args": vars(args), "scenarios": {}}

    for sc in scenarios:
        if args.part == "A":
            cache_dir = str(out_dir / "data_cache")
            if sc == "overlap_hard":
                bundle = load_or_build_overlap_dataset(cache_dir=cache_dir, n_common_sents=1)
            else:
                bundle = load_or_build_dataset(cache_dir=cache_dir)
        else:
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
        prev_sc = full_out["scenarios"].get(sc, {})
        sc_results: List[Dict[str, Any]] = list(prev_sc.get("results", []))
        done_keys = {(r["method"], int(r["seed"])) for r in sc_results}

        print(f"\n=== Part {args.part} | {sc} | V={model_cfg.vocab_size} T={model_cfg.seq_len} d={model_cfg.d_model} ===", flush=True)
        for seed in args.seeds:
            for method in methods:
                lbl = f"{method}{args.label_suffix}" if (args.label_suffix and method.startswith("auction_")) else method
                if (lbl, int(seed)) in done_keys:
                    print(f"  seed={seed} {lbl:<26} | SKIP (checkpointed)", flush=True)
                    continue
                rcfg = Exp4RunConfig(
                    scenario=sc,
                    method=method,
                    seed=seed,
                    batch_size=args.batch_size,
                    steps_per_stage=args.steps_per_stage,
                    ramp_steps=args.ramp_steps,
                    junk_frac=args.junk_frac,
                    lr_lm=args.lr_lm,
                    eh_init_mode=args.eh_init_mode,
                    check_bitwise_freeze=args.check_freeze,
                    tracker_type=args.tracker_type,
                    bigram_buckets=args.bigram_buckets,
                    bigram_alpha=args.bigram_alpha,
                    warmup_seqs=args.warmup_seqs,
                    purify_until_seqs=args.purify_until_seqs,
                    buf_capacity=args.buf_capacity,
                    min_buf=args.min_buf,
                    min_coherent=args.min_coherent,
                    min_mi_gain=args.min_mi_gain,
                    min_spawn_ood_frac=args.min_spawn_ood_frac,
                    ood_gamma=args.ood_gamma,
                    ood_margin=args.ood_margin,
                    spawn_dist_thresh=args.spawn_dist_thresh,
                    spawn_loss_thresh=args.spawn_loss_thresh,
                    spawn_cooldown=args.spawn_cooldown,
                    label_override=lbl,
                )
                res = run_exp4_experiment(bundle, model_cfg, rcfg)
                sc_results.append(res)
                done_keys.add((res["method"], int(res["seed"])))
                full_out["scenarios"][sc] = {
                    "domain_names": list(bundle["domain_names"]),
                    "model_cfg": {
                        "vocab_size": model_cfg.vocab_size,
                        "seq_len": model_cfg.seq_len,
                        "n_layers": model_cfg.n_layers,
                        "d_model": model_cfg.d_model,
                        "d_ff": model_cfg.d_ff,
                    },
                    "summary": {},
                    "results": sc_results,
                }
                json_path.write_text(json.dumps(full_out, indent=2))
                d_str = "/".join(f"{v:.2f}" for v in res["final_per_domain"])
                reuse_s = f" reuse0={res['r0_reuse_frac']*100:.1f}%" if res["r0_reuse_frac"] is not None else ""
                drift_s = f" drift={res['max_frozen_r0_drift']:.1e}" if res.get("max_frozen_r0_drift") is not None else ""
                print(
                    f"  seed={seed} {res['method']:<26} | all4={res['final_mean_loss']:.4f} "
                    f"fgt={res['mean_forgetting']:+.4f} [{d_str}] | reg={res['n_regions_final']} "
                    f"NMI={res['final_nmi']:.3f} pur={res['final_purity']*100:5.1f}% "
                    f"st={res['global_steps']} ovh={res['flops']['overhead_frac']*100:4.2f}%{reuse_s}{drift_s} ({res['wall_sec']:.1f}s)",
                    flush=True,
                )

        summary = summarize_scenario(sc_results, list(bundle["domain_names"]), sc)
        full_out["scenarios"][sc]["summary"] = summary
        json_path.write_text(json.dumps(full_out, indent=2))

    png_path = out_dir / f"{args.tag}.png"
    plot_exp4_suite(full_out, png_path, f"Experiment 4 Part {args.part} ({args.tag})")
    gap_png = out_dir / f"{args.tag}_per_domain.png"
    plot_per_domain_gap(full_out, gap_png, f"Per-Domain Loss Gap — Part {args.part} ({args.tag})")
    print(f"\nSaved JSON: {json_path}\nSaved plot: {png_path}\nSaved gap : {gap_png}")


if __name__ == "__main__":
    main()
