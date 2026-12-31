"""
Experiment 5 Runner & Plotting Suite: Subtle Same-Style Semantic Shifts.

Supports:
  - --mode diag : Fast pre-training diagnostic measuring n-gram cosine/KL,
                  preq_mad bigram separation, Stage-0 hidden-state prototype
                  separation (L1 & L3), Stage-0 NLL separation, and LOO MI vs junk.
  - --mode run  : Equal-total-FLOP continual benchmark with incremental JSON
                  checkpointing, paired t-tests, FLOP overhead breakdown, and plots.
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
from diagnostics.diag_real_text import eval_loo_mi_dist
from experiments.exp4_real_text_emb_ln.exp4_models import FullEHModularBrainGPT
from experiments.exp4_real_text_emb_ln.exp4_variants import RobustPreqBigramTracker
from core.flops import ModelConfig
from experiments.exp5_semantic_shifts.neural_familiarity import (
    Exp5RunConfig,
    FrozenS0FeatureModel,
    NeuralProtoTracker,
    RobustPreqLossTracker,
    run_exp5_experiment,
)
from experiments.exp5_semantic_shifts.semantic_data import load_semantic_benchmark


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    return float((b.mean() - a.mean()) / np.sqrt(0.5 * (b.var() + a.var()) + 1e-8))


def _ngram_cosine(seqs_by_dom: List[np.ndarray], n: int) -> float:
    from collections import Counter
    vecs = []
    for arr in seqs_by_dom:
        c: Counter = Counter()
        for row in arr:
            t = row.tolist()
            for i in range(len(t) - n + 1):
                c[tuple(t[i : i + n])] += 1
        vecs.append(c)
    vals = []
    for i in range(4):
        for j in range(i + 1, 4):
            keys = set(vecs[i].keys()) & set(vecs[j].keys())
            dot = sum(vecs[i][k] * vecs[j][k] for k in keys)
            n1 = np.sqrt(sum(v * v for v in vecs[i].values()))
            n2 = np.sqrt(sum(v * v for v in vecs[j].values()))
            vals.append(dot / max(1e-12, n1 * n2))
    return float(np.mean(vals))


def run_diagnostic(
    benchmarks: List[str],
    sem_cache: str,
    real_cache: str,
    out_dir: Path,
    s0_steps: int = 120,
    seed: int = 0,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"benchmarks": {}}
    for bm in benchmarks:
        b = load_semantic_benchmark(bm, semantic_cache_dir=sem_cache, real_cache_dir=real_cache)
        V, T = int(b["vocab_size"]), int(b["seq_len"])
        names = list(b["domain_names"])
        tr, td = b["train_tokens"], b["train_domains"].numpy()
        te = b["test_tokens"]
        au, ad = b["audit_tokens"], b["audit_domains"].numpy()
        idx = [np.where(td == d)[0] for d in range(5)]

        tr_set = set(map(tuple, tr[td < 4].numpy().tolist()))
        overlap = sum(1 for d in range(4) for row in te[d].numpy().tolist() if tuple(row) in tr_set)

        sample_np = [tr[idx[d][:1500], :-1].numpy() for d in range(4)]
        ng_cos = {f"{n}g": _ngram_cosine(sample_np, n) for n in [1, 2, 3, 4]}

        # Bigram tracker pairwise separation (all 4 regions)
        trks_bi = []
        for d in range(4):
            tm = RobustPreqBigramTracker(V, n_buckets=262141, distance_mode="adaptive_excess")
            xd = tr[idx[d][:2000], :-1]
            for s in range(0, len(xd), 32):
                tm.update(xd[s : s + 32], force_clean=(s < 64))
            trks_bi.append(tm)
        bi_mat = np.zeros((4, 5))
        bi_cd = []
        for i in range(4):
            di = trks_bi[i].distance(te[i, :, :-1]).numpy()
            for j in range(4):
                dj = trks_bi[i].distance(te[j, :, :-1]).numpy()
                bi_mat[i, j] = float(dj.mean())
                if i != j:
                    bi_cd.append(_cohen_d(di, dj))
            bi_mat[i, 4] = float(trks_bi[i].distance(au[ad == 4, :-1]).numpy().mean())

        mi_clean = [eval_loo_mi_dist(te[d, :, :-1].numpy(), V, T, 96, 262141) for d in range(4)]
        mi_junk = eval_loo_mi_dist(tr[idx[4][:128], :-1].numpy(), V, T, 96, 262141)

        # Train Stage-0 SmallGPT on domain 0 and measure neural separation
        cfg = ModelConfig(vocab_size=V, seq_len=T, n_layers=3, d_model=64, n_heads=4, d_ff=256)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = FullEHModularBrainGPT(cfg, n_regions=1, per_region_ln=True)
        opt = torch.optim.AdamW(model.lm_parameters(), lr=3e-3, weight_decay=0.01)
        lt = RobustPreqLossTracker(init_mu=float(np.log(V)), warmup_seqs=64)
        bm_steps = max(s0_steps, 260) if bm == "same_style_facts" else s0_steps
        for _ in range(bm_steps):
            sel = rng.integers(0, len(idx[0]), size=32)
            batch = tr[idx[0][sel]]
            opt.zero_grad(set_to_none=True)
            l = model.forward_with_regions(batch, torch.zeros(32, dtype=torch.long))
            l.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), 1.0)
            opt.step()
            lt.update(l.detach())
        model.eval()
        with torch.no_grad():
            l_d = [model._forward_single_region(te[d], 0).numpy() for d in range(4)]
            l_j = model._forward_single_region(au[ad == 4], 0).numpy()
            nll_cd = [_cohen_d(l_d[0], l_d[k]) for k in (1, 2, 3)]
            nll_ex = [float(l_d[k].mean() - l_d[0].mean()) for k in (1, 2, 3)]
            s0_proto: Dict[str, Any] = {}
            for fl in [1, 3]:
                fm = FrozenS0FeatureModel(model, n_feat_layers=fl)
                z_tr0 = fm.extract(tr[idx[0][:1024], :-1])
                z_d = [fm.extract(te[d, :, :-1]) for d in range(4)]
                z_j = fm.extract(au[ad == 4, :-1])
                for mode in ["cosine", "diag_mahal", "full_mahal"]:
                    pt = NeuralProtoTracker(2 * 64, mode=mode, warmup_seqs=64)
                    pt.update(z_tr0, force_clean=True)
                    pd = [pt._raw_dist(z).numpy() for z in z_d]
                    pj = pt._raw_dist(z_j).numpy()
                    cds = [_cohen_d(pd[0], pd[k]) for k in (1, 2, 3)]
                    s0_proto[f"L{fl}_{mode}"] = {
                        "cohen_d_by_dom": cds,
                        "mean_cohen_d": float(np.mean(cds)),
                        "junk_cohen_d": _cohen_d(pd[0], pj),
                    }

        bi_r0_cd = [_cohen_d(trks_bi[0].distance(te[0, :, :-1]).numpy(), trks_bi[0].distance(te[k, :, :-1]).numpy()) for k in (1, 2, 3)]
        info = {
            "vocab_size": V,
            "seq_len": T,
            "domain_names": names,
            "tr_te_exact_overlap": overlap,
            "ngram_cosine": ng_cos,
            "bigram_excess_mat": bi_mat.tolist(),
            "bigram_all_cohen_d_mean": float(np.mean(bi_cd)),
            "bigram_all_cohen_d_min": float(np.min(bi_cd)),
            "bigram_all_cohen_d_max": float(np.max(bi_cd)),
            "bigram_r0_cohen_d_mean": float(np.mean(bi_r0_cd)),
            "bigram_r0_cohen_d_by_dom": bi_r0_cd,
            "bigram_std_ema": [float(np.sqrt(t.var_ema)) for t in trks_bi],
            "loo_mi_clean_mean": float(np.mean([x["mean"] for x in mi_clean])),
            "loo_mi_clean_frac_gt_030": float(np.mean([x["frac_gt_0.30"] for x in mi_clean])),
            "loo_mi_junk_mean": float(mi_junk["mean"]),
            "loo_mi_junk_frac_gt_030": float(mi_junk["frac_gt_0.30"]),
            "r0_loss_mu_ema": float(lt.mu_ema),
            "r0_loss_std": float(lt.std_clamped),
            "r0_s0_steps": int(bm_steps),
            "r0_test_losses": [float(x.mean()) for x in l_d],
            "r0_junk_loss": float(l_j.mean()),
            "r0_nll_cohen_d_by_dom": nll_cd,
            "r0_nll_cohen_d_mean": float(np.mean(nll_cd)),
            "r0_nll_excess_by_dom": nll_ex,
            "r0_nll_junk_cohen_d": _cohen_d(l_d[0], l_j),
            "s0_proto": s0_proto,
        }
        out["benchmarks"][bm] = info
        print(
            f"\n[{bm}] V={V} ov={overlap} | 2g_cos={ng_cos['2g']:.3f} 3g={ng_cos['3g']:.3f} 4g={ng_cos['4g']:.3f}\n"
            f"  Bigram R0 d={np.mean(bi_r0_cd):+.2f} (all d={np.mean(bi_cd):+.2f}) | "
            f"S0-L3 full_mahal d={s0_proto['L3_full_mahal']['mean_cohen_d']:+.2f} | "
            f"R0 NLL d={np.mean(nll_cd):+.2f} (ex={[round(v,2) for v in nll_ex]}, junk_d={info['r0_nll_junk_cohen_d']:+.2f})\n"
            f"  LOO MI clean={info['loo_mi_clean_mean']:.3f} (f>0.3={info['loo_mi_clean_frac_gt_030']:.2f}) | "
            f"junk={info['loo_mi_junk_mean']:.3f} (f>0.3={info['loo_mi_junk_frac_gt_030']:.2f})",
            flush=True,
        )

    out_json = out_dir / "diag_semantic_separation.json"
    out_json.write_text(json.dumps(out, indent=2))
    plot_diagnostic(out, out_dir / "diag_semantic_separation.png")
    print(f"\nSaved diagnostic: {out_json} & diag_semantic_separation.png")
    return out


def plot_diagnostic(diag: Dict[str, Any], out_png: Path) -> None:
    bms = list(diag["benchmarks"].keys())
    x = np.arange(len(bms))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Panel 1: n-gram cosine similarity
    ax = axes[0]
    w = 0.20
    for i, ng in enumerate(["1g", "2g", "3g", "4g"]):
        vals = [diag["benchmarks"][bm]["ngram_cosine"][ng] for bm in bms]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=f"{ng} cosine", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(bms, rotation=15, ha="right", fontsize=8.8)
    ax.set_ylabel("Pairwise Cosine Similarity")
    ax.set_ylim(0, 1.12)
    ax.set_title("Surface N-Gram Overlap Across 4 Domains", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Stage-0 separation (Cohen's d): Bigram vs S0-L1 vs S0-L3 vs R0 NLL
    ax = axes[1]
    series = [
        ("Bigram (preq_mad)", [diag["benchmarks"][bm]["bigram_r0_cohen_d_mean"] for bm in bms], "#d9534f"),
        ("S0-L1 full_mahal", [diag["benchmarks"][bm]["s0_proto"]["L1_full_mahal"]["mean_cohen_d"] for bm in bms], "#f0ad4e"),
        ("S0-L3 full_mahal", [diag["benchmarks"][bm]["s0_proto"]["L3_full_mahal"]["mean_cohen_d"] for bm in bms], "#9b59b6"),
        ("R0 LM NLL surprise", [diag["benchmarks"][bm]["r0_nll_cohen_d_mean"] for bm in bms], "#0275d8"),
    ]
    w = 0.19
    for i, (lbl, vals, col) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.88)
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, max(v, 0) + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.axhline(1.5, color="black", linestyle="--", lw=0.9, alpha=0.6, label="1.5σ ref")
    ax.set_xticks(x)
    ax.set_xticklabels(bms, rotation=15, ha="right", fontsize=8.8)
    ax.set_ylabel("Mean Cohen's d (d0 vs d1..d3)")
    ax.set_title("Domain Separation: Bigram vs Neural Familiarity", fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Exp 5 Pre-Training Diagnostic: Why Raw Bigrams Break on Same-Style Shifts", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def summarize_results(results: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    methods = list(dict.fromkeys(r["method"] for r in results))
    by_m = {m: [r for r in results if r["method"] == m] for m in methods}
    sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0

    print("\n" + "=" * 144)
    print(f"BENCHMARK / SCENARIO: {label}")
    print(
        f"{'Method':<22} | {'All-4 Mean':>13} | {'Worst':>6} | {'Forgetting':>10} | "
        f"{'d0/d1/d2/d3 Loss':>24} | {'Reg':>4} | {'NMI':>5} | {'Pur':>6} | {'Steps':>5} | {'Ovh%':>5}"
    )
    print("-" * 144)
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
        efw = np.mean([float(r.get("eval_avg_extra_fwds_per_seq", 0.0)) for r in runs])
        d_str = "/".join(f"{v:.2f}" for v in per_d)
        print(
            f"{m:<22} | {all4.mean():6.3f}±{sd(all4):5.3f} | {worst.mean():6.3f} | "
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
            "eval_extra_fwds_mean": float(efw),
        }
    print("=" * 144)

    for m in methods:
        if m.startswith("auction_"):
            for r in by_m[m]:
                ev_s = ", ".join(
                    f"R{e['new_region']}@s{e['global_step']}(st={e['stage_idx']},d={e['true_dom']},"
                    f"mi={e['coh_mi']},L={e['probe_loss']},j={e['junk_in_batch']})"
                    for e in r["spawn_events"]
                )
                brk = {k: round(v, 2) for k, v in r["flops"]["breakdown_pct"].items() if v > 0.01}
                print(f"  {m} s={r['seed']} reg={r['n_regions_final']} ovh_brk={brk}: {ev_s or 'NONE'}")

    # Paired t-tests for primary method (auction_hybrid if present)
    primary = "auction_hybrid" if "auction_hybrid" in by_m else ("auction_neural_full" if "auction_neural_full" in by_m else "")
    if primary and len(by_m[primary]) >= 2:
        ar = sorted(by_m[primary], key=lambda x: x["seed"])
        a_vals = np.array([r["final_mean_loss"] for r in ar])
        summary["paired_tests"] = {"primary": primary, "vs": {}}
        print(f"\nPaired t-tests ({primary} - baseline):")
        for base in methods:
            if base == primary or len(by_m[base]) != len(ar):
                continue
            br = sorted(by_m[base], key=lambda x: x["seed"])
            b_vals = np.array([r["final_mean_loss"] for r in br])
            diff = a_vals - b_vals
            t_s, p_v = (0.0, 1.0) if np.allclose(diff, 0.0) else ttest_rel(a_vals, b_vals)
            summary["paired_tests"]["vs"][base] = {
                "diff_mean": float(diff.mean()), "diff_std": sd(diff),
                "t_stat": float(t_s), "p_val": float(p_v),
            }
            print(f"  vs {base:<20}: delta={diff.mean():+.4f}±{sd(diff):.4f} (t={t_s:+.2f}, p={p_v:.4f})")
    return summary


def plot_exp5_suite(data: Dict[str, Any], out_png: Path, title: str) -> None:
    keys = list(data["runs"].keys())
    n_k = len(keys)
    fig, axes = plt.subplots(3, n_k, figsize=(max(7.2, 6.2 * n_k), 12.6))
    if n_k == 1:
        axes = axes.reshape(3, 1)

    short = {
        "dense": "dense",
        "std_moe_lb": "std_moe_lb",
        "auction_bigram": "bigram\n(preq_mad)",
        "auction_s0_proto": "s0_proto\n(frozen S0)",
        "auction_s0_proto_l1": "s0_proto\n(L1)",
        "auction_s0_proto_l3": "s0_proto\n(L3)",
        "auction_neural_full": "neural_full\n(all-reg NLL)",
        "auction_hybrid": "hybrid\n(bi+loss)",
        "joint_oracle": "joint_oracle",
        "oracle_region": "oracle_region",
    }

    for col, key in enumerate(keys):
        blk = data["runs"][key]
        results = blk["results"]
        dom_names = blk["domain_names"]
        methods = list(dict.fromkeys(r["method"] for r in results))

        # Row 0: All-4 Final Loss & Forgetting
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
        ax.bar(x - w / 2, all4_mu, width=w, yerr=all4_sd, capsize=3, label="All-4 Final Loss", color="#0275d8", alpha=0.88)
        ax.bar(x + w / 2, fgt_mu, width=w, yerr=fgt_sd, capsize=3, label="Mean Forgetting", color="#d9534f", alpha=0.80)
        ax.set_xticks(x)
        ax.set_xticklabels([short.get(m, m.replace("auction_", "")) for m in methods], fontsize=7.6, rotation=22, ha="right")
        ax.set_ylabel("Loss / Forgetting (nats)")
        ax.set_title(key, fontsize=11, fontweight="bold")
        ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
        ax.grid(True, axis="y", alpha=0.3)
        if col == 0:
            ax.legend(fontsize=8, loc="upper right")
        y_hi = max(max(all4_mu[i] + all4_sd[i] for i in range(len(methods))), max(fgt_mu[i] + fgt_sd[i] for i in range(len(methods))))
        y_lo = min(0.0, min(fgt_mu[i] - fgt_sd[i] for i in range(len(methods))))
        span = max(0.3, y_hi - y_lo)
        ax.set_ylim(y_lo - 0.06 * span, y_hi + 0.25 * span)
        for i, m in enumerate(methods):
            if m.startswith("auction_"):
                nreg = np.mean([r["n_regions_final"] for r in results if r["method"] == m])
                ax.text(i - w / 2, all4_mu[i] + all4_sd[i] + 0.025 * span, f"{all4_mu[i]:.2f}\nR={nreg:.1f}",
                        ha="center", va="bottom", fontsize=6.5, color="#025aa5", fontweight="bold")
            else:
                ax.text(i - w / 2, all4_mu[i] + all4_sd[i] + 0.025 * span, f"{all4_mu[i]:.2f}",
                        ha="center", va="bottom", fontsize=6.5, color="#333333")

        # Row 1: Routing FLOP overhead % (stacked breakdown)
        ax = axes[1, col]
        ovh_vals = [np.mean([100.0 * r["flops"]["overhead_frac"] for r in results if r["method"] == m]) for m in methods]
        nmi_vals = [np.mean([r["final_nmi"] for r in results if r["method"] == m]) for m in methods]
        bars = ax.bar(x, ovh_vals, width=0.55, color="#6f42c1", alpha=0.82, label="Total Routing Overhead %")
        ax.set_xticks(x)
        ax.set_xticklabels([short.get(m, m.replace("auction_", "")) for m in methods], fontsize=7.6, rotation=22, ha="right")
        ax.set_ylabel("Routing FLOP Overhead (%)")
        ax.set_title("Exact Billed Overhead % & NMI", fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        y_top = max(5.0, max(ovh_vals) * 1.30)
        ax.set_ylim(0, y_top)
        for bx, ov, nm in zip(bars, ovh_vals, nmi_vals):
            ax.text(bx.get_x() + bx.get_width() / 2, ov + 0.025 * y_top, f"{ov:.1f}%\nNMI={nm:.2f}",
                    ha="center", va="bottom", fontsize=6.3)

        # Row 2: Confusion matrix of auction_hybrid (or neural_full)
        ax = axes[2, col]
        pick = None
        for cand in ["auction_hybrid", "auction_neural_full", "auction_s0_proto", "auction_bigram"]:
            cands = [r for r in results if r["method"] == cand]
            if cands:
                pick = sorted(cands, key=lambda r: r["seed"])[0]
                break
        if pick is not None:
            cm = np.asarray(pick["final_conf_mat"], dtype=np.float64)
            rlabels = list(dom_names[:4])
            if "gradual_junk" in key and pick.get("final_junk_routes") is not None:
                cm = np.vstack([cm, np.asarray(pick["final_junk_routes"], dtype=np.float64)[None, :]])
                rlabels.append("junk (audit)")
            cm_norm = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
            ax.set_xticks(range(cm.shape[1]))
            ax.set_xticklabels([f"R{i}" for i in range(cm.shape[1])])
            ax.set_yticks(range(len(rlabels)))
            ax.set_yticklabels(rlabels, fontsize=8.5)
            ax.set_xlabel("Auto-Spawned Region")
            ax.set_ylabel("True Hidden Domain")
            ax.set_title(
                f"{pick['method']} (seed={pick['seed']})\nNMI={pick['final_nmi']:.3f}, pur={pick['final_purity']*100:.1f}%, R={pick['n_regions_final']}",
                fontsize=9.0,
            )
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    v = cm_norm[i, j]
                    ax.text(j, i, f"{v*100:.0f}%", ha="center", va="center",
                            color=("white" if v > 0.5 else "black"), fontsize=8.0, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=2.4)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5: Same-Style Semantic Shifts")
    parser.add_argument("--mode", choices=["diag", "run"], required=True)
    parser.add_argument("--benchmarks", type=str, nargs="+", default=["same_style_facts", "real_py_stdlib", "real_gutenberg_4"])
    parser.add_argument("--scenarios", type=str, nargs="+", default=["sequential"])
    parser.add_argument(
        "--methods", type=str, nargs="+",
        default=["dense", "std_moe_lb", "auction_bigram", "auction_s0_proto", "auction_neural_full", "auction_hybrid", "joint_oracle"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps-per-stage", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ramp-steps", type=int, default=30)
    parser.add_argument("--junk-frac", type=float, default=0.20)
    parser.add_argument("--lr-lm", type=float, default=3e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    # Threshold knobs
    parser.add_argument("--min-mi-gain", type=float, default=0.25)
    parser.add_argument("--spawn-excess-loss", type=float, default=0.45)
    parser.add_argument("--loss-base-ood", type=float, default=0.45)
    parser.add_argument("--loss-base-accept", type=float, default=0.40)
    parser.add_argument("--loss-z-ood", type=float, default=3.0)
    parser.add_argument("--loss-z-accept", type=float, default=2.5)
    parser.add_argument("--bi-amb-gap", type=float, default=0.60)
    parser.add_argument("--s0-feat-layers", type=int, default=3)
    parser.add_argument("--s0-proto-mode", type=str, default="full_mahal")
    parser.add_argument("--s0-z-ood", type=float, default=3.0)
    parser.add_argument("--s0-base-ood", type=float, default=0.35)
    parser.add_argument("--s0-snapshot-step", type=int, default=60)
    parser.add_argument("--skip-ood-grad", action="store_true")
    parser.add_argument("--min-spawn-ood-frac", type=float, default=0.0)
    parser.add_argument("--spawn-cooldown", type=int, default=45)
    parser.add_argument("--label-suffix", type=str, default="")
    parser.add_argument(
        "--out-dir", type=str,
        default=str(results_dir('exp5_semantic_shifts')),
    )
    parser.add_argument("--tag", type=str, default="exp5_run")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sem_cache = str(out_dir / "semantic_cache")
    real_cache = str(out_dir / "real_data_cache")

    if args.mode == "diag":
        run_diagnostic(args.benchmarks, sem_cache, real_cache, out_dir, s0_steps=args.steps_per_stage, seed=args.seeds[0])
        return

    json_path = out_dir / f"{args.tag}.json"
    if json_path.exists():
        try:
            full_out = json.loads(json_path.read_text())
            print(f"Resuming checkpoint: {json_path}")
        except Exception:
            full_out = {"args": vars(args), "runs": {}}
    else:
        full_out = {"args": vars(args), "runs": {}}

    for bm in args.benchmarks:
        bundle = load_semantic_benchmark(bm, semantic_cache_dir=sem_cache, real_cache_dir=real_cache)
        mcfg = ModelConfig(
            vocab_size=int(bundle["vocab_size"]),
            seq_len=int(bundle["seq_len"]),
            n_layers=args.n_layers,
            d_model=args.d_model,
            n_heads=4,
            d_ff=args.d_ff,
        )
        for sc in args.scenarios:
            key = f"{bm}__{sc}"
            prev = full_out["runs"].get(key, {})
            results: List[Dict[str, Any]] = list(prev.get("results", []))
            done = {(r["method"], int(r["seed"])) for r in results}
            print(f"\n=== Exp 5 | {key} | V={mcfg.vocab_size} T={mcfg.seq_len} d={mcfg.d_model} ===", flush=True)
            for seed in args.seeds:
                for method in args.methods:
                    lbl = f"{method}{args.label_suffix}" if (args.label_suffix and method.startswith("auction_")) else method
                    if (lbl, int(seed)) in done:
                        print(f"  seed={seed} {lbl:<22} | SKIP (checkpointed)", flush=True)
                        continue
                    rcfg = Exp5RunConfig(
                        benchmark=bm,
                        scenario=sc,
                        method=method,
                        seed=seed,
                        batch_size=args.batch_size,
                        steps_per_stage=args.steps_per_stage,
                        ramp_steps=args.ramp_steps,
                        junk_frac=args.junk_frac,
                        lr_lm=args.lr_lm,
                        min_mi_gain=args.min_mi_gain,
                        spawn_excess_loss=args.spawn_excess_loss,
                        loss_base_ood=args.loss_base_ood,
                        loss_base_accept=args.loss_base_accept,
                        loss_z_ood=args.loss_z_ood,
                        loss_z_accept=args.loss_z_accept,
                        bi_amb_gap=args.bi_amb_gap,
                        s0_feat_layers=args.s0_feat_layers,
                        s0_proto_mode=args.s0_proto_mode,
                        s0_z_ood=args.s0_z_ood,
                        s0_base_ood=args.s0_base_ood,
                        s0_snapshot_step=args.s0_snapshot_step,
                        skip_ood_grad=args.skip_ood_grad,
                        min_spawn_ood_frac=args.min_spawn_ood_frac,
                        spawn_cooldown=args.spawn_cooldown,
                        label_override=lbl,
                    )
                    res = run_exp5_experiment(bundle, mcfg, rcfg)
                    results.append(res)
                    done.add((res["method"], int(res["seed"])))
                    full_out["runs"][key] = {
                        "benchmark": bm,
                        "scenario": sc,
                        "domain_names": list(bundle["domain_names"]),
                        "model_cfg": {
                            "vocab_size": mcfg.vocab_size, "seq_len": mcfg.seq_len,
                            "n_layers": mcfg.n_layers, "d_model": mcfg.d_model, "d_ff": mcfg.d_ff,
                        },
                        "summary": {},
                        "results": results,
                    }
                    json_path.write_text(json.dumps(full_out, indent=2))
                    d_str = "/".join(f"{v:.2f}" for v in res["final_per_domain"])
                    print(
                        f"  seed={seed} {res['method']:<22} | all4={res['final_mean_loss']:.4f} "
                        f"fgt={res['mean_forgetting']:+.4f} [{d_str}] | reg={res['n_regions_final']} "
                        f"NMI={res['final_nmi']:.3f} pur={res['final_purity']*100:5.1f}% "
                        f"st={res['global_steps']} ovh={res['flops']['overhead_frac']*100:4.2f}% ({res['wall_sec']:.1f}s)",
                        flush=True,
                    )
            full_out["runs"][key]["summary"] = summarize_results(results, key)
            json_path.write_text(json.dumps(full_out, indent=2))

    png_path = out_dir / f"{args.tag}.png"
    plot_exp5_suite(full_out, png_path, f"Experiment 5: Same-Style Semantic Shifts ({args.tag})")
    print(f"\nSaved JSON: {json_path}\nSaved plot: {png_path}")


if __name__ == "__main__":
    main()
