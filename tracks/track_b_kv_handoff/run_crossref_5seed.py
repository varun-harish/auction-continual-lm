"""
Track B High-Power 5-Seed Cross-Domain Entity Retrieval Benchmark (`cross_ref`, st=400).

Resolves Exp 8A's underpowered n=3 (p=0.068) result on cross-reference target tokens by running
5 seeds with full continual zero-replay/zero-drift auction training (`full_warm`,
`delta_eh_shU32_hb_r8`, and `joint_oracle`) under the EXACT frozen `locked_config.json`
calibrated strictly on `real_v2048_T128` probe split (zero-shot transfer!).

Also tests BOTH:
  - Cross-reference entity-slot NLL & Top-1 accuracy (shared vs isolated vs shareL0 vs L0-HeadGate!)
  - Cross-reference NON-ref Span-2 loss (verifying L0-HeadGate cuts diffuse prefix noise!)
  - Pure-stream warm & cold false-switch rate
  - Same-domain entity copying accuracy (confirming Stage-0 formed induction circuits!)
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy import stats

from core.paths import results_dir
from experiments.exp8a_span_kv_handoff.cross_ref_data import load_or_build_cross_ref_dataset
from diagnostics.diag_crossref_induction import _build_same_domain_ref_sets
from experiments.exp4_real_text_emb_ln.exp4_variants import Exp4RunConfig
from core.flops import ModelConfig
from experiments.exp8a_span_kv_handoff.run_exp8a import load_benchmark, train_baseline_model, train_modular_model
from tracks.track_b_kv_handoff.run_track_b import _eval_tensor_policy, _primary_dom_owner
from experiments.exp8a_span_kv_handoff.span_kv_handoff import extract_region_view


OUT_DIR = results_dir('track_b_kv_handoff')
EXP8A_DIR = results_dir('exp8a_span_kv_handoff')
CKPT_DIR = OUT_DIR / "ckpts"


def _agg(vals: List[float]) -> Dict[str, Any]:
    a = np.array([v for v in vals if v is not None and not math.isnan(v)], dtype=np.float64)
    if a.size == 0:
        return {"mean": None, "sd": None, "ci95": None}
    sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
    ci = float(stats.t.ppf(0.975, a.size - 1) * sd / math.sqrt(a.size)) if a.size > 1 else 0.0
    return {"mean": float(a.mean()), "sd": sd, "ci95": ci, "values": a.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=["full_warm", "delta_eh_shU32_hb_r8", "joint_oracle"])
    ap.add_argument("--steps-per-stage", type=int, default=400)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", type=str, default="track_b_xref400_5seed")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    locked = json.loads((OUT_DIR / "locked_config.json").read_text())
    hm, cu = locked["hmm"], locked["cusum"]
    gm = float(locked["l0_head_gate"]["gate_margin"])

    bundle, sc, tcfg, model_cfg = load_benchmark("cross_ref", EXP8A_DIR)
    same_sets = _build_same_domain_ref_sets(bundle, n_per_dom=192)
    out_json = OUT_DIR / f"{args.tag}.json"
    data = json.loads(out_json.read_text()) if out_json.exists() else {"locked_config": locked, "args": vars(args), "runs": []}
    done = {(r["model"], int(r["seed"])) for r in data["runs"]}

    pure_seqs = torch.cat([bundle["test_tokens"][d] for d in range(4)], dim=0)
    p_d1 = np.concatenate([np.full(bundle["test_tokens"].shape[1], d, dtype=np.int64) for d in range(4)])
    pure_doms = np.broadcast_to(p_d1[:, None], (pure_seqs.shape[0], 64)).copy()

    def build_pols(is_base: bool) -> List[tuple]:
        if is_base:
            return [("dense", {"router": "dense"})]
        return [
            ("seq_top1", {"router": "seq_top1", "unigram_nll": bundle["unigram_nll"]}),
            ("seq_top2_gap_m2.5", {"router": "seq_top2_gap", "unigram_nll": bundle["unigram_nll"], "adaptive_margin": 2.5}),
            ("old_excess_cusum_T8_sh", {"router": "cusum", "kappa": 0.5, "threshold": 8.0, "adv_clip": 4.0, "early_steps": 4, "early_thresh_mult": 0.5, "score_mode": "excess", "kv_mode": "shared"}),
            ("locked_cusum_shared", {"router": "cusum", **cu, "kv_mode": "shared"}),
            ("locked_cusum_isolated", {"router": "cusum", **cu, "kv_mode": "isolated"}),
            ("locked_cusum_l0hg", {"router": "cusum", **cu, "kv_mode": "l0_head_gate", "gate_margin": gm}),
            ("locked_hmm_shared", {"router": "hmm", **hm, "kv_mode": "shared"}),
            ("locked_hmm_isolated", {"router": "hmm", **hm, "kv_mode": "isolated"}),
            ("locked_hmm_l0hg", {"router": "hmm", **hm, "kv_mode": "l0_head_gate", "gate_margin": gm}),
            ("oracle_shared", {"router": "oracle", "kv_mode": "shared"}),
            ("oracle_isolated", {"router": "oracle", "kv_mode": "isolated"}),
            ("oracle_shareL0", {"router": "oracle", "kv_mode": "shareL0_only"}),
            ("oracle_l0hg", {"router": "oracle", "kv_mode": "l0_head_gate", "gate_margin": gm}),
        ]

    print(f"=== cross_ref (st={args.steps_per_stage}, seeds={args.seeds}, chance_nll={bundle['xref_chance_nll']:.3f}, chance_acc={bundle['xref_chance_acc']*100:.2f}%) ===", flush=True)
    for seed in args.seeds:
        for mname in args.models:
            if (mname, int(seed)) in done:
                print(f"  seed={seed} model={mname:<22} | SKIP", flush=True)
                continue
            rcfg = Exp4RunConfig(scenario=sc, method="auction_full_eh_ln", seed=seed, batch_size=32, steps_per_stage=args.steps_per_stage, lr_lm=3e-3, **tcfg)
            ckpt_p = CKPT_DIR / f"cross_ref_{mname}_st{args.steps_per_stage}_s{seed}.pt"
            is_base = mname == "joint_oracle"
            if ckpt_p.exists():
                ck = torch.load(ckpt_p, map_location="cpu")
                model, trackers, dom_owner, meta = ck["model"], ck["trackers"], ck["dom_owner"], ck["meta"]
                print(f"  seed={seed} model={mname:<22} | LOADED ckpt", flush=True)
            else:
                if is_base:
                    model, trackers, dom_owner, meta = train_baseline_model(bundle, model_cfg, mname, rcfg)
                else:
                    model, trackers, dom_owner, meta = train_modular_model(bundle, model_cfg, mname, rcfg, skip_ood_lm=True)
                torch.save({"model": model, "trackers": trackers, "dom_owner": dom_owner, "meta": meta}, ckpt_p)
                print(
                    f"  seed={seed} model={mname:<22} | reg={meta['n_regions']} parents={meta['parent_ids']} "
                    f"NMI={meta['final_nmi']:.3f} drift={meta['max_frozen_drift_all']:.1e} ({meta['wall_sec']:.1f}s)",
                    flush=True,
                )
            if trackers is not None:
                dom_owner = _primary_dom_owner(trackers, bundle["probe_tokens"])
            views = None if is_base else [extract_region_view(model, e) for e in range(model.n_regions)]

            # Same-domain induction check
            same_acc = []
            for d in range(4):
                sd_doms = np.full((same_sets[d]["seqs"].shape[0], 64), d, dtype=np.int64)
                pol_sd = {"router": "dense"} if is_base else {"router": "oracle", "kv_mode": "shared"}
                rsd = _eval_tensor_policy(model, views, pol_sd, same_sets[d]["seqs"], trackers, dom_owner, rcfg.ood_gamma, rcfg.ood_margin, tok_doms=sd_doms, ref_mask=same_sets[d]["ref_mask"], batch_size=64)
                same_acc.append(rsd["ref_top1_acc"])
            print(f"    same-domain entity acc = {[round(100*x, 1) for x in same_acc]}", flush=True)

            pol_res = []
            for pname, pcfg in build_pols(is_base):
                pw = _eval_tensor_policy(model, views, pcfg, pure_seqs, trackers, dom_owner, rcfg.ood_gamma, rcfg.ood_margin, tok_doms=pure_doms, init_warm=True, batch_size=64)
                per_p = {}
                for pk, pobj in bundle["cross_ref_sets"].items():
                    swl = [pobj["switch_pts"] for _ in range(pobj["seqs"].shape[0])]
                    per_p[pk] = _eval_tensor_policy(
                        model, views, pcfg, pobj["seqs"], trackers, dom_owner, rcfg.ood_gamma, rcfg.ood_margin,
                        tok_doms=pobj["tok_doms"], ref_mask=pobj["ref_mask"], sw_pts_list=swl, init_warm=True, batch_size=64,
                    )
                xr = {
                    "mean_loss": float(np.mean([v["mean_loss"] for v in per_p.values()])),
                    "ref_loss": float(np.mean([v["ref_loss"] for v in per_p.values()])),
                    "ref_top1_acc": float(np.mean([v["ref_top1_acc"] for v in per_p.values()])),
                    "nonref_post_sw_loss": float(np.mean([v["nonref_post_sw_loss"] for v in per_p.values()])),
                    "switch_recall": float(np.mean([v["switch_recall"] for v in per_p.values()])),
                    "switch_lag_mean": float(np.nanmean([v["switch_lag_mean"] for v in per_p.values()]))
                    if any(not math.isnan(v["switch_lag_mean"]) for v in per_p.values()) else None,
                    "total_flop_ratio": float(np.mean([v["total_flop_ratio"] for v in per_p.values()])),
                    "per_pair": {k: {"ref_loss": v["ref_loss"], "ref_top1_acc": v["ref_top1_acc"]} for k, v in per_p.items()},
                }
                print(
                    f"    {pname:<24} | pW={pw['mean_loss']:.3f}(fsw={pw['false_switch_rate']*100:4.1f}%) "
                    f"| xr_all={xr['mean_loss']:.3f} xr_nr={xr['nonref_post_sw_loss']:.3f} "
                    f"| REF={xr['ref_loss']:.3f} ({xr['ref_top1_acc']*100:5.1f}%) "
                    f"| lag={xr['switch_lag_mean'] if xr['switch_lag_mean'] is not None else -1:4.2f} fl={xr['total_flop_ratio']:.3f}x",
                    flush=True,
                )
                pol_res.append({"policy": pname, "pure_warm": pw, "cross_ref": xr})

            data["runs"].append({"model": mname, "seed": int(seed), "dom_owner": {str(k): int(v) for k, v in dom_owner.items()}, "same_dom_acc": same_acc, "train_meta": meta, "policies": pol_res})
            done.add((mname, int(seed)))
            out_json.write_text(json.dumps(data, indent=2))

    # Build statistical summary
    summary: Dict[str, Any] = {"models": {}}
    for m in args.models:
        mruns = [r for r in data["runs"] if r["model"] == m]
        if not mruns:
            continue
        pnames = [p["policy"] for p in mruns[0]["policies"]]
        ms: Dict[str, Any] = {"n_seeds": len(mruns), "same_dom_acc_mean": np.mean([r["same_dom_acc"] for r in mruns], axis=0).tolist(), "policies": {}}
        for pn in pnames:
            prs = [next(x for x in r["policies"] if x["policy"] == pn) for r in mruns]
            ms["policies"][pn] = {
                "pure_warm_loss": _agg([x["pure_warm"]["mean_loss"] for x in prs]),
                "pure_warm_fsw": _agg([x["pure_warm"]["false_switch_rate"] for x in prs]),
                "xr_mean_loss": _agg([x["cross_ref"]["mean_loss"] for x in prs]),
                "xr_ref_loss": _agg([x["cross_ref"]["ref_loss"] for x in prs]),
                "xr_ref_acc": _agg([x["cross_ref"]["ref_top1_acc"] for x in prs]),
                "xr_nonref_loss": _agg([x["cross_ref"]["nonref_post_sw_loss"] for x in prs]),
                "xr_lag": _agg([x["cross_ref"]["switch_lag_mean"] for x in prs]),
                "xr_flops": _agg([x["cross_ref"]["total_flop_ratio"] for x in prs]),
            }
        if "locked_hmm_l0hg" in ms["policies"]:
            paired = {}
            def pt(pa, pb, fn, lbl):
                va = [fn(next(x for x in r["policies"] if x["policy"] == pa)) for r in mruns]
                vb = [fn(next(x for x in r["policies"] if x["policy"] == pb)) for r in mruns]
                da = np.array(va) - np.array(vb)
                t_s, p_t = stats.ttest_rel(va, vb) if len(va) > 1 and da.std() > 0 else (0.0, 1.0)
                p_w = float(stats.wilcoxon(da).pvalue) if len(da) >= 5 and np.any(da != 0) else None
                paired[lbl] = {"diff_mean": float(da.mean()), "diff_sd": float(da.std(ddof=1)) if len(da)>1 else 0.0, "p_ttest": float(p_t), "p_wilcoxon": p_w}
            pt("locked_hmm_l0hg", "locked_hmm_isolated", lambda p: p["cross_ref"]["ref_loss"], "hmm_l0hg_vs_iso_ref")
            pt("locked_hmm_shared", "locked_hmm_isolated", lambda p: p["cross_ref"]["ref_loss"], "hmm_sh_vs_iso_ref")
            pt("locked_cusum_l0hg", "locked_cusum_isolated", lambda p: p["cross_ref"]["ref_loss"], "cusum_l0hg_vs_iso_ref")
            pt("oracle_l0hg", "oracle_isolated", lambda p: p["cross_ref"]["ref_loss"], "or_l0hg_vs_iso_ref")
            pt("oracle_shared", "oracle_isolated", lambda p: p["cross_ref"]["ref_loss"], "or_sh_vs_iso_ref")
            pt("locked_hmm_l0hg", "locked_hmm_shared", lambda p: p["cross_ref"]["ref_loss"], "hmm_l0hg_vs_sh_ref")
            pt("locked_hmm_l0hg", "seq_top1", lambda p: p["cross_ref"]["mean_loss"], "hmm_l0hg_vs_top1_all")
            pt("oracle_l0hg", "oracle_isolated", lambda p: p["cross_ref"]["nonref_post_sw_loss"], "or_l0hg_vs_iso_nr")
            ms["paired_tests"] = paired
        summary["models"][m] = ms
    sp = OUT_DIR / f"{args.tag}_summary.json"
    sp.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_json}\nSummary -> {sp}", flush=True)


if __name__ == "__main__":
    main()
