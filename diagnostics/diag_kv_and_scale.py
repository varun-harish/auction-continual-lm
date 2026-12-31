"""
Fast Track B Diagnostic 2 (reuses cached diag1 checkpoints):
  1. Trains & caches diag1_crossref400_fullwarm_s0.pt (V=219, steps=400).
  2. Full mechanistic KV audit (K/V norms, cross mass, ref vs nonref logit gaps) +
     zero-retraining KV gate sweep (cross_bias, layer_isolate, rms_match, topk, peak-gap gate).
  3. Fast pure-routing Pareto sweep on BOTH real_v2048 and overlap_hard (testing warm-stream
     true false-switch rate, cold-start post-burnin FSW, unclipped/high-clip RAW LLR CUSUM,
     and HMM/Hamilton filter, plus exact FLOP-free cumulative-prefix init).
  4. Fast CPU wall-time benchmark for scaled architectures (T=128/256, d=128/192, L=4/6).
"""

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from core.paths import results_dir
from experiments.exp8a_span_kv_handoff.cross_ref_data import load_or_build_cross_ref_dataset
from diagnostics.diag_crossref_induction import _train_oracle_routed
from diagnostics.diag_router_and_kv import (
    _route_cusum_raw,
    _route_hmm_hamilton,
    _switch_metrics,
    forward_span_kv_ablate,
    part_c_walltime_bench,
)
from core.flops import ModelConfig
from experiments.exp8a_span_kv_handoff.run_exp8a import load_benchmark
from experiments.exp8a_span_kv_handoff.span_kv_handoff import _per_token_tracker_scores, build_mixed_eval_suite, extract_region_view


OUT_DIR = results_dir('track_b_kv_handoff')
SRC_DIR = results_dir('exp8a_span_kv_handoff')


def run_router_pareto() -> Dict[str, Any]:
    print("=== FAST ROUTER PARETO (RAW LLR, Clip, Warm-Stream vs Cold-Start) ===", flush=True)
    res: Dict[str, Any] = {}
    for bm in ("real_v2048", "overlap_hard"):
        ck = torch.load(OUT_DIR / f"diag1_{bm}_fullwarm_s0.pt", map_location="cpu")
        trackers, dom_owner = ck["trackers"], ck["dom_owner"]
        bundle, sc, tcfg, mcfg = load_benchmark(bm, SRC_DIR)
        T = bundle["test_tokens"].shape[2] - 1
        pure_seqs = torch.cat([bundle["test_tokens"][d] for d in range(4)], dim=0)
        pure_doms_1d = np.concatenate([np.full(bundle["test_tokens"].shape[1], d, dtype=np.int64) for d in range(4)])
        pure_doms = np.broadcast_to(pure_doms_1d[:, None], (pure_seqs.shape[0], T)).copy()
        own = np.array([dom_owner[int(d)] for d in pure_doms_1d])

        mixed = build_mixed_eval_suite(bundle["test_tokens"], bundle["unigram_nll"], n_per_pair=64, n_inter4=192, seed=20260)
        c2_seqs = torch.cat([v["seqs"] for v in mixed["concat2"].values()], dim=0)
        c2_doms = np.concatenate([v["tok_doms"] for v in mixed["concat2"].values()], axis=0)
        i4q_seqs = mixed["inter4_quad"]["seqs"]
        i4q_doms = mixed["inter4_quad"]["tok_doms"]

        bp, up = _per_token_tracker_scores(trackers, pure_seqs[:, :-1].numpy(), score_mode="raw")
        bc, uc = _per_token_tracker_scores(trackers, c2_seqs[:, :-1].numpy(), score_mode="raw")
        bq, uq = _per_token_tracker_scores(trackers, i4q_seqs[:, :-1].numpy(), score_mode="raw")

        # Also test warm-stream (prior already locked at true owner A at t=0, simulating mid-document stream!)
        up_warm = np.full_like(up, -1e6); up_warm[np.arange(len(own)), own] = 0.0
        c2_own0 = np.array([dom_owner[int(d)] for d in c2_doms[:, 0]])
        uc_warm = np.full_like(uc, -1e6); uc_warm[np.arange(len(c2_own0)), c2_own0] = 0.0
        q_own0 = np.array([dom_owner[int(d)] for d in i4q_doms[:, 0]])
        uq_warm = np.full_like(uq, -1e6); uq_warm[np.arange(len(q_own0)), q_own0] = 0.0

        print(f"\n[{bm}] Warm-stream (known t=0 owner) & Cold-start (unigram t=0) comparison:", flush=True)
        print(f"  {'policy':<24} | {'WARM fsw':>8} {'p_acc':>6} {'c2_rec':>6} {'lag':>5} {'i4_acc':>6} | {'COLD p8':>7} {'p_acc':>6} {'c2_rec':>6} {'lag':>5}", flush=True)

        configs = [
            ("raw_W8_h0.5", lambda b, u: None),  # skip sliding in helper; use CUSUM/HMM below
            ("cusum_k0.5_T8_c4",  lambda b, u: _route_cusum_raw(None, b, u, 0.5, 8.0, 4.0)),
            ("cusum_k0.5_T12_c4", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 12.0, 4.0)),
            ("cusum_k0.5_T16_c4", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 16.0, 4.0)),
            ("cusum_k0.5_T16_c6", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 16.0, 6.0)),
            ("cusum_k0.5_T20_c6", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 20.0, 6.0)),
            ("cusum_k0.5_T24_c6", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 24.0, 6.0)),
            ("cusum_k0.5_T20_c8", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 20.0, 8.0)),
            ("cusum_k0.5_T24_c8", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 24.0, 8.0)),
            ("cusum_k0.5_T24_inf", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 24.0, 0.0)),
            ("cusum_k0.5_T30_inf", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 30.0, 0.0)),
            ("cusum_k1.0_T16_c6", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 16.0, 6.0)),
            ("cusum_k1.0_T20_c6", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 20.0, 6.0)),
            ("cusum_k1.0_T20_c8", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 20.0, 8.0)),
            ("cusum_k1.0_T24_c8", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 24.0, 8.0)),
            ("cusum_k1.0_T18_c5", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 18.0, 5.0)),
            ("cusum_k1.0_T22_c5", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 22.0, 5.0)),
            ("cusum_k1.0_T20_inf", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 20.0, 0.0)),
            ("cusum_k1.0_T26_inf", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 26.0, 0.0)),
            ("cusum_k1.5_T16_c6", lambda b, u: _route_cusum_raw(None, b, u, 1.5, 16.0, 6.0)),
            ("cusum_k1.5_T20_c8", lambda b, u: _route_cusum_raw(None, b, u, 1.5, 20.0, 8.0)),
            ("cusum_k1.5_T18_inf", lambda b, u: _route_cusum_raw(None, b, u, 1.5, 18.0, 0.0)),
            ("cusum_k2.0_T16_inf", lambda b, u: _route_cusum_raw(None, b, u, 2.0, 16.0, 0.0)),
            ("cusum_k2.0_T20_inf", lambda b, u: _route_cusum_raw(None, b, u, 2.0, 20.0, 0.0)),
            ("hmm_e1e-6_t1_c6", lambda b, u: _route_hmm_hamilton(b, u, 1e-6, 1.0, 6.0, 0.0)),
            ("hmm_e1e-8_t1_c6", lambda b, u: _route_hmm_hamilton(b, u, 1e-8, 1.0, 6.0, 0.0)),
            ("hmm_e1e-10_t1_c6", lambda b, u: _route_hmm_hamilton(b, u, 1e-10, 1.0, 6.0, 0.0)),
            ("hmm_e1e-10_t1_c8", lambda b, u: _route_hmm_hamilton(b, u, 1e-10, 1.0, 8.0, 0.0)),
            ("hmm_e1e-12_t1_c8", lambda b, u: _route_hmm_hamilton(b, u, 1e-12, 1.0, 8.0, 0.0)),
            ("hmm_e1e-8_t1_c8_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-8, 1.0, 8.0, 0.9)),
            ("hmm_e1e-10_t1_c8_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-10, 1.0, 8.0, 0.9)),
            ("hmm_e1e-12_t1_c0_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-12, 1.0, 0.0, 0.9)),
            ("hmm_e1e-14_t1_c0_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-14, 1.0, 0.0, 0.9)),
            ("hmm_e1e-16_t1_c0_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-16, 1.0, 0.0, 0.9)),
        ]
        bm_d = {}
        for name, fn in configs:
            if name.startswith("raw_W"):
                continue
            rpw = fn(bp, up_warm); rcw = fn(bc, uc_warm); rqw = fn(bq, uq_warm)
            mpw = _switch_metrics(rpw, pure_doms, dom_owner, [])
            mcw = _switch_metrics(rcw, c2_doms, dom_owner, [32])
            mqw = _switch_metrics(rqw, i4q_doms, dom_owner, [16, 32, 48])

            rpc = fn(bp, up); rcc = fn(bc, uc)
            mpc = _switch_metrics(rpc, pure_doms, dom_owner, [])
            mcc = _switch_metrics(rcc, c2_doms, dom_owner, [32])
            print(
                f"  {name:<24} | {mpw['fsw_any']*100:7.2f}% {mpw['tok_acc']*100:5.1f}% {mcw['recall']*100:5.1f}% {mcw['lag']:5.2f} {mqw['tok_acc']*100:5.1f}% "
                f"| {mpc['fsw_p8']*100:6.1f}% {mpc['tok_acc']*100:5.1f}% {mcc['recall']*100:5.1f}% {mcc['lag']:5.2f}",
                flush=True,
            )
            bm_d[name] = {"warm_pure": mpw, "warm_c2": mcw, "warm_i4q": mqw, "cold_pure": mpc, "cold_c2": mcc}
        res[bm] = bm_d
    return res


def run_kv_audit() -> Dict[str, Any]:
    print("\n=== MECHANISTIC KV POLLUTION VS CROSS-REF AUDIT (Flaw 2) ===", flush=True)
    datasets = {}
    for bm in ("real_v2048", "overlap_hard"):
        ck = torch.load(OUT_DIR / f"diag1_{bm}_fullwarm_s0.pt", map_location="cpu")
        model, dom_owner = ck["model"], ck["dom_owner"]
        views = [extract_region_view(model, e) for e in range(model.n_regions)]
        bundle, _, _, _ = load_benchmark(bm, SRC_DIR)
        mixed = build_mixed_eval_suite(bundle["test_tokens"], bundle["unigram_nll"], n_per_pair=32, n_inter4=64, seed=20260)
        seqs = torch.cat([v["seqs"] for v in mixed["concat2"].values()], dim=0)  # 192 seqs
        doms = np.concatenate([v["tok_doms"] for v in mixed["concat2"].values()], axis=0)
        r_t = torch.empty_like(torch.from_numpy(doms)).long()
        for d, r in dom_owner.items():
            r_t[torch.from_numpy(doms == d)] = r
        datasets[bm] = (model, views, seqs, r_t, None)

    bundle_xr = load_or_build_cross_ref_dataset(str(SRC_DIR / "data_cache"))
    cfg_xr = ModelConfig(vocab_size=int(bundle_xr["vocab_size"]), seq_len=64, n_layers=3, d_model=64, n_heads=4, d_ff=256)
    ckpt_xr = OUT_DIR / "diag1_crossref400_fullwarm_s0.pt"
    if ckpt_xr.exists():
        model_xr = torch.load(ckpt_xr, map_location="cpu")
        print(f"Loaded cached {ckpt_xr.name}", flush=True)
    else:
        t0 = time.time()
        print("Training cross_ref steps=400 seed=0...", flush=True)
        model_xr = _train_oracle_routed(bundle_xr, cfg_xr, "full_warm", steps_per_stage=400, seed=0)
        torch.save(model_xr, ckpt_xr)
        print(f"  done in {time.time()-t0:.1f}s", flush=True)
    views_xr = [extract_region_view(model_xr, e) for e in range(model_xr.n_regions)]
    xr_seqs, xr_r, xr_rm = [], [], []
    for key, obj in bundle_xr["cross_ref_sets"].items():
        a, b = obj["pair"]
        sq = obj["seqs"][:48]  # 288 total
        rt = torch.empty((sq.shape[0], 64), dtype=torch.long)
        rt[:, :32] = a; rt[:, 32:] = b
        xr_seqs.append(sq); xr_r.append(rt); xr_rm.append(obj["ref_mask"][:48])
    datasets["cross_ref_400"] = (model_xr, views_xr, torch.cat(xr_seqs, dim=0), torch.cat(xr_r, dim=0), np.concatenate(xr_rm, axis=0))

    stats_out = {}
    for name, (model, views, seqs, r_t, rm) in datasets.items():
        print(f"\n[{name}] Per-layer/head KV & attention stats:", flush=True)
        _, _, st = forward_span_kv_ablate(model, seqs, r_t, views, return_stats=True, ref_mask=rm)
        stats_out[name] = st
        for ls in st["layers"]:
            cm_s = [round(x, 3) for x in ls["cross_mass_all_s2"]]
            lg_s = [round(x, 2) for x in ls["logit_gap_all_s2"]]
            extra = ""
            if "cross_mass_ref" in ls:
                extra = (
                    f"\n       REF    mass={[round(x,3) for x in ls['cross_mass_ref']]} gap={[round(x,2) for x in ls['logit_gap_ref']]}"
                    f"\n       NONREF mass={[round(x,3) for x in ls['cross_mass_nonref']]} gap={[round(x,2) for x in ls['logit_gap_nonref']]}"
                )
            print(f"  L{ls['layer']}: Knorm {ls['k_norm_s1']:.2f}/{ls['k_norm_s2']:.2f} Vnorm {ls['v_norm_s1']:.2f}/{ls['v_norm_s2']:.2f} | mass={cm_s} gap={lg_s}{extra}", flush=True)

    configs = [
        ("shared", {}),
        ("isolated", {"layer_isolate": (0, 1, 2)}),
        ("iso_L0", {"layer_isolate": (0,)}),
        ("iso_L0_L1", {"layer_isolate": (0, 1)}),
        ("iso_L2", {"layer_isolate": (2,)}),
        ("iso_L1_L2", {"layer_isolate": (1, 2)}),
        ("bias_1.0", {"cross_bias": 1.0}),
        ("bias_1.5", {"cross_bias": 1.5}),
        ("bias_2.0", {"cross_bias": 2.0}),
        ("bias_2.5", {"cross_bias": 2.5}),
        ("bias_3.0", {"cross_bias": 3.0}),
        ("bias_4.0", {"cross_bias": 4.0}),
        ("bias_5.0", {"cross_bias": 5.0}),
        ("rms_match", {"rms_match_cross_kv": True}),
        ("rms_match_b2.0", {"rms_match_cross_kv": True, "cross_bias": 2.0}),
        ("topk_1", {"cross_topk": 1}),
        ("topk_2", {"cross_topk": 2}),
        ("topk_1_b2.0", {"cross_topk": 1, "cross_bias": 2.0}),
        ("topk_1_b3.0", {"cross_topk": 1, "cross_bias": 3.0}),
        ("topk_1_b4.0", {"cross_topk": 1, "cross_bias": 4.0}),
        ("gate_hard_m0.0", {"cross_gate_margin": 0.0, "cross_gate_temp": 0.0}),
        ("gate_hard_m0.5", {"cross_gate_margin": 0.5, "cross_gate_temp": 0.0}),
        ("gate_hard_m1.0", {"cross_gate_margin": 1.0, "cross_gate_temp": 0.0}),
        ("gate_hard_m1.5", {"cross_gate_margin": 1.5, "cross_gate_temp": 0.0}),
        ("gate_hard_m2.0", {"cross_gate_margin": 2.0, "cross_gate_temp": 0.0}),
        ("gate_soft_m1.0_t2", {"cross_gate_margin": 1.0, "cross_gate_temp": 2.0}),
        ("gate_soft_m1.5_t2", {"cross_gate_margin": 1.5, "cross_gate_temp": 2.0}),
        ("gate_soft_m2.0_t2", {"cross_gate_margin": 2.0, "cross_gate_temp": 2.0}),
        ("gate_L0iso_b1.5", {"layer_isolate": (0,), "cross_bias": 1.5}),
        ("gate_L0iso_b2.5", {"layer_isolate": (0,), "cross_bias": 2.5}),
        ("gate_L0iso_top1_b2", {"layer_isolate": (0,), "cross_topk": 1, "cross_bias": 2.0}),
        ("gate_L0iso_g0.5", {"layer_isolate": (0,), "cross_gate_margin": 0.5, "cross_gate_temp": 0.0}),
        ("gate_L0iso_g1.0", {"layer_isolate": (0,), "cross_gate_margin": 1.0, "cross_gate_temp": 0.0}),
        ("gate_L0iso_g1.5", {"layer_isolate": (0,), "cross_gate_margin": 1.5, "cross_gate_temp": 0.0}),
        ("gate_L01iso_b1.0", {"layer_isolate": (0, 1), "cross_bias": 1.0}),
        ("gate_L01iso_b2.0", {"layer_isolate": (0, 1), "cross_bias": 2.0}),
        ("gate_L01iso_top1_g0.5", {"layer_isolate": (0, 1), "cross_topk": 1, "cross_gate_margin": 0.5, "cross_gate_temp": 0.0}),
    ]
    print("\n--- Zero-retraining KV handoff gate sweep ---", flush=True)
    print(f"{'policy':<22} | {'real_c2':>8} {'ovlp_c2':>8} | {'xr_all':>7} {'xr_nonr':>7} {'xr_ref':>7} {'xr_acc':>6}", flush=True)
    sweep_res = {}
    for cname, kw in configs:
        vals = {}
        for name, (model, views, seqs, r_t, rm) in datasets.items():
            N = seqs.shape[0]
            sum_l, sum_ref, sum_nonr, cnt_ref, cnt_nonr, hits = 0.0, 0.0, 0.0, 0, 0, 0
            for s in range(0, N, 64):
                lt, lg, _ = forward_span_kv_ablate(model, seqs[s:s+64], r_t[s:s+64], views, **kw)
                lt_np = lt.numpy()
                sum_l += float(lt_np.mean(axis=1).sum())
                if rm is not None:
                    rm_b = rm[s:s+64]
                    s2_nonr = np.zeros_like(rm_b)
                    s2_nonr[:, 32:] = ~rm_b[:, 32:]
                    sum_ref += float(lt_np[rm_b].sum()); cnt_ref += int(rm_b.sum())
                    sum_nonr += float(lt_np[s2_nonr].sum()); cnt_nonr += int(s2_nonr.sum())
                    preds = lg.argmax(dim=-1).numpy()
                    yb = seqs[s:s+64, 1:].numpy()
                    hits += int((preds[rm_b] == yb[rm_b]).sum())
            vals[name] = {
                "loss": sum_l / N,
                "ref_loss": sum_ref / cnt_ref if cnt_ref else None,
                "nonref_s2_loss": sum_nonr / cnt_nonr if cnt_nonr else None,
                "ref_acc": float(hits) / cnt_ref if cnt_ref else None,
            }
        sweep_res[cname] = vals
        xr = vals["cross_ref_400"]
        print(
            f"{cname:<22} | {vals['real_v2048']['loss']:8.4f} {vals['overlap_hard']['loss']:8.4f} "
            f"| {xr['loss']:7.4f} {xr['nonref_s2_loss']:7.4f} {xr['ref_loss']:7.3f} {xr['ref_acc']*100:5.1f}%",
            flush=True,
        )
    return {"stats": stats_out, "sweep": sweep_res}


def main() -> None:
    torch.set_num_threads(4)
    out = {
        "router_pareto": run_router_pareto(),
        "kv_audit": run_kv_audit(),
        "walltime": part_c_walltime_bench(),
    }
    p = OUT_DIR / "diag2_results.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {p}", flush=True)


if __name__ == "__main__":
    main()
