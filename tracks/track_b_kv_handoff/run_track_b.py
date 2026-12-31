"""
Track B Master Experiment Runner:
  Phase 'calibrate' : Builds real_v2048_T128 (and cross_ref_v2_T128), trains seed-0
                      full_warm on real_v2048_T128, verifies invariants, locks ALL
                      router + L0-HeadGate hyperparameters strictly on disjoint `probe`
                      (calib) split, and saves `locked_config.json`.
  Phase 'eval'      : Evaluates the FROZEN `locked_config.json` across 5 seeds on:
                        - real_v2048_T128 (L=4, d=128, T=128, V=2048) + real_doc_code_T128
                        - overlap_hard    (L=3, d=64,  T=64,  V=512)  [zero-shot transfer]
                        - cross_ref_v2    (L=4, d=128, T=128, 2-record + A->B->C multi-switch)
                      with checkpoints, exact FLOPs, aligned boundary curves, and paired CIs.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from core.paths import results_dir
from tracks.track_b_kv_handoff.cross_ref_v2 import load_or_build_cross_ref_v2
from experiments.exp4_real_text_emb_ln.exp4_variants import Exp4RunConfig, _score_bids
from core.flops import ModelConfig, bidder_forward_flops_per_seq, gpt_forward_flops_per_seq
from experiments.exp8a_span_kv_handoff.run_exp8a import load_benchmark, train_baseline_model, train_modular_model
from experiments.exp8a_span_kv_handoff.span_kv_handoff import (
    _per_token_tracker_scores,
    extract_region_view,
    forward_seq_top2_gap,
    route_oracle_spans,
)
from tracks.track_b_kv_handoff.track_b_data import build_realistic_mixed_suite, load_or_build_real_T128
from tracks.track_b_kv_handoff.track_b_routing import (
    forward_span_selective,
    route_cusum_v2,
    route_hmm_hamilton,
    route_sliding_v2,
    verify_track_b_invariants,
)


OUT_DIR = results_dir('track_b_kv_handoff')
EXP8A_DIR = results_dir('exp8a_span_kv_handoff')
CKPT_DIR = OUT_DIR / "ckpts"


def _real_T128_tracker_cfg() -> Dict[str, Any]:
    return dict(
        tracker_type="preq_adapt_bigram",
        bigram_buckets=262141,
        bigram_alpha=2.0,
        warmup_seqs=64,
        purify_until_seqs=192,
        buf_capacity=192,
        min_buf=32,
        min_coherent=16,
        min_mi_gain=0.25,
        ood_gamma=4.0,
        ood_margin=0.50,
        spawn_dist_thresh=1.50,
        spawn_loss_thresh=1.40,
        spawn_cooldown=45,
    )


def _xref_v2_tracker_cfg() -> Dict[str, Any]:
    return dict(
        tracker_type="hashed_bigram",
        bigram_buckets=32749,
        bigram_alpha=2.0,
        warmup_seqs=64,
        purify_until_seqs=192,
        buf_capacity=128,
        min_buf=32,
        min_coherent=16,
        min_mi_gain=0.50,
        ood_gamma=4.0,
        ood_margin=0.50,
        spawn_dist_thresh=1.50,
        spawn_loss_thresh=1.40,
        spawn_cooldown=45,
    )


def get_bm_spec(bm: str, steps_real: int = 120, steps_xref: int = 240, steps_ovlp: int = 120) -> Tuple[Dict[str, Any], str, Dict[str, Any], ModelConfig, int, int]:
    if bm == "real_v2048_T128":
        bundle = load_or_build_real_T128(str(OUT_DIR / "data_cache"))
        cfg = ModelConfig(vocab_size=int(bundle["vocab_size"]), seq_len=128, n_layers=4, d_model=128, n_heads=4, d_ff=512)
        return bundle, "sequential", _real_T128_tracker_cfg(), cfg, 16, steps_real
    if bm == "cross_ref_v2":
        bundle = load_or_build_cross_ref_v2(str(OUT_DIR / "data_cache"))
        cfg = ModelConfig(vocab_size=int(bundle["vocab_size"]), seq_len=128, n_layers=4, d_model=128, n_heads=4, d_ff=512)
        return bundle, "sequential", _xref_v2_tracker_cfg(), cfg, 16, steps_xref
    if bm == "overlap_hard":
        bundle, sc, tcfg, cfg = load_benchmark("overlap_hard", EXP8A_DIR)
        return bundle, sc, tcfg, cfg, 32, steps_ovlp
    raise ValueError(f"Unknown benchmark: {bm}")


def _primary_dom_owner(trackers: List[Any], probe_tokens: torch.Tensor) -> Dict[int, int]:
    """
    Assign each domain to its primary specialist region via lowest frozen-tracker
    bigram NLL on the disjoint probe split (immune to infant-bidder hijack when a
    heterogeneous domain like SQL spawns a tiny auxiliary sub-region).
    """
    return {
        d: int(np.argmin([float(tr.nll(probe_tokens[d, :, :-1]).mean().item()) for tr in trackers]))
        for d in range(4)
    }


def _switch_stats_var(
    r_np: np.ndarray,
    tok_doms: np.ndarray,
    dom_owner: Dict[int, int],
    sw_pts_list: List[List[int]],
    max_lag: int = 24,
) -> Dict[str, float]:
    B, T = r_np.shape
    target = np.empty_like(tok_doms)
    for d, r in dom_owner.items():
        target[tok_doms == d] = int(r)
    acc = float((r_np == target).mean())
    lags, hits, total = [], 0, 0
    for i, pts in enumerate(sw_pts_list):
        for sp in pts:
            if sp <= 0 or sp >= T:
                continue
            want, prev = target[i, sp], target[i, sp - 1]
            if want == prev:
                continue
            total += 1
            for off in range(0, min(max_lag, T - sp)):
                if r_np[i, sp + off] == want:
                    hits += 1
                    lags.append(off)
                    break
    sw_per_100 = float(100.0 * (r_np[:, 1:] != r_np[:, :-1]).sum(axis=1).mean() / max(1, T - 1))
    return {
        "tok_region_acc": acc,
        "switch_recall": float(hits) / total if total > 0 else 0.0,
        "switch_lag_mean": float(np.mean(lags)) if lags else float("nan"),
        "switches_per_100tok": sw_per_100,
    }


def _route_by_policy(
    x: torch.Tensor,
    pol: Dict[str, Any],
    trackers: Optional[List[Any]],
    tok_doms: Optional[np.ndarray],
    dom_owner: Dict[int, int],
    init_regions: Optional[np.ndarray] = None,
) -> Tuple[torch.Tensor, float]:
    rkind = pol["router"]
    if rkind == "oracle":
        assert tok_doms is not None
        return route_oracle_spans(tok_doms, dom_owner, device=x.device), 0.0
    assert trackers is not None
    if rkind == "hmm":
        return route_hmm_hamilton(
            x, trackers,
            p_switch=float(pol["p_switch"]),
            temp=float(pol.get("temp", 1.0)),
            llr_clip=float(pol.get("llr_clip", 0.0)),
            post_hyst=float(pol.get("post_hyst", 0.9)),
            score_mode=str(pol.get("score_mode", "raw")),
            init_regions=init_regions,
        )
    if rkind == "cusum":
        return route_cusum_v2(
            x, trackers,
            kappa=float(pol["kappa"]),
            threshold=float(pol["threshold"]),
            adv_clip=float(pol.get("adv_clip", 0.0)),
            early_steps=int(pol.get("early_steps", 0)),
            early_thresh_mult=float(pol.get("early_thresh_mult", 1.0)),
            score_mode=str(pol.get("score_mode", "raw")),
            init_regions=init_regions,
        )
    if rkind == "sliding":
        return route_sliding_v2(
            x, trackers,
            window=int(pol["window"]),
            hysteresis=float(pol["hysteresis"]),
            score_mode=str(pol.get("score_mode", "excess")),
            init_regions=init_regions,
        )
    raise ValueError(f"Unknown router: {rkind}")


@torch.no_grad()
def _eval_tensor_policy(
    model: Any,
    views: Optional[List[Any]],
    pol: Dict[str, Any],
    seqs: torch.Tensor,
    trackers: Optional[List[Any]],
    dom_owner: Dict[int, int],
    ood_gamma: float,
    ood_margin: float,
    tok_doms: Optional[np.ndarray] = None,
    ref_mask: Optional[np.ndarray] = None,
    sw_pts_list: Optional[List[List[int]]] = None,
    init_warm: bool = False,
    batch_size: int = 32,
    align_boundary: bool = False,
) -> Dict[str, Any]:
    """Evaluate one policy on one sequence tensor."""
    model.eval()
    N, S = seqs.shape
    T = S - 1
    cfg = model.cfg
    dense_1 = gpt_forward_flops_per_seq(cfg)
    rkind = pol["router"]
    kv_mode = pol.get("kv_mode", "shared")
    gm = float(pol.get("gate_margin", 0.0))
    st = float(pol.get("soft_temp", 0.0))

    sum_loss, sum_act, sum_ov = 0.0, 0.0, 0.0
    sum_ref_l, sum_ref_h, sum_ref_c = 0.0, 0, 0
    sum_nr_s2_l, sum_nr_s2_c = 0.0, 0
    n_any_sw, n_p4_sw, n_p8_sw, sum_sw, n_t2 = 0, 0, 0, 0.0, 0
    r_all = []
    # Optional boundary-aligned loss profile for delta_t in [-12, +24]
    pre_w, post_w = 12, 24
    aln_sum = np.zeros(pre_w + post_w + 1, dtype=np.float64)
    aln_cnt = np.zeros(pre_w + post_w + 1, dtype=np.float64)

    for s in range(0, N, batch_size):
        b = seqs[s : s + batch_size]
        x, y = b[:, :-1], b[:, 1:]
        B = b.shape[0]
        td_b = tok_doms[s : s + batch_size] if tok_doms is not None else None
        rm_b = ref_mask[s : s + batch_size] if ref_mask is not None else None
        sw_b = sw_pts_list[s : s + batch_size] if sw_pts_list is not None else None
        init_r = np.array([dom_owner[int(td_b[i, 0])] for i in range(B)], dtype=np.int64) if (init_warm and td_b is not None) else None

        if rkind == "dense":
            r0 = torch.zeros(B, dtype=torch.long)
            r_ids = torch.zeros((B, T), dtype=torch.long)
            h_in = model.tok_emb(x) + model.pos_emb(torch.arange(T).unsqueeze(0))
            for blk in model.blocks:
                h_in = blk(h_in, r0)
            logits = model.lm_head(model.ln_f(h_in))
            lt = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1), reduction="none").view(B, T)
            preds = logits.argmax(dim=-1).numpy() if rm_b is not None else None
            f_act, f_ov = float(B) * dense_1, 0.0
        elif rkind == "seq_top1":
            assert trackers is not None and views is not None
            bids, _, _ = _score_bids(model, trackers, x, pol["unigram_nll"], ood_gamma, ood_margin)
            r_seq = bids.argmax(dim=-1)
            r_ids = r_seq.unsqueeze(1).expand(B, T)
            lt, lg = forward_span_selective(model, b, r_ids, kv_mode="shared", return_logits=(rm_b is not None), views=views)
            preds = lg.argmax(dim=-1).numpy() if lg is not None else None
            f_act = float(B) * dense_1
            f_ov = float(B * model.n_regions) * (bidder_forward_flops_per_seq(cfg) + 10.0 * T)
        elif rkind == "seq_top2_gap":
            assert trackers is not None and views is not None
            bids, _, _ = _score_bids(model, trackers, x, pol["unigram_nll"], ood_gamma, ood_margin)
            lt, fired, f_act = forward_seq_top2_gap(
                model, b, bids, tau=0.5, adaptive_margin=float(pol.get("adaptive_margin", 2.5)), mix_mode="prob", views=views
            )
            n_t2 += int(fired.sum())
            r_ids = bids.argmax(dim=-1, keepdim=True).expand(B, T)
            preds = None
            if rm_b is not None:
                tv, ti = torch.topk(bids, k=2, dim=-1)
                w = F.softmax(tv / 0.5, dim=-1)
                u1 = (tv[:, 0] - tv[:, 1]) > float(pol.get("adaptive_margin", 2.5))
                if torch.any(u1):
                    w = w.clone(); w[u1, 0] = 1.0; w[u1, 1] = 0.0
                pa = torch.zeros((B, T, cfg.vocab_size), dtype=torch.float32)
                for e in range(model.n_regions):
                    we = torch.zeros(B, dtype=torch.float32)
                    for slot in range(2):
                        mk = (ti[:, slot] == e) & (w[:, slot] > 0.0)
                        if torch.any(mk):
                            we[mk] = we[mk] + w[mk, slot]
                    ms = we > 0.0
                    if torch.any(ms):
                        sb = b[ms]
                        sr = torch.full((sb.shape[0], T), e, dtype=torch.long)
                        _, lge = forward_span_selective(model, sb, sr, kv_mode="shared", return_logits=True, views=views)
                        pa[ms] += F.softmax(lge.float(), dim=-1) * we[ms].view(-1, 1, 1)
                preds = pa.argmax(dim=-1).numpy()
            f_ov = float(B * model.n_regions) * (bidder_forward_flops_per_seq(cfg) + 10.0 * T)
        else:
            assert views is not None
            r_ids, f_ov = _route_by_policy(x, pol, trackers, td_b, dom_owner, init_regions=init_r)
            lt, lg = forward_span_selective(
                model, b, r_ids, kv_mode=kv_mode, gate_margin=gm, soft_temp=st, return_logits=(rm_b is not None), views=views
            )
            preds = lg.argmax(dim=-1).numpy() if lg is not None else None
            f_act = float(B) * dense_1

        lt_np = lt.numpy()
        sum_loss += float(lt_np.mean(axis=1).sum())
        sum_act += f_act; sum_ov += f_ov
        r_np = r_ids.numpy(); r_all.append(r_np)
        swc = (r_np[:, 1:] != r_np[:, :-1]).sum(axis=1)
        n_any_sw += int((swc > 0).sum())
        if T > 4:
            n_p4_sw += int(((r_np[:, 4:] != r_np[:, 3:-1]).sum(axis=1) > 0).sum())
        if T > 8:
            n_p8_sw += int(((r_np[:, 8:] != r_np[:, 7:-1]).sum(axis=1) > 0).sum())
        sum_sw += float(swc.sum())

        if rm_b is not None:
            sum_ref_l += float(lt_np[rm_b].sum()); sum_ref_c += int(rm_b.sum())
            if preds is not None:
                sum_ref_h += int((preds[rm_b] == y.numpy()[rm_b]).sum())
            if sw_b is not None:
                for i in range(B):
                    sp_last = sw_b[i][-1]
                    nm = ~rm_b[i, sp_last:]
                    sum_nr_s2_l += float(lt_np[i, sp_last:][nm].sum())
                    sum_nr_s2_c += int(nm.sum())

        if align_boundary and sw_b is not None:
            for i in range(B):
                sp = sw_b[i][0]
                for off in range(-pre_w, post_w + 1):
                    t_i = sp + off
                    if 0 <= t_i < T:
                        aln_sum[off + pre_w] += float(lt_np[i, t_i])
                        aln_cnt[off + pre_w] += 1.0

    r_cat = np.concatenate(r_all, axis=0)
    res: Dict[str, Any] = {
        "mean_loss": sum_loss / float(N),
        "active_flop_ratio": sum_act / float(N * dense_1),
        "router_ovh_pct": 100.0 * sum_ov / max(1.0, sum_act + sum_ov),
        "total_flop_ratio": (sum_act + sum_ov) / float(N * dense_1),
        "false_switch_rate": float(n_any_sw) / float(N),
        "false_switch_post_t4": float(n_p4_sw) / float(N),
        "false_switch_post_t8": float(n_p8_sw) / float(N),
        "avg_switches": sum_sw / float(N),
        "switches_per_100tok": 100.0 * (sum_sw / float(N)) / max(1, T - 1),
        "top2_fire_rate": float(n_t2) / float(N),
    }
    if sum_ref_c > 0:
        res["ref_loss"] = sum_ref_l / float(sum_ref_c)
        res["ref_top1_acc"] = float(sum_ref_h) / float(sum_ref_c)
        res["ref_n_tokens"] = int(sum_ref_c)
    if sum_nr_s2_c > 0:
        res["nonref_post_sw_loss"] = sum_nr_s2_l / float(sum_nr_s2_c)
    if tok_doms is not None and sw_pts_list is not None:
        res.update(_switch_stats_var(r_cat, tok_doms, dom_owner, sw_pts_list))
    elif tok_doms is not None:
        target = np.empty_like(tok_doms)
        for d, r in dom_owner.items():
            target[tok_doms == d] = int(r)
        res["tok_region_acc"] = float((r_cat == target).mean())
    if align_boundary:
        curve = np.where(aln_cnt > 0, aln_sum / np.maximum(aln_cnt, 1.0), np.nan)
        res["boundary_offsets"] = list(range(-pre_w, post_w + 1))
        res["boundary_curve"] = [None if math.isnan(x) else round(float(x), 4) for x in curve]
    return res


def phase_calibrate(target_warm_fsw: float = 0.030, steps_real: int = 180, lr_real: float = 4.0e-3) -> Dict[str, Any]:
    """
    Strictly calibrate & lock ALL detector + L0-HeadGate hyperparameters on the
    disjoint `probe_tokens` (calibration/dev) split of real_v2048_T128!
    Zero peeking at test_tokens, real_doc_code_test, overlap_hard, or cross_ref_v2!
    """
    print(f"=== PHASE 1: Calibration & Locking on real_v2048_T128 probe (st={steps_real}, lr={lr_real}) ===", flush=True)
    bundle, sc, tcfg, model_cfg, bs, st = get_bm_spec("real_v2048_T128", steps_real=steps_real)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_p = CKPT_DIR / f"real_v2048_T128_full_warm_st{st}_s0.pt"
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu")
        model, trackers, dom_owner, meta = ck["model"], ck["trackers"], ck["dom_owner"], ck["meta"]
        print(f"Loaded cached {ckpt_p.name} (NMI={meta['final_nmi']:.3f} pur={meta['final_purity']*100:.1f}%)", flush=True)
    else:
        rcfg = Exp4RunConfig(scenario=sc, method="auction_full_eh_ln", seed=0, batch_size=bs, steps_per_stage=st, lr_lm=lr_real, **tcfg)
        model, trackers, dom_owner, meta = train_modular_model(bundle, model_cfg, "full_warm", rcfg, skip_ood_lm=True)
        torch.save({"model": model, "trackers": trackers, "dom_owner": dom_owner, "meta": meta}, ckpt_p)
        print(f"Trained & cached {ckpt_p.name} in {meta['wall_sec']:.1f}s (NMI={meta['final_nmi']:.3f} reg={meta['n_regions']})", flush=True)

    # Use primary region owner from frozen trackers on calib probe (immune to auxiliary sub-region splits)
    dom_owner = _primary_dom_owner(trackers, bundle["probe_tokens"])
    print(f"Primary dom_owner (calib trackers): {dom_owner}", flush=True)
    # Build calib mixed suite from `probe_tokens` ONLY (disjoint book/files from test!)
    calib_suite = build_realistic_mixed_suite(
        bundle["probe_tokens"], bundle["unigram_nll"], n_sw1_per_dir=16, n_multi_pair=96, n_multi_quad=128, n_shared_rare=0, seed=90901
    )
    ver = verify_track_b_invariants(model, trackers, calib_suite["multi_sw_quad"]["seqs"])
    print(f"[VERIFY PASS] {ver}", flush=True)

    T = model_cfg.seq_len
    pure_seqs = torch.cat([bundle["probe_tokens"][d] for d in range(4)], dim=0)
    p_d1 = np.concatenate([np.full(bundle["probe_tokens"].shape[1], d, dtype=np.int64) for d in range(4)])
    pure_doms = np.broadcast_to(p_d1[:, None], (pure_seqs.shape[0], T)).copy()
    pure_init = np.array([dom_owner[int(d)] for d in p_d1], dtype=np.int64)

    sw1 = calib_suite["unpred_sw1"]
    sw1_init = np.array([dom_owner[int(d)] for d in sw1["tok_doms"][:, 0]], dtype=np.int64)

    # 1. Sweep & lock HMM on calib_probe
    print("\n[Calib] HMM (raw bigram LLR, post_hyst=0.90) sweep:", flush=True)
    hmm_grid = [1e-12, 1e-14, 1e-16, 1e-18, 1e-20, 1e-22, 1e-24, 1e-26, 1e-28, 1e-30]
    hmm_rows = []
    for ps in hmm_grid:
        rp, _ = route_hmm_hamilton(pure_seqs[:, :-1], trackers, p_switch=ps, temp=1.0, llr_clip=0.0, post_hyst=0.90, init_regions=pure_init)
        rs, _ = route_hmm_hamilton(sw1["seqs"][:, :-1], trackers, p_switch=ps, temp=1.0, llr_clip=0.0, post_hyst=0.90, init_regions=sw1_init)
        fsw = float(((rp[:, 1:].numpy() != rp[:, :-1].numpy()).sum(axis=1) > 0).mean())
        st_s = _switch_stats_var(rs.numpy(), sw1["tok_doms"], dom_owner, sw1["switch_pts_list"])
        row = {"p_switch": ps, "post_hyst": 0.90, "temp": 1.0, "llr_clip": 0.0, "warm_fsw": fsw, **st_s}
        hmm_rows.append(row)
        print(f"  p_sw={ps:.0e} | warm_fsw={fsw*100:5.2f}% | sw1_rec={st_s['switch_recall']*100:5.1f}% lag={st_s['switch_lag_mean']:4.2f} acc={st_s['tok_region_acc']*100:5.1f}%", flush=True)
    hmm_ok = [r for r in hmm_rows if r["warm_fsw"] <= target_warm_fsw]
    locked_hmm = max(hmm_ok, key=lambda r: (r["switch_recall"], -r["switch_lag_mean"])) if hmm_ok else min(hmm_rows, key=lambda r: r["warm_fsw"])

    # 2. Sweep & lock CUSUM on calib_probe
    print("\n[Calib] CUSUM (raw bigram LLR, unclipped) sweep:", flush=True)
    cusum_rows = []
    for kap in (0.5, 1.0, 1.5):
        for thr in (16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0):
            rp, _ = route_cusum_v2(pure_seqs[:, :-1], trackers, kappa=kap, threshold=thr, adv_clip=0.0, init_regions=pure_init)
            rs, _ = route_cusum_v2(sw1["seqs"][:, :-1], trackers, kappa=kap, threshold=thr, adv_clip=0.0, init_regions=sw1_init)
            fsw = float(((rp[:, 1:].numpy() != rp[:, :-1].numpy()).sum(axis=1) > 0).mean())
            st_s = _switch_stats_var(rs.numpy(), sw1["tok_doms"], dom_owner, sw1["switch_pts_list"])
            row = {"kappa": kap, "threshold": thr, "adv_clip": 0.0, "warm_fsw": fsw, **st_s}
            cusum_rows.append(row)
            print(f"  k={kap:.1f} T={thr:4.1f} | warm_fsw={fsw*100:5.2f}% | sw1_rec={st_s['switch_recall']*100:5.1f}% lag={st_s['switch_lag_mean']:4.2f} acc={st_s['tok_region_acc']*100:5.1f}%", flush=True)
    cu_ok = [r for r in cusum_rows if r["warm_fsw"] <= target_warm_fsw]
    locked_cusum = max(cu_ok, key=lambda r: (r["switch_recall"], -r["switch_lag_mean"])) if cu_ok else min(cusum_rows, key=lambda r: r["warm_fsw"])

    # 3. Sweep & lock L0-HeadGate margin strictly on calib `unpred_sw1` (oracle spans, zero peeking at xref!)
    print("\n[Calib] L0-HeadGate margin sweep on calib unpred_sw1 (pollution minimization):", flush=True)
    views = [extract_region_view(model, e) for e in range(model.n_regions)]
    r_or = route_oracle_spans(sw1["tok_doms"], dom_owner, device=torch.device("cpu"))
    def eval_sw1_loss(mode: str, mg: float) -> float:
        tot = 0.0
        for s in range(0, sw1["seqs"].shape[0], 32):
            lt, _ = forward_span_selective(model, sw1["seqs"][s:s+32], r_or[s:s+32], kv_mode=mode, gate_margin=mg, views=views)
            tot += float(lt.mean(dim=1).sum().item())
        return tot / float(sw1["seqs"].shape[0])
    l_sh = eval_sw1_loss("shared", 0.0)
    l_iso = eval_sw1_loss("isolated", 0.0)
    l_sl0 = eval_sw1_loss("shareL0_only", 0.0)
    print(f"  ref: shared={l_sh:.4f} | shareL0_only={l_sl0:.4f} | isolated={l_iso:.4f} (pollution={l_sh-l_iso:+.4f})", flush=True)
    gate_rows = []
    for mg in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5):
        lg = eval_sw1_loss("l0_head_gate", mg)
        gap = lg - l_iso
        pct_fixed = 100.0 * (1.0 - gap / max(1e-6, l_sh - l_iso))
        gate_rows.append({"margin": mg, "loss": lg, "vs_iso": gap, "pct_fixed": pct_fixed})
        print(f"  m={mg:4.2f} | loss={lg:.4f} | vs_iso={gap:+.4f} ({pct_fixed:5.1f}% pollution eliminated)", flush=True)
    # Lock smallest margin eliminating >= 90% of unrelated pollution (when pollution > 0.005)
    # Also ensure non-degenerate margin if pollution is clearly positive!
    if (l_sh - l_iso) > 0.005:
        g_ok = [r for r in gate_rows if (r["pct_fixed"] >= 90.0 or r["vs_iso"] <= 0.005)]
        locked_margin = float(g_ok[0]["margin"]) if g_ok else 0.75
    else:
        locked_margin = 0.50
        print(f"  [NOTE] calib pollution ({l_sh-l_iso:+.4f}) <= 0.005; using default margin=0.50", flush=True)

    locked = {
        "calibrated_on": "real_v2048_T128 probe_tokens (disjoint from test_tokens, real_doc_code, overlap_hard, cross_ref_v2)",
        "target_warm_fsw": target_warm_fsw,
        "hmm": {"p_switch": locked_hmm["p_switch"], "temp": 1.0, "llr_clip": 0.0, "post_hyst": 0.90, "score_mode": "raw"},
        "cusum": {"kappa": locked_cusum["kappa"], "threshold": locked_cusum["threshold"], "adv_clip": 0.0, "score_mode": "raw"},
        "l0_head_gate": {"gate_margin": locked_margin, "soft_temp": 4.0},
        "calib_traces": {"verify": ver, "hmm_rows": hmm_rows, "cusum_rows": cusum_rows, "gate_rows": gate_rows, "shared_loss": l_sh, "isolated_loss": l_iso, "shareL0_loss": l_sl0},
    }
    lp = OUT_DIR / "locked_config.json"
    lp.write_text(json.dumps(locked, indent=2))
    print(f"\nLOCKED CONFIG SAVED -> {lp}", flush=True)
    print(f"  HMM          : {locked['hmm']} (calib fsw={locked_hmm['warm_fsw']*100:.2f}%, rec={locked_hmm['switch_recall']*100:.1f}%, lag={locked_hmm['switch_lag_mean']:.2f})", flush=True)
    print(f"  CUSUM        : {locked['cusum']} (calib fsw={locked_cusum['warm_fsw']*100:.2f}%, rec={locked_cusum['switch_recall']*100:.1f}%, lag={locked_cusum['switch_lag_mean']:.2f})", flush=True)
    print(f"  L0-HeadGate  : margin={locked_margin} (calib vs_iso={next(r['vs_iso'] for r in gate_rows if r['margin']==locked_margin):+.4f})", flush=True)
    return locked


def _build_modular_policy_list(locked: Dict[str, Any], unigram_nll: torch.Tensor, compact: bool = False) -> List[Tuple[str, Dict[str, Any], bool]]:
    hm = locked["hmm"]
    cu = locked["cusum"]
    gm = float(locked["l0_head_gate"]["gate_margin"])
    st = float(locked["l0_head_gate"]["soft_temp"])

    pols: List[Tuple[str, Dict[str, Any], bool]] = [
        ("seq_top1", {"router": "seq_top1", "unigram_nll": unigram_nll}, True),
        ("seq_top2_gap_m2.5", {"router": "seq_top2_gap", "unigram_nll": unigram_nll, "adaptive_margin": 2.5}, False),
        ("old_excess_W8_h0.5_sh", {"router": "sliding", "window": 8, "hysteresis": 0.5, "score_mode": "excess", "kv_mode": "shared"}, True),
        ("old_excess_cusum_T8_sh", {"router": "cusum", "kappa": 0.5, "threshold": 8.0, "adv_clip": 4.0, "early_steps": 4, "early_thresh_mult": 0.5, "score_mode": "excess", "kv_mode": "shared"}, False),
        ("locked_cusum_shared", {"router": "cusum", **cu, "kv_mode": "shared"}, False),
        ("locked_cusum_isolated", {"router": "cusum", **cu, "kv_mode": "isolated"}, False),
        ("locked_cusum_l0hg", {"router": "cusum", **cu, "kv_mode": "l0_head_gate", "gate_margin": gm}, True),
        ("locked_hmm_shared", {"router": "hmm", **hm, "kv_mode": "shared"}, True),
        ("locked_hmm_isolated", {"router": "hmm", **hm, "kv_mode": "isolated"}, True),
        ("locked_hmm_shareL0", {"router": "hmm", **hm, "kv_mode": "shareL0_only"}, False),
        ("locked_hmm_l0hg", {"router": "hmm", **hm, "kv_mode": "l0_head_gate", "gate_margin": gm}, True),
        ("locked_hmm_l0hg_soft", {"router": "hmm", **hm, "kv_mode": "l0_head_gate", "gate_margin": gm, "soft_temp": st}, False),
        ("oracle_shared", {"router": "oracle", "kv_mode": "shared"}, True),
        ("oracle_isolated", {"router": "oracle", "kv_mode": "isolated"}, True),
        ("oracle_reset", {"router": "oracle", "kv_mode": "reset"}, False),
        ("oracle_shareL0", {"router": "oracle", "kv_mode": "shareL0_only"}, False),
        ("oracle_l0hg", {"router": "oracle", "kv_mode": "l0_head_gate", "gate_margin": gm}, True),
    ]
    if compact:
        keep = {
            "seq_top1", "old_excess_cusum_T8_sh",
            "locked_hmm_shared", "locked_hmm_isolated", "locked_hmm_l0hg",
            "locked_cusum_l0hg", "oracle_shared", "oracle_isolated", "oracle_l0hg",
        }
        return [p for p in pols if p[0] in keep]
    # Core 12 policies (keeps 100% of before/after, HMM/CUSUM, and L0-HeadGate ablations)
    core_keep = {
        "seq_top1", "seq_top2_gap_m2.5",
        "old_excess_W8_h0.5_sh", "old_excess_cusum_T8_sh",
        "locked_cusum_l0hg",
        "locked_hmm_shared", "locked_hmm_isolated", "locked_hmm_l0hg",
        "oracle_shared", "oracle_isolated", "oracle_shareL0", "oracle_l0hg",
    }
    return [p for p in pols if p[0] in core_keep]


def _eval_one_model(
    bm: str,
    mname: str,
    seed: int,
    model: Any,
    trackers: Optional[List[Any]],
    dom_owner: Dict[int, int],
    meta: Dict[str, Any],
    bundle: Dict[str, Any],
    rcfg: Exp4RunConfig,
    mixed_suite: Dict[str, Any],
    locked: Dict[str, Any],
    compact: bool = False,
) -> Dict[str, Any]:
    is_base = mname in ("dense", "joint_oracle")
    views = None if is_base else [extract_region_view(model, e) for e in range(model.n_regions)]
    if is_base:
        pol_list = [(mname, {"router": "dense"}, True)]
    else:
        pol_list = _build_modular_policy_list(locked, bundle["unigram_nll"], compact=compact)

    T = model.cfg.seq_len
    pure_seqs = torch.cat([bundle["test_tokens"][d] for d in range(4)], dim=0)
    p_d1 = np.concatenate([np.full(bundle["test_tokens"].shape[1], d, dtype=np.int64) for d in range(4)])
    pure_doms = np.broadcast_to(p_d1[:, None], (pure_seqs.shape[0], T)).copy()

    # Subsample pure slightly only? No — full held-out test_tokens! (1536 seqs @ T=128 is super fast in eval!)
    pol_results = []
    bs_eval = 32 if T >= 128 else 64
    for pname, pcfg, want_curve in pol_list:
        pure_warm = _eval_tensor_policy(
            model, views, pcfg, pure_seqs, trackers, dom_owner, rcfg.ood_gamma, rcfg.ood_margin,
            tok_doms=pure_doms, init_warm=True, batch_size=bs_eval,
        )
        pure_cold = _eval_tensor_policy(
            model, views, pcfg, pure_seqs, trackers, dom_owner, rcfg.ood_gamma, rcfg.ood_margin,
            tok_doms=pure_doms, init_warm=False, batch_size=bs_eval,
        )
        sw1_res = _eval_tensor_policy(
            model, views, pcfg, mixed_suite["unpred_sw1"]["seqs"], trackers, dom_owner,
            rcfg.ood_gamma, rcfg.ood_margin,
            tok_doms=mixed_suite["unpred_sw1"]["tok_doms"],
            sw_pts_list=mixed_suite["unpred_sw1"]["switch_pts_list"],
            init_warm=True, batch_size=bs_eval, align_boundary=want_curve,
        )
        mp_res = _eval_tensor_policy(
            model, views, pcfg, mixed_suite["multi_sw_pair"]["seqs"], trackers, dom_owner,
            rcfg.ood_gamma, rcfg.ood_margin,
            tok_doms=mixed_suite["multi_sw_pair"]["tok_doms"],
            sw_pts_list=mixed_suite["multi_sw_pair"]["switch_pts_list"],
            init_warm=True, batch_size=bs_eval,
        )
        mq_res = _eval_tensor_policy(
            model, views, pcfg, mixed_suite["multi_sw_quad"]["seqs"], trackers, dom_owner,
            rcfg.ood_gamma, rcfg.ood_margin,
            tok_doms=mixed_suite["multi_sw_quad"]["tok_doms"],
            sw_pts_list=mixed_suite["multi_sw_quad"]["switch_pts_list"],
            init_warm=True, batch_size=bs_eval,
        )
        sr_res = None
        if mixed_suite.get("real_shared_rare") is not None:
            sro = mixed_suite["real_shared_rare"]
            sr_res = _eval_tensor_policy(
                model, views, pcfg, sro["seqs"], trackers, dom_owner,
                rcfg.ood_gamma, rcfg.ood_margin,
                tok_doms=sro["tok_doms"], ref_mask=sro["ref_mask"], sw_pts_list=sro["switch_pts_list"],
                init_warm=True, batch_size=bs_eval,
            )

        # Genuine real-text docstring->code & comment->sql counterfactuals!
        dc_res = None
        if bundle.get("doc_code_test"):
            dc_res = {}
            for dk, dobj in bundle["doc_code_test"].items():
                r_match = _eval_tensor_policy(
                    model, views, pcfg, dobj["seqs"], trackers, dom_owner,
                    rcfg.ood_gamma, rcfg.ood_margin,
                    tok_doms=dobj["tok_doms"], ref_mask=dobj["ref_mask"], sw_pts_list=dobj["switch_pts_list"],
                    init_warm=True, batch_size=bs_eval,
                )
                r_mis = _eval_tensor_policy(
                    model, views, pcfg, dobj["mismatched_seqs"], trackers, dom_owner,
                    rcfg.ood_gamma, rcfg.ood_margin,
                    tok_doms=dobj["tok_doms"], ref_mask=dobj["ref_mask"], sw_pts_list=dobj["switch_pts_list"],
                    init_warm=True, batch_size=bs_eval,
                )
                dc_res[dk] = {"matched": r_match, "mismatched": r_mis}

        # Synthetic/semi-synthetic cross_ref_v2 (2-record + A->B->C multi-switch!)
        xr_res = None
        mxr_res = None
        if bundle.get("cross_ref_sets"):
            per_p = {}
            for pk, pobj in bundle["cross_ref_sets"].items():
                per_p[pk] = _eval_tensor_policy(
                    model, views, pcfg, pobj["seqs"], trackers, dom_owner,
                    rcfg.ood_gamma, rcfg.ood_margin,
                    tok_doms=pobj["tok_doms"], ref_mask=pobj["ref_mask"], sw_pts_list=pobj["switch_pts_list"],
                    init_warm=True, batch_size=bs_eval,
                )
            xr_res = {
                "mean_loss": float(np.mean([v["mean_loss"] for v in per_p.values()])),
                "ref_loss": float(np.mean([v["ref_loss"] for v in per_p.values()])),
                "ref_top1_acc": float(np.mean([v["ref_top1_acc"] for v in per_p.values()])),
                "nonref_post_sw_loss": float(np.mean([v["nonref_post_sw_loss"] for v in per_p.values()])),
                "switch_recall": float(np.mean([v["switch_recall"] for v in per_p.values()])),
                "switch_lag_mean": float(np.nanmean([v["switch_lag_mean"] for v in per_p.values()]))
                if any(not math.isnan(v["switch_lag_mean"]) for v in per_p.values()) else None,
                "per_pair": per_p,
            }
        if bundle.get("multi_xref"):
            mo = bundle["multi_xref"]
            mxr_res = _eval_tensor_policy(
                model, views, pcfg, mo["seqs"], trackers, dom_owner,
                rcfg.ood_gamma, rcfg.ood_margin,
                tok_doms=mo["tok_doms"], ref_mask=mo["ref_mask"], sw_pts_list=mo["switch_pts_list"],
                init_warm=True, batch_size=bs_eval,
            )

        # Compact log line
        extra = ""
        if xr_res is not None:
            extra = f" | xref={xr_res['ref_loss']:.3f}({xr_res['ref_top1_acc']*100:4.1f}%) nr={xr_res['nonref_post_sw_loss']:.3f}"
            if mxr_res is not None:
                extra += f" mxr={mxr_res['ref_loss']:.3f}({mxr_res['ref_top1_acc']*100:4.1f}%)"
        elif dc_res and "py_docstring_to_code" in dc_res:
            pym = dc_res["py_docstring_to_code"]["matched"]
            pyi = dc_res["py_docstring_to_code"]["mismatched"]
            extra = f" | py_dc={pym['ref_loss']:.2f} vs mis={pyi['ref_loss']:.2f}"
        print(
            f"    {pname:<24} | pW={pure_warm['mean_loss']:.3f}(fsw={pure_warm['false_switch_rate']*100:4.1f}%) "
            f"pC={pure_cold['mean_loss']:.3f} | sw1={sw1_res['mean_loss']:.3f}(lag={sw1_res['switch_lag_mean'] if not math.isnan(sw1_res['switch_lag_mean']) else -1:4.2f},rec={sw1_res['switch_recall']*100:4.1f}%) "
            f"| mq={mq_res['mean_loss']:.3f} fl={sw1_res['total_flop_ratio']:.3f}x{extra}",
            flush=True,
        )
        # Strip non-JSON tensor unigram_nll from saved cfg
        pcfg_clean = {k: v for k, v in pcfg.items() if k != "unigram_nll"}
        pol_results.append({
            "policy": pname, "cfg": pcfg_clean,
            "pure_warm": pure_warm, "pure_cold": pure_cold,
            "unpred_sw1": sw1_res, "multi_sw_pair": mp_res, "multi_sw_quad": mq_res,
            "real_shared_rare": sr_res, "doc_code": dc_res,
            "cross_ref_v2": xr_res, "multi_xref": mxr_res,
        })

    return {
        "benchmark": bm, "model": mname, "seed": int(seed),
        "dom_owner": {str(k): int(v) for k, v in dom_owner.items()},
        "train_meta": meta, "policies": pol_results,
    }


def _compute_stats_summary(data: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for bm, bv in data["benchmarks"].items():
        bm_s: Dict[str, Any] = {"models": {}}
        models = sorted(set(r["model"] for r in bv["runs"]))
        for m in models:
            mruns = sorted([r for r in bv["runs"] if r["model"] == m], key=lambda r: r["seed"])
            pnames = [p["policy"] for p in mruns[0]["policies"]]
            m_out: Dict[str, Any] = {"n_seeds": len(mruns), "seeds": [r["seed"] for r in mruns], "policies": {}}
            for pn in pnames:
                prs = [next(x for x in r["policies"] if x["policy"] == pn) for r in mruns]
                def agg(vals: List[float]) -> Dict[str, Any]:
                    a = np.array([v for v in vals if v is not None and not math.isnan(v)], dtype=np.float64)
                    if a.size == 0:
                        return {"mean": None, "sd": None, "ci95": None}
                    sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
                    ci = float(stats.t.ppf(0.975, a.size - 1) * sd / math.sqrt(a.size)) if a.size > 1 else 0.0
                    return {"mean": float(a.mean()), "sd": sd, "ci95": ci, "values": a.tolist()}
                p_agg = {
                    "pure_warm_loss": agg([x["pure_warm"]["mean_loss"] for x in prs]),
                    "pure_warm_fsw": agg([x["pure_warm"]["false_switch_rate"] for x in prs]),
                    "pure_warm_acc": agg([x["pure_warm"]["tok_region_acc"] for x in prs]),
                    "pure_cold_loss": agg([x["pure_cold"]["mean_loss"] for x in prs]),
                    "pure_cold_p8_fsw": agg([x["pure_cold"]["false_switch_post_t8"] for x in prs]),
                    "sw1_loss": agg([x["unpred_sw1"]["mean_loss"] for x in prs]),
                    "sw1_recall": agg([x["unpred_sw1"]["switch_recall"] for x in prs]),
                    "sw1_lag": agg([x["unpred_sw1"]["switch_lag_mean"] for x in prs]),
                    "sw1_flops": agg([x["unpred_sw1"]["total_flop_ratio"] for x in prs]),
                    "mp_loss": agg([x["multi_sw_pair"]["mean_loss"] for x in prs]),
                    "mq_loss": agg([x["multi_sw_quad"]["mean_loss"] for x in prs]),
                }
                if prs[0].get("real_shared_rare"):
                    p_agg["shared_rare_ref"] = agg([x["real_shared_rare"]["ref_loss"] for x in prs])
                    p_agg["shared_rare_acc"] = agg([x["real_shared_rare"]["ref_top1_acc"] for x in prs])
                if prs[0].get("doc_code"):
                    p_agg["doc_code"] = {}
                    for dk in prs[0]["doc_code"].keys():
                        p_agg["doc_code"][dk] = {
                            "matched_ref_loss": agg([x["doc_code"][dk]["matched"]["ref_loss"] for x in prs]),
                            "mismatched_ref_loss": agg([x["doc_code"][dk]["mismatched"]["ref_loss"] for x in prs]),
                            "matched_ref_acc": agg([x["doc_code"][dk]["matched"]["ref_top1_acc"] for x in prs]),
                            "mismatched_ref_acc": agg([x["doc_code"][dk]["mismatched"]["ref_top1_acc"] for x in prs]),
                        }
                if prs[0].get("cross_ref_v2"):
                    p_agg["xref_ref_loss"] = agg([x["cross_ref_v2"]["ref_loss"] for x in prs])
                    p_agg["xref_ref_acc"] = agg([x["cross_ref_v2"]["ref_top1_acc"] for x in prs])
                    p_agg["xref_nonref_loss"] = agg([x["cross_ref_v2"]["nonref_post_sw_loss"] for x in prs])
                if prs[0].get("multi_xref"):
                    p_agg["mxref_ref_loss"] = agg([x["multi_xref"]["ref_loss"] for x in prs])
                    p_agg["mxref_ref_acc"] = agg([x["multi_xref"]["ref_top1_acc"] for x in prs])
                m_out["policies"][pn] = p_agg

            # Key paired tests on full_warm / delta
            if "locked_hmm_l0hg" in m_out["policies"]:
                paired = {}
                def ptest(pa: str, pb: str, fn, label: str) -> None:
                    va = [fn(next(x for x in r["policies"] if x["policy"] == pa)) for r in mruns]
                    vb = [fn(next(x for x in r["policies"] if x["policy"] == pb)) for r in mruns]
                    if any(v is None or math.isnan(v) for v in va + vb):
                        return
                    da = np.array(va) - np.array(vb)
                    t_s, p_t = stats.ttest_rel(va, vb) if len(va) > 1 and da.std() > 0 else (0.0, 1.0)
                    p_w = float(stats.wilcoxon(da).pvalue) if len(va) >= 5 and np.any(da != 0) else None
                    paired[label] = {"diff_mean": float(da.mean()), "diff_sd": float(da.std(ddof=1)) if len(da)>1 else 0.0, "p_ttest": float(p_t), "p_wilcoxon": p_w}

                ptest("locked_hmm_l0hg", "seq_top1", lambda p: p["unpred_sw1"]["mean_loss"], "hmm_l0hg_vs_top1_sw1")
                ptest("locked_hmm_l0hg", "oracle_isolated", lambda p: p["unpred_sw1"]["mean_loss"], "hmm_l0hg_vs_or_iso_sw1")
                ptest("locked_hmm_shared", "locked_hmm_isolated", lambda p: p["unpred_sw1"]["mean_loss"], "hmm_sh_vs_iso_sw1")
                ptest("locked_hmm_l0hg", "locked_hmm_isolated", lambda p: p["unpred_sw1"]["mean_loss"], "hmm_l0hg_vs_iso_sw1")
                ptest("oracle_shared", "oracle_isolated", lambda p: p["unpred_sw1"]["mean_loss"], "or_sh_vs_iso_sw1")
                ptest("oracle_l0hg", "oracle_isolated", lambda p: p["unpred_sw1"]["mean_loss"], "or_l0hg_vs_iso_sw1")
                if "old_excess_cusum_T8_sh" in m_out["policies"]:
                    ptest("locked_hmm_l0hg", "old_excess_cusum_T8_sh", lambda p: p["pure_warm"]["false_switch_rate"], "hmm_vs_old_cusum_warm_fsw")
                if mruns[0]["policies"][0].get("cross_ref_v2") is not None or any(p.get("cross_ref_v2") for p in mruns[0]["policies"]):
                    ptest("locked_hmm_l0hg", "locked_hmm_isolated", lambda p: p["cross_ref_v2"]["ref_loss"], "hmm_l0hg_vs_iso_xref")
                    ptest("oracle_l0hg", "oracle_isolated", lambda p: p["cross_ref_v2"]["ref_loss"], "or_l0hg_vs_iso_xref")
                    ptest("oracle_shared", "oracle_isolated", lambda p: p["cross_ref_v2"]["ref_loss"], "or_sh_vs_iso_xref")
                    ptest("locked_hmm_l0hg", "locked_hmm_isolated", lambda p: p["multi_xref"]["ref_loss"], "hmm_l0hg_vs_iso_mxref")
                if any(p.get("doc_code") for p in mruns[0]["policies"]):
                    for dk in ("py_docstring_to_code", "sql_comment_to_query"):
                        if any(p.get("doc_code") and dk in p["doc_code"] for p in mruns[0]["policies"]):
                            for p_tag, p_nm in (("or_l0hg", "oracle_l0hg"), ("or_sh", "oracle_shared"), ("hmm_l0hg", "locked_hmm_l0hg")):
                                if p_nm not in m_out["policies"]:
                                    continue
                                da = np.array([
                                    next(x for x in r["policies"] if x["policy"] == p_nm)["doc_code"][dk]["matched"]["ref_loss"]
                                    - next(x for x in r["policies"] if x["policy"] == p_nm)["doc_code"][dk]["mismatched"]["ref_loss"]
                                    for r in mruns
                                ], dtype=np.float64)
                                t_s, p_t = stats.ttest_1samp(da, 0.0) if len(da) > 1 and da.std() > 0 else (0.0, 1.0)
                                p_w = float(stats.wilcoxon(da).pvalue) if len(da) >= 5 and np.any(da != 0) else None
                                paired[f"{p_tag}_match_vs_mis_{dk}"] = {"diff_mean": float(da.mean()), "diff_sd": float(da.std(ddof=1)) if len(da)>1 else 0.0, "p_ttest": float(p_t), "p_wilcoxon": p_w}
                m_out["paired_tests"] = paired
            bm_s["models"][m] = m_out
        summary[bm] = bm_s
    return summary


def phase_eval(args: argparse.Namespace) -> None:
    locked_p = OUT_DIR / "locked_config.json"
    if not locked_p.exists():
        raise FileNotFoundError(f"Missing {locked_p} — run --phase calibrate first!")
    locked = json.loads(locked_p.read_text())
    out_json = OUT_DIR / f"{args.tag}.json"
    data = json.loads(out_json.read_text()) if out_json.exists() else {"locked_config": locked, "args": vars(args), "benchmarks": {}}

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for bm in args.benchmarks:
        bundle, sc, tcfg, model_cfg, bs, st = get_bm_spec(bm, args.steps_real, args.steps_xref, args.steps_ovlp)
        mixed_suite = build_realistic_mixed_suite(
            bundle["test_tokens"], bundle["unigram_nll"],
            n_sw1_per_dir=args.n_sw1_per_dir,
            n_multi_pair=args.n_multi_pair,
            n_multi_quad=args.n_multi_quad,
            n_shared_rare=192 if bm != "cross_ref_v2" else 0,
            seed=30301,
        )
        prev = data["benchmarks"].get(bm, {})
        runs = list(prev.get("runs", []))
        done = {(r["model"], int(r["seed"])) for r in runs}
        models = args.models_xref if bm == "cross_ref_v2" else (args.models_ovlp if bm == "overlap_hard" else args.models_real)
        seeds = args.seeds

        print(f"\n=== EVAL {bm} (L={model_cfg.n_layers} d={model_cfg.d_model} T={model_cfg.seq_len} V={model_cfg.vocab_size} B={bs} st={st} seeds={seeds}) ===", flush=True)
        for seed in seeds:
            for mname in models:
                if (mname, int(seed)) in done:
                    print(f"  seed={seed} model={mname:<22} | SKIP (checkpointed)", flush=True)
                    continue
                lr_lm = args.lr_real if model_cfg.d_model >= 128 else 3.0e-3
                rcfg = Exp4RunConfig(scenario=sc, method="auction_full_eh_ln", seed=seed, batch_size=bs, steps_per_stage=st, lr_lm=lr_lm, **tcfg)
                ckpt_p = CKPT_DIR / f"{bm}_{mname}_st{st}_s{seed}.pt"
                if ckpt_p.exists():
                    ck = torch.load(ckpt_p, map_location="cpu")
                    model, trackers, dom_owner, meta = ck["model"], ck["trackers"], ck["dom_owner"], ck["meta"]
                    print(f"  seed={seed} model={mname:<22} | LOADED ckpt (reg={meta['n_regions']} NMI={meta['final_nmi']:.3f})", flush=True)
                else:
                    if mname in ("dense", "joint_oracle"):
                        model, trackers, dom_owner, meta = train_baseline_model(bundle, model_cfg, mname, rcfg)
                    else:
                        model, trackers, dom_owner, meta = train_modular_model(bundle, model_cfg, mname, rcfg, skip_ood_lm=True)
                    torch.save({"model": model, "trackers": trackers, "dom_owner": dom_owner, "meta": meta}, ckpt_p)
                    print(
                        f"  seed={seed} model={mname:<22} | reg={meta['n_regions']} parents={meta['parent_ids']} "
                        f"NMI={meta['final_nmi']:.3f} pur={meta['final_purity']*100:.1f}% drift={meta['max_frozen_drift_all']:.1e} ({meta['wall_sec']:.1f}s)",
                        flush=True,
                    )
                if trackers is not None:
                    dom_owner = _primary_dom_owner(trackers, bundle["probe_tokens"])

                compact = (mname != "full_warm")
                run_res = _eval_one_model(bm, mname, seed, model, trackers, dom_owner, meta, bundle, rcfg, mixed_suite, locked, compact=compact)
                runs.append(run_res)
                done.add((mname, int(seed)))
                data["benchmarks"][bm] = {
                    "model_cfg": {
                        "vocab_size": model_cfg.vocab_size, "seq_len": model_cfg.seq_len,
                        "n_layers": model_cfg.n_layers, "d_model": model_cfg.d_model,
                        "n_heads": model_cfg.n_heads, "d_ff": model_cfg.d_ff,
                    },
                    "xref_chance_nll": float(bundle["xref_chance_nll"]) if "xref_chance_nll" in bundle else None,
                    "xref_chance_acc": float(bundle["xref_chance_acc"]) if "xref_chance_acc" in bundle else None,
                    "xref_two_rec_nll": float(bundle["xref_two_rec_nll"]) if "xref_two_rec_nll" in bundle else None,
                    "runs": runs,
                }
                out_json.write_text(json.dumps(data, indent=2))

    summary = _compute_stats_summary(data)
    sum_p = OUT_DIR / f"{args.tag}_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved eval -> {out_json}\nSaved summary -> {sum_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["calibrate", "eval", "both"], required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", type=str, default="track_b_5seed")
    ap.add_argument("--benchmarks", nargs="+", default=["real_v2048_T128", "overlap_hard", "cross_ref_v2"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models-real", nargs="+", default=["full_warm", "delta_eh_shU32_hb_r8", "dense", "joint_oracle"])
    ap.add_argument("--models-ovlp", nargs="+", default=["full_warm", "dense", "joint_oracle"])
    ap.add_argument("--models-xref", nargs="+", default=["full_warm", "delta_eh_shU32_hb_r8", "joint_oracle"])
    ap.add_argument("--steps-real", type=int, default=180)
    ap.add_argument("--lr-real", type=float, default=4.0e-3)
    ap.add_argument("--steps-xref", type=int, default=240)
    ap.add_argument("--steps-ovlp", type=int, default=120)
    ap.add_argument("--n-sw1-per-dir", type=int, default=24)
    ap.add_argument("--n-multi-pair", type=int, default=192)
    ap.add_argument("--n-multi-quad", type=int, default=256)
    ap.add_argument("--target-warm-fsw", type=float, default=0.030)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.phase in ("calibrate", "both"):
        phase_calibrate(target_warm_fsw=args.target_warm_fsw, steps_real=args.steps_real, lr_real=args.lr_real)
    if args.phase in ("eval", "both"):
        phase_eval(args)


if __name__ == "__main__":
    main()
