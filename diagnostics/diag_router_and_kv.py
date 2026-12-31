"""
Track B Diagnostic 1:
  Part A: Diagnose pure-stream false switches (Gibbs-inequality bias in excess score,
          mu_ema calibration, t=0 cold commitment) and compare raw-LLR CUSUM,
          HMM/Hamilton Bayes filter, and sliding-window routers on identical models.
  Part B: Mechanistic audit of Shared-KV pollution vs cross-ref induction retrieval
          (per-layer/head K/V norms, cross-region attention mass, ref vs non-ref logit gaps)
          and fast sweep of zero-retraining selective/gated KV handoff rules.
  Part C: CPU wall-time benchmark for scaled configs (T=128/256, d=128/192, L=4/6).
"""

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from core.paths import results_dir
from experiments.exp8a_span_kv_handoff.cross_ref_data import load_or_build_cross_ref_dataset
from core.density_trackers import _bigram_hash
from core.flops import ModelConfig
from experiments.exp8a_span_kv_handoff.run_exp8a import load_benchmark, train_modular_model
from experiments.exp8a_span_kv_handoff.span_kv_handoff import (
    _get_shared_attn,
    _per_token_tracker_scores,
    build_mixed_eval_suite,
    extract_region_view,
    forward_span_routed,
)
from experiments.exp7_transfer_compression.transfer_models import TransferModularBrainGPT


OUT_DIR = results_dir('track_b_kv_handoff')


def _route_cusum_raw(
    x_np: np.ndarray,
    bi_sc: np.ndarray,
    uni_sc: np.ndarray,
    kappa: float,
    threshold: float,
    adv_clip: float = 4.0,
    min_dwell: int = 0,
    init_mode: str = "unigram",
    warmup_commit_t: int = 0,
) -> np.ndarray:
    B, T, R = bi_sc.shape
    r_out = np.zeros((B, T), dtype=np.int64)
    row_idx = np.arange(B)
    cur = np.argmax(uni_sc, axis=1).copy()
    S = np.zeros((B, R), dtype=np.float32)
    dwell = np.ones(B, dtype=np.int64)
    r_out[:, 0] = cur

    # Track cumulative LLR during optional early commit window
    cum_early = uni_sc.copy().astype(np.float32)
    for t in range(1, T):
        sc_t = bi_sc[:, t, :]
        if t <= warmup_commit_t:
            cum_early += sc_t
            cur = np.argmax(cum_early, axis=1)
            r_out[:, t] = cur
            S[:] = 0.0
            continue
        cur_sc = sc_t[row_idx, cur][:, None]
        adv = sc_t - cur_sc
        if adv_clip > 0.0:
            adv = np.clip(adv, -adv_clip, adv_clip)
        S = np.maximum(0.0, S + adv - kappa)
        S[row_idx, cur] = 0.0

        best_e = np.argmax(S, axis=1)
        best_s = S[row_idx, best_e]
        sw = (best_e != cur) & (best_s > threshold) & (dwell >= min_dwell)
        if np.any(sw):
            cur = np.where(sw, best_e, cur)
            S[sw, :] = 0.0
            dwell = np.where(sw, 1, dwell + 1)
        else:
            dwell += 1
        r_out[:, t] = cur
    return r_out


def _route_hmm_hamilton(
    bi_sc: np.ndarray,
    uni_sc: np.ndarray,
    p_switch: float = 1e-4,
    temp: float = 1.0,
    llr_clip: float = 6.0,
    post_hyst: float = 0.0,
    use_unigram_prior: bool = True,
) -> np.ndarray:
    """
    Exact strictly-causal HMM / Hamilton regime-switching filter over R regions.
    log P(r_t = e | x_{0:t}) = logsumexp_j [ log P(r_{t-1}=j) + log T_{j->e} ] + (ll_e(t) - ll_max(t)) / temp
    Optionally requires posterior > post_hyst (for switching from current region) to suppress chatter.
    """
    B, T, R = bi_sc.shape
    r_out = np.zeros((B, T), dtype=np.int64)
    row_idx = np.arange(B)

    log_stay = math.log(max(1e-12, 1.0 - p_switch))
    log_sw = math.log(max(1e-12, p_switch / max(1, R - 1)))

    # Initial belief at t=0
    if use_unigram_prior:
        u0 = uni_sc - uni_sc.max(axis=1, keepdims=True)
        u0 = u0 / max(temp, 1e-4)
        log_p = u0 - np.log(np.exp(u0).sum(axis=1, keepdims=True))
    else:
        log_p = np.full((B, R), -math.log(R), dtype=np.float64)

    cur = np.argmax(log_p, axis=1)
    r_out[:, 0] = cur

    for t in range(1, T):
        # Transition step: logsumexp over previous state j
        # For each e: log( (1-eps)*p[e] + (eps/(R-1))*(1 - p[e]) )
        p_prev = np.exp(log_p)
        p_trans = (1.0 - p_switch) * p_prev + (p_switch / max(1, R - 1)) * (1.0 - p_prev)
        log_pred = np.log(np.clip(p_trans, 1e-30, 1.0))

        # Tempered + optionally clipped emission log-likelihood relative to max
        ll = bi_sc[:, t, :].astype(np.float64)
        ll_rel = ll - ll.max(axis=1, keepdims=True)
        if llr_clip > 0.0:
            ll_rel = np.clip(ll_rel, -llr_clip, 0.0)
        ll_rel = ll_rel / max(temp, 1e-4)

        log_post = log_pred + ll_rel
        m = log_post.max(axis=1, keepdims=True)
        log_p = log_post - (m + np.log(np.exp(log_post - m).sum(axis=1, keepdims=True)))
        post = np.exp(log_p)

        best_e = np.argmax(post, axis=1)
        if post_hyst > 0.0:
            sw = (best_e != cur) & (post[row_idx, best_e] >= post_hyst)
            cur = np.where(sw, best_e, cur)
        else:
            cur = best_e
        r_out[:, t] = cur
    return r_out


def _route_sliding(bi_sc: np.ndarray, uni_sc: np.ndarray, window: int, hyst: float) -> np.ndarray:
    B, T, R = bi_sc.shape
    cs = np.cumsum(bi_sc, axis=1)
    r_out = np.zeros((B, T), dtype=np.int64)
    cur = np.argmax(uni_sc, axis=1).copy()
    row_idx = np.arange(B)
    r_out[:, 0] = cur
    for t in range(1, T):
        s = max(1, t - window + 1)
        wm = (cs[:, t, :] - cs[:, s - 1, :]) / float(t - s + 1)
        be = np.argmax(wm, axis=1)
        sw = (be != cur) & (wm[row_idx, be] > wm[row_idx, cur] + hyst)
        cur = np.where(sw, be, cur)
        r_out[:, t] = cur
    return r_out


def _switch_metrics(r_np: np.ndarray, tok_doms: np.ndarray, dom_owner: Dict[int, int], sw_pts: List[int]) -> Dict[str, float]:
    B, T = r_np.shape
    target = np.empty_like(tok_doms)
    for d, r in dom_owner.items():
        target[tok_doms == d] = int(r)
    acc = float((r_np == target).mean())
    fsw_any = float(((r_np[:, 1:] != r_np[:, :-1]).sum(axis=1) > 0).mean())
    fsw_p4 = float(((r_np[:, 4:] != r_np[:, 3:-1]).sum(axis=1) > 0).mean())
    fsw_p8 = float(((r_np[:, 8:] != r_np[:, 7:-1]).sum(axis=1) > 0).mean())
    init_err = float((r_np[:, 0] != target[:, 0]).mean())
    end_err = float((r_np[:, -1] != target[:, -1]).mean())
    avg_sw = float((r_np[:, 1:] != r_np[:, :-1]).sum(axis=1).mean())
    lags = []
    hits = 0
    tot = 0
    for sp in sw_pts:
        for i in range(B):
            want, prev = target[i, sp], target[i, sp - 1]
            if want == prev:
                continue
            tot += 1
            for off in range(0, min(16, T - sp)):
                if r_np[i, sp + off] == want:
                    hits += 1
                    lags.append(off)
                    break
    return {
        "tok_acc": acc,
        "fsw_any": fsw_any,
        "fsw_p4": fsw_p4,
        "fsw_p8": fsw_p8,
        "init_err": init_err,
        "end_err": end_err,
        "avg_sw": avg_sw,
        "recall": float(hits) / tot if tot > 0 else 0.0,
        "lag": float(np.mean(lags)) if lags else float("nan"),
    }


def _eval_routing_loss(model: Any, views: List[Any], seqs: torch.Tensor, r_np: np.ndarray, kv_mode: str = "shared") -> float:
    N = seqs.shape[0]
    r_t = torch.from_numpy(r_np).long()
    tot = 0.0
    for s in range(0, N, 64):
        lt, _ = forward_span_routed(model, seqs[s : s + 64], r_t[s : s + 64], kv_mode=kv_mode, views=views)
        tot += float(lt.mean(dim=1).sum().item())
    return tot / float(N)


@torch.no_grad()
def forward_span_kv_ablate(
    model: Any,
    seqs: torch.Tensor,
    token_regions: torch.Tensor,
    views: List[Any],
    cross_bias: float = 0.0,
    layer_isolate: Tuple[int, ...] = (),
    rms_match_cross_kv: bool = False,
    center_cross_k: bool = False,
    cross_gate_margin: Optional[float] = None,
    cross_gate_temp: float = 1.0,
    cross_mass_scale: float = 1.0,
    cross_topk: int = 0,
    return_stats: bool = False,
    ref_mask: Optional[np.ndarray] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
    """
    Generalized span-routed forward for diagnosing and testing zero-retraining
    selective/gated KV handoff mechanisms. Strictly causal!
    """
    model.eval()
    x = seqs[:, :-1]
    y = seqs[:, 1:]
    B, T = x.shape
    n_reg = model.n_regions
    d = model.cfg.d_model
    V = model.cfg.vocab_size
    dev = x.device
    pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)

    present_regs = [e for e in range(n_reg) if bool(torch.any(token_regions == e).item())]
    reg_masks = {e: (token_regions == e) for e in present_regs}
    h = torch.empty((B, T, d), dtype=views[present_regs[0]].emb_weight.dtype, device=dev)
    for e in present_regs:
        m = reg_masks[e]
        h[m] = F.embedding(x[m], views[e].emb_weight) + F.embedding(pos[m], views[e].pos_emb_weight)

    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=dev)).view(1, 1, T, T)
    same_r = (token_regions.unsqueeze(2) == token_regions.unsqueeze(1)).unsqueeze(1)  # (B, 1, T, T)
    cross_mask = causal & (~same_r)
    self_mask = causal & same_r

    layer_stats = []
    for l in range(model.cfg.n_layers):
        attn = _get_shared_attn(model, l)
        u = torch.empty_like(h)
        for e in present_regs:
            m = reg_masks[e]
            u[m] = views[e].ln1[l](h[m])

        qkv = attn.qkv(u)
        q, k, v = qkv.split(d, dim=-1)
        q = q.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)  # (B, H, T, dh)
        k = k.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)
        v = v.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))  # (B, H, T, T)

        if l in layer_isolate:
            scores = scores.masked_fill(~self_mask, float("-inf"))
            att = F.softmax(scores, dim=-1)
            y_att = (att @ v).transpose(1, 2).contiguous().view(B, T, d)
        else:
            if rms_match_cross_kv or center_cross_k:
                # Match cross-region K, V stats to self-prefix token stats (causal per-region mean/rms)
                # Simple diagnostic: compute RMS of self tokens up to switch using mask
                # Note: for cross-ref diagnostic where r=A on 0..31 and B on 32..63, compute
                # per-token region RMS from tokens of that region (causal cumulative mean/rms).
                k_mod = k.clone()
                v_mod = v.clone()
                for e in present_regs:
                    # Causal norm of tokens with region e
                    pass
                # Exact causal region-wise RMS matching: each query t scales any key j from region r_j != r_t
                # by (causal_rms_self(t) / causal_rms_reg(j)), strictly causal!
                k_norm = torch.sqrt((k * k).mean(dim=-1, keepdim=True) + 1e-6)  # (B, H, T, 1)
                v_norm = torch.sqrt((v * v).mean(dim=-1, keepdim=True) + 1e-6)
                k_rms_ratio = k_norm.unsqueeze(2)  # not used directly; simpler exact token-level RMS ratio below
                # Scale each key/value vector to unit RMS then multiply by query token's OWN region causal RMS
                k_unit = k / k_norm
                v_unit = v / v_norm
                # Causal mean RMS of same-region tokens seen so far (including t)
                self_m_f = self_mask.float()  # (B, 1, T, T)
                self_cnt = self_m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                self_k_rms = (self_m_f @ k_norm) / self_cnt  # (B, H, T, 1)
                self_v_rms = (self_m_f @ v_norm) / self_cnt
                # Recompute scores with RMS-matched cross keys
                if rms_match_cross_kv:
                    scores_cross_rms = (q @ k_unit.transpose(-2, -1)) * self_k_rms * (1.0 / math.sqrt(attn.d_head))
                    scores = torch.where(cross_mask, scores_cross_rms, scores)

            if cross_bias != 0.0:
                scores = torch.where(cross_mask, scores - cross_bias, scores)

            if cross_topk > 0:
                # Keep only top-k highest-scoring cross-region keys per (query, head)
                cross_scores = scores.masked_fill(~cross_mask, float("-inf"))
                k_use = min(cross_topk, T)
                topk_vals, _ = torch.topk(cross_scores, k=k_use, dim=-1)
                kth = topk_vals[..., -1:].detach()
                drop_cross = cross_mask & (scores < kth)
                scores = scores.masked_fill(drop_cross, float("-inf"))

            if cross_gate_margin is not None:
                # Hard/soft peak-logit gate: allow cross KV only if max_cross > max_self + margin
                has_cross = cross_mask.any(dim=-1, keepdim=True)  # (B, 1, T, 1)
                sc_cross = scores.masked_fill(~cross_mask, float("-inf"))
                sc_self = scores.masked_fill(~self_mask, float("-inf"))
                max_c = sc_cross.max(dim=-1, keepdim=True).values
                max_s = sc_self.max(dim=-1, keepdim=True).values
                gap = max_c - max_s
                if cross_gate_temp <= 0.0:
                    allow_c = (gap > cross_gate_margin) & has_cross
                    scores = scores.masked_fill(cross_mask & (~allow_c), float("-inf"))
                else:
                    # Soft logit bias shift equivalent to scaling cross weights by sigmoid(temp*(gap - margin))
                    gate = torch.sigmoid(cross_gate_temp * (gap - cross_gate_margin)).clamp(min=1e-6)
                    scores = scores + torch.where(cross_mask, torch.log(gate), torch.zeros_like(scores))

            if cross_mass_scale != 1.0:
                scores = scores + torch.where(cross_mask, math.log(max(1e-6, cross_mass_scale)), 0.0)

            scores = scores.masked_fill(~causal, float("-inf"))
            att = F.softmax(scores, dim=-1)

            if return_stats:
                # Record cross-region mass & logit gaps on tokens that actually have cross-region prefix
                has_c = cross_mask.any(dim=-1)  # (B, 1, T)
                cmass = (att * cross_mask.float()).sum(dim=-1)  # (B, H, T)
                sc_raw = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))
                mc = sc_raw.masked_fill(~cross_mask, float("-inf")).max(dim=-1).values
                ms = sc_raw.masked_fill(~self_mask, float("-inf")).max(dim=-1).values
                gap_t = mc - ms  # (B, H, T)
                k_n = k.norm(dim=-1)  # (B, H, T)
                v_n = v.norm(dim=-1)
                # Compare norms of Span-1 vs Span-2 (positions with no cross vs with cross)
                has_c_bt = has_c.squeeze(1)  # (B, T)
                no_c_bt = ~has_c_bt
                stat_l = {
                    "layer": l,
                    "k_norm_s1": float(k_n.permute(0, 2, 1)[no_c_bt].mean().item()) if no_c_bt.any() else 0.0,
                    "k_norm_s2": float(k_n.permute(0, 2, 1)[has_c_bt].mean().item()) if has_c_bt.any() else 0.0,
                    "v_norm_s1": float(v_n.permute(0, 2, 1)[no_c_bt].mean().item()) if no_c_bt.any() else 0.0,
                    "v_norm_s2": float(v_n.permute(0, 2, 1)[has_c_bt].mean().item()) if has_c_bt.any() else 0.0,
                    "cross_mass_all_s2": [float(cmass[:, h_i, :][has_c_bt].mean().item()) for h_i in range(attn.n_heads)],
                    "logit_gap_all_s2": [float(gap_t[:, h_i, :][has_c_bt].mean().item()) for h_i in range(attn.n_heads)],
                }
                if ref_mask is not None:
                    rm_t = torch.from_numpy(ref_mask) & has_c_bt
                    nrm_t = (~torch.from_numpy(ref_mask)) & has_c_bt
                    stat_l["cross_mass_ref"] = [float(cmass[:, h_i, :][rm_t].mean().item()) for h_i in range(attn.n_heads)]
                    stat_l["cross_mass_nonref"] = [float(cmass[:, h_i, :][nrm_t].mean().item()) for h_i in range(attn.n_heads)]
                    stat_l["logit_gap_ref"] = [float(gap_t[:, h_i, :][rm_t].mean().item()) for h_i in range(attn.n_heads)]
                    stat_l["logit_gap_nonref"] = [float(gap_t[:, h_i, :][nrm_t].mean().item()) for h_i in range(attn.n_heads)]
                layer_stats.append(stat_l)

            if rms_match_cross_kv:
                # Apply RMS scaling on cross-region V vectors inside attention output
                v_cross_out = (torch.where(cross_mask, att, torch.zeros_like(att)) @ v_unit) * self_v_rms
                v_self_out = torch.where(self_mask, att, torch.zeros_like(att)) @ v
                y_att = (v_cross_out + v_self_out).transpose(1, 2).contiguous().view(B, T, d)
            else:
                y_att = (att @ v).transpose(1, 2).contiguous().view(B, T, d)
        h = h + attn.proj(y_att)

        h_out = torch.empty_like(h)
        for e in present_regs:
            m = reg_masks[e]
            z = views[e].ln2[l](h[m])
            h_out[m] = h[m] + views[e].ffn_fns[l](z)
        h = h_out

    logits = torch.empty((B, T, V), dtype=h.dtype, device=dev)
    for e in present_regs:
        m = reg_masks[e]
        logits[m] = F.linear(views[e].ln_f(h[m]), views[e].head_weight, views[e].head_bias)
    loss_tok = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none").view(B, T)
    return loss_tok, logits, ({"layers": layer_stats} if return_stats else None)


def part_a_router_audit() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("=== PART A: Pure-Stream False-Switch Audit (Flaw 1) ===", flush=True)
    from experiments.exp8a_span_kv_handoff.run_exp8a import Exp4RunConfig

    out: Dict[str, Any] = {}
    cached_models: Dict[str, Any] = {}
    for bm in ("real_v2048", "overlap_hard"):
        src_dir = results_dir('exp8a_span_kv_handoff')
        bundle, sc, tracker_cfg, model_cfg = load_benchmark(bm, src_dir)
        rcfg = Exp4RunConfig(
            scenario=sc, method="auction_full_eh_ln", seed=0,
            batch_size=32, steps_per_stage=120, lr_lm=3e-3, **tracker_cfg
        )
        ckpt_p = OUT_DIR / f"diag1_{bm}_fullwarm_s0.pt"
        if ckpt_p.exists():
            ck = torch.load(ckpt_p, map_location="cpu")
            model = ck["model"]; trackers = ck["trackers"]; dom_owner = ck["dom_owner"]; meta = ck["meta"]
            print(f"\n[{bm}] Loaded cached {ckpt_p.name}", flush=True)
        else:
            model, trackers, dom_owner, meta = train_modular_model(bundle, model_cfg, "full_warm", rcfg)
            torch.save({"model": model, "trackers": trackers, "dom_owner": dom_owner, "meta": meta}, ckpt_p)
        views = [extract_region_view(model, e) for e in range(model.n_regions)]
        mixed = build_mixed_eval_suite(bundle["test_tokens"], bundle["unigram_nll"], n_per_pair=64, n_inter4=192, seed=20260)
        cached_models[bm] = (model, views, mixed, dom_owner)
        print(f"\n[{bm}] n_reg={meta['n_regions']} dom_owner={dom_owner}", flush=True)

        # 1. Print tracker calibration matrix: mu_ema vs actual held-out bigram NLL per domain!
        cal = {}
        for r_i, tr in enumerate(trackers):
            dnlls = [float(tr.nll(bundle["test_tokens"][d, :, :-1]).mean().item()) for d in range(4)]
            cal[f"r{r_i}"] = {"mu_ema": float(tr.mu_ema), "std": float(math.sqrt(max(tr.var_ema, 1e-6))), "dom_nlls": dnlls}
            print(
                f"  R{r_i}: mu_ema={tr.mu_ema:.3f} std={math.sqrt(max(tr.var_ema,1e-6)):.3f} | "
                f"held-out domain NLLs={[round(x,3) for x in dnlls]}",
                flush=True,
            )

        # Reuse mixed built above
        # Concatenate pure domains for fast eval (2D (N, T) domain labels!)
        T = bundle["test_tokens"].shape[2] - 1
        pure_seqs = torch.cat([bundle["test_tokens"][d] for d in range(4)], dim=0)
        pure_doms_1d = np.concatenate([np.full(bundle["test_tokens"].shape[1], d, dtype=np.int64) for d in range(4)])
        pure_doms = np.broadcast_to(pure_doms_1d[:, None], (pure_seqs.shape[0], T)).copy()
        c2_seqs = torch.cat([v["seqs"] for v in mixed["concat2"].values()], dim=0)
        c2_doms = np.concatenate([v["tok_doms"] for v in mixed["concat2"].values()], axis=0)
        i4q_seqs = mixed["inter4_quad"]["seqs"]
        i4q_doms = mixed["inter4_quad"]["tok_doms"]

        # Precompute scores for both 'excess' and 'raw'
        scores = {}
        for sm in ("excess", "raw"):
            scores[sm] = {
                "pure": _per_token_tracker_scores(trackers, pure_seqs[:, :-1].numpy(), score_mode=sm),
                "c2": _per_token_tracker_scores(trackers, c2_seqs[:, :-1].numpy(), score_mode=sm),
                "i4q": _per_token_tracker_scores(trackers, i4q_seqs[:, :-1].numpy(), score_mode=sm),
            }

        # Print exact LLR quantile audit on pure vs cross-boundary!
        bs_p, _ = scores["raw"]["pure"]
        bs_e, _ = scores["excess"]["pure"]
        own_r = np.array([dom_owner[int(d)] for d in pure_doms_1d])
        # Per-domain mean adv (other - owner) to catch entropy bias
        for d in range(4):
            md = pure_doms_1d == d
            o = dom_owner[d]
            others = [r for r in range(len(trackers)) if r != o]
            ar_d = bs_p[md, 1:, :][:, :, others] - bs_p[md, 1:, o:o+1]
            ae_d = bs_e[md, 1:, :][:, :, others] - bs_e[md, 1:, o:o+1]
            print(
                f"  Dom {d}(R{o}) adv(other-own): RAW mean_per_other={[round(float(ar_d[:,:,j].mean()),2) for j in range(len(others))]} "
                f"| EXC mean_per_other={[round(float(ae_d[:,:,j].mean()),2) for j in range(len(others))]}",
                flush=True,
            )
        adv_raw_vals, adv_exc_vals = [], []
        for i in range(bs_p.shape[0]):
            o = own_r[i]
            other = [r for r in range(len(trackers)) if r != o]
            adv_raw_vals.append(bs_p[i, 1:, :][:, other] - bs_p[i, 1:, o:o+1])
            adv_exc_vals.append(bs_e[i, 1:, :][:, other] - bs_e[i, 1:, o:o+1])
        ar = np.concatenate(adv_raw_vals).ravel()
        ae = np.concatenate(adv_exc_vals).ravel()
        print(
            f"  Pure token LLR (other-owner): "
            f"RAW mean={ar.mean():+.3f} q50={np.median(ar):+.3f} q95={np.quantile(ar,0.95):+.3f} q99={np.quantile(ar,0.99):+.3f} | "
            f"EXCESS mean={ae.mean():+.3f} q50={np.median(ae):+.3f} q95={np.quantile(ae,0.95):+.3f} q99={np.quantile(ae,0.99):+.3f}",
            flush=True,
        )

        # Evaluate router sweep
        policies = [
            ("excess_W8_h0.5", "excess", lambda b, u: _route_sliding(b, u, 8, 0.5)),
            ("excess_cusum_k0.5_T8", "excess", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 8.0, 4.0)),
            ("raw_W8_h0.5", "raw", lambda b, u: _route_sliding(b, u, 8, 0.5)),
            ("raw_W16_h1.0", "raw", lambda b, u: _route_sliding(b, u, 16, 1.0)),
            ("raw_cusum_k0.5_T12_c4", "raw", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 12.0, 4.0)),
            ("raw_cusum_k0.5_T16_c2", "raw", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 16.0, 2.0)),
            ("raw_cusum_k0.5_T12_c2", "raw", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 12.0, 2.0)),
            ("raw_cusum_k0.5_T10_c2", "raw", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 10.0, 2.0)),
            ("raw_cusum_k0.5_T14_c2", "raw", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 14.0, 2.0)),
            ("raw_cusum_k0.8_T12_c2", "raw", lambda b, u: _route_cusum_raw(None, b, u, 0.8, 12.0, 2.0)),
            ("raw_cusum_k1.0_T12_c3", "raw", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 12.0, 3.0)),
            ("raw_cusum_k1.0_T16_c3", "raw", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 16.0, 3.0)),
            ("raw_cusum_k1.0_T20_c4", "raw", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 20.0, 4.0)),
            ("raw_cusum_k1.5_T16_c4", "raw", lambda b, u: _route_cusum_raw(None, b, u, 1.5, 16.0, 4.0)),
            ("raw_cusum_k0.5_T12_c2w4", "raw", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 12.0, 2.0, warmup_commit_t=4)),
            ("raw_cusum_k0.5_T16_c2w4", "raw", lambda b, u: _route_cusum_raw(None, b, u, 0.5, 16.0, 2.0, warmup_commit_t=4)),
            ("hmm_e1e-3_t2_c3", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-3, 2.0, 3.0, 0.0)),
            ("hmm_e1e-4_t2_c3", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-4, 2.0, 3.0, 0.0)),
            ("hmm_e1e-5_t2_c3", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-5, 2.0, 3.0, 0.0)),
            ("hmm_e1e-4_t2_c2_h0.9", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-4, 2.0, 2.0, 0.9)),
            ("hmm_e1e-5_t2_c2_h0.9", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-5, 2.0, 2.0, 0.9)),
            ("hmm_e1e-6_t2_c2_h0.9", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-6, 2.0, 2.0, 0.9)),
            ("hmm_e1e-4_t3_c3_h0.9", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-4, 3.0, 3.0, 0.9)),
            ("hmm_e1e-5_t3_c3_h0.9", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-5, 3.0, 3.0, 0.9)),
            ("hmm_e1e-6_t3_c3_h0.9", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-6, 3.0, 3.0, 0.9)),
            ("hmm_e1e-4_t2_c4_h0.95", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-4, 2.0, 4.0, 0.95)),
            ("hmm_e1e-5_t2_c4_h0.95", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-5, 2.0, 4.0, 0.95)),
            ("hmm_e1e-6_t2_c4_h0.95", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-6, 2.0, 4.0, 0.95)),
            ("hmm_e1e-6_t1_c2_h0.95", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-6, 1.0, 2.0, 0.95)),
            ("hmm_e1e-8_t1_c3_h0.95", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-8, 1.0, 3.0, 0.95)),
            ("hmm_e1e-4_t1_c2_h0.95", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-4, 1.0, 2.0, 0.95)),
            ("hmm_e1e-4_t1.5_c2_h0.95", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-4, 1.5, 2.0, 0.95)),
            ("hmm_e1e-5_t1.5_c2_h0.95", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-5, 1.5, 2.0, 0.95)),
            ("hmm_e1e-6_t1.5_c2_h0.95", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-6, 1.5, 2.0, 0.95)),
            ("hmm_e1e-8_t1.5_c3_h0.95", "raw", lambda b, u: _route_hmm_hamilton(b, u, 1e-8, 1.5, 3.0, 0.95)),
        ]
        bm_rows = {}
        # Oracle ref
        r_or_p = np.empty_like(pure_doms); [r_or_p.__setitem__(pure_doms == d, r) for d, r in dom_owner.items()]
        oracle_pure = _eval_routing_loss(model, views, pure_seqs, r_or_p)
        print(f"  ORACLE pure_loss = {oracle_pure:.4f}", flush=True)
        for pname, sm, rfn in policies:
            bp, up = scores[sm]["pure"]
            bc, uc = scores[sm]["c2"]
            bq, uq = scores[sm]["i4q"]
            rp = rfn(bp, up)
            rc = rfn(bc, uc)
            rq = rfn(bq, uq)
            mp = _switch_metrics(rp, pure_doms, dom_owner, [])
            mc = _switch_metrics(rc, c2_doms, dom_owner, [32])
            mq = _switch_metrics(rq, i4q_doms, dom_owner, [16, 32, 48])
            lp = _eval_routing_loss(model, views, pure_seqs, rp)
            lc = _eval_routing_loss(model, views, c2_seqs, rc)
            lq = _eval_routing_loss(model, views, i4q_seqs, rq)
            bm_rows[pname] = {"pure_loss": lp, "c2_loss": lc, "i4q_loss": lq, "pure": mp, "c2": mc, "i4q": mq}
            print(
                f"  {pname:<24} | pure={lp:.3f} (d={lp-oracle_pure:+.3f}) fsw={mp['fsw_any']*100:4.1f}%/p4={mp['fsw_p4']*100:4.1f}%/p8={mp['fsw_p8']*100:4.1f}% iE={mp['init_err']*100:4.1f}% "
                f"| c2={lc:.3f} rec={mc['recall']*100:4.1f}% lag={mc['lag']:4.2f} | i4q={lq:.3f} acc={mq['tok_acc']*100:4.1f}%",
                flush=True,
            )
        out[bm] = {"calibration": cal, "oracle_pure": oracle_pure, "policies": bm_rows}
    return out, cached_models


def part_b_kv_pollution_audit(cached_models: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== PART B: Shared-KV Pollution vs Cross-Ref Retrieval Audit (Flaw 2) ===", flush=True)
    src_dir = results_dir('exp8a_span_kv_handoff')
    out: Dict[str, Any] = {}

    # 1. Reuse real_v2048 & overlap_hard (oracle switching, unrelated Span 1 -> Span 2)
    datasets = {}
    for bm in ("real_v2048", "overlap_hard"):
        model, views, mixed, dom_owner = cached_models[bm]
        seqs = torch.cat([v["seqs"] for v in mixed["concat2"].values()], dim=0)
        doms = np.concatenate([v["tok_doms"] for v in mixed["concat2"].values()], axis=0)
        r_t = torch.empty_like(torch.from_numpy(doms)).long()
        for d, r in dom_owner.items():
            r_t[torch.from_numpy(doms == d)] = r
        datasets[bm] = (model, views, seqs, r_t, None)

    # 2. Cross-ref at steps_per_stage=400 (where induction circuit actually forms!)
    bundle_xr = load_or_build_cross_ref_dataset(str(src_dir / "data_cache"))
    cfg_xr = ModelConfig(vocab_size=int(bundle_xr["vocab_size"]), seq_len=64, n_layers=3, d_model=64, n_heads=4, d_ff=256)
    from diagnostics.diag_crossref_induction import _train_oracle_routed
    ckpt_xr = OUT_DIR / "diag1_crossref400_fullwarm_s0.pt"
    if ckpt_xr.exists():
        model_xr = torch.load(ckpt_xr, map_location="cpu")
    else:
        model_xr = _train_oracle_routed(bundle_xr, cfg_xr, "full_warm", steps_per_stage=400, seed=0)
        torch.save(model_xr, ckpt_xr)
    views_xr = [extract_region_view(model_xr, e) for e in range(model_xr.n_regions)]
    xr_seqs, xr_r, xr_rm = [], [], []
    for key, obj in bundle_xr["cross_ref_sets"].items():
        a, b = obj["pair"]
        sq = obj["seqs"][:128]
        rt = torch.empty((sq.shape[0], 64), dtype=torch.long)
        rt[:, :32] = a; rt[:, 32:] = b
        xr_seqs.append(sq); xr_r.append(rt); xr_rm.append(obj["ref_mask"][:128])
    datasets["cross_ref_400"] = (model_xr, views_xr, torch.cat(xr_seqs, dim=0), torch.cat(xr_r, dim=0), np.concatenate(xr_rm, axis=0))

    # Inspect per-layer/head mechanics
    for name, (model, views, seqs, r_t, rm) in datasets.items():
        print(f"\n[{name}] Mechanism stats (oracle switching):", flush=True)
        lt_sh, lg_sh, st = forward_span_kv_ablate(model, seqs[:256], r_t[:256], views, return_stats=True, ref_mask=(rm[:256] if rm is not None else None))
        for ls in st["layers"]:
            cm_s = [round(x, 3) for x in ls["cross_mass_all_s2"]]
            lg_s = [round(x, 2) for x in ls["logit_gap_all_s2"]]
            extra = ""
            if "cross_mass_ref" in ls:
                extra = (
                    f" | REF mass={[round(x,3) for x in ls['cross_mass_ref']]} gap={[round(x,2) for x in ls['logit_gap_ref']]}"
                    f" | NONREF mass={[round(x,3) for x in ls['cross_mass_nonref']]} gap={[round(x,2) for x in ls['logit_gap_nonref']]}"
                )
            print(f"  L{ls['layer']}: Knorm {ls['k_norm_s1']:.2f}/{ls['k_norm_s2']:.2f} Vnorm {ls['v_norm_s1']:.2f}/{ls['v_norm_s2']:.2f} | mass={cm_s} gap={lg_s}{extra}", flush=True)

    # Sweep zero-retraining KV handoff gates across ALL 3 benchmarks simultaneously!
    configs = [
        ("shared", {}),
        ("isolated", {"layer_isolate": (0, 1, 2)}),
        ("iso_L0", {"layer_isolate": (0,)}),
        ("iso_L0_L1", {"layer_isolate": (0, 1)}),
        ("iso_L2", {"layer_isolate": (2,)}),
        ("iso_L1_L2", {"layer_isolate": (1, 2)}),
        ("bias_0.5", {"cross_bias": 0.5}),
        ("bias_1.0", {"cross_bias": 1.0}),
        ("bias_1.5", {"cross_bias": 1.5}),
        ("bias_2.0", {"cross_bias": 2.0}),
        ("bias_3.0", {"cross_bias": 3.0}),
        ("bias_4.0", {"cross_bias": 4.0}),
        ("bias_5.0", {"cross_bias": 5.0}),
        ("rms_match", {"rms_match_cross_kv": True}),
        ("rms_match_b2.0", {"rms_match_cross_kv": True, "cross_bias": 2.0}),
        ("topk_1", {"cross_topk": 1}),
        ("topk_2", {"cross_topk": 2}),
        ("topk_4", {"cross_topk": 4}),
        ("topk_1_b2.0", {"cross_topk": 1, "cross_bias": 2.0}),
        ("topk_1_b3.0", {"cross_topk": 1, "cross_bias": 3.0}),
        ("topk_2_b2.0", {"cross_topk": 2, "cross_bias": 2.0}),
        ("gate_hard_m0.0", {"cross_gate_margin": 0.0, "cross_gate_temp": 0.0}),
        ("gate_hard_m0.5", {"cross_gate_margin": 0.5, "cross_gate_temp": 0.0}),
        ("gate_hard_m1.0", {"cross_gate_margin": 1.0, "cross_gate_temp": 0.0}),
        ("gate_hard_m1.5", {"cross_gate_margin": 1.5, "cross_gate_temp": 0.0}),
        ("gate_soft_m0.5_t2", {"cross_gate_margin": 0.5, "cross_gate_temp": 2.0}),
        ("gate_soft_m1.0_t2", {"cross_gate_margin": 1.0, "cross_gate_temp": 2.0}),
        ("gate_soft_m1.5_t2", {"cross_gate_margin": 1.5, "cross_gate_temp": 2.0}),
        ("gate_soft_m1.0_t4", {"cross_gate_margin": 1.0, "cross_gate_temp": 4.0}),
        ("gate_L0iso_b1.5", {"layer_isolate": (0,), "cross_bias": 1.5}),
        ("gate_L0iso_g1.0_t2", {"layer_isolate": (0,), "cross_gate_margin": 1.0, "cross_gate_temp": 2.0}),
        ("gate_L0iso_top1_b1", {"layer_isolate": (0,), "cross_topk": 1, "cross_bias": 1.0}),
        ("gate_L0iso_top1_b2", {"layer_isolate": (0,), "cross_topk": 1, "cross_bias": 2.0}),
        ("gate_L0iso_top1_g0.5", {"layer_isolate": (0,), "cross_topk": 1, "cross_gate_margin": 0.5, "cross_gate_temp": 0.0}),
        ("gate_L0iso_top1_g0.0", {"layer_isolate": (0,), "cross_topk": 1, "cross_gate_margin": 0.0, "cross_gate_temp": 0.0}),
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
    out["sweep"] = sweep_res
    return out


def part_c_walltime_bench() -> Dict[str, Any]:
    print("\n=== PART C: CPU Wall-Time Benchmark (4 threads) ===", flush=True)
    res = {}
    for cfg_name, L, d, H, T, V, B in [
        ("base_L3_d64_T64", 3, 64, 4, 64, 2048, 32),
        ("med_L4_d128_T128", 4, 128, 4, 128, 2048, 16),
        ("med_L4_d128_T128_B32", 4, 128, 4, 128, 2048, 32),
        ("lg_L6_d128_T128_B16", 6, 128, 4, 128, 2048, 16),
        ("lg_L4_d192_T128_B16", 4, 192, 6, 128, 2048, 16),
        ("xl_L4_d128_T256_B16", 4, 128, 4, 256, 2048, 16),
    ]:
        cfg = ModelConfig(vocab_size=V, seq_len=T, n_layers=L, d_model=d, n_heads=H, d_ff=4 * d)
        m = TransferModularBrainGPT(cfg, n_regions=1, per_region_ln=True, per_region_pos=False)
        opt = torch.optim.AdamW(m.lm_parameters(), lr=3e-3)
        x = torch.randint(0, V, (B, T + 1))
        r = torch.zeros(B, dtype=torch.long)
        # Warmup 2 steps
        for _ in range(2):
            opt.zero_grad(set_to_none=True); m.forward_with_regions(x, r).mean().backward(); opt.step()
        t0 = time.time()
        n_st = 10
        for _ in range(n_st):
            opt.zero_grad(set_to_none=True); m.forward_with_regions(x, r).mean().backward(); opt.step()
        dt = (time.time() - t0) / n_st
        est_4st_120 = dt * 4 * 120
        est_5seed = est_4st_120 * 5 / 60.0
        n_params = sum(p.numel() for p in m.lm_parameters())
        print(f"  {cfg_name:<22}: params={n_params/1e6:.2f}M | {dt*1000:6.1f} ms/step | est 4x120st={est_4st_120:5.1f}s | 5seed={est_5seed:4.1f}m", flush=True)
        res[cfg_name] = {"params": n_params, "ms_per_step": dt * 1000, "est_1run_s": est_4st_120, "est_5seed_m": est_5seed}
    return res


def main() -> None:
    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part_a, cached_models = part_a_router_audit()
    res = {
        "part_a": part_a,
        "part_b": part_b_kv_pollution_audit(cached_models),
        "part_c": part_c_walltime_bench(),
    }
    out_p = OUT_DIR / "diag1_results.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nSaved: {out_p}", flush=True)


if __name__ == "__main__":
    main()
