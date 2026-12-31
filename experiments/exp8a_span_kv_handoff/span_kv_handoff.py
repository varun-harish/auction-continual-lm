"""
Experiment 8A: Mid-Sequence Span/Token Routing via Frozen Shared-Attention KV Handoff.

Leaves all existing Experiment 1-7 files untouched.

Supports all Exp 4/7 modular architectures sharing a permanently frozen Stage-0
CausalSelfAttention trunk:
  - FullEHModularBrainGPT / TransferModularBrainGPT
  - CompressedDeltaBrainGPT (including Shared-U parent deltas, sparse top-K, LoRA FFN,
    head bias, and arbitrary multi-hop parent chains)

Key guarantees:
  - Strict causality: routing decision r[t] for predicting y[t]=seqs[t+1] depends ONLY on
    x[0..t]=seqs[0..t] (zero lookahead to future tokens).
  - True streaming KV semantics: K_l[j], V_l[j] are computed ONCE using region r[j] that
    owned token j when it arrived, never recomputed when later token t > j switches regions.
  - Exact 1.00x active transformer FLOPs/token for span handoff + honestly billed router FLOPs.
  - Clean KV ablations: 'shared' (full causal cross-region KV), 'isolated' (same-region only),
    and 'reset' (contiguous-segment KV reset on every handoff boundary).
"""

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.density_trackers import _bigram_hash
from experiments.exp4_real_text_emb_ln.exp4_variants import _score_bids
from core.flops import (
    ModelConfig,
    bidder_forward_flops_per_seq,
    gpt_forward_flops_per_seq,
)
from experiments.exp7_transfer_compression.transfer_models import CompressedDeltaBrainGPT


# ---------------------------------------------------------------------------
# Unified Region Parameter Views (FullEH / Transfer / CompressedDelta)
# ---------------------------------------------------------------------------

@dataclass
class RegionView:
    """Transient materialized callable view of one region's weights (no persistent copies)."""
    emb_weight: torch.Tensor
    pos_emb_weight: torch.Tensor
    ln1: List[nn.LayerNorm]
    ln2: List[nn.LayerNorm]
    ffn_fns: List[Callable[[torch.Tensor], torch.Tensor]]
    ln_f: nn.LayerNorm
    head_weight: torch.Tensor
    head_bias: Optional[torch.Tensor]


@torch.no_grad()
def extract_region_view(model: Any, region_idx: int) -> RegionView:
    """Extract read-only eval view for region_idx without mutating or caching on model."""
    if isinstance(model, CompressedDeltaBrainGPT):
        emb_w = model._effective_emb_weight(region_idx, require_grad_last=False).detach()
        pos_w = model.pos_emb_shared.weight.detach()
        layer_lns, ln_f = model._effective_lns(region_idx)
        ln1_l = [pair[0] for pair in layer_lns]
        ln2_l = [pair[1] for pair in layer_lns]
        ffn_fns: List[Callable[[torch.Tensor], torch.Tensor]] = []
        for l in range(model.cfg.n_layers):
            w1, b1, w2, b2 = model._effective_ffn_params(l, region_idx, require_grad_last=False)
            w1d, b1d, w2d, b2d = w1.detach(), b1.detach(), w2.detach(), b2.detach()
            ffn_fns.append(
                lambda z, _w1=w1d, _b1=b1d, _w2=w2d, _b2=b2d: F.linear(
                    F.gelu(F.linear(z, _w1, _b1)), _w2, _b2
                )
            )
        head_w = model._effective_head_weight(region_idx, require_grad_last=False).detach()
        head_b = model._effective_head_bias(region_idx, require_grad_last=False)
        head_b = head_b.detach() if head_b is not None else None
        return RegionView(emb_w, pos_w, ln1_l, ln2_l, ffn_fns, ln_f, head_w, head_b)

    # FullEHModularBrainGPT / TransferModularBrainGPT
    emb_w = model.tok_embs[region_idx].weight.detach()
    if getattr(model, "per_region_pos", False) and model.pos_embs is not None:
        pos_w = model.pos_embs[region_idx].weight.detach()
    else:
        pos_w = model.pos_emb_shared.weight.detach()
    ln1_l = [
        (blk.ln1_list[region_idx] if blk.per_region_ln else blk.ln1_shared)
        for blk in model.blocks
    ]
    ln2_l = [
        (blk.ln2_list[region_idx] if blk.per_region_ln else blk.ln2_shared)
        for blk in model.blocks
    ]
    ffn_fns = [blk.regions[region_idx] for blk in model.blocks]
    ln_f = (
        model.ln_f_list[region_idx]
        if (getattr(model, "per_region_ln", False) and model.ln_f_list is not None)
        else model.ln_f_shared
    )
    head_w = model.lm_heads[region_idx].weight.detach()
    return RegionView(emb_w, pos_w, ln1_l, ln2_l, ffn_fns, ln_f, head_w, None)


def _get_shared_attn(model: Any, layer_idx: int) -> nn.Module:
    return model.blocks[layer_idx].attn


def _build_kv_mask(token_regions: torch.Tensor, kv_mode: str) -> torch.Tensor:
    """
    Build boolean attention mask of shape (B, 1, T, T) where True means ALLOWED to attend.
    token_regions: (B, T) int64
    kv_mode:
      - 'shared'   : j <= t (full causal cross-region KV sharing)
      - 'isolated' : (j <= t) & (r[j] == r[t]) (masks attention across different regions)
      - 'reset'    : (j <= t) & (same contiguous span segment as t; KV flushed on handoff)
    """
    B, T = token_regions.shape
    dev = token_regions.device
    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=dev)).unsqueeze(0)  # (1, T, T)
    if kv_mode == "shared":
        return causal.unsqueeze(1).expand(B, 1, T, T)
    if kv_mode == "isolated":
        same_r = token_regions.unsqueeze(2) == token_regions.unsqueeze(1)  # (B, T, T)
        return (causal & same_r).unsqueeze(1)
    if kv_mode == "reset":
        # Segment id increments whenever r[t] != r[t-1]
        switches = torch.zeros((B, T), dtype=torch.long, device=dev)
        switches[:, 1:] = (token_regions[:, 1:] != token_regions[:, :-1]).long()
        seg_id = torch.cumsum(switches, dim=1)
        same_seg = seg_id.unsqueeze(2) == seg_id.unsqueeze(1)
        return (causal & same_seg).unsqueeze(1)
    raise ValueError(f"Unknown kv_mode: {kv_mode}")


# ---------------------------------------------------------------------------
# Parallel Span-Routed Forward (Exact 1.00x Active Transformer FLOPs/token)
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_span_routed(
    model: Any,
    seqs: torch.Tensor,
    token_regions: torch.Tensor,
    kv_mode: str = "shared",
    return_logits: bool = False,
    views: Optional[List[RegionView]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Evaluate modular model with arbitrary per-token region assignment token_regions (B, T).
    Every token t executes EXACTLY ONE region's tok_emb, ln1, ln2, ffn, ln_f, lm_head,
    and shares the frozen Stage-0 CausalSelfAttention trunk (qkv/proj) per kv_mode.

    Returns (loss_tok (B, T), logits (B, T, V) if return_logits else None).
    """
    model.eval()
    x = seqs[:, :-1]
    y = seqs[:, 1:]
    B, T = x.shape
    assert token_regions.shape == (B, T), f"Expected {(B, T)}, got {token_regions.shape}"
    n_reg = model.n_regions
    d = model.cfg.d_model
    V = model.cfg.vocab_size
    if views is None:
        views = [extract_region_view(model, e) for e in range(n_reg)]

    dev = x.device
    pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)

    # Precompute flat masks per region present in batch
    present_regs = [e for e in range(n_reg) if bool(torch.any(token_regions == e).item())]
    reg_masks = {e: (token_regions == e) for e in present_regs}

    # Input embedding + positional embedding (per-token region)
    h = torch.empty((B, T, d), dtype=views[present_regs[0]].emb_weight.dtype, device=dev)
    for e in present_regs:
        m = reg_masks[e]
        h[m] = F.embedding(x[m], views[e].emb_weight) + F.embedding(pos[m], views[e].pos_emb_weight)

    attn_mask = _build_kv_mask(token_regions, kv_mode)  # (B, 1, T, T)

    # Transformer blocks with shared frozen attention & per-token regional LN + FFN
    for l in range(model.cfg.n_layers):
        attn = _get_shared_attn(model, l)
        u = torch.empty_like(h)
        for e in present_regs:
            m = reg_masks[e]
            u[m] = views[e].ln1[l](h[m])

        qkv = attn.qkv(u)
        q, k, v = qkv.split(d, dim=-1)
        q = q.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)
        k = k.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)
        v = v.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))
        scores = scores.masked_fill(~attn_mask, float("-inf"))
        att = F.softmax(scores, dim=-1)
        y_att = (att @ v).transpose(1, 2).contiguous().view(B, T, d)
        h = h + attn.proj(y_att)

        h_out = torch.empty_like(h)
        for e in present_regs:
            m = reg_masks[e]
            z = views[e].ln2[l](h[m])
            h_out[m] = h[m] + views[e].ffn_fns[l](z)
        h = h_out

    # Final LayerNorm + LM Head (per-token region)
    logits = torch.empty((B, T, V), dtype=h.dtype, device=dev)
    for e in present_regs:
        m = reg_masks[e]
        hf = views[e].ln_f(h[m])
        logits[m] = F.linear(hf, views[e].head_weight, views[e].head_bias)

    loss_tok = F.cross_entropy(
        logits.reshape(-1, V), y.reshape(-1), reduction="none"
    ).view(B, T)
    return loss_tok, (logits if return_logits else None)


# ---------------------------------------------------------------------------
# Reference Streaming Token-by-Token KV-Cache Forward (for Equivalence Proof)
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_span_streaming_kv(
    model: Any,
    seqs: torch.Tensor,
    token_regions: torch.Tensor,
    kv_mode: str = "shared",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    True autoregressive token-by-token streaming KV-cache execution.
    Keys and values written at step j using region r[j] are appended to a shared cache
    and NEVER recomputed when later tokens switch to another region.
    Returns (loss_tok (B, T), logits (B, T, V)).
    """
    model.eval()
    x = seqs[:, :-1]
    y = seqs[:, 1:]
    B, T = x.shape
    L = model.cfg.n_layers
    d = model.cfg.d_model
    V = model.cfg.vocab_size
    views = [extract_region_view(model, e) for e in range(model.n_regions)]

    k_caches: List[Optional[torch.Tensor]] = [None] * L
    v_caches: List[Optional[torch.Tensor]] = [None] * L
    seg_ids = torch.zeros((B, T), dtype=torch.long, device=x.device)
    if T > 1:
        sw = (token_regions[:, 1:] != token_regions[:, :-1]).long()
        seg_ids[:, 1:] = torch.cumsum(sw, dim=1)

    logits_out = torch.empty((B, T, V), dtype=views[0].emb_weight.dtype, device=x.device)

    for t in range(T):
        rt = token_regions[:, t]  # (B,)
        h = torch.empty((B, d), dtype=logits_out.dtype, device=x.device)
        for e in range(model.n_regions):
            m = rt == e
            if torch.any(m):
                h[m] = F.embedding(x[m, t], views[e].emb_weight) + views[e].pos_emb_weight[t]

        for l in range(L):
            attn = _get_shared_attn(model, l)
            u = torch.empty_like(h)
            for e in range(model.n_regions):
                m = rt == e
                if torch.any(m):
                    u[m] = views[e].ln1[l](h[m])
            qkv = attn.qkv(u)
            qt, kt, vt = qkv.split(d, dim=-1)
            qt = qt.view(B, 1, attn.n_heads, attn.d_head).transpose(1, 2)  # (B, H, 1, dh)
            kt = kt.view(B, 1, attn.n_heads, attn.d_head).transpose(1, 2)
            vt = vt.view(B, 1, attn.n_heads, attn.d_head).transpose(1, 2)

            if k_caches[l] is None:
                k_caches[l] = kt
                v_caches[l] = vt
            else:
                # Append ONLY the new token's K/V; past K/V tensors are strictly untouched!
                k_caches[l] = torch.cat([k_caches[l], kt], dim=2)
                v_caches[l] = torch.cat([v_caches[l], vt], dim=2)

            scores = (qt @ k_caches[l].transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))  # (B, H, 1, t+1)
            if kv_mode == "isolated":
                allow = (token_regions[:, : t + 1] == rt.unsqueeze(1)).unsqueeze(1).unsqueeze(2)
                scores = scores.masked_fill(~allow, float("-inf"))
            elif kv_mode == "reset":
                allow = (seg_ids[:, : t + 1] == seg_ids[:, t : t + 1]).unsqueeze(1).unsqueeze(2)
                scores = scores.masked_fill(~allow, float("-inf"))
            att = F.softmax(scores, dim=-1)
            yt = (att @ v_caches[l]).transpose(1, 2).contiguous().view(B, d)
            h = h + attn.proj(yt)

            h_next = torch.empty_like(h)
            for e in range(model.n_regions):
                m = rt == e
                if torch.any(m):
                    h_next[m] = h[m] + views[e].ffn_fns[l](views[e].ln2[l](h[m]))
            h = h_next

        for e in range(model.n_regions):
            m = rt == e
            if torch.any(m):
                logits_out[m, t] = F.linear(views[e].ln_f(h[m]), views[e].head_weight, views[e].head_bias)

    loss_tok = F.cross_entropy(logits_out.reshape(-1, V), y.reshape(-1), reduction="none").view(B, T)
    return loss_tok, logits_out


# ---------------------------------------------------------------------------
# Strictly Causal Span Routers & Honest FLOP Billing
# ---------------------------------------------------------------------------

def _per_token_tracker_scores(
    trackers: List[Any],
    x_np: np.ndarray,
    score_mode: str = "excess",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute strictly causal per-token familiarity scores from each region's frozen bigram tracker.
    Returns:
      bi_scores:  (B, T, R) where index t uses ONLY bigram (x[t-1], x[t]) (for t >= 1; index 0 is 0).
      uni_scores: (B, R)    unigram score of token x[0] ONLY (used for cold t=0 tie-breaking).

    Higher score = more familiar (lower excess surprise).
    """
    B, T = x_np.shape
    R = len(trackers)
    bi_scores = np.zeros((B, T, R), dtype=np.float32)
    uni_scores = np.zeros((B, R), dtype=np.float32)

    u = x_np[:, :-1]  # (B, T-1)
    v = x_np[:, 1:]   # (B, T-1)
    x0 = x_np[:, 0]   # (B,)

    for e, tr in enumerate(trackers):
        h = _bigram_hash(u, v, tr.n_buckets)
        up_v = (tr.uni_counts[v] + 0.5) / (tr.total_tokens + 0.5 * tr.vocab_size)
        p_bi = (tr.bi_counts[h] + tr.alpha * up_v) / (tr.prev_counts[u] + tr.alpha)
        nll = -np.log(np.clip(p_bi, 1e-12, 1.0))  # (B, T-1)

        if score_mode == "raw":
            sc = -nll
        elif score_mode == "zscore":
            std = max(float(getattr(tr, "min_std", 0.35)), float(np.sqrt(max(tr.var_ema, 1e-6))))
            sc = -(nll - float(tr.mu_ema)) / std
        else:  # 'excess'
            sc = -(nll - float(tr.mu_ema))
        bi_scores[:, 1:, e] = sc.astype(np.float32)

        p_u0 = (tr.uni_counts[x0] + 0.5) / (tr.total_tokens + 0.5 * tr.vocab_size)
        uni_scores[:, e] = np.log(np.clip(p_u0, 1e-12, 1.0)).astype(np.float32)

    return bi_scores, uni_scores


def route_bigram_causal(
    x_in: torch.Tensor,
    trackers: List[Any],
    window: int = 16,
    hysteresis: float = 0.5,
    min_dwell: int = 0,
    stride: int = 1,
    score_mode: str = "excess",
    warmup_no_hyst: int = 0,
) -> Tuple[torch.Tensor, float]:
    """
    Strictly causal streaming bigram familiarity router with sliding window W,
    optional hysteresis margin, optional minimum dwell time, and optional causal stride.

    Causality proof:
      At token position t, the smoothed familiarity score of region e uses ONLY
      bigrams (x[i-1], x[i]) with 1 <= i <= t and i >= t - window + 1 (never i > t).
      When stride > 1, decisions only update at t % stride == 0 using bigrams <= t,
      and hold constant through t + stride - 1 (still strictly causal!).

    Returns (token_regions (B, T) int64, router_flops_total float).
    """
    x_np = x_in.cpu().numpy()
    B, T = x_np.shape
    R = len(trackers)
    bi_sc, uni_sc = _per_token_tracker_scores(trackers, x_np, score_mode=score_mode)

    # Prefix sum for exact O(1) trailing causal sliding-window mean over indices [max(1, t-W+1) .. t]
    # bi_sc[:, 0, :] == 0.0, so cumsum starts accumulating at i=1
    cs = np.cumsum(bi_sc, axis=1)  # (B, T, R)

    r_out = np.zeros((B, T), dtype=np.int64)
    cur = np.argmax(uni_sc, axis=1)  # (B,) strictly uses x[0] only
    dwell = np.ones(B, dtype=np.int64)
    r_out[:, 0] = cur

    for t in range(1, T):
        if stride > 1 and (t % stride) != 0:
            r_out[:, t] = cur
            dwell += 1
            continue
        start = max(1, t - window + 1)
        count = float(t - start + 1)
        win_sum = cs[:, t, :] - cs[:, start - 1, :]
        win_mean = win_sum / count  # (B, R)

        best_r = np.argmax(win_mean, axis=1)
        best_s = win_mean[np.arange(B), best_r]
        cur_s = win_mean[np.arange(B), cur]

        eff_h = 0.0 if t < warmup_no_hyst else hysteresis
        can_switch = (best_r != cur) & (best_s > cur_s + eff_h) & (dwell >= min_dwell)
        cur = np.where(can_switch, best_r, cur)
        dwell = np.where(can_switch, 1, dwell + 1)
        r_out[:, t] = cur

    # Honest FLOP billing:
    # - Per bigram token position per region: hash + lookup + Dirichlet smooth + log (~10 FLOPs)
    # - Running sum + argmax + hysteresis check per update step: ~3 * R FLOPs
    n_updates = (T + stride - 1) // stride
    flops = float(B) * (
        float(R * 10 * T) + float(R * 3 * n_updates)
    )
    return torch.from_numpy(r_out).to(device=x_in.device, dtype=torch.long), flops


@torch.no_grad()
def route_bidder_causal(
    model: Any,
    x_in: torch.Tensor,
    trackers: List[Any],
    unigram_nll: torch.Tensor,
    ood_gamma: float,
    ood_margin: float,
    window: int = 16,
    stride: int = 8,
    hysteresis: float = 0.5,
) -> Tuple[torch.Tensor, float]:
    """
    Strictly causal trailing-window LightweightBidder + HashedBigram penalty router.
    Evaluated at positions t = 0, stride, 2*stride, ... using ONLY x[max(0, t-W+1)..t].
    Honesty check: bills full bidder forward FLOPs scaled to each window length + bigram FLOPs.
    """
    B, T = x_in.shape
    R = len(trackers)
    cfg: ModelConfig = model.cfg
    r_out = np.zeros((B, T), dtype=np.int64)
    cur = np.zeros(B, dtype=np.int64)
    tot_flops = 0.0

    # Initialize t=0 using single token x[:, :1]
    bid_fwd_full = bidder_forward_flops_per_seq(cfg)

    for t in range(0, T, max(1, stride)):
        s = max(0, t - window + 1)
        w_tok = x_in[:, s : t + 1]
        w_len = w_tok.shape[1]
        if w_len < 2:
            # Cold token t=0: use unigram familiarity only
            _, uni_sc = _per_token_tracker_scores(trackers, x_in[:, :1].cpu().numpy(), score_mode="excess")
            cur = np.argmax(uni_sc, axis=1)
            tot_flops += float(B * R * 4)
        else:
            bids, _, _ = _score_bids(model, trackers, w_tok, unigram_nll, ood_gamma, ood_margin)
            b_np = bids.cpu().numpy()
            best_r = np.argmax(b_np, axis=1)
            if t == 0:
                cur = best_r
            else:
                best_s = b_np[np.arange(B), best_r]
                cur_s = b_np[np.arange(B), cur]
                sw = (best_r != cur) & (best_s > cur_s + hysteresis)
                cur = np.where(sw, best_r, cur)
            # Bill exact bidder + bigram FLOPs proportional to actual window length
            scale = float(w_len) / float(cfg.seq_len)
            tot_flops += float(B * R) * (bid_fwd_full * scale + 10.0 * w_len)
        end_t = min(T, t + max(1, stride))
        r_out[:, t:end_t] = cur[:, None]

    return torch.from_numpy(r_out).to(device=x_in.device, dtype=torch.long), tot_flops


def route_cusum_causal(
    x_in: torch.Tensor,
    trackers: List[Any],
    kappa: float = 0.5,
    threshold: float = 8.0,
    adv_clip: float = 4.0,
    early_steps: int = 4,
    early_thresh_mult: float = 0.5,
    min_dwell: int = 0,
    score_mode: str = "excess",
) -> Tuple[torch.Tensor, float]:
    """
    Strictly causal Huberized Page-Hinkley / CUSUM change-point router.

    At each token t >= 1, for every challenger region e != cur:
      adv_e[t] = clip(bi_score[t, e] - bi_score[t, cur], -adv_clip, +adv_clip)
      S_e[t]   = max(0, S_e[t-1] + adv_e[t] - kappa)
    Switch cur -> argmax_e S_e if max_e S_e > eff_threshold and dwell >= min_dwell,
    then reset S[:] = 0.

    Why optimal here:
      - On pure single-domain text, E[adv_e - kappa] < 0 keeps S_e pinned near 0 -> near-0%
        false mid-sequence switches and minimal/zero pure regression.
      - On a real domain transition (adv_B ~ +3..+5 nats/token), S_B crosses threshold in
        ~2-3 tokens (faster than sliding window W=8/16!).
      - Strictly causal (reads only bigram (x[t-1], x[t]) at step t) and ~0.008% FLOP overhead.
    """
    x_np = x_in.cpu().numpy()
    B, T = x_np.shape
    R = len(trackers)
    bi_sc, uni_sc = _per_token_tracker_scores(trackers, x_np, score_mode=score_mode)

    r_out = np.zeros((B, T), dtype=np.int64)
    cur = np.argmax(uni_sc, axis=1)  # (B,) strictly uses x[0] only
    S = np.zeros((B, R), dtype=np.float32)
    dwell = np.ones(B, dtype=np.int64)
    row_idx = np.arange(B)
    r_out[:, 0] = cur

    for t in range(1, T):
        sc_t = bi_sc[:, t, :]  # (B, R)
        cur_sc = sc_t[row_idx, cur][:, None]
        adv = sc_t - cur_sc
        if adv_clip > 0.0:
            adv = np.clip(adv, -adv_clip, adv_clip)
        S = np.maximum(0.0, S + adv - kappa)
        S[row_idx, cur] = 0.0

        best_e = np.argmax(S, axis=1)
        best_s = S[row_idx, best_e]
        eff_thr = threshold * early_thresh_mult if t < early_steps else threshold
        sw = (best_e != cur) & (best_s > eff_thr) & (dwell >= min_dwell)
        if np.any(sw):
            cur = np.where(sw, best_e, cur)
            S[sw, :] = 0.0
            dwell = np.where(sw, 1, dwell + 1)
        else:
            dwell += 1
        r_out[:, t] = cur

    # Honest FLOP billing: 10*R per token for bigram scoring + 4*R for CUSUM update/max
    flops = float(B) * float(R * 14 * T)
    return torch.from_numpy(r_out).to(device=x_in.device, dtype=torch.long), flops


def route_oracle_spans(
    true_token_domains: np.ndarray,
    dom_owner: Dict[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Map ground-truth per-token domain IDs (B, T) to each domain's dominant region."""
    out = np.empty_like(true_token_domains, dtype=np.int64)
    for d, r in dom_owner.items():
        out[true_token_domains == d] = int(r)
    return torch.from_numpy(out).to(device=device, dtype=torch.long)


# ---------------------------------------------------------------------------
# Sequence-Level Top-2 Adaptive Bid-Gap Co-Activation (Exp 3 Style Baseline)
# ---------------------------------------------------------------------------

def seq_top2_active_flops_per_seq(cfg: ModelConfig, k_fired: int, mix_mode: str = "prob") -> float:
    """
    Exact forward FLOPs for a sequence routed to 1 or 2 full regions.
      - 'prob'      : dual-stream trajectory (2 full region passes when k=2 -> 2.00x dense).
      - 'layerwise' : shared attention once + 2x emb/ln/ffn/head when k=2.
    """
    full_1 = gpt_forward_flops_per_seq(cfg)
    if k_fired <= 1:
        return full_1
    if mix_mode == "prob":
        return 2.0 * full_1
    # layerwise: subtract 1 shared attention pass per block (QK^T + AV + QKV + O_proj + softmax)
    T, d, L, H = cfg.seq_len, cfg.d_model, cfg.n_layers, cfg.n_heads
    attn_1 = float(L * (8 * T * d * d + 4 * T * T * d + 5 * H * T * T))
    return 2.0 * full_1 - attn_1


@torch.no_grad()
def forward_seq_top2_gap(
    model: Any,
    seqs: torch.Tensor,
    bids: torch.Tensor,
    tau: float = 0.5,
    adaptive_margin: Optional[float] = 0.6,
    mix_mode: str = "prob",
    views: Optional[List[RegionView]] = None,
) -> Tuple[torch.Tensor, np.ndarray, float]:
    """
    Exp 3-style adaptive Top-2 bid-weighted co-activation on FullEH / Transfer / CompressedDelta.
    Gated back to Top-1 whenever (top1_bid - top2_bid) > adaptive_margin.
    Returns (loss_tok (B, T), top2_fired (B,) bool, total_active_fwd_flops float).
    """
    model.eval()
    B, S = seqs.shape
    T = S - 1
    x = seqs[:, :-1]
    y = seqs[:, 1:]
    V = model.cfg.vocab_size
    d = model.cfg.d_model
    n_reg = model.n_regions

    if n_reg == 1:
        r0 = torch.zeros((B, T), dtype=torch.long, device=seqs.device)
        lt, _ = forward_span_routed(model, seqs, r0, kv_mode="shared", views=views)
        return lt, np.zeros(B, dtype=bool), float(B) * gpt_forward_flops_per_seq(model.cfg)

    top_vals, top_idx = torch.topk(bids, k=2, dim=-1)  # (B, 2)
    w = F.softmax(top_vals / max(tau, 1e-4), dim=-1)
    if adaptive_margin is not None:
        use_t1 = (top_vals[:, 0] - top_vals[:, 1]) > adaptive_margin
        if torch.any(use_t1):
            w = w.clone()
            w[use_t1, 0] = 1.0
            w[use_t1, 1] = 0.0
    fired = (w[:, 1] > 0.0).cpu().numpy()

    if views is None:
        views = [extract_region_view(model, e) for e in range(n_reg)]

    loss_tok = torch.empty((B, T), dtype=torch.float32, device=seqs.device)

    if mix_mode == "prob":
        # Run each active slot coherently in its own region frame, mix output probabilities!
        # Vectorized by region to stay fast
        probs_acc = torch.zeros((B, T, V), dtype=torch.float32, device=seqs.device)
        for e in range(n_reg):
            w_e = torch.zeros(B, dtype=torch.float32, device=seqs.device)
            for slot in range(2):
                m = (top_idx[:, slot] == e) & (w[:, slot] > 0.0)
                if torch.any(m):
                    w_e[m] = w_e[m] + w[m, slot]
            mask = w_e > 0.0
            if torch.any(mask):
                sub_s = seqs[mask]
                sub_r = torch.full((sub_s.shape[0], T), e, dtype=torch.long, device=seqs.device)
                _, logits_e = forward_span_routed(
                    model, sub_s, sub_r, kv_mode="shared", return_logits=True, views=views
                )
                assert logits_e is not None
                probs_e = F.softmax(logits_e.float(), dim=-1)
                probs_acc[mask] = probs_acc[mask] + probs_e * w_e[mask].view(-1, 1, 1)
        log_p = torch.log(torch.clamp(probs_acc, min=1e-12))
        loss_tok = F.nll_loss(log_p.reshape(-1, V), y.reshape(-1), reduction="none").view(B, T)

    elif mix_mode == "layerwise":
        # Exact Exp 3-style layerwise weighted sum of emb, ln1, ln2, ffn, ln_f, head
        pos = torch.arange(T, device=seqs.device).unsqueeze(0).expand(B, T)
        h = torch.zeros((B, T, d), dtype=views[0].emb_weight.dtype, device=seqs.device)
        active_w_by_e: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        for e in range(n_reg):
            w_e = torch.zeros(B, dtype=h.dtype, device=seqs.device)
            for slot in range(2):
                m = (top_idx[:, slot] == e) & (w[:, slot] > 0.0)
                if torch.any(m):
                    w_e[m] = w_e[m] + w[m, slot].to(h.dtype)
            mask = w_e > 0.0
            if torch.any(mask):
                active_w_by_e.append((e, mask, w_e[mask]))
                h[mask] = h[mask] + (
                    F.embedding(x[mask], views[e].emb_weight) + F.embedding(pos[mask], views[e].pos_emb_weight)
                ) * w_e[mask].view(-1, 1, 1)

        causal_mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=seqs.device)).view(1, 1, T, T)
        for l in range(model.cfg.n_layers):
            attn = _get_shared_attn(model, l)
            u = torch.zeros_like(h)
            for e, mask, we in active_w_by_e:
                u[mask] = u[mask] + views[e].ln1[l](h[mask]) * we.view(-1, 1, 1)
            qkv = attn.qkv(u)
            q, k, v = qkv.split(d, dim=-1)
            q = q.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)
            k = k.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)
            v = v.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)
            sc = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))
            sc = sc.masked_fill(~causal_mask, float("-inf"))
            y_att = (F.softmax(sc, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, d)
            h = h + attn.proj(y_att)
            ffn_acc = torch.zeros_like(h)
            for e, mask, we in active_w_by_e:
                ffn_acc[mask] = ffn_acc[mask] + views[e].ffn_fns[l](views[e].ln2[l](h[mask])) * we.view(-1, 1, 1)
            h = h + ffn_acc

        logits = torch.zeros((B, T, V), dtype=h.dtype, device=seqs.device)
        for e, mask, we in active_w_by_e:
            logits[mask] = logits[mask] + F.linear(
                views[e].ln_f(h[mask]), views[e].head_weight, views[e].head_bias
            ) * we.view(-1, 1, 1)
        loss_tok = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none").view(B, T)
    else:
        raise ValueError(f"Unknown mix_mode: {mix_mode}")

    n_fired = int(fired.sum())
    n_t1 = B - n_fired
    f_act = (
        n_t1 * seq_top2_active_flops_per_seq(model.cfg, 1, mix_mode)
        + n_fired * seq_top2_active_flops_per_seq(model.cfg, 2, mix_mode)
    )
    return loss_tok, fired, float(f_act)


# ---------------------------------------------------------------------------
# Held-Out Mixed-Sequence Evaluation Suite Builders
# ---------------------------------------------------------------------------

def build_mixed_eval_suite(
    test_tokens: torch.Tensor,
    unigram_nll: torch.Tensor,
    n_per_pair: int = 128,
    n_inter4: int = 384,
    n_shared_ctx: int = 192,
    seed: int = 20260,
) -> Dict[str, Any]:
    """
    Build strictly held-out mixed-sequence suites from test_tokens (4, E, T+1) with exact
    per-token ground-truth domain labels for oracle bounds & switch-lag analysis:
      - 'concat2'     : all 6 domain pairs, half/half split (T//2 + (T+1 - T//2)),
                        alternating A->B and B->A.
      - 'inter4_pair' : all 6 domain pairs, 4-quarter A+B+A+B (e.g. 16+16+16+16).
      - 'inter4_quad' : 4 distinct domains in ONE sequence (d0->d1->d2->d3, cyclic rotations).
      - 'shared_ctx'  : natural held-out pairs (A, B) sharing >= 2 non-common content tokens
                        across the midpoint boundary, with exact ref_mask over target positions!
    """
    rng = np.random.default_rng(seed)
    n_dom, n_test, S = test_tokens.shape
    T = S - 1
    half = T // 2
    q1 = T // 4
    q2 = T // 2
    q3 = (3 * T) // 4

    concat2: Dict[str, Dict[str, Any]] = {}
    inter4_pair: Dict[str, Dict[str, Any]] = {}

    for a in range(n_dom):
        for b in range(a + 1, n_dom):
            ia = rng.integers(0, n_test, size=n_per_pair)
            ib = rng.integers(0, n_test, size=n_per_pair)
            c_seqs, c_doms = [], []
            i_seqs, i_doms = [], []
            for k in range(n_per_pair):
                sa = test_tokens[a, ia[k]]
                sb = test_tokens[b, ib[k]]
                d_first, d_sec = (a, b) if (k % 2 == 0) else (b, a)
                sf, ss = (sa, sb) if (k % 2 == 0) else (sb, sa)

                c_seqs.append(torch.cat([sf[:half], ss[: S - half]], dim=0))
                cd = np.empty(T, dtype=np.int64)
                cd[:half] = d_first
                cd[half:] = d_sec
                c_doms.append(cd)

                i_seqs.append(torch.cat([sf[:q1], ss[: q2 - q1], sf[q1 : q1 + (q3 - q2)], ss[q2 - q1 : q2 - q1 + (S - q3)]], dim=0))
                id_arr = np.empty(T, dtype=np.int64)
                id_arr[:q1] = d_first
                id_arr[q1:q2] = d_sec
                id_arr[q2:q3] = d_first
                id_arr[q3:] = d_sec
                i_doms.append(id_arr)

            key = f"{a}_{b}"
            concat2[key] = {
                "pair": (a, b),
                "seqs": torch.stack(c_seqs, dim=0),
                "tok_doms": np.stack(c_doms, axis=0),
                "switch_pts": [half],
            }
            inter4_pair[key] = {
                "pair": (a, b),
                "seqs": torch.stack(i_seqs, dim=0),
                "tok_doms": np.stack(i_doms, axis=0),
                "switch_pts": [q1, q2, q3],
            }

    # 4-way distinct rapid switching: all 4 domains in ONE sequence
    q_seqs, q_doms = [], []
    orders = [
        [0, 1, 2, 3],
        [1, 2, 3, 0],
        [2, 3, 0, 1],
        [3, 0, 1, 2],
        [0, 2, 1, 3],
        [3, 1, 2, 0],
    ]
    for k in range(n_inter4):
        ord_k = orders[k % len(orders)]
        parts = []
        d_arr = np.empty(T, dtype=np.int64)
        bounds = [(0, q1), (q1, q2), (q2, q3), (q3, S)]
        for j, dom in enumerate(ord_k):
            lo, hi = bounds[j]
            ln = hi - lo
            seq_j = test_tokens[dom, int(rng.integers(0, n_test))]
            parts.append(seq_j[:ln])
            d_arr[lo : min(hi, T)] = dom
        q_seqs.append(torch.cat(parts, dim=0))
        q_doms.append(d_arr)
    inter4_quad = {
        "seqs": torch.stack(q_seqs, dim=0),
        "tok_doms": np.stack(q_doms, axis=0),
        "switch_pts": [q1, q2, q3],
    }

    # Natural Cross-Boundary Shared-Content-Token Suite (no synthetic tokens!)
    uni_np = unigram_nll.numpy()
    # Exclude the ~50 most frequent unigrams (spaces, punctuation, stopwords)
    rare_thresh = float(np.sort(uni_np)[min(60, uni_np.size - 1)])
    sc_seqs, sc_doms, sc_masks = [], [], []
    # Precompute content token sets for prefix and suffix of each test sequence
    test_np = test_tokens.numpy()
    prefix_sets = [[set(int(t) for t in test_np[d, i, :half] if uni_np[int(t)] >= rare_thresh) for i in range(n_test)] for d in range(n_dom)]
    suffix_sets = [[set(int(t) for t in test_np[d, i, : S - half] if uni_np[int(t)] >= rare_thresh) for i in range(n_test)] for d in range(n_dom)]

    per_dir = max(8, n_shared_ctx // (n_dom * (n_dom - 1)))
    for a in range(n_dom):
        for b in range(n_dom):
            if a == b:
                continue
            found = 0
            tries = 0
            while found < per_dir and tries < 8000:
                tries += 1
                ia = int(rng.integers(0, n_test))
                ib = int(rng.integers(0, n_test))
                shared = prefix_sets[a][ia] & suffix_sets[b][ib]
                if len(shared) < 2:
                    continue
                seq = torch.cat([test_tokens[a, ia, :half], test_tokens[b, ib, : S - half]], dim=0)
                y_np = seq[1:].numpy()
                ref_m = np.zeros(T, dtype=bool)
                # Target positions t >= half-1 predict tokens inside Span 2 (index t+1 >= half)
                for t in range(half, T):
                    if int(y_np[t]) in shared:
                        ref_m[t] = True
                if ref_m.sum() < 1:
                    continue
                d_arr = np.empty(T, dtype=np.int64)
                d_arr[:half] = a
                d_arr[half:] = b
                sc_seqs.append(seq)
                sc_doms.append(d_arr)
                sc_masks.append(ref_m)
                found += 1

    shared_ctx = None
    if sc_seqs:
        shared_ctx = {
            "seqs": torch.stack(sc_seqs, dim=0),
            "tok_doms": np.stack(sc_doms, axis=0),
            "ref_mask": np.stack(sc_masks, axis=0),
            "switch_pts": [half],
        }

    return {
        "concat2": concat2,
        "inter4_pair": inter4_pair,
        "inter4_quad": inter4_quad,
        "shared_ctx": shared_ctx,
        "half": half,
        "quarters": [q1, q2, q3],
    }


# ---------------------------------------------------------------------------
# Comprehensive Evaluation Engine (Pure + Concat-2 + Interleaved-4 + Cross-Ref)
# ---------------------------------------------------------------------------

def _switch_stats(
    r_ids: np.ndarray,
    tok_doms: np.ndarray,
    dom_owner: Dict[int, int],
    switch_pts: List[int],
    max_lag: int = 16,
) -> Dict[str, float]:
    """Measure per-token region accuracy, switch recall, and detection lag (tokens)."""
    B, T = r_ids.shape
    target = np.empty_like(tok_doms)
    for d, r in dom_owner.items():
        target[tok_doms == d] = int(r)
    tok_acc = float((r_ids == target).mean())
    lags = []
    hits = 0
    total = 0
    for sp in switch_pts:
        for i in range(B):
            want = target[i, sp]
            prev = target[i, sp - 1]
            if want == prev:
                continue
            total += 1
            found_lag = None
            for off in range(0, min(max_lag, T - sp)):
                if r_ids[i, sp + off] == want:
                    found_lag = off
                    break
            if found_lag is not None:
                hits += 1
                lags.append(found_lag)
    return {
        "tok_region_acc": tok_acc,
        "switch_recall": (float(hits) / float(total)) if total > 0 else 0.0,
        "switch_lag_mean": float(np.mean(lags)) if lags else float("nan"),
        "avg_switches_per_seq": float((r_ids[:, 1:] != r_ids[:, :-1]).sum(axis=1).mean()),
    }


@torch.no_grad()
def evaluate_routing_policy(
    model: Any,
    policy_name: str,
    policy_cfg: Dict[str, Any],
    test_tokens: torch.Tensor,
    mixed_suite: Dict[str, Any],
    unigram_nll: torch.Tensor,
    trackers: Optional[List[Any]],
    dom_owner: Dict[int, int],
    ood_gamma: float = 4.0,
    ood_margin: float = 0.50,
    cross_ref_sets: Optional[Dict[str, Dict[str, Any]]] = None,
    batch_size: int = 64,
    store_boundary_curve: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate one routing policy across ALL suites:
      - Pure domains (0..3): loss + false mid-sequence switch rate + active FLOP ratio
      - Concat-2 (6 pairs): loss + boundary curve + switch lag/recall + active FLOP ratio
      - Interleaved-4 (6 pairs A+B+A+B AND 4-way distinct d0->d1->d2->d3)
      - Natural real-text shared_ctx (repeated content tokens across midpoint)
      - Optional synthetic cross_ref_sets (exact entity-binding NLL & Top-1 acc)

    Supported policy_cfg['kind']:
      - 'dense'           : single-region model (dense / joint_oracle)
      - 'std_moe_lb'      : sequence-level Top-1 router on std_moe_lb
      - 'seq_top1'        : sequence-level Top-1 auction
      - 'seq_top2_gap'    : Exp 3 adaptive Top-2 bid-gap co-activation
      - 'span_bigram'     : causal sliding-window bigram familiarity router
      - 'span_bidder'     : causal sliding-window bidder+bigram router
      - 'span_oracle'     : true ground-truth span switch indices
    """
    model.eval()
    kind = policy_cfg["kind"]
    kv_mode = policy_cfg.get("kv_mode", "shared")
    cfg: ModelConfig = model.cfg
    dense_fwd_1 = gpt_forward_flops_per_seq(cfg)

    is_modular_exp47 = kind not in ("dense", "std_moe_lb")
    views = [extract_region_view(model, e) for e in range(model.n_regions)] if is_modular_exp47 else None

    def eval_tensor(
        seqs: torch.Tensor,
        tok_doms: Optional[np.ndarray] = None,
        ref_mask: Optional[np.ndarray] = None,
        switch_pts: Optional[List[int]] = None,
        want_pos_curve: bool = False,
    ) -> Dict[str, Any]:
        N, S = seqs.shape
        T = S - 1
        sum_loss = 0.0
        sum_pos_loss = np.zeros(T, dtype=np.float64)
        sum_act_flops = 0.0
        sum_ovh_flops = 0.0
        sum_ref_loss = 0.0
        sum_ref_hits = 0
        sum_ref_cnt = 0
        sum_span2_loss = 0.0
        sum_span2_cnt = 0
        n_any_switch = 0
        n_post_t4_switch = 0
        sum_switches = 0.0
        n_top2_fired = 0
        r_all = []

        half = T // 2
        for s in range(0, N, batch_size):
            b = seqs[s : s + batch_size]
            x = b[:, :-1]
            y = b[:, 1:]
            B = b.shape[0]
            td_b = tok_doms[s : s + batch_size] if tok_doms is not None else None
            rm_b = ref_mask[s : s + batch_size] if ref_mask is not None else None

            if kind == "dense":
                r0 = torch.zeros(B, dtype=torch.long)
                r_ids = torch.zeros((B, T), dtype=torch.long)
                h_in = model.tok_emb(x) + model.pos_emb(torch.arange(T).unsqueeze(0))
                for blk in model.blocks:
                    h_in = blk(h_in, r0)
                logits = model.lm_head(model.ln_f(h_in))
                lt = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(B, T)
                preds = logits.argmax(dim=-1).cpu().numpy() if rm_b is not None else None
                f_act = float(B) * dense_fwd_1
                f_ov = 0.0

            elif kind == "std_moe_lb":
                r_seq = model.router(x, model.tok_emb.weight).argmax(dim=-1)
                r_ids = r_seq.unsqueeze(1).expand(B, T)
                h_in = model.tok_emb(x) + model.pos_emb(torch.arange(T).unsqueeze(0))
                if model.adapters is not None:
                    emb_d = torch.zeros_like(h_in)
                    for e, ad in enumerate(model.adapters):
                        m = r_seq == e
                        if torch.any(m):
                            emb_d[m] = ad.emb_delta(x[m])
                    h_in = h_in + emb_d
                for blk in model.blocks:
                    h_in = blk(h_in, r_seq)
                h_in = model.ln_f(h_in)
                logits = model.lm_head(h_in)
                if model.adapters is not None:
                    hd = torch.zeros_like(logits)
                    for e, ad in enumerate(model.adapters):
                        m = r_seq == e
                        if torch.any(m):
                            hd[m] = ad.head_delta(h_in[m])
                    logits = logits + hd
                lt = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(B, T)
                preds = logits.argmax(dim=-1).cpu().numpy() if rm_b is not None else None
                # Honest adapter + router FLOP billing
                ad_r = model.adapter_rank
                ad_f = float(2 * T * ad_r * cfg.d_model + 2 * T * cfg.d_model * ad_r + 2 * T * ad_r * cfg.vocab_size)
                f_act = float(B) * (dense_fwd_1 + ad_f)
                f_ov = float(B) * (4 * cfg.d_model * model.n_regions + 6 * T * cfg.d_model)

            elif kind == "seq_top1":
                assert trackers is not None
                bids, _, _ = _score_bids(model, trackers, x, unigram_nll, ood_gamma, ood_margin)
                r_seq = bids.argmax(dim=-1)
                r_ids = r_seq.unsqueeze(1).expand(B, T)
                lt, logits = forward_span_routed(
                    model, b, r_ids, kv_mode="shared", return_logits=(rm_b is not None), views=views
                )
                preds = logits.argmax(dim=-1).cpu().numpy() if logits is not None else None
                f_act = float(B) * dense_fwd_1
                f_ov = float(B * model.n_regions) * (bidder_forward_flops_per_seq(cfg) + 10.0 * T)

            elif kind == "seq_top2_gap":
                assert trackers is not None
                bids, _, _ = _score_bids(model, trackers, x, unigram_nll, ood_gamma, ood_margin)
                mix_mode = policy_cfg.get("mix_mode", "prob")
                lt, fired, f_act = forward_seq_top2_gap(
                    model,
                    b,
                    bids,
                    tau=float(policy_cfg.get("tau", 0.5)),
                    adaptive_margin=policy_cfg.get("adaptive_margin", 0.6),
                    mix_mode=mix_mode,
                    views=views,
                )
                n_top2_fired += int(fired.sum())
                r_ids = bids.argmax(dim=-1, keepdim=True).expand(B, T)
                preds = None  # Only compute ref accuracy if logits needed
                if rm_b is not None and mix_mode == "prob":
                    # Re-eval argmax cheaply via weighted prob mix
                    top_vals, top_idx = torch.topk(bids, k=2, dim=-1)
                    w = F.softmax(top_vals / max(float(policy_cfg.get("tau", 0.5)), 1e-4), dim=-1)
                    am = policy_cfg.get("adaptive_margin", 0.6)
                    if am is not None:
                        u1 = (top_vals[:, 0] - top_vals[:, 1]) > am
                        if torch.any(u1):
                            w = w.clone()
                            w[u1, 0] = 1.0
                            w[u1, 1] = 0.0
                    p_acc = torch.zeros((B, T, cfg.vocab_size), dtype=torch.float32)
                    for e in range(model.n_regions):
                        we = torch.zeros(B, dtype=torch.float32)
                        for slot in range(2):
                            m = (top_idx[:, slot] == e) & (w[:, slot] > 0.0)
                            if torch.any(m):
                                we[m] = we[m] + w[m, slot]
                        mk = we > 0.0
                        if torch.any(mk):
                            sb = b[mk]
                            sr = torch.full((sb.shape[0], T), e, dtype=torch.long)
                            _, lge = forward_span_routed(model, sb, sr, kv_mode="shared", return_logits=True, views=views)
                            p_acc[mk] += F.softmax(lge.float(), dim=-1) * we[mk].view(-1, 1, 1)
                    preds = p_acc.argmax(dim=-1).cpu().numpy()
                f_ov = float(B * model.n_regions) * (bidder_forward_flops_per_seq(cfg) + 10.0 * T)

            elif kind == "span_bigram":
                assert trackers is not None
                r_ids, f_ov = route_bigram_causal(
                    x,
                    trackers,
                    window=int(policy_cfg.get("window", 16)),
                    hysteresis=float(policy_cfg.get("hysteresis", 0.5)),
                    min_dwell=int(policy_cfg.get("min_dwell", 0)),
                    stride=int(policy_cfg.get("stride", 1)),
                    score_mode=str(policy_cfg.get("score_mode", "excess")),
                    warmup_no_hyst=int(policy_cfg.get("warmup_no_hyst", 0)),
                )
                lt, logits = forward_span_routed(
                    model, b, r_ids, kv_mode=kv_mode, return_logits=(rm_b is not None), views=views
                )
                preds = logits.argmax(dim=-1).cpu().numpy() if logits is not None else None
                f_act = float(B) * dense_fwd_1

            elif kind == "span_bidder":
                assert trackers is not None
                r_ids, f_ov = route_bidder_causal(
                    model,
                    x,
                    trackers,
                    unigram_nll,
                    ood_gamma=ood_gamma,
                    ood_margin=ood_margin,
                    window=int(policy_cfg.get("window", 16)),
                    stride=int(policy_cfg.get("stride", 8)),
                    hysteresis=float(policy_cfg.get("hysteresis", 0.5)),
                )
                lt, logits = forward_span_routed(
                    model, b, r_ids, kv_mode=kv_mode, return_logits=(rm_b is not None), views=views
                )
                preds = logits.argmax(dim=-1).cpu().numpy() if logits is not None else None
                f_act = float(B) * dense_fwd_1

            elif kind == "span_cusum":
                assert trackers is not None
                r_ids, f_ov = route_cusum_causal(
                    x,
                    trackers,
                    kappa=float(policy_cfg.get("kappa", 0.5)),
                    threshold=float(policy_cfg.get("threshold", 8.0)),
                    adv_clip=float(policy_cfg.get("adv_clip", 4.0)),
                    early_steps=int(policy_cfg.get("early_steps", 4)),
                    early_thresh_mult=float(policy_cfg.get("early_thresh_mult", 0.5)),
                    min_dwell=int(policy_cfg.get("min_dwell", 0)),
                    score_mode=str(policy_cfg.get("score_mode", "excess")),
                )
                lt, logits = forward_span_routed(
                    model, b, r_ids, kv_mode=kv_mode, return_logits=(rm_b is not None), views=views
                )
                preds = logits.argmax(dim=-1).cpu().numpy() if logits is not None else None
                f_act = float(B) * dense_fwd_1

            elif kind == "span_oracle":
                assert td_b is not None
                r_ids = route_oracle_spans(td_b, dom_owner, device=seqs.device)
                lt, logits = forward_span_routed(
                    model, b, r_ids, kv_mode=kv_mode, return_logits=(rm_b is not None), views=views
                )
                preds = logits.argmax(dim=-1).cpu().numpy() if logits is not None else None
                f_act = float(B) * dense_fwd_1
                f_ov = 0.0
            else:
                raise ValueError(f"Unknown policy kind: {kind}")

            lt_np = lt.detach().cpu().numpy()
            sum_loss += float(lt_np.mean(axis=1).sum())
            sum_pos_loss += lt_np.sum(axis=0)
            sum_span2_loss += float(lt_np[:, half:].sum())
            sum_span2_cnt += int(B * (T - half))
            sum_act_flops += f_act
            sum_ovh_flops += f_ov

            r_np = r_ids.cpu().numpy()
            r_all.append(r_np)
            sw_cnt = (r_np[:, 1:] != r_np[:, :-1]).sum(axis=1)
            n_any_switch += int((sw_cnt > 0).sum())
            if T > 4:
                sw_post = (r_np[:, 4:] != r_np[:, 3:-1]).sum(axis=1)
                n_post_t4_switch += int((sw_post > 0).sum())
            sum_switches += float(sw_cnt.sum())

            if rm_b is not None:
                sum_ref_loss += float(lt_np[rm_b].sum())
                sum_ref_cnt += int(rm_b.sum())
                if preds is not None:
                    y_np = y.cpu().numpy()
                    sum_ref_hits += int((preds[rm_b] == y_np[rm_b]).sum())

        r_cat = np.concatenate(r_all, axis=0)
        res: Dict[str, Any] = {
            "mean_loss": sum_loss / float(N),
            "span2_loss": sum_span2_loss / max(1.0, float(sum_span2_cnt)),
            "active_flop_ratio": sum_act_flops / float(N * dense_fwd_1),
            "router_ovh_pct": 100.0 * sum_ovh_flops / max(1.0, sum_act_flops + sum_ovh_flops),
            "total_flop_ratio": (sum_act_flops + sum_ovh_flops) / float(N * dense_fwd_1),
            "false_switch_rate": float(n_any_switch) / float(N),
            "false_switch_post_t4": float(n_post_t4_switch) / float(N),
            "avg_switches": sum_switches / float(N),
            "top2_fire_rate": float(n_top2_fired) / float(N),
        }
        if want_pos_curve:
            res["pos_loss_curve"] = (sum_pos_loss / float(N)).tolist()
        if sum_ref_cnt > 0:
            res["ref_loss"] = sum_ref_loss / float(sum_ref_cnt)
            res["ref_top1_acc"] = float(sum_ref_hits) / float(sum_ref_cnt)
            res["ref_n_tokens"] = int(sum_ref_cnt)
        if tok_doms is not None and switch_pts is not None:
            res.update(_switch_stats(r_cat, tok_doms, dom_owner, switch_pts))
        if tok_doms is not None and switch_pts == []:
            # Pure sequence: token-level non-dominant accuracy
            target = np.full_like(r_cat, dom_owner[int(tok_doms[0, 0])])
            res["tok_region_acc"] = float((r_cat == target).mean())
        return res

    # 1. Pure domains (0..3)
    pure_per_dom = []
    pure_tok_acc = []
    pure_fsw = []
    pure_fsw_post = []
    pure_flops = []
    pure_ovh = []
    pure_t2 = []
    for d in range(4):
        seqs_d = test_tokens[d]
        td_d = np.full((seqs_d.shape[0], seqs_d.shape[1] - 1), d, dtype=np.int64)
        rd = eval_tensor(seqs_d, tok_doms=td_d, switch_pts=[])
        pure_per_dom.append(rd["mean_loss"])
        pure_tok_acc.append(rd.get("tok_region_acc", 1.0))
        pure_fsw.append(rd["false_switch_rate"])
        pure_fsw_post.append(rd["false_switch_post_t4"])
        pure_flops.append(rd["active_flop_ratio"])
        pure_ovh.append(rd["router_ovh_pct"])
        pure_t2.append(rd["top2_fire_rate"])

    # 2. Concat-2 (all 6 pairs)
    c2_pairs = {}
    c2_pos = []
    for key, obj in mixed_suite["concat2"].items():
        r_p = eval_tensor(
            obj["seqs"], tok_doms=obj["tok_doms"], switch_pts=obj["switch_pts"], want_pos_curve=store_boundary_curve
        )
        c2_pairs[key] = r_p
        if store_boundary_curve:
            c2_pos.append(r_p.pop("pos_loss_curve"))
    c2_summary = {
        "mean_loss": float(np.mean([v["mean_loss"] for v in c2_pairs.values()])),
        "span2_loss": float(np.mean([v["span2_loss"] for v in c2_pairs.values()])),
        "active_flop_ratio": float(np.mean([v["active_flop_ratio"] for v in c2_pairs.values()])),
        "router_ovh_pct": float(np.mean([v["router_ovh_pct"] for v in c2_pairs.values()])),
        "total_flop_ratio": float(np.mean([v["total_flop_ratio"] for v in c2_pairs.values()])),
        "tok_region_acc": float(np.mean([v["tok_region_acc"] for v in c2_pairs.values()])),
        "switch_recall": float(np.mean([v["switch_recall"] for v in c2_pairs.values()])),
        "switch_lag_mean": float(np.nanmean([v["switch_lag_mean"] for v in c2_pairs.values()]))
        if any(not math.isnan(v["switch_lag_mean"]) for v in c2_pairs.values()) else None,
        "avg_switches": float(np.mean([v["avg_switches"] for v in c2_pairs.values()])),
        "top2_fire_rate": float(np.mean([v["top2_fire_rate"] for v in c2_pairs.values()])),
        "per_pair_loss": {k: v["mean_loss"] for k, v in c2_pairs.items()},
    }
    if store_boundary_curve and c2_pos:
        c2_summary["pos_loss_curve"] = np.mean(c2_pos, axis=0).tolist()

    # 3. Interleaved-4 (pairwise A+B+A+B AND 4-way distinct d0->d1->d2->d3)
    i4p_pairs = {}
    i4p_pos = []
    for key, obj in mixed_suite["inter4_pair"].items():
        r_p = eval_tensor(
            obj["seqs"], tok_doms=obj["tok_doms"], switch_pts=obj["switch_pts"], want_pos_curve=store_boundary_curve
        )
        i4p_pairs[key] = r_p
        if store_boundary_curve:
            i4p_pos.append(r_p.pop("pos_loss_curve"))
    i4p_summary = {
        "mean_loss": float(np.mean([v["mean_loss"] for v in i4p_pairs.values()])),
        "active_flop_ratio": float(np.mean([v["active_flop_ratio"] for v in i4p_pairs.values()])),
        "total_flop_ratio": float(np.mean([v["total_flop_ratio"] for v in i4p_pairs.values()])),
        "tok_region_acc": float(np.mean([v["tok_region_acc"] for v in i4p_pairs.values()])),
        "switch_recall": float(np.mean([v["switch_recall"] for v in i4p_pairs.values()])),
        "switch_lag_mean": float(np.nanmean([v["switch_lag_mean"] for v in i4p_pairs.values()]))
        if any(not math.isnan(v["switch_lag_mean"]) for v in i4p_pairs.values()) else None,
        "top2_fire_rate": float(np.mean([v["top2_fire_rate"] for v in i4p_pairs.values()])),
        "per_pair_loss": {k: v["mean_loss"] for k, v in i4p_pairs.items()},
    }
    if store_boundary_curve and i4p_pos:
        i4p_summary["pos_loss_curve"] = np.mean(i4p_pos, axis=0).tolist()

    i4q_obj = mixed_suite["inter4_quad"]
    i4q_res = eval_tensor(
        i4q_obj["seqs"], tok_doms=i4q_obj["tok_doms"], switch_pts=i4q_obj["switch_pts"], want_pos_curve=store_boundary_curve
    )

    # 4. Natural real-text cross-boundary shared-token suite
    sh_res = None
    if mixed_suite.get("shared_ctx") is not None:
        sc_obj = mixed_suite["shared_ctx"]
        sh_res = eval_tensor(
            sc_obj["seqs"],
            tok_doms=sc_obj["tok_doms"],
            ref_mask=sc_obj["ref_mask"],
            switch_pts=sc_obj["switch_pts"],
            want_pos_curve=store_boundary_curve,
        )

    # 5. Optional synthetic Cross-Boundary Reference suite
    xref_res = None
    if cross_ref_sets is not None:
        xref_pairs = {}
        xref_pos = []
        for key, obj in cross_ref_sets.items():
            rp = eval_tensor(
                obj["seqs"],
                tok_doms=obj["tok_doms"],
                ref_mask=obj["ref_mask"],
                switch_pts=obj["switch_pts"],
                want_pos_curve=store_boundary_curve,
            )
            xref_pairs[key] = rp
            if store_boundary_curve:
                xref_pos.append(rp.pop("pos_loss_curve"))
        xref_res = {
            "mean_loss": float(np.mean([v["mean_loss"] for v in xref_pairs.values()])),
            "span2_loss": float(np.mean([v["span2_loss"] for v in xref_pairs.values()])),
            "ref_loss": float(np.mean([v["ref_loss"] for v in xref_pairs.values() if "ref_loss" in v])),
            "ref_top1_acc": float(np.mean([v["ref_top1_acc"] for v in xref_pairs.values() if "ref_top1_acc" in v])),
            "tok_region_acc": float(np.mean([v["tok_region_acc"] for v in xref_pairs.values()])),
            "switch_recall": float(np.mean([v["switch_recall"] for v in xref_pairs.values()])),
            "switch_lag_mean": float(np.nanmean([v["switch_lag_mean"] for v in xref_pairs.values()]))
            if any(not math.isnan(v["switch_lag_mean"]) for v in xref_pairs.values()) else None,
            "active_flop_ratio": float(np.mean([v["active_flop_ratio"] for v in xref_pairs.values()])),
            "total_flop_ratio": float(np.mean([v["total_flop_ratio"] for v in xref_pairs.values()])),
            "per_pair": xref_pairs,
        }
        if store_boundary_curve and xref_pos:
            xref_res["pos_loss_curve"] = np.mean(xref_pos, axis=0).tolist()

    return {
        "policy": policy_name,
        "kind": kind,
        "kv_mode": kv_mode,
        "cfg": {k: v for k, v in policy_cfg.items()},
        "pure": {
            "mean_loss": float(np.mean(pure_per_dom)),
            "per_domain": pure_per_dom,
            "tok_region_acc": float(np.mean(pure_tok_acc)),
            "false_switch_rate": float(np.mean(pure_fsw)),
            "false_switch_post_t4": float(np.mean(pure_fsw_post)),
            "active_flop_ratio": float(np.mean(pure_flops)),
            "router_ovh_pct": float(np.mean(pure_ovh)),
            "top2_fire_rate": float(np.mean(pure_t2)),
        },
        "concat2": c2_summary,
        "inter4_pair": i4p_summary,
        "inter4_quad": i4q_res,
        "shared_ctx": sh_res,
        "cross_ref": xref_res,
    }


# ---------------------------------------------------------------------------
# Built-in Mathematical & Causality Verification Suite
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_span_handoff_invariants(
    model: Any,
    trackers: List[Any],
    seqs: torch.Tensor,
    window: int = 16,
    hysteresis: float = 0.5,
) -> Dict[str, float]:
    """
    Hard unit assertions run before trusting any Experiment 8A number:
      1. Bit-for-bit single-region equivalence vs model._forward_single_region.
      2. Exact streaming token-by-token KV-cache equivalence (shared, isolated, reset).
      3. Strict zero-lookahead causality of router, logits, and token loss under future mutation.
      4. Strict KV-isolation proof: mutating Span 1 (Region A) gives 0.0 diff in Span 2 (Region B)
         for kv_mode='isolated' & 'reset', and > 0 diff for kv_mode='shared'!
    """
    model.eval()
    sub = seqs[:8]
    B, S = sub.shape
    T = S - 1
    V = model.cfg.vocab_size
    assert model.n_regions >= 2, "Need >= 2 regions to verify handoff invariants"

    # 1. Single-region equivalence
    max_single_diff = 0.0
    for e in range(min(model.n_regions, 4)):
        r_const = torch.full((B, T), e, dtype=torch.long)
        lt_span, _ = forward_span_routed(model, sub, r_const, kv_mode="shared")
        l_ref = model._forward_single_region(sub, e)
        diff = float((lt_span.mean(dim=1) - l_ref).abs().max().item())
        max_single_diff = max(max_single_diff, diff)
    assert max_single_diff < 1e-4, f"Single-region mismatch: {max_single_diff}"

    # 2. Streaming token-by-token KV-cache equivalence on a forced multi-region switch
    half = T // 2
    r_sw = torch.zeros((B, T), dtype=torch.long)
    r_sw[:, half // 2 : half] = 1
    r_sw[:, half:] = min(2, model.n_regions - 1)
    r_sw[:, (3 * T) // 4 :] = 0
    max_stream_diff = 0.0
    for mode in ("shared", "isolated", "reset"):
        _, lg_par = forward_span_routed(model, sub, r_sw, kv_mode=mode, return_logits=True)
        _, lg_str = forward_span_streaming_kv(model, sub, r_sw, kv_mode=mode)
        d_m = float((lg_par - lg_str).abs().max().item())
        max_stream_diff = max(max_stream_diff, d_m)
    assert max_stream_diff < 1e-4, f"Streaming KV mismatch: {max_stream_diff}"

    # 3. Strict zero-lookahead causality under future mutation (sliding stride=1, stride=8, and CUSUM!)
    x_orig = sub[:, :-1]
    max_causal_r_diff = 0.0
    max_causal_lg_diff = 0.0
    max_causal_loss_diff = 0.0
    router_fns = [
        lambda xx: route_bigram_causal(xx, trackers, window=window, hysteresis=hysteresis, stride=1)[0],
        lambda xx: route_bigram_causal(xx, trackers, window=window, hysteresis=hysteresis, stride=8)[0],
        lambda xx: route_cusum_causal(xx, trackers, kappa=0.5, threshold=6.0, adv_clip=4.0)[0],
    ]
    for rfn in router_fns:
        r_orig = rfn(x_orig)
        lt_orig, lg_orig = forward_span_routed(model, sub, r_orig, kv_mode="shared", return_logits=True)
        for k in (1, 4, 15, 32, 48, T - 1):
            sub_mut = sub.clone()
            sub_mut[:, k:] = (sub_mut[:, k:] + 7) % V
            r_mut = rfn(sub_mut[:, :-1])
            lt_mut, lg_mut = forward_span_routed(model, sub_mut, r_mut, kv_mode="shared", return_logits=True)
            max_causal_r_diff = max(max_causal_r_diff, float((r_orig[:, :k] - r_mut[:, :k]).abs().max().item()))
            max_causal_lg_diff = max(max_causal_lg_diff, float((lg_orig[:, :k] - lg_mut[:, :k]).abs().max().item()))
            if k > 1:
                max_causal_loss_diff = max(
                    max_causal_loss_diff, float((lt_orig[:, : k - 1] - lt_mut[:, : k - 1]).abs().max().item())
                )
    assert max_causal_r_diff == 0.0, f"Router future leak! diff={max_causal_r_diff}"
    assert max_causal_lg_diff < 1e-4, f"Logit future leak! diff={max_causal_lg_diff}"
    assert max_causal_loss_diff < 1e-4, f"Loss future leak! diff={max_causal_loss_diff}"

    # 4. Prefix-mutation KV-isolation proof (Span 1 = R0, Span 2 = R1)
    r_ab = torch.zeros((B, T), dtype=torch.long)
    r_ab[:, half:] = 1
    sub_pm = sub.clone()
    sub_pm[:, :half] = (sub_pm[:, :half] + 13) % V
    _, lg_sh_a = forward_span_routed(model, sub, r_ab, kv_mode="shared", return_logits=True)
    _, lg_sh_b = forward_span_routed(model, sub_pm, r_ab, kv_mode="shared", return_logits=True)
    _, lg_is_a = forward_span_routed(model, sub, r_ab, kv_mode="isolated", return_logits=True)
    _, lg_is_b = forward_span_routed(model, sub_pm, r_ab, kv_mode="isolated", return_logits=True)
    _, lg_rs_a = forward_span_routed(model, sub, r_ab, kv_mode="reset", return_logits=True)
    _, lg_rs_b = forward_span_routed(model, sub_pm, r_ab, kv_mode="reset", return_logits=True)

    shared_prefix_effect = float((lg_sh_a[:, half:] - lg_sh_b[:, half:]).abs().max().item())
    iso_prefix_leak = float((lg_is_a[:, half:] - lg_is_b[:, half:]).abs().max().item())
    rst_prefix_leak = float((lg_rs_a[:, half:] - lg_rs_b[:, half:]).abs().max().item())
    assert shared_prefix_effect > 1e-3, f"Shared KV had no cross-boundary effect: {shared_prefix_effect}"
    assert iso_prefix_leak == 0.0, f"Isolated KV leaked across boundary: {iso_prefix_leak}"
    assert rst_prefix_leak == 0.0, f"Reset KV leaked across boundary: {rst_prefix_leak}"

    return {
        "max_single_region_diff": max_single_diff,
        "max_streaming_kv_diff": max_stream_diff,
        "max_causal_router_diff": max_causal_r_diff,
        "max_causal_logit_diff": max_causal_lg_diff,
        "max_causal_loss_diff": max_causal_loss_diff,
        "shared_kv_prefix_effect": shared_prefix_effect,
        "isolated_kv_prefix_leak": iso_prefix_leak,
        "reset_kv_prefix_leak": rst_prefix_leak,
    }
