"""
Experiment 7 Runner: Positive Forward Transfer & Sub-Linear Parameter Growth.

Evaluates:
  - Part A (Positive Forward Transfer via Parent-Selection Warm-Start):
      full_cold vs exp4_clone_r0 vs full_rand_parent vs full_warm (best_loss) vs full_warm_bid (best_bid)
      Measuring early-stage convergence (+0, +5, +10, +20, +40, +60, +80, +100 steps post-spawn),
      final All-4 loss, forgetting, and exact parent selections (e.g., gsm8k -> prose, sql -> python?).
  - Part B (Sub-Linear Parameter Growth via Compressed Parent-Delta Regions):
      full_cold vs full_warm vs sparse top-K emb/head + LoRA FFN parent-delta variants
      (+ low-rank emb/head, freq vs salient_loss vs salient_grad, and factorized ablations).

Strictly preserves:
  - 0.00e+00 frozen drift across ALL frozen regions (not just R0)
  - Zero stage notifications / zero domain labels seen by algorithm
  - 0% replay
  - Exact equal total FLOPs (including parent scoring, token selection, and LoRA merge/bwd overhead)
  - Existing Exp 1-4 files untouched.
"""

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel
import torch
import torch.nn.functional as F

from core.paths import results_dir
from core.density_trackers import (
    OODCoherenceBuffer,
    hashed_bigram_score_flops_per_seq,
    hashed_bigram_update_flops_per_seq,
)
from experiments.exp4_real_text_emb_ln.exp4_variants import (
    Exp4RunConfig,
    _check_coherence_ext,
    _evaluate,
    _make_tracker,
    _score_bids,
    _tracker_ood_thresholds,
    build_exp4_schedule,
    sample_exp4_batch,
)
from core.flops import (
    ModelConfig,
    bidder_forward_flops_per_seq,
    bidder_train_flops_per_seq,
    gpt_forward_flops_per_seq,
    gpt_train_flops_per_seq,
)
from experiments.exp2_messy_streams.messy_data import load_or_build_overlap_dataset
from core.modular_brain import RegionReplayBuffer
from experiments.exp4_real_text_emb_ln.real_data import load_or_build_real_dataset
from experiments.exp7_transfer_compression.transfer_models import CompressedDeltaBrainGPT, DeltaSpec, TransferModularBrainGPT


EARLY_OFFSETS = (0, 5, 10, 20, 40, 60, 80, 100)


@dataclass
class MethodSpec:
    name: str
    family: str           # 'transfer' | 'delta'
    init_mode: str = "full_parent"   # transfer only: 'full_cold' | 'exp4_clone_r0' | 'full_parent'
    parent_mode: str = "best_loss"   # 'cold' | 'r0' | 'random' | 'best_loss' | 'best_bid'
    delta_spec: Optional[DeltaSpec] = None


def parse_method_spec(
    name: str,
    sparse_select: str = "salient_grad",
    lora_scaling: float = 2.0,
    eh_scaling: float = 1.0,
    tie_sparse_idx: bool = False,
    ffn_bias_delta: bool = True,
    ln_mode: str = "full",
    parent_mode_override: Optional[str] = None,
) -> MethodSpec:
    if name == "full_cold":
        return MethodSpec(name=name, family="transfer", init_mode="full_cold", parent_mode="cold")
    if name == "exp4_clone_r0":
        return MethodSpec(name=name, family="transfer", init_mode="exp4_clone_r0", parent_mode="r0")
    if name == "full_rand_parent":
        return MethodSpec(name=name, family="transfer", init_mode="full_parent", parent_mode="random")
    if name == "full_warm_r0":
        return MethodSpec(name=name, family="transfer", init_mode="full_parent", parent_mode="r0")
    if name == "full_warm":
        return MethodSpec(name=name, family="transfer", init_mode="full_parent", parent_mode="best_loss")
    if name == "full_warm_bid":
        return MethodSpec(name=name, family="transfer", init_mode="full_parent", parent_mode="best_bid")

    p_mode = parent_mode_override or "best_loss"

    # delta_K256_r16 / delta_K256_hb_r16 / delta_freq_K256_r16 / delta_salloss_K256_r16 / delta_salgrad_K256_r16
    m = re.fullmatch(r"delta(?:_(freq|salloss|salgrad))?_K(\d+)(?:_(hb))?_r(\d+)(?:_s([0-9.]+))?(?:_(randp|r0p))?", name)
    if m:
        sel_tag, k_s, hb_s, r_s, sc_s, pm_s = m.groups()
        sel_map = {"freq": "freq", "salloss": "salient_loss", "salgrad": "salient_grad"}
        sel = sel_map[sel_tag] if sel_tag else sparse_select
        pm = {"randp": "random", "r0p": "r0"}.get(pm_s, p_mode)
        sc = float(sc_s) if sc_s else lora_scaling
        ds = DeltaSpec(
            emb_mode="sparse",
            head_mode="sparse",
            ffn_mode="lora",
            ln_mode=ln_mode,
            k_emb=int(k_s),
            k_head=int(k_s),
            r_ff=int(r_s),
            lora_scaling=sc,
            head_bias=bool(hb_s),
            sparse_select=sel,
            tie_sparse_idx=tie_sparse_idx,
            ffn_bias_delta=ffn_bias_delta,
            parent_mode=pm,
        )
        return MethodSpec(name=name, family="delta", parent_mode=pm, delta_spec=ds)

    # delta_hyb_lr8_K128_hb_r16 (low-rank global + sparse top-K residual + optional head_bias)
    m = re.fullmatch(r"delta_hyb(?:_(freq|salloss|salgrad))?_lr(\d+)_K(\d+)(?:_(hb))?_r(\d+)(?:_s([0-9.]+))?", name)
    if m:
        sel_tag, reh_s, k_s, hb_s, rff_s, sc_s = m.groups()
        sel_map = {"freq": "freq", "salloss": "salient_loss", "salgrad": "salient_grad"}
        sc = float(sc_s) if sc_s else lora_scaling
        ds = DeltaSpec(
            emb_mode="hybrid",
            head_mode="hybrid",
            ffn_mode="lora",
            ln_mode=ln_mode,
            k_emb=int(k_s),
            k_head=int(k_s),
            r_eh=int(reh_s),
            r_ff=int(rff_s),
            lora_scaling=sc,
            eh_scaling=eh_scaling,
            eh_kaiming=True,
            head_bias=bool(hb_s),
            sparse_select=sel_map[sel_tag] if sel_tag else sparse_select,
            tie_sparse_idx=tie_sparse_idx,
            ffn_bias_delta=ffn_bias_delta,
            parent_mode=p_mode,
        )
        return MethodSpec(name=name, family="delta", parent_mode=p_mode, delta_spec=ds)

    # delta_eh_shU24_hb_r16 (shared token-subspace factor U for emb & head, separate B_emb & B_head!)
    m = re.fullmatch(r"delta_eh_shU(\d+)(?:_(hb))?_r(\d+)(?:_s([0-9.]+))?", name)
    if m:
        reh_s, hb_s, rff_s, sc_s = m.groups()
        sc = float(sc_s) if sc_s else lora_scaling
        ds = DeltaSpec(
            emb_mode="lowrank",
            head_mode="lowrank",
            ffn_mode="lora",
            ln_mode=ln_mode,
            r_eh=int(reh_s),
            r_ff=int(rff_s),
            lora_scaling=sc,
            eh_scaling=eh_scaling,
            eh_kaiming=True,
            tie_eh_u=True,
            head_bias=bool(hb_s),
            ffn_bias_delta=ffn_bias_delta,
            parent_mode=p_mode,
        )
        return MethodSpec(name=name, family="delta", parent_mode=p_mode, delta_spec=ds)

    # delta_eh_lr16_r16 / delta_eh_lr16_hb_r16 (low-rank emb/head + optional head_bias)
    m = re.fullmatch(r"delta_eh_lr(\d+)(?:_(hb))?_r(\d+)(?:_s([0-9.]+))?", name)
    if m:
        reh_s, hb_s, rff_s, sc_s = m.groups()
        sc = float(sc_s) if sc_s else lora_scaling
        ds = DeltaSpec(
            emb_mode="lowrank",
            head_mode="lowrank",
            ffn_mode="lora",
            ln_mode=ln_mode,
            r_eh=int(reh_s),
            r_ff=int(rff_s),
            lora_scaling=sc,
            eh_scaling=eh_scaling,
            eh_kaiming=True,
            head_bias=bool(hb_s),
            ffn_bias_delta=ffn_bias_delta,
            parent_mode=p_mode,
        )
        return MethodSpec(name=name, family="delta", parent_mode=p_mode, delta_spec=ds)

    # delta_K256_ffn_full (isolates emb/head compression)
    m = re.fullmatch(r"delta(?:_(freq|salloss|salgrad))?_K(\d+)_ffn_full", name)
    if m:
        sel_tag, k_s = m.groups()
        sel_map = {"freq": "freq", "salloss": "salient_loss", "salgrad": "salient_grad"}
        ds = DeltaSpec(
            emb_mode="sparse",
            head_mode="sparse",
            ffn_mode="full",
            ln_mode=ln_mode,
            k_emb=int(k_s),
            k_head=int(k_s),
            sparse_select=sel_map[sel_tag] if sel_tag else sparse_select,
            tie_sparse_idx=tie_sparse_idx,
            parent_mode=p_mode,
        )
        return MethodSpec(name=name, family="delta", parent_mode=p_mode, delta_spec=ds)

    # delta_eh_full_r16 (isolates FFN compression)
    m = re.fullmatch(r"delta_eh_full_r(\d+)(?:_s([0-9.]+))?", name)
    if m:
        r_s, sc_s = m.groups()
        ds = DeltaSpec(
            emb_mode="full",
            head_mode="full",
            ffn_mode="lora",
            ln_mode=ln_mode,
            r_ff=int(r_s),
            lora_scaling=float(sc_s) if sc_s else lora_scaling,
            ffn_bias_delta=ffn_bias_delta,
            parent_mode=p_mode,
        )
        return MethodSpec(name=name, family="delta", parent_mode=p_mode, delta_spec=ds)

    # delta_eh_none_r16 (lower bound: frozen parent emb/head + LoRA FFN)
    m = re.fullmatch(r"delta_eh_none_r(\d+)(?:_s([0-9.]+))?", name)
    if m:
        r_s, sc_s = m.groups()
        ds = DeltaSpec(
            emb_mode="none",
            head_mode="none",
            ffn_mode="lora",
            ln_mode=ln_mode,
            r_ff=int(r_s),
            lora_scaling=float(sc_s) if sc_s else lora_scaling,
            ffn_bias_delta=ffn_bias_delta,
            parent_mode=p_mode,
        )
        return MethodSpec(name=name, family="delta", parent_mode=p_mode, delta_spec=ds)

    # delta_K256_ffn_none (sparse emb/head only, frozen parent FFN)
    m = re.fullmatch(r"delta(?:_(freq|salloss|salgrad))?_K(\d+)_ffn_none", name)
    if m:
        sel_tag, k_s = m.groups()
        sel_map = {"freq": "freq", "salloss": "salient_loss", "salgrad": "salient_grad"}
        ds = DeltaSpec(
            emb_mode="sparse",
            head_mode="sparse",
            ffn_mode="none",
            ln_mode=ln_mode,
            k_emb=int(k_s),
            k_head=int(k_s),
            sparse_select=sel_map[sel_tag] if sel_tag else sparse_select,
            tie_sparse_idx=tie_sparse_idx,
            parent_mode=p_mode,
        )
        return MethodSpec(name=name, family="delta", parent_mode=p_mode, delta_spec=ds)

    raise ValueError(f"Unknown Exp 7 method name: {name}")


def _token_test_coverage(idx_list: Optional[List[int]], test_seqs: torch.Tensor, is_target: bool) -> Optional[float]:
    if idx_list is None:
        return None
    arr = test_seqs[:, 1:].numpy().ravel() if is_target else test_seqs[:, :-1].numpy().ravel()
    s = set(idx_list)
    hits = sum(1 for t in arr if int(t) in s)
    return float(hits) / max(1.0, float(arr.size))


@torch.no_grad()
def _eval_single_region_domain(model: Any, region_idx: int, seqs: torch.Tensor, batch_size: int = 64) -> float:
    model.eval()
    tot = 0.0
    n = seqs.shape[0]
    for s in range(0, n, batch_size):
        b = seqs[s : s + batch_size]
        tot += float(model._forward_single_region(b, region_idx).sum().item())
    model.train()
    return tot / float(n)


@torch.no_grad()
def _eval_routed_domain(
    model: Any,
    trackers: List[Any],
    unigram_nll: torch.Tensor,
    ood_gamma: float,
    ood_margin: float,
    seqs: torch.Tensor,
    batch_size: int = 64,
) -> float:
    model.eval()
    tot = 0.0
    n = seqs.shape[0]
    for s in range(0, n, batch_size):
        b = seqs[s : s + batch_size]
        bids, _, _ = _score_bids(model, trackers, b[:, :-1], unigram_nll, ood_gamma, ood_margin)
        r_ids = bids.argmax(dim=-1)
        tot += float(model.forward_with_regions(b, r_ids).sum().item())
    model.train()
    return tot / float(n)


def run_exp7_single(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    mspec: MethodSpec,
    rcfg: Exp4RunConfig,
    check_all_frozen: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(rcfg.seed)
    np.random.seed(rcfg.seed)
    rng = np.random.default_rng(rcfg.seed + 77777)
    parent_rng = np.random.default_rng(rcfg.seed + 99991)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    audit_tokens = bundle["audit_tokens"]
    audit_domains = bundle["audit_domains"]
    unigram_nll = bundle["unigram_nll"]
    dom_indices = [np.where(train_domains == d)[0] for d in range(5)]

    stage_schedule = build_exp4_schedule(rcfg.scenario)
    if mspec.family == "transfer":
        model: Any = TransferModularBrainGPT(model_cfg, n_regions=1, per_region_ln=True, per_region_pos=False)
    else:
        assert mspec.delta_spec is not None
        model = CompressedDeltaBrainGPT(model_cfg, delta_spec=mspec.delta_spec)

    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)
    bid_opts = [torch.optim.AdamW(model.bidders[0].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4)]
    replays = [RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len)]
    trackers = [_make_tracker(rcfg, model_cfg.vocab_size)]
    ood_buf = OODCoherenceBuffer(
        model_cfg.vocab_size, model_cfg.seq_len, capacity=rcfg.buf_capacity, n_buckets=rcfg.bigram_buckets
    )
    region_frozen: List[bool] = [False]
    # Post-hoc diagnostic: tracks how many clean train seqs of each domain routed to each region
    region_train_dom_counts = np.zeros((max(rcfg.max_regions, 6), 5), dtype=np.int64)

    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    fwd_flop_1 = gpt_forward_flops_per_seq(model_cfg)
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)

    B = rcfg.batch_size
    stage_budget = float(rcfg.steps_per_stage * B) * train_flop_1
    ramp_flops = float(rcfg.ramp_steps * B) * train_flop_1
    total_flops_train = 0.0
    total_flops_ovh = 0.0
    total_flops_parent_sel = 0.0
    total_flops_tok_sel = 0.0
    total_flops_delta_merge = 0.0

    steps_since_spawn = 0
    spawn_events: List[Dict[str, Any]] = []
    global_step = 0
    stage_evals: List[Dict[str, Any]] = []
    mastered_loss: Dict[int, float] = {}
    stage_routing_hist: List[Dict[str, Any]] = []

    # Frozen region drift snapshots: region_idx -> (probe_dom_idx, ref_loss)
    frozen_refs: Dict[int, Tuple[int, float]] = {}
    max_frozen_drift_all = 0.0
    max_frozen_r0_drift = 0.0

    # Active post-spawn learning curve trackers
    active_curve: Optional[Dict[str, Any]] = None
    spawn_curves: List[Dict[str, Any]] = []

    def record_curve_point(offset: int) -> None:
        if active_curve is None:
            return
        d_cur = active_curve["true_dom"]
        r_cur = active_curve["region_idx"]
        c_loss = _eval_single_region_domain(model, r_cur, test_tokens[d_cur, :256])
        active_curve["offsets"].append(int(offset))
        active_curve["child_loss"].append(float(c_loss))

    for stage_idx, true_dom in enumerate(stage_schedule):
        stage_flops = 0.0
        stage_route_counts = np.zeros((5, max(rcfg.max_regions, 4)), dtype=np.int64)
        stage_spawns_before = len(spawn_events)

        while stage_flops + B * train_flop_1 <= stage_budget:
            global_step += 1
            steps_since_spawn += 1
            batch, batch_doms = sample_exp4_batch(
                rng,
                train_tokens,
                dom_indices,
                rcfg.scenario,
                "auction_full_eh_ln",
                stage_schedule,
                stage_idx,
                B,
                stage_flops,
                ramp_flops,
                rcfg.junk_frac,
            )
            x_in = batch[:, :-1]
            n_reg = model.n_regions

            f_ov = B * (n_reg * bid_fwd_1 + hashed_bigram_score_flops_per_seq(model_cfg, n_reg))
            bids, _, dists = _score_bids(model, trackers, x_in, unigram_nll, rcfg.ood_gamma, rcfg.ood_margin)
            frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
            active_ids = [e for e in range(n_reg) if not region_frozen[e]]

            _, r_ids = bids.max(dim=-1)
            min_dists, _ = dists.min(dim=-1)
            ood_threshs = _tracker_ood_thresholds(trackers, rcfg.spawn_dist_thresh)
            ood_mask = (dists > ood_threshs).all(dim=-1)

            if frozen_ids and active_ids and steps_since_spawn < rcfg.spawn_cooldown:
                ood_for_frozen = (dists[:, frozen_ids] > ood_threshs[:, frozen_ids]).all(dim=-1)
                if torch.any(ood_for_frozen):
                    r_ids = r_ids.clone()
                    r_ids[ood_for_frozen] = active_ids[-1]

            n_new_ood = 0
            if steps_since_spawn >= rcfg.ood_settle_steps and n_reg < rcfg.max_regions and torch.any(ood_mask):
                ood_seqs = batch[ood_mask].detach()
                ood_buf.add(ood_seqs)
                n_new_ood = int(ood_seqs.shape[0])

            should_spawn = False
            coh_seqs: Optional[torch.Tensor] = None
            probe_loss = None
            coh_mi = 0.0

            if (
                steps_since_spawn >= rcfg.spawn_cooldown
                and n_reg < rcfg.max_regions
                and n_new_ood > 0
                and float(ood_mask.float().mean().item()) >= rcfg.min_spawn_ood_frac
                and ood_buf.size >= rcfg.min_buf
            ):
                is_coh, coh_seqs, coh_mi = _check_coherence_ext(
                    ood_buf,
                    min_buf=rcfg.min_buf,
                    min_coherent=rcfg.min_coherent,
                    min_mi_gain=rcfg.min_mi_gain,
                    alpha=rcfg.bigram_alpha,
                    use_exact=False,
                )
                f_ov += float(ood_buf.size * 12 * model_cfg.seq_len)
                if is_coh and coh_seqs is not None and coh_seqs.shape[0] > 0:
                    probe_batch = coh_seqs[:32]
                    probe_bids, _, _ = _score_bids(
                        model, trackers, probe_batch[:, :-1], unigram_nll, rcfg.ood_gamma, rcfg.ood_margin
                    )
                    probe_r = probe_bids.argmax(dim=-1)
                    with torch.no_grad():
                        probe_loss = float(model.forward_with_regions(probe_batch, probe_r).mean().item())
                    f_ov += probe_batch.shape[0] * (fwd_flop_1 + n_reg * bid_fwd_1)
                    if probe_loss > rcfg.spawn_loss_thresh:
                        should_spawn = True

            if should_spawn:
                assert coh_seqs is not None
                probe_batch = coh_seqs[:32]
                # Finish previous curve before spawning a new region
                if active_curve is not None:
                    spawn_curves.append(active_curve)
                    active_curve = None

                # Snapshot ALL newly-to-be-frozen regions (ref loss on their dominant domain)
                if check_all_frozen:
                    for old_e in range(n_reg):
                        if old_e not in frozen_refs:
                            dom_e = int(np.argmax(region_train_dom_counts[old_e, :4]))
                            ref_l = _eval_single_region_domain(model, old_e, test_tokens[dom_e, :64])
                            frozen_refs[old_e] = (dom_e, ref_l)

                # Evaluate ALL candidate parents on probe_batch (zero labels, zero replay!)
                cand_losses, cand_bids = model.candidate_parent_scores(
                    probe_batch, trackers, unigram_nll, rcfg.ood_gamma, rcfg.ood_margin
                )
                loss_best_parent = int(np.argmin(cand_losses))
                bid_best_parent = int(np.argmax(cand_bids))

                # Bill honest FLOPs for parent selection
                # (Exp 4 probe already scored 1 region/seq + all n_reg bidders; extra is (n_reg - 1) forward passes)
                if mspec.parent_mode == "best_loss" and n_reg > 1:
                    f_ps = float((n_reg - 1) * probe_batch.shape[0]) * fwd_flop_1
                    f_ov += f_ps
                    total_flops_parent_sel += f_ps

                if mspec.parent_mode == "cold":
                    chosen_parent = -1
                elif mspec.parent_mode == "r0":
                    chosen_parent = 0
                elif mspec.parent_mode == "random":
                    chosen_parent = int(parent_rng.integers(0, n_reg))
                elif mspec.parent_mode == "best_bid":
                    chosen_parent = bid_best_parent
                elif mspec.parent_mode == "best_loss":
                    chosen_parent = loss_best_parent
                else:
                    raise ValueError(f"Unknown parent_mode: {mspec.parent_mode}")

                # Permanently freeze all existing regions and bidders
                for old_e in range(n_reg):
                    region_frozen[old_e] = True
                    trackers[old_e].frozen = True
                    for p in model.bidders[old_e].parameters():
                        p.requires_grad = False

                cov_emb = None
                cov_head = None
                child_fp = None
                child_i32 = 0
                if mspec.family == "transfer":
                    new_idx = model.spawn_with_parent(
                        parent_idx=chosen_parent,
                        init_mode=mspec.init_mode,
                        freeze_existing=True,
                    )
                    init_loss_same_check = None
                else:
                    parent_pre_loss = float(
                        model._forward_single_region(probe_batch, chosen_parent).mean().item()
                    )
                    new_idx, dmeta = model.spawn_delta_region(
                        parent_idx=chosen_parent,
                        coh_seqs=coh_seqs,
                        freeze_existing=True,
                    )
                    f_ts = float(dmeta["select_flops"])
                    f_ov += f_ts
                    total_flops_tok_sel += f_ts
                    cov_emb = _token_test_coverage(dmeta["emb_idx"], test_tokens[true_dom], is_target=False)
                    cov_head = _token_test_coverage(dmeta["head_idx"], test_tokens[true_dom], is_target=True)
                    child_fp = dmeta["child_float_params"]
                    child_i32 = dmeta["child_index_int32"]
                    with torch.no_grad():
                        child_post_loss = float(
                            model._forward_single_region(probe_batch, new_idx).mean().item()
                        )
                    init_loss_same_check = abs(child_post_loss - parent_pre_loss)

                region_frozen.append(False)
                bid_opts.append(
                    torch.optim.AdamW(model.bidders[new_idx].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4)
                )
                replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))
                new_tr = _make_tracker(rcfg, model_cfg.vocab_size)
                new_tr.seed_clean(coh_seqs[:, :-1])
                trackers.append(new_tr)
                lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

                # Record parent's dominant domain strictly for post-hoc reporting
                parent_dom = (
                    int(np.argmax(region_train_dom_counts[chosen_parent, :4]))
                    if chosen_parent >= 0
                    else -1
                )
                spawn_events.append(
                    {
                        "stage_idx": stage_idx,
                        "true_dom": int(true_dom),
                        "global_step": int(global_step),
                        "new_region": int(new_idx),
                        "parent_idx": int(chosen_parent),
                        "parent_dom": int(parent_dom),
                        "parent_mode": mspec.parent_mode,
                        "cand_losses": [round(v, 4) for v in cand_losses],
                        "cand_bids": [round(v, 4) for v in cand_bids],
                        "loss_best_parent": int(loss_best_parent),
                        "bid_best_parent": int(bid_best_parent),
                        "parent_matches_bid": bool(loss_best_parent == bid_best_parent),
                        "min_dist": round(float(min_dists.mean().item()), 3),
                        "ood_frac": round(float(ood_mask.float().mean().item()), 3),
                        "coh_mi": round(coh_mi, 3),
                        "probe_loss": round(probe_loss, 3) if probe_loss is not None else None,
                        "junk_in_batch": int((batch_doms == 4).sum()),
                        "n_coh_seqs": int(coh_seqs.shape[0]),
                        "emb_k_test_cov": round(cov_emb, 4) if cov_emb is not None else None,
                        "head_k_test_cov": round(cov_head, 4) if cov_head is not None else None,
                        "child_float_params": child_fp,
                        "child_index_int32": child_i32,
                        "init_parent_child_diff": float(init_loss_same_check) if init_loss_same_check is not None else None,
                    }
                )
                steps_since_spawn = 0
                ood_buf.clear()
                n_reg = model.n_regions

                ood_for_old = (dists > ood_threshs).all(dim=-1)
                r_ids = r_ids.clone()
                r_ids[ood_for_old] = new_idx

                # Start tracking post-spawn learning curve at offset 0 (BEFORE first grad step!)
                active_curve = {
                    "region_idx": int(new_idx),
                    "stage_idx": int(stage_idx),
                    "true_dom": int(true_dom),
                    "spawn_step": int(global_step),
                    "parent_idx": int(chosen_parent),
                    "parent_dom": int(parent_dom),
                    "offsets": [],
                    "child_loss": [],
                    "routed_loss": [],
                }
                record_curve_point(0)

            # Bill honest LoRA merge / sparse scatter overhead for every region executed in this batch
            if mspec.family == "delta":
                f_dm = 0.0
                for e in range(n_reg):
                    if torch.any(r_ids == e):
                        f_dm += model.delta_extra_flops_per_batch(e)
                f_ov += f_dm
                total_flops_delta_merge += f_dm

            lm_opt.zero_grad(set_to_none=True)
            losses = model.forward_with_regions(batch, r_ids)
            if losses.requires_grad:
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                lm_opt.step()

            # Record post-spawn learning curve checkpoints (+5, +10, +20, +40, +60, +80, +100)
            if active_curve is not None and steps_since_spawn in EARLY_OFFSETS and steps_since_spawn > 0:
                record_curve_point(steps_since_spawn)

            f_tr = B * train_flop_1
            l_np = losses.detach().cpu().numpy()
            targets = np.clip(-l_np, -10.0, 0.0).astype(np.float32)
            winners_np = r_ids.cpu().numpy()

            for e in range(n_reg):
                if region_frozen[e]:
                    continue
                idx_e = np.where(winners_np == e)[0]
                if len(idx_e) > 0:
                    idx_t = torch.from_numpy(idx_e)
                    trackers[e].update(x_in[idx_t].detach())
                    f_ov += len(idx_e) * hashed_bigram_update_flops_per_seq(model_cfg)
                    replays[e].add(x_in[idx_t].detach(), torch.from_numpy(targets[idx_e]))
                if replays[e].size >= 16:
                    rx, ry = replays[e].sample(rcfg.replay_batch, rng)
                    bid_opts[e].zero_grad(set_to_none=True)
                    pred = model.bidders[e](rx, model.tok_emb.weight, unigram_nll)
                    F.smooth_l1_loss(pred, ry).backward()
                    torch.nn.utils.clip_grad_norm_(model.bidders[e].parameters(), 1.0)
                    bid_opts[e].step()
                    f_ov += rx.shape[0] * bid_tr_1

            total_flops_train += f_tr
            total_flops_ovh += f_ov
            stage_flops += f_tr + f_ov

            for d_b, r_b in zip(batch_doms, winners_np):
                ri, di = int(r_b), int(d_b)
                if ri < stage_route_counts.shape[1]:
                    stage_route_counts[di, ri] += 1
                if ri < region_train_dom_counts.shape[0]:
                    region_train_dom_counts[ri, di] += 1

        # Verify zero drift on EVERY frozen region (including chained parents!)
        if check_all_frozen and frozen_refs:
            for fe, (dom_e, ref_l) in frozen_refs.items():
                cur_l = _eval_single_region_domain(model, fe, test_tokens[dom_e, :64])
                drift = abs(cur_l - ref_l)
                max_frozen_drift_all = max(max_frozen_drift_all, drift)
                if fe == 0:
                    max_frozen_r0_drift = max(max_frozen_r0_drift, drift)

        ev = _evaluate(
            model,
            test_tokens,
            audit_tokens,
            audit_domains,
            unigram_nll,
            trackers=trackers,
            ood_gamma=rcfg.ood_gamma,
            ood_margin=rcfg.ood_margin,
        )
        ev["stage_idx"] = stage_idx
        ev["true_dom"] = true_dom
        ev["spawns_this_stage"] = len(spawn_events) - stage_spawns_before
        stage_evals.append(ev)
        if true_dom not in mastered_loss:
            mastered_loss[true_dom] = ev["per_domain_loss"][true_dom]
        stage_routing_hist.append(
            {
                "stage_idx": stage_idx,
                "true_dom": true_dom,
                "counts": stage_route_counts[:, : model.n_regions].tolist(),
            }
        )

    if active_curve is not None:
        spawn_curves.append(active_curve)

    final_ev = stage_evals[-1]
    forgetting_per_dom = [final_ev["per_domain_loss"][d] - mastered_loss[d] for d in range(3)]
    tot_f = total_flops_train + total_flops_ovh
    pstats = model.count_params()

    return {
        "scenario": rcfg.scenario,
        "method": mspec.name,
        "family": mspec.family,
        "parent_mode": mspec.parent_mode,
        "seed": int(rcfg.seed),
        "global_steps": int(global_step),
        "wall_sec": round(time.time() - t0, 2),
        "params": pstats,
        "parent_ids": [int(p) for p in model.parent_ids],
        "flops": {
            "train": total_flops_train,
            "overhead": total_flops_ovh,
            "parent_sel": total_flops_parent_sel,
            "tok_sel": total_flops_tok_sel,
            "delta_merge": total_flops_delta_merge,
            "total": tot_f,
            "overhead_frac": (total_flops_ovh / tot_f) if tot_f > 0 else 0.0,
        },
        "spawn_events": spawn_events,
        "spawn_curves": spawn_curves,
        "n_regions_final": int(model.n_regions),
        "final_per_domain": final_ev["per_domain_loss"],
        "final_mean_loss": final_ev["mean_loss"],
        "final_max_loss": float(np.max(final_ev["per_domain_loss"])),
        "forgetting_per_dom": forgetting_per_dom,
        "mean_forgetting": float(np.mean(forgetting_per_dom)),
        "final_nmi": final_ev["nmi"],
        "final_purity": final_ev["purity"],
        "final_conf_mat": final_ev["conf_mat"],
        "final_junk_routes": final_ev["junk_routes"],
        "max_frozen_drift_all": float(max_frozen_drift_all),
        "max_frozen_r0_drift": float(max_frozen_r0_drift),
        "stage_evals": stage_evals,
    }


def _extract_dom_curve(run: Dict[str, Any], dom: int, offset: int, key: str = "child_loss") -> Optional[float]:
    # Take the FIRST spawn belonging to domain `dom`
    for c in run.get("spawn_curves", []):
        if c["true_dom"] == dom and offset in c["offsets"]:
            idx = c["offsets"].index(offset)
            return float(c[key][idx])
    return None


def summarize_results(results: List[Dict[str, Any]], domain_names: List[str], scenario: str) -> Dict[str, Any]:
    methods = list(dict.fromkeys(r["method"] for r in results))
    by_m = {m: [r for r in results if r["method"] == m] for m in methods}
    sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0

    ref_params = None
    if "full_cold" in by_m:
        ref_params = float(np.mean([r["params"]["total_stored_fp32_equiv"] for r in by_m["full_cold"]]))
    elif methods:
        ref_params = float(np.mean([r["params"]["total_stored_fp32_equiv"] for r in by_m[methods[0]]]))

    print("\n" + "=" * 152)
    print(f"SCENARIO: {scenario} | domains={domain_names[:4]}")
    print(
        f"{'Method':<24} | {'All-4 Mean':>13} | {'Worst':>6} | {'Forgetting':>10} | "
        f"{'Params(fp32eq)':>14} | {'%Cold':>6} | {'R20xR0':>6} | "
        f"{'d0/d1/d2/d3':>22} | {'Reg':>3} | {'NMI':>5} | {'Drift':>8} | {'Ovh%':>5}"
    )
    print("-" * 152)
    summary: Dict[str, Any] = {}
    for m in methods:
        runs = by_m[m]
        all4 = np.array([r["final_mean_loss"] for r in runs])
        worst = np.array([r["final_max_loss"] for r in runs])
        fgt = np.array([r["mean_forgetting"] for r in runs])
        per_d = np.mean([r["final_per_domain"] for r in runs], axis=0)
        tot_p = float(np.mean([r["params"]["total_lm_params"] for r in runs]))
        tot_eq = float(np.mean([r["params"]["total_stored_fp32_equiv"] for r in runs]))
        tot_i32 = float(np.mean([r["params"]["total_index_int32"] for r in runs]))
        r0_p = float(np.mean([r["params"]["base_r0_params"] for r in runs]))
        r20_p = float(np.mean([r["params"].get("extrap_r20_fp32_equiv", r["params"]["extrap_r20_params"]) for r in runs]))
        nreg = float(np.mean([r["n_regions_final"] for r in runs]))
        nmi = float(np.mean([r["final_nmi"] for r in runs]))
        pur = float(np.mean([r["final_purity"] for r in runs]))
        ovh = float(np.mean([100.0 * r["flops"]["overhead_frac"] for r in runs]))
        drift = float(max(r["max_frozen_drift_all"] for r in runs))
        pct_cold = (100.0 * tot_eq / ref_params) if ref_params else 100.0
        d_str = "/".join(f"{v:.2f}" for v in per_d)
        print(
            f"{m:<24} | {all4.mean():6.3f}±{sd(all4):5.3f} | {worst.mean():6.3f} | "
            f"{fgt.mean():+10.4f} | {tot_eq:14,.0f} | {pct_cold:5.1f}% | {r20_p/r0_p:5.2f}x | "
            f"{d_str:>22} | {nreg:3.1f} | {nmi:5.3f} | {drift:8.2e} | {ovh:4.2f}%"
        )

        # Early-stage transfer metrics averaged over spawned domains d1, d2, d3
        early: Dict[str, Dict[str, float]] = {}
        for off in (0, 20, 40, 60):
            vals_all_dom = []
            per_dom_off = {}
            for d in (1, 2, 3):
                dv = [v for v in (_extract_dom_curve(r, d, off, "child_loss") for r in runs) if v is not None]
                if dv:
                    per_dom_off[f"d{d}"] = float(np.mean(dv))
                    vals_all_dom.append(float(np.mean(dv)))
            if vals_all_dom:
                early[f"step_{off}"] = {"mean_d123": float(np.mean(vals_all_dom)), **per_dom_off}

        summary[m] = {
            "n_seeds": len(runs),
            "all4_mean": float(all4.mean()),
            "all4_std": sd(all4),
            "worst_mean": float(worst.mean()),
            "forgetting_mean": float(fgt.mean()),
            "forgetting_std": sd(fgt),
            "per_domain_mean": per_d.tolist(),
            "total_lm_params_mean": tot_p,
            "total_index_int32_mean": tot_i32,
            "total_stored_fp32_equiv_mean": tot_eq,
            "pct_of_cold_params": float(pct_cold),
            "base_r0_params": r0_p,
            "extrap_r20_fp32_equiv": r20_p,
            "extrap_r20_over_r0": float(r20_p / r0_p),
            "n_regions_mean": nreg,
            "nmi_mean": nmi,
            "purity_mean": pur,
            "overhead_pct": ovh,
            "max_frozen_drift_all": drift,
            "early_transfer": early,
        }
    print("=" * 152)

    # Print early-stage transfer table (+20, +40, +60 steps after spawn)
    print(f"\nEarly-Stage Transfer (mean child test loss on d1/d2/d3 at +0/+20/+40/+60 steps post-spawn):")
    print(f"{'Method':<24} | {'+0':>7} | {'+20':>7} | {'+40':>7} | {'+60':>7} | {'d1@20':>6} {'d2@20':>6} {'d3@20':>6}")
    print("-" * 92)
    for m in methods:
        et = summary[m]["early_transfer"]
        g = lambda k, sub="mean_d123": f"{et[k][sub]:7.3f}" if (k in et and sub in et[k]) else "    n/a"
        gd = lambda d: f"{et['step_20'][d]:6.2f}" if ("step_20" in et and d in et["step_20"]) else "   n/a"
        print(f"{m:<24} | {g('step_0')} | {g('step_20')} | {g('step_40')} | {g('step_60')} | {gd('d1')} {gd('d2')} {gd('d3')}")

    # Print actual parent selections
    print("\nParent selections (first spawn per domain):")
    for m in methods:
        if m == "full_cold":
            continue
        lines = []
        for r in by_m[m]:
            evs = []
            for e in r["spawn_events"]:
                dn = domain_names[e["true_dom"]]
                pn = f"R{e['parent_idx']}({domain_names[e['parent_dom']]})" if e["parent_idx"] >= 0 else "COLD"
                lb = e["loss_best_parent"]
                bb = e["bid_best_parent"]
                cov = f",cov={e['emb_k_test_cov']*100:.0f}%/{e['head_k_test_cov']*100:.0f}%" if e.get("emb_k_test_cov") is not None else ""
                evs.append(f"R{e['new_region']}[{dn}]<-{pn}(lb={lb},bb={bb}{cov})")
            lines.append(f"s{r['seed']}: " + ", ".join(evs))
        print(f"  {m:<24}: " + " | ".join(lines))

    # Paired t-tests vs full_cold and vs full_warm
    for ref in ("full_cold", "full_warm"):
        if ref in by_m and len(by_m[ref]) >= 2:
            rr = sorted(by_m[ref], key=lambda x: x["seed"])
            r_vals = np.array([x["final_mean_loss"] for x in rr])
            summary.setdefault("paired_tests", {})[ref] = {}
            print(f"\nPaired t-tests on Final All-4 Loss (method - {ref}):")
            for m in methods:
                if m == ref or len(by_m[m]) != len(rr):
                    continue
                mr = sorted(by_m[m], key=lambda x: x["seed"])
                m_vals = np.array([x["final_mean_loss"] for x in mr])
                diff = m_vals - r_vals
                t_s, p_v = (0.0, 1.0) if np.allclose(diff, 0.0) else ttest_rel(m_vals, r_vals)
                summary["paired_tests"][ref][m] = {
                    "diff_mean": float(diff.mean()),
                    "diff_std": sd(diff),
                    "t_stat": float(t_s),
                    "p_val": float(p_v),
                }
                print(f"  {m:<24} - {ref:<10}: delta={diff.mean():+.4f}±{sd(diff):.4f} (t={t_s:+.2f}, p={p_v:.4f})")

    return summary


def _palette_for(m: str) -> Tuple[str, str]:
    table = {
        "full_cold": ("#7f8c8d", "--"),
        "exp4_clone_r0": ("#e67e22", "-."),
        "full_rand_parent": ("#d9534f", ":"),
        "full_warm_r0": ("#f39c12", "-."),
        "full_warm": ("#0275d8", "-"),
        "full_warm_bid": ("#17a2b8", "--"),
    }
    if m in table:
        return table[m]
    if "eh_lr" in m or "eh_shU" in m:
        return ("#c0392b", "-") if "shU" in m else ("#e74c3c", ":")
    if "eh_none" in m:
        return ("#95a5a6", ":")
    if "ffn_full" in m:
        return ("#9b59b6", "-.")
    if "eh_full" in m:
        return ("#8e44ad", "--")
    if "freq" in m:
        return ("#e67e22", "--")
    if "K128" in m:
        return ("#2ecc71", "-")
    if "K256" in m:
        return ("#27ae60", "-")
    if "K384" in m:
        return ("#16a085", "-")
    if "K512" in m:
        return ("#1abc9c", "-")
    return ("#2c3e50", "-")


def plot_transfer_curves(data: Dict[str, Any], out_png: Path, title: str) -> None:
    scenarios = list(data["scenarios"].keys())
    n_sc = len(scenarios)
    fig, axes = plt.subplots(n_sc, 3, figsize=(15.5, 4.6 * n_sc), squeeze=False)

    for row, sc in enumerate(scenarios):
        sc_data = data["scenarios"][sc]
        results = sc_data["results"]
        dom_names = sc_data["domain_names"]
        methods = list(dict.fromkeys(r["method"] for r in results))

        for col, d in enumerate((1, 2, 3)):
            ax = axes[row, col]
            for m in methods:
                runs = [r for r in results if r["method"] == m]
                color, ls = _palette_for(m)
                xs = []
                ys_mu = []
                ys_sd = []
                for off in EARLY_OFFSETS:
                    vals = [v for v in (_extract_dom_curve(r, d, off, "child_loss") for r in runs) if v is not None]
                    if vals:
                        xs.append(off)
                        ys_mu.append(float(np.mean(vals)))
                        ys_sd.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                if xs:
                    xa = np.asarray(xs)
                    ya = np.asarray(ys_mu)
                    sa = np.asarray(ys_sd)
                    ax.plot(xa, ya, label=m, color=color, linestyle=ls, marker="o", markersize=3.5, lw=1.9)
                    if len(runs) > 1:
                        ax.fill_between(xa, ya - sa, ya + sa, color=color, alpha=0.12)
            ax.set_title(f"{sc} — d{d}: {dom_names[d]}", fontsize=11, fontweight="bold")
            ax.set_xlabel("Steps after spawn")
            if col == 0:
                ax.set_ylabel("Test Loss (nats)")
            ax.grid(True, alpha=0.3)
            if row == 0 and col == 2:
                ax.legend(fontsize=7.6, loc="upper right")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_pareto_compression(data: Dict[str, Any], out_png: Path, title: str) -> None:
    scenarios = list(data["scenarios"].keys())
    n_sc = len(scenarios)
    fig, axes = plt.subplots(n_sc, 2, figsize=(13.2, 4.9 * n_sc), squeeze=False)

    for row, sc in enumerate(scenarios):
        sc_data = data["scenarios"][sc]
        summ = sc_data["summary"]
        methods = [m for m in summ if m != "paired_tests"]

        # Col 0: Final All-4 Loss vs % of full_cold stored params (fp32-equiv incl. int32 indices)
        ax = axes[row, 0]
        for m in methods:
            s = summ[m]
            color, _ = _palette_for(m)
            x = s["pct_of_cold_params"]
            y = s["all4_mean"]
            ye = s["all4_std"]
            marker = "s" if m.startswith("full_") or m == "exp4_clone_r0" else "o"
            ax.errorbar(x, y, yerr=ye, fmt=marker, color=color, markersize=8, capsize=3, elinewidth=1.3, zorder=4)
            dx, dy = 1.3, 0.0
            ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, va="center")
        if "full_warm" in summ:
            ax.axhline(summ["full_warm"]["all4_mean"], color="#0275d8", ls=":", lw=1.1, alpha=0.6, label="full_warm loss")
        ax.axvline(50.0, color="#27ae60", ls="--", lw=1.0, alpha=0.5, label="50% cold params")
        ax.axvline(40.0, color="#16a085", ls="--", lw=1.0, alpha=0.5, label="40% cold params")
        ax.set_xlabel("Stored Params (% of full_cold, incl. int32 indices)")
        ax.set_ylabel("Final All-4 Test Loss (nats)")
        ax.set_title(f"{sc}: Accuracy vs Stored Params Pareto", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")

        # Col 1: Parameter Growth Projection R=1..20 (multiples of single-region R0)
        ax = axes[row, 1]
        rs = np.arange(1, 21)
        seen_labels = set()
        for m in methods:
            s = summ[m]
            # Show key representative curves cleanly
            if m not in ("full_cold", "full_warm") and not m.startswith("delta_"):
                continue
            if m == "full_warm":
                continue
            base = s["base_r0_params"]
            avg_child = (s["total_stored_fp32_equiv_mean"] - base) / max(1.0, s["n_regions_mean"] - 1.0)
            mults = (base + (rs - 1) * avg_child) / base
            color, ls = _palette_for(m)
            lbl = f"{m} (R20={mults[-1]:.1f}×)"
            if lbl in seen_labels:
                continue
            seen_labels.add(lbl)
            ax.plot(rs, mults, color=color, linestyle=ls, lw=2.0, label=lbl)
        ax.set_xlabel("Number of Regions (R)")
        ax.set_ylabel("Stored Params / Single Region (×R0)")
        ax.set_title(f"{sc}: Parameter Growth Scaling (R=1..20)", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_parent_heatmap(data: Dict[str, Any], out_png: Path, title: str) -> None:
    scenarios = list(data["scenarios"].keys())
    n_sc = len(scenarios)
    fig, axes = plt.subplots(1, n_sc, figsize=(6.2 * n_sc, 4.8), squeeze=False)
    for col, sc in enumerate(scenarios):
        ax = axes[0, col]
        sc_data = data["scenarios"][sc]
        dom_names = sc_data["domain_names"][:4]
        results = sc_data["results"]
        pick_runs = [r for r in results if r["method"] == "full_warm"]
        if not pick_runs:
            pick_runs = [r for r in results if r.get("parent_mode") == "best_loss"]
        mat = np.zeros((4, 4), dtype=np.float64)
        for r in pick_runs:
            seen_d = set()
            for e in r["spawn_events"]:
                d = int(e["true_dom"])
                p_dom = int(e["parent_dom"])
                if d not in seen_d and 0 <= p_dom < 4:
                    mat[d, p_dom] += 1.0
                    seen_d.add(d)
        im = ax.imshow(mat, cmap="Blues", aspect="auto")
        ax.set_xticks(range(4))
        ax.set_xticklabels(dom_names, fontsize=9)
        ax.set_yticks(range(4))
        ax.set_yticklabels(dom_names, fontsize=9)
        ax.set_xlabel("Chosen Parent Domain (lowest OOD loss)")
        ax.set_ylabel("Spawned Child Domain")
        n_s = len(pick_runs)
        ax.set_title(f"{sc}: Auto Parent Selection (n={n_s} seeds)", fontsize=10.5, fontweight="bold")
        for i in range(4):
            for j in range(4):
                v = int(mat[i, j])
                if v > 0 or i > j:
                    ax.text(
                        j, i, f"{v}/{n_s}", ha="center", va="center",
                        color=("white" if v > n_s * 0.5 else "black"), fontsize=9.5, fontweight="bold"
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 7 Runner")
    ap.add_argument("--benchmarks", type=str, nargs="+", default=["real_v2048", "overlap_hard"],
                    choices=["real_v2048", "overlap_hard"])
    ap.add_argument("--methods", type=str, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps-per-stage", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-lm", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--sparse-select", type=str, default="salient_grad",
                    choices=["freq", "salient_loss", "salient_grad"])
    ap.add_argument("--lora-scaling", type=float, default=2.0)
    ap.add_argument("--eh-scaling", type=float, default=2.0)
    ap.add_argument("--tie-sparse-idx", action="store_true")
    ap.add_argument("--no-ffn-bias-delta", action="store_true")
    ap.add_argument("--ln-mode", type=str, default="full", choices=["full", "frozen"])
    ap.add_argument("--parent-mode", type=str, default=None, choices=["best_loss", "best_bid", "random", "r0"])
    ap.add_argument("--out-dir", type=str, default=str(results_dir('exp7_transfer_compression')))
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.tag}.json"

    if json_path.exists():
        full_out = json.loads(json_path.read_text())
        print(f"Resuming checkpoint: {json_path}", flush=True)
    else:
        full_out = {"args": vars(args), "scenarios": {}}

    for bm in args.benchmarks:
        if bm == "real_v2048":
            bundle = load_or_build_real_dataset(
                cache_dir=str(out_dir / "real_data_cache"),
                vocab_size=2048,
                seq_len=64,
                train_per_domain=6000,
            )
            sc = "sequential"
            tracker_cfg = dict(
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
        else:
            bundle = load_or_build_overlap_dataset(
                cache_dir=str(out_dir / "data_cache"),
                n_common_sents=1,
            )
            sc = "overlap_hard"
            tracker_cfg = dict(
                tracker_type="hashed_bigram",
                bigram_buckets=16381,
                bigram_alpha=2.0,
                warmup_seqs=64,
                purify_until_seqs=192,
                buf_capacity=96,
                min_buf=32,
                min_coherent=16,
                min_mi_gain=0.80,
                ood_gamma=4.0,
                ood_margin=0.50,
                spawn_dist_thresh=1.50,
                spawn_loss_thresh=1.40,
                spawn_cooldown=45,
            )

        model_cfg = ModelConfig(
            vocab_size=int(bundle["vocab_size"]),
            seq_len=int(bundle["seq_len"]),
            n_layers=3,
            d_model=64,
            n_heads=4,
            d_ff=256,
        )

        prev_sc = full_out["scenarios"].get(bm, {})
        sc_results: List[Dict[str, Any]] = list(prev_sc.get("results", []))
        done_keys = {(r["method"], int(r["seed"])) for r in sc_results}

        print(f"\n=== Benchmark: {bm} ({sc}) | V={model_cfg.vocab_size} T={model_cfg.seq_len} d={model_cfg.d_model} ===", flush=True)
        for seed in args.seeds:
            for mname in args.methods:
                if (mname, int(seed)) in done_keys:
                    print(f"  seed={seed} {mname:<24} | SKIP (checkpointed)", flush=True)
                    continue
                mspec = parse_method_spec(
                    mname,
                    sparse_select=args.sparse_select,
                    lora_scaling=args.lora_scaling,
                    eh_scaling=args.eh_scaling,
                    tie_sparse_idx=args.tie_sparse_idx,
                    ffn_bias_delta=not args.no_ffn_bias_delta,
                    ln_mode=args.ln_mode,
                    parent_mode_override=args.parent_mode,
                )
                rcfg = Exp4RunConfig(
                    scenario=sc,
                    method="auction_full_eh_ln",
                    seed=seed,
                    batch_size=args.batch_size,
                    steps_per_stage=args.steps_per_stage,
                    lr_lm=args.lr_lm,
                    **tracker_cfg,
                )
                res = run_exp7_single(bundle, model_cfg, mspec, rcfg, check_all_frozen=True)
                sc_results.append(res)
                done_keys.add((res["method"], int(res["seed"])))
                full_out["scenarios"][bm] = {
                    "scenario": sc,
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
                p_eq = res["params"]["total_stored_fp32_equiv"]
                e20 = [v for v in (_extract_dom_curve(res, d, 20, "child_loss") for d in (1, 2, 3)) if v is not None]
                e20_s = f" @20={np.mean(e20):.3f}" if e20 else ""
                print(
                    f"  seed={seed} {res['method']:<24} | all4={res['final_mean_loss']:.4f}{e20_s} "
                    f"fgt={res['mean_forgetting']:+.4f} [{d_str}] | p={p_eq:,} reg={res['n_regions_final']} "
                    f"NMI={res['final_nmi']:.3f} drift={res['max_frozen_drift_all']:.1e} "
                    f"st={res['global_steps']} ovh={res['flops']['overhead_frac']*100:4.2f}% ({res['wall_sec']:.1f}s)",
                    flush=True,
                )

        summary = summarize_results(sc_results, list(bundle["domain_names"]), bm)
        full_out["scenarios"][bm]["summary"] = summary
        json_path.write_text(json.dumps(full_out, indent=2))

    if not args.no_plots:
        p_curves = out_dir / f"{args.tag}_transfer_curves.png"
        p_pareto = out_dir / f"{args.tag}_pareto.png"
        p_parent = out_dir / f"{args.tag}_parents.png"
        plot_transfer_curves(full_out, p_curves, f"Exp 7: Positive Forward Transfer Curves ({args.tag})")
        plot_pareto_compression(full_out, p_pareto, f"Exp 7: Accuracy vs Stored Parameters & R=20 Scaling ({args.tag})")
        plot_parent_heatmap(full_out, p_parent, f"Exp 7: Automatic Parent Selection ({args.tag})")
        print(f"\nSaved JSON  : {json_path}\nSaved curves: {p_curves}\nSaved pareto: {p_pareto}\nSaved parent: {p_parent}")
    else:
        print(f"\nSaved JSON  : {json_path}")


if __name__ == "__main__":
    main()
