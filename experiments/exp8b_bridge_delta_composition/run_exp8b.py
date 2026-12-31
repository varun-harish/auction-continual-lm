"""
Experiment 8B Runner:
  Cross-Region Composition Part B:
    1. Zero-Shot On-the-Fly Linear Delta Composition ("LoRA Soup") at ~1.0x active FLOPs
       vs. Top-1 Frozen (1.0x) and Top-2 Logit Blend (~2.0x active FLOPs).
    2. Autonomous Multi-Parent Association / Bridge Regions (R_bridge) triggered by
       coherent surprise (surface bigram OOD OR realized LM loss surprise Delta_loss
       with strictly causal LOO bigram MI junk rejection):
         - spawn_cold              : fresh randomly-initialized full region
         - spawn_single_parent     : Exp 7 best-loss single-parent shU32+hb+r8 delta
         - bridge_multiparent_warm : Design A — optimal probe-weighted top-2 parent blend
                                     + compact shU32+hb+r8 delta (no dense parent copy!)
         - bridge_cross_gate       : Design B — read-only cross-region gated mixer /
                                     association cortex (<15% of R0 params) over frozen (e1, e2)
    Plus dense & joint_oracle baselines, exact equal FLOP budgets, 0.00e+00 parameter
    drift checks across ALL frozen regions R0-R3, 0% raw replay, and publication plots.

Strictly leaves all Experiment 1-7 files untouched.
"""

import argparse
import copy
import json
import math
import time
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
from experiments.exp8b_bridge_delta_composition.exp8b_data import build_real_comp_bundle, load_or_build_comp_synth_dataset
from experiments.exp8b_bridge_delta_composition.exp8b_models import (
    MultiParentDeltaBrainGPT,
    bridge_forward_flops_per_seq,
    default_bridge_dims,
)
from experiments.exp4_real_text_emb_ln.exp4_variants import (
    Exp4RunConfig,
    _check_coherence_ext,
    _evaluate,
    _make_tracker,
    _score_bids,
    _tracker_ood_thresholds,
)
from core.flops import (
    ModelConfig,
    bidder_forward_flops_per_seq,
    bidder_train_flops_per_seq,
    gpt_forward_flops_per_seq,
    gpt_train_flops_per_seq,
)
from core.modular_brain import ModularBrainGPT, RegionReplayBuffer, compute_nmi_and_purity
from experiments.exp7_transfer_compression.transfer_models import DeltaSpec


STEP_OFFSETS = (0, 5, 10, 20, 40, 60, 80, 100, 120)
FLOP_FRACS = (0.0, 0.20, 0.40, 0.60, 0.80, 1.0)
ALL_ADAPT_METHODS = [
    "dense",
    "joint_oracle",
    "top1_frozen",
    "spawn_cold",
    "spawn_single_parent",
    "bridge_multiparent_warm",
    "bridge_cross_gate",
]


def _default_delta_spec() -> DeltaSpec:
    """Exact Exp 7 winning Shared-U + head_bias + LoRA-r8 configuration."""
    return DeltaSpec(
        emb_mode="lowrank",
        head_mode="lowrank",
        ffn_mode="lora",
        ln_mode="full",
        r_eh=32,
        r_ff=8,
        lora_scaling=2.0,
        eh_scaling=2.0,
        eh_kaiming=True,
        tie_eh_u=True,
        head_bias=True,
        ffn_bias_delta=True,
        parent_mode="best_loss",
    )


def _benchmark_tracker_cfg(bm: str) -> Dict[str, Any]:
    if bm == "real_v2048_comp":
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
    if bm == "comp_synth":
        return dict(
            tracker_type="hashed_bigram",
            bigram_buckets=16381,
            bigram_alpha=2.0,
            warmup_seqs=64,
            purify_until_seqs=192,
            buf_capacity=96,
            min_buf=32,
            min_coherent=16,
            min_mi_gain=0.40,
            ood_gamma=4.0,
            ood_margin=0.50,
            spawn_dist_thresh=1.50,
            spawn_loss_thresh=1.00,
            spawn_cooldown=45,
        )
    raise ValueError(f"Unknown benchmark: {bm}")


def _load_benchmark_bundle(bm: str, out_dir: Path) -> Dict[str, Any]:
    if bm == "real_v2048_comp":
        return build_real_comp_bundle(
            real_cache_dir=str(out_dir / "real_data_cache"),
            vocab_size=2048,
            seq_len=64,
            train_per_domain=6000,
            comp_train_seqs=6000,
            comp_test_seqs=512,
            comp_audit_seqs=64,
            primary_pair=(1, 3),
            interleave_span=16,
            data_seed=42,
        )
    if bm == "comp_synth":
        return load_or_build_comp_synth_dataset(
            cache_dir=str(out_dir / "data_cache"),
            vocab_size=512,
            seq_len=64,
            train_per_domain=6000,
            comp_train_seqs=6000,
            data_seed=42,
        )
    raise ValueError(f"Unknown benchmark: {bm}")


@torch.no_grad()
def _eval_single_region(model: Any, region_idx: int, seqs: torch.Tensor, batch_size: int = 64) -> float:
    model.eval()
    tot = 0.0
    n = seqs.shape[0]
    for s in range(0, n, batch_size):
        b = seqs[s : s + batch_size]
        tot += float(model._forward_single_region(b, region_idx).sum().item())
    model.train()
    return tot / float(n)


@torch.no_grad()
def _eval_routed_seqs(
    model: Any,
    trackers: List[Any],
    unigram_nll: torch.Tensor,
    ood_gamma: float,
    ood_margin: float,
    seqs: torch.Tensor,
    batch_size: int = 64,
) -> Tuple[float, np.ndarray]:
    model.eval()
    tot = 0.0
    n = seqs.shape[0]
    counts = np.zeros(model.n_regions, dtype=np.int64)
    for s in range(0, n, batch_size):
        b = seqs[s : s + batch_size]
        bids, _, _ = _score_bids(model, trackers, b[:, :-1], unigram_nll, ood_gamma, ood_margin)
        r_ids = bids.argmax(dim=-1)
        tot += float(model.forward_with_regions(b, r_ids).sum().item())
        for r in r_ids.cpu().numpy():
            counts[int(r)] += 1
    model.train()
    return tot / float(n), counts


def _seq_unigram_js(seqs: torch.Tensor, trackers: List[Any], vocab_size: int) -> torch.Tensor:
    """
    Symmetric Jensen-Shannon divergence between each sequence's empirical unigram bag
    and each region tracker's ALREADY-STORED uni_counts vector (0 extra tables, 0 labels).
    Prevents composite bridge regions (A u B) from hijacking pure-parent subsets (A or B).
    """
    x = seqs[:, :-1].cpu().numpy() if seqs.shape[1] > 1 else seqs.cpu().numpy()
    B = x.shape[0]
    n_reg = len(trackers)
    out = np.empty((B, n_reg), dtype=np.float32)
    q_list = []
    q_masks = []
    for i in range(B):
        c = np.bincount(x[i], minlength=vocab_size).astype(np.float64)
        q = c / max(1.0, c.sum())
        q_list.append(q)
        q_masks.append(q > 0.0)
    for e, tr in enumerate(trackers):
        uc = np.asarray(tr.uni_counts, dtype=np.float64) + 1.0
        p = uc / uc.sum()
        for i in range(B):
            q = q_list[i]
            mq = q_masks[i]
            m = 0.5 * (p + q)
            out[i, e] = float(0.5 * ((q[mq] * np.log(q[mq] / m[mq])).sum() + (p * np.log(p / m)).sum()))
    return torch.from_numpy(out)


def _route_guarded(
    bids: torch.Tensor,
    dists: torch.Tensor,
    ood_threshs: torch.Tensor,
    js_mat: torch.Tensor,
    n_base_frozen: int,
) -> torch.Tensor:
    """
    Residual-region anti-hijacking routing rule (zero labels, zero replay):
      Post-Stage-3 regions e >= n_base_frozen are allowed to claim a sequence x ONLY if
        (a) all frozen pure specialists R0..R_{n_base-1} flag x as OOD, OR
        (b) x's empirical unigram bag is strictly closer (lower symmetric JS) to e than
            to every frozen pure specialist (catches composite A u B vs subset A/B).
      Otherwise route by standard market auction among R0..R_{n_base-1}.
    """
    r_raw = bids.argmax(dim=-1)
    n_reg = bids.shape[1]
    if n_reg <= n_base_frozen:
        return r_raw
    ood_old = (dists[:, :n_base_frozen] > ood_threshs[:, :n_base_frozen]).all(dim=-1)
    min_js_old = js_mat[:, :n_base_frozen].min(dim=-1).values
    min_js_new = js_mat[:, n_base_frozen:].min(dim=-1).values
    allow_new = ood_old | (min_js_new < min_js_old)
    r_old = bids[:, :n_base_frozen].argmax(dim=-1)
    return torch.where(allow_new, r_raw, r_old)


@torch.no_grad()
def _eval_full_5way(
    model: Any,
    test_tokens: torch.Tensor,
    comp_test_tokens: torch.Tensor,
    unigram_nll: torch.Tensor,
    trackers: Optional[List[Any]],
    ood_gamma: float,
    ood_margin: float,
    spawn_dist_thresh: float = 1.50,
    n_base_frozen: int = 0,
    batch_size: int = 64,
) -> Dict[str, Any]:
    model.eval()
    per_pure: List[float] = []
    per_pure_g: List[float] = []
    conf = np.zeros((5, model.n_regions), dtype=np.int64)
    conf_g = np.zeros((5, model.n_regions), dtype=np.int64)
    use_guard = (trackers is not None and n_base_frozen > 0 and model.n_regions > n_base_frozen)
    ood_threshs = _tracker_ood_thresholds(trackers, spawn_dist_thresh) if use_guard else None
    V = model.cfg.vocab_size

    def run_set(seqs: torch.Tensor, row_idx: int) -> Tuple[float, float]:
        tot_r = 0.0
        tot_g = 0.0
        for s in range(0, seqs.shape[0], batch_size):
            b = seqs[s : s + batch_size]
            if model.method == "dense":
                r_ids = torch.zeros(b.shape[0], dtype=torch.long)
                r_g = r_ids
                lr = model.forward_with_regions(b, r_ids)
                lg = lr
            else:
                assert trackers is not None
                bids, _, dists = _score_bids(model, trackers, b[:, :-1], unigram_nll, ood_gamma, ood_margin)
                r_ids = bids.argmax(dim=-1)
                lr = model.forward_with_regions(b, r_ids)
                if use_guard:
                    assert ood_threshs is not None
                    js_m = _seq_unigram_js(b, trackers, V)
                    r_g = _route_guarded(bids, dists, ood_threshs, js_m, n_base_frozen)
                    lg = lr if torch.equal(r_g, r_ids) else model.forward_with_regions(b, r_g)
                else:
                    r_g = r_ids
                    lg = lr
            tot_r += float(lr.sum().item())
            tot_g += float(lg.sum().item())
            for r in r_ids.cpu().numpy():
                conf[row_idx, int(r)] += 1
            for r in r_g.cpu().numpy():
                conf_g[row_idx, int(r)] += 1
        return tot_r / float(seqs.shape[0]), tot_g / float(seqs.shape[0])

    for d in range(4):
        lr_d, lg_d = run_set(test_tokens[d], d)
        per_pure.append(lr_d)
        per_pure_g.append(lg_d)
    comp_loss, comp_loss_g = run_set(comp_test_tokens, 4)

    nmi5, purity5, active5 = compute_nmi_and_purity(conf)
    nmi5_g, purity5_g, _ = compute_nmi_and_purity(conf_g)
    nmi4, purity4, _ = compute_nmi_and_purity(conf[:4])
    model.train()
    return {
        "per_pure_loss": per_pure,
        "pure_mean_loss": float(np.mean(per_pure)),
        "comp_routed_loss": float(comp_loss),
        "all5_mean_loss": float((sum(per_pure) + comp_loss) / 5.0),
        "per_pure_loss_guarded": per_pure_g,
        "pure_mean_loss_guarded": float(np.mean(per_pure_g)),
        "comp_routed_loss_guarded": float(comp_loss_g),
        "all5_mean_loss_guarded": float((sum(per_pure_g) + comp_loss_g) / 5.0),
        "conf_mat_5": conf.tolist(),
        "conf_mat_5_guarded": conf_g.tolist(),
        "nmi5": float(nmi5),
        "purity5": float(purity5),
        "nmi5_guarded": float(nmi5_g),
        "purity5_guarded": float(purity5_g),
        "nmi4": float(nmi4),
        "purity4": float(purity4),
        "active_regions": int(active5),
    }


def _run_stage0_to_3(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: Exp4RunConfig,
) -> Dict[str, Any]:
    """
    Execute Stages 0-3 autonomously (zero labels, zero replay, zero stage notifications)
    producing the frozen R0-R3 MultiParentDeltaBrainGPT snapshot used identically across
    all zero-shot and Stage 4 compositional methods.
    """
    t0 = time.time()
    torch.manual_seed(rcfg.seed)
    np.random.seed(rcfg.seed)
    rng = np.random.default_rng(rcfg.seed + 77777)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    audit_tokens = bundle["audit_tokens"]
    audit_domains = bundle["audit_domains"]
    unigram_nll = bundle["unigram_nll"]
    dom_indices = [np.where(train_domains == d)[0] for d in range(5)]

    model = MultiParentDeltaBrainGPT(model_cfg, delta_spec=_default_delta_spec())
    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)
    bid_opts = [torch.optim.AdamW(model.bidders[0].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4)]
    replays = [RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len)]
    trackers = [_make_tracker(rcfg, model_cfg.vocab_size)]
    ood_buf = OODCoherenceBuffer(
        model_cfg.vocab_size, model_cfg.seq_len, capacity=rcfg.buf_capacity, n_buckets=rcfg.bigram_buckets
    )
    region_frozen: List[bool] = [False]
    region_loss_mu: List[float] = [float(math.log(model_cfg.vocab_size))]
    region_loss_var: List[float] = [0.25]
    region_loss_updates: List[int] = [0]
    region_dom_counts = np.zeros((max(rcfg.max_regions, 8), 5), dtype=np.int64)

    fwd_1 = gpt_forward_flops_per_seq(model_cfg)
    tr_1 = gpt_train_flops_per_seq(model_cfg)
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)
    B = rcfg.batch_size
    stage_budget = float(rcfg.steps_per_stage * B) * tr_1

    total_train = 0.0
    total_ovh = 0.0
    steps_since_spawn = 0
    global_step = 0
    spawn_events: List[Dict[str, Any]] = []
    frozen_snaps: Dict[int, Dict[str, torch.Tensor]] = {}
    max_param_drift = 0.0

    for stage_idx, true_dom in enumerate([0, 1, 2, 3]):
        stage_flops = 0.0
        while stage_flops + B * tr_1 <= stage_budget:
            global_step += 1
            steps_since_spawn += 1
            idx = dom_indices[true_dom][rng.integers(0, len(dom_indices[true_dom]), size=B)]
            batch = train_tokens[idx]
            x_in = batch[:, :-1]
            n_reg = model.n_regions

            f_ov = B * (n_reg * bid_fwd_1 + hashed_bigram_score_flops_per_seq(model_cfg, n_reg))
            bids, _, dists = _score_bids(model, trackers, x_in, unigram_nll, rcfg.ood_gamma, rcfg.ood_margin)
            frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
            active_ids = [e for e in range(n_reg) if not region_frozen[e]]
            _, r_ids = bids.max(dim=-1)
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
                and ood_buf.size >= rcfg.min_buf
            ):
                is_coh, coh_seqs, coh_mi = _check_coherence_ext(
                    ood_buf, rcfg.min_buf, rcfg.min_coherent, rcfg.min_mi_gain, rcfg.bigram_alpha, use_exact=False
                )
                f_ov += float(ood_buf.size * 12 * model_cfg.seq_len)
                if is_coh and coh_seqs is not None and coh_seqs.shape[0] > 0:
                    pb = coh_seqs[:32]
                    pbids, _, _ = _score_bids(model, trackers, pb[:, :-1], unigram_nll, rcfg.ood_gamma, rcfg.ood_margin)
                    pr = pbids.argmax(dim=-1)
                    with torch.no_grad():
                        probe_loss = float(model.forward_with_regions(pb, pr).mean().item())
                    f_ov += pb.shape[0] * (fwd_1 + n_reg * bid_fwd_1)
                    if probe_loss > rcfg.spawn_loss_thresh:
                        should_spawn = True

            if should_spawn:
                assert coh_seqs is not None
                pb = coh_seqs[:32]
                for old_e in range(n_reg):
                    if old_e not in frozen_snaps:
                        frozen_snaps[old_e] = model.snapshot_frozen_params([old_e])
                cand_losses, cand_bids = model.candidate_parent_scores(
                    pb, trackers, unigram_nll, rcfg.ood_gamma, rcfg.ood_margin
                )
                chosen_parent = int(np.argmin(cand_losses))
                if n_reg > 1:
                    f_ov += float((n_reg - 1) * pb.shape[0]) * fwd_1

                for old_e in range(n_reg):
                    region_frozen[old_e] = True
                    trackers[old_e].frozen = True
                    for p in model.bidders[old_e].parameters():
                        p.requires_grad = False

                new_idx, dmeta = model.spawn_delta_region(chosen_parent, coh_seqs, freeze_existing=True)
                f_ov += float(dmeta["select_flops"])
                region_frozen.append(False)
                region_loss_mu.append(float(cand_losses[chosen_parent]))
                region_loss_var.append(0.25)
                region_loss_updates.append(0)
                bid_opts.append(torch.optim.AdamW(model.bidders[new_idx].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4))
                replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))
                new_tr = _make_tracker(rcfg, model_cfg.vocab_size)
                new_tr.seed_clean(coh_seqs[:, :-1])
                trackers.append(new_tr)
                lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

                p_dom = int(np.argmax(region_dom_counts[chosen_parent, :4]))
                spawn_events.append(
                    {
                        "stage_idx": stage_idx,
                        "true_dom": int(true_dom),
                        "global_step": int(global_step),
                        "new_region": int(new_idx),
                        "parent_idx": int(chosen_parent),
                        "parent_dom": int(p_dom),
                        "cand_losses": [round(v, 4) for v in cand_losses],
                        "probe_loss": round(probe_loss, 4) if probe_loss is not None else None,
                        "coh_mi": round(coh_mi, 4),
                    }
                )
                steps_since_spawn = 0
                ood_buf.clear()
                n_reg = model.n_regions
                ood_for_old = (dists > ood_threshs).all(dim=-1)
                r_ids = r_ids.clone()
                r_ids[ood_for_old] = new_idx

            for e in range(n_reg):
                if torch.any(r_ids == e):
                    f_ov += model.delta_extra_flops_per_batch(e)

            lm_opt.zero_grad(set_to_none=True)
            losses = model.forward_with_regions(batch, r_ids)
            if losses.requires_grad:
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                lm_opt.step()

            l_np = losses.detach().cpu().numpy()
            winners_np = r_ids.cpu().numpy()
            targets = np.clip(-l_np, -10.0, 0.0).astype(np.float32)

            for e in range(n_reg):
                if region_frozen[e]:
                    continue
                idx_e = np.where(winners_np == e)[0]
                if len(idx_e) > 0:
                    idx_t = torch.from_numpy(idx_e)
                    trackers[e].update(x_in[idx_t].detach())
                    f_ov += len(idx_e) * hashed_bigram_update_flops_per_seq(model_cfg)
                    replays[e].add(x_in[idx_t].detach(), torch.from_numpy(targets[idx_e]))
                    # Update online in-dist loss baseline EMA (0 extra FLOPs!)
                    le = l_np[idx_e]
                    b_mu = float(np.median(le))
                    b_var = float(np.var(le)) if le.size > 1 else 0.16
                    if region_loss_updates[e] == 0:
                        region_loss_mu[e] = b_mu
                        region_loss_var[e] = max(0.04, b_var)
                    else:
                        beta = 0.20 if region_loss_updates[e] < 15 else 0.06
                        region_loss_mu[e] = (1.0 - beta) * region_loss_mu[e] + beta * b_mu
                        region_loss_var[e] = (1.0 - beta) * region_loss_var[e] + beta * max(0.04, b_var)
                    region_loss_updates[e] += 1
                if replays[e].size >= 16:
                    rx, ry = replays[e].sample(rcfg.replay_batch, rng)
                    bid_opts[e].zero_grad(set_to_none=True)
                    pred = model.bidders[e](rx, model.tok_emb.weight, unigram_nll)
                    F.smooth_l1_loss(pred, ry).backward()
                    torch.nn.utils.clip_grad_norm_(model.bidders[e].parameters(), 1.0)
                    bid_opts[e].step()
                    f_ov += rx.shape[0] * bid_tr_1

            f_tr = B * tr_1
            total_train += f_tr
            total_ovh += f_ov
            stage_flops += f_tr + f_ov
            for r_b in winners_np:
                ri = int(r_b)
                if ri < region_dom_counts.shape[0]:
                    region_dom_counts[ri, true_dom] += 1

        # Verify 0.00e+00 drift on every frozen region
        for fe, snap in frozen_snaps.items():
            max_param_drift = max(max_param_drift, model.compute_param_drift(snap, [fe]))

    # Post-Stage-3 evaluation & dominant domain mapping (strictly for post-hoc diagnostics)
    ev3 = _evaluate(
        model, test_tokens, audit_tokens, audit_domains, unigram_nll, trackers, rcfg.ood_gamma, rcfg.ood_margin
    )
    dom_to_region = [int(np.argmax(ev3["conf_mat"][d])) for d in range(4)]

    # Build exact frozen snapshot of ALL Stage 0-3 regions R0..R_{n-1}
    all_s3_regions = list(range(model.n_regions))
    all_s3_snap = model.snapshot_frozen_params(all_s3_regions)
    iso_pure_ref = [_eval_single_region(model, dom_to_region[d], test_tokens[d]) for d in range(4)]

    # Freeze all Stage 0-3 regions before handing off to Stage 4
    model._freeze_all_existing()
    for e in range(model.n_regions):
        region_frozen[e] = True
        trackers[e].frozen = True
        for p in model.bidders[e].parameters():
            p.requires_grad = False

    return {
        "model": model,
        "trackers": trackers,
        "region_frozen": region_frozen,
        "region_loss_mu": region_loss_mu,
        "region_loss_var": region_loss_var,
        "region_dom_counts": region_dom_counts,
        "dom_to_region": dom_to_region,
        "ev3": ev3,
        "iso_pure_ref": iso_pure_ref,
        "all_s3_snap": all_s3_snap,
        "all_s3_regions": all_s3_regions,
        "spawn_events": spawn_events,
        "parent_ids": [int(p) for p in model.parent_ids],
        "s3_flops_train": float(total_train),
        "s3_flops_ovh": float(total_ovh),
        "s3_global_steps": int(global_step),
        "s3_max_param_drift": float(max_param_drift),
        "s3_wall_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def _eval_zeroshot_suite(
    s3_state: Dict[str, Any],
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: Exp4RunConfig,
    tau: float = 0.5,
    adapt_margin: float = 0.6,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """
    Zero-shot compositional evaluation on the frozen Stage 3 specialists.
    Compares:
      - top1_frozen          (1.00x active FLOPs)
      - delta_soup_eq05      (~1.02-1.05x active FLOPs, zero-hyperparam 0.5/0.5 on bid Top-2)
      - delta_soup_tau2      (~1.02-1.05x active FLOPs, soft bid-weighted tau=2.0 LoRA Soup)
      - delta_soup_zeroshot  (~1.02-1.05x active FLOPs, sharp bid-weighted tau=0.5 LoRA Soup)
      - top2_logit_eq05      (2.00x active FLOPs, equal 0.5/0.5 on bid Top-2)
      - top2_logit_tau2      (2.00x active FLOPs, soft bid-weighted tau=2.0 logit blend)
      - top2_logit_blend     (2.00x active FLOPs, sharp bid-weighted tau=0.5 logit blend)
      - top2_prob_mix        (2.00x active FLOPs, diagnostic log-prob mixture at eq05)
      - top2_adapt_soup      (fires soup_eq05 only when bid_1 - bid_2 < adapt_margin)
      - oracle_diag          (true constituent regions + optimal grid w1, clearly labeled!)
    """
    model: MultiParentDeltaBrainGPT = s3_state["model"]
    trackers = s3_state["trackers"]
    unigram_nll = bundle["unigram_nll"]
    dom_to_reg = s3_state["dom_to_region"]
    test_tokens = bundle["test_tokens"]
    hybrid_tests = bundle["hybrid_tests"]
    hybrid_meta = bundle["hybrid_meta"]
    model.eval()
    fwd_1 = gpt_forward_flops_per_seq(model_cfg)

    def eval_dataset(seqs: torch.Tensor, true_pair: Optional[Tuple[int, int]]) -> Dict[str, Any]:
        N = seqs.shape[0]
        sum_t1 = 0.0
        sum_lb = 0.0
        sum_lb_t2 = 0.0
        sum_lb_eq = 0.0
        sum_pm = 0.0
        sum_pm_eq = 0.0
        sum_soup_bid = 0.0
        sum_soup_t2 = 0.0
        sum_soup_eq = 0.0
        sum_adp_soup = 0.0
        sum_adp_lb = 0.0
        sum_soup_merge_flops = 0.0
        sum_adp_soup_flops = 0.0
        sum_adp_lb_flops = 0.0
        top2_fire = 0
        pair_hits = 0
        w1_vals: List[float] = []
        w1_t2_vals: List[float] = []
        pair_counts: Dict[str, int] = {}
        dist_means: List[float] = []
        loss_surprises: List[float] = []
        loss_mu = s3_state["region_loss_mu"]

        for s in range(0, N, batch_size):
            b = seqs[s : s + batch_size]
            bs = b.shape[0]
            bids, _, dists = _score_bids(model, trackers, b[:, :-1], unigram_nll, rcfg.ood_gamma, rcfg.ood_margin)
            dist_means.append(float(dists.min(dim=-1).values.mean().item()))
            top2_v, top2_i = torch.topk(bids, k=min(2, model.n_regions), dim=-1)
            r1 = top2_i[:, 0]
            r2 = top2_i[:, 1] if top2_i.shape[1] > 1 else r1
            gap = top2_v[:, 0] - top2_v[:, 1] if top2_v.shape[1] > 1 else torch.full((bs,), 99.0)
            w1_t = F.softmax(top2_v / tau, dim=-1)[:, 0]
            w1_t2 = F.softmax(top2_v / 2.0, dim=-1)[:, 0]

            t1_l = model.forward_with_regions(b, r1)
            sum_t1 += float(t1_l.sum().item())
            for i in range(bs):
                loss_surprises.append(float(t1_l[i].item()) - loss_mu[int(r1[i].item())])

            groups: Dict[Tuple[int, int], List[int]] = {}
            for i in range(bs):
                e1, e2 = int(r1[i].item()), int(r2[i].item())
                key = (e1, e2) if e1 <= e2 else (e2, e1)
                groups.setdefault(key, []).append(i)
                pkey = f"R{key[0]}+R{key[1]}"
                pair_counts[pkey] = pair_counts.get(pkey, 0) + 1
                if true_pair is not None:
                    tr_set = {dom_to_reg[true_pair[0]], dom_to_reg[true_pair[1]]}
                    if {e1, e2} == tr_set:
                        pair_hits += 1

            for (e1, e2), idxs in groups.items():
                idx_t = torch.tensor(idxs, dtype=torch.long)
                sub = b[idx_t]
                y_sub = sub[:, 1:]
                B_sub, T_sub = y_sub.shape
                ws = [float(w1_t[i].item()) if int(r1[i].item()) == e1 else (1.0 - float(w1_t[i].item())) for i in idxs]
                ws2 = [float(w1_t2[i].item()) if int(r1[i].item()) == e1 else (1.0 - float(w1_t2[i].item())) for i in idxs]
                wm1 = float(np.mean(ws))
                wm2_t2 = float(np.mean(ws2))
                w1_vals.append(max(wm1, 1.0 - wm1))
                w1_t2_vals.append(max(wm2_t2, 1.0 - wm2_t2))

                if e1 == e2:
                    l_eq = model._forward_single_region(sub, e1)
                    l_sb = l_eq
                    l_st2 = l_eq
                    l_lb = l_eq
                    l_lbt2 = l_eq
                    l_lbeq = l_eq
                    l_pm = l_eq
                    l_pmeq = l_eq
                    mf = 0.0
                else:
                    # Compute z1, z2 ONCE per pair-cluster (3x faster!)
                    z1 = model._forward_region_logits(sub, e1)
                    z2 = model._forward_region_logits(sub, e2)
                    V_sub = z1.size(-1)
                    def _lb_loss(w_a: float) -> torch.Tensor:
                        zm = w_a * z1 + (1.0 - w_a) * z2
                        return F.cross_entropy(zm.reshape(-1, V_sub), y_sub.reshape(-1), reduction="none").view(B_sub, T_sub).mean(dim=1)
                    def _pm_loss(w_a: float) -> torch.Tensor:
                        lp1 = F.log_softmax(z1, dim=-1) + math.log(max(1e-8, w_a))
                        lp2 = F.log_softmax(z2, dim=-1) + math.log(max(1e-8, 1.0 - w_a))
                        lpm = torch.logaddexp(lp1, lp2)
                        return F.nll_loss(lpm.reshape(-1, V_sub), y_sub.reshape(-1), reduction="none").view(B_sub, T_sub).mean(dim=1)
                    l_lb = _lb_loss(wm1)
                    l_lbt2 = _lb_loss(wm2_t2)
                    l_lbeq = _lb_loss(0.5)
                    l_pm = _pm_loss(wm1)
                    l_pmeq = _pm_loss(0.5)

                    l_sb = model.forward_delta_soup_pair(sub, e1, e2, wm1, 1.0 - wm1)
                    l_st2 = model.forward_delta_soup_pair(sub, e1, e2, wm2_t2, 1.0 - wm2_t2)
                    l_eq = model.forward_delta_soup_pair(sub, e1, e2, 0.5, 0.5)
                    mf = model.coeffs_merge_flops(model._mixture_coeffs([(e1, 0.5), (e2, 0.5)]))
                    sum_soup_merge_flops += mf

                sum_lb += float(l_lb.sum().item())
                sum_lb_t2 += float(l_lbt2.sum().item())
                sum_lb_eq += float(l_lbeq.sum().item())
                sum_pm += float(l_pm.sum().item())
                sum_pm_eq += float(l_pmeq.sum().item())
                sum_soup_bid += float(l_sb.sum().item())
                sum_soup_t2 += float(l_st2.sum().item())
                sum_soup_eq += float(l_eq.sum().item())

                fire = gap[idx_t] < adapt_margin
                n_fire = int(fire.sum().item())
                top2_fire += n_fire
                t1_sub = t1_l[idx_t]
                sum_adp_soup += float(torch.where(fire, l_eq, t1_sub).sum().item())
                sum_adp_lb += float(torch.where(fire, l_lbeq, t1_sub).sum().item())
                if n_fire > 0 and e1 != e2:
                    sum_adp_soup_flops += len(idxs) * fwd_1 + mf
                    sum_adp_lb_flops += (len(idxs) - n_fire) * fwd_1 + n_fire * 2.0 * fwd_1
                else:
                    sum_adp_soup_flops += len(idxs) * fwd_1
                    sum_adp_lb_flops += len(idxs) * fwd_1

        out: Dict[str, Any] = {
            "top1_frozen": sum_t1 / N,
            "top2_logit_blend": sum_lb / N,
            "top2_logit_tau2": sum_lb_t2 / N,
            "top2_logit_eq05": sum_lb_eq / N,
            "top2_prob_mix": sum_pm / N,
            "top2_prob_eq05": sum_pm_eq / N,
            "delta_soup_zeroshot": sum_soup_bid / N,
            "delta_soup_tau2": sum_soup_t2 / N,
            "delta_soup_eq05": sum_soup_eq / N,
            "top2_adapt_soup": sum_adp_soup / N,
            "top2_adapt_logit": sum_adp_lb / N,
            "soup_active_flop_ratio": 1.0 + sum_soup_merge_flops / (N * fwd_1),
            "logit2_active_flop_ratio": 2.0,
            "adapt_soup_active_flop_ratio": sum_adp_soup_flops / (N * fwd_1),
            "adapt_logit_active_flop_ratio": sum_adp_lb_flops / (N * fwd_1),
            "top2_fire_rate": top2_fire / N,
            "pair_recall": (pair_hits / N) if true_pair is not None else None,
            "mean_w_major": float(np.mean(w1_vals)) if w1_vals else 1.0,
            "mean_w_major_tau2": float(np.mean(w1_t2_vals)) if w1_t2_vals else 1.0,
            "min_dist_mean": float(np.mean(dist_means)),
            "loss_surprise_mean": float(np.mean(loss_surprises)),
            "top_pairs": sorted(pair_counts.items(), key=lambda kv: -kv[1])[:4],
        }

        if true_pair is not None:
            oe1, oe2 = dom_to_reg[true_pair[0]], dom_to_reg[true_pair[1]]
            o1 = _eval_single_region(model, oe1, seqs)
            o2 = _eval_single_region(model, oe2, seqs)
            olb_sum = 0.0
            opm_sum = 0.0
            for s in range(0, N, batch_size):
                b = seqs[s : s + batch_size]
                ll, lp = model.forward_top2_logit_blend_pair(b, oe1, oe2, 0.5, 0.5)
                olb_sum += float(ll.sum().item())
                opm_sum += float(lp.sum().item())
            grid = {}
            best_gs = min(o1, o2)
            best_w = 1.0 if o1 <= o2 else 0.0
            for w1 in (0.25, 0.5, 0.75):
                if oe1 == oe2:
                    lv = o1
                else:
                    sv = 0.0
                    for s in range(0, N, batch_size):
                        sv += float(model.forward_delta_soup_pair(seqs[s : s + batch_size], oe1, oe2, w1, 1.0 - w1).sum().item())
                    lv = sv / N
                grid[f"{w1:.2f}"] = lv
                if lv < best_gs:
                    best_gs = lv
                    best_w = w1
            grid["1.00"] = o1
            grid["0.00"] = o2
            p1_par = model.parent_ids[oe1]
            p2_par = model.parent_ids[oe2]
            if oe1 == p2_par or oe2 == p1_par:
                rel = "parent_child"
            elif p1_par == p2_par and p1_par >= 0:
                rel = "same_parent"
            else:
                rel = "cross_branch"
            out["oracle_diag"] = {
                "regions": [oe1, oe2],
                "relation": rel,
                "single_e1": o1,
                "single_e2": o2,
                "best_single": min(o1, o2),
                "w05_logit_blend": olb_sum / N,
                "w05_prob_mix": opm_sum / N,
                "w05_delta_soup": grid["0.50"],
                "best_grid_soup": best_gs,
                "best_grid_w1": best_w,
                "grid": grid,
            }
        return out

    pure_per_dom = [eval_dataset(test_tokens[d], None) for d in range(4)]
    pure_summary = {
        k: float(np.mean([p[k] for p in pure_per_dom]))
        for k in (
            "top1_frozen",
            "top2_logit_blend",
            "top2_logit_eq05",
            "delta_soup_zeroshot",
            "delta_soup_tau2",
            "delta_soup_eq05",
            "top2_adapt_soup",
            "top2_adapt_logit",
            "top2_fire_rate",
            "min_dist_mean",
            "loss_surprise_mean",
        )
    }

    hybrid_out: Dict[str, Any] = {}
    for hname, hseqs in hybrid_tests.items():
        hm = hybrid_meta[hname]
        hybrid_out[hname] = eval_dataset(hseqs, (int(hm["d1"]), int(hm["d2"])))

    model.train()
    return {"pure_summary": pure_summary, "pure_per_dom": pure_per_dom, "hybrids": hybrid_out}


def _run_dense_or_oracle(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: Exp4RunConfig,
    method: str,
    steps_comp: int,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(rcfg.seed)
    np.random.seed(rcfg.seed)
    rng = np.random.default_rng(rcfg.seed + 77777)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    comp_train = bundle["comp_train_tokens"]
    comp_test = bundle["comp_test_tokens"]
    dom_indices = [np.where(train_domains == d)[0] for d in range(4)]

    model = ModularBrainGPT(model_cfg, method="dense", n_regions=1)
    opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

    tr_1 = gpt_train_flops_per_seq(model_cfg)
    B = rcfg.batch_size
    s4_budget = float(steps_comp * B) * tr_1
    total_steps = 4 * rcfg.steps_per_stage + steps_comp

    step_curve: Dict[str, float] = {}
    flop_curve: Dict[str, float] = {}

    if method == "joint_oracle":
        for step in range(1, total_steps + 1):
            doms = rng.integers(0, 5, size=B)
            seqs = []
            for d in doms:
                if d < 4:
                    seqs.append(train_tokens[dom_indices[int(d)][rng.integers(0, len(dom_indices[int(d)]))]])
                else:
                    seqs.append(comp_train[rng.integers(0, comp_train.shape[0])])
            batch = torch.stack(seqs, dim=0)
            opt.zero_grad(set_to_none=True)
            losses = model.forward_with_regions(batch, torch.zeros(B, dtype=torch.long))
            losses.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
            opt.step()
        tot_flops = float(total_steps * B) * tr_1
        s4_flops = s4_budget
    else:
        # 'dense': sequential Stages 0..3 then Stage 4 on comp_train
        for d in range(4):
            for _ in range(rcfg.steps_per_stage):
                idx = dom_indices[d][rng.integers(0, len(dom_indices[d]), size=B)]
                batch = train_tokens[idx]
                opt.zero_grad(set_to_none=True)
                model.forward_with_regions(batch, torch.zeros(B, dtype=torch.long)).mean().backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                opt.step()
        # Clean dense eval without trackers
        model.eval()
        with torch.no_grad():
            pre_pure = [
                float(sum(model.forward_with_regions(test_tokens[d][s : s + 64], torch.zeros(min(64, test_tokens[d].shape[0] - s), dtype=torch.long)).sum().item() for s in range(0, test_tokens[d].shape[0], 64)) / test_tokens[d].shape[0])
                for d in range(4)
            ]
            c0 = float(sum(model.forward_with_regions(comp_test[s : s + 64], torch.zeros(min(64, comp_test.shape[0] - s), dtype=torch.long)).sum().item() for s in range(0, comp_test.shape[0], 64)) / comp_test.shape[0])
        model.train()
        step_curve["0"] = c0
        flop_curve["0.00"] = c0
        s4_flops = 0.0
        for step in range(1, steps_comp + 1):
            idx = rng.integers(0, comp_train.shape[0], size=B)
            batch = comp_train[idx]
            opt.zero_grad(set_to_none=True)
            model.forward_with_regions(batch, torch.zeros(B, dtype=torch.long)).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
            opt.step()
            s4_flops += B * tr_1
            if step in STEP_OFFSETS:
                model.eval()
                with torch.no_grad():
                    cl = float(sum(model.forward_with_regions(comp_test[s : s + 64], torch.zeros(min(64, comp_test.shape[0] - s), dtype=torch.long)).sum().item() for s in range(0, comp_test.shape[0], 64)) / comp_test.shape[0])
                model.train()
                step_curve[str(step)] = cl
            frac = s4_flops / s4_budget
            for ff in FLOP_FRACS:
                k = f"{ff:.2f}"
                if k not in flop_curve and frac >= ff - 1e-6:
                    model.eval()
                    with torch.no_grad():
                        cl = float(sum(model.forward_with_regions(comp_test[s : s + 64], torch.zeros(min(64, comp_test.shape[0] - s), dtype=torch.long)).sum().item() for s in range(0, comp_test.shape[0], 64)) / comp_test.shape[0])
                    model.train()
                    flop_curve[k] = cl
        tot_flops = float(total_steps * B) * tr_1

    ev5 = _eval_full_5way(model, test_tokens, comp_test, bundle["unigram_nll"], None, 0.0, 0.0)
    tot_p = int(sum(p.numel() for p in model.lm_parameters()))
    if method == "joint_oracle":
        step_curve = {"0": ev5["comp_routed_loss"]}
        flop_curve = {"0.00": ev5["comp_routed_loss"], "1.00": ev5["comp_routed_loss"]}
        routed_fgt = 0.0
    else:
        routed_fgt = float(np.mean([ev5["per_pure_loss"][d] - pre_pure[d] for d in range(4)]))

    return {
        "method": method,
        "seed": int(rcfg.seed),
        "wall_sec": round(time.time() - t0, 2),
        "n_regions_final": 1,
        "spawned": False,
        "spawn_info": None,
        "comp_iso_final": ev5["comp_routed_loss"],
        "comp_routed_final": ev5["comp_routed_loss"],
        "comp_routed_guarded": ev5["comp_routed_loss"],
        "pure_mean_final": ev5["pure_mean_loss"],
        "pure_mean_guarded": ev5["pure_mean_loss"],
        "per_pure_final": ev5["per_pure_loss"],
        "all5_mean_final": ev5["all5_mean_loss"],
        "routed_pure_forgetting": routed_fgt,
        "routed_pure_forgetting_guarded": routed_fgt,
        "iso_pure_drift_loss": 0.0,
        "max_frozen_param_drift": 0.0,
        "step_curve_iso": step_curve,
        "flop_curve_iso": flop_curve,
        "step_curve_routed": step_curve,
        "active_flop_ratio_comp": 1.0,
        "params": {
            "total_lm_params": tot_p,
            "total_stored_fp32_equiv": tot_p,
            "base_r0_params": tot_p,
            "stage4_inc_params": 0,
            "stage4_inc_pct_r0": 0.0,
        },
        "s4_flops": {
            "total": s4_flops,
            "train_and_merge": s4_flops,
            "overhead": 0.0,
            "parent_sel": 0.0,
            "steps_run": steps_comp if method == "dense" else total_steps,
            "overhead_frac": 0.0,
        },
        "total_all_stages_flops": tot_flops,
        "nmi5": ev5["nmi5"],
        "purity5": ev5["purity5"],
    }


def _run_stage4_modular(
    s3_state: Dict[str, Any],
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: Exp4RunConfig,
    method: str,
    steps_comp: int,
    surprise_thresh: float = 0.50,
) -> Dict[str, Any]:
    """
    Fork the exact Stage 3 frozen specialists and run autonomous Stage 4 adaptation
    under a strict equal Stage 4 FLOP budget (zero labels, zero replay, zero stage notices).
    """
    t0 = time.time()
    torch.manual_seed(rcfg.seed + 4000)
    np.random.seed(rcfg.seed + 4000)
    rng = np.random.default_rng(rcfg.seed + 44444)

    comp_train = bundle["comp_train_tokens"]
    comp_test = bundle["comp_test_tokens"]
    test_tokens = bundle["test_tokens"]
    unigram_nll = bundle["unigram_nll"]
    dom_to_reg = s3_state["dom_to_region"]
    iso_pure_ref = s3_state["iso_pure_ref"]
    all_s3_regions = s3_state["all_s3_regions"]
    all_s3_snap = s3_state["all_s3_snap"]

    # Exact deep copy of Stage 3 frozen system
    model: MultiParentDeltaBrainGPT = copy.deepcopy(s3_state["model"])
    trackers = copy.deepcopy(s3_state["trackers"])
    region_frozen = list(s3_state["region_frozen"])
    region_loss_mu = list(s3_state["region_loss_mu"])
    region_loss_var = list(s3_state["region_loss_var"])

    n_base_frozen = len(all_s3_regions)
    pre_ev5 = _eval_full_5way(
        model, test_tokens, comp_test, unigram_nll, trackers, rcfg.ood_gamma, rcfg.ood_margin,
        spawn_dist_thresh=rcfg.spawn_dist_thresh, n_base_frozen=n_base_frozen
    )

    if method == "top1_frozen":
        pstats = model.count_params()
        return {
            "method": method,
            "seed": int(rcfg.seed),
            "wall_sec": round(time.time() - t0, 2),
            "n_regions_final": int(model.n_regions),
            "spawned": False,
            "spawn_info": None,
            "comp_iso_final": pre_ev5["comp_routed_loss"],
            "comp_routed_final": pre_ev5["comp_routed_loss"],
            "comp_routed_guarded": pre_ev5["comp_routed_loss_guarded"],
            "pure_mean_final": pre_ev5["pure_mean_loss"],
            "pure_mean_guarded": pre_ev5["pure_mean_loss_guarded"],
            "per_pure_final": pre_ev5["per_pure_loss"],
            "all5_mean_final": pre_ev5["all5_mean_loss"],
            "routed_pure_forgetting": 0.0,
            "routed_pure_forgetting_guarded": 0.0,
            "iso_pure_drift_loss": 0.0,
            "max_frozen_param_drift": 0.0,
            "step_curve_iso": {"0": pre_ev5["comp_routed_loss"]},
            "flop_curve_iso": {"0.00": pre_ev5["comp_routed_loss"], "1.00": pre_ev5["comp_routed_loss"]},
            "step_curve_routed": {"0": pre_ev5["comp_routed_loss"]},
            "active_flop_ratio_comp": 1.0,
            "params": {
                **pstats,
                "stage4_inc_params": 0,
                "stage4_inc_pct_r0": 0.0,
            },
            "s4_flops": {
                "total": 0.0,
                "train_and_merge": 0.0,
                "overhead": 0.0,
                "parent_sel": 0.0,
                "steps_run": 0,
                "overhead_frac": 0.0,
            },
            "total_all_stages_flops": s3_state["s3_flops_train"] + s3_state["s3_flops_ovh"],
            "nmi5": pre_ev5["nmi5"],
            "purity5": pre_ev5["purity5"],
            "nmi5_guarded": pre_ev5["nmi5_guarded"],
            "conf_mat_5": pre_ev5["conf_mat_5"],
            "conf_mat_5_guarded": pre_ev5["conf_mat_5_guarded"],
        }

    # Equal Stage 4 FLOP budget
    fwd_1 = gpt_forward_flops_per_seq(model_cfg)
    tr_1 = gpt_train_flops_per_seq(model_cfg)
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)
    B = rcfg.batch_size
    s4_budget = float(steps_comp * B) * tr_1
    pre_s3_params = model.count_params()["total_stored_fp32_equiv"]

    ood_buf = OODCoherenceBuffer(
        model_cfg.vocab_size, model_cfg.seq_len, capacity=rcfg.buf_capacity, n_buckets=rcfg.bigram_buckets
    )
    bid_opts: List[Optional[torch.optim.Optimizer]] = [None] * model.n_regions
    replays: List[Optional[RegionReplayBuffer]] = [None] * model.n_regions
    lm_opt: Optional[torch.optim.Optimizer] = None

    s4_flops = 0.0
    s4_ovh = 0.0
    s4_train_exec = 0.0
    s4_parent_sel = 0.0
    steps_run = 0
    steps_since_spawn = 0
    spawned = False
    bridge_idx = -1
    spawn_info: Optional[Dict[str, Any]] = None
    active_flop_ratio_comp = 1.0

    step_curve_iso: Dict[str, float] = {}
    flop_curve_iso: Dict[str, float] = {}
    step_curve_routed: Dict[str, float] = {}
    next_flop_idx = 0

    def record_curves(s_off: int, force_flop: bool = False) -> None:
        if bridge_idx >= 0:
            iso_l = _eval_single_region(model, bridge_idx, comp_test[:128])
            rt_l = iso_l
        else:
            rt_l, _ = _eval_routed_seqs(model, trackers, unigram_nll, rcfg.ood_gamma, rcfg.ood_margin, comp_test[:128])
            iso_l = rt_l
        if s_off in STEP_OFFSETS:
            step_curve_iso[str(s_off)] = float(iso_l)
            step_curve_routed[str(s_off)] = float(rt_l)
        frac = s4_flops / s4_budget if s4_budget > 0 else 1.0
        nonlocal next_flop_idx
        while next_flop_idx < len(FLOP_FRACS) and (frac >= FLOP_FRACS[next_flop_idx] - 1e-6 or force_flop):
            key = f"{FLOP_FRACS[next_flop_idx]:.2f}"
            flop_curve_iso[key] = float(iso_l)
            next_flop_idx += 1

    # Record initial point (before any Stage 4 FLOPs)
    record_curves(0)

    while s4_flops < s4_budget:
        # Stop if remaining budget cannot cover even one nominal batch step
        est_step = B * (2.0 * fwd_1 if method == "bridge_cross_gate" and spawned else tr_1)
        if s4_flops + est_step > s4_budget + 1e-6 and steps_run > 0:
            break

        steps_run += 1
        idx = rng.integers(0, comp_train.shape[0], size=B)
        batch = comp_train[idx]
        x_in = batch[:, :-1]
        n_reg = model.n_regions

        f_ov = B * (n_reg * bid_fwd_1 + hashed_bigram_score_flops_per_seq(model_cfg, n_reg))
        bids, _, dists = _score_bids(model, trackers, x_in, unigram_nll, rcfg.ood_gamma, rcfg.ood_margin)
        _, r_ids = bids.max(dim=-1)
        ood_threshs = _tracker_ood_thresholds(trackers, rcfg.spawn_dist_thresh)
        ood_surface = (dists > ood_threshs).all(dim=-1)

        if not spawned:
            # Execute winning frozen specialist forward-only (strictly billed!)
            with torch.no_grad():
                losses_frozen = model.forward_with_regions(batch, r_ids)
            f_exec = B * fwd_1
            for e in range(n_reg):
                if e > 0 and torch.any(r_ids == e):
                    f_exec += model.coeffs_merge_flops(model._region_coeffs(e))
            s4_train_exec += f_exec

            # Loss-surprise gating: detect coherent cross-domain tasks EVEN when surface tokens look familiar!
            mu_vec = torch.tensor([region_loss_mu[int(r.item())] for r in r_ids], dtype=torch.float32)
            std_vec = torch.tensor([max(0.20, math.sqrt(region_loss_var[int(r.item())])) for r in r_ids], dtype=torch.float32)
            eff_thresh = torch.maximum(torch.full_like(std_vec, surprise_thresh), 2.5 * std_vec)
            ood_surprise = (losses_frozen - mu_vec) > eff_thresh
            ood_mask = ood_surface | ood_surprise

            if torch.any(ood_mask):
                ood_buf.add(batch[ood_mask].detach())

            # Check strictly causal LOO bigram MI coherence (blocks random junk!)
            if ood_buf.size >= rcfg.min_buf:
                is_coh, coh_seqs, coh_mi = _check_coherence_ext(
                    ood_buf, rcfg.min_buf, rcfg.min_coherent, rcfg.min_mi_gain, rcfg.bigram_alpha, use_exact=False
                )
                f_ov += float(ood_buf.size * 12 * model_cfg.seq_len)
                if is_coh and coh_seqs is not None and coh_seqs.shape[0] > 0:
                    pb = coh_seqs[:32]
                    pbids, _, _ = _score_bids(model, trackers, pb[:, :-1], unigram_nll, rcfg.ood_gamma, rcfg.ood_margin)
                    pr = pbids.argmax(dim=-1)
                    with torch.no_grad():
                        probe_loss = float(model.forward_with_regions(pb, pr).mean().item())
                    f_ov += pb.shape[0] * (fwd_1 + n_reg * bid_fwd_1)
                    best_mu = min(region_loss_mu[:n_reg])
                    surp_gap = probe_loss - best_mu
                    if probe_loss > rcfg.spawn_loss_thresh and (bool(ood_surface.float().mean().item() >= 0.5) or surp_gap > surprise_thresh):
                        # AUTONOMOUS BRIDGE / REGION SPAWN!
                        spawned = True
                        steps_since_spawn = 0

                        if method == "spawn_cold":
                            new_idx, meta = model.spawn_cold_full_region(freeze_existing=True)
                            active_flop_ratio_comp = 1.0
                            spawn_info = {
                                "spawn_step": steps_run,
                                "new_region": new_idx,
                                "parents": [],
                                "w1": None,
                                "probe_loss": round(probe_loss, 4),
                                "surp_gap": round(surp_gap, 4),
                                "coh_mi": round(coh_mi, 4),
                                "surface_ood_frac": round(float(ood_surface.float().mean().item()), 3),
                                "surprise_ood_frac": round(float(ood_surprise.float().mean().item()), 3),
                                "child_params": meta["child_float_params"],
                            }
                        elif method == "spawn_single_parent":
                            p1, p2, _, cand_losses, _, f_ps = model.select_top2_and_soup_weight(pb, grid=())
                            f_ov += f_ps
                            s4_parent_sel += f_ps
                            new_idx, meta = model.spawn_delta_region(p1, coh_seqs, freeze_existing=True)
                            f_ov += float(meta["select_flops"])
                            mf = model.coeffs_merge_flops(model._region_coeffs(new_idx))
                            active_flop_ratio_comp = 1.0 + mf / (B * fwd_1)
                            spawn_info = {
                                "spawn_step": steps_run,
                                "new_region": new_idx,
                                "parents": [(p1, 1.0)],
                                "parent_doms": [int(np.argmax(s3_state["region_dom_counts"][p1, :4]))],
                                "w1": 1.0,
                                "cand_losses": [round(v, 4) for v in cand_losses],
                                "probe_loss": round(probe_loss, 4),
                                "surp_gap": round(surp_gap, 4),
                                "coh_mi": round(coh_mi, 4),
                                "child_params": meta["child_float_params"],
                            }
                        elif method == "bridge_multiparent_warm":
                            p1, p2, best_w1, cand_losses, grid_losses, f_ps = model.select_top2_and_soup_weight(
                                pb, grid=(0.0, 0.25, 0.5, 0.75, 1.0)
                            )
                            f_ov += f_ps
                            s4_parent_sel += f_ps
                            pw = [(p1, best_w1), (p2, 1.0 - best_w1)] if (p2 != p1 and 0.0 < best_w1 < 1.0) else [(p1 if best_w1 >= 0.5 else p2, 1.0)]
                            new_idx, meta = model.spawn_multiparent_delta_region(pw, coh_seqs, freeze_existing=True)
                            f_ov += float(meta["select_flops"])
                            mf = model.coeffs_merge_flops(model._region_coeffs(new_idx))
                            active_flop_ratio_comp = 1.0 + mf / (B * fwd_1)
                            spawn_info = {
                                "spawn_step": steps_run,
                                "new_region": new_idx,
                                "parents": pw,
                                "parent_doms": [int(np.argmax(s3_state["region_dom_counts"][p, :4])) for p, _ in pw],
                                "w1": float(best_w1),
                                "cand_losses": [round(v, 4) for v in cand_losses],
                                "grid_losses": {k: round(v, 4) for k, v in grid_losses.items()},
                                "probe_loss": round(probe_loss, 4),
                                "surp_gap": round(surp_gap, 4),
                                "coh_mi": round(coh_mi, 4),
                                "child_params": meta["child_float_params"],
                            }
                        elif method == "bridge_cross_gate":
                            # Unsupervised 5-point logit-blend weight grid on pb=32 (exact parity with bridge_multiparent_warm!)
                            p1, p2, w_init, cand_losses, grid_losses, f_ps = model.select_top2_and_logit_weight(
                                pb, grid=(0.0, 0.25, 0.5, 0.75, 1.0)
                            )
                            f_ov += f_ps
                            s4_parent_sel += f_ps
                            bdims = default_bridge_dims(model_cfg)
                            new_idx, meta = model.spawn_cross_gate_bridge(p1, p2, w1_init=w_init, bdims=bdims, freeze_existing=True)
                            active_flop_ratio_comp = 2.0 + bridge_forward_flops_per_seq(model_cfg, bdims) / fwd_1
                            spawn_info = {
                                "spawn_step": steps_run,
                                "new_region": new_idx,
                                "parents": [(p1, w_init), (p2, 1.0 - w_init)],
                                "parent_doms": [
                                    int(np.argmax(s3_state["region_dom_counts"][p1, :4])),
                                    int(np.argmax(s3_state["region_dom_counts"][p2, :4])),
                                ],
                                "w1": round(w_init, 4),
                                "cand_losses": [round(v, 4) for v in cand_losses],
                                "grid_losses": {k: round(v, 4) for k, v in grid_losses.items()},
                                "bdims": bdims,
                                "probe_loss": round(probe_loss, 4),
                                "surp_gap": round(surp_gap, 4),
                                "coh_mi": round(coh_mi, 4),
                                "child_params": meta["child_float_params"],
                            }
                        else:
                            raise ValueError(f"Unknown Stage 4 method: {method}")

                        bridge_idx = int(new_idx)
                        region_frozen.append(False)
                        region_loss_mu.append(probe_loss)
                        region_loss_var.append(0.25)
                        bid_opts.append(torch.optim.AdamW(model.bidders[bridge_idx].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4))
                        replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))
                        new_tr = _make_tracker(rcfg, model_cfg.vocab_size)
                        new_tr.seed_clean(coh_seqs[:, :-1])
                        trackers.append(new_tr)
                        lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)
                        ood_buf.clear()

                        # Record @step 0 post-spawn BEFORE the first gradient update!
                        s4_flops += f_exec + f_ov
                        s4_ovh += f_ov
                        record_curves(0)
                        continue

            s4_flops += f_exec + f_ov
            s4_ovh += f_ov
            continue

        # POST-SPAWN: route batch sequences with bootstrap fallback to active bridge region
        steps_since_spawn += 1
        # During bridge cooldown, also route sequences surprising to frozen specialists to the active bridge
        if steps_since_spawn < rcfg.spawn_cooldown:
            r_ids = torch.full((B,), bridge_idx, dtype=torch.long)
            f_exec = model.region_step_flops(bridge_idx, B, is_active=True)
        else:
            r_ids = r_ids.clone()
            f_exec = 0.0
            for e in range(model.n_regions):
                cnt = int((r_ids == e).sum().item())
                if cnt > 0:
                    f_exec += model.region_step_flops(e, cnt, is_active=(e == bridge_idx))

        assert lm_opt is not None
        lm_opt.zero_grad(set_to_none=True)
        losses = model.forward_with_regions(batch, r_ids)
        if losses.requires_grad:
            losses.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
            lm_opt.step()

        # Train bridge's LightweightBidder on bridge's own winning sequences (0 replay of pure domains!)
        l_np = losses.detach().cpu().numpy()
        winners_np = r_ids.cpu().numpy()
        idx_b = np.where(winners_np == bridge_idx)[0]
        if len(idx_b) > 0:
            idx_t = torch.from_numpy(idx_b)
            trackers[bridge_idx].update(x_in[idx_t].detach())
            f_ov += len(idx_b) * hashed_bigram_update_flops_per_seq(model_cfg)
            targets = np.clip(-l_np[idx_b], -10.0, 0.0).astype(np.float32)
            assert replays[bridge_idx] is not None
            replays[bridge_idx].add(x_in[idx_t].detach(), torch.from_numpy(targets))
        rep_b = replays[bridge_idx]
        opt_b = bid_opts[bridge_idx]
        if rep_b is not None and opt_b is not None and rep_b.size >= 16:
            rx, ry = rep_b.sample(rcfg.replay_batch, rng)
            opt_b.zero_grad(set_to_none=True)
            pred = model.bidders[bridge_idx](rx, model.tok_emb.weight, unigram_nll)
            F.smooth_l1_loss(pred, ry).backward()
            torch.nn.utils.clip_grad_norm_(model.bidders[bridge_idx].parameters(), 1.0)
            opt_b.step()
            f_ov += rx.shape[0] * bid_tr_1

        s4_train_exec += f_exec
        s4_ovh += f_ov
        s4_flops += f_exec + f_ov

        if steps_since_spawn in STEP_OFFSETS or next_flop_idx < len(FLOP_FRACS) and (s4_flops / s4_budget) >= FLOP_FRACS[next_flop_idx] - 1e-6:
            record_curves(steps_since_spawn)

    # Ensure final FLOP curve point recorded
    record_curves(steps_since_spawn, force_flop=True)

    # Strictly verify ZERO parameter drift across ALL frozen Stage 0-3 specialists R0..R3!
    max_param_drift = model.compute_param_drift(all_s3_snap, all_s3_regions)
    iso_pure_after = [_eval_single_region(model, dom_to_reg[d], test_tokens[d]) for d in range(4)]
    iso_pure_drift_loss = float(max(abs(a - b) for a, b in zip(iso_pure_after, iso_pure_ref)))
    assert max_param_drift == 0.0, f"CRITICAL: frozen param drift {max_param_drift} != 0.0 on {method}!"

    ev5 = _eval_full_5way(
        model, test_tokens, comp_test, unigram_nll, trackers, rcfg.ood_gamma, rcfg.ood_margin,
        spawn_dist_thresh=rcfg.spawn_dist_thresh, n_base_frozen=n_base_frozen
    )
    comp_iso_final = _eval_single_region(model, bridge_idx, comp_test) if bridge_idx >= 0 else ev5["comp_routed_loss"]
    routed_fgt = float(np.mean([ev5["per_pure_loss"][d] - pre_ev5["per_pure_loss"][d] for d in range(4)]))
    routed_fgt_g = float(np.mean([ev5["per_pure_loss_guarded"][d] - pre_ev5["per_pure_loss_guarded"][d] for d in range(4)]))

    pstats = model.count_params()
    inc_p = int(pstats["total_stored_fp32_equiv"] - pre_s3_params)
    pstats["stage4_inc_params"] = inc_p
    pstats["stage4_inc_pct_r0"] = 100.0 * float(inc_p) / float(pstats["base_r0_params"])

    return {
        "method": method,
        "seed": int(rcfg.seed),
        "wall_sec": round(time.time() - t0, 2),
        "n_regions_final": int(model.n_regions),
        "spawned": bool(spawned),
        "spawn_info": spawn_info,
        "comp_iso_final": float(comp_iso_final),
        "comp_routed_final": float(ev5["comp_routed_loss"]),
        "comp_routed_guarded": float(ev5["comp_routed_loss_guarded"]),
        "pure_mean_final": float(ev5["pure_mean_loss"]),
        "pure_mean_guarded": float(ev5["pure_mean_loss_guarded"]),
        "per_pure_final": ev5["per_pure_loss"],
        "all5_mean_final": float(ev5["all5_mean_loss"]),
        "routed_pure_forgetting": routed_fgt,
        "routed_pure_forgetting_guarded": routed_fgt_g,
        "iso_pure_drift_loss": iso_pure_drift_loss,
        "max_frozen_param_drift": float(max_param_drift),
        "step_curve_iso": step_curve_iso,
        "flop_curve_iso": flop_curve_iso,
        "step_curve_routed": step_curve_routed,
        "active_flop_ratio_comp": float(active_flop_ratio_comp),
        "params": pstats,
        "s4_flops": {
            "total": float(s4_flops),
            "train_and_merge": float(s4_train_exec),
            "overhead": float(s4_ovh),
            "parent_sel": float(s4_parent_sel),
            "steps_run": int(steps_run),
            "steps_post_spawn": int(steps_since_spawn) if spawned else 0,
            "overhead_frac": float(s4_ovh / s4_flops) if s4_flops > 0 else 0.0,
        },
        "total_all_stages_flops": float(s3_state["s3_flops_train"] + s3_state["s3_flops_ovh"] + s4_flops),
        "nmi5": ev5["nmi5"],
        "purity5": ev5["purity5"],
        "nmi5_guarded": ev5["nmi5_guarded"],
        "conf_mat_5": ev5["conf_mat_5"],
        "conf_mat_5_guarded": ev5["conf_mat_5_guarded"],
    }


def _interp_curve(curve: Dict[str, float], key: str) -> Optional[float]:
    if key in curve:
        return float(curve[key])
    # Fallback to nearest <= key if run stopped right before key
    target = float(key)
    avail = sorted((float(k), float(v)) for k, v in curve.items())
    if not avail:
        return None
    le = [v for k, v in avail if k <= target]
    return le[-1] if le else avail[0][1]


def summarize_benchmark(bm: str, bm_data: Dict[str, Any]) -> Dict[str, Any]:
    zs_list = bm_data["zeroshot"]
    adapt_list = bm_data["adapt"]
    sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0

    # Zero-shot table
    print("\n" + "=" * 150)
    print(f"BENCHMARK: {bm} | ZERO-SHOT COMPOSITIONAL EVALUATION (Stage 3 Frozen Specialists, n={len(zs_list)} seeds)")
    print("-" * 150)
    print(
        f"{'Hybrid Set':<24} | {'Rel':<12} | {'Top1':>6} | {'SoupEq':>6} | {'SoupT2':>6} | {'LogEq':>6} | "
        f"{'LogT2':>6} | {'ProbEq':>6} | {'Rec':>5} | {'SoupFL':>7} | {'OrcS5':>6} | {'OrcL5':>6} | {'OrcG':>6}"
    )
    print("-" * 150)
    zs_summary: Dict[str, Any] = {}
    pure_s = {
        k: float(np.mean([z["pure_summary"][k] for z in zs_list]))
        for k in (
            "top1_frozen", "top2_logit_blend", "top2_logit_eq05",
            "delta_soup_zeroshot", "delta_soup_tau2", "delta_soup_eq05",
            "top2_adapt_soup", "top2_adapt_logit", "top2_fire_rate",
        )
    }
    print(
        f"{'PURE_MEAN (R0-R3)':<24} | {'pure':<12} | {pure_s['top1_frozen']:6.3f} | "
        f"{pure_s['delta_soup_eq05']:6.3f} | {pure_s['delta_soup_tau2']:6.3f} | {pure_s['top2_logit_eq05']:6.3f} | "
        f"{'-':>6} | {'-':>6} | {'-':>5} | {'-':>7} | {'-':>6} | {'-':>6} | {'-':>6}"
    )
    hnames = list(zs_list[0]["hybrids"].keys())
    for hn in hnames:
        hs = [z["hybrids"][hn] for z in zs_list]
        t1 = np.array([h["top1_frozen"] for h in hs])
        sb = np.array([h["delta_soup_zeroshot"] for h in hs])
        se = np.array([h["delta_soup_eq05"] for h in hs])
        st2 = np.array([h.get("delta_soup_tau2", h["delta_soup_zeroshot"]) for h in hs])
        lb = np.array([h["top2_logit_blend"] for h in hs])
        le = np.array([h.get("top2_logit_eq05", h["top2_logit_blend"]) for h in hs])
        lt2 = np.array([h.get("top2_logit_tau2", h["top2_logit_blend"]) for h in hs])
        pm = np.array([h.get("top2_prob_eq05", h["top2_prob_mix"]) for h in hs])
        pr = np.array([h["pair_recall"] for h in hs if h["pair_recall"] is not None])
        sf = np.array([h["soup_active_flop_ratio"] for h in hs])
        os5 = np.array([h["oracle_diag"]["w05_delta_soup"] for h in hs])
        og = np.array([h["oracle_diag"]["best_grid_soup"] for h in hs])
        ob = np.array([h["oracle_diag"]["best_single"] for h in hs])
        olb = np.array([h["oracle_diag"]["w05_logit_blend"] for h in hs])
        rel = hs[0]["oracle_diag"]["relation"]
        print(
            f"{hn:<24} | {rel:<12} | {t1.mean():6.3f} | {se.mean():6.3f} | {st2.mean():6.3f} | {le.mean():6.3f} | "
            f"{lt2.mean():6.3f} | {pm.mean():6.3f} | {pr.mean():5.2f} | {sf.mean():6.3f}x | {os5.mean():6.3f} | {olb.mean():6.3f} | {og.mean():6.3f}"
        )
        zs_summary[hn] = {
            "relation": rel,
            "top1_mean": float(t1.mean()), "top1_std": sd(t1),
            "soup_mean": float(sb.mean()), "soup_std": sd(sb),
            "soup_eq05_mean": float(se.mean()), "soup_eq05_std": sd(se),
            "soup_tau2_mean": float(st2.mean()), "soup_tau2_std": sd(st2),
            "logit2_mean": float(lb.mean()), "logit2_std": sd(lb),
            "logit2_eq05_mean": float(le.mean()), "logit2_eq05_std": sd(le),
            "logit2_tau2_mean": float(lt2.mean()), "logit2_tau2_std": sd(lt2),
            "prob2_eq05_mean": float(pm.mean()), "prob2_eq05_std": sd(pm),
            "pair_recall": float(pr.mean()) if len(pr) else 0.0,
            "soup_flop_ratio": float(sf.mean()),
            "oracle_best_single": float(ob.mean()),
            "oracle_w05_soup": float(os5.mean()),
            "oracle_best_grid_soup": float(og.mean()),
            "oracle_w05_logit": float(olb.mean()),
        }

    # Adaptation table
    methods = list(dict.fromkeys(r["method"] for r in adapt_list))
    by_m = {m: [r for r in adapt_list if r["method"] == m] for m in methods}
    ref_cold = None
    if "spawn_cold" in by_m:
        ref_cold = float(np.mean([r["params"]["total_stored_fp32_equiv"] for r in by_m["spawn_cold"]]))

    print("\n" + "=" * 160)
    print(f"BENCHMARK: {bm} | STAGE 4 AUTONOMOUS BRIDGE ADAPTATION (Equal FLOPs, 0% Replay, primary={bm_data['primary_name']})")
    print("-" * 160)
    print(
        f"{'Method':<24} | {'@20':>6} | {'@40':>6} | {'@60':>6} | {'CompIso':>13} | {'CompRtG':>7} | "
        f"{'PureRtG':>7} | {'RtFgt':>7} | {'RtFgtG':>7} | {'Inc%R0':>6} | {'ActFL':>6} | {'Drift':>7} | {'Spn':>4}"
    )
    print("-" * 160)
    ad_summary: Dict[str, Any] = {}
    for m in methods:
        runs = by_m[m]
        c_iso = np.array([r["comp_iso_final"] for r in runs])
        c_rt = np.array([r["comp_routed_final"] for r in runs])
        c_rtg = np.array([r.get("comp_routed_guarded", r["comp_routed_final"]) for r in runs])
        p_rt = np.array([r["pure_mean_final"] for r in runs])
        p_rtg = np.array([r.get("pure_mean_guarded", r["pure_mean_final"]) for r in runs])
        fgt = np.array([r["routed_pure_forgetting"] for r in runs])
        fgtg = np.array([r.get("routed_pure_forgetting_guarded", r["routed_pure_forgetting"]) for r in runs])
        inc_pct = np.array([r["params"]["stage4_inc_pct_r0"] for r in runs])
        tot_p = np.array([r["params"]["total_stored_fp32_equiv"] for r in runs])
        act_f = np.array([r["active_flop_ratio_comp"] for r in runs])
        drift = float(max(r["max_frozen_param_drift"] for r in runs))
        spn = np.mean([1.0 if r["spawned"] else 0.0 for r in runs])
        s20 = [v for v in (_interp_curve(r["step_curve_iso"], "20") for r in runs) if v is not None]
        s40 = [v for v in (_interp_curve(r["step_curve_iso"], "40") for r in runs) if v is not None]
        s60 = [v for v in (_interp_curve(r["step_curve_iso"], "60") for r in runs) if v is not None]
        print(
            f"{m:<24} | {(np.mean(s20) if s20 else float('nan')):6.3f} | {(np.mean(s40) if s40 else float('nan')):6.3f} | "
            f"{(np.mean(s60) if s60 else float('nan')):6.3f} | {c_iso.mean():6.3f}±{sd(c_iso):5.3f} | {c_rtg.mean():7.3f} | "
            f"{p_rtg.mean():7.3f} | {fgt.mean():+7.4f} | {fgtg.mean():+7.4f} | {inc_pct.mean():5.1f}% | {act_f.mean():5.2f}x | {drift:7.1e} | {spn:4.2f}"
        )
        ad_summary[m] = {
            "n_seeds": len(runs),
            "at20_mean": float(np.mean(s20)) if s20 else None,
            "at20_std": sd(np.array(s20)) if len(s20) > 1 else 0.0,
            "at40_mean": float(np.mean(s40)) if s40 else None,
            "at40_std": sd(np.array(s40)) if len(s40) > 1 else 0.0,
            "at60_mean": float(np.mean(s60)) if s60 else None,
            "at60_std": sd(np.array(s60)) if len(s60) > 1 else 0.0,
            "comp_iso_mean": float(c_iso.mean()), "comp_iso_std": sd(c_iso),
            "comp_routed_mean": float(c_rt.mean()), "comp_routed_std": sd(c_rt),
            "comp_routed_guarded_mean": float(c_rtg.mean()), "comp_routed_guarded_std": sd(c_rtg),
            "pure_mean": float(p_rt.mean()), "pure_std": sd(p_rt),
            "pure_guarded_mean": float(p_rtg.mean()), "pure_guarded_std": sd(p_rtg),
            "routed_forgetting_mean": float(fgt.mean()),
            "routed_forgetting_guarded_mean": float(fgtg.mean()),
            "total_params_mean": float(tot_p.mean()),
            "pct_of_spawn_cold": float(100.0 * tot_p.mean() / ref_cold) if ref_cold else 100.0,
            "stage4_inc_pct_r0_mean": float(inc_pct.mean()),
            "active_flop_ratio_comp": float(act_f.mean()),
            "max_frozen_param_drift": drift,
            "spawn_rate": float(spn),
        }

    # Paired t-tests (when >=2 seeds)
    paired: Dict[str, Any] = {}
    pairs_to_test = [
        ("bridge_multiparent_warm", "spawn_single_parent"),
        ("bridge_multiparent_warm", "spawn_cold"),
        ("bridge_cross_gate", "spawn_single_parent"),
        ("bridge_cross_gate", "bridge_multiparent_warm"),
        ("bridge_cross_gate", "spawn_cold"),
    ]
    for a, b in pairs_to_test:
        if a in by_m and b in by_m and len(by_m[a]) == len(by_m[b]) and len(by_m[a]) >= 2:
            va = np.array([r["comp_iso_final"] for r in sorted(by_m[a], key=lambda x: x["seed"])])
            vb = np.array([r["comp_iso_final"] for r in sorted(by_m[b], key=lambda x: x["seed"])])
            if np.allclose(va, vb):
                pval = 1.0
            else:
                _, pval = ttest_rel(va, vb)
            paired[f"{a}_vs_{b}_final"] = {"diff": float((va - vb).mean()), "p_val": float(pval)}

    return {"pure_zeroshot": pure_summary_or(pure_s), "zeroshot": zs_summary, "adapt": ad_summary, "paired_tests": paired}


def pure_summary_or(d: Dict[str, float]) -> Dict[str, float]:
    return dict(d)


def _method_style(m: str) -> Tuple[str, str]:
    table = {
        "dense": ("#7f8c8d", ":"),
        "joint_oracle": ("#111111", "--"),
        "top1_frozen": ("#c0392b", ":"),
        "spawn_cold": ("#e67e22", "-."),
        "spawn_single_parent": ("#2980b9", "--"),
        "bridge_multiparent_warm": ("#27ae60", "-"),
        "bridge_cross_gate": ("#8e44ad", "-"),
    }
    return table.get(m, ("#2c3e50", "-"))


def plot_zeroshot(data: Dict[str, Any], out_png: Path) -> None:
    bms = list(data["benchmarks"].keys())
    fig, axes = plt.subplots(1, len(bms), figsize=(7.6 * len(bms), 5.0), squeeze=False)
    for col, bm in enumerate(bms):
        ax = axes[0, col]
        zs_s = data["benchmarks"][bm]["summary"]["zeroshot"]
        # Pick compact set of informative bars (skip _half on real if too many)
        names = [n for n in zs_s.keys() if not n.endswith("_half")]
        if len(names) == 0:
            names = list(zs_s.keys())
        x = np.arange(len(names))
        w = 0.20
        t1 = [zs_s[n]["top1_mean"] for n in names]
        sp = [zs_s[n].get("soup_eq05_mean", zs_s[n]["soup_mean"]) for n in names]
        lb = [zs_s[n].get("logit2_eq05_mean", zs_s[n]["logit2_mean"]) for n in names]
        og = [zs_s[n]["oracle_best_grid_soup"] for n in names]
        ax.bar(x - 1.5 * w, t1, width=w, label="top1_frozen (1.0×)", color="#c0392b", alpha=0.88)
        ax.bar(x - 0.5 * w, sp, width=w, label="delta_soup_eq05 (~1.03×)", color="#27ae60", alpha=0.88)
        ax.bar(x + 0.5 * w, lb, width=w, label="top2_logit_eq05 (2.0×)", color="#2980b9", alpha=0.88)
        ax.bar(x + 1.5 * w, og, width=w, label="oracle_grid_soup (diag)", color="#16a085", alpha=0.55, hatch="//")
        ax.set_xticks(x)
        short = [n.replace("_int16", "").replace("math_gsm8k", "gsm8k") for n in names]
        ax.set_xticklabels(short, rotation=24, ha="right", fontsize=8.5)
        ax.set_ylabel("Zero-Shot Test Loss (nats)")
        ax.set_title(f"{bm}: Zero-Shot Composition", fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        y_top = max(max(t1), max(sp), max(lb), max(og))
        ax.set_ylim(0.0, y_top * 1.18)
        ax.legend(fontsize=7.4, loc="upper center", ncol=2, framealpha=0.92)
    fig.suptitle("Exp 8B: Zero-Shot On-the-Fly Delta Composition (LoRA Soup) vs Top-1 & Top-2 Logit Blend", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_transfer_curves(data: Dict[str, Any], out_png: Path) -> None:
    bms = list(data["benchmarks"].keys())
    fig, axes = plt.subplots(len(bms), 2, figsize=(13.6, 4.7 * len(bms)), squeeze=False)
    plot_methods = ["spawn_cold", "spawn_single_parent", "bridge_multiparent_warm", "bridge_cross_gate"]

    for row, bm in enumerate(bms):
        bm_d = data["benchmarks"][bm]
        adapt = bm_d["adapt"]
        summ_ad = bm_d["summary"]["adapt"]
        summ_zs = bm_d["summary"]["zeroshot"]
        prim = bm_d["primary_name"]

        # Col 0: Loss vs steps post-spawn
        ax = axes[row, 0]
        for m in plot_methods:
            runs = [r for r in adapt if r["method"] == m and r["spawned"]]
            if not runs:
                continue
            color, ls = _method_style(m)
            xs, mus, sds = [], [], []
            for off in STEP_OFFSETS:
                vals = [_interp_curve(r["step_curve_iso"], str(off)) for r in runs]
                vals = [v for v in vals if v is not None]
                if vals:
                    xs.append(off)
                    mus.append(float(np.mean(vals)))
                    sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            xa, ya, sa = np.asarray(xs), np.asarray(mus), np.asarray(sds)
            ax.plot(xa, ya, label=m, color=color, linestyle=ls, marker="o", markersize=3.8, lw=2.0)
            if len(runs) > 1:
                ax.fill_between(xa, ya - sa, ya + sa, color=color, alpha=0.12)
        if "top1_frozen" in summ_ad:
            ax.axhline(summ_ad["top1_frozen"]["comp_iso_mean"], color="#c0392b", ls=":", lw=1.2, label="top1_frozen")
        if prim in summ_zs:
            ax.axhline(summ_zs[prim].get("soup_eq05_mean", summ_zs[prim]["soup_mean"]), color="#2ecc71", ls=":", lw=1.2, label="delta_soup_eq05")
        if "joint_oracle" in summ_ad:
            ax.axhline(summ_ad["joint_oracle"]["comp_iso_mean"], color="#111111", ls="--", lw=1.2, label="joint_oracle")
        ax.set_xlabel("Gradient Steps After Autonomous Spawn")
        ax.set_ylabel("Primary Hybrid Test Loss (nats)")
        ax.set_title(f"{bm} ({prim}): Post-Spawn Sample Efficiency", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3, loc="upper right")

        # Col 1: Loss vs fraction of equal Stage 4 FLOP budget
        ax = axes[row, 1]
        for m in plot_methods:
            runs = [r for r in adapt if r["method"] == m]
            if not runs:
                continue
            color, ls = _method_style(m)
            xs, mus, sds = [], [], []
            for ff in FLOP_FRACS:
                k = f"{ff:.2f}"
                vals = [_interp_curve(r["flop_curve_iso"], k) for r in runs]
                vals = [v for v in vals if v is not None]
                if vals:
                    xs.append(ff * 100.0)
                    mus.append(float(np.mean(vals)))
                    sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            xa, ya, sa = np.asarray(xs), np.asarray(mus), np.asarray(sds)
            ax.plot(xa, ya, label=m, color=color, linestyle=ls, marker="s", markersize=3.8, lw=2.0)
            if len(runs) > 1:
                ax.fill_between(xa, ya - sa, ya + sa, color=color, alpha=0.12)
        if "joint_oracle" in summ_ad:
            ax.axhline(summ_ad["joint_oracle"]["comp_iso_mean"], color="#111111", ls="--", lw=1.2, label="joint_oracle")
        ax.set_xlabel("% of Equal Stage 4 FLOP Budget")
        ax.set_ylabel("Primary Hybrid Test Loss (nats)")
        ax.set_title(f"{bm}: Strict Equal-FLOP Adaptation Curves", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3, loc="upper right")

    fig.suptitle("Exp 8B: Autonomous Multi-Parent Bridge Adaptation (Steps & Strict Equal FLOPs)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_pareto(data: Dict[str, Any], out_png: Path) -> None:
    bms = list(data["benchmarks"].keys())
    fig, axes = plt.subplots(len(bms), 2, figsize=(13.2, 4.7 * len(bms)), squeeze=False)
    for row, bm in enumerate(bms):
        bm_d = data["benchmarks"][bm]
        ad = bm_d["summary"]["adapt"]
        zs = bm_d["summary"]["zeroshot"]
        prim = bm_d["primary_name"]

        # Col 0: Hybrid Loss vs Incremental Stage 4 Params (% of R0)
        ax = axes[row, 0]
        off_p = {
            "top1_frozen": (6, 4),
            "spawn_cold": (-48, 8) if bm == "real_v2048_comp" else (-48, 8),
            "spawn_single_parent": (8, 9),
            "bridge_multiparent_warm": (8, -11),
            "bridge_cross_gate": (-44, -14) if bm == "real_v2048_comp" else (7, 8),
        }
        for m, s in ad.items():
            if m in ("dense", "joint_oracle"):
                continue
            color, _ = _method_style(m)
            ax.errorbar(
                s["stage4_inc_pct_r0_mean"], s["comp_iso_mean"], yerr=s["comp_iso_std"],
                fmt="o", color=color, markersize=8, capsize=3, lw=1.4, zorder=4
            )
            dx, dy = off_p.get(m, (6, 2))
            ax.annotate(m, (s["stage4_inc_pct_r0_mean"], s["comp_iso_mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.2)
        if prim in zs:
            ax.scatter([0.0], [zs[prim].get("soup_eq05_mean", zs[prim]["soup_mean"])], marker="^", s=70, color="#2ecc71", zorder=5, label="delta_soup_eq05 (0 inc)")
            ax.scatter([0.0], [zs[prim].get("logit2_eq05_mean", zs[prim]["logit2_mean"])], marker="v", s=70, color="#3498db", zorder=5, label="top2_logit_eq05 (0 inc)")
        if "joint_oracle" in ad:
            ax.axhline(ad["joint_oracle"]["comp_iso_mean"], color="#111111", ls="--", lw=1.1, label="joint_oracle")
        ax.axvline(15.0, color="#8e44ad", ls=":", lw=1.1, alpha=0.6, label="15% R0 cap")
        ax.set_xlim(-4.0, 94.0)
        ax.set_xlabel("Incremental Stage 4 Stored Params (% of Single Region R0)")
        ax.set_ylabel("Final Primary Hybrid Loss (nats)")
        ax.set_title(f"{bm}: Accuracy vs Bridge Parameter Cost", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3, loc="best")

        # Col 1: Hybrid Loss vs Active Inference FLOPs (x dense)
        ax = axes[row, 1]
        off_f = {
            "joint_oracle": (8, -4),
            "top1_frozen": (8, -5),
            "spawn_cold": (8, 8) if bm == "real_v2048_comp" else (12, -13),
            "spawn_single_parent": (8, 8) if bm == "real_v2048_comp" else (8, 18),
            "bridge_multiparent_warm": (8, -11) if bm == "real_v2048_comp" else (12, 5),
            "bridge_cross_gate": (-78, 8),
        }
        for m, s in ad.items():
            if m in ("dense",):
                continue
            color, _ = _method_style(m)
            ax.errorbar(
                s["active_flop_ratio_comp"], s["comp_iso_mean"], yerr=s["comp_iso_std"],
                fmt="s", color=color, markersize=8, capsize=3, lw=1.4, zorder=4
            )
            dx, dy = off_f.get(m, (5, 2))
            ax.annotate(m, (s["active_flop_ratio_comp"], s["comp_iso_mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.2)
        if prim in zs:
            ax.scatter([zs[prim]["soup_flop_ratio"]], [zs[prim].get("soup_eq05_mean", zs[prim]["soup_mean"])], marker="^", s=75, color="#2ecc71", zorder=5, label="delta_soup_eq05")
            ax.scatter([2.0], [zs[prim].get("logit2_eq05_mean", zs[prim]["logit2_mean"])], marker="v", s=75, color="#3498db", zorder=5, label="top2_logit_eq05")
        ax.set_xlim(0.95, 2.24)
        ax.set_xlabel("Active Inference FLOPs on Hybrid (× Single Region Dense)")
        ax.set_ylabel("Final Primary Hybrid Loss (nats)")
        ax.set_title(f"{bm}: Accuracy vs Active Inference FLOPs", fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.3, loc="best")

    fig.suptitle("Exp 8B: Pareto Trade-offs — Bridge Parameters & Active FLOPs vs Compositional Loss", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_retention_and_parents(data: Dict[str, Any], out_png: Path) -> None:
    bms = list(data["benchmarks"].keys())
    fig, axes = plt.subplots(1, len(bms), figsize=(7.6 * len(bms), 4.8), squeeze=False)
    for col, bm in enumerate(bms):
        ax = axes[0, col]
        ad = data["benchmarks"][bm]["summary"]["adapt"]
        methods = [m for m in ad if m not in ("joint_oracle", "dense")]
        x = np.arange(len(methods))
        w = 0.36
        fgt = [ad[m]["routed_forgetting_mean"] for m in methods]
        fgtg = [ad[m].get("routed_forgetting_guarded_mean", ad[m]["routed_forgetting_mean"]) for m in methods]
        ax.bar(x - 0.5 * w, fgt, width=w, color="#e74c3c", alpha=0.80, label="Raw auction Δloss")
        ax.bar(x + 0.5 * w, fgtg, width=w, color="#27ae60", alpha=0.90, label="JS-guarded residual Δloss")
        ax.axhline(0.0, color="#111111", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=24, ha="right", fontsize=8.0)
        ax.set_ylabel("Routed Pure-Domain Forgetting (Δ nats)")
        ax.set_title(f"{bm}: Pure R0–R3 Retention After Stage 4", fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.6, loc="best")
        for i, m in enumerate(methods):
            dr = ad[m]["max_frozen_param_drift"]
            ax.text(i + 0.5 * w, fgtg[i], f"Δw={dr:.0e}", ha="center", va=("bottom" if fgtg[i] >= 0 else "top"), fontsize=6.4)
    fig.suptitle("Exp 8B: Pure-Domain Retention — Raw Auction vs JS-Guarded Residual Routing (Δw = 0.00e+00)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 8B Runner")
    ap.add_argument("--benchmarks", type=str, nargs="+", default=["real_v2048_comp", "comp_synth"],
                    choices=["real_v2048_comp", "comp_synth"])
    ap.add_argument("--methods", type=str, nargs="+", default=ALL_ADAPT_METHODS, choices=ALL_ADAPT_METHODS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps-per-stage", type=int, default=120)
    ap.add_argument("--steps-comp", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-lm", type=float, default=3e-3)
    ap.add_argument("--surprise-thresh", type=float, default=0.45)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-dir", type=str, default=str(results_dir('exp8b_bridge_delta_composition')))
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
        full_out = {"args": vars(args), "benchmarks": {}}

    for bm in args.benchmarks:
        bundle = _load_benchmark_bundle(bm, out_dir)
        model_cfg = ModelConfig(
            vocab_size=int(bundle["vocab_size"]),
            seq_len=int(bundle["seq_len"]),
            n_layers=3,
            d_model=64,
            n_heads=4,
            d_ff=256,
        )
        tcfg = _benchmark_tracker_cfg(bm)
        bm_entry = full_out["benchmarks"].setdefault(
            bm,
            {
                "primary_name": bundle["comp_primary_name"],
                "domain_names": list(bundle["domain_names"]),
                "stage3_runs": [],
                "zeroshot": [],
                "adapt": [],
                "summary": {},
            },
        )
        done_adapt = {(r["method"], int(r["seed"])) for r in bm_entry["adapt"]}
        done_zs = {int(z["seed"]) for z in bm_entry["zeroshot"]}

        print(f"\n=== Benchmark: {bm} | V={model_cfg.vocab_size} T={model_cfg.seq_len} primary={bundle['comp_primary_name']} ===", flush=True)
        for seed in args.seeds:
            rcfg = Exp4RunConfig(
                scenario="sequential",
                method="auction_full_eh_ln",
                seed=seed,
                batch_size=args.batch_size,
                steps_per_stage=args.steps_per_stage,
                lr_lm=args.lr_lm,
                **tcfg,
            )

            need_mod = (seed not in done_zs) or any(
                (m, int(seed)) not in done_adapt for m in args.methods if m not in ("dense", "joint_oracle")
            )
            if need_mod:
                s3_state = _run_stage0_to_3(bundle, model_cfg, rcfg)
                print(
                    f"  [S3] seed={seed} reg={s3_state['model'].n_regions} parents={s3_state['parent_ids']} "
                    f"dom2reg={s3_state['dom_to_region']} pure={s3_state['ev3']['mean_loss']:.3f} "
                    f"NMI={s3_state['ev3']['nmi']:.3f} drift={s3_state['s3_max_param_drift']:.1e} "
                    f"loss_mu={[round(x, 2) for x in s3_state['region_loss_mu']]} ({s3_state['s3_wall_sec']:.1f}s)",
                    flush=True,
                )
                bm_entry["stage3_runs"] = [x for x in bm_entry["stage3_runs"] if int(x["seed"]) != int(seed)]
                bm_entry["stage3_runs"].append(
                    {
                        "seed": int(seed),
                        "n_regions": int(s3_state["model"].n_regions),
                        "parent_ids": s3_state["parent_ids"],
                        "dom_to_region": s3_state["dom_to_region"],
                        "pure_mean_loss": float(s3_state["ev3"]["mean_loss"]),
                        "pure_per_dom": s3_state["ev3"]["per_domain_loss"],
                        "region_loss_mu": [round(x, 4) for x in s3_state["region_loss_mu"]],
                        "nmi": float(s3_state["ev3"]["nmi"]),
                        "spawn_events": s3_state["spawn_events"],
                        "s3_max_param_drift": float(s3_state["s3_max_param_drift"]),
                        "s3_wall_sec": s3_state["s3_wall_sec"],
                    }
                )
                if seed not in done_zs:
                    zs = _eval_zeroshot_suite(s3_state, bundle, model_cfg, rcfg, tau=args.tau)
                    zs["seed"] = int(seed)
                    bm_entry["zeroshot"].append(zs)
                    done_zs.add(int(seed))
                    ph = zs["hybrids"][bundle["comp_primary_name"]]
                    print(
                        f"  [ZS] seed={seed} {bundle['comp_primary_name']}: top1={ph['top1_frozen']:.3f} "
                        f"soupEq={ph['delta_soup_eq05']:.3f}({ph['soup_active_flop_ratio']:.2f}x) "
                        f"soupT2={ph['delta_soup_tau2']:.3f} logEq={ph['top2_logit_eq05']:.3f}(2.0x) "
                        f"recall={ph['pair_recall']:.2f} dist={ph['min_dist_mean']:.2f} dloss={ph['loss_surprise_mean']:+.2f} "
                        f"orcG={ph['oracle_diag']['best_grid_soup']:.3f}(w1={ph['oracle_diag']['best_grid_w1']})",
                        flush=True,
                    )
                    json_path.write_text(json.dumps(full_out, indent=2))
            else:
                s3_state = None

            for m in args.methods:
                if (m, int(seed)) in done_adapt:
                    print(f"  [S4] seed={seed} {m:<24} | SKIP (checkpointed)", flush=True)
                    continue
                if m in ("dense", "joint_oracle"):
                    res = _run_dense_or_oracle(bundle, model_cfg, rcfg, m, args.steps_comp)
                else:
                    assert s3_state is not None
                    res = _run_stage4_modular(
                        s3_state, bundle, model_cfg, rcfg, m, args.steps_comp, surprise_thresh=args.surprise_thresh
                    )
                bm_entry["adapt"].append(res)
                done_adapt.add((m, int(seed)))
                json_path.write_text(json.dumps(full_out, indent=2))
                s20 = _interp_curve(res["step_curve_iso"], "20")
                s40 = _interp_curve(res["step_curve_iso"], "40")
                sp_p = res["spawn_info"]["parents"] if res["spawn_info"] else []
                print(
                    f"  [S4] seed={seed} {m:<24} | @20={(s20 if s20 is not None else float('nan')):.3f} "
                    f"@40={(s40 if s40 is not None else float('nan')):.3f} "
                    f"iso={res['comp_iso_final']:.3f} rtG={res['comp_routed_guarded']:.3f} "
                    f"pureG={res['pure_mean_guarded']:.3f}(fgt={res['routed_pure_forgetting']:+.3f}/g={res['routed_pure_forgetting_guarded']:+.3f}) "
                    f"inc={res['params']['stage4_inc_pct_r0']:.1f}%R0 "
                    f"act={res['active_flop_ratio_comp']:.2f}x drift={res['max_frozen_param_drift']:.0e} "
                    f"spn={int(res['spawned'])}{sp_p} ({res['wall_sec']:.1f}s)",
                    flush=True,
                )

        bm_entry["summary"] = summarize_benchmark(bm, bm_entry)
        json_path.write_text(json.dumps(full_out, indent=2))

    if not args.no_plots:
        p_zs = out_dir / f"{args.tag}_zeroshot.png"
        p_tr = out_dir / f"{args.tag}_transfer_curves.png"
        p_pa = out_dir / f"{args.tag}_pareto.png"
        p_rt = out_dir / f"{args.tag}_retention.png"
        plot_zeroshot(full_out, p_zs)
        plot_transfer_curves(full_out, p_tr)
        plot_pareto(full_out, p_pa)
        plot_retention_and_parents(full_out, p_rt)
        print(f"\nSaved JSON     : {json_path}\nSaved zeroshot : {p_zs}\nSaved curves   : {p_tr}\nSaved pareto   : {p_pa}\nSaved retention: {p_rt}")
    else:
        print(f"\nSaved JSON     : {json_path}")


if __name__ == "__main__":
    main()
