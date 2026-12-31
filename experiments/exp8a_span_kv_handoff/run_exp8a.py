"""
Experiment 8A Runner: Mid-Sequence Span/Token Routing via Frozen Shared-Attention KV Handoff.

Trains continual 4-domain models with zero stage notifications, zero replay, exact equal
total FLOPs, and 0.00e+00 frozen region drift, then evaluates zero-shot mid-sequence
composition across:
  - Pure single-domain regression check (false mid-sequence switch rate)
  - Concat-2 (32+32 across all 6 domain pairs, balanced A->B and B->A)
  - Interleaved-4 (16+16+16+16 pairwise A+B+A+B AND 4-way distinct d0->d1->d2->d3)
  - Natural Cross-Boundary Shared-Content-Token probe (real_v2048 & overlap_hard)
  - Controlled Cross-Boundary Reference Task (cross_ref: 4-slot entity binding NLL & Top-1 acc)

Benchmarks:
  - real_v2048  : prose -> python -> math_gsm8k -> sql (V=2048, T=64)
  - overlap_hard: stories -> python -> math -> json_sql (V=512, T=64)
  - cross_ref   : spec_prose -> py_impl -> math_calc -> sql_query (exact entity invariance)

Trained models:
  - dense            : sequential dense SmallGPT
  - std_moe_lb       : fixed-expert (E=4) MoE with load balancing
  - joint_oracle     : simultaneous multi-domain dense upper bound
  - full_warm        : Exp 7 TransferModularBrainGPT (parent-selected warm-start)
  - full_cold        : Exp 7 TransferModularBrainGPT (cold random child init)
  - delta_shU32_r8   : Exp 7 CompressedDeltaBrainGPT (Shared-U=32, head_bias, LoRA r_ff=8)
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from core.paths import results_dir
from experiments.exp8a_span_kv_handoff.cross_ref_data import load_or_build_cross_ref_dataset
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
from core.modular_brain import (
    ModularBrainGPT,
    RegionReplayBuffer,
    adapter_train_flops_per_seq,
    compute_nmi_and_purity,
    router_flops_per_seq,
)
from experiments.exp4_real_text_emb_ln.real_data import load_or_build_real_dataset
from experiments.exp7_transfer_compression.run_exp7 import _eval_single_region_domain, parse_method_spec
from experiments.exp8a_span_kv_handoff.span_kv_handoff import (
    build_mixed_eval_suite,
    evaluate_routing_policy,
    verify_span_handoff_invariants,
)
from experiments.exp7_transfer_compression.transfer_models import CompressedDeltaBrainGPT, TransferModularBrainGPT


# ---------------------------------------------------------------------------
# Benchmark Loaders & Tracker Configurations
# ---------------------------------------------------------------------------

def load_benchmark(bm: str, out_dir: Path) -> Tuple[Dict[str, Any], str, Dict[str, Any], ModelConfig]:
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
    elif bm == "overlap_hard":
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
    elif bm == "cross_ref":
        bundle = load_or_build_cross_ref_dataset(
            cache_dir=str(out_dir / "data_cache"),
            train_per_domain=4000,
            test_per_domain=512,
            n_xref_per_pair=256,
        )
        sc = "sequential"
        tracker_cfg = dict(
            tracker_type="hashed_bigram",
            bigram_buckets=16381,
            bigram_alpha=2.0,
            warmup_seqs=64,
            purify_until_seqs=192,
            buf_capacity=96,
            min_buf=32,
            min_coherent=16,
            min_mi_gain=0.60,
            ood_gamma=4.0,
            ood_margin=0.50,
            spawn_dist_thresh=1.50,
            spawn_loss_thresh=1.40,
            spawn_cooldown=45,
        )
    else:
        raise ValueError(f"Unknown benchmark: {bm}")

    model_cfg = ModelConfig(
        vocab_size=int(bundle["vocab_size"]),
        seq_len=int(bundle["seq_len"]),
        n_layers=3,
        d_model=64,
        n_heads=4,
        d_ff=256,
    )
    return bundle, sc, tracker_cfg, model_cfg


# ---------------------------------------------------------------------------
# Training Loops Returning Live (model, trackers, dom_owner, train_meta)
# ---------------------------------------------------------------------------

def train_baseline_model(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    method: str,
    rcfg: Exp4RunConfig,
) -> Tuple[Any, Optional[List[Any]], Dict[int, int], Dict[str, Any]]:
    """Train 'dense', 'std_moe_lb', or 'joint_oracle' under exact equal FLOP budget."""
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
    stage_schedule = build_exp4_schedule(rcfg.scenario)

    if method in ("dense", "joint_oracle"):
        model = ModularBrainGPT(model_cfg, method="dense", n_regions=1)
        ad_flop_1 = 0.0
    elif method == "std_moe_lb":
        model = ModularBrainGPT(model_cfg, method="std_moe_lb", n_regions=4)
        ad_flop_1 = adapter_train_flops_per_seq(model_cfg, rank=model.adapter_rank)
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)
    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    B = rcfg.batch_size
    stage_budget = float(rcfg.steps_per_stage * B) * train_flop_1
    ramp_flops = float(rcfg.ramp_steps * B) * train_flop_1

    tot_tr = 0.0
    tot_ov = 0.0
    g_step = 0
    mastered: Dict[int, float] = {}

    for stage_idx, true_dom in enumerate(stage_schedule):
        st_f = 0.0
        while st_f + B * train_flop_1 <= stage_budget:
            g_step += 1
            batch, _ = sample_exp4_batch(
                rng, train_tokens, dom_indices, rcfg.scenario, method,
                stage_schedule, stage_idx, B, st_f, ramp_flops, rcfg.junk_frac,
            )
            opt.zero_grad(set_to_none=True)
            if method in ("dense", "joint_oracle"):
                r_ids = torch.zeros(B, dtype=torch.long)
                losses = model.forward_with_regions(batch, r_ids)
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                opt.step()
                f_tr = B * train_flop_1
                f_ov = 0.0
            else:
                logits = model.router(batch[:, :-1], model.tok_emb.weight)
                probs = F.softmax(logits, dim=-1)
                top_p, r_ids = probs.max(dim=-1)
                gate_w = top_p + (1.0 - top_p).detach()
                losses = model.forward_with_regions(batch, r_ids, gate_weights=gate_w)
                one_hot = F.one_hot(r_ids, num_classes=model.n_regions).float()
                lb = float(model.n_regions) * (one_hot.mean(dim=0) * probs.mean(dim=0)).sum()
                (losses.mean() + rcfg.lb_coef * lb).backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                opt.step()
                f_tr = B * (train_flop_1 + ad_flop_1)
                f_ov = B * router_flops_per_seq(model_cfg, model.n_regions)
            tot_tr += f_tr
            tot_ov += f_ov
            st_f += f_tr + f_ov

        ev = _evaluate(model, test_tokens, audit_tokens, audit_domains, unigram_nll, None, 0.0, 0.0)
        if true_dom not in mastered:
            mastered[true_dom] = ev["per_domain_loss"][true_dom]

    final_ev = ev
    cm = np.asarray(final_ev["conf_mat"], dtype=np.int64)
    dom_owner = {d: int(np.argmax(cm[d])) for d in range(4)}
    fgt = float(np.mean([final_ev["per_domain_loss"][d] - mastered[d] for d in range(3)]))
    meta = {
        "model_family": method,
        "seed": int(rcfg.seed),
        "global_steps": int(g_step),
        "wall_sec": round(time.time() - t0, 2),
        "n_regions": int(model.n_regions),
        "parent_ids": [],
        "final_nmi": float(final_ev["nmi"]),
        "final_purity": float(final_ev["purity"]),
        "final_conf_mat": final_ev["conf_mat"],
        "mean_forgetting": fgt,
        "max_frozen_drift_all": 0.0,
        "train_flops": tot_tr,
        "train_ovh_flops": tot_ov,
        "train_ovh_pct": 100.0 * tot_ov / max(1.0, tot_tr + tot_ov),
        "params": {
            "total_lm_params": int(sum(p.numel() for p in model.lm_parameters())),
            "active_lm_params_per_seq": int(sum(p.numel() for p in model.lm_parameters())),
        },
    }
    return model, None, dom_owner, meta


def train_modular_model(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    exp7_name: str,
    rcfg: Exp4RunConfig,
    skip_ood_lm: bool = False,
) -> Tuple[Any, List[Any], Dict[int, int], Dict[str, Any]]:
    """Train TransferModularBrainGPT or CompressedDeltaBrainGPT and return live state."""
    t0 = time.time()
    torch.manual_seed(rcfg.seed)
    np.random.seed(rcfg.seed)
    rng = np.random.default_rng(rcfg.seed + 77777)
    parent_rng = np.random.default_rng(rcfg.seed + 99991)

    mspec = parse_method_spec(exp7_name, sparse_select="salient_grad", lora_scaling=2.0, eh_scaling=2.0)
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
    region_train_dom_counts = np.zeros((max(rcfg.max_regions, 6), 5), dtype=np.int64)

    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    fwd_flop_1 = gpt_forward_flops_per_seq(model_cfg)
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)

    B = rcfg.batch_size
    stage_budget = float(rcfg.steps_per_stage * B) * train_flop_1
    ramp_flops = float(rcfg.ramp_steps * B) * train_flop_1
    tot_tr = 0.0
    tot_ov = 0.0
    steps_since_spawn = 0
    global_step = 0
    spawn_events = []
    frozen_refs: Dict[int, Tuple[int, float]] = {}
    max_frozen_drift_all = 0.0
    mastered: Dict[int, float] = {}

    for stage_idx, true_dom in enumerate(stage_schedule):
        st_f = 0.0
        while st_f + B * train_flop_1 <= stage_budget:
            global_step += 1
            steps_since_spawn += 1
            batch, batch_doms = sample_exp4_batch(
                rng, train_tokens, dom_indices, rcfg.scenario, "auction_full_eh_ln",
                stage_schedule, stage_idx, B, st_f, ramp_flops, rcfg.junk_frac,
            )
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
            if (
                steps_since_spawn >= rcfg.spawn_cooldown
                and n_reg < rcfg.max_regions
                and n_new_ood > 0
                and float(ood_mask.float().mean().item()) >= rcfg.min_spawn_ood_frac
                and ood_buf.size >= rcfg.min_buf
            ):
                is_coh, coh_seqs, _ = _check_coherence_ext(
                    ood_buf, min_buf=rcfg.min_buf, min_coherent=rcfg.min_coherent,
                    min_mi_gain=rcfg.min_mi_gain, alpha=rcfg.bigram_alpha, use_exact=False,
                )
                f_ov += float(ood_buf.size * 12 * model_cfg.seq_len)
                if is_coh and coh_seqs is not None and coh_seqs.shape[0] > 0:
                    pb = coh_seqs[:32]
                    pb_bids, _, _ = _score_bids(model, trackers, pb[:, :-1], unigram_nll, rcfg.ood_gamma, rcfg.ood_margin)
                    with torch.no_grad():
                        pl = float(model.forward_with_regions(pb, pb_bids.argmax(dim=-1)).mean().item())
                    f_ov += pb.shape[0] * (fwd_flop_1 + n_reg * bid_fwd_1)
                    if pl > rcfg.spawn_loss_thresh:
                        should_spawn = True

            if should_spawn:
                assert coh_seqs is not None
                pb = coh_seqs[:32]
                for old_e in range(n_reg):
                    if old_e not in frozen_refs:
                        dom_e = int(np.argmax(region_train_dom_counts[old_e, :4]))
                        frozen_refs[old_e] = (dom_e, _eval_single_region_domain(model, old_e, test_tokens[dom_e, :64]))

                cand_losses, cand_bids = model.candidate_parent_scores(
                    pb, trackers, unigram_nll, rcfg.ood_gamma, rcfg.ood_margin
                )
                if mspec.parent_mode == "best_loss" and n_reg > 1:
                    f_ov += float((n_reg - 1) * pb.shape[0]) * fwd_flop_1

                if mspec.parent_mode == "cold":
                    chosen_parent = -1
                elif mspec.parent_mode == "r0":
                    chosen_parent = 0
                elif mspec.parent_mode == "random":
                    chosen_parent = int(parent_rng.integers(0, n_reg))
                elif mspec.parent_mode == "best_bid":
                    chosen_parent = int(np.argmax(cand_bids))
                else:
                    chosen_parent = int(np.argmin(cand_losses))

                for old_e in range(n_reg):
                    region_frozen[old_e] = True
                    trackers[old_e].frozen = True
                    for p in model.bidders[old_e].parameters():
                        p.requires_grad = False

                if mspec.family == "transfer":
                    new_idx = model.spawn_with_parent(parent_idx=chosen_parent, init_mode=mspec.init_mode, freeze_existing=True)
                else:
                    new_idx, dmeta = model.spawn_delta_region(parent_idx=chosen_parent, coh_seqs=coh_seqs, freeze_existing=True)
                    f_ov += float(dmeta["select_flops"])

                region_frozen.append(False)
                bid_opts.append(torch.optim.AdamW(model.bidders[new_idx].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4))
                replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))
                new_tr = _make_tracker(rcfg, model_cfg.vocab_size)
                new_tr.seed_clean(coh_seqs[:, :-1])
                trackers.append(new_tr)
                lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

                spawn_events.append({
                    "stage_idx": stage_idx, "true_dom": int(true_dom), "global_step": int(global_step),
                    "new_region": int(new_idx), "parent_idx": int(chosen_parent),
                })
                steps_since_spawn = 0
                ood_buf.clear()
                n_reg = model.n_regions
                r_ids = r_ids.clone()
                r_ids[(dists > ood_threshs).all(dim=-1)] = new_idx

            if mspec.family == "delta":
                for e in range(n_reg):
                    if torch.any(r_ids == e):
                        f_ov += model.delta_extra_flops_per_batch(e)

            lm_opt.zero_grad(set_to_none=True)
            if skip_ood_lm and (not should_spawn) and steps_since_spawn >= rcfg.ood_settle_steps and n_reg < rcfg.max_regions and torch.all(ood_mask):
                losses = torch.zeros(B, dtype=torch.float32)
            elif skip_ood_lm and (not should_spawn) and steps_since_spawn >= rcfg.ood_settle_steps and n_reg < rcfg.max_regions and torch.any(ood_mask):
                in_m = ~ood_mask
                losses = model.forward_with_regions(batch[in_m], r_ids[in_m])
            else:
                losses = model.forward_with_regions(batch, r_ids)
            if losses.requires_grad:
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                lm_opt.step()

            f_tr = B * train_flop_1
            if losses.shape[0] == B:
                targets = np.clip(-losses.detach().cpu().numpy(), -10.0, 0.0).astype(np.float32)
            else:
                targets = None
            winners_np = r_ids.cpu().numpy()
            for e in range(n_reg):
                if region_frozen[e]:
                    continue
                idx_e = np.where((winners_np == e) & ((~ood_mask).cpu().numpy() if targets is None else np.ones(B, dtype=bool)))[0]
                if len(idx_e) > 0 and targets is not None:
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

            tot_tr += f_tr
            tot_ov += f_ov
            st_f += f_tr + f_ov
            for d_b, r_b in zip(batch_doms, winners_np):
                ri, di = int(r_b), int(d_b)
                if ri < region_train_dom_counts.shape[0]:
                    region_train_dom_counts[ri, di] += 1

        # Verify 0.00e+00 drift on every frozen region
        for fe, (dom_e, ref_l) in frozen_refs.items():
            cur_l = _eval_single_region_domain(model, fe, test_tokens[dom_e, :64])
            max_frozen_drift_all = max(max_frozen_drift_all, abs(cur_l - ref_l))

        ev = _evaluate(model, test_tokens, audit_tokens, audit_domains, unigram_nll, trackers, rcfg.ood_gamma, rcfg.ood_margin)
        if true_dom not in mastered:
            mastered[true_dom] = ev["per_domain_loss"][true_dom]

    # Exact zero-drift assertion!
    assert max_frozen_drift_all == 0.0, f"Frozen region drifted! max_drift={max_frozen_drift_all}"

    final_ev = ev
    cm = np.asarray(final_ev["conf_mat"], dtype=np.int64)
    dom_owner = {d: int(np.argmax(cm[d])) for d in range(4)}
    fgt = float(np.mean([final_ev["per_domain_loss"][d] - mastered[d] for d in range(3)]))

    meta = {
        "model_family": exp7_name,
        "seed": int(rcfg.seed),
        "global_steps": int(global_step),
        "wall_sec": round(time.time() - t0, 2),
        "n_regions": int(model.n_regions),
        "parent_ids": [int(p) for p in model.parent_ids],
        "spawn_events": spawn_events,
        "final_nmi": float(final_ev["nmi"]),
        "final_purity": float(final_ev["purity"]),
        "final_conf_mat": final_ev["conf_mat"],
        "mean_forgetting": fgt,
        "max_frozen_drift_all": float(max_frozen_drift_all),
        "train_flops": tot_tr,
        "train_ovh_flops": tot_ov,
        "train_ovh_pct": 100.0 * tot_ov / max(1.0, tot_tr + tot_ov),
        "params": model.count_params(),
    }
    return model, trackers, dom_owner, meta


# ---------------------------------------------------------------------------
# Policy Grid Definition
# ---------------------------------------------------------------------------

def build_modular_policies(mode: str = "full") -> List[Tuple[str, Dict[str, Any], bool]]:
    """Return list of (policy_name, policy_cfg, store_boundary_curve)."""
    pols: List[Tuple[str, Dict[str, Any], bool]] = [
        ("seq_top1", {"kind": "seq_top1", "kv_mode": "shared"}, True),
        ("seq_top2_gap_m0.6_prob", {"kind": "seq_top2_gap", "tau": 0.5, "adaptive_margin": 0.6, "mix_mode": "prob"}, False),
        ("seq_top2_gap_m2.5_prob", {"kind": "seq_top2_gap", "tau": 0.5, "adaptive_margin": 2.5, "mix_mode": "prob"}, False),
        ("seq_top2_always_prob", {"kind": "seq_top2_gap", "tau": 0.5, "adaptive_margin": None, "mix_mode": "prob"}, False),
        ("seq_top2_always_layer", {"kind": "seq_top2_gap", "tau": 0.5, "adaptive_margin": None, "mix_mode": "layerwise"}, False),
        # Main Shared-KV vs Isolated-KV vs Reset-KV vs Oracle (with boundary curve!)
        ("span_shared_W8_h0.0", {"kind": "span_bigram", "kv_mode": "shared", "window": 8, "hysteresis": 0.0}, True),
        ("span_shared_W8_h0.5", {"kind": "span_bigram", "kv_mode": "shared", "window": 8, "hysteresis": 0.5}, True),
        ("span_shared_W8_h1.0", {"kind": "span_bigram", "kv_mode": "shared", "window": 8, "hysteresis": 1.0}, False),
        ("span_shared_W16_h0.0", {"kind": "span_bigram", "kv_mode": "shared", "window": 16, "hysteresis": 0.0}, False),
        ("span_shared_W16_h0.5", {"kind": "span_bigram", "kv_mode": "shared", "window": 16, "hysteresis": 0.5}, True),
        ("span_shared_W16_h1.0", {"kind": "span_bigram", "kv_mode": "shared", "window": 16, "hysteresis": 1.0}, False),
        ("span_shared_W16_h1.5", {"kind": "span_bigram", "kv_mode": "shared", "window": 16, "hysteresis": 1.5}, False),
        ("span_shared_W32_h0.5", {"kind": "span_bigram", "kv_mode": "shared", "window": 32, "hysteresis": 0.5}, False),
        # Critical KV ablations on identical routing!
        ("span_isolated_W8_h0.5", {"kind": "span_bigram", "kv_mode": "isolated", "window": 8, "hysteresis": 0.5}, True),
        ("span_reset_W8_h0.5", {"kind": "span_bigram", "kv_mode": "reset", "window": 8, "hysteresis": 0.5}, True),
        ("span_isolated_W16_h0.5", {"kind": "span_bigram", "kv_mode": "isolated", "window": 16, "hysteresis": 0.5}, False),
        ("span_reset_W16_h0.5", {"kind": "span_bigram", "kv_mode": "reset", "window": 16, "hysteresis": 0.5}, False),
        # Chunked causal stride ablation (stride=W) & z-score / bidder comparison
        ("span_chunk_W8_s8_h0.5", {"kind": "span_bigram", "kv_mode": "shared", "window": 8, "stride": 8, "hysteresis": 0.5}, False),
        ("span_chunk_W16_s16_h0.5", {"kind": "span_bigram", "kv_mode": "shared", "window": 16, "stride": 16, "hysteresis": 0.5}, False),
        ("span_zscore_W8_h0.5", {"kind": "span_bigram", "kv_mode": "shared", "window": 8, "hysteresis": 0.5, "score_mode": "zscore"}, False),
        ("span_bidder_W16_s8_h0.5", {"kind": "span_bidder", "kv_mode": "shared", "window": 16, "stride": 8, "hysteresis": 0.5}, False),
        # Causal Huberized CUSUM change-point routers (optimal pure stability + fast handoff!)
        ("cusum_shared_k0.5_T6", {"kind": "span_cusum", "kv_mode": "shared", "kappa": 0.5, "threshold": 6.0, "adv_clip": 4.0}, True),
        ("cusum_shared_k0.5_T8", {"kind": "span_cusum", "kv_mode": "shared", "kappa": 0.5, "threshold": 8.0, "adv_clip": 4.0}, True),
        ("cusum_shared_k0.5_T12", {"kind": "span_cusum", "kv_mode": "shared", "kappa": 0.5, "threshold": 12.0, "adv_clip": 4.0}, False),
        ("cusum_shared_k1.0_T8", {"kind": "span_cusum", "kv_mode": "shared", "kappa": 1.0, "threshold": 8.0, "adv_clip": 4.0}, False),
        ("cusum_shared_k1.0_T12", {"kind": "span_cusum", "kv_mode": "shared", "kappa": 1.0, "threshold": 12.0, "adv_clip": 4.0}, False),
        ("cusum_shared_k1.0_T16", {"kind": "span_cusum", "kv_mode": "shared", "kappa": 1.0, "threshold": 16.0, "adv_clip": 4.0}, False),
        ("cusum_isolated_k0.5_T8", {"kind": "span_cusum", "kv_mode": "isolated", "kappa": 0.5, "threshold": 8.0, "adv_clip": 4.0}, True),
        ("cusum_reset_k0.5_T8", {"kind": "span_cusum", "kv_mode": "reset", "kappa": 0.5, "threshold": 8.0, "adv_clip": 4.0}, True),
        ("cusum_isolated_k1.0_T12", {"kind": "span_cusum", "kv_mode": "isolated", "kappa": 1.0, "threshold": 12.0, "adv_clip": 4.0}, False),
        ("cusum_reset_k1.0_T12", {"kind": "span_cusum", "kv_mode": "reset", "kappa": 1.0, "threshold": 12.0, "adv_clip": 4.0}, False),
        # Oracle span boundaries (shared vs isolated vs reset!)
        ("oracle_shared_kv", {"kind": "span_oracle", "kv_mode": "shared"}, True),
        ("oracle_isolated_kv", {"kind": "span_oracle", "kv_mode": "isolated"}, True),
        ("oracle_reset_kv", {"kind": "span_oracle", "kv_mode": "reset"}, True),
    ]
    if mode == "compact":
        keep = {
            "seq_top1", "seq_top2_gap_m2.5_prob", "seq_top2_always_prob",
            "span_shared_W8_h0.5",
            "cusum_shared_k0.5_T8", "cusum_isolated_k0.5_T8", "cusum_reset_k0.5_T8",
            "cusum_shared_k1.0_T12", "cusum_reset_k1.0_T12",
            "oracle_shared_kv", "oracle_isolated_kv", "oracle_reset_kv",
        }
        return [p for p in pols if p[0] in keep]
    if mode == "main3seed":
        keep = {
            "seq_top1", "seq_top2_gap_m2.5_prob", "seq_top2_always_prob",
            "span_shared_W8_h0.5", "span_shared_W16_h0.5", "span_shared_W32_h0.5",
            "span_shared_W8_h1.0", "span_shared_W16_h1.0",
            "cusum_shared_k0.5_T6", "cusum_shared_k0.5_T8", "cusum_shared_k0.5_T12",
            "cusum_shared_k1.0_T8", "cusum_shared_k1.0_T12", "cusum_shared_k1.0_T16",
            "cusum_isolated_k0.5_T8", "cusum_reset_k0.5_T8",
            "cusum_isolated_k1.0_T12", "cusum_reset_k1.0_T12",
            "oracle_shared_kv", "oracle_isolated_kv", "oracle_reset_kv",
        }
        return [p for p in pols if p[0] in keep]
    return pols


def _fmt_policy_line(pr: Dict[str, Any]) -> str:
    pu = pr["pure"]
    c2 = pr["concat2"]
    i4 = pr["inter4_quad"]
    xr = pr.get("cross_ref")
    sh = pr.get("shared_ctx")
    xr_s = f" | xref_ref={xr['ref_loss']:.2f}({xr['ref_top1_acc']*100:4.1f}%)" if xr else ""
    sh_s = f" | sh_ref={sh['ref_loss']:.2f}" if (sh and "ref_loss" in sh) else ""
    fp4 = pu.get("false_switch_post_t4", pu["false_switch_rate"])
    return (
        f"    {pr['policy']:<25} | pure={pu['mean_loss']:.3f} (fsw={pu['false_switch_rate']*100:4.1f}%/p4={fp4*100:4.1f}%) "
        f"| c2={c2['mean_loss']:.3f} (lag={str(round(c2['switch_lag_mean'],1)) if c2.get('switch_lag_mean') is not None else '-':>4}) "
        f"| i4q={i4['mean_loss']:.3f} | fl={c2['total_flop_ratio']:.3f}x{sh_s}{xr_s}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 8A Runner")
    ap.add_argument(
        "--benchmarks", type=str, nargs="+", default=["real_v2048", "overlap_hard", "cross_ref"],
        choices=["real_v2048", "overlap_hard", "cross_ref"],
    )
    ap.add_argument(
        "--models", type=str, nargs="+",
        default=["dense", "std_moe_lb", "joint_oracle", "full_warm", "full_cold", "delta_eh_shU32_hb_r8"],
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps-per-stage", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-lm", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-dir", type=str, default=str(results_dir('exp8a_span_kv_handoff')))
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--verify", action="store_true", help="Run hard causality/streaming-KV/isolation assertions")
    ap.add_argument("--policy-mode", type=str, default="main3seed", choices=["full", "main3seed", "compact"])
    ap.add_argument("--compact-secondary", action="store_true", help="Use compact policy set on cold/delta")
    ap.add_argument("--n-per-pair", type=int, default=128)
    ap.add_argument("--n-inter4", type=int, default=384)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.tag}.json"

    if json_path.exists():
        data = json.loads(json_path.read_text())
        print(f"Resuming checkpoint: {json_path}", flush=True)
    else:
        data = {"args": vars(args), "benchmarks": {}}

    for bm in args.benchmarks:
        bundle, sc, tracker_cfg, model_cfg = load_benchmark(bm, out_dir)
        mixed_suite = build_mixed_eval_suite(
            bundle["test_tokens"],
            bundle["unigram_nll"],
            n_per_pair=args.n_per_pair,
            n_inter4=args.n_inter4,
            seed=20260,
        )
        cross_ref_sets = bundle.get("cross_ref_sets", None)

        prev_bm = data["benchmarks"].get(bm, {})
        runs: List[Dict[str, Any]] = list(prev_bm.get("runs", []))
        done_keys = {(r["model"], int(r["seed"])) for r in runs}

        print(
            f"\n=== Benchmark: {bm} (sc={sc}, V={model_cfg.vocab_size}, T={model_cfg.seq_len}, "
            f"shared_ctx={mixed_suite['shared_ctx']['seqs'].shape[0] if mixed_suite['shared_ctx'] else 0}, "
            f"cross_ref={len(cross_ref_sets) if cross_ref_sets else 0} pairs) ===",
            flush=True,
        )

        for seed in args.seeds:
            for mname in args.models:
                if (mname, int(seed)) in done_keys:
                    print(f"  seed={seed} model={mname:<22} | SKIP (checkpointed)", flush=True)
                    continue

                rcfg = Exp4RunConfig(
                    scenario=sc,
                    method="auction_full_eh_ln",
                    seed=seed,
                    batch_size=args.batch_size,
                    steps_per_stage=args.steps_per_stage,
                    lr_lm=args.lr_lm,
                    **tracker_cfg,
                )

                is_baseline = mname in ("dense", "std_moe_lb", "joint_oracle")
                if is_baseline:
                    model, trackers, dom_owner, meta = train_baseline_model(bundle, model_cfg, mname, rcfg)
                    pol_list = [(mname, {"kind": "dense" if mname != "std_moe_lb" else "std_moe_lb"}, True)]
                    verify_res = None
                else:
                    model, trackers, dom_owner, meta = train_modular_model(bundle, model_cfg, mname, rcfg)
                    pmode = "compact" if (args.compact_secondary and mname != "full_warm") else args.policy_mode
                    pol_list = build_modular_policies(pmode)
                    verify_res = None
                    if args.verify:
                        verify_res = verify_span_handoff_invariants(
                            model, trackers, mixed_suite["inter4_quad"]["seqs"], window=8, hysteresis=0.5
                        )
                        print(
                            f"    [VERIFY PASS] single={verify_res['max_single_region_diff']:.1e} "
                            f"stream={verify_res['max_streaming_kv_diff']:.1e} "
                            f"causal_r={verify_res['max_causal_router_diff']:.1e} "
                            f"causal_lg={verify_res['max_causal_logit_diff']:.1e} "
                            f"sh_eff={verify_res['shared_kv_prefix_effect']:.3f} "
                            f"iso_leak={verify_res['isolated_kv_prefix_leak']:.1e} "
                            f"rst_leak={verify_res['reset_kv_prefix_leak']:.1e}",
                            flush=True,
                        )

                print(
                    f"  seed={seed} model={mname:<22} | reg={meta['n_regions']} parents={meta['parent_ids']} "
                    f"NMI={meta['final_nmi']:.3f} pur={meta['final_purity']*100:.1f}% "
                    f"fgt={meta['mean_forgetting']:+.4f} drift={meta['max_frozen_drift_all']:.1e} "
                    f"({meta['wall_sec']:.1f}s)",
                    flush=True,
                )

                pol_results = []
                for pname, pcfg, want_curve in pol_list:
                    pr = evaluate_routing_policy(
                        model=model,
                        policy_name=pname,
                        policy_cfg=pcfg,
                        test_tokens=bundle["test_tokens"],
                        mixed_suite=mixed_suite,
                        unigram_nll=bundle["unigram_nll"],
                        trackers=trackers,
                        dom_owner=dom_owner,
                        ood_gamma=rcfg.ood_gamma,
                        ood_margin=rcfg.ood_margin,
                        cross_ref_sets=cross_ref_sets,
                        batch_size=64,
                        store_boundary_curve=want_curve,
                    )
                    pol_results.append(pr)
                    print(_fmt_policy_line(pr), flush=True)

                runs.append({
                    "benchmark": bm,
                    "model": mname,
                    "seed": int(seed),
                    "dom_owner": {str(k): int(v) for k, v in dom_owner.items()},
                    "train_meta": meta,
                    "verify": verify_res,
                    "policies": pol_results,
                })
                done_keys.add((mname, int(seed)))

                bm_entry = {
                    "domain_names": list(bundle["domain_names"]),
                    "model_cfg": {
                        "vocab_size": model_cfg.vocab_size,
                        "seq_len": model_cfg.seq_len,
                        "n_layers": model_cfg.n_layers,
                        "d_model": model_cfg.d_model,
                        "n_heads": model_cfg.n_heads,
                        "d_ff": model_cfg.d_ff,
                    },
                    "xref_chance_nll": float(bundle["xref_chance_nll"]) if "xref_chance_nll" in bundle else None,
                    "xref_chance_acc": float(bundle["xref_chance_acc"]) if "xref_chance_acc" in bundle else None,
                    "runs": runs,
                }
                data["benchmarks"][bm] = bm_entry
                json_path.write_text(json.dumps(data, indent=2))

    print(f"\nSaved Experiment 8A results to: {json_path}", flush=True)


if __name__ == "__main__":
    main()
