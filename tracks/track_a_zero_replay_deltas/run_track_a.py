"""
Unified Track A Experiment Runner (Goals 1-4):
  - Zero-replay, task-free shared-subspace parent-delta continual LMs using
    CompactCMMTracker (uint8 uni + nibble-packed uint4 2-row Count-Mean-Min sketch,
    18.5 KB @ V=2048, 20.5 KB @ V=4096) and zero bidder / zero replay buffers.
  - Generalized N-domain continual-learning baselines at strict equal FLOPs:
      dense, joint_oracle, std_moe_lb, dense_ewc (online true-Fisher, oracle bounds),
      dense_lwf (teacher KL, oracle bounds), dense_er_Xpct, dense_er_bytematched.
  - Honest end-to-end byte accounting (base + deltas + shared basis + int32 indices +
    frozen/live trackers + global transient OOD buffer + EWC/LwF auxiliary state +
    uint16 raw replay tokens), active inference FLOPs, total train FLOPs, forgetting,
    final mean loss, worst-domain loss, NMI, purity, and zero-drift verification across
    ALL frozen regions.
  - Loads locked detector/spawning/routing thresholds from --locked-cfg JSON.
"""

import argparse
import copy
import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from core.paths import results_dir
from tracks.track_a_zero_replay_deltas.cl_baselines_n import (
    ReservoirBufferN,
    _compute_ewc_penalty,
    _estimate_diagonal_fisher,
    _forward_logits_dense,
    _lwf_kl_loss,
    _snapshot_dense_teacher,
    ewc_penalty_flops,
    lwf_kl_flops_per_seq,
)
from tracks.track_a_zero_replay_deltas.compact_routing import (
    CompactCMMTracker,
    CompactOODBuffer,
    cmm_score_flops_per_seq,
    cmm_update_flops_per_seq,
    compute_end_to_end_bytes,
    route_compact_batch,
)
from core.flops import ModelConfig, gpt_forward_flops_per_seq, gpt_train_flops_per_seq
from core.modular_brain import ModularBrainGPT, adapter_train_flops_per_seq, compute_nmi_and_purity, router_flops_per_seq
from tracks.track_a_zero_replay_deltas.real_12dom import load_or_build_12dom_dataset
from experiments.exp4_real_text_emb_ln.real_data import load_or_build_real_dataset
from tracks.track_a_zero_replay_deltas.zero_replay_brain import V2DeltaSpec, ZeroReplayDeltaBrainGPT, ZeroReplayTransferBrainGPT


SCHEDULES = {
    "dev_4dom": [0, 1, 2, 3],
    "heldout_8dom": [0, 7, 4, 2, 9, 5, 8, 11],
    "cluster_12dom": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "interleaved_12dom": [0, 7, 4, 2, 9, 5, 1, 11, 6, 3, 8, 10],
    "heldout_perm2_12dom": [9, 2, 11, 4, 0, 8, 5, 1, 10, 6, 3, 7],
    "interleaved_12dom_2pass": [0, 7, 4, 2, 9, 5, 1, 11, 6, 3, 8, 10, 0, 7, 4, 2, 9, 5, 1, 11, 6, 3, 8, 10],
}


def make_zr_spec(name: str):
    if name == "zr_full_cold":
        return ("transfer", "full_cold", "cold", None)
    if name == "zr_full_warm":
        return ("transfer", "full_parent", "best_loss", None)
    if name == "zr_delta_shU32_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="lowrank", head_mode="lowrank", r_eh=32, tie_eh_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "zr_delta_shU16_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="lowrank", head_mode="lowrank", r_eh=16, tie_eh_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "zr_delta_shU16_r4":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="lowrank", head_mode="lowrank", r_eh=16, tie_eh_u=True, r_ff=4, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "zr_delta_shU8_r4":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="lowrank", head_mode="lowrank", r_eh=8, tie_eh_u=True, r_ff=4, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "zr_delta_shU24_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="lowrank", head_mode="lowrank", r_eh=24, tie_eh_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "zr_delta_globU32_svd_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u", head_mode="shared_u", r_shared=32, shared_u_init="svd_r0", tie_shared_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "zr_delta_globU32_lc1_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u", head_mode="shared_u", r_shared=32, shared_u_init="learn_c1_freeze", tie_shared_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "zr_delta_globU64_svd_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u", head_mode="shared_u", r_shared=64, shared_u_init="svd_r0", tie_shared_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "zr_delta_globU64_lc1_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u", head_mode="shared_u", r_shared=64, shared_u_init="learn_c1_freeze", tie_shared_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "zr_delta_globU32_lc1_K64_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u_sparse", head_mode="shared_u_sparse", r_shared=32, shared_u_init="learn_c1_freeze", tie_shared_u=True, k_emb=64, k_head=64, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0, sparse_select="salient_grad"))
    if name == "zr_delta_globU32_lc1_K128_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u_sparse", head_mode="shared_u_sparse", r_shared=32, shared_u_init="learn_c1_freeze", tie_shared_u=True, k_emb=128, k_head=128, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0, sparse_select="salient_grad"))
    raise ValueError(f"Unknown zero-replay method: {name}")


def sample_n_batch(
    rng: np.random.Generator,
    train_tokens: torch.Tensor,
    dom_indices: List[np.ndarray],
    n_domains: int,
    dom_list: List[int],
    cur_dom: int,
    is_joint: bool,
    batch_size: int,
) -> Tuple[torch.Tensor, np.ndarray]:
    if is_joint:
        doms = np.asarray(dom_list, dtype=np.int64)[rng.integers(0, len(dom_list), size=batch_size)]
    else:
        doms = np.full(batch_size, cur_dom, dtype=np.int64)
    seqs = [train_tokens[dom_indices[int(d)][rng.integers(0, len(dom_indices[int(d)]))]] for d in doms]
    return torch.stack(seqs, dim=0), doms


@torch.no_grad()
def _eval_single(model: Any, region_idx: int, seqs: torch.Tensor, bs: int = 64) -> float:
    model.eval()
    tot = 0.0
    for s in range(0, seqs.shape[0], bs):
        tot += float(model._forward_single_region(seqs[s : s + bs], region_idx).sum().item())
    model.train()
    return tot / float(seqs.shape[0])


@torch.no_grad()
def _eval_n(
    model: Any,
    method: str,
    trackers: Optional[List[CompactCMMTracker]],
    test_tokens: torch.Tensor,
    audit_tokens: torch.Tensor,
    audit_domains: torch.Tensor,
    dom_list: List[int],
    n_total_doms: int,
    locked: Dict[str, Any],
    bs: int = 64,
) -> Dict[str, Any]:
    model.eval()
    n_reg = model.n_regions
    k_dom = len(dom_list)
    per_dom = []
    conf = np.zeros((k_dom, n_reg), dtype=np.int64)
    extra_fwd_seqs = 0.0
    tot_seqs = 0

    def route_b(b: torch.Tensor) -> torch.Tensor:
        nonlocal extra_fwd_seqs, tot_seqs
        tot_seqs += int(b.shape[0])
        if method.startswith("zr_"):
            assert trackers is not None
            r_ids, _, _, _, ef, _ = route_compact_batch(
                model, trackers, b, [True] * n_reg,
                routing_mode=locked["routing_mode"],
                ood_dist_thresh=locked["ood_dist_thresh"],
                amb_gap=locked["amb_gap"],
                child_margin_nll=locked["child_margin_nll"],
                child_margin_loss=locked["child_margin_loss"],
                immature_seqs=0,
                steps_since_spawn=999,
            )
            extra_fwd_seqs += ef
            return r_ids
        if method == "std_moe_lb":
            return model.router(b[:, :-1], model.tok_emb.weight).argmax(dim=-1)
        return torch.zeros(b.shape[0], dtype=torch.long)

    for di, d in enumerate(dom_list):
        seqs = test_tokens[d]
        tot = 0.0
        for s in range(0, seqs.shape[0], bs):
            b = seqs[s : s + bs]
            r_ids = route_b(b)
            tot += float(model.forward_with_regions(b, r_ids).sum().item())
            for r in r_ids.cpu().numpy():
                conf[di, int(r)] += 1
        per_dom.append(tot / float(seqs.shape[0]))

    junk = audit_tokens[audit_domains == n_total_doms]
    jr = np.zeros(n_reg, dtype=np.int64)
    if junk.shape[0] > 0:
        for s in range(0, junk.shape[0], bs):
            b = junk[s : s + bs]
            r_ids = route_b(b)
            for r in r_ids.cpu().numpy():
                jr[int(r)] += 1

    nmi, pur, act = compute_nmi_and_purity(conf)
    model.train()
    return {
        "per_domain_loss": per_dom,
        "mean_loss": float(np.mean(per_dom)),
        "max_loss": float(np.max(per_dom)),
        "conf_mat": conf.tolist(),
        "junk_routes": jr.tolist(),
        "nmi": nmi,
        "purity": pur,
        "active_regions": act,
        "eval_avg_extra_fwd_per_seq": extra_fwd_seqs / max(1, tot_seqs),
    }


def _infer_er_capacity(method: str, total_stream_seqs: int, seq_len: int, er_bytes_target: int) -> Tuple[int, float]:
    if method == "dense_er_bytematched":
        assert er_bytes_target > 0, "Need --er-bytes-target > 0 for dense_er_bytematched"
        bytes_per_seq = (seq_len + 1) * 2
        cap = max(1, int(er_bytes_target // bytes_per_seq))
        return cap, float(cap) / float(max(1, total_stream_seqs))
    frac_map = {
        "dense_er_1pct": 0.01,
        "dense_er_2pct": 0.02,
        "dense_er_5pct": 0.05,
        "dense_er_10pct": 0.10,
        "dense_er_20pct": 0.20,
        "dense_er_50pct": 0.50,
    }
    frac = frac_map[method]
    return max(1, int(round(frac * total_stream_seqs))), frac


def run_one_method(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    schedule_name: str,
    method: str,
    seed: int,
    steps_per_stage: int,
    batch_size: int,
    lr_lm: float,
    locked: Dict[str, Any],
    er_bytes_target: int = 0,
    ewc_lambda: float = 100.0,
    lwf_alpha: float = 1.0,
    n_fisher_seqs: int = 256,
    max_regions_override: int = 0,
    check_frozen: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 77777)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    audit_tokens = bundle["audit_tokens"]
    audit_domains = bundle["audit_domains"]
    n_total_doms = int(bundle.get("n_domains", test_tokens.shape[0]))
    dom_indices = [np.where(train_domains == d)[0] for d in range(n_total_doms + 1)]

    stage_schedule = SCHEDULES[schedule_name]
    unique_doms = list(dict.fromkeys(stage_schedule))
    n_stages = len(stage_schedule)
    max_regions = max_regions_override if max_regions_override > 0 else (len(unique_doms) + 4)

    is_zr = method.startswith("zr_")
    is_ewc = method == "dense_ewc"
    is_lwf = method == "dense_lwf"
    is_er = method.startswith("dense_er_")
    is_moe = method == "std_moe_lb"
    is_joint = method == "joint_oracle"

    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    fwd_flop_1 = gpt_forward_flops_per_seq(model_cfg)
    kl_flop_1 = lwf_kl_flops_per_seq(model_cfg)
    B = batch_size
    stage_budget = float(steps_per_stage * B) * train_flop_1
    total_stream_seqs = n_stages * steps_per_stage * B

    adapter_flop_1 = 0.0
    trackers: Optional[List[CompactCMMTracker]] = None
    ood_buf: Optional[CompactOODBuffer] = None
    region_frozen: List[bool] = [False]
    fam = "baseline"
    parent_mode = "none"

    if is_zr:
        fam, init_mode, parent_mode, dspec = make_zr_spec(method)
        if fam == "transfer":
            model: Any = ZeroReplayTransferBrainGPT(model_cfg, use_bidder=False)
        else:
            model = ZeroReplayDeltaBrainGPT(model_cfg, delta_spec=dspec, use_bidder=False)
        trackers = [CompactCMMTracker(
            model_cfg.vocab_size,
            n_rows=locked["cms_rows"], width=locked["cms_width"], bits=locked["cms_bits"],
            alpha=locked["bigram_alpha"], purify_margin=locked["purify_margin"],
            max_fit_seqs=locked["max_fit_seqs"],
        )]
        ood_buf = CompactOODBuffer(model_cfg.vocab_size, model_cfg.seq_len, capacity=locked["buf_capacity"])
    elif is_moe:
        model = ModularBrainGPT(model_cfg, method="std_moe_lb", n_regions=len(unique_doms))
        adapter_flop_1 = adapter_train_flops_per_seq(model_cfg, rank=model.adapter_rank)
    else:
        model = ModularBrainGPT(model_cfg, method="dense", n_regions=1)

    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=lr_lm, weight_decay=0.01)
    params = model.lm_parameters()
    n_base_params = sum(p.numel() for p in params)

    # Baseline CL state
    ewc_anchors = []
    recent_seqs: Deque[torch.Tensor] = deque(maxlen=max(n_fisher_seqs, B))
    max_ewc_extra_floats = 0
    teacher = None
    lwf_snapshots = 0
    er_buf = None
    er_frac_eff = 0.0
    if is_er:
        er_cap, er_frac_eff = _infer_er_capacity(method, total_stream_seqs, model_cfg.seq_len, er_bytes_target)
        er_buf = ReservoirBufferN(er_cap, model_cfg.seq_len + 1, n_total_doms + 1)

    # FLOP tracking
    f_train = 0.0
    f_ovh = 0.0
    f_parent_sel = 0.0
    f_tok_sel = 0.0
    f_delta_merge = 0.0
    f_top2 = 0.0
    top2_seqs_tot = 0
    frozen_prot_tot = 0

    reg_dom_cnt = np.zeros((max(max_regions, 16), n_total_doms + 1), dtype=np.int64)
    frozen_refs: Dict[int, Tuple[int, float]] = {}
    max_drift = 0.0
    spawn_events = []
    steps_since_spawn = 0
    global_step = 0
    stage_evals = []
    mastered_loss: Dict[int, float] = {}
    revisit_reuse_fracs = []

    for stage_idx, cur_dom in enumerate(stage_schedule):
        stage_f = 0.0
        stage_route_dom = np.zeros(max(max_regions, 16), dtype=np.int64)
        reserve_end_fisher = float(n_fisher_seqs) * train_flop_1 if (is_ewc and stage_idx < n_stages - 1) else 0.0

        while True:
            step_tr = B * (train_flop_1 + adapter_flop_1)
            step_ov_est = 0.0
            if is_ewc and ewc_anchors:
                step_ov_est += ewc_penalty_flops(n_base_params, len(ewc_anchors))
            if is_lwf and teacher is not None:
                step_ov_est += B * (fwd_flop_1 + kl_flop_1)
            if is_moe:
                step_ov_est += B * router_flops_per_seq(model_cfg, model.n_regions)
            if stage_f + step_tr + step_ov_est + reserve_end_fisher > stage_budget:
                break

            global_step += 1
            steps_since_spawn += 1

            if is_er:
                assert er_buf is not None
                b_rep = int(round(B * 0.50)) if er_buf.size >= max(64, B) else 0
                b_new = B - b_rep
                nb, nd = sample_n_batch(rng, train_tokens, dom_indices, n_total_doms, unique_doms, cur_dom, False, b_new)
                if b_rep > 0:
                    rb, rd = er_buf.sample(b_rep, rng)
                    batch = torch.cat([nb, rb], dim=0)
                    batch_doms = np.concatenate([nd, rd], axis=0)
                else:
                    batch, batch_doms = nb, nd
                er_buf.add_batch(nb, nd, rng)
            else:
                batch, batch_doms = sample_n_batch(rng, train_tokens, dom_indices, n_total_doms, unique_doms, cur_dom, is_joint, B)

            f_ov_step = 0.0
            if is_zr:
                assert trackers is not None and ood_buf is not None
                x_in = batch[:, :-1]
                n_reg = model.n_regions
                f_ov_step += B * cmm_score_flops_per_seq(model_cfg, n_reg, locked["cms_rows"])
                r_ids, ood_mask, _, _, ef_seqs, rstats = route_compact_batch(
                    model, trackers, batch, region_frozen,
                    routing_mode=locked["routing_mode"],
                    ood_dist_thresh=locked["ood_dist_thresh"],
                    amb_gap=locked["amb_gap"],
                    child_margin_nll=locked["child_margin_nll"],
                    child_margin_loss=locked["child_margin_loss"],
                    immature_seqs=locked["immature_seqs"],
                    steps_since_spawn=steps_since_spawn,
                    spawn_cooldown=locked["spawn_cooldown"],
                )
                f_t2 = ef_seqs * fwd_flop_1
                f_ov_step += f_t2
                f_top2 += f_t2
                top2_seqs_tot += rstats["top2_checks"]
                frozen_prot_tot += rstats["frozen_protected"]

                n_new_ood = 0
                if steps_since_spawn >= locked["ood_settle_steps"] and n_reg < max_regions and torch.any(ood_mask):
                    osq = batch[ood_mask].detach()
                    ood_buf.add(osq)
                    n_new_ood = int(osq.shape[0])

                should_spawn = False
                coh_seqs = None
                probe_loss = None
                min_exc = None
                coh_mi = 0.0
                if (
                    steps_since_spawn >= locked["spawn_cooldown"]
                    and n_reg < max_regions
                    and n_new_ood > 0
                    and float(ood_mask.float().mean().item()) >= locked["min_spawn_ood_frac"]
                    and ood_buf.size >= locked["min_buf"]
                ):
                    is_coh, coh_seqs, coh_mi = ood_buf.check_coherent_novelty(
                        min_buf=locked["min_buf"], min_coherent=locked["min_coherent"],
                        min_mi_gain=locked["min_mi_gain"], alpha=locked["bigram_alpha"],
                    )
                    f_ov_step += float(ood_buf.size * 12 * model_cfg.seq_len)
                    if is_coh and coh_seqs is not None and coh_seqs.shape[0] > 0:
                        pb = coh_seqs[:32]
                        cand_losses = [float(model._forward_single_region(pb, e).mean().item()) for e in range(n_reg)]
                        f_ps = float(n_reg * pb.shape[0]) * fwd_flop_1
                        f_ov_step += f_ps
                        f_parent_sel += f_ps
                        probe_loss = float(min(cand_losses))
                        min_exc = float(min(cand_losses[e] - trackers[e].mu_loss for e in range(n_reg)))
                        if min_exc > locked["spawn_excess_loss"]:
                            should_spawn = True

                if should_spawn:
                    assert coh_seqs is not None
                    pb = coh_seqs[:32]
                    if check_frozen:
                        for oe in range(n_reg):
                            if oe not in frozen_refs:
                                de = int(np.argmax(reg_dom_cnt[oe, :n_total_doms]))
                                frozen_refs[oe] = (de, _eval_single(model, oe, test_tokens[de, :64]))
                    chosen_parent = -1 if parent_mode == "cold" else int(np.argmin(cand_losses))
                    for oe in range(n_reg):
                        region_frozen[oe] = True
                        trackers[oe].freeze()
                    if fam == "transfer":
                        new_idx = model.spawn_with_parent(parent_idx=chosen_parent, init_mode=init_mode, freeze_existing=True)
                    else:
                        new_idx, dmeta = model.spawn_delta_region(parent_idx=chosen_parent, coh_seqs=coh_seqs, freeze_existing=True)
                        f_ts = float(dmeta["select_flops"])
                        f_ov_step += f_ts
                        f_tok_sel += f_ts
                    region_frozen.append(False)
                    nt = CompactCMMTracker(
                        model_cfg.vocab_size,
                        n_rows=locked["cms_rows"], width=locked["cms_width"], bits=locked["cms_bits"],
                        alpha=locked["bigram_alpha"], purify_margin=locked["purify_margin"],
                        max_fit_seqs=locked["max_fit_seqs"],
                    )
                    nt.seed_clean(coh_seqs[:, :-1])
                    trackers.append(nt)
                    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=lr_lm, weight_decay=0.01)
                    p_dom = int(np.argmax(reg_dom_cnt[chosen_parent, :n_total_doms])) if chosen_parent >= 0 else -1
                    spawn_events.append({
                        "stage_idx": stage_idx, "true_dom": int(cur_dom), "global_step": int(global_step),
                        "new_region": int(new_idx), "parent_idx": int(chosen_parent), "parent_dom": p_dom,
                        "ood_frac": round(float(ood_mask.float().mean().item()), 3),
                        "coh_mi": round(coh_mi, 3), "min_exc_loss": round(min_exc, 3) if min_exc is not None else None,
                    })
                    steps_since_spawn = 0
                    ood_buf.clear()
                    n_reg = model.n_regions
                    r_ids = r_ids.clone()
                    r_ids[ood_mask] = new_idx

                if fam == "delta":
                    f_dm = sum(model.delta_extra_flops_per_batch(e) for e in range(n_reg) if torch.any(r_ids == e))
                    f_ov_step += f_dm
                    f_delta_merge += f_dm

                lm_opt.zero_grad(set_to_none=True)
                losses = model.forward_with_regions(batch, r_ids)
                if losses.requires_grad:
                    losses.mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.lm_parameters(), 1.0)
                    lm_opt.step()

                winners_np = r_ids.cpu().numpy()
                for e in range(n_reg):
                    if region_frozen[e]:
                        continue
                    idx_e = np.where(winners_np == e)[0]
                    if len(idx_e) > 0:
                        it = torch.from_numpy(idx_e)
                        trackers[e].update(x_in[it].detach())
                        trackers[e].update_loss(losses[it].detach())
                        f_ov_step += len(idx_e) * cmm_update_flops_per_seq(model_cfg, locked["cms_rows"])
                for db, rb in zip(batch_doms, winners_np):
                    ri = int(rb)
                    if ri < reg_dom_cnt.shape[0]:
                        reg_dom_cnt[ri, int(db)] += 1
                        stage_route_dom[ri] += 1

            elif is_moe:
                lm_opt.zero_grad(set_to_none=True)
                n_reg = model.n_regions
                logits = model.router(batch[:, :-1], model.tok_emb.weight)
                probs = F.softmax(logits, dim=-1)
                top_p, r_ids = probs.max(dim=-1)
                gw = top_p + (1.0 - top_p).detach()
                losses = model.forward_with_regions(batch, r_ids, gate_weights=gw)
                oh = F.one_hot(r_ids, num_classes=n_reg).float()
                tot_l = losses.mean() + 0.05 * float(n_reg) * (oh.mean(0) * probs.mean(0)).sum()
                tot_l.backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), 1.0)
                lm_opt.step()
                f_ov_step += step_ov_est

            elif is_lwf and teacher is not None:
                lm_opt.zero_grad(set_to_none=True)
                s_logits, losses = _forward_logits_dense(model, batch)
                with torch.no_grad():
                    t_logits, _ = _forward_logits_dense(teacher, batch)
                tot_l = losses.mean() + lwf_alpha * _lwf_kl_loss(s_logits, t_logits, 2.0)
                tot_l.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                lm_opt.step()
                f_ov_step += step_ov_est

            elif is_ewc and ewc_anchors:
                for i in range(B):
                    recent_seqs.append(batch[i].detach().cpu())
                lm_opt.zero_grad(set_to_none=True)
                losses = model.forward_with_regions(batch, torch.zeros(B, dtype=torch.long))
                tot_l = losses.mean() + _compute_ewc_penalty(params, ewc_anchors, ewc_lambda)
                tot_l.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                lm_opt.step()
                f_ov_step += step_ov_est

            else:
                if is_ewc:
                    for i in range(B):
                        recent_seqs.append(batch[i].detach().cpu())
                lm_opt.zero_grad(set_to_none=True)
                losses = model.forward_with_regions(batch, torch.zeros(B, dtype=torch.long))
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                lm_opt.step()

            f_train += step_tr
            f_ovh += f_ov_step
            stage_f += step_tr + f_ov_step

        # End-of-stage oracle consolidations (EWC / LwF)
        if is_ewc and stage_idx < n_stages - 1 and len(recent_seqs) > 0:
            cat = torch.stack(list(recent_seqs), dim=0)
            new_f, _ = _estimate_diagonal_fisher(model, cat, params, fisher_mode="true")
            tstar = [p.detach().clone() for p in params]
            if len(ewc_anchors) == 1:
                old_f, _ = ewc_anchors[0]
                ewc_anchors[0] = ([of + nf for of, nf in zip(old_f, new_f)], tstar)
            else:
                ewc_anchors.append((new_f, tstar))
            max_ewc_extra_floats = max(max_ewc_extra_floats, 2 * len(ewc_anchors) * n_base_params)
            fc = float(cat.shape[0]) * train_flop_1
            f_ovh += fc
            stage_f += fc
        if is_lwf and stage_idx < n_stages - 1:
            teacher = _snapshot_dense_teacher(model)
            lwf_snapshots += 1

        if is_zr and cur_dom in mastered_loss:
            # Revisit stage: measure fraction reused by the original dominant region for cur_dom!
            dom_scores = reg_dom_cnt[: model.n_regions, cur_dom]
            best_r = int(np.argmax(dom_scores))
            revisit_reuse_fracs.append(float(stage_route_dom[best_r] / max(1, stage_route_dom.sum())))

        if is_zr and check_frozen and frozen_refs:
            for fe, (de, ref_l) in frozen_refs.items():
                max_drift = max(max_drift, abs(_eval_single(model, fe, test_tokens[de, :64]) - ref_l))

        # Evaluate ONLY [cur_dom] on intermediate stages (when recording mastered_loss) and ALL domains on final stage!
        is_last_stage = (stage_idx == n_stages - 1)
        if is_last_stage:
            ev = _eval_n(model, method, trackers, test_tokens, audit_tokens, audit_domains, unique_doms, n_total_doms, locked)
            ev["stage_idx"] = stage_idx
            ev["true_dom"] = int(cur_dom)
            stage_evals.append(ev)
            if cur_dom not in mastered_loss:
                di = unique_doms.index(cur_dom)
                mastered_loss[cur_dom] = ev["per_domain_loss"][di]
        elif cur_dom not in mastered_loss:
            ev_cur = _eval_n(model, method, trackers, test_tokens, audit_tokens, audit_domains, [cur_dom], n_total_doms, locked)
            mastered_loss[cur_dom] = ev_cur["per_domain_loss"][0]
            print(
                f"    [st {stage_idx+1:2d}/{n_stages}] dom={cur_dom:2d} R={model.n_regions:2d} "
                f"cur_loss={mastered_loss[cur_dom]:.3f} gstep={global_step:4d} ({time.time()-t0:.0f}s)",
                flush=True,
            )
        else:
            print(
                f"    [st {stage_idx+1:2d}/{n_stages}] dom={cur_dom:2d} (revisit) R={model.n_regions:2d} "
                f"gstep={global_step:4d} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    final_ev = stage_evals[-1]
    # Forgetting over all domains except the very last domain of the FIRST pass
    seen_order = list(dict.fromkeys(stage_schedule))
    last_d = stage_schedule[-1]
    fgt_doms = [final_ev["per_domain_loss"][di] - mastered_loss[d] for di, d in enumerate(seen_order) if d != last_d]
    # Mean forgetting including all domains on multi-pass schedules
    if len(stage_schedule) > len(unique_doms):
        fgt_doms = [final_ev["per_domain_loss"][di] - mastered_loss[d] for di, d in enumerate(seen_order)]

    if is_zr:
        pstats = model.count_params()
        bstats = compute_end_to_end_bytes(pstats, trackers or [], ood_buf)
        active_inf_flops = gpt_forward_flops_per_seq(model_cfg) + cmm_score_flops_per_seq(model_cfg, model.n_regions, locked["cms_rows"]) + final_ev["eval_avg_extra_fwd_per_seq"] * gpt_forward_flops_per_seq(model_cfg)
    else:
        tot_lm = sum(p.numel() for p in model.parameters())
        act_lm = tot_lm
        if is_moe:
            act_lm = n_base_params  # conservative lower bound for MoE
            pstats = {"total_lm_params": int(tot_lm), "base_r0_params": int(n_base_params), "active_lm_params_per_seq": int(act_lm), "total_bidder_params": 0, "total_index_int32": 0}
            active_inf_flops = gpt_forward_flops_per_seq(model_cfg) + router_flops_per_seq(model_cfg, model.n_regions)
        else:
            pstats = {"total_lm_params": int(tot_lm), "base_r0_params": int(tot_lm), "active_lm_params_per_seq": int(tot_lm), "total_bidder_params": 0, "total_index_int32": 0}
            active_inf_flops = gpt_forward_flops_per_seq(model_cfg)
        extra_bytes = 0
        if is_ewc:
            extra_bytes = int(max_ewc_extra_floats) * 4
        elif is_lwf and lwf_snapshots > 0:
            extra_bytes = int(n_base_params) * 4
        raw_toks = int(er_buf.capacity * (model_cfg.seq_len + 1)) if er_buf is not None else 0
        bstats = compute_end_to_end_bytes(pstats, [], None, extra_model_bytes=extra_bytes, raw_replay_tokens=raw_toks, raw_token_bytes=2)

    tot_f = f_train + f_ovh
    return {
        "schedule": schedule_name,
        "method": method,
        "seed": int(seed),
        "steps_per_stage": int(steps_per_stage),
        "total_stream_seqs": int(total_stream_seqs),
        "n_domains": len(unique_doms),
        "global_steps": int(global_step),
        "wall_sec": round(time.time() - t0, 1),
        "n_regions": int(model.n_regions),
        "parent_ids": [int(p) for p in getattr(model, "parent_ids", [-1])],
        "final_mean_loss": final_ev["mean_loss"],
        "final_max_loss": final_ev["max_loss"],
        "final_per_domain": final_ev["per_domain_loss"],
        "mean_forgetting": float(np.mean(fgt_doms)),
        "max_forgetting": float(np.max(fgt_doms)),
        "forgetting_per_dom": fgt_doms,
        "nmi": final_ev["nmi"],
        "purity": final_ev["purity"],
        "conf_mat": final_ev["conf_mat"],
        "junk_routes": final_ev["junk_routes"],
        "max_frozen_drift_all": float(max_drift),
        "uses_oracle_boundary": bool(is_ewc or is_lwf or is_joint),
        "er_frac_eff": float(er_frac_eff),
        "revisit_reuse_mean": float(np.mean(revisit_reuse_fracs)) if revisit_reuse_fracs else None,
        "params": pstats,
        "bytes": bstats,
        "flops": {
            "train": f_train, "overhead": f_ovh, "total": tot_f,
            "overhead_frac": (f_ovh / tot_f) if tot_f > 0 else 0.0,
            "parent_sel": f_parent_sel, "tok_sel": f_tok_sel,
            "delta_merge": f_delta_merge, "top2": f_top2,
            "active_inference_per_seq": active_inf_flops,
        },
        "top2_seqs_tot": int(top2_seqs_tot),
        "frozen_prot_tot": int(frozen_prot_tot),
        "spawn_events": spawn_events,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True, choices=["real4_v2048", "real12_v2048_T64", "real12_v4096_T128"])
    ap.add_argument("--schedule", type=str, required=True, choices=list(SCHEDULES.keys()))
    ap.add_argument("--methods", type=str, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=256)
    ap.add_argument("--steps-per-stage", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-lm", type=float, default=3e-3)
    ap.add_argument("--ewc-lambda", type=float, default=100.0)
    ap.add_argument("--lwf-alpha", type=float, default=1.0)
    ap.add_argument("--er-bytes-target", type=int, default=0)
    ap.add_argument("--locked-cfg", type=str, default=str(Path(__file__).resolve().parent / "locked_thresholds.json"))
    ap.add_argument("--out-dir", type=str, default=str(results_dir('track_a_zero_replay_deltas')))
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    locked = json.loads(Path(args.locked_cfg).read_text())

    if args.dataset == "real4_v2048":
        bundle = load_or_build_real_dataset(
            cache_dir=str(results_dir('exp4_real_text_emb_ln', 'real_data_cache')),
            vocab_size=2048, seq_len=64, train_per_domain=6000,
        )
    elif args.dataset == "real12_v2048_T64":
        bundle = load_or_build_12dom_dataset(vocab_size=2048, seq_len=64, train_per_domain=5000, test_per_domain=384)
    else:
        bundle = load_or_build_12dom_dataset(vocab_size=4096, seq_len=128, train_per_domain=4000, test_per_domain=384)

    cfg = ModelConfig(
        vocab_size=int(bundle["vocab_size"]),
        seq_len=int(bundle["seq_len"]),
        n_layers=args.n_layers, d_model=args.d_model, n_heads=args.n_heads, d_ff=args.d_ff,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.tag}.json"
    if json_path.exists():
        data = json.loads(json_path.read_text())
        results = list(data.get("results", []))
        done = {(r["method"], int(r["seed"]), int(r["steps_per_stage"])) for r in results}
        print(f"Resuming {json_path} ({len(results)} done)", flush=True)
    else:
        results = []
        done = set()
        data = {"args": vars(args), "locked_cfg": locked, "model_cfg": vars(cfg), "domain_names": list(bundle["domain_names"]), "results": results}

    print(f"=== {args.tag} | {args.dataset} {args.schedule} | L={cfg.n_layers} d={cfg.d_model} T={cfg.seq_len} V={cfg.vocab_size} st={args.steps_per_stage} ===", flush=True)
    for seed in args.seeds:
        for m in args.methods:
            if (m, int(seed), int(args.steps_per_stage)) in done:
                print(f"  s={seed} {m:<26} SKIP", flush=True)
                continue
            r = run_one_method(
                bundle, cfg, args.schedule, m, seed, args.steps_per_stage, args.batch_size, args.lr_lm,
                locked, er_bytes_target=args.er_bytes_target, ewc_lambda=args.ewc_lambda, lwf_alpha=args.lwf_alpha,
            )
            results.append(r)
            data["results"] = results
            json_path.write_text(json.dumps(data, indent=2))
            b = r["bytes"]
            print(
                f"  s={seed} {m:<26} | loss={r['final_mean_loss']:.3f} fgt={r['mean_forgetting']:+.4f} "
                f"NMI={r['nmi']:.3f} R={r['n_regions']:2d} | {b['total_bytes_end_to_end']/1e6:6.3f}MB "
                f"(rtr={b['router_pct_of_delta']:4.1f}%) | ovh={r['flops']['overhead_frac']*100:4.2f}% "
                f"drift={r['max_frozen_drift_all']:.1e} ({r['wall_sec']:.0f}s)",
                flush=True,
            )
    print(f"Done -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
