"""
Messy Continual Stream Falsification & Stress-Test Suite (Experiment 2).

Three stress tests designed to break continual_brain.py's auction_moe:
  1. recurring    : 5-stage sequence stories -> python -> math -> stories -> json_sql.
                    Checks whether Region 0 is reused on returning stories (no duplicate spawn)
                    and zero forgetting is preserved.
  2. gradual_junk : 4-stage curriculum with 30-step linear blended transitions AND 20%
                    unigram-matched token-shuffled junk mixed into every batch.
                    Checks whether the spawner avoids thrashing/wasting regions on junk
                    and avoids tracker variance collapse.
  3. overlap_hard : 4 realistic shared-vocabulary English sub-domains
                    (cooking -> sports -> clinic -> travel, ~2-3 sigma Mahalanobis separation)
                    to find where the fixed random-embedding diagonal familiarity fingerprint
                    breaks, and compare learned-density / bigram / embedding-layer alternatives.

All comparisons run at exact equal total FLOPs (including bidder/familiarity/density overhead).
"""

import argparse
import json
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
from core.continual_brain import (
    RegionFamiliarityTracker,
    compute_familiarity_features,
    familiarity_flops_per_seq,
    score_auction_bids,
)
from core.data import load_or_build_dataset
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


@dataclass
class MessyRunConfig:
    scenario: str = "recurring"       # 'recurring' | 'gradual_junk' | 'overlap_hard'
    method: str = "auction_moe"       # 'dense' | 'std_moe_lb' | 'auction_moe' | 'joint_oracle'
    variant: str = "baseline"         # 'baseline' | 'robust_v2' (added after diagnostics)
    seed: int = 0
    batch_size: int = 32
    steps_per_stage: int = 120
    ramp_steps: int = 30
    junk_frac: float = 0.20
    lr_lm: float = 3e-3
    lr_bidder: float = 4e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    lb_coef: float = 0.05
    max_regions: int = 6
    ood_gamma: float = 10.0
    ood_margin: float = 0.95
    spawn_dist_thresh: float = 1.15
    spawn_loss_thresh: float = 2.0
    spawn_cooldown: int = 45
    replay_capacity: int = 192
    replay_batch: int = 32
    overlap_common_sents: int = 1


def build_stage_schedule(scenario: str) -> List[int]:
    if scenario == "recurring":
        return [0, 1, 2, 0, 3]
    if scenario in ("gradual_junk", "overlap_hard"):
        return [0, 1, 2, 3]
    raise ValueError(f"Unknown scenario: {scenario}")


def sample_messy_batch(
    rng: np.random.Generator,
    train_tokens: torch.Tensor,
    dom_indices: List[np.ndarray],
    scenario: str,
    method: str,
    stage_schedule: List[int],
    stage_idx: int,
    batch_size: int,
    stage_flops: float,
    ramp_flops: float,
    junk_frac: float,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Sample a batch and its hidden ground-truth domain labels (labels never seen by learner)."""
    if method == "joint_oracle":
        if scenario == "gradual_junk":
            is_junk = rng.random(batch_size) < junk_frac
            doms = np.where(is_junk, 4, rng.integers(0, 4, size=batch_size))
        else:
            doms = rng.integers(0, 4, size=batch_size)
    elif scenario == "gradual_junk":
        cur_dom = stage_schedule[stage_idx]
        if stage_idx > 0 and ramp_flops > 0.0:
            prev_dom = stage_schedule[stage_idx - 1]
            alpha = min(1.0, (stage_flops + 1.0) / ramp_flops)
        else:
            prev_dom = cur_dom
            alpha = 1.0
        clean_p = 1.0 - junk_frac
        probs = np.zeros(5, dtype=np.float64)
        probs[cur_dom] += clean_p * alpha
        probs[prev_dom] += clean_p * (1.0 - alpha)
        probs[4] = junk_frac
        probs /= probs.sum()
        doms = rng.choice(5, size=batch_size, p=probs)
    else:
        cur_dom = stage_schedule[stage_idx]
        doms = np.full(batch_size, cur_dom, dtype=np.int64)

    seqs = [train_tokens[dom_indices[int(d)][rng.integers(0, len(dom_indices[int(d)]))]] for d in doms]
    return torch.stack(seqs, dim=0), doms


@torch.no_grad()
def evaluate_messy(
    model: ModularBrainGPT,
    test_tokens: torch.Tensor,
    audit_tokens: torch.Tensor,
    audit_domains: torch.Tensor,
    unigram_nll: torch.Tensor,
    trackers: Optional[List[Any]] = None,
    ref_emb_unit: Optional[torch.Tensor] = None,
    ood_gamma: float = 10.0,
    ood_margin: float = 0.95,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Evaluate per-domain test loss, confusion matrix, and junk routing breakdown."""
    model.eval()
    n_reg = model.n_regions
    per_domain_loss: List[float] = []
    conf_mat = np.zeros((4, n_reg), dtype=np.int64)

    def route_batch(x_in: torch.Tensor) -> torch.Tensor:
        B = x_in.shape[0]
        if model.method == "dense":
            return torch.zeros(B, dtype=torch.long)
        if model.method in ("std_moe", "std_moe_lb"):
            logits = model.router(x_in, model.tok_emb.weight)
            return logits.argmax(dim=-1)
        if model.method == "auction_moe":
            assert trackers is not None and ref_emb_unit is not None
            bids, _, _ = score_auction_bids(
                model, trackers, ref_emb_unit, x_in, unigram_nll,
                ood_gamma=ood_gamma, ood_margin=ood_margin,
            )
            return bids.argmax(dim=-1)
        raise ValueError(model.method)

    for d in range(4):
        seqs = test_tokens[d]
        total_l = 0.0
        n_tot = seqs.shape[0]
        for s in range(0, n_tot, batch_size):
            batch = seqs[s : s + batch_size]
            r_ids = route_batch(batch[:, :-1])
            losses = model.forward_with_regions(batch, r_ids)
            total_l += float(losses.sum().item())
            for r in r_ids.cpu().numpy():
                conf_mat[d, int(r)] += 1
        per_domain_loss.append(total_l / float(n_tot))

    # Measure where junk sequences route (from audit pool, domain == 4)
    junk_seqs = audit_tokens[audit_domains == 4]
    junk_routes = np.zeros(n_reg, dtype=np.int64)
    for s in range(0, junk_seqs.shape[0], batch_size):
        batch = junk_seqs[s : s + batch_size]
        r_ids = route_batch(batch[:, :-1])
        for r in r_ids.cpu().numpy():
            junk_routes[int(r)] += 1

    nmi, purity, active = compute_nmi_and_purity(conf_mat)
    model.train()
    return {
        "per_domain_loss": per_domain_loss,
        "mean_loss": float(np.mean(per_domain_loss)),
        "conf_mat": conf_mat.tolist(),
        "junk_routes": junk_routes.tolist(),
        "nmi": nmi,
        "purity": purity,
        "active_regions": active,
        "n_regions": n_reg,
    }


def run_messy_experiment(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: MessyRunConfig,
) -> Dict[str, Any]:
    """Run one messy continual experiment with exact baseline continual_brain.py auction_moe."""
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

    stage_schedule = build_stage_schedule(rcfg.scenario)
    n_stages = len(stage_schedule)

    if rcfg.method in ("dense", "joint_oracle"):
        model = ModularBrainGPT(model_cfg, method="dense", n_regions=1)
    elif rcfg.method == "std_moe_lb":
        model = ModularBrainGPT(model_cfg, method="std_moe_lb", n_regions=4)
    elif rcfg.method == "auction_moe":
        model = ModularBrainGPT(model_cfg, method="auction_moe", n_regions=1)
    else:
        raise ValueError(rcfg.method)

    g_ref = torch.Generator().manual_seed(rcfg.seed + 9999)
    ref_emb_unit = F.normalize(
        torch.randn(model_cfg.vocab_size, model_cfg.d_model, generator=g_ref), dim=-1
    )

    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

    bid_opts: List[torch.optim.Optimizer] = []
    replays: List[RegionReplayBuffer] = []
    trackers: List[RegionFamiliarityTracker] = []
    region_frozen: List[bool] = [False] * model.n_regions

    if rcfg.method == "auction_moe":
        assert model.bidders is not None
        for b in model.bidders:
            bid_opts.append(torch.optim.AdamW(b.parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4))
            replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))
            trackers.append(RegionFamiliarityTracker(4 * model_cfg.d_model))

    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    fwd_flop_1 = gpt_forward_flops_per_seq(model_cfg)
    adapter_flop_1 = (
        adapter_train_flops_per_seq(model_cfg, rank=model.adapter_rank)
        if model.method != "dense"
        else 0.0
    )
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)

    B = rcfg.batch_size
    stage_budget = float(rcfg.steps_per_stage * B) * train_flop_1
    ramp_flops = float(rcfg.ramp_steps * B) * train_flop_1
    total_flops_train = 0.0
    total_flops_ovh = 0.0

    steps_since_spawn = 0
    spawn_events: List[Dict[str, Any]] = []
    global_step = 0
    stage_evals: List[Dict[str, Any]] = []
    # Track best (first mastered) loss per unique domain 0..3
    mastered_loss: Dict[int, float] = {}
    stage_routing_hist: List[Dict[str, Any]] = []
    trace: List[Dict[str, float]] = []

    for stage_idx, true_dom in enumerate(stage_schedule):
        stage_flops = 0.0
        stage_route_counts = np.zeros((5, max(rcfg.max_regions, 4)), dtype=np.int64)
        stage_spawns_before = len(spawn_events)

        while stage_flops + B * train_flop_1 <= stage_budget:
            global_step += 1
            steps_since_spawn += 1
            batch, batch_doms = sample_messy_batch(
                rng,
                train_tokens,
                dom_indices,
                rcfg.scenario,
                rcfg.method,
                stage_schedule,
                stage_idx,
                B,
                stage_flops,
                ramp_flops,
                rcfg.junk_frac,
            )
            x_in = batch[:, :-1]

            if rcfg.method in ("dense", "joint_oracle"):
                lm_opt.zero_grad(set_to_none=True)
                r_ids = torch.zeros(B, dtype=torch.long)
                losses = model.forward_with_regions(batch, r_ids)
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                lm_opt.step()
                f_step = B * train_flop_1
                total_flops_train += f_step
                stage_flops += f_step
                winners_np = np.zeros(B, dtype=np.int64)

            elif rcfg.method == "std_moe_lb":
                lm_opt.zero_grad(set_to_none=True)
                n_reg = model.n_regions
                logits = model.router(x_in, model.tok_emb.weight)
                probs = F.softmax(logits, dim=-1)
                top_p, r_ids = probs.max(dim=-1)
                gate_w = top_p + (1.0 - top_p).detach()
                losses = model.forward_with_regions(batch, r_ids, gate_weights=gate_w)
                total_loss = losses.mean()
                if n_reg > 1:
                    one_hot = F.one_hot(r_ids, num_classes=n_reg).float()
                    f_e = one_hot.mean(dim=0)
                    P_e = probs.mean(dim=0)
                    total_loss = total_loss + rcfg.lb_coef * float(n_reg) * (f_e * P_e).sum()
                if total_loss.requires_grad:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                    lm_opt.step()
                f_tr = B * (train_flop_1 + adapter_flop_1)
                f_ov = B * router_flops_per_seq(model_cfg, n_reg)
                total_flops_train += f_tr
                total_flops_ovh += f_ov
                stage_flops += f_tr + f_ov
                winners_np = r_ids.cpu().numpy()

            elif rcfg.method == "auction_moe":
                n_reg = model.n_regions
                bids, _, dists = score_auction_bids(
                    model, trackers, ref_emb_unit, x_in, unigram_nll,
                    ood_gamma=rcfg.ood_gamma, ood_margin=rcfg.ood_margin,
                )
                f_ov = B * (n_reg * bid_fwd_1 + familiarity_flops_per_seq(model_cfg, n_reg))

                frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
                active_ids = [e for e in range(n_reg) if not region_frozen[e]]

                win_bids, r_ids = bids.max(dim=-1)
                min_dists, _ = dists.min(dim=-1)
                mean_win_bid = float(win_bids.mean().item())
                mean_min_dist = float(min_dists.mean().item())

                if frozen_ids and active_ids and steps_since_spawn < rcfg.spawn_cooldown:
                    frozen_min_d, _ = dists[:, frozen_ids].min(dim=-1)
                    ood_for_frozen = frozen_min_d > rcfg.spawn_dist_thresh
                    if torch.any(ood_for_frozen):
                        r_ids = r_ids.clone()
                        r_ids[ood_for_frozen] = active_ids[-1]

                should_spawn = False
                probe_loss = None
                if (
                    steps_since_spawn >= rcfg.spawn_cooldown
                    and n_reg < rcfg.max_regions
                    and mean_min_dist > rcfg.spawn_dist_thresh
                ):
                    with torch.no_grad():
                        probe_loss = float(model.forward_with_regions(batch, r_ids).mean().item())
                    f_ov += B * fwd_flop_1
                    if probe_loss > rcfg.spawn_loss_thresh:
                        should_spawn = True

                if should_spawn:
                    for old_e in range(n_reg):
                        region_frozen[old_e] = True
                        trackers[old_e].frozen = True
                        assert model.bidders is not None
                        for p in model.bidders[old_e].parameters():
                            p.requires_grad = False

                    new_idx = model.spawn_new_region(freeze_existing=True)
                    region_frozen.append(False)
                    assert model.bidders is not None
                    bid_opts.append(
                        torch.optim.AdamW(
                            model.bidders[new_idx].parameters(),
                            lr=rcfg.lr_bidder,
                            weight_decay=1e-4,
                        )
                    )
                    replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))
                    trackers.append(RegionFamiliarityTracker(4 * model_cfg.d_model))
                    lm_opt = torch.optim.AdamW(
                        model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay
                    )
                    spawn_events.append(
                        {
                            "stage_idx": stage_idx,
                            "true_dom": true_dom,
                            "global_step": global_step,
                            "new_region": new_idx,
                            "min_dist": round(mean_min_dist, 3),
                            "win_bid": round(mean_win_bid, 3),
                            "probe_loss": round(probe_loss, 3) if probe_loss is not None else None,
                            "junk_in_batch": int((batch_doms == 4).sum()),
                        }
                    )
                    steps_since_spawn = 0
                    r_ids = torch.full((B,), new_idx, dtype=torch.long)
                    n_reg = model.n_regions

                lm_opt.zero_grad(set_to_none=True)
                losses = model.forward_with_regions(batch, r_ids)
                if losses.requires_grad:
                    losses.mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                    lm_opt.step()
                f_tr = B * (train_flop_1 + adapter_flop_1)

                feats = compute_familiarity_features(x_in, ref_emb_unit)
                l_np = losses.detach().cpu().numpy()
                targets = np.clip(-l_np, -6.0, 0.0).astype(np.float32)
                winners_np = r_ids.cpu().numpy()

                assert model.bidders is not None
                for e in range(n_reg):
                    if region_frozen[e]:
                        continue
                    idx_e = np.where(winners_np == e)[0]
                    if len(idx_e) > 0:
                        idx_t = torch.from_numpy(idx_e)
                        trackers[e].update(feats[idx_t])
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

                if global_step % 15 == 0:
                    clean_mask = batch_doms < 4
                    junk_mask = batch_doms == 4
                    md_np = min_dists.cpu().numpy()
                    trace.append(
                        {
                            "step": global_step,
                            "stage_idx": stage_idx,
                            "n_regions": n_reg,
                            "mean_min_dist": float(md_np.mean()),
                            "clean_min_dist": float(md_np[clean_mask].mean()) if clean_mask.any() else 0.0,
                            "junk_min_dist": float(md_np[junk_mask].mean()) if junk_mask.any() else 0.0,
                            "mean_loss": float(l_np.mean()),
                            "clean_loss": float(l_np[clean_mask].mean()) if clean_mask.any() else 0.0,
                            "junk_loss": float(l_np[junk_mask].mean()) if junk_mask.any() else 0.0,
                        }
                    )

            for d_b, r_b in zip(batch_doms, winners_np):
                if int(r_b) < stage_route_counts.shape[1]:
                    stage_route_counts[int(d_b), int(r_b)] += 1

        ev = evaluate_messy(
            model,
            test_tokens,
            audit_tokens,
            audit_domains,
            unigram_nll,
            trackers=(trackers if rcfg.method == "auction_moe" else None),
            ref_emb_unit=(ref_emb_unit if rcfg.method == "auction_moe" else None),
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

    final_ev = stage_evals[-1]
    forgetting_per_dom = [final_ev["per_domain_loss"][d] - mastered_loss[d] for d in range(3)]
    mean_forgetting = float(np.mean(forgetting_per_dom))

    # For recurring: fraction of returning stories (stage 3) routed to Region 0
    r0_reuse_frac = None
    if rcfg.scenario == "recurring" and len(stage_routing_hist) >= 4:
        c_s3 = np.asarray(stage_routing_hist[3]["counts"])[0]
        r0_reuse_frac = float(c_s3[0] / max(1, c_s3.sum()))

    tot_f = total_flops_train + total_flops_ovh
    return {
        "scenario": rcfg.scenario,
        "method": rcfg.method,
        "variant": rcfg.variant,
        "seed": rcfg.seed,
        "wall_sec": time.time() - t0,
        "flops": {
            "train": total_flops_train,
            "overhead": total_flops_ovh,
            "total": tot_f,
            "overhead_frac": (total_flops_ovh / tot_f) if tot_f > 0 else 0.0,
        },
        "spawn_events": spawn_events,
        "n_regions_final": model.n_regions,
        "final_per_domain": final_ev["per_domain_loss"],
        "final_mean_loss": final_ev["mean_loss"],
        "final_max_loss": float(np.max(final_ev["per_domain_loss"])),
        "forgetting_per_dom": forgetting_per_dom,
        "mean_forgetting": mean_forgetting,
        "final_nmi": final_ev["nmi"],
        "final_purity": final_ev["purity"],
        "final_conf_mat": final_ev["conf_mat"],
        "final_junk_routes": final_ev["junk_routes"],
        "r0_reuse_frac": r0_reuse_frac,
        "stage_evals": stage_evals,
        "stage_routing_hist": stage_routing_hist,
        "trace": trace,
    }


def summarize_scenario(
    results: List[Dict[str, Any]], domain_names: List[str], scenario: str
) -> Dict[str, Any]:
    methods = list(dict.fromkeys(r["method"] for r in results))
    by_m = {m: [r for r in results if r["method"] == m] for m in methods}
    print("\n" + "=" * 128)
    print(f"SCENARIO: {scenario}")
    print(
        f"{'Method':<14} | {'All-4 Mean':>13} | {'Worst Dom':>9} | {'Forgetting':>10} | "
        f"{'d0/d1/d2/d3 Final Loss':>25} | {'Reg':>4} | {'NMI':>6} | {'Pur':>6} | {'Ovh%':>5}"
    )
    print("-" * 128)
    summary: Dict[str, Any] = {}
    sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0
    for m in methods:
        runs = by_m[m]
        all4 = np.array([r["final_mean_loss"] for r in runs])
        worst = np.array([r["final_max_loss"] for r in runs])
        fgt = np.array([r["mean_forgetting"] for r in runs])
        per_d = np.mean([r["final_per_domain"] for r in runs], axis=0)
        nreg = np.mean([r["n_regions_final"] for r in runs])
        nmi = np.mean([r["final_nmi"] for r in runs])
        pur = np.mean([r["final_purity"] for r in runs])
        ovh = np.mean([100.0 * r["flops"]["overhead_frac"] for r in runs])
        d_str = "/".join(f"{v:.2f}" for v in per_d)
        print(
            f"{m:<14} | {all4.mean():6.3f}±{sd(all4):5.3f} | {worst.mean():9.3f} | "
            f"{fgt.mean():+10.4f} | {d_str:>25} | {nreg:4.1f} | {nmi:6.3f} | "
            f"{pur*100:5.1f}% | {ovh:4.1f}%"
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
            "overhead_pct": float(ovh),
        }
        if scenario == "recurring" and all(r["r0_reuse_frac"] is not None for r in runs):
            reuse = np.array([r["r0_reuse_frac"] for r in runs])
            summary[m]["r0_reuse_frac_mean"] = float(reuse.mean())
    print("=" * 128)

    for am in ("auction_moe", "auction_bigram_v2", "auction_bigram_v2_skipj", "auction_fullcov_emb"):
        if am in by_m:
            ar = by_m[am]
            print(f"\n{am} spawn events:")
            for r in ar:
                ev_s = ", ".join(
                    f"R{e['new_region']}@step{e['global_step']}(s={e['stage_idx']},d={e['true_dom']},dist={e['min_dist']},L={e['probe_loss']},j={e['junk_in_batch']})"
                    for e in r["spawn_events"]
                )
                extra = (
                    f", R0_reuse_s3={r['r0_reuse_frac']*100:.1f}%"
                    if r["r0_reuse_frac"] is not None
                    else ""
                )
                print(f"  seed={r['seed']} (reg={r['n_regions_final']}{extra}): {ev_s or 'NONE'}")
            print(f"{am} seed 0 final conf_mat + junk_routes:")
            for i, row in enumerate(ar[0]["final_conf_mat"]):
                print(f"  {domain_names[i]:<9}: {row}")
            print(f"  junk_aud : {ar[0]['final_junk_routes']}")

    primary_auc = "auction_bigram_v2" if "auction_bigram_v2" in by_m else ("auction_moe" if "auction_moe" in by_m else None)
    if primary_auc is not None and len(by_m[primary_auc]) >= 2:
        ar = by_m[primary_auc]
        a_vals = np.array([r["final_mean_loss"] for r in sorted(ar, key=lambda x: x["seed"])])
        summary["paired_tests"] = {}
        print(f"\nPaired t-tests on Final All-4 Loss ({primary_auc} - baseline):")
        for base in ("dense", "std_moe_lb", "auction_moe", "joint_oracle"):
            if base != primary_auc and base in by_m and len(by_m[base]) == len(ar):
                b_vals = np.array([r["final_mean_loss"] for r in sorted(by_m[base], key=lambda x: x["seed"])])
                diff = a_vals - b_vals
                t_s, p_v = ttest_rel(a_vals, b_vals)
                summary["paired_tests"][base] = {
                    "diff_mean": float(diff.mean()),
                    "diff_std": float(diff.std(ddof=1)),
                    "t_stat": float(t_s),
                    "p_val": float(p_v),
                }
                print(f"  vs {base:<13}: delta={diff.mean():+.4f}±{diff.std(ddof=1):.4f} (t={t_s:+.2f}, p={p_v:.4f})")

    return summary


def measure_mahalanobis_separation(bundle: Dict[str, Any], seed: int = 0) -> Dict[str, Any]:
    g = torch.Generator().manual_seed(seed + 9999)
    d_model = 64
    ref = F.normalize(torch.randn(int(bundle["vocab_size"]), d_model, generator=g), dim=-1)
    tr_tok = bundle["train_tokens"][:, :-1]
    tr_dom = bundle["train_domains"].numpy()
    feats = compute_familiarity_features(tr_tok, ref)
    trks = []
    for d in range(4):
        t = RegionFamiliarityTracker(4 * d_model)
        idx = np.where(tr_dom == d)[0][:1500]
        t.update(feats[idx])
        trks.append(t)
    z_list = []
    mat = np.zeros((4, 5), dtype=np.float64)
    for i in range(4):
        di = trks[i].distance(feats[np.where(tr_dom == i)[0][1500:2000]]).numpy()
        for j in range(5):
            idx_j = np.where(tr_dom == j)[0][1500:2000]
            dj = trks[i].distance(feats[idx_j]).numpy()
            mat[i, j] = float(dj.mean())
            if i != j and j < 4:
                z = (dj.mean() - di.mean()) / np.sqrt(0.5 * (dj.std() ** 2 + di.std() ** 2) + 1e-8)
                z_list.append(float(z))
    return {
        "dist_mat_rows_trk_cols_dom": mat.tolist(),
        "offdiag_cohen_d_mean": float(np.mean(z_list)),
        "offdiag_cohen_d_min": float(np.min(z_list)),
        "offdiag_cohen_d_max": float(np.max(z_list)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Messy Continual Stream Falsification Suite")
    parser.add_argument("--scenarios", type=str, nargs="+", default=["recurring", "gradual_junk", "overlap_hard"])
    parser.add_argument("--methods", type=str, nargs="+", default=["dense", "std_moe_lb", "auction_moe", "auction_bigram_v2", "joint_oracle"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps-per-stage", type=int, default=120)
    parser.add_argument("--ramp-steps", type=int, default=30)
    parser.add_argument("--junk-frac", type=float, default=0.20)
    parser.add_argument("--overlap-common-sents", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default=str(results_dir('exp2_messy_streams')))
    parser.add_argument("--tag", type=str, default="messy_exp2")
    args = parser.parse_args()

    from experiments.exp2_messy_streams.messy_variants import run_variant_experiment
    from experiments.exp2_messy_streams.plot_messy import plot_baseline_vs_fixed, plot_messy_suite

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = str(out_dir / "data_cache")

    json_path = out_dir / f"{args.tag}.json"
    # Incremental checkpointing: resume any already-completed (scenario, method, seed) entries
    if json_path.exists():
        try:
            full_out = json.loads(json_path.read_text())
            print(f"Resuming existing checkpoint: {json_path}")
        except Exception:
            full_out = {"args": vars(args), "scenarios": {}}
    else:
        full_out = {"args": vars(args), "scenarios": {}}

    for scenario in args.scenarios:
        if scenario == "overlap_hard":
            bundle = load_or_build_overlap_dataset(
                cache_dir=cache_dir, n_common_sents=args.overlap_common_sents
            )
        else:
            bundle = load_or_build_dataset(cache_dir=cache_dir)

        model_cfg = ModelConfig(vocab_size=int(bundle["vocab_size"]), seq_len=int(bundle["seq_len"]))
        sep = measure_mahalanobis_separation(bundle, seed=0)
        print(
            f"\n[{scenario}] vocab={bundle['vocab_size']} "
            f"Mahal Cohen-d={sep['offdiag_cohen_d_mean']:.2f} "
            f"[{sep['offdiag_cohen_d_min']:.2f}, {sep['offdiag_cohen_d_max']:.2f}]"
        )

        prev_sc = full_out["scenarios"].get(scenario, {})
        sc_results: List[Dict[str, Any]] = list(prev_sc.get("results", []))
        done_keys = {(r["method"], int(r["seed"])) for r in sc_results}

        for seed in args.seeds:
            for method in args.methods:
                if (method, int(seed)) in done_keys:
                    print(f"  seed={seed} {method:<23} | SKIP (already checkpointed)", flush=True)
                    continue
                if method == "auction_bigram_v2":
                    rcfg = MessyRunConfig(
                        scenario=scenario,
                        method="auction_moe",
                        variant="bigram_v2",
                        seed=seed,
                        batch_size=args.batch_size,
                        steps_per_stage=args.steps_per_stage,
                        ramp_steps=args.ramp_steps,
                        junk_frac=args.junk_frac,
                        overlap_common_sents=args.overlap_common_sents,
                    )
                    res = run_variant_experiment(bundle, model_cfg, rcfg, variant="bigram_v2")
                elif method == "auction_bigram_v2_skipj":
                    rcfg = MessyRunConfig(
                        scenario=scenario,
                        method="auction_moe",
                        variant="bigram_v2_skipj",
                        seed=seed,
                        batch_size=args.batch_size,
                        steps_per_stage=args.steps_per_stage,
                        ramp_steps=args.ramp_steps,
                        junk_frac=args.junk_frac,
                        overlap_common_sents=args.overlap_common_sents,
                    )
                    res = run_variant_experiment(
                        bundle, model_cfg, rcfg, variant="bigram_v2", skip_junk_grad=True
                    )
                elif method == "auction_fullcov_emb":
                    rcfg = MessyRunConfig(
                        scenario=scenario,
                        method="auction_moe",
                        variant="fullcov_emb",
                        seed=seed,
                        batch_size=args.batch_size,
                        steps_per_stage=args.steps_per_stage,
                        ramp_steps=args.ramp_steps,
                        junk_frac=args.junk_frac,
                        overlap_common_sents=args.overlap_common_sents,
                    )
                    res = run_variant_experiment(bundle, model_cfg, rcfg, variant="fullcov_emb")
                else:
                    rcfg = MessyRunConfig(
                        scenario=scenario,
                        method=method,
                        variant="baseline",
                        seed=seed,
                        batch_size=args.batch_size,
                        steps_per_stage=args.steps_per_stage,
                        ramp_steps=args.ramp_steps,
                        junk_frac=args.junk_frac,
                        overlap_common_sents=args.overlap_common_sents,
                    )
                    res = run_messy_experiment(bundle, model_cfg, rcfg)
                sc_results.append(res)
                done_keys.add((res["method"], int(res["seed"])))
                # Checkpoint immediately after every completed run
                full_out["scenarios"][scenario] = {
                    "separation": sep,
                    "domain_names": list(bundle["domain_names"]),
                    "summary": {},
                    "results": sc_results,
                }
                with open(json_path, "w") as f:
                    json.dump(full_out, f, indent=2)
                d_str = "/".join(f"{v:.2f}" for v in res["final_per_domain"])
                reuse_s = (
                    f" reuse0={res['r0_reuse_frac']*100:.1f}%"
                    if res["r0_reuse_frac"] is not None
                    else ""
                )
                print(
                    f"  seed={seed} {res['method']:<23} | all4={res['final_mean_loss']:.4f} "
                    f"fgt={res['mean_forgetting']:+.4f} [{d_str}] | reg={res['n_regions_final']} "
                    f"NMI={res['final_nmi']:.3f} pur={res['final_purity']*100:5.1f}% "
                    f"ovh={res['flops']['overhead_frac']*100:4.2f}%{reuse_s} ({res['wall_sec']:.1f}s)",
                    flush=True,
                )

        summary = summarize_scenario(sc_results, list(bundle["domain_names"]), scenario)
        full_out["scenarios"][scenario] = {
            "separation": sep,
            "domain_names": list(bundle["domain_names"]),
            "summary": summary,
            "results": sc_results,
        }
        with open(json_path, "w") as f:
            json.dump(full_out, f, indent=2)

    png_path = out_dir / f"{args.tag}.png"
    plot_messy_suite(full_out, png_path, f"Experiment 2: Messy Continual Streams ({args.tag})")
    diff_png = out_dir / f"{args.tag}_routing_diff.png"
    plot_baseline_vs_fixed(full_out, diff_png, f"Routing: baseline vs bigram_v2 ({args.tag})")
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved plot: {png_path}")
    print(f"Saved diff: {diff_png}")


if __name__ == "__main__":
    main()
