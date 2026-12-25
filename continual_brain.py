"""
Zero-Replay Sequential Continual Scaling & Autonomous Market-Triggered Region Spawning.

Tests a 4-stage sequential curriculum (0% old-domain replay):
    Stage 0 (stories) -> Stage 1 (python) -> Stage 2 (math) -> Stage 3 (json_sql)

Compares 5 methods at exact equal total FLOPs:
  1. dense         : Standard SmallGPT trained sequentially (catastrophic forgetting baseline)
  2. std_moe_lb    : Switch MoE (E=4, linear router + LB loss) trained sequentially
  3. std_moe_spawn : Oracle-notified MoE (told exact stage boundaries to freeze old regions
                     and spawn a new region + rank-16 adapter, with trainable linear router)
  4. auction_moe   : Autonomous brain (starts at E=1, NEVER told stage boundaries; uses
                     embedded competence + Mahalanobis familiarity bidders to auto-detect
                     unserved niches, freeze mastered regions, and spawn new regions on demand)
  5. joint_oracle  : Upper-bound SmallGPT trained jointly on all 4 domains simultaneously
"""

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flops import (
    ModelConfig,
    attn_lora_train_flops_per_seq,
    bidder_forward_flops_per_seq,
    bidder_train_flops_per_seq,
    gpt_forward_flops_per_seq,
    gpt_train_flops_per_seq,
)
from modular_brain import (
    ModularBrainGPT,
    RegionReplayBuffer,
    adapter_train_flops_per_seq,
    compute_nmi_and_purity,
    router_flops_per_seq,
)


def compute_familiarity_features(
    tok_ids: torch.Tensor, ref_emb_unit: torch.Tensor
) -> torch.Tensor:
    """
    Deterministic, stationary 4*d feature vector capturing unigram + bigram syntax:
      [mean(e), std(e), mean(e_t * e_{t+1}), std(e_t * e_{t+1})]
    Cost: ~4 * T * d FLOPs (~0.05% of SmallGPT forward pass).
    """
    e = F.embedding(tok_ids, ref_emb_unit)  # (B, T, d)
    bi = e[:, :-1] * e[:, 1:]               # (B, T-1, d)
    return torch.cat(
        [
            e.mean(dim=1),
            e.std(dim=1, unbiased=False),
            bi.mean(dim=1),
            bi.std(dim=1, unbiased=False),
        ],
        dim=-1,
    )  # (B, 4*d)


def familiarity_flops_per_seq(cfg: ModelConfig, n_regions: int) -> float:
    T, d = cfg.seq_len, cfg.d_model
    feat_flops = 6 * T * d
    mahal_flops = n_regions * 3 * (4 * d)
    return float(feat_flops + mahal_flops)


class RegionFamiliarityTracker:
    """
    Per-region diagonal Gaussian tracker (running mean & variance of familiarity features).
    Frozen permanently alongside the region when a new region is spawned -> zero OOD drift.
    """

    def __init__(self, feat_dim: int):
        self.feat_dim = feat_dim
        self.count = 0
        self.mu = torch.zeros(feat_dim, dtype=torch.float32)
        self.m2 = torch.zeros(feat_dim, dtype=torch.float32)
        self.frozen = False

    @torch.no_grad()
    def update(self, feats: torch.Tensor) -> None:
        if self.frozen or feats.shape[0] == 0:
            return
        n_b = feats.shape[0]
        b_mean = feats.mean(dim=0)
        b_m2 = ((feats - b_mean) ** 2).sum(dim=0)
        if self.count == 0:
            self.mu.copy_(b_mean)
            self.m2.copy_(b_m2)
            self.count = n_b
        else:
            new_n = self.count + n_b
            delta = b_mean - self.mu
            self.mu.add_(delta * (n_b / float(new_n)))
            self.m2.add_(b_m2 + (delta ** 2) * (self.count * n_b / float(new_n)))
            self.count = new_n

    @torch.no_grad()
    def distance(self, feats: torch.Tensor) -> torch.Tensor:
        """Scale-normalized sqrt(mean squared Mahalanobis distance); ~0.8 in-dist, ~1.4-1.8 OOD."""
        if self.count < 8:
            return torch.full((feats.shape[0],), 0.8, dtype=torch.float32)
        var = self.m2 / float(max(1, self.count))
        var_safe = var + 0.1 * var.mean() + 1e-6
        d2 = ((feats - self.mu) ** 2 / var_safe).mean(dim=-1)
        return torch.sqrt(torch.clamp(d2, min=0.0))


@torch.no_grad()
def score_auction_bids(
    model: ModularBrainGPT,
    trackers: List[RegionFamiliarityTracker],
    ref_emb_unit: torch.Tensor,
    x_in: torch.Tensor,
    unigram_nll: torch.Tensor,
    ood_gamma: float = 4.0,
    ood_margin: float = 1.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute self-contained per-region bids (B, E):
      bid_e(x) = c_hat_e(x) - ood_gamma * relu(d_mahal_e(x) - ood_margin)
    Returns: (bids (B, E), c_hat (B, E), dists (B, E)).
    """
    c_hat = model.score_all_bidders(x_in, unigram_nll)  # (B, E)
    feats = compute_familiarity_features(x_in, ref_emb_unit)  # (B, 4*d)
    dists = torch.stack([tr.distance(feats) for tr in trackers], dim=1)  # (B, E)
    penalty = ood_gamma * F.relu(dists - ood_margin)
    bids = c_hat - penalty
    return bids, c_hat, dists


@torch.no_grad()
def evaluate_continual(
    model: ModularBrainGPT,
    test_tokens: torch.Tensor,
    unigram_nll: torch.Tensor,
    trackers: Optional[List[RegionFamiliarityTracker]] = None,
    ref_emb_unit: Optional[torch.Tensor] = None,
    ood_gamma: float = 4.0,
    ood_margin: float = 1.05,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Evaluate per-domain test loss across all 4 domains + domain-to-region confusion matrix."""
    model.eval()
    n_reg = model.n_regions
    per_domain_loss: List[float] = []
    conf_mat = np.zeros((4, n_reg), dtype=np.int64)

    for d in range(4):
        seqs = test_tokens[d]
        total_l = 0.0
        n_tot = seqs.shape[0]
        for s in range(0, n_tot, batch_size):
            batch = seqs[s : s + batch_size]
            B = batch.shape[0]
            if model.method == "dense":
                r_ids = torch.zeros(B, dtype=torch.long)
            elif model.method in ("std_moe", "std_moe_lb"):
                logits = model.router(batch[:, :-1], model.tok_emb.weight)
                r_ids = logits.argmax(dim=-1)
            elif model.method == "auction_moe":
                assert trackers is not None and ref_emb_unit is not None
                bids, _, _ = score_auction_bids(
                    model, trackers, ref_emb_unit, batch[:, :-1], unigram_nll,
                    ood_gamma=ood_gamma, ood_margin=ood_margin,
                )
                r_ids = bids.argmax(dim=-1)
            else:
                raise ValueError(model.method)

            losses = model.forward_with_regions(batch, r_ids)
            total_l += float(losses.sum().item())
            for r in r_ids.cpu().numpy():
                conf_mat[d, int(r)] += 1
        per_domain_loss.append(total_l / float(n_tot))

    nmi, purity, active = compute_nmi_and_purity(conf_mat)
    model.train()
    return {
        "per_domain_loss": per_domain_loss,
        "mean_loss": float(np.mean(per_domain_loss)),
        "conf_mat": conf_mat.tolist(),
        "nmi": nmi,
        "purity": purity,
        "active_regions": active,
        "n_regions": n_reg,
    }


@dataclass
class ContinualRunConfig:
    method: str                 # 'dense' | 'std_moe_lb' | 'std_moe_spawn' | 'auction_moe' | 'joint_oracle'
    seed: int = 0
    batch_size: int = 32
    steps_per_stage: int = 140  # Dense-equivalent steps per stage (4 stages -> 560 total)
    lr_lm: float = 3e-3
    lr_bidder: float = 4e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    lb_coef: float = 0.05
    max_regions: int = 6
    ood_gamma: float = 10.0
    ood_margin: float = 0.95
    spawn_dist_thresh: float = 1.15  # Auto-spawn when ALL existing regions are OOD (d_mahal > 1.15)
    spawn_bid_thresh: float = -1.8   # Reserve floor for infant-maturation routing
    spawn_loss_thresh: float = 2.0   # Confirmed by realized loss spike (prevents false spawns)
    spawn_cooldown: int = 45         # Infant maturation period for newly spawned region
    replay_capacity: int = 192
    replay_batch: int = 32
    attn_lora_rank: int = 0       # 0 = frozen shared attn only; >0 = per-region qkv+proj LoRA
    attn_lora_alpha: Optional[float] = None
    attn_lora_init: str = "normal"


def run_continual_experiment(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: ContinualRunConfig,
) -> Dict[str, Any]:
    """
    Run 4-stage zero-replay continual curriculum: d0 -> d1 -> d2 -> d3.
    Every method shares the exact same total FLOP budget (4 * steps_per_stage * B * train_flop_1).
    """
    t0 = time.time()
    torch.manual_seed(rcfg.seed)
    np.random.seed(rcfg.seed)
    rng = np.random.default_rng(rcfg.seed + 77777)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    unigram_nll = bundle["unigram_nll"]
    dom_indices = [np.where(train_domains == d)[0] for d in range(4)]

    def sample_stage(stage_idx: int, k: int) -> torch.Tensor:
        if rcfg.method == "joint_oracle":
            doms = rng.integers(0, 4, size=k)
            seqs = [train_tokens[dom_indices[d][rng.integers(0, len(dom_indices[d]))]] for d in doms]
            return torch.stack(seqs, dim=0)
        pool = dom_indices[stage_idx]
        idx = pool[rng.integers(0, len(pool), size=k)]
        return train_tokens[torch.from_numpy(idx)]

    # Build model
    if rcfg.method in ("dense", "joint_oracle"):
        model = ModularBrainGPT(model_cfg, method="dense", n_regions=1)
    elif rcfg.method == "std_moe_lb":
        model = ModularBrainGPT(
            model_cfg,
            method="std_moe_lb",
            n_regions=4,
            attn_lora_rank=rcfg.attn_lora_rank,
            attn_lora_alpha=rcfg.attn_lora_alpha,
            attn_lora_init=rcfg.attn_lora_init,
        )
    elif rcfg.method == "std_moe_spawn":
        model = ModularBrainGPT(
            model_cfg,
            method="std_moe_lb",
            n_regions=1,
            attn_lora_rank=rcfg.attn_lora_rank,
            attn_lora_alpha=rcfg.attn_lora_alpha,
            attn_lora_init=rcfg.attn_lora_init,
        )
    elif rcfg.method == "auction_moe":
        model = ModularBrainGPT(
            model_cfg,
            method="auction_moe",
            n_regions=1,
            attn_lora_rank=rcfg.attn_lora_rank,
            attn_lora_alpha=rcfg.attn_lora_alpha,
            attn_lora_init=rcfg.attn_lora_init,
        )
    else:
        raise ValueError(rcfg.method)

    # Fixed stationary unit-normalized random embedding basis for familiarity features
    # (100% deterministic and drift-free across all stages!)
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
    has_attn_scale = (
        rcfg.attn_lora_alpha is not None
        and model.attn_lora_rank > 0
        and (float(rcfg.attn_lora_alpha) / float(model.attn_lora_rank)) != 1.0
    )
    attn_lora_flop_1 = (
        attn_lora_train_flops_per_seq(
            model_cfg, rank=model.attn_lora_rank, has_scale=has_attn_scale
        )
        if model.method != "dense" and model.attn_lora_rank > 0
        else 0.0
    )
    step_train_flop_1 = train_flop_1 + adapter_flop_1 + attn_lora_flop_1
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)

    stage_budget = float(rcfg.steps_per_stage * rcfg.batch_size) * train_flop_1
    total_flops_train = 0.0
    total_flops_attn_lora = 0.0
    total_flops_ovh = 0.0

    # Autonomous spawn monitor state (for auction_moe; NEVER sees stage_idx!)
    steps_since_spawn = 0
    win_bid_ema = -0.8
    loss_ema_short = 1.0
    spawn_events: List[Dict[str, Any]] = []
    global_step = 0
    stage_evals: List[Dict[str, Any]] = []
    mastered_peak_loss: Dict[int, float] = {}  # Loss of domain s right after finishing stage s

    B = rcfg.batch_size

    for stage_idx in range(4):
        # Oracle-notified spawn for std_moe_spawn baseline ONLY (auction_moe is NOT told!)
        if rcfg.method == "std_moe_spawn" and stage_idx > 0:
            model.spawn_new_region(freeze_existing=True)
            lm_opt = torch.optim.AdamW(
                model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay
            )
            spawn_events.append({"stage": stage_idx, "global_step": global_step, "reason": "oracle_stage"})

        stage_flops = 0.0
        while stage_flops + B * step_train_flop_1 <= stage_budget:
            global_step += 1
            steps_since_spawn += 1
            batch = sample_stage(stage_idx, B)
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

            elif rcfg.method in ("std_moe_lb", "std_moe_spawn"):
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
                    lb_loss = float(n_reg) * (f_e * P_e).sum()
                    total_loss = total_loss + rcfg.lb_coef * lb_loss

                if total_loss.requires_grad:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                    lm_opt.step()
                f_attn = B * attn_lora_flop_1
                f_tr = B * step_train_flop_1
                f_ov = B * router_flops_per_seq(model_cfg, n_reg)
                total_flops_train += f_tr
                total_flops_attn_lora += f_attn
                total_flops_ovh += f_ov
                stage_flops += f_tr + f_ov

            elif rcfg.method == "auction_moe":
                n_reg = model.n_regions
                bids, _, dists = score_auction_bids(
                    model, trackers, ref_emb_unit, x_in, unigram_nll,
                    ood_gamma=rcfg.ood_gamma, ood_margin=rcfg.ood_margin,
                )
                f_ov = B * (n_reg * bid_fwd_1 + familiarity_flops_per_seq(model_cfg, n_reg))

                frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
                active_ids = [e for e in range(n_reg) if not region_frozen[e]]

                win_bids, r_ids = bids.max(dim=-1)  # (B,)
                min_dists, _ = dists.min(dim=-1)    # (B,) closest existing region distance
                mean_win_bid = float(win_bids.mean().item())
                mean_min_dist = float(min_dists.mean().item())

                # Infant maturation: while a newly spawned region is warming up, sequences
                # that are OOD for all frozen mature regions route to the nascent region.
                if frozen_ids and active_ids and steps_since_spawn < rcfg.spawn_cooldown:
                    frozen_min_d, _ = dists[:, frozen_ids].min(dim=-1)
                    ood_for_frozen = frozen_min_d > rcfg.spawn_dist_thresh
                    if torch.any(ood_for_frozen):
                        r_ids = r_ids.clone()
                        r_ids[ood_for_frozen] = active_ids[-1]

                # Autonomous market-triggered spawning BEFORE .backward():
                # Only triggers when ALL existing regions report OOD (mean_min_dist > 1.15)
                # AND realized loss spikes (so in-distribution learning never false-spawns).
                should_spawn = False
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
                            "true_stage": stage_idx,
                            "global_step": global_step,
                            "new_region": new_idx,
                            "min_dist": round(mean_min_dist, 3),
                            "win_bid": round(mean_win_bid, 3),
                            "probe_loss": round(probe_loss, 3),
                        }
                    )
                    steps_since_spawn = 0
                    r_ids = torch.full((B,), new_idx, dtype=torch.long)
                    n_reg = model.n_regions

                # Forward + backward on winning (unfrozen) regions
                lm_opt.zero_grad(set_to_none=True)
                losses = model.forward_with_regions(batch, r_ids)
                if losses.requires_grad:
                    losses.mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                    lm_opt.step()
                f_attn = B * attn_lora_flop_1
                f_tr = B * step_train_flop_1

                # Update unfrozen region(s)' familiarity tracker + competence bidder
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
                total_flops_attn_lora += f_attn
                total_flops_ovh += f_ov
                stage_flops += f_tr + f_ov

        # Evaluate at end of stage_idx across all 4 domains
        ev = evaluate_continual(
            model,
            test_tokens,
            unigram_nll,
            trackers=(trackers if rcfg.method == "auction_moe" else None),
            ref_emb_unit=(ref_emb_unit if rcfg.method == "auction_moe" else None),
            ood_gamma=rcfg.ood_gamma,
            ood_margin=rcfg.ood_margin,
        )
        ev["stage"] = stage_idx
        stage_evals.append(ev)
        mastered_peak_loss[stage_idx] = ev["per_domain_loss"][stage_idx]

    final_ev = stage_evals[-1]
    # Average forgetting across earlier stages 0, 1, 2 (final_loss - loss right after mastering)
    forgetting_per_stage = [
        final_ev["per_domain_loss"][s] - mastered_peak_loss[s] for s in range(3)
    ]
    mean_forgetting = float(np.mean(forgetting_per_stage))

    # Diagnostic: relative Frobenius norm of learned attention LoRA deltas ||B A|| / ||W||
    attn_lora_rel_norms: List[List[Dict[str, float]]] = []
    if model.attn_lora_rank > 0:
        with torch.no_grad():
            for blk in model.blocks:
                assert blk.attn_adapters is not None
                qkv_base = float(blk.attn.qkv.weight.norm().item()) + 1e-12
                proj_base = float(blk.attn.proj.weight.norm().item()) + 1e-12
                layer_norms = []
                for ad in blk.attn_adapters:
                    dqkv = ad.scale * (ad.qkv_b.weight @ ad.qkv_a.weight)
                    dproj = ad.scale * (ad.proj_b.weight @ ad.proj_a.weight)
                    layer_norms.append(
                        {
                            "qkv_rel": float(dqkv.norm().item()) / qkv_base,
                            "proj_rel": float(dproj.norm().item()) / proj_base,
                        }
                    )
                attn_lora_rel_norms.append(layer_norms)

    tot_f = total_flops_train + total_flops_ovh
    total_budget = 4.0 * stage_budget
    return {
        "method": rcfg.method,
        "attn_lora_rank": model.attn_lora_rank,
        "attn_lora_alpha": rcfg.attn_lora_alpha,
        "attn_lora_init": rcfg.attn_lora_init,
        "seed": rcfg.seed,
        "global_steps": global_step,
        "wall_sec": time.time() - t0,
        "flops": {
            "train": total_flops_train,
            "attn_lora": total_flops_attn_lora,
            "attn_lora_frac": (total_flops_attn_lora / tot_f) if tot_f > 0 else 0.0,
            "overhead": total_flops_ovh,
            "total": tot_f,
            "budget": total_budget,
            "budget_util": (tot_f / total_budget) if total_budget > 0 else 0.0,
            "overhead_frac": (total_flops_ovh / tot_f) if tot_f > 0 else 0.0,
        },
        "attn_lora_rel_norms": attn_lora_rel_norms,
        "spawn_events": spawn_events,
        "n_regions_final": model.n_regions,
        "final_per_domain": final_ev["per_domain_loss"],
        "final_mean_loss": final_ev["mean_loss"],
        "final_max_loss": float(np.max(final_ev["per_domain_loss"])),
        "forgetting_per_stage": forgetting_per_stage,
        "mean_forgetting": mean_forgetting,
        "final_nmi": final_ev["nmi"],
        "final_purity": final_ev["purity"],
        "final_conf_mat": final_ev["conf_mat"],
        "stage_evals": stage_evals,
    }
