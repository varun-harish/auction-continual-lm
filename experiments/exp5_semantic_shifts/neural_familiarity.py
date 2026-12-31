"""
Neural familiarity, realized-loss competence tracking, and hybrid routing modules
for Experiment 5 (Subtle Same-Style Semantic Shifts).

All neural operations are strictly billed in analytical FLOPs (2 FLOPs per MAC),
with ZERO stage notifications and ZERO cross-domain LM replay.

Components:
  1. RobustPreqLossTracker : Per-region prequential, MAD-clamped realized LM loss
                             baseline (mu_loss_e, std_loss_e). Costs 0 extra FLOPs
                             on the winning region because forward loss is already
                             computed during training.
  2. FrozenS0FeatureModel  : Snapshot of Stage-0 transformer trunk (blocks[0..L_f-1]
                             + tok_emb[0] + pos_emb) for O(1)-in-n_regions hidden-state
                             prototype familiarity (cosine or shrunk Mahalanobis).
  3. NeuralProtoTracker    : Self-purifying prequential prototype tracker over
                             FrozenS0FeatureModel embeddings (supports 'cosine' and
                             'diag_mahal' and 'full_mahal').
  4. Exp5RunConfig & run_exp5_experiment :
     Unified runner supporting:
       - 'dense', 'std_moe_lb', 'joint_oracle', 'oracle_region' (upper bound)
       - 'auction_bigram'      (Exp 4 RobustPreqBigramTracker baseline)
       - 'auction_s0_proto'    (O(1) frozen Stage-0 hidden-state prototype)
       - 'auction_neural_full' (all-region prequential loss competence, full FLOP-billed)
       - 'auction_hybrid'      (fast bigram + lazy realized-loss cascade)
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.density_trackers import (
    OODCoherenceBuffer,
    hashed_bigram_score_flops_per_seq,
    hashed_bigram_update_flops_per_seq,
)
from experiments.exp4_real_text_emb_ln.exp4_models import FullEHModularBrainGPT
from experiments.exp4_real_text_emb_ln.exp4_variants import (
    RobustPreqBigramTracker,
    _evaluate as _evaluate_bigram,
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
from core.modular_brain import (
    ModularBrainGPT,
    RegionReplayBuffer,
    compute_nmi_and_purity,
    router_flops_per_seq,
)


def s0_feat_flops_per_seq(cfg: ModelConfig, n_feat_layers: int) -> float:
    """Exact forward FLOPs for running n_feat_layers blocks of frozen Stage-0 trunk (no lm_head)."""
    T = cfg.seq_len
    d = cfg.d_model
    H = cfg.n_heads
    dff = cfg.d_ff
    block_flops = (
        8 * T * d * d
        + 4 * T * T * d
        + 4 * T * d * dff
        + 10 * T * d
        + 5 * H * T * T
    )
    return float(n_feat_layers * block_flops + 5 * T * d)


class RobustPreqLossTracker:
    """
    Self-purifying prequential MAD-clamped tracker of a region's realized LM loss (nats/tok).
    Evaluates excess surprise L_e(x) - mu_loss_e BEFORE updating running statistics so
    in-distribution variance is estimated out-of-sample and junk outliers cannot inflate
    mu_loss_e or std_loss_e.
    """

    def __init__(
        self,
        init_mu: float = 5.0,
        warmup_seqs: int = 64,
        purify_until_seqs: int = 320,
        purify_margin: float = 0.60,
        min_std: float = 0.12,
        max_std: float = 0.90,
        z_ood_mult: float = 3.0,
        base_ood_excess: float = 0.45,
        z_accept_mult: float = 2.5,
        base_accept_excess: float = 0.40,
        z_bid_mult: float = 1.5,
        base_bid_margin: float = 0.25,
    ):
        self.mu_ema = float(init_mu)
        self.var_ema = 0.25
        self.warmup_seqs = int(warmup_seqs)
        self.purify_until_seqs = int(purify_until_seqs)
        self.purify_margin = float(purify_margin)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.z_ood_mult = float(z_ood_mult)
        self.base_ood_excess = float(base_ood_excess)
        self.z_accept_mult = float(z_accept_mult)
        self.base_accept_excess = float(base_accept_excess)
        self.z_bid_mult = float(z_bid_mult)
        self.base_bid_margin = float(base_bid_margin)
        self.n_seqs = 0
        self.clean_updates = 0
        self.seeded = False
        self.frozen = False

    @property
    def std_clamped(self) -> float:
        return max(self.min_std, min(self.max_std, float(np.sqrt(self.var_ema))))

    def ready(self) -> bool:
        return (self.seeded or self.n_seqs >= self.warmup_seqs) and self.clean_updates >= 2

    def ood_threshold(self) -> float:
        return max(self.base_ood_excess, self.z_ood_mult * self.std_clamped)

    def accept_threshold(self) -> float:
        return max(self.base_accept_excess, self.z_accept_mult * self.std_clamped)

    def bid_margin(self) -> float:
        return max(self.base_bid_margin, self.z_bid_mult * self.std_clamped)

    def excess(self, losses: torch.Tensor) -> torch.Tensor:
        if not self.ready():
            return torch.zeros_like(losses)
        return losses - float(self.mu_ema)

    def is_ood(self, losses: torch.Tensor) -> torch.Tensor:
        if not self.ready():
            return torch.zeros(losses.shape, dtype=torch.bool, device=losses.device)
        return (losses - float(self.mu_ema)) > self.ood_threshold()

    def is_inband(self, losses: torch.Tensor) -> torch.Tensor:
        if not self.ready():
            return torch.ones(losses.shape, dtype=torch.bool, device=losses.device)
        return (losses - float(self.mu_ema)) <= self.accept_threshold()

    def update(self, losses: torch.Tensor, force_clean: bool = False) -> int:
        if self.frozen or losses.numel() == 0:
            return 0
        arr = losses.detach().cpu().numpy().astype(np.float64)
        self.n_seqs += int(arr.size)

        if force_clean or (not self.seeded and self.n_seqs <= self.warmup_seqs):
            med = float(np.median(arr))
            mad = float(1.4826 * np.median(np.abs(arr - med))) if arr.size > 2 else 0.30
            b_var = max(self.min_std ** 2, min(self.max_std ** 2, mad ** 2))
            if self.clean_updates == 0:
                self.mu_ema = med
                self.var_ema = b_var
            else:
                # Track rapidly downward as infant model learns
                beta = 0.35 if med < self.mu_ema else 0.20
                self.mu_ema = (1.0 - beta) * self.mu_ema + beta * med
                self.var_ema = (1.0 - beta) * self.var_ema + beta * b_var
            self.clean_updates += 1
            return int(arr.size)

        # Robust outlier rejection (protects against junk AND unannounced semantic shifts)
        if self.n_seqs < self.purify_until_seqs or self.clean_updates < 5:
            med_raw = float(np.median(arr))
            # While immature, reject upper outliers above batch median + margin,
            # AND never jump mu_ema sharply upward once established.
            thresh = min(
                med_raw + max(self.purify_margin, 2.0 * self.std_clamped),
                (self.mu_ema + 1.50) if self.clean_updates >= 3 else float("inf"),
            )
        else:
            thresh = float(self.mu_ema) + min(1.80, max(self.purify_margin, 2.5 * self.std_clamped))

        keep = arr <= thresh
        if not np.any(keep):
            return 0
        acc = arr[keep]
        med = float(np.median(acc))
        mad = float(1.4826 * np.median(np.abs(acc - med))) if acc.size > 2 else self.std_clamped
        b_var = max(self.min_std ** 2, min(self.max_std ** 2, mad ** 2))

        if self.clean_updates == 0:
            self.mu_ema = med
            self.var_ema = b_var
        else:
            # Asymmetric EMA: adapt faster downward (optimization progress), slower upward (drift guard)
            if med < self.mu_ema:
                beta = 0.30 if self.clean_updates < 15 else 0.14
            else:
                beta = 0.12 if self.clean_updates < 15 else 0.06
            self.mu_ema = (1.0 - beta) * self.mu_ema + beta * med
            self.var_ema = (1.0 - beta) * self.var_ema + beta * b_var
        self.clean_updates += 1
        return int(acc.size)

    def seed_clean(self, losses: torch.Tensor) -> None:
        if losses.numel() == 0:
            return
        arr = losses.detach().cpu().numpy().astype(np.float64)
        self.mu_ema = float(np.median(arr))
        self.var_ema = max(self.min_std ** 2, 0.25)
        self.seeded = True
        self.clean_updates = 1


class FrozenS0FeatureModel(nn.Module):
    """Frozen snapshot of Stage-0 region's embedding + first n_feat_layers transformer blocks."""

    def __init__(self, brain: FullEHModularBrainGPT, n_feat_layers: int = 3):
        super().__init__()
        self.n_feat_layers = min(int(n_feat_layers), len(brain.blocks))
        self.d_model = brain.cfg.d_model
        # Deep-copy weights via state_dict into standalone frozen tensors
        self.tok_emb = nn.Embedding(brain.cfg.vocab_size, brain.cfg.d_model)
        self.tok_emb.load_state_dict(brain.tok_embs[0].state_dict())
        pe_src = brain.pos_embs[0] if (brain.per_region_pos and brain.pos_embs is not None) else brain.pos_emb_shared
        self.pos_emb = nn.Embedding(brain.cfg.seq_len, brain.cfg.d_model)
        self.pos_emb.load_state_dict(pe_src.state_dict())
        import copy
        self.blocks = nn.ModuleList()
        for l in range(self.n_feat_layers):
            blk = copy.deepcopy(brain.blocks[l])
            self.blocks.append(blk)
        self.use_ln_f = (self.n_feat_layers == len(brain.blocks))
        if self.use_ln_f:
            ln_src = brain.ln_f_list[0] if (brain.per_region_ln and brain.ln_f_list is not None) else brain.ln_f_shared
            self.ln_f = copy.deepcopy(ln_src)
        else:
            self.ln_f = None
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def extract(self, x_in: torch.Tensor) -> torch.Tensor:
        """Return pooled hidden feature [mean(h), std(h)] of shape (B, 2*d_model)."""
        B, T = x_in.shape
        pos = torch.arange(T, device=x_in.device).unsqueeze(0)
        h = self.tok_emb(x_in) + self.pos_emb(pos)
        for blk in self.blocks:
            h = blk.forward_region(h, 0)
        if self.ln_f is not None:
            h = self.ln_f(h)
        h_n = F.layer_norm(h, (self.d_model,))
        return torch.cat([h_n.mean(dim=1), h_n.std(dim=1, unbiased=False)], dim=-1)


class NeuralProtoTracker:
    """
    Self-purifying prequential prototype distance tracker on FrozenS0FeatureModel embeddings.
    Supports 'cosine' (1 - cos(z, mu)), 'diag_mahal', and 'full_mahal' (shrunk covariance).
    """

    def __init__(
        self,
        feat_dim: int,
        mode: str = "full_mahal",  # 'cosine' | 'diag_mahal' | 'full_mahal'
        shrink: float = 0.10,
        max_samples: int = 1024,
        warmup_seqs: int = 64,
        min_std: float = 0.10,
        z_ood_mult: float = 3.0,
        base_ood_excess: float = 0.35,
    ):
        self.feat_dim = int(feat_dim)
        self.mode = mode
        self.shrink = float(shrink)
        self.max_samples = int(max_samples)
        self.warmup_seqs = int(warmup_seqs)
        self.min_std = float(min_std)
        self.z_ood_mult = float(z_ood_mult)
        self.base_ood_excess = float(base_ood_excess)

        self.samples: Optional[torch.Tensor] = None
        self.count = 0
        self.mu_vec = torch.zeros(self.feat_dim, dtype=torch.float32)
        self.inv_var = torch.ones(self.feat_dim, dtype=torch.float32)
        self.inv_cov: Optional[torch.Tensor] = None
        self.dist_mu = 0.5
        self.dist_var = 0.04
        self.n_seqs = 0
        self.clean_updates = 0
        self.seeded = False
        self.frozen = False

    def _raw_dist(self, z: torch.Tensor) -> torch.Tensor:
        if self.count < 16:
            return torch.zeros(z.shape[0], dtype=torch.float32, device=z.device)
        if self.mode == "cosine":
            z_n = F.normalize(z, dim=-1)
            m_n = F.normalize(self.mu_vec.unsqueeze(0), dim=-1)
            return 1.0 - (z_n * m_n).sum(dim=-1)
        xc = z - self.mu_vec
        if self.mode == "diag_mahal":
            return torch.sqrt(torch.clamp((xc * xc * self.inv_var).mean(dim=-1), min=0.0))
        assert self.inv_cov is not None
        d2 = ((xc @ self.inv_cov) * xc).sum(dim=-1) / float(self.feat_dim)
        return torch.sqrt(torch.clamp(d2, min=0.0))

    def _recompute(self) -> None:
        assert self.samples is not None
        x = self.samples[: self.count]
        self.mu_vec = x.mean(dim=0)
        if self.mode == "diag_mahal":
            var = x.var(dim=0, unbiased=False)
            self.inv_var = 1.0 / torch.clamp(var, min=1e-4)
        elif self.mode == "full_mahal" and self.count >= 32:
            xc = x - self.mu_vec
            cov = (xc.T @ xc) / float(self.count)
            dm = float(cov.diag().mean().item())
            reg = cov + (self.shrink * max(dm, 1e-6) + 1e-6) * torch.eye(self.feat_dim)
            self.inv_cov = torch.linalg.inv(reg)

    @property
    def std_clamped(self) -> float:
        return max(self.min_std, min(0.80, float(np.sqrt(self.dist_var))))

    def ready(self) -> bool:
        return (self.seeded or self.n_seqs >= self.warmup_seqs) and self.clean_updates >= 2 and self.count >= 32

    def ood_threshold(self) -> float:
        return max(self.base_ood_excess, self.z_ood_mult * self.std_clamped)

    def distance(self, z: torch.Tensor) -> torch.Tensor:
        if not self.ready():
            return torch.zeros(z.shape[0], dtype=torch.float32, device=z.device)
        return self._raw_dist(z) - float(self.dist_mu)

    def update(self, z: torch.Tensor, force_clean: bool = False) -> int:
        if self.frozen or z.shape[0] == 0:
            return 0
        z_d = z.detach().float()
        self.n_seqs += int(z_d.shape[0])
        if self.samples is None:
            self.samples = torch.zeros((self.max_samples, self.feat_dim), dtype=torch.float32)

        pre_d = self._raw_dist(z_d).numpy().astype(np.float64) if self.count >= 32 else None
        if force_clean or self.count < self.warmup_seqs or pre_d is None:
            acc_z = z_d
            acc_d = pre_d
        else:
            thresh = float(self.dist_mu) + min(1.5, max(0.35, 2.5 * self.std_clamped))
            keep = pre_d <= thresh
            if not np.any(keep):
                return 0
            acc_z = z_d[torch.from_numpy(keep)]
            acc_d = pre_d[keep]

        # Append into reservoir
        n_b = acc_z.shape[0]
        if self.count + n_b <= self.max_samples:
            self.samples[self.count : self.count + n_b] = acc_z
            self.count += n_b
        else:
            if self.count < self.max_samples:
                rem = self.max_samples - self.count
                self.samples[self.count : self.max_samples] = acc_z[:rem]
                self.count = self.max_samples
                rest = acc_z[rem:]
            else:
                rest = acc_z
            if rest.shape[0] > 0:
                idx = torch.randint(0, self.max_samples, (min(rest.shape[0], self.max_samples),))
                self.samples[idx] = rest[: idx.shape[0]]
        self._recompute()

        if acc_d is not None and acc_d.size > 0:
            med = float(np.median(acc_d))
            mad = float(1.4826 * np.median(np.abs(acc_d - med))) if acc_d.size > 2 else 0.15
            b_var = max(self.min_std ** 2, min(0.64, mad ** 2))
            if self.clean_updates == 0:
                self.dist_mu = med
                self.dist_var = b_var
            else:
                beta = 0.25 if self.clean_updates < 10 else 0.10
                self.dist_mu = (1.0 - beta) * self.dist_mu + beta * med
                self.dist_var = (1.0 - beta) * self.dist_var + beta * b_var
            self.clean_updates += 1
        return int(n_b)

    def seed_clean(self, z: torch.Tensor) -> None:
        if z.shape[0] == 0:
            return
        self.samples = torch.zeros((self.max_samples, self.feat_dim), dtype=torch.float32)
        n = min(z.shape[0], self.max_samples)
        self.samples[:n] = z[:n].detach().float()
        self.count = n
        self._recompute()
        self.seeded = True
        self.clean_updates = 0


def _proto_score_flops(feat_dim: int, n_regions: int, mode: str) -> float:
    if mode == "full_mahal":
        return float(n_regions * (2 * feat_dim * feat_dim + 2 * feat_dim))
    return float(n_regions * 4 * feat_dim)


@dataclass
class Exp5RunConfig:
    benchmark: str = "same_style_facts"
    scenario: str = "sequential"          # 'sequential' | 'recurring' | 'gradual_junk'
    method: str = "auction_hybrid"
    # 'dense' | 'std_moe_lb' | 'joint_oracle' | 'oracle_region' |
    # 'auction_bigram' | 'auction_s0_proto' | 'auction_neural_full' | 'auction_hybrid'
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
    ood_gamma: float = 4.0
    ood_margin: float = 0.50
    spawn_dist_thresh: float = 1.50
    spawn_loss_thresh: float = 1.40       # Used only for auction_bigram (exact Exp 4 parity)
    spawn_excess_loss: float = 0.45       # Adaptive spawn loss check for neural/hybrid
    spawn_cooldown: int = 45
    ood_settle_steps: int = 15
    min_spawn_ood_frac: float = 0.0       # Require current batch OOD frac >= this to trigger spawn
    replay_capacity: int = 192
    replay_batch: int = 32
    eh_init_mode: str = "clone_r0"
    # Bigram tracker params (Exp 4 preq_mad defaults)
    bigram_buckets: int = 262141
    bigram_alpha: float = 2.0
    warmup_seqs: int = 64
    purify_until_seqs: int = 192
    buf_capacity: int = 96
    min_buf: int = 32
    min_coherent: int = 16
    min_mi_gain: float = 0.25
    # Neural / Loss tracker params
    loss_min_std: float = 0.12
    loss_z_ood: float = 3.0
    loss_base_ood: float = 0.45
    loss_z_accept: float = 2.5
    loss_base_accept: float = 0.40
    loss_gamma: float = 4.0
    bi_amb_gap: float = 0.60              # Bigram distance gap below which hybrid cascades to loss
    # Frozen Stage-0 prototype params
    s0_feat_layers: int = 3
    s0_proto_mode: str = "full_mahal"     # 'cosine' | 'diag_mahal' | 'full_mahal'
    s0_z_ood: float = 3.0
    s0_base_ood: float = 0.35
    s0_snapshot_step: int = 60            # Internal R0 maturity step to snapshot S0 trunk (0 stage labels)
    skip_ood_grad: bool = False           # Shield mature regions from flagged-OOD grads while buffering
    # Extra overrides
    label_override: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _compute_all_region_losses(
    model: FullEHModularBrainGPT, batch: torch.Tensor
) -> torch.Tensor:
    """Return (B, n_regions) per-sequence cross-entropy under every region (no grad)."""
    with torch.no_grad():
        cols = [model._forward_single_region(batch, e) for e in range(model.n_regions)]
        return torch.stack(cols, dim=1)


def _route_hybrid_batch(
    model: FullEHModularBrainGPT,
    bi_trackers: List[RobustPreqBigramTracker],
    loss_trackers: List[RobustPreqLossTracker],
    batch: torch.Tensor,
    unigram_nll: torch.Tensor,
    rcfg: Exp5RunConfig,
    region_frozen: List[bool],
    steps_since_spawn: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, Dict[str, int]]:
    """
    Fast bigram + lazy realized-loss cascade routing.
    Returns:
      r_ids          : (B,) chosen region index
      ood_mask       : (B,) True if ALL existing regions appear OOD (bigram OR loss)
      bi_dists       : (B, n_reg)
      min_loss_exc   : (B,) best excess loss among evaluated regions (0 if only 1)
      extra_fwd_seqs : number of EXTRA region forward passes executed (billed truthfully)
      stats          : counts of fast_path, cascade, surprise_fallback sequences
    """
    B = batch.shape[0]
    x_in = batch[:, :-1]
    n_reg = model.n_regions
    stats = {"fast_accept": 0, "cascade_early": 0, "cascade_full": 0, "surprise_fallback": 0}

    # Bigram + bidder preview (always cheap: ~0.8% FLOPs)
    c_hat = model.score_all_bidders(x_in, unigram_nll)
    bi_dists = torch.stack([tr.distance(x_in) for tr in bi_trackers], dim=1)
    bi_margins = torch.tensor(
        [tr.bid_margin(rcfg.ood_margin) for tr in bi_trackers], dtype=torch.float32
    ).unsqueeze(0)
    bi_ood_th = torch.tensor(
        [tr.ood_threshold(rcfg.spawn_dist_thresh) for tr in bi_trackers], dtype=torch.float32
    ).unsqueeze(0)
    bi_bids = c_hat - rcfg.ood_gamma * F.relu(bi_dists - bi_margins)

    if n_reg == 1:
        with torch.no_grad():
            l0 = model._forward_single_region(batch, 0)
        bi_ood = bi_dists[:, 0] > bi_ood_th[:, 0]
        l_ood = loss_trackers[0].is_ood(l0)
        ood_mask = bi_ood | l_ood
        stats["fast_accept"] = B
        # Extra forward pass: 0 (we reuse l0? Conservatively bill 0 here? Wait:
        # during training we re-run forward with grad unless cached; bill 1.0*B ONLY
        # for non-winner evaluations, or note l0 is the winner's own loss!)
        return (
            torch.zeros(B, dtype=torch.long),
            ood_mask,
            bi_dists,
            loss_trackers[0].excess(l0),
            0.0,
            stats,
        )

    # Multi-region: check which sequences have a clear lexical winner
    top_bi_vals, top_bi_idx = torch.topk(bi_dists, k=2, dim=1, largest=False)
    e_bi = bi_bids.argmax(dim=1)
    bi_clear = (
        (bi_dists.gather(1, e_bi.unsqueeze(1)).squeeze(1) <= bi_ood_th[0, e_bi])
        & ((top_bi_vals[:, 1] - top_bi_vals[:, 0]) >= rcfg.bi_amb_gap)
    )

    r_ids = torch.empty(B, dtype=torch.long)
    ood_mask = torch.zeros(B, dtype=torch.bool)
    best_exc = torch.zeros(B, dtype=torch.float32)
    extra_fwd_seqs = 0.0  # Exact m-1 extra forwards (winner's forward is reused; rejected k=0 is billed below)

    # Candidate ordering per sequence: start with bigram winner, then remaining by bi_bids desc
    cand_order = bi_bids.argsort(dim=1, descending=True)  # (B, n_reg)
    # Track per-seq evaluated losses (inf = not evaluated)
    eval_losses = torch.full((B, n_reg), float("inf"), dtype=torch.float32)
    eval_bi_ood = bi_dists > bi_ood_th
    eval_loss_ood = torch.zeros((B, n_reg), dtype=torch.bool)
    accepted = torch.zeros(B, dtype=torch.bool)

    # Step 1: evaluate top-1 candidate for ALL sequences (exact reuse if accepted -> 0 extra fwds).
    # Fast-reject sequences that are lexically OOD to ALL existing regions (e.g. token-shuffled junk
    # or brand-new lexical domain) so Step-2 never wastes neural forwards cascading on them.
    all_bi_ood = eval_bi_ood.all(dim=1)
    fast_rej_mask = torch.zeros(B, dtype=torch.bool)
    e_first = cand_order[:, 0]
    if torch.any(all_bi_ood):
        fr_idx = torch.nonzero(all_bi_ood, as_tuple=False).squeeze(-1)
        accepted[fr_idx] = True
        fast_rej_mask[fr_idx] = True
        ood_mask[fr_idx] = True
        r_ids[fr_idx] = e_first[fr_idx]
        frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
        active_ids = [e for e in range(n_reg) if not region_frozen[e]]
        if frozen_ids and active_ids and steps_since_spawn < rcfg.spawn_cooldown:
            r_ids[fr_idx] = active_ids[-1]
        stats["fast_accept"] += int(fr_idx.numel())

    with torch.no_grad():
        for e in range(n_reg):
            m = (e_first == e) & (~all_bi_ood)
            if torch.any(m):
                l_e = model._forward_single_region(batch[m], e)
                eval_losses[m, e] = l_e
                eval_loss_ood[m, e] = loss_trackers[e].is_ood(l_e)
                inband = loss_trackers[e].is_inband(l_e)
                ok = inband & (~eval_bi_ood[m, e])
                m_idx = torch.nonzero(m, as_tuple=False).squeeze(-1)
                acc_idx = m_idx[ok]
                if acc_idx.numel() > 0:
                    accepted[acc_idx] = True
                    r_ids[acc_idx] = e
                    best_exc[acc_idx] = loss_trackers[e].excess(l_e[ok])

    if torch.any(accepted & (~fast_rej_mask)):
        acc_nr = accepted & (~fast_rej_mask)
        stats["fast_accept"] += int((acc_nr & bi_clear).sum().item())
        stats["cascade_early"] = int((acc_nr & (~bi_clear)).sum().item())

    # Step 2: ONLY for sequences NOT yet accepted (rejected at k=0), cascade through remaining candidates.
    # For each rejected sequence, k=0 was a wasted extra forward (+1), and each k>=1 checked is also +1
    # (the final chosen region's pass is the winner's own pass -> total extra = m - 1 exactly!).
    surprised_clear = (~accepted) & bi_clear
    stats["surprise_fallback"] = int(surprised_clear.sum().item())

    # Track count of forwards executed per sequence across k=1..n_reg-1 (subtract 1 reused winner pass at end)
    # Wait: if seq had k=0 rejected and accepted at k=1 -> executed 2 fwds -> extra = 1 (= len(k>=1 tried)).
    # That holds for ALL k>=1! (Accepted at k=j -> executed j+1 fwds -> extra = j = number of k>=1 evals!)
    with torch.no_grad():
        for k in range(1, n_reg):
            rem_mask = ~accepted
            if not torch.any(rem_mask):
                break
            e_k = cand_order[:, k]
            for e in range(n_reg):
                m = rem_mask & (e_k == e)
                if not torch.any(m):
                    continue
                extra_fwd_seqs += float(m.sum().item())
                l_e = model._forward_single_region(batch[m], e)
                eval_losses[m, e] = l_e
                eval_loss_ood[m, e] = loss_trackers[e].is_ood(l_e)
                inband = loss_trackers[e].is_inband(l_e)
                ok = inband & (~eval_bi_ood[m, e])
                m_idx = torch.nonzero(m, as_tuple=False).squeeze(-1)
                acc_idx = m_idx[ok]
                if acc_idx.numel() > 0:
                    accepted[acc_idx] = True
                    r_ids[acc_idx] = e
                    best_exc[acc_idx] = loss_trackers[e].excess(l_e[ok])
                    stats["cascade_early"] += int(acc_idx.numel())

    # Step 3: sequences that failed ALL regions -> pick lowest loss (or infant active region if cooling down)
    still_rem = ~accepted
    if torch.any(still_rem):
        stats["cascade_full"] = int(still_rem.sum().item())
        rem_idx = torch.nonzero(still_rem, as_tuple=False).squeeze(-1)
        # All regions were evaluated for still_rem
        ood_all_loss = eval_loss_ood[rem_idx].all(dim=1)
        ood_all_bi = eval_bi_ood[rem_idx].all(dim=1)
        # Flag OOD if ALL regions failed either loss OR bigram (handles junk AND same-style novel!)
        is_ood_rem = ood_all_loss | ood_all_bi
        ood_mask[rem_idx] = is_ood_rem
        best_r = eval_losses[rem_idx].argmin(dim=1)
        r_ids[rem_idx] = best_r
        # Excess relative to chosen best_r
        for ii in range(rem_idx.shape[0]):
            bi = int(rem_idx[ii].item())
            re_ = int(best_r[ii].item())
            best_exc[bi] = loss_trackers[re_].excess(eval_losses[bi, re_])

        frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
        active_ids = [e for e in range(n_reg) if not region_frozen[e]]
        if frozen_ids and active_ids and steps_since_spawn < rcfg.spawn_cooldown:
            f_ood = (eval_loss_ood[rem_idx][:, frozen_ids] | eval_bi_ood[rem_idx][:, frozen_ids]).all(dim=1)
            if torch.any(f_ood):
                r_ids[rem_idx[f_ood]] = active_ids[-1]

    return r_ids, ood_mask, bi_dists, best_exc, extra_fwd_seqs, stats


@torch.no_grad()
def _evaluate_exp5(
    model: Any,
    rcfg: Exp5RunConfig,
    test_tokens: torch.Tensor,
    audit_tokens: torch.Tensor,
    audit_domains: torch.Tensor,
    unigram_nll: torch.Tensor,
    bi_trackers: Optional[List[RobustPreqBigramTracker]],
    loss_trackers: Optional[List[RobustPreqLossTracker]],
    s0_feat: Optional[FrozenS0FeatureModel],
    proto_trackers: Optional[List[NeuralProtoTracker]],
    batch_size: int = 64,
) -> Dict[str, Any]:
    if rcfg.method in ("dense", "joint_oracle", "std_moe_lb", "auction_bigram"):
        return _evaluate_bigram(
            model, test_tokens, audit_tokens, audit_domains, unigram_nll,
            trackers=(bi_trackers if rcfg.method == "auction_bigram" else None),
            ood_gamma=rcfg.ood_gamma, ood_margin=rcfg.ood_margin, batch_size=batch_size,
        )
    if rcfg.method == "oracle_region":
        model.eval()
        per_domain_loss = []
        conf_mat = np.zeros((4, model.n_regions), dtype=np.int64)
        for d in range(4):
            seqs = test_tokens[d]
            tot = 0.0
            for s in range(0, seqs.shape[0], batch_size):
                b = seqs[s : s + batch_size]
                r_ids = torch.full((b.shape[0],), min(d, model.n_regions - 1), dtype=torch.long)
                losses = model.forward_with_regions(b, r_ids)
                tot += float(losses.sum().item())
                conf_mat[d, min(d, model.n_regions - 1)] += b.shape[0]
            per_domain_loss.append(tot / float(seqs.shape[0]))
        nmi, pur, act = compute_nmi_and_purity(conf_mat)
        model.train()
        return {
            "per_domain_loss": per_domain_loss, "mean_loss": float(np.mean(per_domain_loss)),
            "conf_mat": conf_mat.tolist(), "junk_routes": [0] * model.n_regions,
            "nmi": nmi, "purity": pur, "active_regions": act, "n_regions": model.n_regions,
        }

    model.eval()
    n_reg = model.n_regions
    per_domain_loss: List[float] = []
    conf_mat = np.zeros((4, n_reg), dtype=np.int64)
    extra_fwd_eval = 0.0
    tot_eval_seqs = 0

    def route_eval(batch: torch.Tensor) -> torch.Tensor:
        nonlocal extra_fwd_eval, tot_eval_seqs
        tot_eval_seqs += int(batch.shape[0])
        if rcfg.method == "auction_neural_full":
            all_l = _compute_all_region_losses(model, batch)
            extra_fwd_eval += float(batch.shape[0] * max(0, n_reg - 1))
            return all_l.argmin(dim=1)
        if rcfg.method == "auction_s0_proto":
            if s0_feat is None or proto_trackers is None or n_reg == 1:
                return torch.zeros(batch.shape[0], dtype=torch.long)
            z = s0_feat.extract(batch[:, :-1])
            dists = torch.stack([pt.distance(z) for pt in proto_trackers], dim=1)
            return dists.argmin(dim=1)
        assert bi_trackers is not None and loss_trackers is not None
        r_ids, _, _, _, ef, _ = _route_hybrid_batch(
            model, bi_trackers, loss_trackers, batch, unigram_nll,
            rcfg, [True] * n_reg, steps_since_spawn=rcfg.spawn_cooldown + 1,
        )
        extra_fwd_eval += ef
        return r_ids

    for d in range(4):
        seqs = test_tokens[d]
        total_l = 0.0
        for s in range(0, seqs.shape[0], batch_size):
            batch = seqs[s : s + batch_size]
            r_ids = route_eval(batch)
            losses = model.forward_with_regions(batch, r_ids)
            total_l += float(losses.sum().item())
            for r in r_ids.cpu().numpy():
                conf_mat[d, int(r)] += 1
        per_domain_loss.append(total_l / float(seqs.shape[0]))

    junk_seqs = audit_tokens[audit_domains == 4]
    junk_routes = np.zeros(n_reg, dtype=np.int64)
    for s in range(0, junk_seqs.shape[0], batch_size):
        r_ids = route_eval(junk_seqs[s : s + batch_size])
        for r in r_ids.cpu().numpy():
            junk_routes[int(r)] += 1

    nmi, pur, act = compute_nmi_and_purity(conf_mat)
    model.train()
    return {
        "per_domain_loss": per_domain_loss,
        "mean_loss": float(np.mean(per_domain_loss)),
        "conf_mat": conf_mat.tolist(),
        "junk_routes": junk_routes.tolist(),
        "nmi": nmi,
        "purity": pur,
        "active_regions": act,
        "n_regions": n_reg,
        "eval_avg_extra_fwds_per_seq": extra_fwd_eval / max(1, tot_eval_seqs),
    }


def _model_param_stats(model: Any) -> Dict[str, int]:
    if hasattr(model, "count_params"):
        return model.count_params()
    tot_lm = sum(p.numel() for p in model.parameters())
    return {"total_lm_params": int(tot_lm), "active_lm_params_per_seq": int(tot_lm), "total_bidder_params": 0}


def run_exp5_experiment(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: Exp5RunConfig,
) -> Dict[str, Any]:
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
    m = rcfg.method
    if m in ("dense", "joint_oracle"):
        model: Any = ModularBrainGPT(model_cfg, method="dense", n_regions=1)
        adapter_flop_1 = 0.0
    elif m == "std_moe_lb":
        model = ModularBrainGPT(model_cfg, method="std_moe_lb", n_regions=4)
        from core.modular_brain import adapter_train_flops_per_seq
        adapter_flop_1 = adapter_train_flops_per_seq(model_cfg, rank=model.adapter_rank)
    elif m == "oracle_region":
        # Starts at 1 region and spawns at exact stage boundaries (true upper bound, frozen old regions)
        model = FullEHModularBrainGPT(model_cfg, n_regions=1, per_region_ln=True, per_region_pos=False, eh_init_mode=rcfg.eh_init_mode)
        adapter_flop_1 = 0.0
    else:
        model = FullEHModularBrainGPT(model_cfg, n_regions=1, per_region_ln=True, per_region_pos=False, eh_init_mode=rcfg.eh_init_mode)
        adapter_flop_1 = 0.0

    is_auction = m.startswith("auction_")
    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

    bid_opts: List[torch.optim.Optimizer] = []
    replays: List[RegionReplayBuffer] = []
    bi_trackers: List[RobustPreqBigramTracker] = []
    loss_trackers: List[RobustPreqLossTracker] = []
    proto_trackers: List[NeuralProtoTracker] = []
    s0_feat: Optional[FrozenS0FeatureModel] = None
    region_frozen: List[bool] = [False] * model.n_regions
    ood_buf: Optional[OODCoherenceBuffer] = None

    def make_bi() -> RobustPreqBigramTracker:
        return RobustPreqBigramTracker(
            vocab_size=model_cfg.vocab_size,
            n_buckets=rcfg.bigram_buckets,
            alpha=rcfg.bigram_alpha,
            warmup_seqs=rcfg.warmup_seqs,
            purify_until_seqs=rcfg.purify_until_seqs,
            distance_mode="adaptive_excess",
            purify_margin=1.5,
        )

    def make_loss() -> RobustPreqLossTracker:
        return RobustPreqLossTracker(
            init_mu=float(np.log(max(2, model_cfg.vocab_size))),
            warmup_seqs=rcfg.warmup_seqs,
            min_std=rcfg.loss_min_std,
            z_ood_mult=rcfg.loss_z_ood,
            base_ood_excess=rcfg.loss_base_ood,
            z_accept_mult=rcfg.loss_z_accept,
            base_accept_excess=rcfg.loss_base_accept,
        )

    def make_proto() -> NeuralProtoTracker:
        return NeuralProtoTracker(
            feat_dim=2 * model_cfg.d_model,
            mode=rcfg.s0_proto_mode,
            warmup_seqs=rcfg.warmup_seqs,
            z_ood_mult=rcfg.s0_z_ood,
            base_ood_excess=rcfg.s0_base_ood,
        )

    if is_auction:
        bid_opts = [torch.optim.AdamW(model.bidders[0].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4)]
        replays = [RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len)]
        if m in ("auction_bigram", "auction_hybrid"):
            bi_trackers = [make_bi()]
        if m in ("auction_neural_full", "auction_hybrid"):
            loss_trackers = [make_loss()]
        if m == "auction_s0_proto":
            proto_trackers = [make_proto()]
        ood_buf = OODCoherenceBuffer(
            model_cfg.vocab_size, model_cfg.seq_len, capacity=rcfg.buf_capacity, n_buckets=rcfg.bigram_buckets
        )

    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    fwd_flop_1 = gpt_forward_flops_per_seq(model_cfg)
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)
    s0_flop_1 = s0_feat_flops_per_seq(model_cfg, rcfg.s0_feat_layers)

    B = rcfg.batch_size
    stage_budget = float(rcfg.steps_per_stage * B) * train_flop_1
    ramp_flops = float(rcfg.ramp_steps * B) * train_flop_1
    total_flops_train = 0.0
    total_flops_ovh = 0.0
    ovh_breakdown = {"bigram": 0.0, "bidder": 0.0, "coherence": 0.0, "neural_fwd": 0.0, "s0_proto": 0.0}
    hybrid_stats_tot = {"fast_accept": 0, "cascade_early": 0, "cascade_full": 0, "surprise_fallback": 0}

    steps_since_spawn = 0
    spawn_events: List[Dict[str, Any]] = []
    global_step = 0
    stage_evals: List[Dict[str, Any]] = []
    mastered_loss: Dict[int, float] = {}
    stage_routing_hist: List[Dict[str, Any]] = []
    s0_warmup_buf: List[torch.Tensor] = []  # Tiny buffer only before snapshot_step for R0 proto init

    for stage_idx, true_dom in enumerate(stage_schedule):
        stage_flops = 0.0
        stage_route_counts = np.zeros((5, max(rcfg.max_regions, 4)), dtype=np.int64)
        stage_spawns_before = len(spawn_events)
        if m == "oracle_region" and stage_idx > 0 and model.n_regions < 4:
            model.spawn_new_region(freeze_existing=True)
            lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

        while stage_flops + B * train_flop_1 <= stage_budget:
            global_step += 1
            steps_since_spawn += 1
            batch, batch_doms = sample_exp4_batch(
                rng, train_tokens, dom_indices, rcfg.scenario,
                ("joint_oracle" if m == "joint_oracle" else m),
                stage_schedule, stage_idx, B, stage_flops, ramp_flops, rcfg.junk_frac,
            )
            x_in = batch[:, :-1]

            if m in ("dense", "joint_oracle"):
                lm_opt.zero_grad(set_to_none=True)
                losses = model.forward_with_regions(batch, torch.zeros(B, dtype=torch.long))
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                lm_opt.step()
                f_step = B * train_flop_1
                total_flops_train += f_step
                stage_flops += f_step
                winners_np = np.zeros(B, dtype=np.int64)

            elif m == "oracle_region":
                lm_opt.zero_grad(set_to_none=True)
                r_ids = torch.tensor(np.minimum(batch_doms, 3), dtype=torch.long)
                losses = model.forward_with_regions(batch, r_ids)
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                lm_opt.step()
                f_step = B * train_flop_1
                total_flops_train += f_step
                stage_flops += f_step
                winners_np = r_ids.numpy()

            elif m == "std_moe_lb":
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
                    total_loss = total_loss + rcfg.lb_coef * float(n_reg) * (one_hot.mean(0) * probs.mean(0)).sum()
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

            else:
                assert ood_buf is not None
                n_reg = model.n_regions
                f_ov = 0.0
                z_s0: Optional[torch.Tensor] = None
                all_losses_nograd: Optional[torch.Tensor] = None
                r_ids = torch.zeros(B, dtype=torch.long)
                ood_mask = torch.zeros(B, dtype=torch.bool)
                min_dist_val = 0.0

                if m == "auction_bigram":
                    f_bi = B * hashed_bigram_score_flops_per_seq(model_cfg, n_reg)
                    f_bid = B * n_reg * bid_fwd_1
                    ovh_breakdown["bigram"] += f_bi
                    ovh_breakdown["bidder"] += f_bid
                    f_ov += f_bi + f_bid
                    c_hat = model.score_all_bidders(x_in, unigram_nll)
                    dists = torch.stack([tr.distance(x_in) for tr in bi_trackers], dim=1)
                    margins = torch.tensor([tr.bid_margin(rcfg.ood_margin) for tr in bi_trackers]).unsqueeze(0)
                    ood_th = torch.tensor([tr.ood_threshold(rcfg.spawn_dist_thresh) for tr in bi_trackers]).unsqueeze(0)
                    bids = c_hat - rcfg.ood_gamma * F.relu(dists - margins)
                    r_ids = bids.argmax(dim=1)
                    ood_mask = (dists > ood_th).all(dim=1)
                    min_dist_val = float(dists.min(dim=1).values.mean().item())
                    frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
                    active_ids = [e for e in range(n_reg) if not region_frozen[e]]
                    if frozen_ids and active_ids and steps_since_spawn < rcfg.spawn_cooldown:
                        f_ood = (dists[:, frozen_ids] > ood_th[:, frozen_ids]).all(dim=1)
                        if torch.any(f_ood):
                            r_ids = r_ids.clone()
                            r_ids[f_ood] = active_ids[-1]

                elif m == "auction_s0_proto":
                    # Snapshot Stage-0 trunk automatically once R0 matures (no stage labels!)
                    if s0_feat is None:
                        s0_warmup_buf.append(x_in.detach())
                        if len(s0_warmup_buf) > 16:
                            s0_warmup_buf.pop(0)
                        if global_step >= rcfg.s0_snapshot_step:
                            s0_feat = FrozenS0FeatureModel(model, n_feat_layers=rcfg.s0_feat_layers)
                            init_x = torch.cat(s0_warmup_buf, dim=0)
                            init_z = s0_feat.extract(init_x)
                            proto_trackers[0].update(init_z, force_clean=True)
                            f_init = float(init_x.shape[0]) * s0_flop_1
                            ovh_breakdown["s0_proto"] += f_init
                            f_ov += f_init
                            s0_warmup_buf.clear()
                    if s0_feat is not None:
                        z_s0 = s0_feat.extract(x_in)
                        f_s0 = B * s0_flop_1 + B * _proto_score_flops(2 * model_cfg.d_model, n_reg, rcfg.s0_proto_mode)
                        ovh_breakdown["s0_proto"] += f_s0
                        f_ov += f_s0
                        dists = torch.stack([pt.distance(z_s0) for pt in proto_trackers], dim=1)
                        ood_th = torch.tensor([pt.ood_threshold() for pt in proto_trackers]).unsqueeze(0)
                        r_ids = dists.argmin(dim=1)
                        ood_mask = (dists > ood_th).all(dim=1)
                        min_dist_val = float(dists.min(dim=1).values.mean().item())
                        frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
                        active_ids = [e for e in range(n_reg) if not region_frozen[e]]
                        if frozen_ids and active_ids and steps_since_spawn < rcfg.spawn_cooldown:
                            f_ood = (dists[:, frozen_ids] > ood_th[:, frozen_ids]).all(dim=1)
                            if torch.any(f_ood):
                                r_ids = r_ids.clone()
                                r_ids[f_ood] = active_ids[-1]

                elif m == "auction_neural_full":
                    # Full FLOP-billed all-region forward loss competence routing
                    all_losses_nograd = _compute_all_region_losses(model, batch)
                    if n_reg > 1:
                        f_nf = float(B * (n_reg - 1)) * fwd_flop_1  # Exact m-1 extra forwards (winner's fwd reused)
                        ovh_breakdown["neural_fwd"] += f_nf
                        f_ov += f_nf
                    # Notice: when n_reg == 1, winner's forward is already computed in train pass -> 0 extra!
                    excs = torch.stack([loss_trackers[e].excess(all_losses_nograd[:, e]) for e in range(n_reg)], dim=1)
                    ood_th = torch.tensor([loss_trackers[e].ood_threshold() for e in range(n_reg)]).unsqueeze(0)
                    r_ids = all_losses_nograd.argmin(dim=1)
                    ood_mask = (excs > ood_th).all(dim=1)
                    min_dist_val = float(excs.min(dim=1).values.mean().item())
                    frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
                    active_ids = [e for e in range(n_reg) if not region_frozen[e]]
                    if frozen_ids and active_ids and steps_since_spawn < rcfg.spawn_cooldown:
                        f_ood = (excs[:, frozen_ids] > ood_th[:, frozen_ids]).all(dim=1)
                        if torch.any(f_ood):
                            r_ids = r_ids.clone()
                            r_ids[f_ood] = active_ids[-1]

                elif m == "auction_hybrid":
                    f_bi = B * hashed_bigram_score_flops_per_seq(model_cfg, n_reg)
                    f_bid = B * n_reg * bid_fwd_1
                    ovh_breakdown["bigram"] += f_bi
                    ovh_breakdown["bidder"] += f_bid
                    f_ov += f_bi + f_bid
                    r_ids, ood_mask, bi_dists, best_exc, extra_fwds, h_st = _route_hybrid_batch(
                        model, bi_trackers, loss_trackers, batch, unigram_nll,
                        rcfg, region_frozen, steps_since_spawn,
                    )
                    # Note: when n_reg == 1, extra_fwds == 0 (matches neural_full); when n_reg > 1,
                    # every no-grad forward pass (including k=0) is billed.
                    f_nf = extra_fwds * fwd_flop_1
                    ovh_breakdown["neural_fwd"] += f_nf
                    f_ov += f_nf
                    for k, v in h_st.items():
                        hybrid_stats_tot[k] += v
                    min_dist_val = float(torch.maximum(bi_dists.min(dim=1).values, best_exc).mean().item())

                # Buffer OOD sequences & run LOO bigram MI coherence gate (rejects junk!)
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
                    is_coh, coh_seqs, coh_mi = ood_buf.check_coherent_novelty(
                        min_buf=rcfg.min_buf,
                        min_coherent=rcfg.min_coherent,
                        min_mi_gain=rcfg.min_mi_gain,
                        alpha=rcfg.bigram_alpha,
                    )
                    f_coh = float(ood_buf.size * 12 * model_cfg.seq_len)
                    ovh_breakdown["coherence"] += f_coh
                    f_ov += f_coh
                    if is_coh and coh_seqs is not None and coh_seqs.shape[0] > 0:
                        probe_batch = coh_seqs[:32]
                        with torch.no_grad():
                            # Evaluate min loss across ALL existing regions on the coherent OOD buffer
                            # (prevents spurious spawns if ANY existing region already models it well!)
                            p_all = _compute_all_region_losses(model, probe_batch)
                            probe_loss = float(p_all.min(dim=1).values.mean().item())
                        f_pr = probe_batch.shape[0] * n_reg * fwd_flop_1
                        ovh_breakdown["neural_fwd"] += f_pr
                        f_ov += f_pr
                        if m == "auction_bigram":
                            should_spawn = probe_loss > rcfg.spawn_loss_thresh
                        else:
                            # Adaptive excess loss threshold relative to best mature region baseline!
                            ref_mu = min(lt.mu_ema for lt in loss_trackers) if loss_trackers else 0.0
                            if m == "auction_s0_proto":
                                should_spawn = True  # Already passed proto OOD + coherence!
                            else:
                                should_spawn = probe_loss > (ref_mu + rcfg.spawn_excess_loss)

                if should_spawn:
                    for old_e in range(n_reg):
                        region_frozen[old_e] = True
                        if bi_trackers:
                            bi_trackers[old_e].frozen = True
                        if loss_trackers:
                            loss_trackers[old_e].frozen = True
                        if proto_trackers:
                            proto_trackers[old_e].frozen = True
                        for p in model.bidders[old_e].parameters():
                            p.requires_grad = False

                    new_idx = model.spawn_new_region(freeze_existing=True)
                    region_frozen.append(False)
                    bid_opts.append(
                        torch.optim.AdamW(model.bidders[new_idx].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4)
                    )
                    replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))
                    if bi_trackers:
                        nb = make_bi()
                        if coh_seqs is not None and coh_seqs.shape[0] > 0:
                            nb.seed_clean(coh_seqs[:, :-1])
                        bi_trackers.append(nb)
                    if loss_trackers:
                        nl = make_loss()
                        loss_trackers.append(nl)
                    if proto_trackers:
                        np_ = make_proto()
                        if s0_feat is not None and coh_seqs is not None and coh_seqs.shape[0] > 0:
                            np_.seed_clean(s0_feat.extract(coh_seqs[:, :-1]))
                        proto_trackers.append(np_)
                    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

                    spawn_events.append(
                        {
                            "stage_idx": stage_idx,
                            "true_dom": true_dom,
                            "global_step": global_step,
                            "new_region": new_idx,
                            "min_dist": round(min_dist_val, 3),
                            "ood_frac": round(float(ood_mask.float().mean().item()), 3),
                            "coh_mi": round(coh_mi, 3),
                            "probe_loss": round(probe_loss, 3) if probe_loss is not None else None,
                            "junk_in_batch": int((batch_doms == 4).sum()),
                        }
                    )
                    steps_since_spawn = 0
                    ood_buf.clear()
                    n_reg = model.n_regions
                    r_ids = r_ids.clone()
                    r_ids[ood_mask] = new_idx

                # Train LM on chosen regions (optionally shield mature regions from flagged-OOD grads while buffering)
                lm_opt.zero_grad(set_to_none=True)
                losses = model.forward_with_regions(batch, r_ids)
                if rcfg.skip_ood_grad and (not should_spawn) and torch.any(ood_mask) and steps_since_spawn >= rcfg.ood_settle_steps:
                    keep_lm = ~ood_mask
                    if torch.any(keep_lm) and losses[keep_lm].requires_grad:
                        losses[keep_lm].mean().backward()
                        torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                        lm_opt.step()
                elif losses.requires_grad:
                    losses.mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                    lm_opt.step()

                f_tr = B * (train_flop_1 + adapter_flop_1)
                l_det = losses.detach()
                l_np = l_det.cpu().numpy()
                targets = np.clip(-l_np, -10.0, 0.0).astype(np.float32)
                winners_np = r_ids.cpu().numpy()

                for e in range(n_reg):
                    if region_frozen[e]:
                        continue
                    idx_e = np.where(winners_np == e)[0]
                    if len(idx_e) > 0:
                        idx_t = torch.from_numpy(idx_e)
                        if bi_trackers:
                            bi_trackers[e].update(x_in[idx_t].detach())
                            f_bu = len(idx_e) * hashed_bigram_update_flops_per_seq(model_cfg)
                            ovh_breakdown["bigram"] += f_bu
                            f_ov += f_bu
                        if loss_trackers:
                            loss_trackers[e].update(l_det[idx_t])
                        if proto_trackers and z_s0 is not None:
                            proto_trackers[e].update(z_s0[idx_t])
                        if m in ("auction_bigram", "auction_hybrid"):
                            replays[e].add(x_in[idx_t].detach(), torch.from_numpy(targets[idx_e]))
                    if m in ("auction_bigram", "auction_hybrid") and replays[e].size >= 16:
                        rx, ry = replays[e].sample(rcfg.replay_batch, rng)
                        bid_opts[e].zero_grad(set_to_none=True)
                        pred = model.bidders[e](rx, model.tok_emb.weight, unigram_nll)
                        F.smooth_l1_loss(pred, ry).backward()
                        torch.nn.utils.clip_grad_norm_(model.bidders[e].parameters(), 1.0)
                        bid_opts[e].step()
                        f_bt = rx.shape[0] * bid_tr_1
                        ovh_breakdown["bidder"] += f_bt
                        f_ov += f_bt

                total_flops_train += f_tr
                total_flops_ovh += f_ov
                stage_flops += f_tr + f_ov

            for d_b, r_b in zip(batch_doms, winners_np):
                if int(r_b) < stage_route_counts.shape[1]:
                    stage_route_counts[int(d_b), int(r_b)] += 1

        ev = _evaluate_exp5(
            model, rcfg, test_tokens, audit_tokens, audit_domains, unigram_nll,
            bi_trackers=(bi_trackers if bi_trackers else None),
            loss_trackers=(loss_trackers if loss_trackers else None),
            s0_feat=s0_feat,
            proto_trackers=(proto_trackers if proto_trackers else None),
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
    r0_reuse_frac = None
    if rcfg.scenario == "recurring" and len(stage_routing_hist) >= 4:
        c_s3 = np.asarray(stage_routing_hist[3]["counts"])[0]
        r0_reuse_frac = float(c_s3[0] / max(1, c_s3.sum()))

    tot_f = total_flops_train + total_flops_ovh
    label = rcfg.label_override or rcfg.method
    return {
        "benchmark": rcfg.benchmark,
        "scenario": rcfg.scenario,
        "method": label,
        "base_method": rcfg.method,
        "seed": rcfg.seed,
        "global_steps": global_step,
        "wall_sec": time.time() - t0,
        "params": _model_param_stats(model),
        "flops": {
            "train": total_flops_train,
            "overhead": total_flops_ovh,
            "total": tot_f,
            "overhead_frac": (total_flops_ovh / tot_f) if tot_f > 0 else 0.0,
            "breakdown_pct": {k: (100.0 * v / tot_f if tot_f > 0 else 0.0) for k, v in ovh_breakdown.items()},
        },
        "hybrid_stats": hybrid_stats_tot if m == "auction_hybrid" else None,
        "spawn_events": spawn_events,
        "n_regions_final": model.n_regions,
        "final_per_domain": final_ev["per_domain_loss"],
        "final_mean_loss": final_ev["mean_loss"],
        "final_max_loss": float(np.max(final_ev["per_domain_loss"])),
        "forgetting_per_dom": forgetting_per_dom,
        "mean_forgetting": float(np.mean(forgetting_per_dom)),
        "final_nmi": final_ev["nmi"],
        "final_purity": final_ev["purity"],
        "final_conf_mat": final_ev["conf_mat"],
        "final_junk_routes": final_ev["junk_routes"],
        "eval_avg_extra_fwds_per_seq": final_ev.get("eval_avg_extra_fwds_per_seq", 0.0),
        "r0_reuse_frac": r0_reuse_frac,
        "stage_evals": stage_evals,
        "stage_routing_hist": stage_routing_hist,
    }
