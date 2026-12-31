"""
Unified Experiment 4 runner supporting:
  - Part A: Per-region full tok_emb + lm_head (+ per-region LN / pos_emb) at exact equal FLOPs
            on recurring, gradual_junk, and overlap_hard benchmarks vs adapter_r16, dense,
            std_moe_lb, and joint_oracle.
  - Part B: Real public-text multi-domain continual learning (sequential, recurring, gradual_junk)
            plus diagnostic knobs for HashedBigramTracker & OODCoherenceBuffer at V=2048-4096.

Strictly preserves existing Experiment 1-3 scripts untouched.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from core.density_trackers import (
    HashedBigramTracker,
    OODCoherenceBuffer,
    hashed_bigram_score_flops_per_seq,
    hashed_bigram_update_flops_per_seq,
)
from experiments.exp4_real_text_emb_ln.exp4_models import FullEHModularBrainGPT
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
    adapter_train_flops_per_seq,
    compute_nmi_and_purity,
    router_flops_per_seq,
)


@dataclass
class Exp4RunConfig:
    scenario: str = "recurring"      # 'sequential' | 'recurring' | 'gradual_junk' | 'overlap_hard'
    method: str = "auction_full_eh_ln"
    # Supported methods:
    #   'dense', 'std_moe_lb', 'joint_oracle',
    #   'auction_bigram_v2' (rank-16 adapter),
    #   'auction_full_eh', 'auction_full_eh_ln', 'auction_full_eh_ln_pos'
    #   (optionally with custom tracker/buffer kwargs via tracker_cfg)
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
    spawn_loss_thresh: float = 1.40
    spawn_cooldown: int = 45
    replay_capacity: int = 192
    replay_batch: int = 32
    eh_init_mode: str = "clone_r0"
    # Tracker / coherence buffer defaults (identical to Exp 2 messy_variants.py)
    bigram_buckets: int = 16381
    bigram_alpha: float = 2.0
    warmup_seqs: int = 64
    purify_until_seqs: int = 192
    buf_capacity: int = 96
    min_buf: int = 32
    min_coherent: int = 16
    min_mi_gain: float = 0.80
    min_spawn_ood_frac: float = 0.0       # Require current batch OOD fraction >= this to trigger spawn
    # Optional principled v3 tracker/buffer settings (disabled by default)
    tracker_type: str = "hashed_bigram"   # 'hashed_bigram' | 'exact_bigram' | 'z_bigram' | 'rel_bigram'
    use_mi_zscore: bool = False
    mi_ratio_thresh: float = 0.0          # If >0, also allow MI / H_uni > mi_ratio_thresh
    skip_junk_grad: bool = False
    # Optional per-region attention unfreeze or diagnostic knobs
    check_bitwise_freeze: bool = False
    label_override: Optional[str] = None
    # Exact stage-0 settle steps before buffering OOD
    ood_settle_steps: int = 15
    # Optional per-domain max step overrides for quick tests
    extra: Dict[str, Any] = field(default_factory=dict)


def build_exp4_schedule(scenario: str) -> List[int]:
    if scenario == "recurring":
        return [0, 1, 2, 0, 3]
    if scenario in ("sequential", "gradual_junk", "overlap_hard"):
        return [0, 1, 2, 3]
    raise ValueError(f"Unknown scenario: {scenario}")


def sample_exp4_batch(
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
        doms = np.full(batch_size, stage_schedule[stage_idx], dtype=np.int64)

    seqs = [train_tokens[dom_indices[int(d)][rng.integers(0, len(dom_indices[int(d)]))]] for d in doms]
    return torch.stack(seqs, dim=0), doms


class ExactBigramTracker:
    """
    Collision-free sparse bigram density tracker (dict-backed) for testing whether
    H=16381 hash collisions cause failure modes at V=2048-4096.
    Supports exact Dirichlet-smoothed NLL and optional relative/std-normalized distance.
    """

    def __init__(
        self,
        vocab_size: int,
        alpha: float = 2.0,
        warmup_seqs: int = 64,
        purify_until_seqs: int = 192,
        distance_mode: str = "excess",  # 'excess' | 'zscore' | 'rel'
        purify_margin: float = 1.5,
    ):
        self.vocab_size = int(vocab_size)
        self.alpha = float(alpha)
        self.warmup_seqs = int(warmup_seqs)
        self.purify_until_seqs = int(purify_until_seqs)
        self.distance_mode = distance_mode
        self.purify_margin = float(purify_margin)

        self.uni_counts = np.zeros(self.vocab_size, dtype=np.float64)
        self.prev_counts = np.zeros(self.vocab_size, dtype=np.float64)
        self.bi_counts: Dict[int, float] = {}
        self.total_tokens = 0.0
        self.n_seqs = 0
        self.mu_ema = 5.0
        self.var_ema = 0.25
        self.clean_updates = 0
        self.frozen = False

    def _raw_nll_np(self, x_np: np.ndarray) -> np.ndarray:
        B, T = x_np.shape
        if self.total_tokens < 64.0:
            return np.full(B, self.mu_ema, dtype=np.float32)
        u = x_np[:, :-1]
        v = x_np[:, 1:]
        keys = (u.astype(np.int64) * self.vocab_size) + v.astype(np.int64)
        bc = np.fromiter((self.bi_counts.get(int(k), 0.0) for k in keys.ravel()), dtype=np.float64, count=keys.size).reshape(B, T - 1)
        up_v = (self.uni_counts[v] + 0.5) / (self.total_tokens + 0.5 * self.vocab_size)
        p_bi = (bc + self.alpha * up_v) / (self.prev_counts[u] + self.alpha)
        return (-np.log(np.clip(p_bi, 1e-12, 1.0)).mean(axis=1)).astype(np.float32)

    @torch.no_grad()
    def nll(self, x_in: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(self._raw_nll_np(x_in.cpu().numpy()))

    @torch.no_grad()
    def distance(self, x_in: torch.Tensor) -> torch.Tensor:
        nll_vals = self._raw_nll_np(x_in.cpu().numpy())
        if self.n_seqs < self.warmup_seqs:
            return torch.zeros(x_in.shape[0], dtype=torch.float32)
        diff = nll_vals - float(self.mu_ema)
        if self.distance_mode == "zscore":
            std = max(0.25, float(np.sqrt(self.var_ema)))
            return torch.from_numpy(diff / std).float()
        if self.distance_mode == "rel":
            return torch.from_numpy(diff / max(1.0, float(self.mu_ema))).float()
        return torch.from_numpy(diff).float()

    def _add_counts(self, x_np: np.ndarray) -> None:
        if x_np.shape[0] == 0:
            return
        u = x_np[:, :-1].ravel()
        v = x_np[:, 1:].ravel()
        keys = (u.astype(np.int64) * self.vocab_size) + v.astype(np.int64)
        np.add.at(self.uni_counts, x_np.ravel(), 1.0)
        np.add.at(self.prev_counts, u, 1.0)
        uniq, cnts = np.unique(keys, return_counts=True)
        bc = self.bi_counts
        for k, c in zip(uniq.tolist(), cnts.tolist()):
            bc[k] = bc.get(k, 0.0) + float(c)
        self.total_tokens += float(x_np.size)
        self.n_seqs += int(x_np.shape[0])

    @torch.no_grad()
    def update(self, x_in: torch.Tensor, force_clean: bool = False) -> int:
        if self.frozen or x_in.shape[0] == 0:
            return 0
        x_np = x_in.cpu().numpy()
        if force_clean or self.n_seqs < self.warmup_seqs:
            self._add_counts(x_np)
            if self.n_seqs >= self.warmup_seqs:
                cur_nll = self._raw_nll_np(x_np)
                med = float(np.median(cur_nll))
                self.mu_ema = med
                self.var_ema = max(0.09, float(np.var(cur_nll[cur_nll <= med + self.purify_margin])))
                self.clean_updates = 1
            return int(x_np.shape[0])

        cur_nll = self._raw_nll_np(x_np)
        if self.n_seqs < self.purify_until_seqs or self.clean_updates < 3:
            thresh = float(np.median(cur_nll)) + self.purify_margin
        else:
            std = max(0.20, float(np.sqrt(self.var_ema)))
            thresh = float(self.mu_ema) + max(self.purify_margin, 3.0 * std)

        keep = cur_nll <= thresh
        if not np.any(keep):
            return 0
        acc_x = x_np[keep]
        self._add_counts(acc_x)
        acc_nll = self._raw_nll_np(acc_x)
        b_mu = float(acc_nll.mean())
        b_var = float(acc_nll.var())
        beta = 0.25 if self.clean_updates < 12 else 0.08
        self.mu_ema = (1.0 - beta) * self.mu_ema + beta * b_mu
        self.var_ema = (1.0 - beta) * self.var_ema + beta * max(0.04, b_var)
        self.clean_updates += 1
        return int(acc_x.shape[0])

    @torch.no_grad()
    def seed_clean(self, x_in: torch.Tensor) -> None:
        if x_in.shape[0] == 0:
            return
        x_np = x_in.cpu().numpy()
        self._add_counts(x_np)
        cur_nll = self._raw_nll_np(x_np)
        self.mu_ema = float(np.median(cur_nll))
        self.var_ema = 0.25
        self.clean_updates = 1


class AdaptiveBigramTracker(HashedBigramTracker):
    """HashedBigramTracker with optional z-score/relative excess and tunable purify margin."""

    def __init__(
        self,
        vocab_size: int,
        n_buckets: int = 16381,
        alpha: float = 2.0,
        warmup_seqs: int = 64,
        purify_until_seqs: int = 192,
        distance_mode: str = "excess",
        purify_margin: float = 1.5,
    ):
        super().__init__(
            vocab_size=vocab_size,
            n_buckets=n_buckets,
            alpha=alpha,
            warmup_seqs=warmup_seqs,
            purify_until_seqs=purify_until_seqs,
        )
        self.distance_mode = distance_mode
        self.purify_margin = float(purify_margin)

    @torch.no_grad()
    def distance(self, x_in: torch.Tensor) -> torch.Tensor:
        nll_vals = self._raw_nll_np(x_in.cpu().numpy())
        if self.n_seqs < self.warmup_seqs:
            return torch.zeros(x_in.shape[0], dtype=torch.float32)
        diff = nll_vals - float(self.mu_ema)
        if self.distance_mode == "zscore":
            std = max(0.25, float(np.sqrt(self.var_ema)))
            return torch.from_numpy(diff / std).float()
        if self.distance_mode == "rel":
            return torch.from_numpy(diff / max(1.0, float(self.mu_ema))).float()
        return torch.from_numpy(diff).float()

    @torch.no_grad()
    def update(self, x_in: torch.Tensor, force_clean: bool = False) -> int:
        if self.frozen or x_in.shape[0] == 0:
            return 0
        x_np = x_in.cpu().numpy()
        if force_clean or self.n_seqs < self.warmup_seqs:
            self._add_counts(x_np)
            if self.n_seqs >= self.warmup_seqs:
                cur_nll = self._raw_nll_np(x_np)
                med = float(np.median(cur_nll))
                self.mu_ema = med
                self.var_ema = max(0.09, float(np.var(cur_nll[cur_nll <= med + self.purify_margin])))
                self.clean_updates = 1
            return int(x_np.shape[0])

        cur_nll = self._raw_nll_np(x_np)
        if self.n_seqs < self.purify_until_seqs or self.clean_updates < 3:
            thresh = float(np.median(cur_nll)) + self.purify_margin
        else:
            std = max(0.20, float(np.sqrt(self.var_ema)))
            thresh = float(self.mu_ema) + max(self.purify_margin, 3.0 * std)

        keep = cur_nll <= thresh
        if not np.any(keep):
            return 0
        acc_x = x_np[keep]
        self._add_counts(acc_x)
        acc_nll = self._raw_nll_np(acc_x)
        b_mu = float(acc_nll.mean())
        b_var = float(acc_nll.var())
        beta = 0.25 if self.clean_updates < 12 else 0.08
        self.mu_ema = (1.0 - beta) * self.mu_ema + beta * b_mu
        self.var_ema = (1.0 - beta) * self.var_ema + beta * max(0.04, b_var)
        self.clean_updates += 1
        return int(acc_x.shape[0])


class PrequentialBigramTracker(HashedBigramTracker):
    """
    Out-of-sample (prequential) self-purifying hashed bigram density estimator.

    Fixes two real-text failure modes discovered in Experiment 4 diagnostics at V=2048:
      1. Evaluates NLL BEFORE calling _add_counts(acc_x) so mu_ema & var_ema estimate
         unbiased held-out NLL rather than optimistic in-sample NLL (which underestimates
         test NLL by 1.4-2.8 nats on sparse real-text bigrams).
      2. Supports large prime bucket tables (e.g. H=262141) to avoid catastrophic hash
         collisions (67%-87% at H=16381, V=2048) with zero extra compute FLOPs.
    """

    def __init__(
        self,
        vocab_size: int,
        n_buckets: int = 262141,
        alpha: float = 2.0,
        warmup_seqs: int = 64,
        purify_until_seqs: int = 192,
        distance_mode: str = "excess",  # 'excess' | 'zscore'
        purify_margin: float = 1.5,
        min_std: float = 0.35,
    ):
        super().__init__(
            vocab_size=vocab_size,
            n_buckets=n_buckets,
            alpha=alpha,
            warmup_seqs=warmup_seqs,
            purify_until_seqs=purify_until_seqs,
        )
        self.distance_mode = distance_mode
        self.purify_margin = float(purify_margin)
        self.min_std = float(min_std)
        self.mu_ema = float(np.log(max(2, vocab_size)))
        self.var_ema = 0.5
        self.preq_updates = 0
        self.seeded = False

    def ood_threshold(self, base_thresh: float, z_mult: float = 2.8) -> float:
        if self.distance_mode == "adaptive_excess":
            std = max(self.min_std, float(np.sqrt(self.var_ema)))
            return max(base_thresh, z_mult * std)
        return base_thresh

    def bid_margin(self, base_margin: float, z_mult: float = 1.5) -> float:
        if self.distance_mode == "adaptive_excess":
            std = max(self.min_std, float(np.sqrt(self.var_ema)))
            return max(base_margin, z_mult * std)
        return base_margin

    @torch.no_grad()
    def distance(self, x_in: torch.Tensor) -> torch.Tensor:
        nll_vals = self._raw_nll_np(x_in.cpu().numpy())
        if (not self.seeded and self.n_seqs < self.warmup_seqs) or self.preq_updates == 0:
            return torch.zeros(x_in.shape[0], dtype=torch.float32)
        diff = nll_vals - float(self.mu_ema)
        if self.distance_mode == "zscore":
            std = max(self.min_std, float(np.sqrt(self.var_ema)))
            return torch.from_numpy(diff / std).float()
        return torch.from_numpy(diff).float()

    @torch.no_grad()
    def update(self, x_in: torch.Tensor, force_clean: bool = False) -> int:
        if self.frozen or x_in.shape[0] == 0:
            return 0
        x_np = x_in.cpu().numpy()

        if force_clean or (not self.seeded and self.n_seqs < self.warmup_seqs):
            if self.total_tokens >= 64.0:
                pre_nll = self._raw_nll_np(x_np)
            else:
                pre_nll = None
            self._add_counts(x_np)
            if self.n_seqs >= self.warmup_seqs and pre_nll is not None:
                med = float(np.median(pre_nll))
                in_band = pre_nll[pre_nll <= med + self.purify_margin]
                self.mu_ema = med
                self.var_ema = max(self.min_std ** 2, float(np.var(in_band)) if in_band.size > 1 else 0.25)
                self.preq_updates = 1
                self.clean_updates = 1
            return int(x_np.shape[0])

        # Strictly prequential (out-of-sample) NLL evaluated BEFORE adding counts!
        cur_nll = self._raw_nll_np(x_np)
        if self.n_seqs < self.purify_until_seqs or self.preq_updates < 3:
            thresh = float(np.median(cur_nll)) + self.purify_margin
        else:
            std = max(self.min_std, float(np.sqrt(self.var_ema)))
            thresh = float(self.mu_ema) + max(self.purify_margin, 3.0 * std)

        keep = cur_nll <= thresh
        if not np.any(keep):
            return 0

        acc_x = x_np[keep]
        preq_nll = cur_nll[keep]
        self._add_counts(acc_x)

        b_mu = float(preq_nll.mean())
        b_var = float(preq_nll.var()) if preq_nll.size > 1 else float(self.var_ema)
        if self.preq_updates == 0:
            self.mu_ema = b_mu
            self.var_ema = max(self.min_std ** 2, b_var)
        else:
            beta = 0.25 if self.preq_updates < 12 else 0.10
            self.mu_ema = (1.0 - beta) * self.mu_ema + beta * b_mu
            self.var_ema = (1.0 - beta) * self.var_ema + beta * max(self.min_std ** 2, b_var)
        self.preq_updates += 1
        self.clean_updates += 1
        return int(acc_x.shape[0])

    @torch.no_grad()
    def seed_clean(self, x_in: torch.Tensor) -> None:
        if x_in.shape[0] == 0:
            return
        self._add_counts(x_in.cpu().numpy())
        # Mark seeded so the very next batch undergoes outlier rejection (never blindly
        # absorbs 20% junk into the infant region's counts or baseline variance!).
        self.seeded = True
        self.preq_updates = 0
        self.clean_updates = 0


class RobustPreqBigramTracker(PrequentialBigramTracker):
    """
    MAD-clamped variant of PrequentialBigramTracker that breaks the variance-inflation
    positive feedback loop observed on real-text gradual_junk (where mixed infant batches
    with 20% junk widened mean/var -> 3*std -> acc=32/32 forever).
    Uses median + 1.4826*MAD clamped to [min_std, 1.0] and caps purification margin <= 2.5 nats.
    """

    @torch.no_grad()
    def update(self, x_in: torch.Tensor, force_clean: bool = False) -> int:
        if self.frozen or x_in.shape[0] == 0:
            return 0
        x_np = x_in.cpu().numpy()

        if force_clean or (not self.seeded and self.n_seqs < self.warmup_seqs):
            pre_nll = self._raw_nll_np(x_np) if self.total_tokens >= 64.0 else None
            self._add_counts(x_np)
            if self.n_seqs >= self.warmup_seqs and pre_nll is not None:
                med = float(np.median(pre_nll))
                mad = float(1.4826 * np.median(np.abs(pre_nll - med)))
                self.mu_ema = med
                self.var_ema = max(self.min_std ** 2, min(1.0, mad ** 2))
                self.preq_updates = 1
                self.clean_updates = 1
            return int(x_np.shape[0])

        cur_nll = self._raw_nll_np(x_np)
        if self.n_seqs < 384 or self.preq_updates < 5:
            thresh = float(np.median(cur_nll)) + self.purify_margin
        else:
            std = max(self.min_std, min(1.0, float(np.sqrt(self.var_ema))))
            thresh = float(self.mu_ema) + min(2.5, max(self.purify_margin, 2.5 * std))

        keep = cur_nll <= thresh
        if not np.any(keep):
            return 0

        acc_x = x_np[keep]
        preq = cur_nll[keep]
        self._add_counts(acc_x)

        med = float(np.median(preq))
        mad = float(1.4826 * np.median(np.abs(preq - med))) if preq.size > 2 else float(np.sqrt(self.var_ema))
        b_var = max(self.min_std ** 2, min(1.0, mad ** 2))
        if self.preq_updates == 0:
            self.mu_ema = med
            self.var_ema = b_var
        else:
            beta = 0.25 if self.preq_updates < 12 else 0.10
            self.mu_ema = (1.0 - beta) * self.mu_ema + beta * med
            self.var_ema = (1.0 - beta) * self.var_ema + beta * b_var
        self.preq_updates += 1
        self.clean_updates += 1
        return int(acc_x.shape[0])


def _make_tracker(rcfg: Exp4RunConfig, vocab_size: int) -> Any:
    if rcfg.tracker_type == "preq_mad_bigram":
        return RobustPreqBigramTracker(
            vocab_size=vocab_size,
            n_buckets=rcfg.bigram_buckets,
            alpha=rcfg.bigram_alpha,
            warmup_seqs=rcfg.warmup_seqs,
            purify_until_seqs=rcfg.purify_until_seqs,
            distance_mode="adaptive_excess",
            purify_margin=float(rcfg.extra.get("purify_margin", 1.5)),
        )
    if rcfg.tracker_type == "preq_adapt_bigram":
        return PrequentialBigramTracker(
            vocab_size=vocab_size,
            n_buckets=rcfg.bigram_buckets,
            alpha=rcfg.bigram_alpha,
            warmup_seqs=rcfg.warmup_seqs,
            purify_until_seqs=rcfg.purify_until_seqs,
            distance_mode="adaptive_excess",
            purify_margin=float(rcfg.extra.get("purify_margin", 1.5)),
        )
    if rcfg.tracker_type == "preq_bigram":
        return PrequentialBigramTracker(
            vocab_size=vocab_size,
            n_buckets=rcfg.bigram_buckets,
            alpha=rcfg.bigram_alpha,
            warmup_seqs=rcfg.warmup_seqs,
            purify_until_seqs=rcfg.purify_until_seqs,
            distance_mode="excess",
            purify_margin=float(rcfg.extra.get("purify_margin", 1.5)),
        )
    if rcfg.tracker_type == "preq_z_bigram":
        return PrequentialBigramTracker(
            vocab_size=vocab_size,
            n_buckets=rcfg.bigram_buckets,
            alpha=rcfg.bigram_alpha,
            warmup_seqs=rcfg.warmup_seqs,
            purify_until_seqs=rcfg.purify_until_seqs,
            distance_mode="zscore",
            purify_margin=float(rcfg.extra.get("purify_margin", 1.5)),
        )
    if rcfg.tracker_type == "exact_bigram":
        return ExactBigramTracker(
            vocab_size=vocab_size,
            alpha=rcfg.bigram_alpha,
            warmup_seqs=rcfg.warmup_seqs,
            purify_until_seqs=rcfg.purify_until_seqs,
            distance_mode="excess",
        )
    if rcfg.tracker_type == "z_bigram":
        return AdaptiveBigramTracker(
            vocab_size=vocab_size,
            n_buckets=rcfg.bigram_buckets,
            alpha=rcfg.bigram_alpha,
            warmup_seqs=rcfg.warmup_seqs,
            purify_until_seqs=rcfg.purify_until_seqs,
            distance_mode="zscore",
            purify_margin=float(rcfg.extra.get("purify_margin", 1.5)),
        )
    if rcfg.tracker_type == "rel_bigram":
        return AdaptiveBigramTracker(
            vocab_size=vocab_size,
            n_buckets=rcfg.bigram_buckets,
            alpha=rcfg.bigram_alpha,
            warmup_seqs=rcfg.warmup_seqs,
            purify_until_seqs=rcfg.purify_until_seqs,
            distance_mode="rel",
            purify_margin=float(rcfg.extra.get("purify_margin", 1.5)),
        )
    return HashedBigramTracker(
        vocab_size=vocab_size,
        n_buckets=rcfg.bigram_buckets,
        alpha=rcfg.bigram_alpha,
        warmup_seqs=rcfg.warmup_seqs,
        purify_until_seqs=rcfg.purify_until_seqs,
    )


def _check_coherence_ext(
    ood_buf: OODCoherenceBuffer,
    min_buf: int,
    min_coherent: int,
    min_mi_gain: float,
    alpha: float,
    use_exact: bool = False,
) -> Tuple[bool, Optional[torch.Tensor], float]:
    """LOO bigram MI test; optionally collision-free (exact dict) for real-text diagnostics."""
    if not use_exact:
        return ood_buf.check_coherent_novelty(
            min_buf=min_buf,
            min_coherent=min_coherent,
            min_mi_gain=min_mi_gain,
            alpha=alpha,
        )
    if ood_buf.size < max(min_buf, min_coherent):
        return False, None, 0.0
    raw = ood_buf.buf[: ood_buf.size]
    seqs = raw[:, : ood_buf.seq_len]
    N, T = seqs.shape
    V = ood_buf.vocab_size
    u = seqs[:, :-1]
    v = seqs[:, 1:]
    keys = (u.astype(np.int64) * V) + v.astype(np.int64)

    tot_bi: Dict[int, float] = {}
    uniq_all, cnt_all = np.unique(keys, return_counts=True)
    for k, c in zip(uniq_all.tolist(), cnt_all.tolist()):
        tot_bi[k] = float(c)
    tot_u = np.bincount(u.ravel(), minlength=V).astype(np.float64)
    tot_v = np.bincount(v.ravel(), minlength=V).astype(np.float64)
    tot_pairs = float(N * (T - 1))

    gains = np.empty(N, dtype=np.float32)
    for i in range(N):
        su = np.bincount(u[i], minlength=V)
        sv = np.bincount(v[i], minlength=V)
        uk, uc = np.unique(keys[i], return_counts=True)
        local_map = {int(k): float(c) for k, c in zip(uk.tolist(), uc.tolist())}
        bh = np.fromiter(
            (max(0.0, tot_bi.get(int(k), 0.0) - local_map[int(k)]) for k in keys[i]),
            dtype=np.float64,
            count=T - 1,
        )
        bu = np.maximum(0.0, tot_u[u[i]] - su[u[i]])
        pv = (np.maximum(0.0, tot_v[v[i]] - sv[v[i]]) + 0.5) / (tot_pairs - float(T - 1) + 0.5 * V)
        p_bi = (bh + alpha * pv) / (bu + alpha)
        h_uni = -np.log(np.clip(pv, 1e-12, 1.0)).mean()
        h_bi = -np.log(np.clip(p_bi, 1e-12, 1.0)).mean()
        gains[i] = float(h_uni - h_bi)

    coh_mask = gains > min_mi_gain
    n_coh = int(coh_mask.sum())
    if n_coh >= min_coherent:
        out_w = ood_buf.seq_len + 1 if ood_buf._has_target else ood_buf.seq_len
        return True, torch.from_numpy(raw[coh_mask, :out_w].copy()).long(), float(gains[coh_mask].mean())
    return False, None, float(gains.mean())


def _build_model(model_cfg: ModelConfig, rcfg: Exp4RunConfig) -> Tuple[Any, float]:
    m = rcfg.method
    if m in ("dense", "joint_oracle"):
        return ModularBrainGPT(model_cfg, method="dense", n_regions=1), 0.0
    if m == "std_moe_lb":
        model = ModularBrainGPT(model_cfg, method="std_moe_lb", n_regions=4)
        return model, adapter_train_flops_per_seq(model_cfg, rank=model.adapter_rank)
    if m == "auction_bigram_v2":
        model = ModularBrainGPT(model_cfg, method="auction_moe", n_regions=1)
        return model, adapter_train_flops_per_seq(model_cfg, rank=model.adapter_rank)
    if m == "auction_full_eh":
        return FullEHModularBrainGPT(
            model_cfg, n_regions=1, per_region_ln=False, per_region_pos=False, eh_init_mode=rcfg.eh_init_mode
        ), 0.0
    if m == "auction_full_eh_ln":
        return FullEHModularBrainGPT(
            model_cfg, n_regions=1, per_region_ln=True, per_region_pos=False, eh_init_mode=rcfg.eh_init_mode
        ), 0.0
    if m == "auction_full_eh_ln_pos":
        return FullEHModularBrainGPT(
            model_cfg, n_regions=1, per_region_ln=True, per_region_pos=True, eh_init_mode=rcfg.eh_init_mode
        ), 0.0
    raise ValueError(f"Unknown method: {m}")


def _model_param_stats(model: Any) -> Dict[str, int]:
    if hasattr(model, "count_params"):
        return model.count_params()
    bid_ids = set()
    if getattr(model, "bidders", None) is not None:
        for b in model.bidders:
            for p in b.parameters():
                bid_ids.add(id(p))
    tot_lm = sum(p.numel() for p in model.parameters() if id(p) not in bid_ids)
    tot_bid = sum(p.numel() for p in model.bidders.parameters()) if getattr(model, "bidders", None) is not None else 0
    return {
        "total_lm_params": int(tot_lm),
        "active_lm_params_per_seq": int(tot_lm),  # dense/adapter upper bound
        "total_bidder_params": int(tot_bid),
    }


def _tracker_margins(trackers: List[Any], base_margin: float) -> torch.Tensor:
    vals = [
        tr.bid_margin(base_margin) if hasattr(tr, "bid_margin") else base_margin
        for tr in trackers
    ]
    return torch.tensor(vals, dtype=torch.float32).unsqueeze(0)


def _tracker_ood_thresholds(trackers: List[Any], base_thresh: float) -> torch.Tensor:
    vals = [
        tr.ood_threshold(base_thresh) if hasattr(tr, "ood_threshold") else base_thresh
        for tr in trackers
    ]
    return torch.tensor(vals, dtype=torch.float32).unsqueeze(0)


@torch.no_grad()
def _score_bids(
    model: Any,
    trackers: List[Any],
    x_in: torch.Tensor,
    unigram_nll: torch.Tensor,
    ood_gamma: float,
    ood_margin: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c_hat = model.score_all_bidders(x_in, unigram_nll)
    dists = torch.stack([tr.distance(x_in) for tr in trackers], dim=1)
    margins = _tracker_margins(trackers, ood_margin)
    penalty = ood_gamma * F.relu(dists - margins)
    return c_hat - penalty, c_hat, dists


@torch.no_grad()
def _evaluate(
    model: Any,
    test_tokens: torch.Tensor,
    audit_tokens: torch.Tensor,
    audit_domains: torch.Tensor,
    unigram_nll: torch.Tensor,
    trackers: Optional[List[Any]],
    ood_gamma: float,
    ood_margin: float,
    batch_size: int = 64,
) -> Dict[str, Any]:
    model.eval()
    n_reg = model.n_regions
    per_domain_loss: List[float] = []
    conf_mat = np.zeros((4, n_reg), dtype=np.int64)

    def route_batch(x_in: torch.Tensor) -> torch.Tensor:
        B = x_in.shape[0]
        if model.method == "dense":
            return torch.zeros(B, dtype=torch.long)
        if model.method in ("std_moe", "std_moe_lb"):
            return model.router(x_in, model.tok_emb.weight).argmax(dim=-1)
        assert trackers is not None
        bids, _, _ = _score_bids(model, trackers, x_in, unigram_nll, ood_gamma, ood_margin)
        return bids.argmax(dim=-1)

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


def run_exp4_experiment(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: Exp4RunConfig,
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
    model, adapter_flop_1 = _build_model(model_cfg, rcfg)
    is_auction = rcfg.method.startswith("auction_")
    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

    bid_opts: List[torch.optim.Optimizer] = []
    replays: List[RegionReplayBuffer] = []
    trackers: List[Any] = []
    region_frozen: List[bool] = [False] * model.n_regions
    ood_buf: Optional[OODCoherenceBuffer] = None

    if is_auction:
        assert model.bidders is not None
        bid_opts = [torch.optim.AdamW(model.bidders[0].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4)]
        replays = [RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len)]
        trackers = [_make_tracker(rcfg, model_cfg.vocab_size)]
        ood_buf = OODCoherenceBuffer(
            model_cfg.vocab_size, model_cfg.seq_len, capacity=rcfg.buf_capacity, n_buckets=rcfg.bigram_buckets
        )

    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    fwd_flop_1 = gpt_forward_flops_per_seq(model_cfg)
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
    mastered_loss: Dict[int, float] = {}
    stage_routing_hist: List[Dict[str, Any]] = []
    trace: List[Dict[str, float]] = []

    # Optional bitwise freeze verification snapshot
    frozen_r0_ref_loss: Optional[float] = None
    max_frozen_drift: float = 0.0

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

            else:
                assert ood_buf is not None and model.bidders is not None
                n_reg = model.n_regions
                f_ov = B * (n_reg * bid_fwd_1 + hashed_bigram_score_flops_per_seq(model_cfg, n_reg))
                bids, _, dists = _score_bids(
                    model, trackers, x_in, unigram_nll, rcfg.ood_gamma, rcfg.ood_margin
                )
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
                        use_exact=(rcfg.tracker_type == "exact_bigram"),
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
                    if rcfg.check_bitwise_freeze and frozen_r0_ref_loss is None:
                        with torch.no_grad():
                            model.eval()
                            tb = test_tokens[0, :64]
                            frozen_r0_ref_loss = float(
                                model.forward_with_regions(tb, torch.zeros(tb.shape[0], dtype=torch.long)).mean().item()
                            )
                            model.train()

                    for old_e in range(n_reg):
                        region_frozen[old_e] = True
                        trackers[old_e].frozen = True
                        for p in model.bidders[old_e].parameters():
                            p.requires_grad = False

                    new_idx = model.spawn_new_region(freeze_existing=True)
                    region_frozen.append(False)
                    bid_opts.append(
                        torch.optim.AdamW(model.bidders[new_idx].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4)
                    )
                    replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))
                    new_tr = _make_tracker(rcfg, model_cfg.vocab_size)
                    if coh_seqs is not None and coh_seqs.shape[0] > 0:
                        new_tr.seed_clean(coh_seqs[:, :-1])
                    trackers.append(new_tr)
                    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

                    spawn_events.append(
                        {
                            "stage_idx": stage_idx,
                            "true_dom": true_dom,
                            "global_step": global_step,
                            "new_region": new_idx,
                            "min_dist": round(float(min_dists.mean().item()), 3),
                            "ood_frac": round(float(ood_mask.float().mean().item()), 3),
                            "coh_mi": round(coh_mi, 3),
                            "probe_loss": round(probe_loss, 3) if probe_loss is not None else None,
                            "junk_in_batch": int((batch_doms == 4).sum()),
                        }
                    )
                    steps_since_spawn = 0
                    ood_buf.clear()
                    n_reg = model.n_regions

                    ood_for_old = (dists > ood_threshs).all(dim=-1)
                    r_ids = r_ids.clone()
                    r_ids[ood_for_old] = new_idx

                lm_opt.zero_grad(set_to_none=True)
                losses = model.forward_with_regions(batch, r_ids)

                if rcfg.skip_junk_grad:
                    seq_uni = unigram_nll[x_in].mean(dim=-1)
                    min_nll = torch.stack([tr.nll(x_in) for tr in trackers], dim=1).min(dim=1).values
                    keep_lm = ~((min_nll > seq_uni + 1.5) & (losses.detach() > seq_uni - 0.5))
                    if keep_lm.any() and losses[keep_lm].requires_grad:
                        losses[keep_lm].mean().backward()
                        torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                        lm_opt.step()
                else:
                    if losses.requires_grad:
                        losses.mean().backward()
                        torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                        lm_opt.step()

                f_tr = B * (train_flop_1 + adapter_flop_1)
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

        if rcfg.check_bitwise_freeze and frozen_r0_ref_loss is not None:
            with torch.no_grad():
                model.eval()
                tb = test_tokens[0, :64]
                cur_r0 = float(
                    model.forward_with_regions(tb, torch.zeros(tb.shape[0], dtype=torch.long)).mean().item()
                )
                max_frozen_drift = max(max_frozen_drift, abs(cur_r0 - frozen_r0_ref_loss))
                model.train()

        ev = _evaluate(
            model,
            test_tokens,
            audit_tokens,
            audit_domains,
            unigram_nll,
            trackers=(trackers if is_auction else None),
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
    r0_reuse_frac = None
    if rcfg.scenario == "recurring" and len(stage_routing_hist) >= 4:
        c_s3 = np.asarray(stage_routing_hist[3]["counts"])[0]
        r0_reuse_frac = float(c_s3[0] / max(1, c_s3.sum()))

    tot_f = total_flops_train + total_flops_ovh
    pstats = _model_param_stats(model)
    label = rcfg.label_override or rcfg.method
    return {
        "scenario": rcfg.scenario,
        "method": label,
        "base_method": rcfg.method,
        "seed": rcfg.seed,
        "global_steps": global_step,
        "wall_sec": time.time() - t0,
        "params": pstats,
        "flops": {
            "train": total_flops_train,
            "overhead": total_flops_ovh,
            "total": tot_f,
            "overhead_frac": (total_flops_ovh / tot_f) if tot_f > 0 else 0.0,
            "adapter_flop_frac": (global_step * B * adapter_flop_1 / tot_f) if tot_f > 0 else 0.0,
        },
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
        "r0_reuse_frac": r0_reuse_frac,
        "max_frozen_r0_drift": max_frozen_drift if rcfg.check_bitwise_freeze else None,
        "stage_evals": stage_evals,
        "stage_routing_hist": stage_routing_hist,
        "trace": trace,
    }
