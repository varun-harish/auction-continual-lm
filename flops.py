"""
Exact analytical FLOP accounting (2 FLOPs per MAC) for SmallGPT, LightweightBidder,
low-rank validation-gradient credit assignment, probe refreshes, and loss filtering.

Every allocator shares the same FlopMeter and halts when total_flops >= flop_budget.
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 512
    seq_len: int = 64
    n_layers: int = 3
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 256
    bidder_hidden: int = 32
    bidder_conv_k: int = 3
    bidder_conv_groups: int = 16
    svd_rank: int = 16


def gpt_forward_flops_per_seq(cfg: ModelConfig) -> float:
    """Exact forward FLOPs for 1 sequence of length T through SmallGPT."""
    T = cfg.seq_len
    d = cfg.d_model
    L = cfg.n_layers
    H = cfg.n_heads
    dff = cfg.d_ff
    V = cfg.vocab_size

    # Per transformer block:
    # QKV proj: 2 * T * d * 3d = 6 T d^2
    # Attention QK^T + AV: 4 * T^2 * d
    # Output proj: 2 * T * d^2
    # MLP up + down: 4 * T * d * dff
    # Norms + GELU + softmax overhead: ~10 T d + 5 H T^2
    block_flops = (
        8 * T * d * d
        + 4 * T * T * d
        + 4 * T * d * dff
        + 10 * T * d
        + 5 * H * T * T
    )
    # Final LN + LM head (d -> V) + cross-entropy softmax
    head_flops = 2 * T * d * V + 7 * T * V + 5 * T * d
    return float(L * block_flops + head_flops)


def gpt_train_flops_per_seq(cfg: ModelConfig) -> float:
    """Forward + backward FLOPs (3x forward) for 1 sequence."""
    return 3.0 * gpt_forward_flops_per_seq(cfg)


def attn_lora_forward_flops_per_seq(
    cfg: ModelConfig, rank: int, has_scale: bool = False
) -> float:
    """
    Exact forward FLOPs for 1 sequence through per-region LoRA adapters on
    CausalSelfAttention (qkv: d->r->3d, proj: d->r->d) across all L layers:
      - qkv_a (d -> r): 2 * T * d * r
      - qkv_b (r -> 3d): 6 * T * d * r
      - qkv + delta_qkv: 3 * T * d
      - proj_a (d -> r): 2 * T * d * r
      - proj_b (r -> d): 2 * T * d * r
      - proj + delta_proj: T * d
      - optional scalar scale multiply applied in rank space before b: 2 * T * r
    """
    if rank <= 0:
        return 0.0
    T, d, L = cfg.seq_len, cfg.d_model, cfg.n_layers
    per_layer = 12 * T * d * rank + 4 * T * d
    if has_scale:
        per_layer += 2 * T * rank
    return float(L * per_layer)


def attn_lora_train_flops_per_seq(
    cfg: ModelConfig, rank: int, has_scale: bool = False
) -> float:
    """
    Exact forward + backward FLOPs (3x forward) for 1 sequence through trainable
    per-region attention LoRA adapters (qkv_a/b and proj_a/b) across all L layers.
    """
    return 3.0 * attn_lora_forward_flops_per_seq(cfg, rank, has_scale=has_scale)


def bidder_forward_flops_per_seq(cfg: ModelConfig) -> float:
    """Exact forward FLOPs for LightweightBidder on 1 sequence of length T."""
    T = cfg.seq_len
    d = cfg.d_model
    k = cfg.bidder_conv_k
    h = cfg.bidder_hidden
    in_dim = 4 * d + 2  # [mean_raw, std_raw, mean_conv, std_conv, unique_ratio, unigram_nll]

    conv_flops = 2 * T * d * (d // cfg.bidder_conv_groups) * k + T * d  # grouped conv + GELU
    pool_flops = 8 * T * d + 4 * T      # mean/std pooling + surface stats
    norm_flops = 5 * 4 * d              # 4 LayerNorm(d)
    mlp_flops = 2 * (in_dim * h + h) + h
    return float(conv_flops + pool_flops + norm_flops + mlp_flops)


def bidder_train_flops_per_seq(cfg: ModelConfig) -> float:
    """Fresh forward + backward FLOPs (3x forward) for 1 sequence on bidder."""
    return 3.0 * bidder_forward_flops_per_seq(cfg)


def probe_refresh_flops(cfg: ModelConfig, n_probe_seqs: int) -> float:
    """
    Cost to refresh G_val = dL(probe)/dW_head and take its top-r SVD:
      - Full forward pass on n_probe_seqs
      - LM-head gradient only (2 * n_probe_seqs * T * V * d)
      - SVD of (V x d) matrix (~2 * V * d^2)
    """
    fwd = n_probe_seqs * gpt_forward_flops_per_seq(cfg)
    head_grad = 2.0 * n_probe_seqs * cfg.seq_len * cfg.vocab_size * cfg.d_model
    svd_cost = 2.0 * cfg.vocab_size * cfg.d_model * cfg.d_model
    return float(fwd + head_grad + svd_cost)


def credit_assignment_flops_per_seq(cfg: ModelConfig) -> float:
    """
    Low-rank LM-head gradient alignment per winning sequence:
      v(x) = sum_t ((U_r^T delta_t) * sigma_r) . (V_r^T h_t)
      Cost: softmax (5 T V) + U_r^T delta (2 T r V) + V_r^T h (2 T r d) + dot (2 T r).
    """
    T = cfg.seq_len
    V = cfg.vocab_size
    d = cfg.d_model
    r = min(cfg.svd_rank, d)
    return float(5 * T * V + 2 * T * r * (V + d) + 2 * T * r)


@dataclass
class FlopMeter:
    cfg: ModelConfig
    budget: float
    counts: Dict[str, float] = field(
        default_factory=lambda: {
            "train_fwd_bwd": 0.0,
            "filter_fwd": 0.0,
            "bidder_fwd": 0.0,
            "bidder_train": 0.0,
            "probe_refresh": 0.0,
            "credit_assign": 0.0,
        }
    )

    def add_train(self, n_seqs: int) -> None:
        self.counts["train_fwd_bwd"] += n_seqs * gpt_train_flops_per_seq(self.cfg)

    def add_filter_fwd(self, n_seqs: int) -> None:
        self.counts["filter_fwd"] += n_seqs * gpt_forward_flops_per_seq(self.cfg)

    def add_bidder_fwd(self, n_seqs: int) -> None:
        self.counts["bidder_fwd"] += n_seqs * bidder_forward_flops_per_seq(self.cfg)

    def add_bidder_train(self, n_seqs: int) -> None:
        self.counts["bidder_train"] += n_seqs * bidder_train_flops_per_seq(self.cfg)

    def add_probe_refresh(self, n_probe_seqs: int) -> None:
        self.counts["probe_refresh"] += probe_refresh_flops(self.cfg, n_probe_seqs)

    def add_credit_assign(self, n_seqs: int) -> None:
        self.counts["credit_assign"] += n_seqs * credit_assignment_flops_per_seq(self.cfg)

    @property
    def total(self) -> float:
        return sum(self.counts.values())

    @property
    def overhead(self) -> float:
        return self.total - self.counts["train_fwd_bwd"]

    @property
    def overhead_frac(self) -> float:
        t = self.total
        return (self.overhead / t) if t > 0 else 0.0

    def remaining(self) -> float:
        return max(0.0, self.budget - self.total)

    def exhausted(self) -> bool:
        return self.total >= self.budget

    def summary(self) -> Dict[str, float]:
        out = dict(self.counts)
        out["total"] = self.total
        out["overhead"] = self.overhead
        out["overhead_frac"] = self.overhead_frac
        return out
