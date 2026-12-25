"""
Single-model Modular Brain ("Auction-Routed Regions") prototype vs. Dense and Standard MoE.

Tests two hypotheses inside a single transformer at equal total FLOPs:
  1. Unsupervised Brain-Like Specialization (Phase 1, 3 hidden domains, E=3 regions):
     Do budget-paced bottom-up bidding regions self-organize into clean domain specialists
     WITHOUT domain labels or manual auxiliary load-balancing losses?
  2. Independent Capability Scaling & Zero Forgetting (Phase 2, unseen 4th domain arrives):
     When we freeze the specialized regions and spawn 1 new region, can auction bidding
     cleanly route the new domain to the new region while preserving old-domain accuracy?
"""

import math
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
    gpt_train_flops_per_seq,
)
from models import CausalSelfAttention, LightweightBidder


class RegionalAdapter(nn.Module):
    """
    Lightweight low-rank (rank=8) input/output adapter owned by one brain region.
    Allows a newly spawned region to learn unseen domain tokens/syntax while keeping
    the shared tok_emb and lm_head 100% frozen (zero interference with older regions).
    """

    def __init__(self, vocab_size: int, d_model: int, rank: int = 8):
        super().__init__()
        self.emb_a = nn.Embedding(vocab_size, rank)
        self.emb_b = nn.Linear(rank, d_model, bias=False)
        self.head_a = nn.Linear(d_model, rank, bias=False)
        self.head_b = nn.Linear(rank, vocab_size, bias=False)
        nn.init.normal_(self.emb_a.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.emb_b.weight)
        nn.init.normal_(self.head_a.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_b.weight)

    def emb_delta(self, tok_ids: torch.Tensor) -> torch.Tensor:
        return self.emb_b(self.emb_a(tok_ids))

    def head_delta(self, h: torch.Tensor) -> torch.Tensor:
        return self.head_b(self.head_a(h))


class AttnLoRAAdapter(nn.Module):
    """
    Lightweight low-rank LoRA adapter on CausalSelfAttention (qkv and proj)
    owned by a single brain region in one transformer block.
    Allows newly spawned regions to learn domain-specific attention patterns
    while keeping shared qkv/proj and older regions' adapters 100% frozen.
    """

    def __init__(
        self,
        d_model: int,
        rank: int = 8,
        alpha: Optional[float] = None,
        init: str = "normal",
    ):
        super().__init__()
        self.rank = rank
        self.scale = (float(alpha) / float(rank)) if alpha is not None else 1.0
        self.init = init
        self.qkv_a = nn.Linear(d_model, rank, bias=False)
        self.qkv_b = nn.Linear(rank, 3 * d_model, bias=False)
        self.proj_a = nn.Linear(d_model, rank, bias=False)
        self.proj_b = nn.Linear(rank, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.init == "kaiming":
            nn.init.kaiming_uniform_(self.qkv_a.weight, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.proj_a.weight, a=math.sqrt(5))
        elif self.init == "normal":
            nn.init.normal_(self.qkv_a.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.proj_a.weight, mean=0.0, std=0.02)
        else:
            raise ValueError(f"Unknown AttnLoRAAdapter init: {self.init}")
        nn.init.zeros_(self.qkv_b.weight)
        nn.init.zeros_(self.proj_b.weight)

    def qkv_delta(self, x: torch.Tensor) -> torch.Tensor:
        h = self.qkv_a(x)
        if self.scale != 1.0:
            h = h * self.scale
        return self.qkv_b(h)

    def proj_delta(self, y: torch.Tensor) -> torch.Tensor:
        h = self.proj_a(y)
        if self.scale != 1.0:
            h = h * self.scale
        return self.proj_b(h)


class ExpertFFN(nn.Module):
    """Single regional FFN block (identical width to dense SmallGPT FFN)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class ModularTransformerBlock(nn.Module):
    """
    Transformer block with shared attention + E modular FFN regions.
    Exactly 1 region runs per sequence (exact same active FFN FLOPs as dense SmallGPT).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_seq_len: int,
        n_regions: int,
        attn_lora_rank: int = 0,
        attn_lora_alpha: Optional[float] = None,
        attn_lora_init: str = "normal",
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.attn_lora_rank = attn_lora_rank
        self.attn_lora_alpha = attn_lora_alpha
        self.attn_lora_init = attn_lora_init
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
        self.attn_adapters: Optional[nn.ModuleList] = (
            nn.ModuleList(
                [
                    AttnLoRAAdapter(
                        d_model,
                        rank=attn_lora_rank,
                        alpha=attn_lora_alpha,
                        init=attn_lora_init,
                    )
                    for _ in range(n_regions)
                ]
            )
            if attn_lora_rank > 0
            else None
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.regions = nn.ModuleList([ExpertFFN(d_model, d_ff) for _ in range(n_regions)])

    def add_region(self) -> ExpertFFN:
        reg = ExpertFFN(self.d_model, self.d_ff)
        nn.init.normal_(reg.fc1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(reg.fc1.bias)
        nn.init.normal_(reg.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(reg.fc2.bias)
        self.regions.append(reg)
        if self.attn_adapters is not None:
            self.attn_adapters.append(
                AttnLoRAAdapter(
                    self.d_model,
                    rank=self.attn_lora_rank,
                    alpha=self.attn_lora_alpha,
                    init=self.attn_lora_init,
                )
            )
        return reg

    def forward(
        self,
        x: torch.Tensor,
        region_ids: torch.Tensor,
        gate_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x: (B, T, d)
        region_ids: (B,) int64 index of winning region per sequence
        gate_weights: optional (B,) scalar multiplier (used by straight-through MoE routers)
        """
        x = x + self.attn(
            self.ln1(x),
            region_ids=region_ids,
            attn_adapters=self.attn_adapters,
        )
        h = self.ln2(x)
        ffn_out = torch.zeros_like(h)
        for e, reg in enumerate(self.regions):
            mask = region_ids == e
            if torch.any(mask):
                out_e = reg(h[mask])
                if gate_weights is not None:
                    out_e = out_e * gate_weights[mask].view(-1, 1, 1)
                ffn_out[mask] = out_e
        return x + ffn_out


class SequenceRouter(nn.Module):
    """
    Lightweight top-down sequence router for standard MoE baselines.
    Uses detached token embeddings + mean pooling + linear gate (comparable capacity & cost).
    """

    def __init__(self, d_model: int, n_regions: int):
        super().__init__()
        self.d_model = d_model
        self.ln = nn.LayerNorm(d_model)
        self.gate = nn.Linear(d_model, n_regions)

    def add_region(self) -> None:
        old_w = self.gate.weight.detach()
        old_b = self.gate.bias.detach()
        n_old = old_w.shape[0]
        new_gate = nn.Linear(self.d_model, n_old + 1)
        nn.init.normal_(new_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(new_gate.bias)
        with torch.no_grad():
            new_gate.weight[:n_old].copy_(old_w)
            new_gate.bias[:n_old].copy_(old_b)
            # Fair warm-start bias so newly spawned expert can receive traffic immediately
            new_gate.bias[n_old] = float(old_b.max().item()) + 0.5
        self.gate = new_gate

    def forward(self, tok_ids: torch.Tensor, tok_emb_weight: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            w_norm = F.normalize(tok_emb_weight.detach(), dim=-1)
            emb = F.embedding(tok_ids, w_norm)
        pooled = self.ln(emb.mean(dim=1))
        return self.gate(pooled)  # (B, E)


class ModularBrainGPT(nn.Module):
    """
    Unified SmallGPT supporting:
      - 'dense'       : 1 region (standard SmallGPT)
      - 'std_moe'     : E regions + learned top-1 SequenceRouter (no load-balance loss)
      - 'std_moe_lb'  : E regions + learned top-1 SequenceRouter + Switch load-balance loss
      - 'auction_moe' : E regions + E independent embedded LightweightBidder heads + dual prices
    """

    def __init__(
        self,
        cfg: ModelConfig,
        method: str,
        n_regions: int = 3,
        attn_lora_rank: int = 0,
        attn_lora_alpha: Optional[float] = None,
        attn_lora_init: str = "normal",
    ):
        super().__init__()
        self.cfg = cfg
        self.method = method
        self.n_regions = 1 if method == "dense" else n_regions
        self.attn_lora_rank = 0 if method == "dense" else attn_lora_rank
        self.attn_lora_alpha = attn_lora_alpha
        self.attn_lora_init = attn_lora_init

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                ModularTransformerBlock(
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.d_ff,
                    cfg.seq_len,
                    self.n_regions,
                    attn_lora_rank=self.attn_lora_rank,
                    attn_lora_alpha=self.attn_lora_alpha,
                    attn_lora_init=self.attn_lora_init,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.adapter_rank = 16
        self.adapters: Optional[nn.ModuleList] = (
            nn.ModuleList([RegionalAdapter(cfg.vocab_size, cfg.d_model, self.adapter_rank) for _ in range(self.n_regions)])
            if method != "dense"
            else None
        )

        self.router: Optional[SequenceRouter] = None
        self.bidders: Optional[nn.ModuleList] = None

        if method in ("std_moe", "std_moe_lb"):
            self.router = SequenceRouter(cfg.d_model, self.n_regions)
        elif method == "auction_moe":
            self.bidders = nn.ModuleList([LightweightBidder(cfg) for _ in range(self.n_regions)])

        self.apply(self._init_weights)
        if self.adapters is not None:
            for a in self.adapters:
                nn.init.zeros_(a.emb_b.weight)
                nn.init.zeros_(a.head_b.weight)
        for blk in self.blocks:
            if blk.attn_adapters is not None:
                for ad in blk.attn_adapters:
                    ad.reset_parameters()
        if self.bidders is not None:
            for b in self.bidders:
                nn.init.zeros_(b.fc2.weight)
                nn.init.zeros_(b.fc2.bias)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def lm_parameters(self) -> List[nn.Parameter]:
        """All LM + region parameters (excluding auction bidders; includes router for MoE)."""
        bidder_ids = set()
        if self.bidders is not None:
            for b in self.bidders:
                for p in b.parameters():
                    bidder_ids.add(id(p))
        return [p for p in self.parameters() if id(p) not in bidder_ids and p.requires_grad]

    def spawn_new_region(self, freeze_existing: bool = True) -> int:
        """
        Independent capability scaling: optionally freeze backbone & existing regions,
        then attach one fresh region across all layers (+ fresh bidder or router output).
        """
        if freeze_existing:
            for p in self.tok_emb.parameters():
                p.requires_grad = False
            for p in self.pos_emb.parameters():
                p.requires_grad = False
            for p in self.ln_f.parameters():
                p.requires_grad = False
            for p in self.lm_head.parameters():
                p.requires_grad = False
            for blk in self.blocks:
                for p in blk.ln1.parameters():
                    p.requires_grad = False
                for p in blk.attn.parameters():
                    p.requires_grad = False
                if blk.attn_adapters is not None:
                    for ad in blk.attn_adapters:
                        for p in ad.parameters():
                            p.requires_grad = False
                for p in blk.ln2.parameters():
                    p.requires_grad = False
                for reg in blk.regions:
                    for p in reg.parameters():
                        p.requires_grad = False
            if self.adapters is not None:
                for a in self.adapters:
                    for p in a.parameters():
                        p.requires_grad = False

        if self.method == "dense":
            # Dense model cannot isolate a new region; unfreeze everything for continual training
            for p in self.parameters():
                p.requires_grad = True
            return 0

        for blk in self.blocks:
            blk.add_region()
        if self.adapters is not None:
            self.adapters.append(
                RegionalAdapter(self.cfg.vocab_size, self.cfg.d_model, self.adapter_rank)
            )
        self.n_regions += 1

        if self.router is not None:
            self.router.add_region()
        if self.bidders is not None:
            new_b = LightweightBidder(self.cfg)
            new_b.apply(self._init_weights)
            nn.init.zeros_(new_b.fc2.weight)
            nn.init.zeros_(new_b.fc2.bias)
            self.bidders.append(new_b)

        return self.n_regions - 1

    def score_all_bidders(
        self, x: torch.Tensor, unigram_nll: torch.Tensor
    ) -> torch.Tensor:
        """Returns predicted competence (B, E) from all E embedded region bidders."""
        assert self.bidders is not None
        scores = [b(x, self.tok_emb.weight, unigram_nll) for b in self.bidders]
        return torch.stack(scores, dim=1)  # (B, E)

    def forward_with_regions(
        self,
        seqs: torch.Tensor,
        region_ids: torch.Tensor,
        gate_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run SmallGPT routing each sequence b through region_ids[b]. Returns per-seq loss (B,)."""
        x = seqs[:, :-1]
        y = seqs[:, 1:]
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        if self.adapters is not None:
            emb_d = torch.zeros_like(h)
            for e, ad in enumerate(self.adapters):
                mask = region_ids == e
                if torch.any(mask):
                    emb_d[mask] = ad.emb_delta(x[mask])
            h = h + emb_d
        for blk in self.blocks:
            h = blk(h, region_ids, gate_weights=gate_weights)
        h = self.ln_f(h)
        logits = self.lm_head(h)
        if self.adapters is not None:
            head_d = torch.zeros_like(logits)
            for e, ad in enumerate(self.adapters):
                mask = region_ids == e
                if torch.any(mask):
                    head_d[mask] = ad.head_delta(h[mask])
            logits = logits + head_d
        loss_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="none",
        ).view(B, T)
        return loss_tok.mean(dim=1)  # (B,)


class RegionReplayBuffer:
    """Compact recency-weighted buffer for one region's bidder calibration."""

    def __init__(self, capacity: int, seq_len: int):
        self.capacity = capacity
        self.x = torch.zeros((capacity, seq_len), dtype=torch.long)
        self.y = torch.zeros((capacity,), dtype=torch.float32)
        self.age = np.zeros((capacity,), dtype=np.int64)
        self.tick = 0
        self.size = 0
        self.ptr = 0
        self.pin_size = 0  # Pinned slots [0..pin_size) preserved across phase transitions

    def pin_current(self, max_pin: int = 96) -> None:
        """Keep up to max_pin most recent entries permanently pinned for frozen regions."""
        if self.size == 0:
            return
        order = np.argsort(self.age[: self.size])[::-1]
        k = min(max_pin, self.size, self.capacity // 2)
        keep = order[:k]
        self.x[:k] = self.x[torch.from_numpy(keep.copy())]
        self.y[:k] = self.y[torch.from_numpy(keep.copy())]
        self.age[:k] = self.tick
        self.pin_size = k
        self.size = k
        self.ptr = k

    def add(self, x_batch: torch.Tensor, y_batch: torch.Tensor) -> None:
        n = x_batch.shape[0]
        if n == 0:
            return
        self.tick += 1
        span = self.capacity - self.pin_size
        for i in range(n):
            self.x[self.ptr] = x_batch[i]
            self.y[self.ptr] = y_batch[i]
            self.age[self.ptr] = self.tick
            self.ptr = self.pin_size + ((self.ptr - self.pin_size + 1) % span)
            self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator, decay: float = 0.85
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k = min(batch_size, self.size)
        if self.pin_size > 0 and self.size > self.pin_size:
            # Sample 50% from pinned Phase-1 calibration + 50% recency-weighted Phase-2 observations
            k_pin = k // 2
            k_new = k - k_pin
            idx_pin = rng.integers(0, self.pin_size, size=k_pin)
            new_ages = self.tick - self.age[self.pin_size : self.size]
            w = np.power(decay, new_ages.astype(np.float64))
            idx_new = self.pin_size + rng.choice(
                self.size - self.pin_size, size=k_new, replace=True, p=w / w.sum()
            )
            idx = np.concatenate([idx_pin, idx_new])
        else:
            ages = self.tick - self.age[: self.size]
            weights = np.power(decay, ages.astype(np.float64))
            idx = rng.choice(self.size, size=k, replace=True, p=weights / weights.sum())
        idx_t = torch.from_numpy(idx)
        return self.x[idx_t], self.y[idx_t]


def router_flops_per_seq(cfg: ModelConfig, n_regions: int) -> float:
    return float(3.0 * (cfg.seq_len * cfg.d_model + 2 * cfg.d_model * n_regions))


def adapter_train_flops_per_seq(cfg: ModelConfig, rank: int = 8) -> float:
    """Forward+backward FLOPs (3x forward) for rank-r emb + lm_head regional adapter."""
    T, d, V = cfg.seq_len, cfg.d_model, cfg.vocab_size
    fwd = 2 * T * rank * d + 2 * T * d * rank + 2 * T * rank * V
    return float(3.0 * fwd)


def compute_nmi_and_purity(conf_mat: np.ndarray) -> Tuple[float, float, int]:
    """
    Given confusion matrix (n_domains, n_regions) of routing counts, compute:
      - NMI (0 = random mixing, 1 = perfect 1-to-1 domain specialization)
      - Weighted region purity (fraction of each region's traffic in its dominant domain)
      - Active regions (>= 5% of total traffic)
    """
    total = float(conf_mat.sum())
    if total <= 0:
        return 0.0, 0.0, 0
    p_xy = conf_mat / total
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)

    nz = p_xy > 0
    mi = float(np.sum(p_xy[nz] * np.log(p_xy[nz] / (p_x * p_y)[nz])))
    hx = float(-np.sum(p_x[p_x > 0] * np.log(p_x[p_x > 0])))
    hy = float(-np.sum(p_y[p_y > 0] * np.log(p_y[p_y > 0])))
    nmi = (2.0 * mi / (hx + hy)) if (hx + hy) > 1e-12 else 0.0

    purity = float(conf_mat.max(axis=0).sum()) / total
    active = int(np.sum(conf_mat.sum(axis=0) >= 0.05 * total))
    return nmi, purity, active


@torch.no_grad()
def evaluate_modular(
    model: ModularBrainGPT,
    test_tokens: torch.Tensor,
    domain_ids: List[int],
    unigram_nll: torch.Tensor,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """
    Evaluate per-domain test loss AND hidden domain-to-region routing confusion matrix
    at inference time (no shadow prices, pure learned routing / highest competence bid).
    """
    model.eval()
    n_reg = model.n_regions
    per_domain_loss: Dict[int, float] = {}
    conf_mat = np.zeros((len(domain_ids), n_reg), dtype=np.int64)

    for row_i, d in enumerate(domain_ids):
        seqs = test_tokens[d]
        total_l = 0.0
        n_tot = seqs.shape[0]
        for s in range(0, n_tot, batch_size):
            batch = seqs[s : s + batch_size]
            B = batch.shape[0]
            if model.method == "dense":
                r_ids = torch.zeros(B, dtype=torch.long)
                gw = None
            elif model.method in ("std_moe", "std_moe_lb"):
                logits = model.router(batch[:, :-1], model.tok_emb.weight)
                probs = F.softmax(logits, dim=-1)
                gw, r_ids = probs.max(dim=-1)
                # Keep straight-through scale = 1 at inference for clean comparison, or actual prob
                gw = torch.ones_like(gw)
            elif model.method == "auction_moe":
                scores = model.score_all_bidders(batch[:, :-1], unigram_nll)
                r_ids = scores.argmax(dim=-1)
                gw = None
            else:
                raise ValueError(model.method)

            losses = model.forward_with_regions(batch, r_ids, gate_weights=gw)
            total_l += float(losses.sum().item())
            for r in r_ids.cpu().numpy():
                conf_mat[row_i, int(r)] += 1
        per_domain_loss[d] = total_l / float(n_tot)

    nmi, purity, active = compute_nmi_and_purity(conf_mat)
    model.train()
    return {
        "per_domain_loss": per_domain_loss,
        "mean_loss": float(np.mean(list(per_domain_loss.values()))),
        "conf_mat": conf_mat.tolist(),
        "nmi": nmi,
        "purity": purity,
        "active_regions": active,
    }


@dataclass
class ModularRunConfig:
    method: str                 # 'dense' | 'std_moe' | 'std_moe_lb' | 'auction_moe'
    seed: int = 0
    batch_size: int = 32
    phase1_steps_equiv: int = 260   # Equal FLOP budget expressed as dense-equivalent steps
    phase2_steps_equiv: int = 160   # Phase 2 continual scaling FLOP budget
    lr_lm: float = 3e-3
    lr_bidder: float = 4e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    lb_coef: float = 0.05           # Switch-Transformer load-balance coef for std_moe_lb
    price_lr: float = 0.35          # Primal-dual shadow price step size for auction_moe
    eps_start: float = 0.25
    eps_end: float = 0.03
    replay_capacity: int = 192
    replay_batch: int = 32
    phase2_new_frac: float = 0.50   # Fraction of Phase 2 stream from unseen 4th domain (json_sql)


def run_modular_experiment(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: ModularRunConfig,
) -> Dict[str, Any]:
    """
    Two-phase equal-FLOP experiment:
      Phase 1: Unsupervised learning on 3 clean domains [0=stories, 1=python, 2=math] with E=3 regions.
      Phase 2: Unseen 4th domain [3=json_sql] enters stream (50% new + 50% old).
               For modular models, freeze Phase 1 backbone & regions 0..2 and spawn Region 3.
               For dense, continue training on the updated stream.
    """
    t0 = time.time()
    torch.manual_seed(rcfg.seed)
    np.random.seed(rcfg.seed)
    rng = np.random.default_rng(rcfg.seed + 31337)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    unigram_nll = bundle["unigram_nll"]

    # Index clean sequences per domain (0..3)
    dom_indices = [np.where(train_domains == d)[0] for d in range(4)]

    def sample_stream(domain_probs: List[float], k: int) -> Tuple[torch.Tensor, np.ndarray]:
        doms = rng.choice(4, size=k, p=domain_probs)
        seqs = []
        for d in doms:
            idx = dom_indices[d][rng.integers(0, len(dom_indices[d]))]
            seqs.append(train_tokens[idx])
        return torch.stack(seqs, dim=0), doms

    model = ModularBrainGPT(model_cfg, method=rcfg.method, n_regions=3)
    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

    bid_opts: List[torch.optim.Optimizer] = []
    replays: List[RegionReplayBuffer] = []
    if rcfg.method == "auction_moe":
        assert model.bidders is not None
        for b in model.bidders:
            bid_opts.append(torch.optim.AdamW(b.parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4))
            replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))

    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    adapter_flop_1 = adapter_train_flops_per_seq(model_cfg, rank=model.adapter_rank) if rcfg.method != "dense" else 0.0
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)

    def run_phase(
        phase_name: str,
        domain_probs: List[float],
        flop_budget: float,
        target_shares: np.ndarray,
        phase_eps_start: float,
        phase_eps_end: float,
        shadow_prices: np.ndarray,
        loss_ema: float,
        loss_std_ema: float,
        allow_bidder_update_mask: Optional[List[bool]] = None,
    ) -> Tuple[Dict[str, float], np.ndarray, float, float, int]:
        flops_train = 0.0
        flops_ovh = 0.0
        steps = 0
        B = rcfg.batch_size
        n_reg = model.n_regions

        while (flops_train + flops_ovh) + B * train_flop_1 <= flop_budget:
            steps += 1
            frac = min(1.0, (flops_train + flops_ovh) / flop_budget)
            eps = phase_eps_start + (phase_eps_end - phase_eps_start) * frac

            batch, _ = sample_stream(domain_probs, B)
            x_in = batch[:, :-1]

            lm_opt.zero_grad(set_to_none=True)

            if rcfg.method == "dense":
                r_ids = torch.zeros(B, dtype=torch.long)
                losses = model.forward_with_regions(batch, r_ids)
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                lm_opt.step()
                flops_train += B * train_flop_1

            elif rcfg.method in ("std_moe", "std_moe_lb"):
                logits = model.router(x_in, model.tok_emb.weight)  # (B, E)
                probs = F.softmax(logits, dim=-1)
                top_p, r_ids = probs.max(dim=-1)
                # Straight-through gate so router receives gradients while FFN scale stays ~1
                gate_w = top_p + (1.0 - top_p).detach()
                losses = model.forward_with_regions(batch, r_ids, gate_weights=gate_w)
                total_loss = losses.mean()

                if rcfg.method == "std_moe_lb":
                    # Switch-Transformer load-balancing loss toward target_shares
                    one_hot = F.one_hot(r_ids, num_classes=n_reg).float()
                    f_e = one_hot.mean(dim=0)
                    P_e = probs.mean(dim=0)
                    # Weight by inverse target share so unequal Phase 2 shares are balanced fairly
                    w_t = torch.tensor(1.0 / np.maximum(target_shares, 1e-4), dtype=probs.dtype)
                    lb_loss = (w_t * f_e * P_e).sum()
                    total_loss = total_loss + rcfg.lb_coef * lb_loss

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                lm_opt.step()
                flops_train += B * (train_flop_1 + adapter_flop_1)
                flops_ovh += B * router_flops_per_seq(model_cfg, n_reg)

            elif rcfg.method == "auction_moe":
                with torch.no_grad():
                    c_hat = model.score_all_bidders(x_in, unigram_nll).cpu().numpy()  # (B, E)
                flops_ovh += B * n_reg * bid_fwd_1

                # Primal-dual auction clearing: argmax_e (c_hat_e(x) - shadow_price_e)
                net_bids = c_hat - shadow_prices[None, :]
                winners = np.argmax(net_bids, axis=1)

                # Epsilon-exploration to keep off-policy calibration alive
                expl_mask = rng.random(B) < eps
                if np.any(expl_mask):
                    winners[expl_mask] = rng.integers(0, n_reg, size=int(expl_mask.sum()))

                r_ids = torch.from_numpy(winners).long()
                losses = model.forward_with_regions(batch, r_ids)

                if losses.requires_grad:
                    losses.mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                    lm_opt.step()
                flops_train += B * (train_flop_1 + adapter_flop_1)

                # Stationary competence target: absolute negative cross-entropy -L_e(x)
                # (invariant to stream-mix shifts across phases!)
                l_np = losses.detach().cpu().numpy()
                adv = np.clip(-l_np, -6.0, 0.0)

                # Update shadow prices via dual ascent toward target budget shares
                win_counts = np.bincount(winners, minlength=n_reg).astype(np.float64)
                win_frac = win_counts / float(B)
                shadow_prices = shadow_prices + rcfg.price_lr * (win_frac - target_shares)
                shadow_prices = np.clip(shadow_prices - shadow_prices.mean(), -4.0, 4.0)

                # Update each region's embedded bidder on its realized outcomes
                assert model.bidders is not None
                for e in range(n_reg):
                    if allow_bidder_update_mask is not None and not allow_bidder_update_mask[e]:
                        continue
                    idx_e = np.where(winners == e)[0]
                    if len(idx_e) > 0:
                        replays[e].add(
                            x_in[torch.from_numpy(idx_e)].detach(),
                            torch.from_numpy(adv[idx_e].astype(np.float32)),
                        )
                    if replays[e].size >= 16:
                        rx, ry = replays[e].sample(rcfg.replay_batch, rng)
                        bid_opts[e].zero_grad(set_to_none=True)
                        pred = model.bidders[e](rx, model.tok_emb.weight, unigram_nll)
                        F.smooth_l1_loss(pred, ry).backward()
                        torch.nn.utils.clip_grad_norm_(model.bidders[e].parameters(), 1.0)
                        bid_opts[e].step()
                        flops_ovh += rx.shape[0] * bid_tr_1

        tot = flops_train + flops_ovh
        return (
            {
                "phase": phase_name,
                "train_flops": flops_train,
                "overhead_flops": flops_ovh,
                "total_flops": tot,
                "overhead_frac": (flops_ovh / tot) if tot > 0 else 0.0,
            },
            shadow_prices,
            loss_ema,
            loss_std_ema,
            steps,
        )

    # ------------------------------------------------------------------
    # PHASE 1: Unsupervised Organization on 3 Domains [stories, python, math]
    # ------------------------------------------------------------------
    p1_budget = float(rcfg.phase1_steps_equiv * rcfg.batch_size) * train_flop_1
    p1_shares = np.full(model.n_regions, 1.0 / float(model.n_regions), dtype=np.float64)
    p1_prices = np.zeros(model.n_regions, dtype=np.float64)

    p1_flops, p1_prices, loss_ema, loss_std_ema, p1_steps = run_phase(
        phase_name="phase1",
        domain_probs=[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
        flop_budget=p1_budget,
        target_shares=p1_shares,
        phase_eps_start=rcfg.eps_start,
        phase_eps_end=rcfg.eps_end,
        shadow_prices=p1_prices,
        loss_ema=-1.0,
        loss_std_ema=0.5,
    )
    p1_eval_old = evaluate_modular(model, test_tokens, [0, 1, 2], unigram_nll)
    p1_eval_new = evaluate_modular(model, test_tokens, [3], unigram_nll)

    # ------------------------------------------------------------------
    # PHASE 2: Independent Scaling — Unseen 4th Domain (json_sql) Enters!
    # ------------------------------------------------------------------
    new_reg_idx = model.spawn_new_region(freeze_existing=(rcfg.method != "dense"))
    # Rebuild LM optimizer on active (unfrozen) parameters
    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

    if rcfg.method == "auction_moe":
        assert model.bidders is not None
        # Pin Phase-1 calibration for frozen regions so old domains never drift
        for old_e in range(new_reg_idx):
            replays[old_e].pin_current(max_pin=96)
            for pg in bid_opts[old_e].param_groups:
                pg["lr"] = rcfg.lr_bidder * 0.25
        bid_opts.append(
            torch.optim.AdamW(
                model.bidders[new_reg_idx].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4
            )
        )
        replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))
        # Give new region an initial price discount (fresh budget!) so it immediately captures
        # unserved/high-loss samples while old frozen regions hold their mastered niches
        p2_prices = np.concatenate([p1_prices, np.array([-1.5], dtype=np.float64)])
        # Target shares match the Phase 2 stream mix: old regions share (1-new_frac), new gets new_frac
        old_each = (1.0 - rcfg.phase2_new_frac) / 3.0
        p2_shares = np.array([old_each, old_each, old_each, rcfg.phase2_new_frac], dtype=np.float64)
    elif rcfg.method in ("std_moe", "std_moe_lb"):
        p2_prices = np.zeros(model.n_regions, dtype=np.float64)
        old_each = (1.0 - rcfg.phase2_new_frac) / 3.0
        p2_shares = np.array([old_each, old_each, old_each, rcfg.phase2_new_frac], dtype=np.float64)
    else:
        p2_prices = np.zeros(1, dtype=np.float64)
        p2_shares = np.array([1.0], dtype=np.float64)

    p2_budget = float(rcfg.phase2_steps_equiv * rcfg.batch_size) * train_flop_1
    old_p = (1.0 - rcfg.phase2_new_frac) / 3.0
    p2_dom_probs = [old_p, old_p, old_p, rcfg.phase2_new_frac]

    p2_flops, p2_prices, _, _, p2_steps = run_phase(
        phase_name="phase2",
        domain_probs=p2_dom_probs,
        flop_budget=p2_budget,
        target_shares=p2_shares,
        phase_eps_start=0.15,
        phase_eps_end=0.02,
        shadow_prices=p2_prices,
        loss_ema=loss_ema,
        loss_std_ema=loss_std_ema,
    )

    p2_eval_all = evaluate_modular(model, test_tokens, [0, 1, 2, 3], unigram_nll)
    old_before = p1_eval_old["mean_loss"]
    old_after = float(np.mean([p2_eval_all["per_domain_loss"][d] for d in (0, 1, 2)]))
    forgetting = old_after - old_before  # <= 0 means zero forgetting!
    new_domain_loss = p2_eval_all["per_domain_loss"][3]

    # What fraction of unseen json_sql (domain 3) routed cleanly to the newly spawned region?
    conf_all = np.asarray(p2_eval_all["conf_mat"])
    new_to_new_frac = (
        float(conf_all[3, new_reg_idx]) / float(max(1, conf_all[3].sum()))
        if model.n_regions > 1
        else 1.0
    )

    return {
        "method": rcfg.method,
        "seed": rcfg.seed,
        "wall_sec": time.time() - t0,
        "phase1": {
            "steps": p1_steps,
            "flops": p1_flops,
            "old_mean_loss": old_before,
            "unseen_d3_loss": p1_eval_new["mean_loss"],
            "nmi": p1_eval_old["nmi"],
            "purity": p1_eval_old["purity"],
            "active_regions": p1_eval_old["active_regions"],
            "conf_mat": p1_eval_old["conf_mat"],
            "per_domain_loss": p1_eval_old["per_domain_loss"],
        },
        "phase2": {
            "steps": p2_steps,
            "flops": p2_flops,
            "old_mean_loss": old_after,
            "forgetting": forgetting,
            "new_domain_loss": new_domain_loss,
            "all4_mean_loss": p2_eval_all["mean_loss"],
            "nmi_all4": p2_eval_all["nmi"],
            "purity_all4": p2_eval_all["purity"],
            "active_regions": p2_eval_all["active_regions"],
            "new_to_new_frac": new_to_new_frac,
            "conf_mat": p2_eval_all["conf_mat"],
            "per_domain_loss": p2_eval_all["per_domain_loss"],
        },
    }
