"""
Parent-Selection Warm-Start & Compressed Parent-Delta ModularBrainGPT models
for Experiment 7 (Positive Forward Transfer & Sub-Linear Parameter Growth).

Leaves existing Experiment 1-4 modules untouched.

Two model families sharing the FullEHModularBrainGPT interface:
  1. TransferModularBrainGPT:
       Subclasses FullEHModularBrainGPT with explicit parent selection at spawn time
       ('full_cold', 'exp4_clone_r0', 'full_rand_parent', 'full_warm' via lowest loss
       or highest bid on the coherent OOD spawn batch).
  2. CompressedDeltaBrainGPT:
       Region 0 is a full SmallGPT base (frozen permanently once Region 1 spawns).
       Every child region e >= 1 stores ONLY compact deltas on top of its chosen
       frozen parent p = parent_ids[e]:
         - tok_emb / lm_head: 'sparse' top-K row deltas (0 extra matmul FLOPs!),
           'lowrank' (r_eh), 'full', or 'none'.
         - FFN (fc1, fc2 per layer): 'lora' (rank r_ff, linearly mergeable into
           parent weights), 'full', or 'none', plus optional bias delta.
         - LayerNorms (ln1, ln2, ln_f): 'full' (cloned from parent, 896 params)
           or 'frozen'.
       No dense copies of ancestor/child weights are ever persistently cached.
       All frozen parents remain strictly requires_grad=False (0.00e+00 drift).
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.exp4_real_text_emb_ln.exp4_models import FullEHModularBrainGPT
from core.flops import ModelConfig
from core.models import CausalSelfAttention, LightweightBidder
from core.modular_brain import ExpertFFN


@dataclass
class DeltaSpec:
    emb_mode: str = "sparse"        # 'sparse' | 'lowrank' | 'hybrid' | 'full' | 'none'
    head_mode: str = "sparse"       # 'sparse' | 'lowrank' | 'hybrid' | 'full' | 'none'
    ffn_mode: str = "lora"          # 'lora' | 'full' | 'none'
    ln_mode: str = "full"           # 'full' | 'frozen'
    k_emb: int = 256
    k_head: int = 256
    r_eh: int = 16
    r_ff: int = 16
    lora_scaling: float = 2.0
    eh_scaling: float = 2.0
    eh_kaiming: bool = True
    tie_eh_u: bool = False
    head_bias: bool = False
    sparse_select: str = "salient_grad"  # 'freq' | 'salient_loss' | 'salient_grad'
    tie_sparse_idx: bool = False
    ffn_bias_delta: bool = True
    parent_mode: str = "best_loss"       # 'best_loss' | 'best_bid' | 'random' | 'r0'


def _init_linear_emb(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def _select_topk_from_scores(scores: np.ndarray, k: int) -> torch.Tensor:
    V = scores.shape[0]
    k_eff = min(max(1, int(k)), V)
    # Deterministic tie-breaking via stable argsort descending
    order = np.argsort(-scores, kind="stable")[:k_eff]
    order.sort()
    return torch.from_numpy(order.copy()).long()


class TransferModularBrainGPT(FullEHModularBrainGPT):
    """
    FullEHModularBrainGPT extended with parent-selection warm-start cloning
    (including FFN weights, not just tok_emb/lm_head/LN) and full parent lineage tracking.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        n_regions: int = 1,
        per_region_ln: bool = True,
        per_region_pos: bool = False,
    ):
        super().__init__(
            cfg=cfg,
            n_regions=n_regions,
            per_region_ln=per_region_ln,
            per_region_pos=per_region_pos,
            eh_init_mode="fresh",
        )
        self.parent_ids: List[int] = [-1] * n_regions

    def _freeze_all_existing(self) -> None:
        for emb in self.tok_embs:
            for p in emb.parameters():
                p.requires_grad = False
        for hd in self.lm_heads:
            for p in hd.parameters():
                p.requires_grad = False
        if self.per_region_pos and self.pos_embs is not None:
            for pe in self.pos_embs:
                for p in pe.parameters():
                    p.requires_grad = False
        elif self.pos_emb_shared is not None:
            for p in self.pos_emb_shared.parameters():
                p.requires_grad = False
        if self.per_region_ln and self.ln_f_list is not None:
            for ln in self.ln_f_list:
                for p in ln.parameters():
                    p.requires_grad = False
        elif self.ln_f_shared is not None:
            for p in self.ln_f_shared.parameters():
                p.requires_grad = False
        for blk in self.blocks:
            blk.freeze_for_spawn()

    def spawn_with_parent(
        self,
        parent_idx: int = -1,
        init_mode: str = "full_parent",  # 'full_cold' | 'exp4_clone_r0' | 'full_parent'
        freeze_existing: bool = True,
    ) -> int:
        if freeze_existing:
            self._freeze_all_existing()

        new_emb = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        new_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)

        if init_mode == "full_cold":
            nn.init.normal_(new_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(new_head.weight, mean=0.0, std=0.02)
            src = -1
        elif init_mode == "exp4_clone_r0":
            src = 0
            with torch.no_grad():
                new_emb.weight.copy_(self.tok_embs[0].weight.detach())
                new_head.weight.copy_(self.lm_heads[0].weight.detach())
        elif init_mode == "full_parent":
            assert 0 <= parent_idx < self.n_regions, f"Invalid parent_idx={parent_idx}"
            src = int(parent_idx)
            with torch.no_grad():
                new_emb.weight.copy_(self.tok_embs[src].weight.detach())
                new_head.weight.copy_(self.lm_heads[src].weight.detach())
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")

        self.tok_embs.append(new_emb)
        self.lm_heads.append(new_head)

        if self.per_region_pos and self.pos_embs is not None:
            new_pos = nn.Embedding(self.cfg.seq_len, self.cfg.d_model)
            if src >= 0:
                with torch.no_grad():
                    new_pos.weight.copy_(self.pos_embs[src].weight.detach())
            else:
                nn.init.normal_(new_pos.weight, mean=0.0, std=0.02)
            self.pos_embs.append(new_pos)

        if self.per_region_ln and self.ln_f_list is not None:
            new_ln_f = nn.LayerNorm(self.cfg.d_model)
            if src >= 0:
                with torch.no_grad():
                    new_ln_f.weight.copy_(self.ln_f_list[src].weight.detach())
                    new_ln_f.bias.copy_(self.ln_f_list[src].bias.detach())
            self.ln_f_list.append(new_ln_f)

        for blk in self.blocks:
            if blk.per_region_ln:
                ln1 = nn.LayerNorm(blk.d_model)
                ln2 = nn.LayerNorm(blk.d_model)
                if src >= 0:
                    with torch.no_grad():
                        ln1.weight.copy_(blk.ln1_list[src].weight.detach())
                        ln1.bias.copy_(blk.ln1_list[src].bias.detach())
                        ln2.weight.copy_(blk.ln2_list[src].weight.detach())
                        ln2.bias.copy_(blk.ln2_list[src].bias.detach())
                blk.ln1_list.append(ln1)
                blk.ln2_list.append(ln2)
            reg = ExpertFFN(blk.d_model, blk.d_ff)
            if init_mode == "full_parent":
                with torch.no_grad():
                    reg.fc1.weight.copy_(blk.regions[src].fc1.weight.detach())
                    reg.fc1.bias.copy_(blk.regions[src].fc1.bias.detach())
                    reg.fc2.weight.copy_(blk.regions[src].fc2.weight.detach())
                    reg.fc2.bias.copy_(blk.regions[src].fc2.bias.detach())
            else:
                nn.init.normal_(reg.fc1.weight, mean=0.0, std=0.02)
                nn.init.zeros_(reg.fc1.bias)
                nn.init.normal_(reg.fc2.weight, mean=0.0, std=0.02)
                nn.init.zeros_(reg.fc2.bias)
            blk.regions.append(reg)

        new_b = LightweightBidder(self.cfg)
        new_b.apply(self._init_weights)
        nn.init.zeros_(new_b.fc2.weight)
        nn.init.zeros_(new_b.fc2.bias)
        self.bidders.append(new_b)

        self.parent_ids.append(src)
        self.n_regions += 1
        return self.n_regions - 1

    @torch.no_grad()
    def candidate_parent_scores(
        self,
        probe_batch: torch.Tensor,
        trackers: List[Any],
        unigram_nll: torch.Tensor,
        ood_gamma: float,
        ood_margin: float,
    ) -> Tuple[List[float], List[float]]:
        """Evaluate every existing region's mean NLL and mean bid on probe_batch."""
        cand_losses: List[float] = []
        x_in = probe_batch[:, :-1]
        c_hat = self.score_all_bidders(x_in, unigram_nll)
        dists = torch.stack([tr.distance(x_in) for tr in trackers], dim=1)
        margins = torch.tensor(
            [tr.bid_margin(ood_margin) if hasattr(tr, "bid_margin") else ood_margin for tr in trackers],
            dtype=torch.float32,
        ).unsqueeze(0)
        bids = c_hat - ood_gamma * F.relu(dists - margins)
        cand_bids = [float(bids[:, e].mean().item()) for e in range(self.n_regions)]
        for e in range(self.n_regions):
            cand_losses.append(float(self._forward_single_region(probe_batch, e).mean().item()))
        return cand_losses, cand_bids

    def count_params(self) -> dict:
        base = super().count_params()
        base["total_index_int32"] = 0
        base["total_stored_fp32_equiv"] = base["total_lm_params"]
        base_r0 = base["active_lm_params_per_seq"]
        if self.n_regions > 1:
            avg_child = (base["total_lm_params"] - base_r0) / float(self.n_regions - 1)
        else:
            avg_child = (
                self.tok_embs[0].weight.numel()
                + self.lm_heads[0].weight.numel()
                + sum(p.numel() for b in self.blocks for p in b.regions[0].parameters())
                + (
                    sum(p.numel() for b in self.blocks for p in list(b.ln1_list[0].parameters()) + list(b.ln2_list[0].parameters()))
                    + sum(p.numel() for p in self.ln_f_list[0].parameters())
                    if self.per_region_ln and self.ln_f_list is not None
                    else 0
                )
            )
        base["base_r0_params"] = int(base_r0)
        base["avg_child_params"] = float(avg_child)
        base["extrap_r20_params"] = float(base_r0 + 19.0 * avg_child)
        return base


class BaseTransformerBlock(nn.Module):
    """Frozen-after-R0 transformer block belonging to Region 0."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = ExpertFFN(d_model, d_ff)


class ChildRegionDelta(nn.Module):
    """Compact parameter delta stored for a single child region e >= 1."""

    def __init__(
        self,
        cfg: ModelConfig,
        spec: DeltaSpec,
        emb_idx: Optional[torch.Tensor],
        head_idx: Optional[torch.Tensor],
        parent_lns: Optional[Tuple[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], Tuple[torch.Tensor, torch.Tensor]]],
        parent_ffns: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]],
    ):
        super().__init__()
        self.emb_mode = spec.emb_mode
        self.head_mode = spec.head_mode
        self.ffn_mode = spec.ffn_mode
        self.ln_mode = spec.ln_mode
        self.lora_scaling = float(spec.lora_scaling)
        self.eh_scaling = float(spec.eh_scaling)
        self.tie_eh_u = bool(spec.tie_eh_u)
        self.head_bias_enabled = bool(spec.head_bias)
        self.ffn_bias_delta = bool(spec.ffn_bias_delta)
        self.r_ff = int(spec.r_ff)
        self.r_eh = int(spec.r_eh)
        self.n_layers = cfg.n_layers

        V, d, d_ff = cfg.vocab_size, cfg.d_model, cfg.d_ff
        eh_b_std = (1.0 / math.sqrt(d)) if spec.eh_kaiming else 0.02

        # Embedding delta (init=0 so step 0 == parent bit-for-bit!)
        if self.emb_mode in ("sparse", "hybrid"):
            assert emb_idx is not None
            self.register_buffer("emb_idx", emb_idx.clone().long())
            self.emb_delta = nn.Parameter(torch.zeros(emb_idx.numel(), d))
        if self.emb_mode in ("lowrank", "hybrid"):
            self.emb_A = nn.Parameter(torch.zeros(V, self.r_eh))
            b = torch.empty(self.r_eh, d)
            nn.init.normal_(b, mean=0.0, std=eh_b_std)
            self.emb_B = nn.Parameter(b)
        if self.emb_mode == "full":
            self.emb_full = nn.Parameter(torch.zeros(V, d))
        elif self.emb_mode not in ("sparse", "lowrank", "hybrid", "none"):
            raise ValueError(f"Unknown emb_mode: {self.emb_mode}")

        # LM-head delta (init=0 so step 0 == parent bit-for-bit!)
        if self.head_mode in ("sparse", "hybrid"):
            assert head_idx is not None
            self.register_buffer("head_idx", head_idx.clone().long())
            self.head_delta = nn.Parameter(torch.zeros(head_idx.numel(), d))
        if self.head_mode in ("lowrank", "hybrid"):
            if self.tie_eh_u and self.emb_mode in ("lowrank", "hybrid"):
                # Joint input-output token-subspace factor U shared between emb & head
                self.head_A = self.emb_A
            else:
                self.head_A = nn.Parameter(torch.zeros(V, self.r_eh))
            b = torch.empty(self.r_eh, d)
            nn.init.normal_(b, mean=0.0, std=eh_b_std)
            self.head_B = nn.Parameter(b)
        if self.head_mode == "full":
            self.head_full = nn.Parameter(torch.zeros(V, d))
        elif self.head_mode not in ("sparse", "lowrank", "hybrid", "none"):
            raise ValueError(f"Unknown head_mode: {self.head_mode}")

        if self.head_bias_enabled:
            self.head_bias = nn.Parameter(torch.zeros(V))

        # Per-layer FFN deltas (init=0 so step 0 == parent bit-for-bit!)
        if self.ffn_mode == "lora":
            self.fc1_A = nn.ParameterList([nn.Parameter(torch.zeros(d_ff, self.r_ff)) for _ in range(cfg.n_layers)])
            self.fc1_B = nn.ParameterList()
            self.fc2_A = nn.ParameterList([nn.Parameter(torch.zeros(d, self.r_ff)) for _ in range(cfg.n_layers)])
            self.fc2_B = nn.ParameterList()
            for _ in range(cfg.n_layers):
                b1 = torch.empty(self.r_ff, d)
                nn.init.normal_(b1, mean=0.0, std=1.0 / math.sqrt(d))
                b2 = torch.empty(self.r_ff, d_ff)
                nn.init.normal_(b2, mean=0.0, std=1.0 / math.sqrt(d_ff))
                self.fc1_B.append(nn.Parameter(b1))
                self.fc2_B.append(nn.Parameter(b2))
            if self.ffn_bias_delta:
                self.fc1_b_delta = nn.ParameterList([nn.Parameter(torch.zeros(d_ff)) for _ in range(cfg.n_layers)])
                self.fc2_b_delta = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(cfg.n_layers)])
        elif self.ffn_mode == "full":
            assert parent_ffns is not None
            self.ffn_full = nn.ModuleList()
            for l in range(cfg.n_layers):
                reg = ExpertFFN(d, d_ff)
                w1, b1, w2, b2 = parent_ffns[l]
                with torch.no_grad():
                    reg.fc1.weight.copy_(w1)
                    reg.fc1.bias.copy_(b1)
                    reg.fc2.weight.copy_(w2)
                    reg.fc2.bias.copy_(b2)
                self.ffn_full.append(reg)
        elif self.ffn_mode != "none":
            raise ValueError(f"Unknown ffn_mode: {self.ffn_mode}")

        # Per-region LayerNorms (cloned from parent p)
        if self.ln_mode == "full":
            assert parent_lns is not None
            blk_lns, (lnf_w, lnf_b) = parent_lns
            self.ln1_list = nn.ModuleList()
            self.ln2_list = nn.ModuleList()
            for l in range(cfg.n_layers):
                w1, b1, w2, b2 = blk_lns[l]
                ln1 = nn.LayerNorm(d)
                ln2 = nn.LayerNorm(d)
                with torch.no_grad():
                    ln1.weight.copy_(w1)
                    ln1.bias.copy_(b1)
                    ln2.weight.copy_(w2)
                    ln2.bias.copy_(b2)
                self.ln1_list.append(ln1)
                self.ln2_list.append(ln2)
            self.ln_f = nn.LayerNorm(d)
            with torch.no_grad():
                self.ln_f.weight.copy_(lnf_w)
                self.ln_f.bias.copy_(lnf_b)
        elif self.ln_mode != "frozen":
            raise ValueError(f"Unknown ln_mode: {self.ln_mode}")

    def num_float_params(self) -> int:
        # Deduplicate by id in case head_A is tied to emb_A
        seen = set()
        tot = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                tot += p.numel()
        return int(tot)

    def num_index_int32(self) -> int:
        n = 0
        if self.emb_mode in ("sparse", "hybrid"):
            n += int(self.emb_idx.numel())
        if self.head_mode in ("sparse", "hybrid"):
            n += int(self.head_idx.numel())
        return n


class CompressedDeltaBrainGPT(nn.Module):
    """
    Sub-linear parameter-growth ModularBrainGPT where Region 0 is a full SmallGPT base
    and every child region e >= 1 stores ONLY compact deltas on top of its frozen parent.

    Zero persistent dense copies of parent/child weights are ever stored.
    Every frozen region remains strictly requires_grad=False (0.00e+00 drift).
    """

    def __init__(self, cfg: ModelConfig, delta_spec: DeltaSpec):
        super().__init__()
        self.cfg = cfg
        self.method = "auction_moe"
        self.delta_spec = delta_spec
        self.n_regions = 1
        self.adapter_rank = 0
        self.parent_ids: List[int] = [-1]

        # Region 0 base backbone (identical module order to FullEHModularBrainGPT)
        self.base_tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb_shared = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [BaseTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.seq_len) for _ in range(cfg.n_layers)]
        )
        self.base_ln_f = nn.LayerNorm(cfg.d_model)
        self.base_lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.bidders = nn.ModuleList([LightweightBidder(cfg)])

        self.child_deltas = nn.ModuleList()

        self.apply(_init_linear_emb)
        nn.init.zeros_(self.bidders[0].fc2.weight)
        nn.init.zeros_(self.bidders[0].fc2.bias)

    @property
    def tok_emb(self) -> nn.Embedding:
        """Frozen Stage-0 reference embedding used by bidders (zero drift for old regions)."""
        return self.base_tok_emb

    def lm_parameters(self) -> List[nn.Parameter]:
        bidder_ids = {id(p) for b in self.bidders for p in b.parameters()}
        return [p for p in self.parameters() if id(p) not in bidder_ids and p.requires_grad]

    def _chain(self, region_idx: int) -> List[int]:
        chain = []
        cur = int(region_idx)
        while cur >= 0:
            chain.append(cur)
            cur = self.parent_ids[cur]
        chain.reverse()
        return chain

    def _effective_emb_weight(self, region_idx: int, require_grad_last: bool = True) -> torch.Tensor:
        if region_idx == 0:
            return self.base_tok_emb.weight
        chain = self._chain(region_idx)
        w = self.base_tok_emb.weight.detach()
        for idx in chain[1:]:
            d: ChildRegionDelta = self.child_deltas[idx - 1]
            if d.emb_mode == "none":
                continue
            if idx == region_idx and require_grad_last:
                if d.emb_mode == "sparse":
                    w = w.index_add(0, d.emb_idx, d.emb_delta)
                elif d.emb_mode == "lowrank":
                    w = w + (d.emb_A @ d.emb_B) * d.eh_scaling
                elif d.emb_mode == "hybrid":
                    w = (w + (d.emb_A @ d.emb_B) * d.eh_scaling).index_add(0, d.emb_idx, d.emb_delta)
                elif d.emb_mode == "full":
                    w = w + d.emb_full
            else:
                with torch.no_grad():
                    if d.emb_mode == "sparse":
                        w = w.index_add(0, d.emb_idx, d.emb_delta.detach())
                    elif d.emb_mode == "lowrank":
                        w = w + (d.emb_A.detach() @ d.emb_B.detach()) * d.eh_scaling
                    elif d.emb_mode == "hybrid":
                        w = (w + (d.emb_A.detach() @ d.emb_B.detach()) * d.eh_scaling).index_add(0, d.emb_idx, d.emb_delta.detach())
                    elif d.emb_mode == "full":
                        w = w + d.emb_full.detach()
        return w

    def _effective_head_weight(self, region_idx: int, require_grad_last: bool = True) -> torch.Tensor:
        if region_idx == 0:
            return self.base_lm_head.weight
        chain = self._chain(region_idx)
        w = self.base_lm_head.weight.detach()
        for idx in chain[1:]:
            d: ChildRegionDelta = self.child_deltas[idx - 1]
            if d.head_mode == "none":
                continue
            if idx == region_idx and require_grad_last:
                if d.head_mode == "sparse":
                    w = w.index_add(0, d.head_idx, d.head_delta)
                elif d.head_mode == "lowrank":
                    w = w + (d.head_A @ d.head_B) * d.eh_scaling
                elif d.head_mode == "hybrid":
                    w = (w + (d.head_A @ d.head_B) * d.eh_scaling).index_add(0, d.head_idx, d.head_delta)
                elif d.head_mode == "full":
                    w = w + d.head_full
            else:
                with torch.no_grad():
                    if d.head_mode == "sparse":
                        w = w.index_add(0, d.head_idx, d.head_delta.detach())
                    elif d.head_mode == "lowrank":
                        w = w + (d.head_A.detach() @ d.head_B.detach()) * d.eh_scaling
                    elif d.head_mode == "hybrid":
                        w = (w + (d.head_A.detach() @ d.head_B.detach()) * d.eh_scaling).index_add(0, d.head_idx, d.head_delta.detach())
                    elif d.head_mode == "full":
                        w = w + d.head_full.detach()
        return w

    def _effective_head_bias(self, region_idx: int, require_grad_last: bool = True) -> Optional[torch.Tensor]:
        if region_idx == 0:
            return None
        chain = self._chain(region_idx)
        b: Optional[torch.Tensor] = None
        for idx in chain[1:]:
            d: ChildRegionDelta = self.child_deltas[idx - 1]
            if not d.head_bias_enabled:
                continue
            if idx == region_idx and require_grad_last:
                b = d.head_bias if b is None else (b + d.head_bias)
            else:
                with torch.no_grad():
                    bd = d.head_bias.detach()
                    b = bd.clone() if b is None else (b + bd)
        return b

    def _effective_ffn_params(
        self, layer_idx: int, region_idx: int, require_grad_last: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        blk: BaseTransformerBlock = self.blocks[layer_idx]
        if region_idx == 0:
            return blk.ffn.fc1.weight, blk.ffn.fc1.bias, blk.ffn.fc2.weight, blk.ffn.fc2.bias
        chain = self._chain(region_idx)
        w1 = blk.ffn.fc1.weight.detach()
        b1 = blk.ffn.fc1.bias.detach()
        w2 = blk.ffn.fc2.weight.detach()
        b2 = blk.ffn.fc2.bias.detach()
        for idx in chain[1:]:
            d: ChildRegionDelta = self.child_deltas[idx - 1]
            if d.ffn_mode == "none":
                continue
            is_last = idx == region_idx and require_grad_last
            if d.ffn_mode == "full":
                ffn = d.ffn_full[layer_idx]
                if is_last:
                    w1, b1, w2, b2 = ffn.fc1.weight, ffn.fc1.bias, ffn.fc2.weight, ffn.fc2.bias
                else:
                    w1 = ffn.fc1.weight.detach()
                    b1 = ffn.fc1.bias.detach()
                    w2 = ffn.fc2.weight.detach()
                    b2 = ffn.fc2.bias.detach()
            elif d.ffn_mode == "lora":
                if is_last:
                    w1 = w1 + (d.fc1_A[layer_idx] @ d.fc1_B[layer_idx]) * d.lora_scaling
                    w2 = w2 + (d.fc2_A[layer_idx] @ d.fc2_B[layer_idx]) * d.lora_scaling
                    if d.ffn_bias_delta:
                        b1 = b1 + d.fc1_b_delta[layer_idx]
                        b2 = b2 + d.fc2_b_delta[layer_idx]
                else:
                    with torch.no_grad():
                        w1 = w1 + (d.fc1_A[layer_idx].detach() @ d.fc1_B[layer_idx].detach()) * d.lora_scaling
                        w2 = w2 + (d.fc2_A[layer_idx].detach() @ d.fc2_B[layer_idx].detach()) * d.lora_scaling
                        if d.ffn_bias_delta:
                            b1 = b1 + d.fc1_b_delta[layer_idx].detach()
                            b2 = b2 + d.fc2_b_delta[layer_idx].detach()
        return w1, b1, w2, b2

    def _effective_lns(
        self, region_idx: int
    ) -> Tuple[List[Tuple[nn.LayerNorm, nn.LayerNorm]], nn.LayerNorm]:
        # Walk up to nearest ancestor with ln_mode == 'full' (R0 always has base LNs)
        cur = int(region_idx)
        while cur > 0:
            d: ChildRegionDelta = self.child_deltas[cur - 1]
            if d.ln_mode == "full":
                return [(d.ln1_list[l], d.ln2_list[l]) for l in range(self.cfg.n_layers)], d.ln_f
            cur = self.parent_ids[cur]
        return [(blk.ln1, blk.ln2) for blk in self.blocks], self.base_ln_f

    def _forward_single_region(self, seqs_e: torch.Tensor, region_idx: int) -> torch.Tensor:
        x = seqs_e[:, :-1]
        y = seqs_e[:, 1:]
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        is_trainable = any(
            p.requires_grad for p in (self.child_deltas[region_idx - 1].parameters() if region_idx > 0 else self.base_tok_emb.parameters())
        )
        w_emb = self._effective_emb_weight(region_idx, require_grad_last=is_trainable)
        h = F.embedding(x, w_emb) + self.pos_emb_shared(pos)
        layer_lns, ln_f = self._effective_lns(region_idx)
        for l, blk in enumerate(self.blocks):
            ln1, ln2 = layer_lns[l]
            h = h + blk.attn(ln1(h))
            w1, b1, w2, b2 = self._effective_ffn_params(l, region_idx, require_grad_last=is_trainable)
            z = F.gelu(F.linear(ln2(h), w1, b1))
            h = h + F.linear(z, w2, b2)
        w_head = self._effective_head_weight(region_idx, require_grad_last=is_trainable)
        b_head = self._effective_head_bias(region_idx, require_grad_last=is_trainable)
        logits = F.linear(ln_f(h), w_head, b_head)
        loss_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="none",
        ).view(B, T)
        return loss_tok.mean(dim=1)

    def forward_with_regions(
        self,
        seqs: torch.Tensor,
        region_ids: torch.Tensor,
        gate_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del gate_weights
        B = seqs.shape[0]
        parts = []
        idxs = []
        for e in range(self.n_regions):
            mask = region_ids == e
            if torch.any(mask):
                parts.append(self._forward_single_region(seqs[mask], e))
                idxs.append(torch.nonzero(mask, as_tuple=False).squeeze(-1))
        if len(parts) == 1:
            return parts[0]
        out = torch.empty(B, device=seqs.device, dtype=parts[0].dtype)
        order = torch.cat(idxs, dim=0)
        vals = torch.cat(parts, dim=0)
        return out.scatter(0, order, vals)

    def score_all_bidders(self, x: torch.Tensor, unigram_nll: torch.Tensor) -> torch.Tensor:
        ref_w = self.base_tok_emb.weight
        return torch.stack([b(x, ref_w, unigram_nll) for b in self.bidders], dim=1)

    @torch.no_grad()
    def candidate_parent_scores(
        self,
        probe_batch: torch.Tensor,
        trackers: List[Any],
        unigram_nll: torch.Tensor,
        ood_gamma: float,
        ood_margin: float,
    ) -> Tuple[List[float], List[float]]:
        x_in = probe_batch[:, :-1]
        c_hat = self.score_all_bidders(x_in, unigram_nll)
        dists = torch.stack([tr.distance(x_in) for tr in trackers], dim=1)
        margins = torch.tensor(
            [tr.bid_margin(ood_margin) if hasattr(tr, "bid_margin") else ood_margin for tr in trackers],
            dtype=torch.float32,
        ).unsqueeze(0)
        bids = c_hat - ood_gamma * F.relu(dists - margins)
        cand_bids = [float(bids[:, e].mean().item()) for e in range(self.n_regions)]
        cand_losses = [float(self._forward_single_region(probe_batch, e).mean().item()) for e in range(self.n_regions)]
        return cand_losses, cand_bids

    def _select_sparse_token_indices(
        self,
        parent_idx: int,
        coh_seqs: torch.Tensor,
        select_mode: str,
        k_emb: int,
        k_head: int,
        tie_idx: bool,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]:
        """
        Select top-K token rows for tok_emb and lm_head using ONLY coh_seqs and frozen parent.
        Returns (emb_idx, head_idx, extra_flops_spent).
        """
        need_emb = self.delta_spec.emb_mode in ("sparse", "hybrid")
        need_head = self.delta_spec.head_mode in ("sparse", "hybrid")
        if not need_emb and not need_head:
            return None, None, 0.0

        V = self.cfg.vocab_size
        x = coh_seqs[:, :-1]
        y = coh_seqs[:, 1:]
        N = coh_seqs.shape[0]
        extra_flops = 0.0

        if select_mode == "freq":
            cnt_x = np.bincount(x.cpu().numpy().ravel(), minlength=V).astype(np.float64)
            cnt_y = np.bincount(y.cpu().numpy().ravel(), minlength=V).astype(np.float64)
            if tie_idx:
                cnt_all = cnt_x + cnt_y
                idx = _select_topk_from_scores(cnt_all, max(k_emb, k_head))
                return (idx if need_emb else None), (idx if need_head else None), 0.0
            return (
                _select_topk_from_scores(cnt_x, k_emb) if need_emb else None,
                _select_topk_from_scores(cnt_y, k_head) if need_head else None,
                0.0,
            )

        if select_mode in ("salient_loss", "salient_grad"):
            from core.flops import gpt_forward_flops_per_seq, gpt_train_flops_per_seq

            x_np = x.cpu().numpy().ravel()
            y_np = y.cpu().numpy().ravel()
            w_emb_p = self._effective_emb_weight(parent_idx, require_grad_last=False).detach()
            w_head_p = self._effective_head_weight(parent_idx, require_grad_last=False).detach()
            layer_lns, ln_f = self._effective_lns(parent_idx)
            ffn_ws = [self._effective_ffn_params(l, parent_idx, require_grad_last=False) for l in range(self.cfg.n_layers)]
            pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)

            emb_scores = np.zeros(V, dtype=np.float64)
            head_scores = np.zeros(V, dtype=np.float64)

            if select_mode == "salient_grad":
                # One forward+backward pass on coh_seqs w.r.t. transient embedding output & logits
                h_emb = F.embedding(x, w_emb_p).detach().requires_grad_(True)
                h = h_emb + self.pos_emb_shared(pos).detach()
                for l, blk in enumerate(self.blocks):
                    ln1, ln2 = layer_lns[l]
                    h = h + blk.attn(ln1(h))
                    w1, b1, w2, b2 = ffn_ws[l]
                    h = h + F.linear(F.gelu(F.linear(ln2(h), w1.detach(), b1.detach())), w2.detach(), b2.detach())
                logits = F.linear(ln_f(h), w_head_p)
                tok_loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none")
                loss = tok_loss.mean()
                with torch.no_grad():
                    probs = F.softmax(logits.detach().reshape(-1, V), dim=-1)
                    err = (1.0 - probs[torch.arange(y.numel(), device=y.device), y.reshape(-1)]).cpu().numpy()
                loss.backward()
                assert h_emb.grad is not None
                g_norm = h_emb.grad.detach().reshape(-1, self.cfg.d_model).norm(dim=-1).cpu().numpy()
                np.add.at(emb_scores, x_np, g_norm)
                np.add.at(head_scores, y_np, err)
                extra_flops = float(N) * gpt_train_flops_per_seq(self.cfg)
            else:
                with torch.no_grad():
                    h = F.embedding(x, w_emb_p) + self.pos_emb_shared(pos)
                    for l, blk in enumerate(self.blocks):
                        ln1, ln2 = layer_lns[l]
                        h = h + blk.attn(ln1(h))
                        w1, b1, w2, b2 = ffn_ws[l]
                        h = h + F.linear(F.gelu(F.linear(ln2(h), w1, b1)), w2, b2)
                    logits = F.linear(ln_f(h), w_head_p)
                    tok_loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none").cpu().numpy()
                    probs = F.softmax(logits.reshape(-1, V), dim=-1)
                    err = (1.0 - probs[torch.arange(y.numel(), device=y.device), y.reshape(-1)]).cpu().numpy()
                np.add.at(emb_scores, x_np, tok_loss)
                np.add.at(head_scores, y_np, err)
                extra_flops = float(N) * gpt_forward_flops_per_seq(self.cfg)

            if tie_idx:
                combined = emb_scores / max(1e-12, emb_scores.sum()) + head_scores / max(1e-12, head_scores.sum())
                idx = _select_topk_from_scores(combined, max(k_emb, k_head))
                return (idx if need_emb else None), (idx if need_head else None), extra_flops
            return (
                _select_topk_from_scores(emb_scores, k_emb) if need_emb else None,
                _select_topk_from_scores(head_scores, k_head) if need_head else None,
                extra_flops,
            )

        raise ValueError(f"Unknown sparse_select: {select_mode}")

    def _freeze_all_existing(self) -> None:
        for p in self.base_tok_emb.parameters():
            p.requires_grad = False
        for p in self.pos_emb_shared.parameters():
            p.requires_grad = False
        for p in self.blocks.parameters():
            p.requires_grad = False
        for p in self.base_ln_f.parameters():
            p.requires_grad = False
        for p in self.base_lm_head.parameters():
            p.requires_grad = False
        for d in self.child_deltas:
            for p in d.parameters():
                p.requires_grad = False

    def spawn_delta_region(
        self,
        parent_idx: int,
        coh_seqs: torch.Tensor,
        freeze_existing: bool = True,
    ) -> Tuple[int, Dict[str, Any]]:
        assert 0 <= parent_idx < self.n_regions, f"Invalid parent_idx={parent_idx}"
        if freeze_existing:
            self._freeze_all_existing()

        emb_idx, head_idx, sel_flops = self._select_sparse_token_indices(
            parent_idx=parent_idx,
            coh_seqs=coh_seqs,
            select_mode=self.delta_spec.sparse_select,
            k_emb=self.delta_spec.k_emb,
            k_head=self.delta_spec.k_head,
            tie_idx=self.delta_spec.tie_sparse_idx,
        )

        # Snapshot parent LNs / FFNs (detached tensors) for initialization
        parent_lns = None
        if self.delta_spec.ln_mode == "full":
            layer_lns, ln_f = self._effective_lns(parent_idx)
            blk_lns = [
                (ln1.weight.detach(), ln1.bias.detach(), ln2.weight.detach(), ln2.bias.detach())
                for ln1, ln2 in layer_lns
            ]
            parent_lns = (blk_lns, (ln_f.weight.detach(), ln_f.bias.detach()))

        parent_ffns = None
        if self.delta_spec.ffn_mode == "full":
            parent_ffns = [
                tuple(t.detach() for t in self._effective_ffn_params(l, parent_idx, require_grad_last=False))
                for l in range(self.cfg.n_layers)
            ]

        delta = ChildRegionDelta(
            cfg=self.cfg,
            spec=self.delta_spec,
            emb_idx=emb_idx,
            head_idx=head_idx,
            parent_lns=parent_lns,
            parent_ffns=parent_ffns,
        )
        self.child_deltas.append(delta)

        new_b = LightweightBidder(self.cfg)
        new_b.apply(_init_linear_emb)
        nn.init.zeros_(new_b.fc2.weight)
        nn.init.zeros_(new_b.fc2.bias)
        self.bidders.append(new_b)

        self.parent_ids.append(int(parent_idx))
        self.n_regions += 1
        meta = {
            "select_flops": sel_flops,
            "emb_idx": emb_idx.tolist() if emb_idx is not None else None,
            "head_idx": head_idx.tolist() if head_idx is not None else None,
            "child_float_params": delta.num_float_params(),
            "child_index_int32": delta.num_index_int32(),
        }
        return self.n_regions - 1, meta

    def delta_extra_flops_per_batch(self, region_idx: int) -> float:
        """
        Honest analytical overhead FLOPs for materializing effective weights of region_idx
        for ONE training batch (strictly conservative; merged matmul shapes match dense GPT).
          - Sparse emb/head row scatter: 2 * K * d elementwise adds per sparse ancestor.
          - Low-rank emb/head: 2 * V * d * r_eh fwd merge per lowrank ancestor (+ 4 * V * d * r_eh bwd if active).
          - LoRA FFN: per layer, 4 * d * d_ff * r_ff fwd merge per lora ancestor (+ 8 * d * d_ff * r_ff bwd if active).
        """
        if region_idx == 0:
            return 0.0
        V, d, d_ff, L = self.cfg.vocab_size, self.cfg.d_model, self.cfg.d_ff, self.cfg.n_layers
        flops = 0.0
        chain = self._chain(region_idx)
        for idx in chain[1:]:
            cd: ChildRegionDelta = self.child_deltas[idx - 1]
            is_active = idx == region_idx
            mult = 3.0 if is_active else 1.0  # fwd merge (+ 2x for A, B grads if active)
            if cd.emb_mode in ("sparse", "hybrid"):
                flops += float(cd.emb_idx.numel() * d) * (2.0 if is_active else 1.0)
            if cd.emb_mode in ("lowrank", "hybrid"):
                flops += mult * float(2 * V * d * cd.r_eh)
            if cd.head_mode in ("sparse", "hybrid"):
                flops += float(cd.head_idx.numel() * d) * (2.0 if is_active else 1.0)
            if cd.head_mode in ("lowrank", "hybrid"):
                flops += mult * float(2 * V * d * cd.r_eh)
            if cd.head_bias_enabled:
                flops += float(V) * (2.0 if is_active else 1.0)
            if cd.ffn_mode == "lora":
                flops += mult * float(L * 4 * d * d_ff * cd.r_ff)
                if cd.ffn_bias_delta:
                    flops += float(L * (d_ff + d))
        return flops

    def count_params(self) -> dict:
        base_r0 = (
            self.base_tok_emb.weight.numel()
            + self.pos_emb_shared.weight.numel()
            + sum(p.numel() for p in self.blocks.parameters())
            + sum(p.numel() for p in self.base_ln_f.parameters())
            + self.base_lm_head.weight.numel()
        )
        child_floats = sum(cd.num_float_params() for cd in self.child_deltas)
        child_ints = sum(cd.num_index_int32() for cd in self.child_deltas)
        tot_lm = base_r0 + child_floats
        tot_bid = sum(p.numel() for b in self.bidders for p in b.parameters())
        avg_child_f = (child_floats / float(len(self.child_deltas))) if len(self.child_deltas) > 0 else 0.0
        avg_child_i = (child_ints / float(len(self.child_deltas))) if len(self.child_deltas) > 0 else 0.0
        return {
            "total_lm_params": int(tot_lm),
            "active_lm_params_per_seq": int(base_r0),
            "total_bidder_params": int(tot_bid),
            "total_index_int32": int(child_ints),
            "total_stored_fp32_equiv": int(tot_lm + child_ints),
            "base_r0_params": int(base_r0),
            "avg_child_params": float(avg_child_f),
            "avg_child_index_int32": float(avg_child_i),
            "extrap_r20_params": float(base_r0 + 19.0 * avg_child_f),
            "extrap_r20_fp32_equiv": float(base_r0 + 19.0 * (avg_child_f + avg_child_i)),
        }
