"""
Track A Zero-Replay Delta Brain & Shared-Subspace Extensions.

Extends Exp 7's CompressedDeltaBrainGPT and TransferModularBrainGPT without modifying
exp4_models.py or transfer_models.py:
  - use_bidder=False by default: drops the 39-83 KB LightweightBidder and its 192-seq
    replay buffer so the system is 100% pure zero raw-sequence replay everywhere.
  - Optional shared global embedding/head subspace basis U_shared (V x r_shared):
      Initialized once via truncated SVD of frozen Region-0 tok_emb/lm_head (or learned
      on Child 1 and frozen thereafter). Each subsequent child e >= 1 stores ONLY:
        - emb_B (r_shared x d), head_B (r_shared x d)  [tiny!]
        - optional private residual low-rank (r_priv) or sparse top-K rows
        - optional head_bias (V) or token diagonal scale
        - LoRA FFN (rank r_ff) + LayerNorms
    All frozen regions/bases remain strictly requires_grad=False (0.00e+00 drift).
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.flops import ModelConfig
from core.models import LightweightBidder
from experiments.exp7_transfer_compression.transfer_models import (
    BaseTransformerBlock,
    ChildRegionDelta,
    DeltaSpec,
    TransferModularBrainGPT,
    _init_linear_emb,
    _select_topk_from_scores,
)


@dataclass
class V2DeltaSpec:
    # Base ChildRegionDelta fields
    emb_mode: str = "lowrank"        # 'shared_u' | 'shared_u_sparse' | 'lowrank' | 'sparse' | 'hybrid' | 'full' | 'none'
    head_mode: str = "lowrank"       # matches emb_mode or independent
    ffn_mode: str = "lora"           # 'lora' | 'full' | 'none'
    ln_mode: str = "full"            # 'full' | 'frozen'
    r_shared: int = 32               # Global shared token-subspace rank (when shared_u* mode)
    shared_u_init: str = "svd_r0"    # 'svd_r0' | 'learn_c1_freeze' | 'random_orth'
    tie_shared_u: bool = True        # Single global U for both emb and head (else U_emb, U_head)
    r_eh: int = 16                   # Per-child low-rank (for 'lowrank'/'hybrid', or private residual)
    tie_eh_u: bool = True            # Share per-child U across emb & head
    k_emb: int = 128                 # Sparse top-K rows (for 'sparse'/'hybrid'/'shared_u_sparse')
    k_head: int = 128
    r_ff: int = 8
    lora_scaling: float = 2.0
    eh_scaling: float = 2.0
    head_bias: bool = True
    tok_diag_scale: bool = False     # Optional per-token scalar scale delta (V floats)
    ffn_bias_delta: bool = True
    sparse_select: str = "salient_grad"
    tie_sparse_idx: bool = False
    parent_mode: str = "best_loss"   # 'best_loss' | 'r0' | 'random'


class V2ChildDelta(nn.Module):
    """Compact parameter delta stored for a single child region e >= 1."""

    def __init__(
        self,
        cfg: ModelConfig,
        spec: V2DeltaSpec,
        emb_idx: Optional[torch.Tensor],
        head_idx: Optional[torch.Tensor],
        parent_lns: Optional[Tuple[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], Tuple[torch.Tensor, torch.Tensor]]],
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
        self.tok_diag_scale = bool(spec.tok_diag_scale)
        self.ffn_bias_delta = bool(spec.ffn_bias_delta)
        self.r_ff = int(spec.r_ff)
        self.r_eh = int(spec.r_eh)
        self.r_shared = int(spec.r_shared)
        self.n_layers = cfg.n_layers

        V, d, d_ff = cfg.vocab_size, cfg.d_model, cfg.d_ff

        # Shared-U coefficients (each child stores ONLY tiny (r_shared, d) matrices!)
        if self.emb_mode in ("shared_u", "shared_u_sparse"):
            self.emb_B_sh = nn.Parameter(torch.zeros(self.r_shared, d))
        if self.head_mode in ("shared_u", "shared_u_sparse"):
            self.head_B_sh = nn.Parameter(torch.zeros(self.r_shared, d))

        # Optional per-child sparse row residual
        if self.emb_mode in ("sparse", "hybrid", "shared_u_sparse"):
            assert emb_idx is not None
            self.register_buffer("emb_idx", emb_idx.clone().long())
            self.emb_delta = nn.Parameter(torch.zeros(emb_idx.numel(), d))
        if self.head_mode in ("sparse", "hybrid", "shared_u_sparse"):
            assert head_idx is not None
            self.register_buffer("head_idx", head_idx.clone().long())
            self.head_delta = nn.Parameter(torch.zeros(head_idx.numel(), d))

        # Optional per-child low-rank factor
        if self.emb_mode in ("lowrank", "hybrid"):
            self.emb_A = nn.Parameter(torch.zeros(V, self.r_eh))
            b = torch.empty(self.r_eh, d)
            nn.init.normal_(b, mean=0.0, std=1.0 / math.sqrt(d))
            self.emb_B = nn.Parameter(b)
        if self.head_mode in ("lowrank", "hybrid"):
            if self.tie_eh_u and self.emb_mode in ("lowrank", "hybrid"):
                self.head_A = self.emb_A
            else:
                self.head_A = nn.Parameter(torch.zeros(V, self.r_eh))
            b = torch.empty(self.r_eh, d)
            nn.init.normal_(b, mean=0.0, std=1.0 / math.sqrt(d))
            self.head_B = nn.Parameter(b)

        if self.emb_mode == "full":
            self.emb_full = nn.Parameter(torch.zeros(V, d))
        if self.head_mode == "full":
            self.head_full = nn.Parameter(torch.zeros(V, d))

        if self.head_bias_enabled:
            self.head_bias = nn.Parameter(torch.zeros(V))
        if self.tok_diag_scale:
            self.emb_tok_s = nn.Parameter(torch.zeros(V))
            self.head_tok_s = nn.Parameter(torch.zeros(V))

        # FFN LoRA deltas (init A=0 so step 0 == parent bit-for-bit!)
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
        elif self.ffn_mode != "none":
            raise ValueError(f"Unsupported ffn_mode in V2ChildDelta: {self.ffn_mode}")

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

    def num_float_params(self) -> int:
        seen = set()
        tot = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                tot += p.numel()
        return int(tot)

    def num_index_int32(self) -> int:
        n = 0
        if self.emb_mode in ("sparse", "hybrid", "shared_u_sparse"):
            n += int(self.emb_idx.numel())
        if self.head_mode in ("sparse", "hybrid", "shared_u_sparse"):
            n += int(self.head_idx.numel())
        return n


class ZeroReplayDeltaBrainGPT(nn.Module):
    """
    Zero-bidder, zero-replay shared-subspace parent-delta continual LM.
    Supports both global shared U (svd_r0 / learn_c1_freeze / random_orth) and
    per-child shU / sparse / hybrid deltas.
    """

    def __init__(self, cfg: ModelConfig, delta_spec: V2DeltaSpec, use_bidder: bool = False):
        super().__init__()
        self.cfg = cfg
        self.method = "compact_cmm_delta"
        self.delta_spec = delta_spec
        self.use_bidder = bool(use_bidder)
        self.n_regions = 1
        self.parent_ids: List[int] = [-1]

        self.base_tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb_shared = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [BaseTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.seq_len) for _ in range(cfg.n_layers)]
        )
        self.base_ln_f = nn.LayerNorm(cfg.d_model)
        self.base_lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.bidders: Optional[nn.ModuleList] = nn.ModuleList([LightweightBidder(cfg)]) if self.use_bidder else None
        self.child_deltas = nn.ModuleList()

        # Optional global shared token-subspace basis U (created on Child 1 spawn!)
        self.shared_U_emb: Optional[nn.Parameter] = None
        self.shared_U_head: Optional[nn.Parameter] = None
        self._shared_u_initialized = False

        self.apply(_init_linear_emb)
        if self.bidders is not None:
            nn.init.zeros_(self.bidders[0].fc2.weight)
            nn.init.zeros_(self.bidders[0].fc2.bias)

    @property
    def tok_emb(self) -> nn.Embedding:
        return self.base_tok_emb

    def lm_parameters(self) -> List[nn.Parameter]:
        bid_ids = {id(p) for b in self.bidders for p in b.parameters()} if self.bidders is not None else set()
        seen = set()
        out = []
        for p in self.parameters():
            if id(p) not in bid_ids and id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                out.append(p)
        return out

    def _init_shared_basis(self) -> None:
        if self._shared_u_initialized:
            return
        spec = self.delta_spec
        if spec.emb_mode not in ("shared_u", "shared_u_sparse") and spec.head_mode not in ("shared_u", "shared_u_sparse"):
            self._shared_u_initialized = True
            return
        V, r = self.cfg.vocab_size, spec.r_shared
        if spec.shared_u_init == "svd_r0":
            with torch.no_grad():
                if spec.tie_shared_u:
                    # Joint SVD of [tok_emb, lm_head]: orthonormal columns U^T U = I
                    M = torch.cat([self.base_tok_emb.weight.detach(), self.base_lm_head.weight.detach()], dim=1)
                    U, _, _ = torch.linalg.svd(M, full_matrices=False)
                    u_mat = U[:, :r].contiguous()
                    self.shared_U_emb = nn.Parameter(u_mat, requires_grad=False)
                    self.shared_U_head = self.shared_U_emb
                else:
                    Ue, _, _ = torch.linalg.svd(self.base_tok_emb.weight.detach(), full_matrices=False)
                    Uh, _, _ = torch.linalg.svd(self.base_lm_head.weight.detach(), full_matrices=False)
                    self.shared_U_emb = nn.Parameter(Ue[:, :r].contiguous(), requires_grad=False)
                    self.shared_U_head = nn.Parameter(Uh[:, :r].contiguous(), requires_grad=False)
        elif spec.shared_u_init == "learn_c1_freeze":
            # Initialize from orthonormal SVD(R0), allow Child 1 to adapt it, then freeze permanently on Child 2!
            with torch.no_grad():
                M = torch.cat([self.base_tok_emb.weight.detach(), self.base_lm_head.weight.detach()], dim=1)
                U, _, _ = torch.linalg.svd(M, full_matrices=False)
                u_mat = U[:, :r].contiguous()
            self.shared_U_emb = nn.Parameter(u_mat, requires_grad=True)
            if spec.tie_shared_u:
                self.shared_U_head = self.shared_U_emb
            else:
                self.shared_U_head = nn.Parameter(u_mat.clone(), requires_grad=True)
        elif spec.shared_u_init == "random_orth":
            g = torch.randn(V, r)
            Q, _ = torch.linalg.qr(g, mode="reduced")
            u_mat = Q.contiguous()
            self.shared_U_emb = nn.Parameter(u_mat, requires_grad=False)
            self.shared_U_head = self.shared_U_emb if spec.tie_shared_u else nn.Parameter(u_mat.clone(), requires_grad=False)
        else:
            raise ValueError(f"Unknown shared_u_init: {spec.shared_u_init}")
        self._shared_u_initialized = True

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
            d: V2ChildDelta = self.child_deltas[idx - 1]
            if d.emb_mode == "none":
                continue
            is_last = idx == region_idx and require_grad_last
            ctx = torch.enable_grad() if is_last else torch.no_grad()
            with ctx:
                if d.emb_mode == "shared_u":
                    assert self.shared_U_emb is not None
                    u = self.shared_U_emb if is_last else self.shared_U_emb.detach()
                    b = d.emb_B_sh if is_last else d.emb_B_sh.detach()
                    w = w + (u @ b) * d.eh_scaling
                elif d.emb_mode == "shared_u_sparse":
                    assert self.shared_U_emb is not None
                    u = self.shared_U_emb if is_last else self.shared_U_emb.detach()
                    b = d.emb_B_sh if is_last else d.emb_B_sh.detach()
                    ed = d.emb_delta if is_last else d.emb_delta.detach()
                    w = (w + (u @ b) * d.eh_scaling).index_add(0, d.emb_idx, ed)
                elif d.emb_mode == "sparse":
                    ed = d.emb_delta if is_last else d.emb_delta.detach()
                    w = w.index_add(0, d.emb_idx, ed)
                elif d.emb_mode == "lowrank":
                    a = d.emb_A if is_last else d.emb_A.detach()
                    b = d.emb_B if is_last else d.emb_B.detach()
                    w = w + (a @ b) * d.eh_scaling
                elif d.emb_mode == "hybrid":
                    a = d.emb_A if is_last else d.emb_A.detach()
                    b = d.emb_B if is_last else d.emb_B.detach()
                    ed = d.emb_delta if is_last else d.emb_delta.detach()
                    w = (w + (a @ b) * d.eh_scaling).index_add(0, d.emb_idx, ed)
                elif d.emb_mode == "full":
                    ef = d.emb_full if is_last else d.emb_full.detach()
                    w = w + ef
                if d.tok_diag_scale:
                    s = d.emb_tok_s if is_last else d.emb_tok_s.detach()
                    w = w * (1.0 + s.unsqueeze(1))
        return w

    def _effective_head_weight(self, region_idx: int, require_grad_last: bool = True) -> torch.Tensor:
        if region_idx == 0:
            return self.base_lm_head.weight
        chain = self._chain(region_idx)
        w = self.base_lm_head.weight.detach()
        for idx in chain[1:]:
            d: V2ChildDelta = self.child_deltas[idx - 1]
            if d.head_mode == "none":
                continue
            is_last = idx == region_idx and require_grad_last
            ctx = torch.enable_grad() if is_last else torch.no_grad()
            with ctx:
                if d.head_mode == "shared_u":
                    assert self.shared_U_head is not None
                    u = self.shared_U_head if is_last else self.shared_U_head.detach()
                    b = d.head_B_sh if is_last else d.head_B_sh.detach()
                    w = w + (u @ b) * d.eh_scaling
                elif d.head_mode == "shared_u_sparse":
                    assert self.shared_U_head is not None
                    u = self.shared_U_head if is_last else self.shared_U_head.detach()
                    b = d.head_B_sh if is_last else d.head_B_sh.detach()
                    hd = d.head_delta if is_last else d.head_delta.detach()
                    w = (w + (u @ b) * d.eh_scaling).index_add(0, d.head_idx, hd)
                elif d.head_mode == "sparse":
                    hd = d.head_delta if is_last else d.head_delta.detach()
                    w = w.index_add(0, d.head_idx, hd)
                elif d.head_mode == "lowrank":
                    a = d.head_A if is_last else d.head_A.detach()
                    b = d.head_B if is_last else d.head_B.detach()
                    w = w + (a @ b) * d.eh_scaling
                elif d.head_mode == "hybrid":
                    a = d.head_A if is_last else d.head_A.detach()
                    b = d.head_B if is_last else d.head_B.detach()
                    hd = d.head_delta if is_last else d.head_delta.detach()
                    w = (w + (a @ b) * d.eh_scaling).index_add(0, d.head_idx, hd)
                elif d.head_mode == "full":
                    hf = d.head_full if is_last else d.head_full.detach()
                    w = w + hf
                if d.tok_diag_scale:
                    s = d.head_tok_s if is_last else d.head_tok_s.detach()
                    w = w * (1.0 + s.unsqueeze(1))
        return w

    def _effective_head_bias(self, region_idx: int, require_grad_last: bool = True) -> Optional[torch.Tensor]:
        if region_idx == 0:
            return None
        chain = self._chain(region_idx)
        b: Optional[torch.Tensor] = None
        for idx in chain[1:]:
            d: V2ChildDelta = self.child_deltas[idx - 1]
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
            d: V2ChildDelta = self.child_deltas[idx - 1]
            if d.ffn_mode == "none":
                continue
            is_last = idx == region_idx and require_grad_last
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

    def _effective_lns(self, region_idx: int):
        cur = int(region_idx)
        while cur > 0:
            d: V2ChildDelta = self.child_deltas[cur - 1]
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
            p.requires_grad
            for p in (self.child_deltas[region_idx - 1].parameters() if region_idx > 0 else self.base_tok_emb.parameters())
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
        loss_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(B, T)
        return loss_tok.mean(dim=1)

    def forward_with_regions(self, seqs: torch.Tensor, region_ids: torch.Tensor, gate_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        del gate_weights
        B = seqs.shape[0]
        parts, idxs = [], []
        for e in range(self.n_regions):
            mask = region_ids == e
            if torch.any(mask):
                parts.append(self._forward_single_region(seqs[mask], e))
                idxs.append(torch.nonzero(mask, as_tuple=False).squeeze(-1))
        if len(parts) == 1:
            return parts[0]
        out = torch.empty(B, device=seqs.device, dtype=parts[0].dtype)
        return out.scatter(0, torch.cat(idxs, dim=0), torch.cat(parts, dim=0))

    @torch.no_grad()
    def candidate_parent_losses(self, probe_batch: torch.Tensor) -> List[float]:
        return [float(self._forward_single_region(probe_batch, e).mean().item()) for e in range(self.n_regions)]

    def _select_sparse_token_indices(self, parent_idx: int, coh_seqs: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]:
        spec = self.delta_spec
        need_emb = spec.emb_mode in ("sparse", "hybrid", "shared_u_sparse")
        need_head = spec.head_mode in ("sparse", "hybrid", "shared_u_sparse")
        if not need_emb and not need_head:
            return None, None, 0.0
        V = self.cfg.vocab_size
        x, y = coh_seqs[:, :-1], coh_seqs[:, 1:]
        N = coh_seqs.shape[0]
        if spec.sparse_select == "freq":
            cx = np.bincount(x.cpu().numpy().ravel(), minlength=V).astype(np.float64)
            cy = np.bincount(y.cpu().numpy().ravel(), minlength=V).astype(np.float64)
            return (_select_topk_from_scores(cx, spec.k_emb) if need_emb else None), (_select_topk_from_scores(cy, spec.k_head) if need_head else None), 0.0

        from core.flops import gpt_train_flops_per_seq
        x_np, y_np = x.cpu().numpy().ravel(), y.cpu().numpy().ravel()
        w_emb_p = self._effective_emb_weight(parent_idx, require_grad_last=False).detach()
        w_head_p = self._effective_head_weight(parent_idx, require_grad_last=False).detach()
        layer_lns, ln_f = self._effective_lns(parent_idx)
        ffn_ws = [self._effective_ffn_params(l, parent_idx, require_grad_last=False) for l in range(self.cfg.n_layers)]
        pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        h_emb = F.embedding(x, w_emb_p).detach().requires_grad_(True)
        h = h_emb + self.pos_emb_shared(pos).detach()
        for l, blk in enumerate(self.blocks):
            ln1, ln2 = layer_lns[l]
            h = h + blk.attn(ln1(h))
            w1, b1, w2, b2 = ffn_ws[l]
            h = h + F.linear(F.gelu(F.linear(ln2(h), w1.detach(), b1.detach())), w2.detach(), b2.detach())
        logits = F.linear(ln_f(h), w_head_p)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        with torch.no_grad():
            probs = F.softmax(logits.detach().reshape(-1, V), dim=-1)
            err = (1.0 - probs[torch.arange(y.numel(), device=y.device), y.reshape(-1)]).cpu().numpy()
        loss.backward()
        g_norm = h_emb.grad.detach().reshape(-1, self.cfg.d_model).norm(dim=-1).cpu().numpy()
        es, hs = np.zeros(V, dtype=np.float64), np.zeros(V, dtype=np.float64)
        np.add.at(es, x_np, g_norm)
        np.add.at(hs, y_np, err)
        return (
            _select_topk_from_scores(es, spec.k_emb) if need_emb else None,
            _select_topk_from_scores(hs, spec.k_head) if need_head else None,
            float(N) * gpt_train_flops_per_seq(self.cfg),
        )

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
        if self.shared_U_emb is not None:
            self.shared_U_emb.requires_grad = False
        if self.shared_U_head is not None:
            self.shared_U_head.requires_grad = False
        for d in self.child_deltas:
            for p in d.parameters():
                p.requires_grad = False

    def spawn_delta_region(self, parent_idx: int, coh_seqs: torch.Tensor, freeze_existing: bool = True) -> Tuple[int, Dict[str, Any]]:
        assert 0 <= parent_idx < self.n_regions
        if freeze_existing:
            self._freeze_all_existing()
        # Initialize global shared U on Child 1 spawn (AFTER Region 0 finished!)
        self._init_shared_basis()
        emb_idx, head_idx, sel_flops = self._select_sparse_token_indices(parent_idx, coh_seqs)

        parent_lns = None
        if self.delta_spec.ln_mode == "full":
            layer_lns, ln_f = self._effective_lns(parent_idx)
            blk_lns = [(ln1.weight.detach(), ln1.bias.detach(), ln2.weight.detach(), ln2.bias.detach()) for ln1, ln2 in layer_lns]
            parent_lns = (blk_lns, (ln_f.weight.detach(), ln_f.bias.detach()))

        delta = V2ChildDelta(self.cfg, self.delta_spec, emb_idx, head_idx, parent_lns)
        self.child_deltas.append(delta)

        if self.bidders is not None:
            nb = LightweightBidder(self.cfg)
            nb.apply(_init_linear_emb)
            nn.init.zeros_(nb.fc2.weight)
            nn.init.zeros_(nb.fc2.bias)
            self.bidders.append(nb)

        self.parent_ids.append(int(parent_idx))
        self.n_regions += 1
        return self.n_regions - 1, {
            "select_flops": sel_flops,
            "child_float_params": delta.num_float_params(),
            "child_index_int32": delta.num_index_int32(),
        }

    def delta_extra_flops_per_batch(self, region_idx: int) -> float:
        if region_idx == 0:
            return 0.0
        V, d, d_ff, L = self.cfg.vocab_size, self.cfg.d_model, self.cfg.d_ff, self.cfg.n_layers
        flops = 0.0
        for idx in self._chain(region_idx)[1:]:
            cd: V2ChildDelta = self.child_deltas[idx - 1]
            is_act = idx == region_idx
            mult = 3.0 if is_act else 1.0
            if cd.emb_mode in ("shared_u", "shared_u_sparse"):
                flops += mult * float(2 * V * d * cd.r_shared)
            if cd.head_mode in ("shared_u", "shared_u_sparse"):
                flops += mult * float(2 * V * d * cd.r_shared)
            if cd.emb_mode in ("sparse", "hybrid", "shared_u_sparse"):
                flops += float(cd.emb_idx.numel() * d) * (2.0 if is_act else 1.0)
            if cd.head_mode in ("sparse", "hybrid", "shared_u_sparse"):
                flops += float(cd.head_idx.numel() * d) * (2.0 if is_act else 1.0)
            if cd.emb_mode in ("lowrank", "hybrid"):
                flops += mult * float(2 * V * d * cd.r_eh)
            if cd.head_mode in ("lowrank", "hybrid"):
                flops += mult * float(2 * V * d * cd.r_eh)
            if cd.head_bias_enabled:
                flops += float(V) * (2.0 if is_act else 1.0)
            if cd.tok_diag_scale:
                flops += float(2 * V * d) * (2.0 if is_act else 1.0)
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
        shared_u_p = 0
        seen = set()
        for u in (self.shared_U_emb, self.shared_U_head):
            if u is not None and id(u) not in seen:
                seen.add(id(u))
                shared_u_p += u.numel()
        child_f = sum(cd.num_float_params() for cd in self.child_deltas)
        child_i = sum(cd.num_index_int32() for cd in self.child_deltas)
        tot_bid = sum(p.numel() for b in self.bidders for p in b.parameters()) if self.bidders is not None else 0
        tot_lm = base_r0 + shared_u_p + child_f
        return {
            "total_lm_params": int(tot_lm),
            "base_r0_params": int(base_r0),
            "shared_basis_params": int(shared_u_p),
            "child_delta_params": int(child_f),
            "active_lm_params_per_seq": int(base_r0),
            "total_bidder_params": int(tot_bid),
            "total_index_int32": int(child_i),
            "total_stored_fp32_equiv": int(tot_lm + child_i),
            "avg_child_params": float(child_f / len(self.child_deltas)) if len(self.child_deltas) else 0.0,
            "avg_child_index_int32": float(child_i / len(self.child_deltas)) if len(self.child_deltas) else 0.0,
        }


class ZeroReplayTransferBrainGPT(TransferModularBrainGPT):
    """TransferModularBrainGPT with optional bidder removal for apples-to-apples routing ablations."""

    def __init__(self, cfg: ModelConfig, use_bidder: bool = False):
        super().__init__(cfg=cfg, n_regions=1, per_region_ln=True, per_region_pos=False)
        self.use_bidder = bool(use_bidder)
        if not self.use_bidder:
            self.bidders = nn.ModuleList()

    def spawn_with_parent(self, parent_idx: int = -1, init_mode: str = "full_parent", freeze_existing: bool = True) -> int:
        if self.use_bidder:
            return super().spawn_with_parent(parent_idx=parent_idx, init_mode=init_mode, freeze_existing=freeze_existing)
        # Re-use parent logic without adding a bidder
        if freeze_existing:
            self._freeze_all_existing()
        new_emb = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        new_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)
        src = -1 if init_mode == "full_cold" else (0 if init_mode == "exp4_clone_r0" else int(parent_idx))
        if src >= 0:
            with torch.no_grad():
                new_emb.weight.copy_(self.tok_embs[src].weight.detach())
                new_head.weight.copy_(self.lm_heads[src].weight.detach())
        else:
            nn.init.normal_(new_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(new_head.weight, mean=0.0, std=0.02)
        self.tok_embs.append(new_emb)
        self.lm_heads.append(new_head)
        if self.per_region_ln and self.ln_f_list is not None:
            nlf = nn.LayerNorm(self.cfg.d_model)
            if src >= 0:
                with torch.no_grad():
                    nlf.weight.copy_(self.ln_f_list[src].weight.detach())
                    nlf.bias.copy_(self.ln_f_list[src].bias.detach())
            self.ln_f_list.append(nlf)
        for blk in self.blocks:
            ln1, ln2 = nn.LayerNorm(blk.d_model), nn.LayerNorm(blk.d_model)
            if src >= 0:
                with torch.no_grad():
                    ln1.weight.copy_(blk.ln1_list[src].weight.detach())
                    ln1.bias.copy_(blk.ln1_list[src].bias.detach())
                    ln2.weight.copy_(blk.ln2_list[src].weight.detach())
                    ln2.bias.copy_(blk.ln2_list[src].bias.detach())
            blk.ln1_list.append(ln1)
            blk.ln2_list.append(ln2)
            from core.modular_brain import ExpertFFN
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
        self.parent_ids.append(src)
        self.n_regions += 1
        return self.n_regions - 1

    @torch.no_grad()
    def candidate_parent_losses(self, probe_batch: torch.Tensor) -> List[float]:
        return [float(self._forward_single_region(probe_batch, e).mean().item()) for e in range(self.n_regions)]

    def count_params(self) -> dict:
        d = super().count_params()
        d["shared_basis_params"] = 0
        d["child_delta_params"] = int(d["total_lm_params"] - d["base_r0_params"])
        return d
