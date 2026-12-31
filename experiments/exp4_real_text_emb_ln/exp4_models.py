"""
Full per-region Embedding + LM-Head + LayerNorm (+ optional pos_emb) ModularBrainGPT
for Experiment 4.

Motivated by Experiment 1's root-cause ablation:
  - Frozen shared attention from Stage 0 was NOT the bottleneck to joint_oracle.
  - Per-region full tok_emb + lm_head eliminated the +0.435 nat bottleneck of rank-16
    low-rank adapters (matching full unfrozen training), and unfreezing LN + pos_emb
    provided an additional -0.164 nats.

Here, each region e owns:
  - tok_emb[e]     : nn.Embedding(V, d)
  - lm_head[e]     : nn.Linear(d, V, bias=False)
  - ln1[e], ln2[e] : nn.LayerNorm(d) per transformer block (if per_region_ln=True)
  - ln_f[e]        : nn.LayerNorm(d) final norm (if per_region_ln=True)
  - pos_emb[e]     : nn.Embedding(T, d) (optional, if per_region_pos=True)
  - ffn[e]         : ExpertFFN(d, d_ff) per transformer block
  - bidder[e]      : LightweightBidder (reads frozen Stage-0 tok_emb[0] reference)

Shared and permanently frozen after Region 0 spawns:
  - blocks[l].attn (CausalSelfAttention)
  - pos_emb (if per_region_pos=False)
  - ln1 / ln2 / ln_f (if per_region_ln=False)

Because exactly ONE region executes per sequence and there is NO extra RegionalAdapter,
the active forward+backward matmul/activation FLOPs per sequence equal dense SmallGPT
exactly (cheaper than rank-16 RegionalAdapter, especially at V=2048-4096).
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.flops import ModelConfig
from core.models import CausalSelfAttention, LightweightBidder
from core.modular_brain import ExpertFFN


class Exp4TransformerBlock(nn.Module):
    """Transformer block with frozen-after-R0 shared attention and per-region FFN (+ optional LN)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_seq_len: int,
        n_regions: int = 1,
        per_region_ln: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.per_region_ln = per_region_ln
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
        if per_region_ln:
            self.ln1_list = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_regions)])
            self.ln2_list = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_regions)])
        else:
            self.ln1_shared = nn.LayerNorm(d_model)
            self.ln2_shared = nn.LayerNorm(d_model)
        self.regions = nn.ModuleList([ExpertFFN(d_model, d_ff) for _ in range(n_regions)])

    def freeze_for_spawn(self) -> None:
        for p in self.attn.parameters():
            p.requires_grad = False
        if self.per_region_ln:
            for ln in self.ln1_list:
                for p in ln.parameters():
                    p.requires_grad = False
            for ln in self.ln2_list:
                for p in ln.parameters():
                    p.requires_grad = False
        else:
            for p in self.ln1_shared.parameters():
                p.requires_grad = False
            for p in self.ln2_shared.parameters():
                p.requires_grad = False
        for reg in self.regions:
            for p in reg.parameters():
                p.requires_grad = False

    def add_region(self, init_mode: str = "clone_r0") -> None:
        if self.per_region_ln:
            ln1 = nn.LayerNorm(self.d_model)
            ln2 = nn.LayerNorm(self.d_model)
            if init_mode == "clone_r0":
                with torch.no_grad():
                    ln1.weight.copy_(self.ln1_list[0].weight.detach())
                    ln1.bias.copy_(self.ln1_list[0].bias.detach())
                    ln2.weight.copy_(self.ln2_list[0].weight.detach())
                    ln2.bias.copy_(self.ln2_list[0].bias.detach())
            self.ln1_list.append(ln1)
            self.ln2_list.append(ln2)
        reg = ExpertFFN(self.d_model, self.d_ff)
        nn.init.normal_(reg.fc1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(reg.fc1.bias)
        nn.init.normal_(reg.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(reg.fc2.bias)
        self.regions.append(reg)

    def forward_region(self, x: torch.Tensor, region_idx: int) -> torch.Tensor:
        ln1 = self.ln1_list[region_idx] if self.per_region_ln else self.ln1_shared
        ln2 = self.ln2_list[region_idx] if self.per_region_ln else self.ln2_shared
        x = x + self.attn(ln1(x))
        x = x + self.regions[region_idx](ln2(x))
        return x


class FullEHModularBrainGPT(nn.Module):
    """
    Auction-routed ModularBrainGPT where each region owns full tok_emb, lm_head,
    ExpertFFN, and optionally per-region LayerNorms and pos_emb.
    Zero adapter FLOPs; exact dense active FLOPs per sequence.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        n_regions: int = 1,
        per_region_ln: bool = True,
        per_region_pos: bool = False,
        eh_init_mode: str = "clone_r0",
    ):
        super().__init__()
        self.cfg = cfg
        self.method = "auction_moe"
        self.n_regions = n_regions
        self.per_region_ln = per_region_ln
        self.per_region_pos = per_region_pos
        self.eh_init_mode = eh_init_mode
        self.adapter_rank = 0  # No low-rank adapter

        self.tok_embs = nn.ModuleList(
            [nn.Embedding(cfg.vocab_size, cfg.d_model) for _ in range(n_regions)]
        )
        if per_region_pos:
            self.pos_embs: Optional[nn.ModuleList] = nn.ModuleList(
                [nn.Embedding(cfg.seq_len, cfg.d_model) for _ in range(n_regions)]
            )
            self.pos_emb_shared: Optional[nn.Embedding] = None
        else:
            self.pos_embs = None
            self.pos_emb_shared = nn.Embedding(cfg.seq_len, cfg.d_model)

        self.blocks = nn.ModuleList(
            [
                Exp4TransformerBlock(
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.d_ff,
                    cfg.seq_len,
                    n_regions=n_regions,
                    per_region_ln=per_region_ln,
                )
                for _ in range(cfg.n_layers)
            ]
        )

        if per_region_ln:
            self.ln_f_list: Optional[nn.ModuleList] = nn.ModuleList(
                [nn.LayerNorm(cfg.d_model) for _ in range(n_regions)]
            )
            self.ln_f_shared: Optional[nn.LayerNorm] = None
        else:
            self.ln_f_list = None
            self.ln_f_shared = nn.LayerNorm(cfg.d_model)

        self.lm_heads = nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.vocab_size, bias=False) for _ in range(n_regions)]
        )
        self.bidders = nn.ModuleList([LightweightBidder(cfg) for _ in range(n_regions)])

        self.apply(self._init_weights)
        for b in self.bidders:
            nn.init.zeros_(b.fc2.weight)
            nn.init.zeros_(b.fc2.bias)

    @property
    def tok_emb(self) -> nn.Embedding:
        """Frozen Stage-0 reference embedding used by bidders (zero drift for old regions)."""
        return self.tok_embs[0]

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def lm_parameters(self) -> List[nn.Parameter]:
        bidder_ids = {id(p) for b in self.bidders for p in b.parameters()}
        return [p for p in self.parameters() if id(p) not in bidder_ids and p.requires_grad]

    def count_params(self) -> dict:
        bidder_ids = {id(p) for b in self.bidders for p in b.parameters()}
        total_lm = sum(p.numel() for p in self.parameters() if id(p) not in bidder_ids)
        total_bid = sum(p.numel() for b in self.bidders for p in b.parameters())
        # Active LM params for one sequence traversing a single region
        active = self.tok_embs[0].weight.numel() + self.lm_heads[0].weight.numel()
        active += (
            self.pos_embs[0].weight.numel()
            if self.per_region_pos and self.pos_embs is not None
            else self.pos_emb_shared.weight.numel()
        )
        active += (
            sum(p.numel() for p in self.ln_f_list[0].parameters())
            if self.per_region_ln and self.ln_f_list is not None
            else sum(p.numel() for p in self.ln_f_shared.parameters())
        )
        for blk in self.blocks:
            active += sum(p.numel() for p in blk.attn.parameters())
            active += sum(p.numel() for p in blk.regions[0].parameters())
            if blk.per_region_ln:
                active += sum(p.numel() for p in blk.ln1_list[0].parameters())
                active += sum(p.numel() for p in blk.ln2_list[0].parameters())
            else:
                active += sum(p.numel() for p in blk.ln1_shared.parameters())
                active += sum(p.numel() for p in blk.ln2_shared.parameters())
        return {
            "total_lm_params": int(total_lm),
            "active_lm_params_per_seq": int(active),
            "total_bidder_params": int(total_bid),
        }

    def spawn_new_region(self, freeze_existing: bool = True) -> int:
        if freeze_existing:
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

        new_emb = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        new_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)
        if self.eh_init_mode == "clone_r0":
            with torch.no_grad():
                new_emb.weight.copy_(self.tok_embs[0].weight.detach())
                new_head.weight.copy_(self.lm_heads[0].weight.detach())
        elif self.eh_init_mode == "fresh":
            nn.init.normal_(new_emb.weight, mean=0.0, std=0.02)
            nn.init.normal_(new_head.weight, mean=0.0, std=0.02)
        else:
            raise ValueError(f"Unknown eh_init_mode: {self.eh_init_mode}")
        self.tok_embs.append(new_emb)
        self.lm_heads.append(new_head)

        if self.per_region_pos and self.pos_embs is not None:
            new_pos = nn.Embedding(self.cfg.seq_len, self.cfg.d_model)
            if self.eh_init_mode == "clone_r0":
                with torch.no_grad():
                    new_pos.weight.copy_(self.pos_embs[0].weight.detach())
            else:
                nn.init.normal_(new_pos.weight, mean=0.0, std=0.02)
            self.pos_embs.append(new_pos)

        if self.per_region_ln and self.ln_f_list is not None:
            new_ln_f = nn.LayerNorm(self.cfg.d_model)
            if self.eh_init_mode == "clone_r0":
                with torch.no_grad():
                    new_ln_f.weight.copy_(self.ln_f_list[0].weight.detach())
                    new_ln_f.bias.copy_(self.ln_f_list[0].bias.detach())
            self.ln_f_list.append(new_ln_f)

        for blk in self.blocks:
            blk.add_region(init_mode=self.eh_init_mode)

        new_b = LightweightBidder(self.cfg)
        new_b.apply(self._init_weights)
        nn.init.zeros_(new_b.fc2.weight)
        nn.init.zeros_(new_b.fc2.bias)
        self.bidders.append(new_b)

        self.n_regions += 1
        return self.n_regions - 1

    def score_all_bidders(self, x: torch.Tensor, unigram_nll: torch.Tensor) -> torch.Tensor:
        ref_w = self.tok_embs[0].weight
        return torch.stack([b(x, ref_w, unigram_nll) for b in self.bidders], dim=1)

    def _forward_single_region(self, seqs_e: torch.Tensor, region_idx: int) -> torch.Tensor:
        x = seqs_e[:, :-1]
        y = seqs_e[:, 1:]
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        pe = self.pos_embs[region_idx] if (self.per_region_pos and self.pos_embs is not None) else self.pos_emb_shared
        h = self.tok_embs[region_idx](x) + pe(pos)
        for blk in self.blocks:
            h = blk.forward_region(h, region_idx)
        ln_f = self.ln_f_list[region_idx] if (self.per_region_ln and self.ln_f_list is not None) else self.ln_f_shared
        logits = self.lm_heads[region_idx](ln_f(h))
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
        del gate_weights  # Unused for hard top-1 auction routing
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
        # Preserve autograd cleanly across active and frozen regions
        order = torch.cat(idxs, dim=0)
        vals = torch.cat(parts, dim=0)
        return out.scatter(0, order, vals)
