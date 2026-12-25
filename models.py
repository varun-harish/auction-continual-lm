"""
SmallGPT causal transformer, embedded LightweightBidder head, and low-rank LM-head
validation-gradient credit assignment.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from flops import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, max_seq_len, max_seq_len))

    def forward(
        self,
        x: torch.Tensor,
        region_ids: Optional[torch.Tensor] = None,
        attn_adapters: Optional[nn.ModuleList] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        if attn_adapters is not None and region_ids is not None:
            dqkv = torch.zeros_like(qkv)
            for e, ad in enumerate(attn_adapters):
                mask = region_ids == e
                if torch.any(mask):
                    dqkv[mask] = ad.qkv_delta(x[mask])
            qkv = qkv + dqkv
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_head))
        att = att.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(y)
        if attn_adapters is not None and region_ids is not None:
            dproj = torch.zeros_like(out)
            for e, ad in enumerate(attn_adapters):
                mask = region_ids == e
                if torch.any(mask):
                    dproj[mask] = ad.proj_delta(y[mask])
            out = out + dproj
        return out


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class LightweightBidder(nn.Module):
    """
    Lightweight bidder head living inside each transformer model.

    Reads the parent model's token embeddings (detached so bidder loss never distorts LM
    representations), runs a depthwise 1D conv (kernel=3) for local bigram/trigram sensitivity
    (allowing detection of unigram-matched token-shuffled junk), pools mean & std of raw and
    convolved features + 2 surface stats, and maps to a scalar utility estimate via a 2-layer MLP.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        k = cfg.bidder_conv_k
        h = cfg.bidder_hidden
        # Small grouped conv (groups=16) mixes local 3-grams while staying ~0.2% FLOPs
        self.conv = nn.Conv1d(d, d, kernel_size=k, padding=k // 2, groups=cfg.bidder_conv_groups)
        self.norm_mr = nn.LayerNorm(d)
        self.norm_sr = nn.LayerNorm(d)
        self.norm_mc = nn.LayerNorm(d)
        self.norm_sc = nn.LayerNorm(d)
        in_dim = 4 * d + 2
        self.fc1 = nn.Linear(in_dim, h)
        self.fc2 = nn.Linear(h, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        tok_ids: torch.Tensor,
        tok_emb_weight: torch.Tensor,
        unigram_nll: torch.Tensor,
    ) -> torch.Tensor:
        # tok_ids: (B, T)
        with torch.no_grad():
            # Unit-normalize embedding table rows so bidder input scale is invariant from step 0
            w_norm = F.normalize(tok_emb_weight.detach(), dim=-1)
            emb = F.embedding(tok_ids, w_norm)  # (B, T, d)
            sorted_ids, _ = torch.sort(tok_ids, dim=1)
            uniq = 1.0 + (sorted_ids[:, 1:] != sorted_ids[:, :-1]).float().sum(dim=1)
            uniq_ratio = ((uniq / float(tok_ids.shape[1])) - 0.5).unsqueeze(-1)  # centered O(1)
            uni_mean = (unigram_nll[tok_ids].mean(dim=1, keepdim=True) - 4.5) / 1.5

        mean_raw = self.norm_mr(emb.mean(dim=1))
        std_raw = self.norm_sr(emb.std(dim=1, unbiased=False))

        c = F.gelu(self.conv(emb.transpose(1, 2))).transpose(1, 2)  # (B, T, d)
        mean_conv = self.norm_mc(c.mean(dim=1))
        std_conv = self.norm_sc(c.std(dim=1, unbiased=False))

        feat = torch.cat([mean_raw, std_raw, mean_conv, std_conv, uniq_ratio, uni_mean], dim=-1)
        return self.fc2(F.gelu(self.fc1(feat))).squeeze(-1)  # (B,)


class SmallGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.seq_len)
                for _ in range(cfg.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Untied lm_head so lm_head gradient alignment does not conflate embedding gradients
        # and matches standard exact FLOP accounting.
        self.bidder = LightweightBidder(cfg)

        self.apply(self._init_weights)
        # Re-zero bidder output layer so initial bids start neutral
        nn.init.zeros_(self.bidder.fc2.weight)
        nn.init.zeros_(self.bidder.fc2.bias)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def lm_parameters(self):
        """Parameters of the language model ONLY (excluding the internal bidder head)."""
        bidder_ids = {id(p) for p in self.bidder.parameters()}
        return [p for p in self.parameters() if id(p) not in bidder_ids]

    def bidder_parameters(self):
        return list(self.bidder.parameters())

    def score_bids(self, x: torch.Tensor, unigram_nll: torch.Tensor) -> torch.Tensor:
        """Run cheap internal bidder preview on candidate input sequences x: (B, T)."""
        return self.bidder(x, self.tok_emb.weight, unigram_nll)

    def forward(
        self,
        seqs: torch.Tensor,
        return_hidden: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        seqs: (B, T+1) token sequences.
        Returns: (logits (B, T, V), loss_per_seq (B,), last_hidden (B, T, d) or None).
        """
        x = seqs[:, :-1]
        y = seqs[:, 1:]
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        logits = self.lm_head(h)

        # Per-sequence mean cross-entropy
        loss_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="none",
        ).view(B, T)
        loss_per_seq = loss_tok.mean(dim=1)
        return logits, loss_per_seq, (h if return_hidden else None)


class LowRankValGrad:
    """
    Maintains an EMA-smoothed G_val = dL(probe_val)/dW_head and its rank-r SVD for a single
    model, enabling low-lag per-sample first-order validation-gradient alignment without
    materializing per-sample weight gradients or causing 40-round bang-bang jumps.
    """

    def __init__(self, rank: int = 16):
        self.rank = rank
        self.G_ema: Optional[torch.Tensor] = None     # (V, d)
        self.U_r: Optional[torch.Tensor] = None       # (V, r)
        self.S_r: Optional[torch.Tensor] = None       # (r,)
        self.V_r: Optional[torch.Tensor] = None       # (d, r)
        self.scale_ema: float = 1.0
        self.initialized: bool = False

    @torch.no_grad()
    def refresh(self, model: SmallGPT, probe_seqs: torch.Tensor, ema_beta: float = 1.0) -> None:
        """
        Compute batch gradient G_batch = dL(probe_seqs)/dW_head via 1 forward pass + analytic
        head grad, blend into G_ema with weight ema_beta (1.0 on initial call), and update SVD.
        """
        model.eval()
        logits, _, h = model(probe_seqs, return_hidden=True)
        y = probe_seqs[:, 1:]  # (B, T)
        B, T, V = logits.shape
        probs = F.softmax(logits, dim=-1)
        probs.scatter_add_(
            2,
            y.unsqueeze(-1),
            torch.full((B, T, 1), -1.0, device=logits.device, dtype=logits.dtype),
        )
        delta = probs / float(B * T)  # (B, T, V)

        G_batch = torch.einsum("btv,btd->vd", delta, h)
        if self.G_ema is None or ema_beta >= 1.0:
            self.G_ema = G_batch
        else:
            self.G_ema = (1.0 - ema_beta) * self.G_ema + ema_beta * G_batch

        U, S, Vh = torch.linalg.svd(self.G_ema, full_matrices=False)
        r = min(self.rank, S.shape[0])
        self.U_r = U[:, :r].contiguous()      # (V, r)
        self.S_r = S[:r].contiguous()         # (r,)
        self.V_r = Vh[:r, :].T.contiguous()   # (d, r)
        model.train()

    @torch.no_grad()
    def compute_alignment(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        hidden: torch.Tensor,
        update_scale: bool = True,
    ) -> torch.Tensor:
        """
        Compute normalized per-sample alignment:
          raw_v(x) = < dL(x)/dW_head, G_val_r >
                   = (1/T) * sum_t ((delta_t @ U_r) * S_r) . (h_t @ V_r)
        Normalized by running EMA of |raw_v| (preserves relative magnitude across samples
        while keeping targets O(1) across training steps).
        """
        assert self.U_r is not None
        B, T, V = logits.shape
        probs = F.softmax(logits.detach(), dim=-1)
        probs.scatter_add_(
            2,
            targets.unsqueeze(-1),
            torch.full((B, T, 1), -1.0, device=logits.device, dtype=logits.dtype),
        )
        delta = probs / float(T)  # (B, T, V)

        # Project into rank-r space
        a = torch.matmul(delta, self.U_r) * self.S_r  # (B, T, r)
        b = torch.matmul(hidden.detach(), self.V_r)   # (B, T, r)
        raw_v = (a * b).sum(dim=(1, 2))               # (B,)

        if update_scale and raw_v.numel() > 0:
            pos = raw_v[raw_v > 0.0]
            cur_scale = (
                float(pos.mean().item())
                if pos.numel() > 0
                else float(raw_v.abs().mean().item())
            ) + 1e-8
            if not self.initialized:
                self.scale_ema = cur_scale
                self.initialized = True
            else:
                self.scale_ema = 0.9 * self.scale_ema + 0.1 * cur_scale

        return raw_v / (self.scale_ema + 1e-8)
