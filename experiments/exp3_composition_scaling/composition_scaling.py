"""
Experiment 3: Cross-Region Top-2 Composition & Demand-Driven Asymmetric Capacity Scaling.

Tests two hypotheses inside a single Modular Brain at exact equal FLOPs:
  - Part A (Top-2 Cross-Region Composition):
      Train specialized regions (E=4) on pure domains [stories, python, math, json_sql].
      Evaluate on pure domains AND held-out hybrid sequences (concat 32+32 and interleaved
      16+16+16+16, covering python+math, stories+json_sql, and all 6 domain pairs).
      Compare Top-1 routing vs. Top-2 bid-weighted co-activation (zero-shot eval, adaptive
      bid-gap gated eval, trained half-width d_ff=128 equal-active-FLOP, trained full-width
      d_ff=256 strictly billed 2x FFN FLOPs) vs. dense and std_moe_lb.
  - Part B (Demand-Driven Asymmetric Capacity Scaling):
      Given a fixed total FFN width/parameter budget across 4 regions (sum(d_ff) = 1024),
      test live function-preserving reallocation (Net2Net zero-shock widening + norm-product
      pruning with AdamW state slicing) triggered by steady-state loss/bid saturation vs.
      normalized FFN gradient demand vs. inverted control vs. uniform d_ff=256 vs. oracle
      fixed asymmetric widths, all strictly billed per executed region width at equal total FLOPs.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.data import DOMAIN_NAMES
from core.flops import (
    ModelConfig,
    bidder_forward_flops_per_seq,
    bidder_train_flops_per_seq,
    gpt_forward_flops_per_seq,
)
from core.models import CausalSelfAttention, LightweightBidder
from core.modular_brain import (
    ExpertFFN,
    RegionReplayBuffer,
    RegionalAdapter,
    SequenceRouter,
    compute_nmi_and_purity,
    router_flops_per_seq,
)


# ---------------------------------------------------------------------------
# Exact FLOP accounting for variable-width regions, adapters, and Top-K routing
# ---------------------------------------------------------------------------

def backbone_fwd_flops_per_seq(cfg: ModelConfig) -> float:
    """Exact forward FLOPs for shared attention + norms + LM head + CE softmax (no FFN)."""
    T = cfg.seq_len
    d = cfg.d_model
    L = cfg.n_layers
    H = cfg.n_heads
    V = cfg.vocab_size
    block_no_ffn = (
        8 * T * d * d
        + 4 * T * T * d
        + 10 * T * d
        + 5 * H * T * T
    )
    head_flops = 2 * T * d * V + 7 * T * V + 5 * T * d
    return float(L * block_no_ffn + head_flops)


def ffn_fwd_flops_per_seq(cfg: ModelConfig, d_ff: int) -> float:
    """Exact forward FLOPs for one regional FFN stack across all L blocks."""
    return float(cfg.n_layers * 4 * cfg.seq_len * cfg.d_model * d_ff)


def adapter_fwd_flops_per_seq(cfg: ModelConfig, rank: int) -> float:
    """Exact forward FLOPs for one rank-r regional emb + head adapter."""
    if rank <= 0:
        return 0.0
    T, d, V = cfg.seq_len, cfg.d_model, cfg.vocab_size
    return float(2 * T * rank * d + 2 * T * d * rank + 2 * T * rank * V)


def sequence_train_flops(
    cfg: ModelConfig,
    region_widths: List[int],
    active_region_ids: np.ndarray,
    active_mask: Optional[np.ndarray] = None,
    adapter_rank: int = 0,
) -> float:
    """
    Exact fwd+bwd (3x fwd) FLOPs for a batch given per-sequence executed regions.
    active_region_ids: (B, K) int indices
    active_mask: optional (B, K) bool mask indicating slots with weight > 0
    """
    B, K = active_region_ids.shape
    base = backbone_fwd_flops_per_seq(cfg) * B
    ad_1 = adapter_fwd_flops_per_seq(cfg, adapter_rank)
    ffn_lookup = np.array([ffn_fwd_flops_per_seq(cfg, w) for w in region_widths], dtype=np.float64)
    if active_mask is None:
        ffn_tot = float(ffn_lookup[active_region_ids].sum())
        ad_tot = float(B * K) * ad_1
    else:
        ids_exec = active_region_ids[active_mask]
        ffn_tot = float(ffn_lookup[ids_exec].sum())
        ad_tot = float(active_mask.sum()) * ad_1
    return 3.0 * (base + ffn_tot + ad_tot)


# Sanity identity check at import time (matches flops.py exactly)
_TEST_CFG = ModelConfig()
assert abs(
    (backbone_fwd_flops_per_seq(_TEST_CFG) + ffn_fwd_flops_per_seq(_TEST_CFG, _TEST_CFG.d_ff))
    - gpt_forward_flops_per_seq(_TEST_CFG)
) < 1e-6


# ---------------------------------------------------------------------------
# Variable-width, Top-K composable Modular Transformer
# ---------------------------------------------------------------------------

class ComposableBlock(nn.Module):
    """Transformer block with shared attention and E variable-width regional FFNs."""

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, region_widths: List[int]):
        super().__init__()
        self.d_model = d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.regions = nn.ModuleList([ExpertFFN(d_model, w) for w in region_widths])

    def forward(
        self,
        x: torch.Tensor,
        region_ids: torch.Tensor,
        region_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        x: (B, T, d)
        region_ids: (B, K) int64 indices of selected regions
        region_weights: (B, K) float32 weights (zero entries are skipped without executing)
        """
        x = x + self.attn(self.ln1(x))
        h = self.ln2(x)
        ffn_out = torch.zeros_like(h)
        K = region_ids.shape[1]
        for e, reg in enumerate(self.regions):
            # Aggregate mask across all K slots so each region runs at most once per batch
            # on the union of sequences that assign positive weight to it.
            pos_weight = torch.zeros(h.shape[0], dtype=h.dtype, device=h.device)
            for k in range(K):
                m_k = (region_ids[:, k] == e) & (region_weights[:, k] > 0.0)
                if torch.any(m_k):
                    pos_weight[m_k] = pos_weight[m_k] + region_weights[m_k, k]
            mask = pos_weight > 0.0
            if torch.any(mask):
                out_e = reg(h[mask])
                ffn_out[mask] = ffn_out[mask] + out_e * pos_weight[mask].view(-1, 1, 1)
        return x + ffn_out


class ComposableModularGPT(nn.Module):
    """
    Unified variable-width SmallGPT supporting Top-1 and Top-2 weighted co-activation.
    Supports methods: 'dense', 'std_moe_lb', 'auction_moe'.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        method: str,
        region_widths: List[int],
        adapter_rank: int = 16,
    ):
        super().__init__()
        self.cfg = cfg
        self.method = method
        self.region_widths = [cfg.d_ff] if method == "dense" else list(region_widths)
        self.n_regions = len(self.region_widths)
        self.adapter_rank = 0 if method == "dense" else adapter_rank

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                ComposableBlock(cfg.d_model, cfg.n_heads, cfg.seq_len, self.region_widths)
                for _ in range(cfg.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.adapters: Optional[nn.ModuleList] = (
            nn.ModuleList(
                [
                    RegionalAdapter(cfg.vocab_size, cfg.d_model, self.adapter_rank)
                    for _ in range(self.n_regions)
                ]
            )
            if (method != "dense" and self.adapter_rank > 0)
            else None
        )
        self.router: Optional[SequenceRouter] = (
            SequenceRouter(cfg.d_model, self.n_regions) if method == "std_moe_lb" else None
        )
        self.bidders: Optional[nn.ModuleList] = (
            nn.ModuleList([LightweightBidder(cfg) for _ in range(self.n_regions)])
            if method == "auction_moe"
            else None
        )

        self.apply(self._init_weights)
        if self.adapters is not None:
            for a in self.adapters:
                nn.init.zeros_(a.emb_b.weight)
                nn.init.zeros_(a.head_b.weight)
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
        bidder_ids = set()
        if self.bidders is not None:
            for b in self.bidders:
                for p in b.parameters():
                    bidder_ids.add(id(p))
        return [p for p in self.parameters() if id(p) not in bidder_ids and p.requires_grad]

    def total_ffn_params(self) -> int:
        return sum(
            p.numel()
            for blk in self.blocks
            for reg in blk.regions
            for p in reg.parameters()
        )

    def score_all_bidders(self, x: torch.Tensor, unigram_nll: torch.Tensor) -> torch.Tensor:
        assert self.bidders is not None
        scores = [b(x, self.tok_emb.weight, unigram_nll) for b in self.bidders]
        return torch.stack(scores, dim=1)  # (B, E)

    def forward_weighted(
        self,
        seqs: torch.Tensor,
        region_ids: torch.Tensor,
        region_weights: torch.Tensor,
        return_tok_loss: bool = False,
        use_adapters: bool = True,
    ) -> torch.Tensor:
        """
        seqs: (B, T+1)
        region_ids: (B, K) int64
        region_weights: (B, K) float32
        Returns (B,) mean loss per sequence, or (B, T) token losses if return_tok_loss=True.
        """
        x = seqs[:, :-1]
        y = seqs[:, 1:]
        B, T = x.shape
        K = region_ids.shape[1]
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)

        if self.adapters is not None and use_adapters:
            emb_d = torch.zeros_like(h)
            for e, ad in enumerate(self.adapters):
                pos_w = torch.zeros(B, dtype=h.dtype, device=h.device)
                for k in range(K):
                    m_k = (region_ids[:, k] == e) & (region_weights[:, k] > 0.0)
                    if torch.any(m_k):
                        pos_w[m_k] = pos_w[m_k] + region_weights[m_k, k]
                mask = pos_w > 0.0
                if torch.any(mask):
                    emb_d[mask] = emb_d[mask] + ad.emb_delta(x[mask]) * pos_w[mask].view(-1, 1, 1)
            h = h + emb_d

        for blk in self.blocks:
            h = blk(h, region_ids, region_weights)

        h = self.ln_f(h)
        logits = self.lm_head(h)

        if self.adapters is not None and use_adapters:
            head_d = torch.zeros_like(logits)
            for e, ad in enumerate(self.adapters):
                pos_w = torch.zeros(B, dtype=logits.dtype, device=logits.device)
                for k in range(K):
                    m_k = (region_ids[:, k] == e) & (region_weights[:, k] > 0.0)
                    if torch.any(m_k):
                        pos_w[m_k] = pos_w[m_k] + region_weights[m_k, k]
                mask = pos_w > 0.0
                if torch.any(mask):
                    head_d[mask] = head_d[mask] + ad.head_delta(h[mask]) * pos_w[mask].view(-1, 1, 1)
            logits = logits + head_d

        loss_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="none",
        ).view(B, T)
        if return_tok_loss:
            return loss_tok
        return loss_tok.mean(dim=1)

    def reallocate_capacity(
        self,
        donor_idx: int,
        recip_idx: int,
        delta: int,
        opt: Optional[torch.optim.AdamW] = None,
    ) -> None:
        """
        Transfer `delta` FFN hidden units from donor_idx to recip_idx across all blocks:
          - Donor: magnitude-prune the `delta` lowest-importance neurons ranked by
                   sum_over_blocks? No, independently per block by ||fc1[j]||_2 * ||fc2[:, j]||_2.
          - Recipient: Net2Net-style zero-shock widening (new fc1 rows ~ N(0, 0.02),
                       new fc2 columns = 0.0) so output tensor is EXACTLY preserved at step t.
          - Preserves AdamW momentum/variance state for all surviving neurons cleanly.
        """
        assert donor_idx != recip_idx and delta > 0
        assert self.region_widths[donor_idx] > delta

        # Capture existing AdamW state before replacing Module objects
        saved_state: Dict[int, Dict[str, Any]] = {}
        if opt is not None:
            for p, st in opt.state.items():
                if st:
                    saved_state[id(p)] = {
                        k: v.clone() if torch.is_tensor(v) else v
                        for k, v in st.items()
                    }

        new_donor_w = self.region_widths[donor_idx] - delta
        new_recip_w = self.region_widths[recip_idx] + delta
        new_param_state_map: List[Tuple[nn.Parameter, Dict[str, Any]]] = []

        with torch.no_grad():
            for blk in self.blocks:
                # ---- Donor pruning ----
                old_d = blk.regions[donor_idx]
                w1_d, b1_d = old_d.fc1.weight.data, old_d.fc1.bias.data
                w2_d, b2_d = old_d.fc2.weight.data, old_d.fc2.bias.data
                imp = torch.norm(w1_d, dim=1) * torch.norm(w2_d, dim=0)
                _, keep_idx = torch.topk(imp, k=new_donor_w, largest=True, sorted=True)
                keep_idx, _ = torch.sort(keep_idx)

                new_d = ExpertFFN(self.cfg.d_model, new_donor_w)
                new_d.fc1.weight.data.copy_(w1_d[keep_idx])
                new_d.fc1.bias.data.copy_(b1_d[keep_idx])
                new_d.fc2.weight.data.copy_(w2_d[:, keep_idx])
                new_d.fc2.bias.data.copy_(b2_d)

                if opt is not None:
                    for old_p, new_p, dim, idx in [
                        (old_d.fc1.weight, new_d.fc1.weight, 0, keep_idx),
                        (old_d.fc1.bias, new_d.fc1.bias, 0, keep_idx),
                        (old_d.fc2.weight, new_d.fc2.weight, 1, keep_idx),
                        (old_d.fc2.bias, new_d.fc2.bias, None, None),
                    ]:
                        st = saved_state.get(id(old_p))
                        if st is not None:
                            new_st = {}
                            for k, v in st.items():
                                if torch.is_tensor(v) and v.shape == old_p.shape:
                                    new_st[k] = v.index_select(dim, idx).contiguous() if dim is not None else v.clone()
                                else:
                                    new_st[k] = v.clone() if torch.is_tensor(v) else v
                            new_param_state_map.append((new_p, new_st))
                blk.regions[donor_idx] = new_d

                # ---- Recipient zero-shock widening ----
                old_r = blk.regions[recip_idx]
                old_rw = self.region_widths[recip_idx]
                new_r = ExpertFFN(self.cfg.d_model, new_recip_w)
                # Copy existing neurons
                new_r.fc1.weight.data[:old_rw].copy_(old_r.fc1.weight.data)
                new_r.fc1.bias.data[:old_rw].copy_(old_r.fc1.bias.data)
                new_r.fc2.weight.data[:, :old_rw].copy_(old_r.fc2.weight.data)
                new_r.fc2.bias.data.copy_(old_r.fc2.bias.data)
                # Initialize new neurons: random fc1 rows, ZERO fc2 columns -> zero output shock!
                nn.init.normal_(new_r.fc1.weight.data[old_rw:], mean=0.0, std=0.02)
                nn.init.zeros_(new_r.fc1.bias.data[old_rw:])
                nn.init.zeros_(new_r.fc2.weight.data[:, old_rw:])

                if opt is not None:
                    for old_p, new_p, dim in [
                        (old_r.fc1.weight, new_r.fc1.weight, 0),
                        (old_r.fc1.bias, new_r.fc1.bias, 0),
                        (old_r.fc2.weight, new_r.fc2.weight, 1),
                        (old_r.fc2.bias, new_r.fc2.bias, None),
                    ]:
                        st = saved_state.get(id(old_p))
                        if st is not None:
                            new_st = {}
                            for k, v in st.items():
                                if torch.is_tensor(v) and v.shape == old_p.shape:
                                    buf = torch.zeros_like(new_p.data)
                                    if dim == 0:
                                        buf[:old_rw].copy_(v)
                                    elif dim == 1:
                                        buf[:, :old_rw].copy_(v)
                                    else:
                                        buf.copy_(v)
                                    new_st[k] = buf
                                else:
                                    new_st[k] = v.clone() if torch.is_tensor(v) else v
                            new_param_state_map.append((new_p, new_st))
                blk.regions[recip_idx] = new_r

        self.region_widths[donor_idx] = new_donor_w
        self.region_widths[recip_idx] = new_recip_w

        # Also preserve AdamW state on all unchanged parameters when caller rebuilds opt
        if opt is not None:
            new_opt_params = self.lm_parameters()
            # Caller will construct fresh AdamW; return state map via helper attribute
            # Actually update opt in-place cleanly!
            saved_by_id = saved_state
            new_state_by_id = {id(p): st for p, st in new_param_state_map}
            old_lr = opt.param_groups[0]["lr"]
            old_wd = opt.param_groups[0]["weight_decay"]
            old_betas = opt.param_groups[0]["betas"]
            old_eps = opt.param_groups[0]["eps"]
            opt.state.clear()
            opt.param_groups.clear()
            opt.add_param_group(
                {"params": new_opt_params, "lr": old_lr, "weight_decay": old_wd, "betas": old_betas, "eps": old_eps}
            )
            for p in new_opt_params:
                pid = id(p)
                if pid in new_state_by_id:
                    opt.state[p] = new_state_by_id[pid]
                elif pid in saved_by_id:
                    opt.state[p] = saved_by_id[pid]


# ---------------------------------------------------------------------------
# Held-out Hybrid Sequence Benchmark Builder (Part A)
# ---------------------------------------------------------------------------

def build_hybrid_test_sets(
    test_tokens: torch.Tensor,
    n_per_pair: int = 256,
    seed: int = 12345,
) -> Dict[str, Dict[Tuple[int, int], torch.Tensor]]:
    """
    Construct strictly held-out hybrid test sequences from test_tokens (4, E, T+1)
    for all 6 unordered domain pairs:
      - 'concat'      : first 32 tokens from domain A + last 33 tokens from domain B
      - 'interleaved' : A[0:16] + B[0:16] + A[16:32] + B[16:33]
    Guarantees zero overlap with train_tokens and exact 50/50 domain balance per sequence.
    """
    rng = np.random.default_rng(seed)
    n_dom, n_test, stride = test_tokens.shape
    assert stride == 65, f"Expected seq_len+1 == 65, got {stride}"
    out: Dict[str, Dict[Tuple[int, int], torch.Tensor]] = {"concat": {}, "interleaved": {}}

    for a in range(n_dom):
        for b in range(a + 1, n_dom):
            idx_a = rng.integers(0, n_test, size=n_per_pair)
            idx_b = rng.integers(0, n_test, size=n_per_pair)
            # Alternate which domain goes first across sequences so positional bias cancels
            concat_seqs = []
            inter_seqs = []
            for i in range(n_per_pair):
                sa = test_tokens[a, idx_a[i]]
                sb = test_tokens[b, idx_b[i]]
                if i % 2 == 0:
                    c_seq = torch.cat([sa[:32], sb[:33]], dim=0)
                    i_seq = torch.cat([sa[:16], sb[:16], sa[16:32], sb[16:33]], dim=0)
                else:
                    c_seq = torch.cat([sb[:32], sa[:33]], dim=0)
                    i_seq = torch.cat([sb[:16], sa[:16], sb[16:32], sa[16:33]], dim=0)
                concat_seqs.append(c_seq)
                inter_seqs.append(i_seq)
            out["concat"][(a, b)] = torch.stack(concat_seqs, dim=0)
            out["interleaved"][(a, b)] = torch.stack(inter_seqs, dim=0)
    return out


# ---------------------------------------------------------------------------
# Routing Helper & Evaluation (Pure + Hybrid + Pair Recall + Exact Eval FLOPs)
# ---------------------------------------------------------------------------

def select_topk_routing(
    scores: torch.Tensor,
    top_k: int,
    tau: float = 0.5,
    adaptive_margin: Optional[float] = None,
    straight_through_top1: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Given routing scores (B, E), return (region_ids (B, K), region_weights (B, K)).
    If top_k == 1: exact winner-take-all (or ST-weighted for MoE router training).
    If top_k == 2: softmax(top2_scores / tau), optionally gated back to Top-1 whenever
                   (top1 - top2) > adaptive_margin (saving 50% FFN FLOPs on confident pure prompts!).
    """
    if top_k == 1:
        if straight_through_top1:
            probs = F.softmax(scores, dim=-1)
            top_p, idx = probs.max(dim=-1, keepdim=True)
            w = top_p + (1.0 - top_p).detach()
        else:
            _, idx = scores.max(dim=-1, keepdim=True)
            w = torch.ones_like(idx, dtype=scores.dtype)
        return idx, w

    top_vals, top_idx = torch.topk(scores, k=2, dim=-1)
    w = F.softmax(top_vals / max(tau, 1e-4), dim=-1)
    if adaptive_margin is not None:
        gap = top_vals[:, 0] - top_vals[:, 1]
        use_top1 = gap > adaptive_margin
        if torch.any(use_top1):
            w = w.clone()
            w[use_top1, 0] = 1.0
            w[use_top1, 1] = 0.0
    return top_idx, w


def _infer_domain_owner(conf_mat: np.ndarray) -> Dict[int, int]:
    """Map each pure domain d to its dominant region (argmax of pure-domain confusion matrix)."""
    return {d: int(np.argmax(conf_mat[d])) for d in range(conf_mat.shape[0])}


@torch.no_grad()
def evaluate_composition(
    model: ComposableModularGPT,
    test_tokens: torch.Tensor,
    hybrid_sets: Dict[str, Dict[Tuple[int, int], torch.Tensor]],
    unigram_nll: torch.Tensor,
    top_k: int = 1,
    tau: float = 0.5,
    adaptive_margin: Optional[float] = None,
    use_adapters: bool = True,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """
    Evaluate model on pure domains (0..3) AND hybrid sets ('concat', 'interleaved').
    Measures: loss, active FLOP ratio vs dense (d_ff=256), Top-2 trigger rate,
    NMI/purity on pure domains, and Top-2 pair recall on hybrids.
    """
    model.eval()
    cfg = model.cfg
    dense_fwd_1 = backbone_fwd_flops_per_seq(cfg) + ffn_fwd_flops_per_seq(cfg, cfg.d_ff)

    def run_seqs(seqs: torch.Tensor) -> Tuple[float, np.ndarray, float, float]:
        n_tot = seqs.shape[0]
        total_loss = 0.0
        total_fwd_flops = 0.0
        total_top2_fires = 0.0
        picked_all = []
        for s in range(0, n_tot, batch_size):
            batch = seqs[s : s + batch_size]
            B = batch.shape[0]
            if model.method == "dense":
                r_ids = torch.zeros((B, 1), dtype=torch.long)
                r_w = torch.ones((B, 1), dtype=torch.float32)
                exec_mask = np.ones((B, 1), dtype=bool)
            else:
                if model.method == "std_moe_lb":
                    scores = model.router(batch[:, :-1], model.tok_emb.weight)
                else:
                    scores = model.score_all_bidders(batch[:, :-1], unigram_nll)
                r_ids, r_w = select_topk_routing(
                    scores, top_k=top_k, tau=tau, adaptive_margin=adaptive_margin
                )
                exec_mask = (r_w > 0.0).cpu().numpy()

            losses = model.forward_weighted(batch, r_ids, r_w, use_adapters=use_adapters)
            total_loss += float(losses.sum().item())
            total_top2_fires += float((exec_mask.sum(axis=1) >= 2).sum())
            picked_all.append(r_ids.cpu().numpy())

            # Exact forward FLOP billing (excludes tiny bidder/router overhead for clean active ratio)
            ad_r = model.adapter_rank if use_adapters else 0
            f_tr = sequence_train_flops(
                cfg, model.region_widths, r_ids.cpu().numpy(), active_mask=exec_mask, adapter_rank=ad_r
            )
            total_fwd_flops += f_tr / 3.0

        picked = np.concatenate(picked_all, axis=0)
        return (
            total_loss / float(n_tot),
            picked,
            total_fwd_flops / float(n_tot * dense_fwd_1),
            total_top2_fires / float(n_tot),
        )

    # Pure domains
    conf_mat = np.zeros((4, model.n_regions), dtype=np.int64)
    pure_losses: List[float] = []
    pure_flops_ratios: List[float] = []
    pure_top2_rates: List[float] = []
    for d in range(4):
        l_d, picked_d, fl_r, t2_r = run_seqs(test_tokens[d])
        pure_losses.append(l_d)
        pure_flops_ratios.append(fl_r)
        pure_top2_rates.append(t2_r)
        for r in picked_d[:, 0]:
            conf_mat[d, int(r)] += 1

    nmi, purity, active = compute_nmi_and_purity(conf_mat)
    dom_owner = _infer_domain_owner(conf_mat)

    # Hybrids
    hybrid_res: Dict[str, Any] = {}
    for style in ("concat", "interleaved"):
        pair_losses: Dict[str, float] = {}
        pair_recalls: Dict[str, float] = {}
        pair_flops: List[float] = []
        pair_t2: List[float] = []
        for (a, b), seqs in hybrid_sets[style].items():
            key = f"{DOMAIN_NAMES[a]}+{DOMAIN_NAMES[b]}"
            l_ab, picked_ab, fl_r, t2_r = run_seqs(seqs)
            pair_losses[key] = l_ab
            pair_flops.append(fl_r)
            pair_t2.append(t2_r)
            if top_k >= 2 and picked_ab.shape[1] >= 2 and model.method != "dense":
                target = {dom_owner[a], dom_owner[b]}
                hits = sum(
                    1 for row in picked_ab if {int(row[0]), int(row[1])} == target
                )
                pair_recalls[key] = hits / float(picked_ab.shape[0])
            else:
                pair_recalls[key] = 0.0
        hybrid_res[style] = {
            "mean_loss": float(np.mean(list(pair_losses.values()))),
            "per_pair_loss": pair_losses,
            "mean_pair_recall": float(np.mean(list(pair_recalls.values()))),
            "per_pair_recall": pair_recalls,
            "active_flop_ratio": float(np.mean(pair_flops)),
            "top2_fire_rate": float(np.mean(pair_t2)),
        }

    model.train()
    return {
        "mode": f"k{top_k}_tau{tau}" + (f"_m{adaptive_margin}" if adaptive_margin is not None else "") + ("" if use_adapters else "_noad"),
        "pure_mean_loss": float(np.mean(pure_losses)),
        "pure_per_domain": pure_losses,
        "pure_active_flop_ratio": float(np.mean(pure_flops_ratios)),
        "pure_top2_fire_rate": float(np.mean(pure_top2_rates)),
        "nmi": nmi,
        "purity": purity,
        "active_regions": active,
        "conf_mat": conf_mat.tolist(),
        "dom_owner": dom_owner,
        "hybrid": hybrid_res,
    }


# ---------------------------------------------------------------------------
# Part A: Cross-Region Composition Runner (Pure-Domain Training -> Pure + Hybrid Eval)
# ---------------------------------------------------------------------------

@dataclass
class PartAConfig:
    variant: str  # 'dense' | 'std_moe_lb_top1' | 'std_moe_lb_top2_half' | 'auction_top1' | 'auction_top2_half' | 'auction_top2_full'
    seed: int = 0
    batch_size: int = 32
    steps_equiv: int = 360
    lr_lm: float = 3e-3
    lr_bidder: float = 4e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    lb_coef: float = 0.05
    price_lr: float = 0.35
    eps_start: float = 0.18
    eps_end: float = 0.01
    eps_decay_frac: float = 0.40
    replay_capacity: int = 192
    replay_batch: int = 32
    train_tau: float = 0.5
    eval_taus: List[float] = field(default_factory=lambda: [0.25, 0.5, 1.0])
    eval_adapt_margin: float = 0.6
    hybrid_train_frac: float = 0.0  # 0.0 = strictly pure-domain training


def run_part_a_variant(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    hybrid_sets: Dict[str, Dict[Tuple[int, int], torch.Tensor]],
    rcfg: PartAConfig,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(rcfg.seed)
    np.random.seed(rcfg.seed)
    rng = np.random.default_rng(rcfg.seed + 41001)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    unigram_nll = bundle["unigram_nll"]
    dom_indices = [np.where(train_domains == d)[0] for d in range(4)]

    # Variant architecture spec
    if rcfg.variant == "dense":
        method, widths, ad_rank, train_k = "dense", [model_cfg.d_ff], 0, 1
    elif rcfg.variant == "std_moe_lb_top1":
        method, widths, ad_rank, train_k = "std_moe_lb", [256] * 4, 16, 1
    elif rcfg.variant == "std_moe_lb_top2_half":
        method, widths, ad_rank, train_k = "std_moe_lb", [128] * 4, 8, 2
    elif rcfg.variant == "auction_top1":
        method, widths, ad_rank, train_k = "auction_moe", [256] * 4, 16, 1
    elif rcfg.variant == "auction_top2_half":
        method, widths, ad_rank, train_k = "auction_moe", [128] * 4, 8, 2
    elif rcfg.variant == "auction_top2_full":
        method, widths, ad_rank, train_k = "auction_moe", [256] * 4, 16, 2
    else:
        raise ValueError(f"Unknown Part A variant: {rcfg.variant}")

    model = ComposableModularGPT(model_cfg, method=method, region_widths=widths, adapter_rank=ad_rank)
    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

    bid_opts: List[torch.optim.Optimizer] = []
    replays: List[RegionReplayBuffer] = []
    shadow_prices = np.zeros(model.n_regions, dtype=np.float64)
    if method == "auction_moe":
        assert model.bidders is not None
        for b in model.bidders:
            bid_opts.append(torch.optim.AdamW(b.parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4))
            replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))

    dense_train_1 = 3.0 * (backbone_fwd_flops_per_seq(model_cfg) + ffn_fwd_flops_per_seq(model_cfg, model_cfg.d_ff))
    flop_budget = float(rcfg.steps_equiv * rcfg.batch_size) * dense_train_1
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)

    flops_train = 0.0
    flops_ovh = 0.0
    steps = 0
    B = rcfg.batch_size
    n_reg = model.n_regions

    def sample_batch() -> torch.Tensor:
        seqs = []
        for _ in range(B):
            if rcfg.hybrid_train_frac > 0.0 and rng.random() < rcfg.hybrid_train_frac:
                a, b = rng.choice(4, size=2, replace=False)
                sa = train_tokens[dom_indices[a][rng.integers(0, len(dom_indices[a]))]]
                sb = train_tokens[dom_indices[b][rng.integers(0, len(dom_indices[b]))]]
                if rng.random() < 0.5:
                    seqs.append(torch.cat([sa[:32], sb[:33]], dim=0))
                else:
                    seqs.append(torch.cat([sa[:16], sb[:16], sa[16:32], sb[16:33]], dim=0))
            else:
                d = int(rng.integers(0, 4))
                seqs.append(train_tokens[dom_indices[d][rng.integers(0, len(dom_indices[d]))]])
        return torch.stack(seqs, dim=0)

    while (flops_train + flops_ovh) + B * dense_train_1 <= flop_budget:
        steps += 1
        frac = min(1.0, (flops_train + flops_ovh) / flop_budget)
        eps_prog = min(1.0, frac / max(rcfg.eps_decay_frac, 1e-6))
        eps = rcfg.eps_start + (rcfg.eps_end - rcfg.eps_start) * eps_prog

        batch = sample_batch()
        x_in = batch[:, :-1]
        lm_opt.zero_grad(set_to_none=True)

        if method == "dense":
            r_ids = torch.zeros((B, 1), dtype=torch.long)
            r_w = torch.ones((B, 1), dtype=torch.float32)
            losses = model.forward_weighted(batch, r_ids, r_w)
            losses.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
            lm_opt.step()
            flops_train += sequence_train_flops(model_cfg, model.region_widths, r_ids.numpy(), adapter_rank=0)

        elif method == "std_moe_lb":
            logits = model.router(x_in, model.tok_emb.weight)
            probs = F.softmax(logits, dim=-1)
            r_ids, r_w = select_topk_routing(
                logits, top_k=train_k, tau=rcfg.train_tau, straight_through_top1=(train_k == 1)
            )
            losses = model.forward_weighted(batch, r_ids, r_w)
            # Load-balancing loss over executed weighted shares
            if train_k == 1:
                f_e = F.one_hot(r_ids[:, 0], num_classes=n_reg).float().mean(dim=0)
            else:
                load = torch.zeros(n_reg, dtype=probs.dtype)
                for k in range(train_k):
                    load.scatter_add_(0, r_ids[:, k], r_w[:, k].detach())
                f_e = load / float(B)
            P_e = probs.mean(dim=0)
            lb_loss = float(n_reg) * (f_e * P_e).sum()
            (losses.mean() + rcfg.lb_coef * lb_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
            lm_opt.step()
            flops_train += sequence_train_flops(
                model_cfg, model.region_widths, r_ids.detach().cpu().numpy(), adapter_rank=ad_rank
            )
            flops_ovh += B * router_flops_per_seq(model_cfg, n_reg)

        elif method == "auction_moe":
            with torch.no_grad():
                c_hat = model.score_all_bidders(x_in, unigram_nll)
            flops_ovh += B * n_reg * bid_fwd_1

            net_bids = c_hat - torch.from_numpy(shadow_prices).float().unsqueeze(0)
            r_ids, r_w = select_topk_routing(net_bids, top_k=train_k, tau=rcfg.train_tau)

            # Epsilon exploration (swap primary winner, or random distinct pair for k=2)
            r_ids_np = r_ids.cpu().numpy()
            r_w_np = r_w.cpu().numpy()
            expl_mask = rng.random(B) < eps
            for i in np.where(expl_mask)[0]:
                if train_k == 1:
                    r_ids_np[i, 0] = rng.integers(0, n_reg)
                else:
                    pair = rng.choice(n_reg, size=2, replace=False)
                    r_ids_np[i] = pair
                    r_w_np[i] = [0.5, 0.5]
            r_ids = torch.from_numpy(r_ids_np).long()
            r_w = torch.from_numpy(r_w_np).float()

            losses = model.forward_weighted(batch, r_ids, r_w)
            losses.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
            lm_opt.step()
            flops_train += sequence_train_flops(
                model_cfg, model.region_widths, r_ids_np, adapter_rank=ad_rank
            )

            # Primal-dual shadow prices updated using normalized fractional share per region
            shares = np.zeros(n_reg, dtype=np.float64)
            for k in range(train_k):
                np.add.at(shares, r_ids_np[:, k], r_w_np[:, k])
            shares /= float(B)
            target = np.full(n_reg, 1.0 / float(n_reg), dtype=np.float64)
            shadow_prices = shadow_prices + rcfg.price_lr * (shares - target)
            shadow_prices = np.clip(shadow_prices - shadow_prices.mean(), -4.0, 4.0)

            # Update each bidder on sequences where it served as PRIMARY winner (sharp calibration)
            l_np = losses.detach().cpu().numpy()
            adv = np.clip(-l_np, -6.0, 0.0).astype(np.float32)
            assert model.bidders is not None
            for e in range(n_reg):
                idx_e = np.where(r_ids_np[:, 0] == e)[0]
                if len(idx_e) > 0:
                    replays[e].add(
                        x_in[torch.from_numpy(idx_e)].detach(),
                        torch.from_numpy(adv[idx_e]),
                    )
                if replays[e].size >= 16:
                    rx, ry = replays[e].sample(rcfg.replay_batch, rng)
                    bid_opts[e].zero_grad(set_to_none=True)
                    pred = model.bidders[e](rx, model.tok_emb.weight, unigram_nll)
                    F.smooth_l1_loss(pred, ry).backward()
                    torch.nn.utils.clip_grad_norm_(model.bidders[e].parameters(), 1.0)
                    bid_opts[e].step()
                    flops_ovh += rx.shape[0] * bid_tr_1

    # Evaluate across requested inference modes
    evals: Dict[str, Any] = {}
    if method == "dense":
        evals["default"] = evaluate_composition(
            model, test_tokens, hybrid_sets, unigram_nll, top_k=1
        )
    else:
        evals["top1"] = evaluate_composition(
            model, test_tokens, hybrid_sets, unigram_nll, top_k=1
        )
        for tau in rcfg.eval_taus:
            evals[f"top2_tau{tau}"] = evaluate_composition(
                model, test_tokens, hybrid_sets, unigram_nll, top_k=2, tau=tau
            )
        # Adaptive margin-gated Top-2 (uses tau=0.5 when top1-top2 <= margin, else pure Top-1)
        evals[f"top2_adapt_m{rcfg.eval_adapt_margin}"] = evaluate_composition(
            model,
            test_tokens,
            hybrid_sets,
            unigram_nll,
            top_k=2,
            tau=0.5,
            adaptive_margin=rcfg.eval_adapt_margin,
        )
        # Also test FFN-only Top-2 blending (adapter=0) for Top-1 trained models to diagnose adapter effect
        if train_k == 1 and rcfg.variant == "auction_top1":
            evals["top2_tau0.5_noad"] = evaluate_composition(
                model, test_tokens, hybrid_sets, unigram_nll, top_k=2, tau=0.5, use_adapters=False
            )

    tot_f = flops_train + flops_ovh
    return {
        "variant": rcfg.variant,
        "method": method,
        "seed": rcfg.seed,
        "wall_sec": time.time() - t0,
        "steps": steps,
        "region_widths": model.region_widths,
        "adapter_rank": model.adapter_rank,
        "train_k": train_k,
        "total_ffn_params": model.total_ffn_params(),
        "flops": {
            "train": flops_train,
            "overhead": flops_ovh,
            "total": tot_f,
            "overhead_frac": (flops_ovh / tot_f) if tot_f > 0 else 0.0,
        },
        "evals": evals,
    }


# ---------------------------------------------------------------------------
# Part B: Demand-Driven Asymmetric Capacity Scaling
# ---------------------------------------------------------------------------

@dataclass
class PartBConfig:
    variant: str
    # 'dense' | 'uniform_std_moe_lb' | 'uniform_auction' |
    # 'asym_loss_auction' | 'asym_grad_auction' | 'asym_inverted_auction' |
    # 'uniform_oracle' | 'asym_fixed_oracle'
    seed: int = 0
    batch_size: int = 32
    steps_equiv: int = 440
    lr_lm: float = 3e-3
    lr_bidder: float = 4e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    lb_coef: float = 0.05
    price_lr: float = 0.35
    eps_start: float = 0.18
    eps_end: float = 0.01
    eps_decay_frac: float = 0.40
    replay_capacity: int = 192
    replay_batch: int = 32
    total_ffn_budget: int = 1024  # sum(region_widths) == 1024 (= 4 * 256)
    min_d_ff: int = 64
    max_d_ff: int = 640
    realloc_delta: int = 64
    realloc_fracs: List[float] = field(default_factory=lambda: [0.52, 0.62, 0.72, 0.80])
    loss_gap_thresh: float = 0.15
    grad_ratio_thresh: float = 1.15
    oracle_widths: List[int] = field(default_factory=lambda: [128, 192, 512, 192])


def run_part_b_variant(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: PartBConfig,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(rcfg.seed)
    np.random.seed(rcfg.seed)
    rng = np.random.default_rng(rcfg.seed + 52002)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    unigram_nll = bundle["unigram_nll"]
    dom_indices = [np.where(train_domains == d)[0] for d in range(4)]

    if rcfg.variant == "dense":
        method, init_widths, ad_rank = "dense", [model_cfg.d_ff], 0
    elif rcfg.variant == "uniform_std_moe_lb":
        method, init_widths, ad_rank = "std_moe_lb", [256, 256, 256, 256], 16
    elif rcfg.variant == "uniform_oracle":
        method, init_widths, ad_rank = "oracle_routed", [256, 256, 256, 256], 16
    elif rcfg.variant == "asym_fixed_oracle":
        assert sum(rcfg.oracle_widths) == rcfg.total_ffn_budget
        method, init_widths, ad_rank = "oracle_routed", list(rcfg.oracle_widths), 16
    else:
        method, init_widths, ad_rank = "auction_moe", [256, 256, 256, 256], 16

    model = ComposableModularGPT(model_cfg, method=method, region_widths=init_widths, adapter_rank=ad_rank)
    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

    bid_opts: List[torch.optim.Optimizer] = []
    replays: List[RegionReplayBuffer] = []
    shadow_prices = np.zeros(model.n_regions, dtype=np.float64)
    if method == "auction_moe":
        assert model.bidders is not None
        for b in model.bidders:
            bid_opts.append(torch.optim.AdamW(b.parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4))
            replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))

    dense_train_1 = 3.0 * (backbone_fwd_flops_per_seq(model_cfg) + ffn_fwd_flops_per_seq(model_cfg, model_cfg.d_ff))
    flop_budget = float(rcfg.steps_equiv * rcfg.batch_size) * dense_train_1
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)

    flops_train = 0.0
    flops_ovh = 0.0
    steps = 0
    B = rcfg.batch_size
    n_reg = model.n_regions

    # Per-region steady-state EMAs (purely local signals, zero domain labels!)
    loss_ema = np.full(n_reg, 2.0, dtype=np.float64)
    grad_ema = np.full(n_reg, 1.0, dtype=np.float64)
    ema_init = np.zeros(n_reg, dtype=bool)

    realloc_done = [False] * len(rcfg.realloc_fracs)
    realloc_events: List[Dict[str, Any]] = []
    width_history: List[Dict[str, Any]] = [
        {"flop_frac": 0.0, "step": 0, "widths": list(model.region_widths)}
    ]

    while (flops_train + flops_ovh) + B * dense_train_1 <= flop_budget:
        steps += 1
        frac = min(1.0, (flops_train + flops_ovh) / flop_budget)
        eps_prog = min(1.0, frac / max(rcfg.eps_decay_frac, 1e-6))
        eps = rcfg.eps_start + (rcfg.eps_end - rcfg.eps_start) * eps_prog

        doms = rng.integers(0, 4, size=B)
        batch = torch.stack(
            [train_tokens[dom_indices[d][rng.integers(0, len(dom_indices[d]))]] for d in doms],
            dim=0,
        )
        x_in = batch[:, :-1]
        lm_opt.zero_grad(set_to_none=True)

        if method == "dense":
            r_ids = torch.zeros((B, 1), dtype=torch.long)
            r_w = torch.ones((B, 1), dtype=torch.float32)
            losses = model.forward_weighted(batch, r_ids, r_w)
            losses.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
            lm_opt.step()
            flops_train += sequence_train_flops(model_cfg, model.region_widths, r_ids.numpy(), adapter_rank=0)

        elif method == "oracle_routed":
            r_ids = torch.from_numpy(doms).long().unsqueeze(1)
            r_w = torch.ones((B, 1), dtype=torch.float32)
            losses = model.forward_weighted(batch, r_ids, r_w)
            losses.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
            lm_opt.step()
            flops_train += sequence_train_flops(model_cfg, model.region_widths, r_ids.numpy(), adapter_rank=ad_rank)

        elif method == "std_moe_lb":
            logits = model.router(x_in, model.tok_emb.weight)
            probs = F.softmax(logits, dim=-1)
            r_ids, r_w = select_topk_routing(logits, top_k=1, straight_through_top1=True)
            losses = model.forward_weighted(batch, r_ids, r_w)
            f_e = F.one_hot(r_ids[:, 0], num_classes=n_reg).float().mean(dim=0)
            P_e = probs.mean(dim=0)
            lb_loss = float(n_reg) * (f_e * P_e).sum()
            (losses.mean() + rcfg.lb_coef * lb_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
            lm_opt.step()
            flops_train += sequence_train_flops(
                model_cfg, model.region_widths, r_ids.detach().cpu().numpy(), adapter_rank=ad_rank
            )
            flops_ovh += B * router_flops_per_seq(model_cfg, n_reg)

        elif method == "auction_moe":
            with torch.no_grad():
                c_hat = model.score_all_bidders(x_in, unigram_nll)
            flops_ovh += B * n_reg * bid_fwd_1

            net_bids = c_hat - torch.from_numpy(shadow_prices).float().unsqueeze(0)
            r_ids, r_w = select_topk_routing(net_bids, top_k=1)
            r_ids_np = r_ids.cpu().numpy()
            expl_mask = rng.random(B) < eps
            if np.any(expl_mask):
                r_ids_np[expl_mask, 0] = rng.integers(0, n_reg, size=int(expl_mask.sum()))
            r_ids = torch.from_numpy(r_ids_np).long()

            losses = model.forward_weighted(batch, r_ids, r_w)
            losses.mean().backward()

            # Track per-region EMA FFN gradient norm per sqrt(d_ff) before clipping
            for e in range(n_reg):
                g_sq = 0.0
                has_g = False
                for blk in model.blocks:
                    reg = blk.regions[e]
                    if reg.fc1.weight.grad is not None:
                        g_sq += float(reg.fc1.weight.grad.pow(2).sum().item())
                        g_sq += float(reg.fc2.weight.grad.pow(2).sum().item())
                        has_g = True
                if has_g:
                    gn = (g_sq ** 0.5) / (float(model.region_widths[e]) ** 0.5)
                    if not ema_init[e]:
                        grad_ema[e] = gn
                    else:
                        grad_ema[e] = 0.92 * grad_ema[e] + 0.08 * gn

            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
            lm_opt.step()
            flops_train += sequence_train_flops(
                model_cfg, model.region_widths, r_ids_np, adapter_rank=ad_rank
            )

            # Update per-region steady-state loss EMA (non-exploratory winners preferred)
            l_np = losses.detach().cpu().numpy()
            for e in range(n_reg):
                idx_e = np.where((r_ids_np[:, 0] == e) & (~expl_mask))[0]
                if len(idx_e) == 0:
                    idx_e = np.where(r_ids_np[:, 0] == e)[0]
                if len(idx_e) > 0:
                    m_l = float(l_np[idx_e].mean())
                    if not ema_init[e]:
                        loss_ema[e] = m_l
                        ema_init[e] = True
                    else:
                        loss_ema[e] = 0.90 * loss_ema[e] + 0.10 * m_l

            # Update shadow prices toward uniform traffic share
            win_counts = np.bincount(r_ids_np[:, 0], minlength=n_reg).astype(np.float64)
            shadow_prices = shadow_prices + rcfg.price_lr * (win_counts / float(B) - 1.0 / float(n_reg))
            shadow_prices = np.clip(shadow_prices - shadow_prices.mean(), -4.0, 4.0)

            # Update bidders
            adv = np.clip(-l_np, -6.0, 0.0).astype(np.float32)
            assert model.bidders is not None
            for e in range(n_reg):
                idx_e = np.where(r_ids_np[:, 0] == e)[0]
                if len(idx_e) > 0:
                    replays[e].add(
                        x_in[torch.from_numpy(idx_e)].detach(),
                        torch.from_numpy(adv[idx_e]),
                    )
                if replays[e].size >= 16:
                    rx, ry = replays[e].sample(rcfg.replay_batch, rng)
                    bid_opts[e].zero_grad(set_to_none=True)
                    pred = model.bidders[e](rx, model.tok_emb.weight, unigram_nll)
                    F.smooth_l1_loss(pred, ry).backward()
                    torch.nn.utils.clip_grad_norm_(model.bidders[e].parameters(), 1.0)
                    bid_opts[e].step()
                    flops_ovh += rx.shape[0] * bid_tr_1

            # Check dynamic demand-driven capacity reallocation checkpoints
            if rcfg.variant in ("asym_loss_auction", "asym_grad_auction", "asym_inverted_auction"):
                for ci, r_frac in enumerate(rcfg.realloc_fracs):
                    if not realloc_done[ci] and frac >= r_frac:
                        realloc_done[ci] = True
                        if np.all(ema_init):
                            if rcfg.variant == "asym_loss_auction":
                                sig = loss_ema.copy()
                                eligible_d = [e for e in range(n_reg) if model.region_widths[e] - rcfg.realloc_delta >= rcfg.min_d_ff]
                                eligible_r = [e for e in range(n_reg) if model.region_widths[e] + rcfg.realloc_delta <= rcfg.max_d_ff]
                                if eligible_d and eligible_r:
                                    donor = min(eligible_d, key=lambda e: sig[e])
                                    recip = max(eligible_r, key=lambda e: sig[e])
                                    trigger = (donor != recip) and ((sig[recip] - sig[donor]) > rcfg.loss_gap_thresh)
                                else:
                                    trigger = False
                            elif rcfg.variant == "asym_inverted_auction":
                                # Causal control: starve the hardest (highest-loss) region, widen the easiest!
                                sig = loss_ema.copy()
                                eligible_d = [e for e in range(n_reg) if model.region_widths[e] - rcfg.realloc_delta >= rcfg.min_d_ff]
                                eligible_r = [e for e in range(n_reg) if model.region_widths[e] + rcfg.realloc_delta <= rcfg.max_d_ff]
                                if eligible_d and eligible_r:
                                    donor = max(eligible_d, key=lambda e: sig[e])
                                    recip = min(eligible_r, key=lambda e: sig[e])
                                    trigger = (donor != recip) and ((sig[donor] - sig[recip]) > rcfg.loss_gap_thresh)
                                else:
                                    trigger = False
                            else:  # asym_grad_auction
                                sig = grad_ema.copy()
                                eligible_d = [e for e in range(n_reg) if model.region_widths[e] - rcfg.realloc_delta >= rcfg.min_d_ff]
                                eligible_r = [e for e in range(n_reg) if model.region_widths[e] + rcfg.realloc_delta <= rcfg.max_d_ff]
                                if eligible_d and eligible_r:
                                    donor = min(eligible_d, key=lambda e: sig[e])
                                    recip = max(eligible_r, key=lambda e: sig[e])
                                    trigger = (donor != recip) and ((sig[recip] / max(sig[donor], 1e-8)) > rcfg.grad_ratio_thresh)
                                else:
                                    trigger = False

                            if trigger:
                                # Bill tiny neuron-norm scan overhead
                                flops_ovh += float(model_cfg.n_layers * 4 * model_cfg.d_model * model.region_widths[donor])
                                model.reallocate_capacity(donor, recip, rcfg.realloc_delta, opt=lm_opt)
                                assert sum(model.region_widths) == rcfg.total_ffn_budget
                                realloc_events.append(
                                    {
                                        "step": steps,
                                        "flop_frac": round(frac, 3),
                                        "donor": int(donor),
                                        "recip": int(recip),
                                        "delta": rcfg.realloc_delta,
                                        "signal_ema": [round(float(v), 4) for v in sig],
                                        "loss_ema": [round(float(v), 4) for v in loss_ema],
                                        "grad_ema": [round(float(v), 4) for v in grad_ema],
                                        "widths_after": list(model.region_widths),
                                    }
                                )
                                width_history.append(
                                    {"flop_frac": round(frac, 3), "step": steps, "widths": list(model.region_widths)}
                                )

    # Final held-out evaluation across all 4 pure domains
    model.eval()
    per_domain_loss: List[float] = []
    conf_mat = np.zeros((4, n_reg), dtype=np.int64)
    total_eval_fwd = 0.0
    total_eval_n = 0
    dense_fwd_1 = backbone_fwd_flops_per_seq(model_cfg) + ffn_fwd_flops_per_seq(model_cfg, model_cfg.d_ff)

    with torch.no_grad():
        for d in range(4):
            seqs = test_tokens[d]
            tot_l = 0.0
            for s in range(0, seqs.shape[0], 64):
                batch = seqs[s : s + 64]
                B_e = batch.shape[0]
                if method == "dense":
                    r_ids = torch.zeros((B_e, 1), dtype=torch.long)
                    r_w = torch.ones((B_e, 1), dtype=torch.float32)
                elif method == "oracle_routed":
                    r_ids = torch.full((B_e, 1), d, dtype=torch.long)
                    r_w = torch.ones((B_e, 1), dtype=torch.float32)
                elif method == "std_moe_lb":
                    logits = model.router(batch[:, :-1], model.tok_emb.weight)
                    r_ids, r_w = select_topk_routing(logits, top_k=1)
                else:
                    scores = model.score_all_bidders(batch[:, :-1], unigram_nll)
                    r_ids, r_w = select_topk_routing(scores, top_k=1)

                losses = model.forward_weighted(batch, r_ids, r_w)
                tot_l += float(losses.sum().item())
                r_np = r_ids.cpu().numpy()
                total_eval_fwd += sequence_train_flops(
                    model_cfg, model.region_widths, r_np, adapter_rank=ad_rank
                ) / 3.0
                total_eval_n += B_e
                for r in r_np[:, 0]:
                    conf_mat[d, int(r)] += 1
            per_domain_loss.append(tot_l / float(seqs.shape[0]))

    nmi, purity, active = compute_nmi_and_purity(conf_mat)
    dom_owner = _infer_domain_owner(conf_mat)
    # Effective width allocated to each TRUE domain (from confusion-matrix dominant region)
    domain_widths = {DOMAIN_NAMES[d]: int(model.region_widths[dom_owner[d]]) for d in range(4)}

    tot_f = flops_train + flops_ovh
    return {
        "variant": rcfg.variant,
        "method": method,
        "seed": rcfg.seed,
        "wall_sec": time.time() - t0,
        "steps": steps,
        "final_widths": list(model.region_widths),
        "domain_widths": domain_widths,
        "total_ffn_params": model.total_ffn_params(),
        "eval_active_flop_ratio": float(total_eval_fwd / max(1.0, total_eval_n * dense_fwd_1)),
        "flops": {
            "train": flops_train,
            "overhead": flops_ovh,
            "total": tot_f,
            "overhead_frac": (flops_ovh / tot_f) if tot_f > 0 else 0.0,
        },
        "final_per_domain": per_domain_loss,
        "final_mean_loss": float(np.mean(per_domain_loss)),
        "final_max_loss": float(np.max(per_domain_loss)),
        "nmi": nmi,
        "purity": purity,
        "active_regions": active,
        "conf_mat": conf_mat.tolist(),
        "loss_ema_final": [round(float(v), 4) for v in loss_ema],
        "grad_ema_final": [round(float(v), 4) for v in grad_ema],
        "realloc_events": realloc_events,
        "width_history": width_history,
    }


def run_domain_capacity_curve(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    widths: List[int] = [64, 128, 256, 512],
    steps_per_domain: int = 120,
    batch_size: int = 32,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Ground-truth single-domain capacity elasticity curve: train a pure dense model on each
    domain separately at d_ff in `widths` to measure how much loss reduction is actually
    achievable from extra FFN width vs irreducible entropy.
    """
    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    dom_indices = [np.where(train_domains == d)[0] for d in range(4)]

    curve: Dict[str, Dict[int, float]] = {}
    for d in range(4):
        dname = DOMAIN_NAMES[d]
        curve[dname] = {}
        for w in widths:
            torch.manual_seed(seed + d * 100 + w)
            rng = np.random.default_rng(seed + 9000 + d * 100 + w)
            cfg_w = ModelConfig(
                vocab_size=model_cfg.vocab_size,
                seq_len=model_cfg.seq_len,
                n_layers=model_cfg.n_layers,
                d_model=model_cfg.d_model,
                n_heads=model_cfg.n_heads,
                d_ff=w,
            )
            model = ComposableModularGPT(cfg_w, method="dense", region_widths=[w], adapter_rank=0)
            opt = torch.optim.AdamW(model.lm_parameters(), lr=3e-3, weight_decay=0.01)
            for _ in range(steps_per_domain):
                idx = dom_indices[d][rng.integers(0, len(dom_indices[d]), size=batch_size)]
                batch = train_tokens[torch.from_numpy(idx)]
                r_ids = torch.zeros((batch_size, 1), dtype=torch.long)
                r_w = torch.ones((batch_size, 1), dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                loss = model.forward_weighted(batch, r_ids, r_w).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                seqs = test_tokens[d]
                tot = 0.0
                for s in range(0, seqs.shape[0], 64):
                    b = seqs[s : s + 64]
                    ri = torch.zeros((b.shape[0], 1), dtype=torch.long)
                    rw = torch.ones((b.shape[0], 1), dtype=torch.float32)
                    tot += float(model.forward_weighted(b, ri, rw).sum().item())
                curve[dname][w] = tot / float(seqs.shape[0])
        s_row = " | ".join(f"d_ff={w}:{curve[dname][w]:.3f}" for w in widths)
        print(f"  [Curve] {dname:<9}: {s_row} (gain {widths[0]}->{widths[-1]}: {curve[dname][widths[0]]-curve[dname][widths[-1]]:+.3f})", flush=True)
    return curve
