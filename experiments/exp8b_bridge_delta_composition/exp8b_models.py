"""
Multi-Parent Delta Composition ("LoRA Soup") & Autonomous Association/Bridge Region
models for Experiment 8B.

Strictly leaves all Experiment 1-7 files untouched.

Implements:
  1. CrossGateBridge:
       Lightweight biological "association cortex" (<15% of R0 params on BOTH
       V=512 and V=2048) that reads frozen per-layer hidden states (h_e1, h_e2)
       strictly under torch.no_grad() (0.00e+00 drift on e1, e2), combines them
       with per-token gated mixers + residual MLP + strictly causal depthwise
       conv1d (k=3), and outputs g_out * logits_1 + (1 - g_out) * logits_2
       plus a tiny low-rank residual head (r_res).
  2. MultiParentDeltaBrainGPT (subclasses CompressedDeltaBrainGPT):
       Unified container supporting:
         - Single-parent Shared-U + LoRA children (R1-R3, exact Exp 7 delta_eh_shU32_hb_r8)
         - Zero-shot Top-2 logit blend (top2_logit_blend, ~2.0x active FLOPs)
         - Zero-shot Top-2 log-prob mixture (diagnostic)
         - Zero-shot on-the-fly Linear Delta Composition ("LoRA Soup", ~1.03x active FLOPs)
         - 'cold_full' fresh randomly-initialized full region (spawn_cold baseline)
         - 'single_parent' delta region (spawn_single_parent Exp 7 baseline)
         - 'multiparent_warm' delta region rooted at convex linear parent blend
           [(p1, w1), (p2, w2)] with zero dense parent copy (Design A)
         - 'cross_gate' association cortex bridge over frozen (p1, p2) (Design B)
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.flops import ModelConfig, gpt_forward_flops_per_seq
from core.models import LightweightBidder
from core.modular_brain import ExpertFFN
from experiments.exp7_transfer_compression.transfer_models import ChildRegionDelta, CompressedDeltaBrainGPT, DeltaSpec, _init_linear_emb


def _safe_logit(p: float) -> float:
    pc = min(0.95, max(0.05, float(p)))
    return math.log(pc / (1.0 - pc))


def default_bridge_dims(cfg: ModelConfig) -> Dict[str, int]:
    """Choose compact bridge dimensions strictly <15% of single-region R0 params."""
    if cfg.vocab_size >= 1024:
        return {"gate_h": 16, "mix_h": 24, "head_res_r": 8, "conv_k": 3}
    return {"gate_h": 8, "mix_h": 16, "head_res_r": 4, "conv_k": 3}


def bridge_forward_flops_per_seq(cfg: ModelConfig, bdims: Dict[str, int]) -> float:
    """
    Exact analytical forward FLOPs (2 FLOPs per MAC) for CrossGateBridge on 1 sequence.
    Excludes the 2 frozen parent forward passes (billed separately as 2 * gpt_forward_flops_per_seq).
    """
    T = cfg.seq_len
    d = cfg.d_model
    L = cfg.n_layers
    V = cfg.vocab_size
    gh = bdims["gate_h"]
    mh = bdims["mix_h"]
    hr = bdims["head_res_r"]
    ck = bdims["conv_k"]

    # Per layer:
    #   gate_net: Linear(2d -> gh) + GELU + Linear(gh -> d) + sigmoid + blend(3*d)
    gate_f = 2 * T * (2 * d * gh + gh * d) + T * (gh + 4 * d)
    #   mix_mlp: LN(3d) + Linear(3d -> mh) + GELU + Linear(mh -> d) + add(d)
    mix_f = 5 * T * (3 * d) + 2 * T * (3 * d * mh + mh * d) + T * (mh + d)
    #   causal depthwise conv1d(k=ck, d) + residual add
    conv_f = 2 * T * d * ck + T * d
    #   initial emb blend: 3 * T * d
    init_f = 3 * T * d
    #   out_gate: Linear(3d -> 1) + sigmoid + logit blend (3*T*V)
    out_f = 2 * T * 3 * d + T + 3 * T * V
    #   head_res: LN(d) + Linear(d -> hr) + Linear(hr -> V) + bias/add (2*T*V)
    res_f = 5 * T * d + 2 * T * (d * hr + hr * V) + 2 * T * V
    return float(init_f + L * (gate_f + mix_f + conv_f) + out_f + res_f)


class ColdFullRegion(nn.Module):
    """Fresh cold full region (own tok_emb, lm_head, LNs, FFNs; shares frozen R0 attn & pos_emb)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.ln1_list = nn.ModuleList([nn.LayerNorm(cfg.d_model) for _ in range(cfg.n_layers)])
        self.ln2_list = nn.ModuleList([nn.LayerNorm(cfg.d_model) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.ffns = nn.ModuleList([ExpertFFN(cfg.d_model, cfg.d_ff) for _ in range(cfg.n_layers)])
        self.apply(_init_linear_emb)


class CrossGateBridge(nn.Module):
    """
    Lightweight cross-region gated mixer / association cortex reading frozen (h_e1, h_e2).
    Strictly causal (left-padded depthwise conv1d k=3); zero gradients enter frozen parents.
    """

    def __init__(self, cfg: ModelConfig, parent1: int, parent2: int, w1_init: float = 0.5, bdims: Optional[Dict[str, int]] = None):
        super().__init__()
        self.parent1 = int(parent1)
        self.parent2 = int(parent2)
        self.bdims = dict(bdims or default_bridge_dims(cfg))
        d = cfg.d_model
        V = cfg.vocab_size
        L = cfg.n_layers
        gh = self.bdims["gate_h"]
        mh = self.bdims["mix_h"]
        hr = self.bdims["head_res_r"]
        ck = self.bdims["conv_k"]
        self.conv_pad = ck - 1

        l_init = _safe_logit(w1_init)
        self.init_alpha = nn.Parameter(torch.tensor(l_init, dtype=torch.float32))

        self.gate_nets = nn.ModuleList()
        self.mix_lns = nn.ModuleList()
        self.mix_mlps = nn.ModuleList()
        self.causal_convs = nn.ModuleList()
        for _ in range(L):
            gn1 = nn.Linear(2 * d, gh)
            gn2 = nn.Linear(gh, d)
            nn.init.normal_(gn1.weight, mean=0.0, std=0.02)
            nn.init.zeros_(gn1.bias)
            nn.init.zeros_(gn2.weight)
            nn.init.constant_(gn2.bias, l_init)
            self.gate_nets.append(nn.Sequential(gn1, nn.GELU(), gn2))

            self.mix_lns.append(nn.LayerNorm(3 * d))
            mm1 = nn.Linear(3 * d, mh)
            mm2 = nn.Linear(mh, d)
            nn.init.normal_(mm1.weight, mean=0.0, std=0.02)
            nn.init.zeros_(mm1.bias)
            nn.init.zeros_(mm2.weight)
            nn.init.zeros_(mm2.bias)
            self.mix_mlps.append(nn.Sequential(mm1, nn.GELU(), mm2))

            cc = nn.Conv1d(d, d, kernel_size=ck, padding=0, groups=d)
            nn.init.zeros_(cc.weight)
            nn.init.zeros_(cc.bias)
            self.causal_convs.append(cc)

        self.out_gate = nn.Linear(3 * d, 1)
        nn.init.zeros_(self.out_gate.weight)
        nn.init.constant_(self.out_gate.bias, l_init)

        self.ln_head = nn.LayerNorm(d)
        self.head_B = nn.Parameter(torch.empty(hr, d))
        nn.init.normal_(self.head_B, mean=0.0, std=1.0 / math.sqrt(d))
        self.head_A = nn.Parameter(torch.zeros(V, hr))
        self.head_bias = nn.Parameter(torch.zeros(V))

    def forward_bridge(
        self,
        h1_0: torch.Tensor,
        h2_0: torch.Tensor,
        h1_layers: List[torch.Tensor],
        h2_layers: List[torch.Tensor],
        h1_f: torch.Tensor,
        h2_f: torch.Tensor,
        logits_1: torch.Tensor,
        logits_2: torch.Tensor,
    ) -> torch.Tensor:
        a0 = torch.sigmoid(self.init_alpha)
        h_br = a0 * h1_0.detach() + (1.0 - a0) * h2_0.detach()
        for l in range(len(h1_layers)):
            h1 = h1_layers[l].detach()
            h2 = h2_layers[l].detach()
            g_l = torch.sigmoid(self.gate_nets[l](torch.cat([h1, h2], dim=-1)))
            base_mix = g_l * h1 + (1.0 - g_l) * h2
            br_in = self.mix_lns[l](torch.cat([h_br, h1, h2], dim=-1))
            h_br_pre = base_mix + self.mix_mlps[l](br_in)
            c = self.causal_convs[l](F.pad(h_br_pre.transpose(1, 2), (self.conv_pad, 0))).transpose(1, 2)
            h_br = h_br_pre + c

        g_out = torch.sigmoid(self.out_gate(torch.cat([h_br, h1_f.detach(), h2_f.detach()], dim=-1)))
        logits_mix = g_out * logits_1.detach() + (1.0 - g_out) * logits_2.detach()
        z = F.linear(self.ln_head(h_br), self.head_B)
        logits_res = F.linear(z, self.head_A, self.head_bias)
        return logits_mix + logits_res

    def num_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class MultiParentDeltaBrainGPT(CompressedDeltaBrainGPT):
    """
    Extends CompressedDeltaBrainGPT with:
      - Multi-parent DAG lineage (single-parent R1-R3 + convex virtual parents for bridges)
      - Zero-shot LoRA Soup linear delta composition (deduplicated DAG coeffs)
      - Zero-shot Top-2 logit blend & log-prob mixture
      - Cold full region baseline & CrossGateBridge association cortex
    """

    def __init__(self, cfg: ModelConfig, delta_spec: DeltaSpec):
        super().__init__(cfg=cfg, delta_spec=delta_spec)
        # Region 0 is 'base'
        self.region_kinds: List[str] = ["base"]
        self.parent_weights: List[List[Tuple[int, float]]] = [[]]
        self.delta_key_map: Dict[int, str] = {}
        self.cold_map = nn.ModuleDict()
        self.bridge_map = nn.ModuleDict()

    def _freeze_all_existing(self) -> None:
        super()._freeze_all_existing()
        for mod in self.cold_map.values():
            for p in mod.parameters():
                p.requires_grad = False
        for mod in self.bridge_map.values():
            for p in mod.parameters():
                p.requires_grad = False

    def _delta_for(self, region_idx: int) -> ChildRegionDelta:
        key = self.delta_key_map[int(region_idx)]
        return self.child_deltas[int(key)]

    def _region_coeffs(self, region_idx: int) -> Dict[int, float]:
        """Deduplicated cumulative linear coefficients over delta nodes for region_idx."""
        coeffs: Dict[int, float] = {}

        def rec(idx: int, mult: float) -> None:
            if idx == 0 or abs(mult) < 1e-12:
                return
            assert self.region_kinds[idx] == "delta", f"Cannot linearly expand region {idx} of kind {self.region_kinds[idx]}"
            coeffs[idx] = coeffs.get(idx, 0.0) + mult
            for p, w in self.parent_weights[idx]:
                rec(p, mult * w)

        rec(int(region_idx), 1.0)
        return coeffs

    def _mixture_coeffs(self, region_weights: List[Tuple[int, float]]) -> Dict[int, float]:
        """Deduplicated cumulative linear coefficients for convex combo [(r_k, w_k)]."""
        coeffs: Dict[int, float] = {}
        for r_idx, w in region_weights:
            if abs(w) < 1e-12:
                continue
            sub = self._region_coeffs(int(r_idx))
            for node_idx, c in sub.items():
                coeffs[node_idx] = coeffs.get(node_idx, 0.0) + float(w) * c
        return {k: v for k, v in coeffs.items() if abs(v) > 1e-12}

    def _ln_weights_dict(self, region_idx: int) -> Dict[int, float]:
        """
        Resolve region_idx to a convex combination of node indices possessing explicit LNs.
        """
        cur = int(region_idx)
        if cur == 0:
            return {0: 1.0}
        if self.region_kinds[cur] == "delta":
            d = self._delta_for(cur)
            if d.ln_mode == "full":
                return {cur: 1.0}
        out: Dict[int, float] = {}
        for p, w in self.parent_weights[cur]:
            sub = self._ln_weights_dict(p)
            for k, v in sub.items():
                out[k] = out.get(k, 0.0) + float(w) * v
        return out

    def _node_ln_params(
        self, node_idx: int
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], Tuple[torch.Tensor, torch.Tensor]]:
        if node_idx == 0:
            blk_lns = [
                (b.ln1.weight, b.ln1.bias, b.ln2.weight, b.ln2.bias) for b in self.blocks
            ]
            return blk_lns, (self.base_ln_f.weight, self.base_ln_f.bias)
        d = self._delta_for(node_idx)
        blk_lns = [
            (d.ln1_list[l].weight, d.ln1_list[l].bias, d.ln2_list[l].weight, d.ln2_list[l].bias)
            for l in range(self.cfg.n_layers)
        ]
        return blk_lns, (d.ln_f.weight, d.ln_f.bias)

    def _blended_ln_params(
        self, region_weights: List[Tuple[int, float]], detach: bool = True
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], Tuple[torch.Tensor, torch.Tensor]]:
        ln_w: Dict[int, float] = {}
        for r_idx, w in region_weights:
            if abs(w) < 1e-12:
                continue
            sub = self._ln_weights_dict(int(r_idx))
            for k, v in sub.items():
                ln_w[k] = ln_w.get(k, 0.0) + float(w) * v
        items = list(ln_w.items())
        n0, w0 = items[0]
        blks0, (fw0, fb0) = self._node_ln_params(n0)
        conv = (lambda t: t.detach()) if detach else (lambda t: t)
        blks_acc = [[conv(t) * w0 for t in tup] for tup in blks0]
        fw_acc = conv(fw0) * w0
        fb_acc = conv(fb0) * w0
        for nk, wk in items[1:]:
            blks_k, (fwk, fbk) = self._node_ln_params(nk)
            for l in range(self.cfg.n_layers):
                for j in range(4):
                    blks_acc[l][j] = blks_acc[l][j] + conv(blks_k[l][j]) * wk
            fw_acc = fw_acc + conv(fwk) * wk
            fb_acc = fb_acc + conv(fbk) * wk
        return [tuple(x) for x in blks_acc], (fw_acc, fb_acc)

    def _materialize_linear_weights(
        self,
        coeffs: Dict[int, float],
        grad_region_idx: int = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """
        Compute effective (w_emb, w_head, b_head, ffn_list) = W_0 + sum_k coeffs[k] * Delta_k.
        Only grad_region_idx retains autograd when >= 0; all frozen regions are strictly detached.
        """
        w_emb = self.base_tok_emb.weight.detach()
        w_head = self.base_lm_head.weight.detach()
        b_head: Optional[torch.Tensor] = None
        ffns = [
            [
                blk.ffn.fc1.weight.detach(),
                blk.ffn.fc1.bias.detach(),
                blk.ffn.fc2.weight.detach(),
                blk.ffn.fc2.bias.detach(),
            ]
            for blk in self.blocks
        ]

        # Apply frozen terms first under no_grad, active term last with autograd
        ordered = sorted(coeffs.items(), key=lambda kv: (1 if kv[0] == grad_region_idx else 0, kv[0]))
        for idx, alpha in ordered:
            d = self._delta_for(idx)
            is_grad = (idx == grad_region_idx)
            ctx = torch.enable_grad() if is_grad else torch.no_grad()
            with ctx:
                if d.emb_mode == "sparse":
                    w_emb = w_emb.index_add(0, d.emb_idx, (d.emb_delta if is_grad else d.emb_delta.detach()) * alpha)
                elif d.emb_mode == "lowrank":
                    A = d.emb_A if is_grad else d.emb_A.detach()
                    B = d.emb_B if is_grad else d.emb_B.detach()
                    w_emb = w_emb + (A @ B) * (d.eh_scaling * alpha)
                elif d.emb_mode == "hybrid":
                    A = d.emb_A if is_grad else d.emb_A.detach()
                    B = d.emb_B if is_grad else d.emb_B.detach()
                    de = d.emb_delta if is_grad else d.emb_delta.detach()
                    w_emb = (w_emb + (A @ B) * (d.eh_scaling * alpha)).index_add(0, d.emb_idx, de * alpha)
                elif d.emb_mode == "full":
                    w_emb = w_emb + (d.emb_full if is_grad else d.emb_full.detach()) * alpha

                if d.head_mode == "sparse":
                    w_head = w_head.index_add(0, d.head_idx, (d.head_delta if is_grad else d.head_delta.detach()) * alpha)
                elif d.head_mode == "lowrank":
                    A = d.head_A if is_grad else d.head_A.detach()
                    B = d.head_B if is_grad else d.head_B.detach()
                    w_head = w_head + (A @ B) * (d.eh_scaling * alpha)
                elif d.head_mode == "hybrid":
                    A = d.head_A if is_grad else d.head_A.detach()
                    B = d.head_B if is_grad else d.head_B.detach()
                    dh = d.head_delta if is_grad else d.head_delta.detach()
                    w_head = (w_head + (A @ B) * (d.eh_scaling * alpha)).index_add(0, d.head_idx, dh * alpha)
                elif d.head_mode == "full":
                    w_head = w_head + (d.head_full if is_grad else d.head_full.detach()) * alpha

                if d.head_bias_enabled:
                    bh = (d.head_bias if is_grad else d.head_bias.detach()) * alpha
                    b_head = bh if b_head is None else (b_head + bh)

                if d.ffn_mode == "lora":
                    for l in range(self.cfg.n_layers):
                        a1 = d.fc1_A[l] if is_grad else d.fc1_A[l].detach()
                        b1 = d.fc1_B[l] if is_grad else d.fc1_B[l].detach()
                        a2 = d.fc2_A[l] if is_grad else d.fc2_A[l].detach()
                        b2 = d.fc2_B[l] if is_grad else d.fc2_B[l].detach()
                        ffns[l][0] = ffns[l][0] + (a1 @ b1) * (d.lora_scaling * alpha)
                        ffns[l][2] = ffns[l][2] + (a2 @ b2) * (d.lora_scaling * alpha)
                        if d.ffn_bias_delta:
                            bd1 = d.fc1_b_delta[l] if is_grad else d.fc1_b_delta[l].detach()
                            bd2 = d.fc2_b_delta[l] if is_grad else d.fc2_b_delta[l].detach()
                            ffns[l][1] = ffns[l][1] + bd1 * alpha
                            ffns[l][3] = ffns[l][3] + bd2 * alpha
                elif d.ffn_mode == "full":
                    # Not used in Exp 8B main configs; supported defensively
                    for l in range(self.cfg.n_layers):
                        src = d.ffn_full[l]
                        base_b = self.blocks[l].ffn
                        ffns[l][0] = ffns[l][0] + ((src.fc1.weight if is_grad else src.fc1.weight.detach()) - base_b.fc1.weight.detach()) * alpha
                        ffns[l][1] = ffns[l][1] + ((src.fc1.bias if is_grad else src.fc1.bias.detach()) - base_b.fc1.bias.detach()) * alpha
                        ffns[l][2] = ffns[l][2] + ((src.fc2.weight if is_grad else src.fc2.weight.detach()) - base_b.fc2.weight.detach()) * alpha
                        ffns[l][3] = ffns[l][3] + ((src.fc2.bias if is_grad else src.fc2.bias.detach()) - base_b.fc2.bias.detach()) * alpha

        return w_emb, w_head, b_head, [tuple(x) for x in ffns]

    def _run_from_weights(
        self,
        seqs: torch.Tensor,
        w_emb: torch.Tensor,
        w_head: torch.Tensor,
        b_head: Optional[torch.Tensor],
        ffns: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        blk_lns: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ln_f: Tuple[torch.Tensor, torch.Tensor],
        return_states: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]]]:
        x = seqs[:, :-1]
        y = seqs[:, 1:]
        B, T = x.shape
        d = self.cfg.d_model
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h0 = F.embedding(x, w_emb) + self.pos_emb_shared(pos)
        h = h0
        h_layers: List[torch.Tensor] = []
        for l, blk in enumerate(self.blocks):
            ln1_w, ln1_b, ln2_w, ln2_b = blk_lns[l]
            w1, b1, w2, b2 = ffns[l]
            h = h + blk.attn(F.layer_norm(h, (d,), ln1_w, ln1_b))
            z = F.gelu(F.linear(F.layer_norm(h, (d,), ln2_w, ln2_b), w1, b1))
            h = h + F.linear(z, w2, b2)
            if return_states:
                h_layers.append(h)
        h_f = F.layer_norm(h, (d,), ln_f[0], ln_f[1])
        logits = F.linear(h_f, w_head, b_head)
        loss_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="none",
        ).view(B, T)
        states = (h0, h_layers, h_f) if return_states else None
        return logits, loss_tok.mean(dim=1), states

    def _get_region_hidden_and_logits(
        self, seqs: torch.Tensor, region_idx: int
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Strictly no_grad hidden states & logits from a frozen base/delta region."""
        with torch.no_grad():
            if region_idx == 0:
                w_emb = self.base_tok_emb.weight.detach()
                w_head = self.base_lm_head.weight.detach()
                b_head = None
                ffns = [
                    (b.ffn.fc1.weight.detach(), b.ffn.fc1.bias.detach(), b.ffn.fc2.weight.detach(), b.ffn.fc2.bias.detach())
                    for b in self.blocks
                ]
                blk_lns, ln_f = self._node_ln_params(0)
            else:
                coeffs = self._region_coeffs(region_idx)
                w_emb, w_head, b_head, ffns = self._materialize_linear_weights(coeffs, grad_region_idx=-1)
                blk_lns, ln_f = self._blended_ln_params([(region_idx, 1.0)], detach=True)
            logits, _, states = self._run_from_weights(
                seqs, w_emb, w_head, b_head, ffns, blk_lns, ln_f, return_states=True
            )
            assert states is not None
            return states[0], states[1], states[2], logits

    def _forward_single_region(self, seqs_e: torch.Tensor, region_idx: int) -> torch.Tensor:
        kind = self.region_kinds[int(region_idx)]
        if kind == "base":
            is_tr = self.base_tok_emb.weight.requires_grad
            if is_tr:
                w_emb = self.base_tok_emb.weight
                w_head = self.base_lm_head.weight
                ffns = [(b.ffn.fc1.weight, b.ffn.fc1.bias, b.ffn.fc2.weight, b.ffn.fc2.bias) for b in self.blocks]
                blk_lns = [(b.ln1.weight, b.ln1.bias, b.ln2.weight, b.ln2.bias) for b in self.blocks]
                ln_f = (self.base_ln_f.weight, self.base_ln_f.bias)
            else:
                w_emb = self.base_tok_emb.weight.detach()
                w_head = self.base_lm_head.weight.detach()
                ffns = [(b.ffn.fc1.weight.detach(), b.ffn.fc1.bias.detach(), b.ffn.fc2.weight.detach(), b.ffn.fc2.bias.detach()) for b in self.blocks]
                blk_lns, ln_f = self._node_ln_params(0)
                blk_lns = [tuple(t.detach() for t in tup) for tup in blk_lns]
                ln_f = (ln_f[0].detach(), ln_f[1].detach())
            _, losses, _ = self._run_from_weights(seqs_e, w_emb, w_head, None, ffns, blk_lns, ln_f)
            return losses

        if kind == "delta":
            d = self._delta_for(region_idx)
            is_tr = any(p.requires_grad for p in d.parameters())
            coeffs = self._region_coeffs(region_idx)
            w_emb, w_head, b_head, ffns = self._materialize_linear_weights(
                coeffs, grad_region_idx=(region_idx if is_tr else -1)
            )
            if d.ln_mode == "full":
                blk_lns = [
                    (d.ln1_list[l].weight, d.ln1_list[l].bias, d.ln2_list[l].weight, d.ln2_list[l].bias)
                    for l in range(self.cfg.n_layers)
                ]
                ln_f = (d.ln_f.weight, d.ln_f.bias)
                if not is_tr:
                    blk_lns = [tuple(t.detach() for t in tup) for tup in blk_lns]
                    ln_f = (ln_f[0].detach(), ln_f[1].detach())
            else:
                blk_lns, ln_f = self._blended_ln_params([(region_idx, 1.0)], detach=True)
            _, losses, _ = self._run_from_weights(seqs_e, w_emb, w_head, b_head, ffns, blk_lns, ln_f)
            return losses

        if kind == "cold_full":
            cm: ColdFullRegion = self.cold_map[str(region_idx)]
            x = seqs_e[:, :-1]
            y = seqs_e[:, 1:]
            B, T = x.shape
            pos = torch.arange(T, device=x.device).unsqueeze(0)
            h = cm.tok_emb(x) + self.pos_emb_shared(pos).detach()
            for l, blk in enumerate(self.blocks):
                h = h + blk.attn(cm.ln1_list[l](h))
                h = h + cm.ffns[l](cm.ln2_list[l](h))
            logits = cm.lm_head(cm.ln_f(h))
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(B, T).mean(dim=1)

        if kind == "cross_gate":
            br: CrossGateBridge = self.bridge_map[str(region_idx)]
            h1_0, h1_l, h1_f, logits_1 = self._get_region_hidden_and_logits(seqs_e, br.parent1)
            h2_0, h2_l, h2_f, logits_2 = self._get_region_hidden_and_logits(seqs_e, br.parent2)
            logits = br.forward_bridge(h1_0, h2_0, h1_l, h2_l, h1_f, h2_f, logits_1, logits_2)
            y = seqs_e[:, 1:]
            B, T = y.shape
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(B, T).mean(dim=1)

        raise ValueError(f"Unknown region kind: {kind}")

    def _forward_region_logits(self, seqs: torch.Tensor, region_idx: int) -> torch.Tensor:
        with torch.no_grad():
            kind = self.region_kinds[int(region_idx)]
            if kind in ("base", "delta"):
                _, _, _, logits = self._get_region_hidden_and_logits(seqs, region_idx)
                return logits
            raise ValueError(f"Logits helper expects base/delta region, got {kind}")

    @torch.no_grad()
    def forward_delta_soup_pair(
        self, seqs: torch.Tensor, e1: int, e2: int, w1: float, w2: float
    ) -> torch.Tensor:
        """
        Zero-shot on-the-fly weight-space Linear Delta Composition ("LoRA Soup"):
          W_mix = W_0 + w1 * Delta_e1 + w2 * Delta_e2,  LN_mix = w1 * LN_e1 + w2 * LN_e2
        Executes a single transformer pass on seqs.
        """
        s = float(w1) + float(w2)
        nw1, nw2 = (float(w1) / s, float(w2) / s) if s > 0 else (0.5, 0.5)
        coeffs = self._mixture_coeffs([(e1, nw1), (e2, nw2)])
        w_emb, w_head, b_head, ffns = self._materialize_linear_weights(coeffs, grad_region_idx=-1)
        blk_lns, ln_f = self._blended_ln_params([(e1, nw1), (e2, nw2)], detach=True)
        _, losses, _ = self._run_from_weights(seqs, w_emb, w_head, b_head, ffns, blk_lns, ln_f)
        return losses

    @torch.no_grad()
    def forward_top2_logit_blend_pair(
        self, seqs: torch.Tensor, e1: int, e2: int, w1: float, w2: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Zero-shot Top-2 co-activation: runs BOTH full regions e1 and e2 (~2x active FLOPs).
        Returns (logit_blend_loss_per_seq, prob_mix_loss_per_seq).
        """
        s = float(w1) + float(w2)
        nw1, nw2 = (float(w1) / s, float(w2) / s) if s > 0 else (0.5, 0.5)
        z1 = self._forward_region_logits(seqs, e1)
        z2 = self._forward_region_logits(seqs, e2)
        y = seqs[:, 1:]
        B, T = y.shape

        z_mix = nw1 * z1 + nw2 * z2
        l_logit = F.cross_entropy(z_mix.reshape(-1, z_mix.size(-1)), y.reshape(-1), reduction="none").view(B, T).mean(dim=1)

        lp1 = F.log_softmax(z1, dim=-1) + math.log(max(1e-8, nw1))
        lp2 = F.log_softmax(z2, dim=-1) + math.log(max(1e-8, nw2))
        lp_mix = torch.logaddexp(lp1, lp2)
        l_prob = F.nll_loss(lp_mix.reshape(-1, lp_mix.size(-1)), y.reshape(-1), reduction="none").view(B, T).mean(dim=1)
        return l_logit, l_prob

    def coeffs_merge_flops(self, coeffs: Dict[int, float], include_bwd_for: int = -1) -> float:
        """Honest analytical FLOPs to reconstruct W_0 + sum_k coeffs[k] * Delta_k ONCE."""
        V, d, d_ff, L = self.cfg.vocab_size, self.cfg.d_model, self.cfg.d_ff, self.cfg.n_layers
        flops = 0.0
        for idx, _ in coeffs.items():
            cd = self._delta_for(idx)
            is_act = (idx == include_bwd_for)
            mult = 3.0 if is_act else 1.0
            if cd.emb_mode in ("sparse", "hybrid"):
                flops += float(cd.emb_idx.numel() * d) * (2.0 if is_act else 1.0)
            if cd.emb_mode in ("lowrank", "hybrid"):
                flops += mult * float(2 * V * d * cd.r_eh + V * d)
            if cd.head_mode in ("sparse", "hybrid"):
                flops += float(cd.head_idx.numel() * d) * (2.0 if is_act else 1.0)
            if cd.head_mode in ("lowrank", "hybrid"):
                flops += mult * float(2 * V * d * cd.r_eh + V * d)
            if cd.head_bias_enabled:
                flops += float(V) * (2.0 if is_act else 1.0)
            if cd.ffn_mode == "lora":
                flops += mult * float(L * (4 * d * d_ff * cd.r_ff + 2 * d * d_ff))
                if cd.ffn_bias_delta:
                    flops += float(L * (d_ff + d))
        return flops

    def delta_extra_flops_per_batch(self, region_idx: int) -> float:
        kind = self.region_kinds[int(region_idx)]
        if kind != "delta":
            return 0.0
        coeffs = self._region_coeffs(region_idx)
        return self.coeffs_merge_flops(coeffs, include_bwd_for=region_idx)

    def spawn_delta_region(
        self,
        parent_idx: int,
        coh_seqs: torch.Tensor,
        freeze_existing: bool = True,
    ) -> Tuple[int, Dict[str, Any]]:
        return self.spawn_multiparent_delta_region(
            parent_weights=[(int(parent_idx), 1.0)],
            coh_seqs=coh_seqs,
            freeze_existing=freeze_existing,
        )

    def spawn_multiparent_delta_region(
        self,
        parent_weights: List[Tuple[int, float]],
        coh_seqs: torch.Tensor,
        freeze_existing: bool = True,
    ) -> Tuple[int, Dict[str, Any]]:
        """
        Spawn a compact ChildRegionDelta rooted at an exact convex combination of frozen
        parents [(p1, w1), (p2, w2), ...] without storing any dense copy of the blend.
        """
        assert len(parent_weights) >= 1
        s = sum(float(w) for _, w in parent_weights)
        norm_pw = [(int(p), float(w) / s) for p, w in parent_weights if w > 0.0]
        for p, _ in norm_pw:
            assert 0 <= p < self.n_regions, f"Invalid parent idx {p}"
        if freeze_existing:
            self._freeze_all_existing()

        primary_parent = max(norm_pw, key=lambda kv: kv[1])[0]
        emb_idx, head_idx, sel_flops = self._select_sparse_token_indices(
            parent_idx=primary_parent,
            coh_seqs=coh_seqs,
            select_mode=self.delta_spec.sparse_select,
            k_emb=self.delta_spec.k_emb,
            k_head=self.delta_spec.k_head,
            tie_idx=self.delta_spec.tie_sparse_idx,
        )

        parent_lns = None
        if self.delta_spec.ln_mode == "full":
            blks_t, (fw_t, fb_t) = self._blended_ln_params(norm_pw, detach=True)
            parent_lns = (blks_t, (fw_t, fb_t))

        delta = ChildRegionDelta(
            cfg=self.cfg,
            spec=self.delta_spec,
            emb_idx=emb_idx,
            head_idx=head_idx,
            parent_lns=parent_lns,
            parent_ffns=None,
        )
        slot = len(self.child_deltas)
        self.child_deltas.append(delta)

        new_idx = self.n_regions
        self.delta_key_map[new_idx] = str(slot)
        self.region_kinds.append("delta")
        self.parent_weights.append(norm_pw)
        self.parent_ids.append(int(primary_parent))

        new_b = LightweightBidder(self.cfg)
        new_b.apply(_init_linear_emb)
        nn.init.zeros_(new_b.fc2.weight)
        nn.init.zeros_(new_b.fc2.bias)
        self.bidders.append(new_b)
        self.n_regions += 1

        meta = {
            "select_flops": sel_flops,
            "emb_idx": emb_idx.tolist() if emb_idx is not None else None,
            "head_idx": head_idx.tolist() if head_idx is not None else None,
            "child_float_params": delta.num_float_params(),
            "child_index_int32": delta.num_index_int32(),
            "parent_weights": norm_pw,
        }
        return new_idx, meta

    def spawn_cold_full_region(self, freeze_existing: bool = True) -> Tuple[int, Dict[str, Any]]:
        if freeze_existing:
            self._freeze_all_existing()
        cm = ColdFullRegion(self.cfg)
        new_idx = self.n_regions
        self.cold_map[str(new_idx)] = cm
        self.region_kinds.append("cold_full")
        self.parent_weights.append([])
        self.parent_ids.append(-1)

        new_b = LightweightBidder(self.cfg)
        new_b.apply(_init_linear_emb)
        nn.init.zeros_(new_b.fc2.weight)
        nn.init.zeros_(new_b.fc2.bias)
        self.bidders.append(new_b)
        self.n_regions += 1
        n_p = int(sum(p.numel() for p in cm.parameters()))
        return new_idx, {"child_float_params": n_p, "child_index_int32": 0}

    def spawn_cross_gate_bridge(
        self,
        parent1: int,
        parent2: int,
        w1_init: float = 0.5,
        bdims: Optional[Dict[str, int]] = None,
        freeze_existing: bool = True,
    ) -> Tuple[int, Dict[str, Any]]:
        assert 0 <= parent1 < self.n_regions and 0 <= parent2 < self.n_regions
        if freeze_existing:
            self._freeze_all_existing()
        br = CrossGateBridge(self.cfg, parent1=parent1, parent2=parent2, w1_init=w1_init, bdims=bdims)
        new_idx = self.n_regions
        self.bridge_map[str(new_idx)] = br
        self.region_kinds.append("cross_gate")
        self.parent_weights.append([(int(parent1), float(w1_init)), (int(parent2), 1.0 - float(w1_init))])
        self.parent_ids.append(int(parent1))

        new_b = LightweightBidder(self.cfg)
        new_b.apply(_init_linear_emb)
        nn.init.zeros_(new_b.fc2.weight)
        nn.init.zeros_(new_b.fc2.bias)
        self.bidders.append(new_b)
        self.n_regions += 1
        return new_idx, {
            "child_float_params": br.num_params(),
            "child_index_int32": 0,
            "bdims": br.bdims,
            "parent_weights": [(int(parent1), float(w1_init)), (int(parent2), 1.0 - float(w1_init))],
        }

    @torch.no_grad()
    def select_top2_and_soup_weight(
        self,
        probe_batch: torch.Tensor,
        grid: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    ) -> Tuple[int, int, float, List[float], Dict[str, float], float]:
        """
        Strictly unsupervised (zero labels, zero replay) parent pair selection + 1D blend
        weight grid search on probe_batch.
        Returns (p1, p2, best_w1, all_cand_losses, grid_losses, extra_flops_spent).
        """
        fwd_1 = gpt_forward_flops_per_seq(self.cfg)
        B = probe_batch.shape[0]
        # Score all existing frozen base/delta regions
        cand_losses: List[float] = []
        extra_flops = 0.0
        for e in range(self.n_regions):
            cand_losses.append(float(self._forward_single_region(probe_batch, e).mean().item()))
            if e > 0:
                extra_flops += B * fwd_1 + self.coeffs_merge_flops(self._region_coeffs(e))
            else:
                extra_flops += B * fwd_1

        order = np.argsort(cand_losses, kind="stable")
        p1 = int(order[0])
        p2 = int(order[1]) if len(order) > 1 else p1

        grid_losses: Dict[str, float] = {}
        best_w1 = 1.0
        best_loss = cand_losses[p1]
        grid_losses["1.00"] = best_loss
        grid_losses["0.00"] = cand_losses[p2]
        if p2 != p1:
            if cand_losses[p2] < best_loss:
                best_loss = cand_losses[p2]
                best_w1 = 0.0
            for w1 in grid:
                if w1 <= 0.0 or w1 >= 1.0:
                    continue
                coeffs = self._mixture_coeffs([(p1, w1), (p2, 1.0 - w1)])
                l_val = float(self.forward_delta_soup_pair(probe_batch, p1, p2, w1, 1.0 - w1).mean().item())
                grid_losses[f"{w1:.2f}"] = l_val
                extra_flops += B * fwd_1 + self.coeffs_merge_flops(coeffs)
                if l_val < best_loss:
                    best_loss = l_val
                    best_w1 = float(w1)

        return p1, p2, best_w1, cand_losses, grid_losses, float(extra_flops)

    @torch.no_grad()
    def select_top2_and_logit_weight(
        self,
        probe_batch: torch.Tensor,
        grid: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    ) -> Tuple[int, int, float, List[float], Dict[str, float], float]:
        """
        Strictly unsupervised (zero labels, zero replay) parent pair selection + 1D logit-blend
        weight grid search on probe_batch for CrossGateBridge initialization.
        Reuses the two parent forward passes (z1, z2) across all grid points!
        """
        fwd_1 = gpt_forward_flops_per_seq(self.cfg)
        B = probe_batch.shape[0]
        y = probe_batch[:, 1:]
        T = y.shape[1]
        cand_losses: List[float] = []
        extra_flops = 0.0
        for e in range(self.n_regions):
            cand_losses.append(float(self._forward_single_region(probe_batch, e).mean().item()))
            if e > 0:
                extra_flops += B * fwd_1 + self.coeffs_merge_flops(self._region_coeffs(e))
            else:
                extra_flops += B * fwd_1

        order = np.argsort(cand_losses, kind="stable")
        p1 = int(order[0])
        p2 = int(order[1]) if len(order) > 1 else p1

        grid_losses: Dict[str, float] = {"1.00": cand_losses[p1], "0.00": cand_losses[p2]}
        best_w1 = 1.0
        best_loss = cand_losses[p1]
        if p2 != p1:
            if cand_losses[p2] < best_loss:
                best_loss = cand_losses[p2]
                best_w1 = 0.0
            z1 = self._forward_region_logits(probe_batch, p1)
            z2 = self._forward_region_logits(probe_batch, p2)
            # Small extra cost for linear logit combos (z1, z2 already computed above!)
            V = z1.size(-1)
            for w1 in grid:
                if w1 <= 0.0 or w1 >= 1.0:
                    continue
                zm = w1 * z1 + (1.0 - w1) * z2
                lv = float(F.cross_entropy(zm.reshape(-1, V), y.reshape(-1)).item())
                grid_losses[f"{w1:.2f}"] = lv
                extra_flops += float(B * T * (3 * V + 7 * V))
                if lv < best_loss:
                    best_loss = lv
                    best_w1 = float(w1)

        return p1, p2, best_w1, cand_losses, grid_losses, float(extra_flops)

    def region_step_flops(self, region_idx: int, batch_size: int, is_active: bool) -> float:
        """Exact analytical FLOPs for executing region_idx on batch_size sequences."""
        fwd_1 = gpt_forward_flops_per_seq(self.cfg)
        kind = self.region_kinds[int(region_idx)]
        if not is_active:
            if kind == "cross_gate":
                br: CrossGateBridge = self.bridge_map[str(region_idx)]
                return float(batch_size * (2.0 * fwd_1 + bridge_forward_flops_per_seq(self.cfg, br.bdims)))
            return float(batch_size * fwd_1)
        if kind == "cross_gate":
            br = self.bridge_map[str(region_idx)]
            # Frozen top-2 parents run forward-only (no autograd!); only tiny bridge runs fwd+bwd (3x).
            return float(batch_size * (2.0 * fwd_1 + 3.0 * bridge_forward_flops_per_seq(self.cfg, br.bdims)))
        if kind == "delta":
            return float(batch_size * 3.0 * fwd_1 + self.delta_extra_flops_per_batch(region_idx))
        # base or cold_full
        return float(batch_size * 3.0 * fwd_1)

    def count_params(self) -> dict:
        base_r0 = (
            self.base_tok_emb.weight.numel()
            + self.pos_emb_shared.weight.numel()
            + sum(p.numel() for p in self.blocks.parameters())
            + sum(p.numel() for p in self.base_ln_f.parameters())
            + self.base_lm_head.weight.numel()
        )
        delta_floats = sum(cd.num_float_params() for cd in self.child_deltas)
        delta_ints = sum(cd.num_index_int32() for cd in self.child_deltas)
        cold_floats = sum(p.numel() for m in self.cold_map.values() for p in m.parameters())
        bridge_floats = sum(p.numel() for m in self.bridge_map.values() for p in m.parameters())
        tot_lm = base_r0 + delta_floats + cold_floats + bridge_floats
        tot_bid = sum(p.numel() for b in self.bidders for p in b.parameters())
        n_children = max(0, self.n_regions - 1)
        avg_child_f = ((tot_lm - base_r0) / float(n_children)) if n_children > 0 else 0.0
        return {
            "total_lm_params": int(tot_lm),
            "active_lm_params_per_seq": int(base_r0),
            "total_bidder_params": int(tot_bid),
            "total_index_int32": int(delta_ints),
            "total_stored_fp32_equiv": int(tot_lm + delta_ints),
            "base_r0_params": int(base_r0),
            "delta_params": int(delta_floats),
            "cold_params": int(cold_floats),
            "bridge_params": int(bridge_floats),
            "avg_child_params": float(avg_child_f),
            "extrap_r20_params": float(base_r0 + 19.0 * avg_child_f),
        }

    def snapshot_frozen_params(self, region_indices: List[int]) -> Dict[str, torch.Tensor]:
        """Exact L-inf parameter snapshot of specified regions for 0.00e+00 drift verification."""
        snap: Dict[str, torch.Tensor] = {}
        for r in region_indices:
            kind = self.region_kinds[int(r)]
            if kind == "base":
                for name, p in list(self.base_tok_emb.named_parameters(prefix=f"r{r}.emb")) + \
                        list(self.pos_emb_shared.named_parameters(prefix=f"r{r}.pos")) + \
                        list(self.blocks.named_parameters(prefix=f"r{r}.blk")) + \
                        list(self.base_ln_f.named_parameters(prefix=f"r{r}.lnf")) + \
                        list(self.base_lm_head.named_parameters(prefix=f"r{r}.head")):
                    snap[name] = p.detach().clone()
            elif kind == "delta":
                d = self._delta_for(r)
                for name, p in d.named_parameters(prefix=f"r{r}.delta"):
                    snap[name] = p.detach().clone()
            elif kind == "cold_full":
                for name, p in self.cold_map[str(r)].named_parameters(prefix=f"r{r}.cold"):
                    snap[name] = p.detach().clone()
            elif kind == "cross_gate":
                for name, p in self.bridge_map[str(r)].named_parameters(prefix=f"r{r}.br"):
                    snap[name] = p.detach().clone()
        return snap

    def compute_param_drift(self, snap: Dict[str, torch.Tensor], region_indices: List[int]) -> float:
        cur = self.snapshot_frozen_params(region_indices)
        max_d = 0.0
        for k, ref in snap.items():
            diff = float((cur[k] - ref).abs().max().item())
            if diff > max_d:
                max_d = diff
        return max_d
