"""
Diagnostic 3 (~15 seconds on cached diag1 checkpoints):
  Test key-wise sharp-match cross-KV gating:
    allow_cross(t, j) = (score(t, j) > max_self(t) + margin)
  and combinations with:
    - layer isolation (share L0 only, or L0..L_{l}, isolate upper layers)
    - soft logit bias on non-matching cross keys
    - cross-region logit gap scaling
    - also check `rms_match` on V only / K only!
  Plus check per-token cross-region key-match recall on real_v2048 natural shared_ctx!
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from core.paths import results_dir
from experiments.exp8a_span_kv_handoff.cross_ref_data import load_or_build_cross_ref_dataset
from experiments.exp8a_span_kv_handoff.run_exp8a import load_benchmark
from experiments.exp8a_span_kv_handoff.span_kv_handoff import _get_shared_attn, build_mixed_eval_suite, extract_region_view


OUT_DIR = results_dir('track_b_kv_handoff')
SRC_DIR = results_dir('exp8a_span_kv_handoff')


@torch.no_grad()
def forward_span_selective_kv(
    model: Any,
    seqs: torch.Tensor,
    token_regions: torch.Tensor,
    views: List[Any],
    mode: str = "shared",
    margin: float = 0.0,
    layer_share_max: int = 999,
    cross_bias: float = 0.0,
    soft_temp: float = 0.0,
    keep_self_max_ref: bool = True,
    val_rms_match: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Strictly causal selective KV handoff forward pass.
    All modes preserve exact streaming KV-cache semantics (past K/V computed ONCE).

    mode:
      - 'shared'        : all causal cross-region keys allowed
      - 'isolated'      : no cross-region keys allowed
      - 'key_gate'      : keep cross key j iff score(t, j) > ref_self(t) + margin
                          (soft_temp > 0 applies smooth sigmoid log-gate instead of hard mask)
      - 'head_gate'     : keep ALL cross keys in head h iff max_cross(t) > ref_self(t) + margin
      - 'top1_key_gate' : keep ONLY the single argmax cross key j* iff score(t, j*) > ref_self(t) + margin
      - 'excess_bias'   : apply cross_bias ONLY to keys below threshold (let sharp matches through unpenalized!)
    """
    model.eval()
    x = seqs[:, :-1]
    y = seqs[:, 1:]
    B, T = x.shape
    n_reg = model.n_regions
    d = model.cfg.d_model
    V = model.cfg.vocab_size
    dev = x.device
    pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)

    present_regs = [e for e in range(n_reg) if bool(torch.any(token_regions == e).item())]
    reg_masks = {e: (token_regions == e) for e in present_regs}
    h = torch.empty((B, T, d), dtype=views[present_regs[0]].emb_weight.dtype, device=dev)
    for e in present_regs:
        m = reg_masks[e]
        h[m] = F.embedding(x[m], views[e].emb_weight) + F.embedding(pos[m], views[e].pos_emb_weight)

    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=dev)).view(1, 1, T, T)
    same_r = (token_regions.unsqueeze(2) == token_regions.unsqueeze(1)).unsqueeze(1)
    self_mask = causal & same_r
    cross_mask = causal & (~same_r)

    for l in range(model.cfg.n_layers):
        attn = _get_shared_attn(model, l)
        u = torch.empty_like(h)
        for e in present_regs:
            m = reg_masks[e]
            u[m] = views[e].ln1[l](h[m])
        q, k, v = attn.qkv(u).split(d, dim=-1)
        q = q.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)
        k = k.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)
        v = v.view(B, T, attn.n_heads, attn.d_head).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.d_head))
        if mode == "isolated" or l > layer_share_max:
            scores = scores.masked_fill(~self_mask, float("-inf"))
        elif mode == "shared":
            scores = scores.masked_fill(~causal, float("-inf"))
        else:
            sc_self = scores.masked_fill(~self_mask, float("-inf"))
            ref_self = sc_self.max(dim=-1, keepdim=True).values
            if mode == "key_gate":
                gap_ij = scores - ref_self
                if soft_temp > 0.0:
                    g = torch.sigmoid(soft_temp * (gap_ij - margin)).clamp(min=1e-6)
                    scores = scores + torch.where(cross_mask, torch.log(g), torch.zeros_like(scores))
                else:
                    drop = cross_mask & (gap_ij <= margin)
                    scores = scores.masked_fill(drop, float("-inf"))
            elif mode == "head_gate":
                sc_cross = scores.masked_fill(~cross_mask, float("-inf"))
                max_c = sc_cross.max(dim=-1, keepdim=True).values
                gap = max_c - ref_self
                if soft_temp > 0.0:
                    g = torch.sigmoid(soft_temp * (gap - margin)).clamp(min=1e-6)
                    scores = scores + torch.where(cross_mask, torch.log(g), torch.zeros_like(scores))
                else:
                    drop = cross_mask & (gap <= margin)
                    scores = scores.masked_fill(drop, float("-inf"))
            elif mode == "top1_key_gate":
                sc_cross = scores.masked_fill(~cross_mask, float("-inf"))
                max_c = sc_cross.max(dim=-1, keepdim=True).values
                is_top = cross_mask & (scores >= max_c - 1e-6) & ((scores - ref_self) > margin)
                scores = scores.masked_fill(cross_mask & (~is_top), float("-inf"))
            elif mode == "excess_bias":
                # Unpenalized if score > ref_self + margin; penalized by cross_bias otherwise!
                low_cross = cross_mask & ((scores - ref_self) <= margin)
                scores = torch.where(low_cross, scores - cross_bias, scores)
            else:
                raise ValueError(mode)
            scores = scores.masked_fill(~causal, float("-inf"))

        att = F.softmax(scores, dim=-1)
        if val_rms_match and mode != "isolated" and l <= layer_share_max:
            v_norm = torch.sqrt((v * v).mean(dim=-1, keepdim=True) + 1e-6)
            v_unit = v / v_norm
            sf = self_mask.float()
            self_v_rms = (sf @ v_norm) / sf.sum(dim=-1, keepdim=True).clamp(min=1.0)
            v_c = (torch.where(cross_mask, att, torch.zeros_like(att)) @ v_unit) * self_v_rms
            v_s = torch.where(self_mask, att, torch.zeros_like(att)) @ v
            y_att = (v_c + v_s).transpose(1, 2).contiguous().view(B, T, d)
        else:
            y_att = (att @ v).transpose(1, 2).contiguous().view(B, T, d)
        h = h + attn.proj(y_att)

        h_out = torch.empty_like(h)
        for e in present_regs:
            m = reg_masks[e]
            h_out[m] = h[m] + views[e].ffn_fns[l](views[e].ln2[l](h[m]))
        h = h_out

    logits = torch.empty((B, T, V), dtype=h.dtype, device=dev)
    for e in present_regs:
        m = reg_masks[e]
        logits[m] = F.linear(views[e].ln_f(h[m]), views[e].head_weight, views[e].head_bias)
    loss_tok = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none").view(B, T)
    return loss_tok, logits


def main() -> None:
    torch.set_num_threads(4)
    datasets = {}
    for bm in ("real_v2048", "overlap_hard"):
        ck = torch.load(OUT_DIR / f"diag1_{bm}_fullwarm_s0.pt", map_location="cpu")
        model, dom_owner = ck["model"], ck["dom_owner"]
        views = [extract_region_view(model, e) for e in range(model.n_regions)]
        bundle, _, _, _ = load_benchmark(bm, SRC_DIR)
        mixed = build_mixed_eval_suite(bundle["test_tokens"], bundle["unigram_nll"], n_per_pair=32, n_inter4=64, seed=20260)
        seqs = torch.cat([v["seqs"] for v in mixed["concat2"].values()], dim=0)
        doms = np.concatenate([v["tok_doms"] for v in mixed["concat2"].values()], axis=0)
        r_t = torch.empty_like(torch.from_numpy(doms)).long()
        for d, r in dom_owner.items():
            r_t[torch.from_numpy(doms == d)] = r
        datasets[bm] = (model, views, seqs, r_t, None)
        if mixed.get("shared_ctx") is not None:
            sc = mixed["shared_ctx"]
            sr = torch.empty_like(torch.from_numpy(sc["tok_doms"])).long()
            for d, r in dom_owner.items():
                sr[torch.from_numpy(sc["tok_doms"] == d)] = r
            datasets[f"{bm}_shctx"] = (model, views, sc["seqs"], sr, sc["ref_mask"])

    bundle_xr = load_or_build_cross_ref_dataset(str(SRC_DIR / "data_cache"))
    model_xr = torch.load(OUT_DIR / "diag1_crossref400_fullwarm_s0.pt", map_location="cpu")
    views_xr = [extract_region_view(model_xr, e) for e in range(model_xr.n_regions)]
    xr_seqs, xr_r, xr_rm = [], [], []
    for key, obj in bundle_xr["cross_ref_sets"].items():
        a, b = obj["pair"]
        sq = obj["seqs"][:48]
        rt = torch.empty((sq.shape[0], 64), dtype=torch.long)
        rt[:, :32] = a; rt[:, 32:] = b
        xr_seqs.append(sq); xr_r.append(rt); xr_rm.append(obj["ref_mask"][:48])
    datasets["cross_ref_400"] = (model_xr, views_xr, torch.cat(xr_seqs, dim=0), torch.cat(xr_r, dim=0), np.concatenate(xr_rm, axis=0))

    cfgs = [
        ("shared", dict(mode="shared")),
        ("isolated", dict(mode="isolated")),
        ("shareL0_only", dict(mode="shared", layer_share_max=0)),
        ("key_gate_m0.0", dict(mode="key_gate", margin=0.0)),
        ("key_gate_m0.3", dict(mode="key_gate", margin=0.3)),
        ("key_gate_m0.5", dict(mode="key_gate", margin=0.5)),
        ("key_gate_m0.8", dict(mode="key_gate", margin=0.8)),
        ("key_gate_m1.0", dict(mode="key_gate", margin=1.0)),
        ("key_gate_m0.0_L0", dict(mode="key_gate", margin=0.0, layer_share_max=0)),
        ("key_gate_m0.3_L0", dict(mode="key_gate", margin=0.3, layer_share_max=0)),
        ("key_gate_m0.5_L0", dict(mode="key_gate", margin=0.5, layer_share_max=0)),
        ("key_gate_m0.8_L0", dict(mode="key_gate", margin=0.8, layer_share_max=0)),
        ("key_gate_m0.5_L0_vr", dict(mode="key_gate", margin=0.5, layer_share_max=0, val_rms_match=True)),
        ("top1_kg_m0.0", dict(mode="top1_key_gate", margin=0.0)),
        ("top1_kg_m0.3", dict(mode="top1_key_gate", margin=0.3)),
        ("top1_kg_m0.5", dict(mode="top1_key_gate", margin=0.5)),
        ("top1_kg_m0.5_L0", dict(mode="top1_key_gate", margin=0.5, layer_share_max=0)),
        ("top1_kg_m0.0_L0", dict(mode="top1_key_gate", margin=0.0, layer_share_max=0)),
        ("top1_kg_m0.3_L0", dict(mode="top1_key_gate", margin=0.3, layer_share_max=0)),
        ("head_gate_m0.5_L0", dict(mode="head_gate", margin=0.5, layer_share_max=0)),
        ("head_gate_m0.8_L0", dict(mode="head_gate", margin=0.8, layer_share_max=0)),
        ("head_gate_m0.5_s4", dict(mode="head_gate", margin=0.5, soft_temp=4.0)),
        ("key_gate_m0.5_s4", dict(mode="key_gate", margin=0.5, soft_temp=4.0)),
        ("exc_bias_m0.5_b3", dict(mode="excess_bias", margin=0.5, cross_bias=3.0)),
        ("exc_bias_m0.5_b5", dict(mode="excess_bias", margin=0.5, cross_bias=5.0)),
        ("exc_bias_m0.8_b5", dict(mode="excess_bias", margin=0.8, cross_bias=5.0)),
        ("exc_bias_m0.5_b5_L0", dict(mode="excess_bias", margin=0.5, cross_bias=5.0, layer_share_max=0)),
        ("exc_bias_m0.3_b4_L0", dict(mode="excess_bias", margin=0.3, cross_bias=4.0, layer_share_max=0)),
        ("exc_bias_m0.0_b4_L0", dict(mode="excess_bias", margin=0.0, cross_bias=4.0, layer_share_max=0)),
    ]

    print(f"{'policy':<22} | {'real_c2':>7} {'real_sr':>7} | {'ovlp_c2':>7} {'ovlp_sr':>7} | {'xr_all':>6} {'xr_nr':>6} {'xr_ref':>6} {'xr_acc':>6}", flush=True)
    res = {}
    for cname, kw in cfgs:
        row = {}
        for name, (model, views, seqs, r_t, rm) in datasets.items():
            N = seqs.shape[0]
            sl, sr_l, snr_l, cr, cnr, hits = 0.0, 0.0, 0.0, 0, 0, 0
            for s in range(0, N, 64):
                lt, lg = forward_span_selective_kv(model, seqs[s:s+64], r_t[s:s+64], views, **kw)
                lt_np = lt.numpy()
                sl += float(lt_np.mean(axis=1).sum())
                if rm is not None:
                    rmb = rm[s:s+64]
                    sr_l += float(lt_np[rmb].sum()); cr += int(rmb.sum())
                    if name == "cross_ref_400":
                        snr = np.zeros_like(rmb); snr[:, 32:] = ~rmb[:, 32:]
                        snr_l += float(lt_np[snr].sum()); cnr += int(snr.sum())
                        hits += int((lg.argmax(dim=-1).numpy()[rmb] == seqs[s:s+64, 1:].numpy()[rmb]).sum())
            row[name] = {
                "loss": sl / N,
                "ref_loss": sr_l / cr if cr else None,
                "nonref_loss": snr_l / cnr if cnr else None,
                "ref_acc": float(hits) / cr if (cr and name == "cross_ref_400") else None,
            }
        res[cname] = row
        xr = row["cross_ref_400"]
        rsr = row.get("real_v2048_shctx", {}).get("ref_loss", float("nan"))
        osr = row.get("overlap_hard_shctx", {}).get("ref_loss", float("nan"))
        print(
            f"{cname:<22} | {row['real_v2048']['loss']:7.4f} {rsr:7.4f} | "
            f"{row['overlap_hard']['loss']:7.4f} {osr:7.4f} | "
            f"{xr['loss']:6.4f} {xr['nonref_loss']:6.4f} {xr['ref_loss']:6.3f} {xr['ref_acc']*100:5.1f}%",
            flush=True,
        )
    p = OUT_DIR / "diag3_selective_kv.json"
    p.write_text(json.dumps(res, indent=2))
    print(f"Saved: {p}", flush=True)


if __name__ == "__main__":
    main()
