"""
Fast mechanistic diagnostic for Experiment 8A:
When Stage-0 attention has enough steps to form an induction/entity-copying circuit
(steps_per_stage=400 on cross_ref, V=219), how well does zero-shot Shared-KV transfer
entity bindings across region boundaries under:
  - full_warm           (per-region tok_emb/ln1/ln2/ffn/ln_f/lm_head, parent-selected warm-start)
  - full_cold           (per-region tok_emb/ln1/ln2/ffn/ln_f/lm_head, cold random child init)
  - delta_eh_shU32_hb_r8 (Exp 7 Shared-U parent-delta compression)
  - shared_emb_ln1      (ablation: frozen Stage-0 tok_emb + ln1 + attn, per-region ffn/ln2/ln_f/head)
  - shared_emb_only     (ablation: frozen Stage-0 tok_emb + attn, per-region ln1/ffn/ln2/ln_f/head)
  - joint_oracle        (upper bound: single dense model trained on all 4 domains jointly)

Reports BOTH:
  - Same-domain entity-slot NLL & Top-1 acc (did each region learn copying internally?)
  - Cross-domain entity-slot NLL & Top-1 acc for Shared-KV vs Isolated-KV (did copying survive
    the region handoff boundary?)
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from core.paths import results_dir
from experiments.exp8a_span_kv_handoff.cross_ref_data import CROSS_REF_DOMAINS, _DEF_FNS, _REF_FNS, _encode, _sample_entities, load_or_build_cross_ref_dataset
from experiments.exp4_real_text_emb_ln.exp4_models import FullEHModularBrainGPT
from experiments.exp4_real_text_emb_ln.exp4_variants import Exp4RunConfig, build_exp4_schedule, sample_exp4_batch
from core.flops import ModelConfig
from core.modular_brain import ModularBrainGPT
from experiments.exp8a_span_kv_handoff.span_kv_handoff import extract_region_view, forward_span_routed
from experiments.exp7_transfer_compression.transfer_models import CompressedDeltaBrainGPT, DeltaSpec, TransferModularBrainGPT


def _build_same_domain_ref_sets(bundle: Dict[str, Any], n_per_dom: int = 256, seed: int = 999) -> Dict[int, Dict[str, Any]]:
    vocab = bundle["vocab"]
    rng = random.Random(seed)
    out = {}
    for d in range(4):
        seqs, masks = [], []
        for _ in range(n_per_dom):
            n, p, it, num = _sample_entities(rng)
            s1 = _DEF_FNS[d](rng, n, p, it, num)
            s2, offs = _REF_FNS[d](rng, n, p, it, num)
            seqs.append(s1 + s2)
            rm = np.zeros(64, dtype=bool)
            for off in offs:
                rm[31 + off] = True
            masks.append(rm)
        out[d] = {
            "seqs": torch.from_numpy(_encode(seqs, vocab)),
            "ref_mask": np.stack(masks, axis=0),
        }
    return out


@torch.no_grad()
def _eval_ref_pair(model: Any, seqs: torch.Tensor, r_a: int, r_b: int, ref_mask: np.ndarray, kv_mode: str = "shared", is_dense: bool = False):
    model.eval()
    B, S = seqs.shape
    T = S - 1
    y = seqs[:, 1:].numpy()
    if is_dense:
        x = seqs[:, :-1]
        r0 = torch.zeros(B, dtype=torch.long)
        h = model.tok_emb(x) + model.pos_emb(torch.arange(T).unsqueeze(0))
        for blk in model.blocks:
            h = blk(h, r0)
        logits = model.lm_head(model.ln_f(h))
        lt = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seqs[:, 1:].reshape(-1), reduction="none").view(B, T).numpy()
        preds = logits.argmax(dim=-1).numpy()
    else:
        tr = torch.empty((B, T), dtype=torch.long)
        tr[:, :32] = r_a
        tr[:, 32:] = r_b
        lt_t, lg_t = forward_span_routed(model, seqs, tr, kv_mode=kv_mode, return_logits=True)
        lt = lt_t.numpy()
        preds = lg_t.argmax(dim=-1).numpy()
    ref_nll = float(lt[ref_mask].mean())
    ref_acc = float((preds[ref_mask] == y[ref_mask]).mean())
    return ref_nll, ref_acc, float(lt.mean())


def _train_oracle_routed(
    bundle: Dict[str, Any], cfg: ModelConfig, variant: str, steps_per_stage: int, seed: int
) -> Any:
    """
    Train with true domain ownership (cleanest possible isolation of the induction circuit
    question, zero routing noise!) for exact steps_per_stage per domain in order 0->1->2->3.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 777)
    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    dom_idx = [np.where(train_domains == d)[0] for d in range(4)]
    B = 32
    lr = 3e-3

    def sample_d(d: int) -> torch.Tensor:
        ix = dom_idx[d][rng.integers(0, len(dom_idx[d]), size=B)]
        return train_tokens[ix]

    if variant == "joint_oracle":
        model = ModularBrainGPT(cfg, method="dense", n_regions=1)
        opt = torch.optim.AdamW(model.lm_parameters(), lr=lr, weight_decay=0.01)
        for _ in range(steps_per_stage * 4):
            ds = rng.integers(0, 4, size=B)
            batch = torch.stack([train_tokens[dom_idx[int(d)][rng.integers(0, len(dom_idx[int(d)]))]] for d in ds])
            opt.zero_grad(set_to_none=True)
            loss = model.forward_with_regions(batch, torch.zeros(B, dtype=torch.long)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.lm_parameters(), 1.0)
            opt.step()
        return model

    if variant == "delta_eh_shU32_hb_r8":
        ds = DeltaSpec(
            emb_mode="lowrank", head_mode="lowrank", ffn_mode="lora", ln_mode="full",
            r_eh=32, r_ff=8, lora_scaling=2.0, eh_scaling=2.0, eh_kaiming=True,
            tie_eh_u=True, head_bias=True, ffn_bias_delta=True, parent_mode="best_loss",
        )
        model = CompressedDeltaBrainGPT(cfg, delta_spec=ds)
        for d in range(4):
            if d > 0:
                p_losses = [float(model._forward_single_region(bundle["probe_tokens"][d, :32], e).mean().item()) for e in range(d)]
                parent = int(np.argmin(p_losses))
                model.spawn_delta_region(parent_idx=parent, coh_seqs=bundle["probe_tokens"][d], freeze_existing=True)
            opt = torch.optim.AdamW(model.lm_parameters(), lr=lr, weight_decay=0.01)
            r_ids = torch.full((B,), d, dtype=torch.long)
            for _ in range(steps_per_stage):
                opt.zero_grad(set_to_none=True)
                loss = model.forward_with_regions(sample_d(d), r_ids).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), 1.0)
                opt.step()
        return model

    if variant in ("full_warm", "full_cold", "shared_emb_only", "shared_emb_ln1"):
        model = TransferModularBrainGPT(cfg, n_regions=1, per_region_ln=True, per_region_pos=False)
        for d in range(4):
            if d > 0:
                if variant == "full_cold":
                    model.spawn_with_parent(parent_idx=-1, init_mode="full_cold", freeze_existing=True)
                else:
                    p_losses = [float(model._forward_single_region(bundle["probe_tokens"][d, :32], e).mean().item()) for e in range(d)]
                    parent = int(np.argmin(p_losses))
                    model.spawn_with_parent(parent_idx=parent, init_mode="full_parent", freeze_existing=True)
                if variant in ("shared_emb_only", "shared_emb_ln1"):
                    # Keep Stage-0 tok_emb permanently frozen & shared across all regions!
                    with torch.no_grad():
                        model.tok_embs[d].weight.copy_(model.tok_embs[0].weight.detach())
                    model.tok_embs[d].weight.requires_grad = False
                if variant == "shared_emb_ln1":
                    # Also keep Stage-0 ln1 permanently frozen & shared across all regions!
                    for blk in model.blocks:
                        with torch.no_grad():
                            blk.ln1_list[d].weight.copy_(blk.ln1_list[0].weight.detach())
                            blk.ln1_list[d].bias.copy_(blk.ln1_list[0].bias.detach())
                        for p in blk.ln1_list[d].parameters():
                            p.requires_grad = False
            opt = torch.optim.AdamW(model.lm_parameters(), lr=lr, weight_decay=0.01)
            r_ids = torch.full((B,), d, dtype=torch.long)
            for _ in range(steps_per_stage):
                opt.zero_grad(set_to_none=True)
                loss = model.forward_with_regions(sample_d(d), r_ids).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), 1.0)
                opt.step()
        return model

    if variant == "shared_emb_ln1_r0_2x":
        # Check if Stage-0 just needs more steps (2x R0 warmup) while still freezing attn permanently!
        model = TransferModularBrainGPT(cfg, n_regions=1, per_region_ln=True, per_region_pos=False)
        for d in range(4):
            if d > 0:
                p_losses = [float(model._forward_single_region(bundle["probe_tokens"][d, :32], e).mean().item()) for e in range(d)]
                model.spawn_with_parent(parent_idx=int(np.argmin(p_losses)), init_mode="full_parent", freeze_existing=True)
                with torch.no_grad():
                    model.tok_embs[d].weight.copy_(model.tok_embs[0].weight.detach())
                model.tok_embs[d].weight.requires_grad = False
                for blk in model.blocks:
                    with torch.no_grad():
                        blk.ln1_list[d].weight.copy_(blk.ln1_list[0].weight.detach())
                        blk.ln1_list[d].bias.copy_(blk.ln1_list[0].bias.detach())
                    for p in blk.ln1_list[d].parameters():
                        p.requires_grad = False
            opt = torch.optim.AdamW(model.lm_parameters(), lr=lr, weight_decay=0.01)
            r_ids = torch.full((B,), d, dtype=torch.long)
            n_st = steps_per_stage * (2 if d == 0 else 1)
            for _ in range(n_st):
                opt.zero_grad(set_to_none=True)
                loss = model.forward_with_regions(sample_d(d), r_ids).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), 1.0)
                opt.step()
        return model

    raise ValueError(variant)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps-per-stage", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-dir", type=str, default=str(results_dir('exp8a_span_kv_handoff')))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    bundle = load_or_build_cross_ref_dataset(str(out_dir / "data_cache"))
    same_sets = _build_same_domain_ref_sets(bundle, n_per_dom=256)
    cfg = ModelConfig(vocab_size=int(bundle["vocab_size"]), seq_len=64, n_layers=3, d_model=64, n_heads=4, d_ff=256)

    variants = ["full_warm", "full_cold", "delta_eh_shU32_hb_r8", "shared_emb_only", "shared_emb_ln1", "joint_oracle"]
    results = {}
    print(f"=== Cross-Ref Induction Diagnostic | steps_per_stage={args.steps_per_stage} seed={args.seed} ===", flush=True)
    print(f"Chance baseline: NLL={bundle['xref_chance_nll']:.3f}, Acc={bundle['xref_chance_acc']*100:.2f}%\n", flush=True)

    for v in variants:
        t0 = time.time()
        model = _train_oracle_routed(bundle, cfg, v, args.steps_per_stage, args.seed)
        is_d = v == "joint_oracle"
        same_nlls, same_accs, same_full = [], [], []
        for d in range(4):
            nl, ac, fl = _eval_ref_pair(model, same_sets[d]["seqs"], d, d, same_sets[d]["ref_mask"], "shared", is_d)
            same_nlls.append(nl)
            same_accs.append(ac)
            same_full.append(fl)

        xr_sh_n, xr_sh_a, xr_is_n, xr_is_a = [], [], [], []
        per_pair = {}
        for key, obj in bundle["cross_ref_sets"].items():
            a, b = obj["pair"]
            nl_s, ac_s, _ = _eval_ref_pair(model, obj["seqs"], a, b, obj["ref_mask"], "shared", is_d)
            nl_i, ac_i, _ = _eval_ref_pair(model, obj["seqs"], a, b, obj["ref_mask"], "isolated", is_d)
            xr_sh_n.append(nl_s); xr_sh_a.append(ac_s)
            xr_is_n.append(nl_i); xr_is_a.append(ac_i)
            per_pair[key] = {"sh_nll": nl_s, "sh_acc": ac_s, "is_nll": nl_i, "is_acc": ac_i}

        print(
            f"  {v:<22} ({time.time()-t0:5.1f}s) | same_d_acc={[round(100*x,1) for x in same_accs]} "
            f"pure={[round(x,3) for x in same_full]} | XREF_SH={np.mean(xr_sh_n):.3f}({100*np.mean(xr_sh_a):5.1f}%) "
            f"vs XREF_ISO={np.mean(xr_is_n):.3f}({100*np.mean(xr_is_a):5.1f}%)",
            flush=True,
        )
        results[v] = {
            "same_d_nll": same_nlls, "same_d_acc": same_accs, "same_d_full": same_full,
            "xref_shared_nll": float(np.mean(xr_sh_n)), "xref_shared_acc": float(np.mean(xr_sh_a)),
            "xref_iso_nll": float(np.mean(xr_is_n)), "xref_iso_acc": float(np.mean(xr_is_a)),
            "per_pair": per_pair,
        }

    out_f = out_dir / f"diag_crossref_induction_st{args.steps_per_stage}_s{args.seed}.json"
    out_f.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {out_f}")


if __name__ == "__main__":
    main()
