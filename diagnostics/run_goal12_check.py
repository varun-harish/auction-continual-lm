"""
Fast end-to-end diagnostic for Goals 1 & 2 on real_v2048 (T=64, L=3, d=64):
  - Verifies CompactCMMTracker (2x16381 u4 = 18.5 KB/region, 57.7x smaller than Exp 6/7!)
  - Verifies ZeroReplayDeltaBrainGPT & ZeroReplayTransferBrainGPT eliminate the 9x
    warm-start forgetting spike on seed=1 (and seeds 0, 1, 2!)
  - Tests scale-free spawn gate (min_spawn_ood_frac + excess loss over region mu_loss)
  - Tests global shared-U basis (svd_r0 / learn_c1_freeze) vs per-child shU32 / shU16!
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from core.paths import results_dir
from tracks.track_a_zero_replay_deltas.compact_routing import (
    CompactCMMTracker,
    CompactOODBuffer,
    cmm_score_flops_per_seq,
    cmm_update_flops_per_seq,
    compute_end_to_end_bytes,
    route_compact_batch,
)
from experiments.exp4_real_text_emb_ln.exp4_variants import build_exp4_schedule, sample_exp4_batch
from core.flops import ModelConfig, gpt_forward_flops_per_seq, gpt_train_flops_per_seq
from core.modular_brain import compute_nmi_and_purity
from experiments.exp4_real_text_emb_ln.real_data import load_or_build_real_dataset
from tracks.track_a_zero_replay_deltas.zero_replay_brain import V2DeltaSpec, ZeroReplayDeltaBrainGPT, ZeroReplayTransferBrainGPT


@torch.no_grad()
def _eval_single(model: Any, region_idx: int, seqs: torch.Tensor, bs: int = 64) -> float:
    model.eval()
    tot = 0.0
    for s in range(0, seqs.shape[0], bs):
        tot += float(model._forward_single_region(seqs[s : s + bs], region_idx).sum().item())
    model.train()
    return tot / float(seqs.shape[0])


@torch.no_grad()
def _eval_compact(
    model: Any,
    trackers: List[CompactCMMTracker],
    test_tokens: torch.Tensor,
    audit_tokens: torch.Tensor,
    audit_domains: torch.Tensor,
    routing_mode: str,
    ood_dist_thresh: float,
    amb_gap: float,
    n_domains: int,
    bs: int = 64,
) -> Dict[str, Any]:
    model.eval()
    n_reg = model.n_regions
    per_dom = []
    conf = np.zeros((n_domains, n_reg), dtype=np.int64)
    eval_extra_fwds = 0.0
    eval_seqs = 0
    for d in range(n_domains):
        seqs = test_tokens[d]
        tot = 0.0
        for s in range(0, seqs.shape[0], bs):
            b = seqs[s : s + bs]
            eval_seqs += int(b.shape[0])
            r_ids, _, _, _, ef, _ = route_compact_batch(
                model, trackers, b, [True] * n_reg,
                routing_mode=routing_mode,
                ood_dist_thresh=ood_dist_thresh,
                amb_gap=amb_gap,
                immature_seqs=0,
                steps_since_spawn=999,
            )
            eval_extra_fwds += ef
            tot += float(model.forward_with_regions(b, r_ids).sum().item())
            for r in r_ids.cpu().numpy():
                conf[d, int(r)] += 1
        per_dom.append(tot / float(seqs.shape[0]))
    junk = audit_tokens[audit_domains == n_domains]
    jr = np.zeros(n_reg, dtype=np.int64)
    if junk.shape[0] > 0:
        for s in range(0, junk.shape[0], bs):
            b = junk[s : s + bs]
            r_ids, _, _, _, _, _ = route_compact_batch(
                model, trackers, b, [True] * n_reg,
                routing_mode=routing_mode, ood_dist_thresh=ood_dist_thresh, amb_gap=amb_gap,
                immature_seqs=0, steps_since_spawn=999,
            )
            for r in r_ids.cpu().numpy():
                jr[int(r)] += 1
    nmi, pur, act = compute_nmi_and_purity(conf)
    model.train()
    return {
        "per_domain_loss": per_dom,
        "mean_loss": float(np.mean(per_dom)),
        "conf_mat": conf.tolist(),
        "junk_routes": jr.tolist(),
        "nmi": nmi,
        "purity": pur,
        "active_regions": act,
        "eval_extra_fwd_per_seq": eval_extra_fwds / max(1, eval_seqs),
    }


def make_config(name: str):
    if name == "full_warm":
        return ("transfer", "full_parent", "best_loss", None)
    if name == "full_cold":
        return ("transfer", "full_cold", "cold", None)
    if name == "delta_shU32_hb_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="lowrank", head_mode="lowrank", r_eh=32, tie_eh_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "delta_shU16_hb_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="lowrank", head_mode="lowrank", r_eh=16, tie_eh_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "delta_globU32_svd_hb_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u", head_mode="shared_u", r_shared=32, shared_u_init="svd_r0", tie_shared_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "delta_globU32_lc1_hb_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u", head_mode="shared_u", r_shared=32, shared_u_init="learn_c1_freeze", tie_shared_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    if name == "delta_globU32_lc1_K64_hb_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u_sparse", head_mode="shared_u_sparse", r_shared=32, shared_u_init="learn_c1_freeze", tie_shared_u=True, k_emb=64, k_head=64, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0, sparse_select="salient_grad"))
    if name == "delta_globU32_lc1_K128_hb_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u_sparse", head_mode="shared_u_sparse", r_shared=32, shared_u_init="learn_c1_freeze", tie_shared_u=True, k_emb=128, k_head=128, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0, sparse_select="salient_grad"))
    if name == "delta_globU64_svd_hb_r8":
        return ("delta", None, "best_loss", V2DeltaSpec(emb_mode="shared_u", head_mode="shared_u", r_shared=64, shared_u_init="svd_r0", tie_shared_u=True, r_ff=8, head_bias=True, eh_scaling=2.0, lora_scaling=2.0))
    raise ValueError(name)


def run_one(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    method: str,
    seed: int,
    routing_mode: str = "cmm_nll",
    cms_rows: int = 2,
    cms_width: int = 16381,
    cms_bits: int = 4,
    steps_per_stage: int = 120,
    batch_size: int = 32,
    min_spawn_ood_frac: float = 0.0,
    spawn_excess_loss: float = -10.0,   # <0 disables excess check (matches Exp 7 spawn gate for fair Goal 2 comparison!)
    amb_gap: float = 0.50,
    ood_dist_thresh: float = 1.50,
    spawn_cooldown: int = 45,
    max_regions: int = 6,
    min_mi_gain: float = 0.25,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 77777)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    audit_tokens = bundle["audit_tokens"]
    audit_domains = bundle["audit_domains"]
    dom_indices = [np.where(train_domains == d)[0] for d in range(5)]
    stage_schedule = build_exp4_schedule("sequential")

    fam, init_mode, parent_mode, dspec = make_config(method)
    if fam == "transfer":
        model: Any = ZeroReplayTransferBrainGPT(model_cfg, use_bidder=False)
    else:
        model = ZeroReplayDeltaBrainGPT(model_cfg, delta_spec=dspec, use_bidder=False)

    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=3e-3, weight_decay=0.01)
    trackers = [CompactCMMTracker(model_cfg.vocab_size, n_rows=cms_rows, width=cms_width, bits=cms_bits, alpha=2.0)]
    ood_buf = CompactOODBuffer(model_cfg.vocab_size, model_cfg.seq_len, capacity=192)
    region_frozen = [False]
    reg_dom_cnt = np.zeros((max(max_regions, 6), 5), dtype=np.int64)

    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    fwd_flop_1 = gpt_forward_flops_per_seq(model_cfg)
    stage_budget = float(steps_per_stage * batch_size) * train_flop_1

    total_train_f = 0.0
    total_ovh_f = 0.0
    total_top2_seqs = 0
    total_protected = 0
    steps_since_spawn = 0
    global_step = 0
    spawn_events = []
    stage_evals = []
    mastered_loss = {}
    frozen_refs = {}
    max_drift = 0.0

    for stage_idx, true_dom in enumerate(stage_schedule):
        stage_f = 0.0
        while stage_f + batch_size * train_flop_1 <= stage_budget:
            global_step += 1
            steps_since_spawn += 1
            batch, batch_doms = sample_exp4_batch(
                rng, train_tokens, dom_indices, "sequential", "compact",
                stage_schedule, stage_idx, batch_size, stage_f, 0.0, 0.20,
            )
            x_in = batch[:, :-1]
            n_reg = model.n_regions

            f_ov = batch_size * cmm_score_flops_per_seq(model_cfg, n_reg, cms_rows)
            r_ids, ood_mask, nlls, dists, extra_fwds, rstats = route_compact_batch(
                model, trackers, batch, region_frozen,
                routing_mode=routing_mode,
                ood_dist_thresh=ood_dist_thresh,
                amb_gap=amb_gap,
                steps_since_spawn=steps_since_spawn,
                spawn_cooldown=spawn_cooldown,
            )
            f_ov += extra_fwds * fwd_flop_1
            total_top2_seqs += rstats["top2_checks"]
            total_protected += rstats["frozen_protected"]

            n_new_ood = 0
            if steps_since_spawn >= 15 and n_reg < max_regions and torch.any(ood_mask):
                ood_seqs = batch[ood_mask].detach()
                ood_buf.add(ood_seqs)
                n_new_ood = int(ood_seqs.shape[0])

            should_spawn = False
            coh_seqs = None
            probe_loss = None
            min_exc_loss = None
            coh_mi = 0.0
            if (
                steps_since_spawn >= spawn_cooldown
                and n_reg < max_regions
                and n_new_ood > 0
                and float(ood_mask.float().mean().item()) >= min_spawn_ood_frac
                and ood_buf.size >= 32
            ):
                is_coh, coh_seqs, coh_mi = ood_buf.check_coherent_novelty(min_buf=32, min_coherent=16, min_mi_gain=min_mi_gain, alpha=2.0)
                f_ov += float(ood_buf.size * 12 * model_cfg.seq_len)
                if is_coh and coh_seqs is not None and coh_seqs.shape[0] > 0:
                    pb = coh_seqs[:32]
                    cand_losses = [float(model._forward_single_region(pb, e).mean().item()) for e in range(n_reg)]
                    probe_loss = float(min(cand_losses))
                    exc_losses = [cand_losses[e] - trackers[e].mu_loss for e in range(n_reg)]
                    min_exc_loss = float(min(exc_losses))
                    f_ov += float(n_reg * pb.shape[0]) * fwd_flop_1
                    if spawn_excess_loss >= 0.0:
                        should_spawn = min_exc_loss > spawn_excess_loss
                    else:
                        should_spawn = probe_loss > 1.40

            if should_spawn:
                assert coh_seqs is not None
                pb = coh_seqs[:32]
                for old_e in range(n_reg):
                    if old_e not in frozen_refs:
                        dom_e = int(np.argmax(reg_dom_cnt[old_e, :4]))
                        frozen_refs[old_e] = (dom_e, _eval_single(model, old_e, test_tokens[dom_e, :64]))
                cand_losses = model.candidate_parent_losses(pb)
                chosen_parent = -1 if parent_mode == "cold" else int(np.argmin(cand_losses))

                for old_e in range(n_reg):
                    region_frozen[old_e] = True
                    trackers[old_e].freeze()

                if fam == "transfer":
                    new_idx = model.spawn_with_parent(parent_idx=chosen_parent, init_mode=init_mode, freeze_existing=True)
                else:
                    new_idx, dmeta = model.spawn_delta_region(parent_idx=chosen_parent, coh_seqs=coh_seqs, freeze_existing=True)
                    f_ov += float(dmeta["select_flops"])
                region_frozen.append(False)
                new_tr = CompactCMMTracker(model_cfg.vocab_size, n_rows=cms_rows, width=cms_width, bits=cms_bits, alpha=2.0)
                new_tr.seed_clean(coh_seqs[:, :-1])
                trackers.append(new_tr)
                lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=3e-3, weight_decay=0.01)

                p_dom = int(np.argmax(reg_dom_cnt[chosen_parent, :4])) if chosen_parent >= 0 else -1
                spawn_events.append({
                    "stage_idx": stage_idx, "true_dom": int(true_dom), "global_step": int(global_step),
                    "new_region": int(new_idx), "parent_idx": int(chosen_parent), "parent_dom": p_dom,
                    "ood_frac": round(float(ood_mask.float().mean().item()), 3),
                    "coh_mi": round(coh_mi, 3), "probe_loss": round(probe_loss, 3) if probe_loss is not None else None,
                    "min_exc_loss": round(min_exc_loss, 3) if min_exc_loss is not None else None,
                })
                steps_since_spawn = 0
                ood_buf.clear()
                n_reg = model.n_regions
                r_ids = r_ids.clone()
                r_ids[ood_mask] = new_idx

            if fam == "delta":
                for e in range(n_reg):
                    if torch.any(r_ids == e):
                        f_ov += model.delta_extra_flops_per_batch(e)

            lm_opt.zero_grad(set_to_none=True)
            losses = model.forward_with_regions(batch, r_ids)
            if losses.requires_grad:
                losses.mean().backward()
                torch.nn.utils.clip_grad_norm_(model.lm_parameters(), 1.0)
                lm_opt.step()

            winners_np = r_ids.cpu().numpy()
            for e in range(n_reg):
                if region_frozen[e]:
                    continue
                idx_e = np.where(winners_np == e)[0]
                if len(idx_e) > 0:
                    idx_t = torch.from_numpy(idx_e)
                    trackers[e].update(x_in[idx_t].detach())
                    trackers[e].update_loss(losses[idx_t].detach())
                    f_ov += len(idx_e) * cmm_update_flops_per_seq(model_cfg, cms_rows)

            f_tr = batch_size * train_flop_1
            total_train_f += f_tr
            total_ovh_f += f_ov
            stage_f += f_tr + f_ov

            for db, rb in zip(batch_doms, winners_np):
                if int(rb) < reg_dom_cnt.shape[0]:
                    reg_dom_cnt[int(rb), int(db)] += 1

        for fe, (de, ref_l) in frozen_refs.items():
            cur_l = _eval_single(model, fe, test_tokens[de, :64])
            max_drift = max(max_drift, abs(cur_l - ref_l))

        ev = _eval_compact(model, trackers, test_tokens, audit_tokens, audit_domains, routing_mode, ood_dist_thresh, amb_gap, 4)
        ev["stage_idx"] = stage_idx
        stage_evals.append(ev)
        if true_dom not in mastered_loss:
            mastered_loss[true_dom] = ev["per_domain_loss"][true_dom]

    final_ev = stage_evals[-1]
    fgt_d = [final_ev["per_domain_loss"][d] - mastered_loss[d] for d in range(3)]
    pstats = model.count_params()
    bstats = compute_end_to_end_bytes(pstats, trackers, ood_buf)
    tot_f = total_train_f + total_ovh_f

    return {
        "method": method, "routing_mode": routing_mode, "seed": seed,
        "min_spawn_ood_frac": min_spawn_ood_frac, "spawn_excess_loss": spawn_excess_loss,
        "global_steps": global_step, "wall_sec": round(time.time() - t0, 1),
        "n_regions": model.n_regions, "parent_ids": model.parent_ids,
        "final_mean_loss": final_ev["mean_loss"],
        "final_per_domain": final_ev["per_domain_loss"],
        "mean_forgetting": float(np.mean(fgt_d)),
        "forgetting_per_dom": fgt_d,
        "nmi": final_ev["nmi"], "purity": final_ev["purity"],
        "conf_mat": final_ev["conf_mat"], "junk_routes": final_ev["junk_routes"],
        "max_drift": max_drift,
        "overhead_pct": 100.0 * total_ovh_f / max(1.0, tot_f),
        "top2_seqs": total_top2_seqs, "protected_seqs": total_protected,
        "params": pstats, "bytes": bstats, "spawn_events": spawn_events,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--tag", type=str, default="goal12_check")
    args = ap.parse_args()

    torch.set_num_threads(4)
    bundle = load_or_build_real_dataset(
        cache_dir=str(results_dir('exp4_real_text_emb_ln', 'real_data_cache')),
        vocab_size=2048, seq_len=64, train_per_domain=6000,
    )
    cfg = ModelConfig(vocab_size=int(bundle["vocab_size"]), seq_len=64, n_layers=3, d_model=64, n_heads=4, d_ff=256)

    runs_spec = [
        # Goal 2 isolation on EXACT Exp 7 spawn gate (0.0 / 1.40) -> tests compact CMM + no-bidder + LOO seed alone!
        ("full_warm",                    "cmm_nll",         0.0,  -1.0),
        ("delta_shU32_hb_r8",            "cmm_nll",         0.0,  -1.0),
        # Goal 2 with margin + hybrid top-2 + fixed scale-free spawn gate
        ("full_warm",                    "cmm_nll_margin",  0.30,  0.70),
        ("delta_shU32_hb_r8",            "cmm_nll_margin",  0.30,  0.70),
        ("delta_shU32_hb_r8",            "cmm_hybrid_top2", 0.30,  0.70),
        # Goal 1 ultra-compact global shared-U basis ablations!
        ("delta_globU32_svd_hb_r8",      "cmm_hybrid_top2", 0.30,  0.70),
        ("delta_globU32_lc1_hb_r8",      "cmm_hybrid_top2", 0.30,  0.70),
        ("delta_globU32_lc1_K64_hb_r8",  "cmm_hybrid_top2", 0.30,  0.70),
        ("delta_globU64_svd_hb_r8",      "cmm_hybrid_top2", 0.30,  0.70),
        ("delta_shU16_hb_r8",            "cmm_hybrid_top2", 0.30,  0.70),
    ]

    out_dir = results_dir('track_a_zero_replay_deltas')
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    print(f"{'Method':<28} | {'Route':<15} | {'s':>1} | {'Loss':>6} | {'Fgt':>7} | {'NMI':>5} | {'R':>1} | {'End2End':>8} | {'Rtr%Δ':>6} | {'Ovh%':>5} | {'Drift':>7} | {'s_t':>4}")
    print("-" * 124)
    for seed in args.seeds:
        for method, rmode, mof, exc in runs_spec:
            res = run_one(bundle, cfg, method, seed, routing_mode=rmode, min_spawn_ood_frac=mof, spawn_excess_loss=exc)
            out.append(res)
            b = res["bytes"]
            print(
                f"{method:<28} | {rmode:<15} | {seed:>1} | {res['final_mean_loss']:6.3f} | {res['mean_forgetting']:+7.4f} | "
                f"{res['nmi']:5.3f} | {res['n_regions']:>1} | {b['total_bytes_end_to_end']/1e6:7.3f}M | {b['router_pct_of_delta']:5.1f}% | "
                f"{res['overhead_pct']:4.2f}% | {res['max_drift']:7.1e} | {res['wall_sec']:4.0f}"
            , flush=True)
            if seed == 1 and method in ("full_warm", "delta_shU32_hb_r8"):
                print(f"    conf_mat={res['conf_mat']} junk={res['junk_routes']} spawns={[(e['true_dom'], e['global_step'], e['parent_idx']) for e in res['spawn_events']]}", flush=True)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(out, indent=2))
    print(f"Saved: {out_dir / f'{args.tag}.json'}")


if __name__ == "__main__":
    main()
