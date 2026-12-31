"""
Principled Continual Brain variants for Experiment 2 (Messy Continual Streams).

Implements:
  - bigram_v2   : auction_moe with HashedBigramTracker (self-purifying, outlier-resistant,
                  H=16381 buckets) + causal leave-one-out OODCoherenceBuffer + per-sample
                  spawn/maturation routing (zero junk thrashing, zero tracker poisoning,
                  zero duplicate region spawning on recurring domains).
  - fullcov_emb : ablation using Stage-0 learned tok_emb (frozen at first spawn, zero drift)
                  + shrunk full-covariance Mahalanobis tracker (tests embedding-layer
                  features on high-overlap 2-3 sigma English domains).
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from core.continual_brain import (
    compute_familiarity_features,
    familiarity_flops_per_seq,
)
from core.density_trackers import (
    FullCovMahalTracker,
    HashedBigramTracker,
    OODCoherenceBuffer,
    fullcov_mahal_flops_per_seq,
    hashed_bigram_score_flops_per_seq,
    hashed_bigram_update_flops_per_seq,
)
from core.flops import (
    ModelConfig,
    bidder_forward_flops_per_seq,
    bidder_train_flops_per_seq,
    gpt_forward_flops_per_seq,
    gpt_train_flops_per_seq,
)
from core.modular_brain import (
    ModularBrainGPT,
    RegionReplayBuffer,
    adapter_train_flops_per_seq,
    compute_nmi_and_purity,
)
from experiments.exp2_messy_streams.run_messy_continual import (
    MessyRunConfig,
    build_stage_schedule,
    sample_messy_batch,
)


@torch.no_grad()
def _score_variant_bids(
    model: ModularBrainGPT,
    trackers: List[Any],
    x_in: torch.Tensor,
    unigram_nll: torch.Tensor,
    variant: str,
    emb_basis: Optional[torch.Tensor],
    ood_gamma: float,
    ood_margin: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c_hat = model.score_all_bidders(x_in, unigram_nll)  # (B, E)
    if variant == "bigram_v2":
        dists = torch.stack([tr.distance(x_in) for tr in trackers], dim=1)  # (B, E)
    elif variant == "fullcov_emb":
        assert emb_basis is not None
        feats = compute_familiarity_features(x_in, emb_basis)
        dists = torch.stack([tr.distance(feats) for tr in trackers], dim=1)
    else:
        raise ValueError(variant)
    penalty = ood_gamma * F.relu(dists - ood_margin)
    bids = c_hat - penalty
    return bids, c_hat, dists


@torch.no_grad()
def _evaluate_variant(
    model: ModularBrainGPT,
    test_tokens: torch.Tensor,
    audit_tokens: torch.Tensor,
    audit_domains: torch.Tensor,
    unigram_nll: torch.Tensor,
    trackers: List[Any],
    variant: str,
    emb_basis: Optional[torch.Tensor],
    ood_gamma: float,
    ood_margin: float,
    batch_size: int = 64,
) -> Dict[str, Any]:
    model.eval()
    n_reg = model.n_regions
    per_domain_loss: List[float] = []
    conf_mat = np.zeros((4, n_reg), dtype=np.int64)

    for d in range(4):
        seqs = test_tokens[d]
        total_l = 0.0
        n_tot = seqs.shape[0]
        for s in range(0, n_tot, batch_size):
            batch = seqs[s : s + batch_size]
            bids, _, _ = _score_variant_bids(
                model, trackers, batch[:, :-1], unigram_nll,
                variant=variant, emb_basis=emb_basis,
                ood_gamma=ood_gamma, ood_margin=ood_margin,
            )
            r_ids = bids.argmax(dim=-1)
            losses = model.forward_with_regions(batch, r_ids)
            total_l += float(losses.sum().item())
            for r in r_ids.cpu().numpy():
                conf_mat[d, int(r)] += 1
        per_domain_loss.append(total_l / float(n_tot))

    junk_seqs = audit_tokens[audit_domains == 4]
    junk_routes = np.zeros(n_reg, dtype=np.int64)
    for s in range(0, junk_seqs.shape[0], batch_size):
        batch = junk_seqs[s : s + batch_size]
        bids, _, _ = _score_variant_bids(
            model, trackers, batch[:, :-1], unigram_nll,
            variant=variant, emb_basis=emb_basis,
            ood_gamma=ood_gamma, ood_margin=ood_margin,
        )
        r_ids = bids.argmax(dim=-1)
        for r in r_ids.cpu().numpy():
            junk_routes[int(r)] += 1

    nmi, purity, active = compute_nmi_and_purity(conf_mat)
    model.train()
    return {
        "per_domain_loss": per_domain_loss,
        "mean_loss": float(np.mean(per_domain_loss)),
        "conf_mat": conf_mat.tolist(),
        "junk_routes": junk_routes.tolist(),
        "nmi": nmi,
        "purity": purity,
        "active_regions": active,
        "n_regions": n_reg,
    }


def run_variant_experiment(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    rcfg: MessyRunConfig,
    variant: str = "bigram_v2",
    bigram_buckets: int = 16381,
    ood_gamma: Optional[float] = None,
    ood_margin: Optional[float] = None,
    spawn_dist_thresh: Optional[float] = None,
    spawn_loss_thresh: Optional[float] = None,
    min_mi_gain: float = 0.80,
    min_coherent: int = 16,
    skip_junk_grad: bool = False,
) -> Dict[str, Any]:
    """Run auction_moe with variant in {'bigram_v2', 'fullcov_emb'} at exact FLOP accounting."""
    assert rcfg.method == "auction_moe"
    t0 = time.time()
    torch.manual_seed(rcfg.seed)
    np.random.seed(rcfg.seed)
    rng = np.random.default_rng(rcfg.seed + 77777)

    # Sensible universal defaults (NOT dataset-specific!)
    if variant == "bigram_v2":
        ood_gamma = 4.0 if ood_gamma is None else ood_gamma
        ood_margin = 0.50 if ood_margin is None else ood_margin
        spawn_dist_thresh = 1.50 if spawn_dist_thresh is None else spawn_dist_thresh
        spawn_loss_thresh = 1.40 if spawn_loss_thresh is None else spawn_loss_thresh
    elif variant == "fullcov_emb":
        ood_gamma = 10.0 if ood_gamma is None else ood_gamma
        ood_margin = 0.85 if ood_margin is None else ood_margin
        spawn_dist_thresh = 0.95 if spawn_dist_thresh is None else spawn_dist_thresh
        spawn_loss_thresh = 1.40 if spawn_loss_thresh is None else spawn_loss_thresh
    else:
        raise ValueError(variant)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    audit_tokens = bundle["audit_tokens"]
    audit_domains = bundle["audit_domains"]
    unigram_nll = bundle["unigram_nll"]
    dom_indices = [np.where(train_domains == d)[0] for d in range(5)]

    stage_schedule = build_stage_schedule(rcfg.scenario)
    model = ModularBrainGPT(model_cfg, method="auction_moe", n_regions=1)
    lm_opt = torch.optim.AdamW(model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay)

    assert model.bidders is not None
    bid_opts = [torch.optim.AdamW(model.bidders[0].parameters(), lr=rcfg.lr_bidder, weight_decay=1e-4)]
    replays = [RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len)]
    region_frozen = [False]

    if variant == "bigram_v2":
        trackers: List[Any] = [HashedBigramTracker(model_cfg.vocab_size, n_buckets=bigram_buckets)]
        frozen_emb_basis: Optional[torch.Tensor] = None
    else:
        trackers = [FullCovMahalTracker(4 * model_cfg.d_model, shrink=0.1, max_samples=1024)]
        frozen_emb_basis = None
        r0_snap_tokens: List[torch.Tensor] = []

    ood_buf = OODCoherenceBuffer(
        model_cfg.vocab_size, model_cfg.seq_len, capacity=96, n_buckets=bigram_buckets
    )

    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    fwd_flop_1 = gpt_forward_flops_per_seq(model_cfg)
    adapter_flop_1 = adapter_train_flops_per_seq(model_cfg, rank=model.adapter_rank)
    bid_fwd_1 = bidder_forward_flops_per_seq(model_cfg)
    bid_tr_1 = bidder_train_flops_per_seq(model_cfg)

    B = rcfg.batch_size
    stage_budget = float(rcfg.steps_per_stage * B) * train_flop_1
    ramp_flops = float(rcfg.ramp_steps * B) * train_flop_1
    total_flops_train = 0.0
    total_flops_ovh = 0.0

    steps_since_spawn = 0
    spawn_events: List[Dict[str, Any]] = []
    global_step = 0
    stage_evals: List[Dict[str, Any]] = []
    mastered_loss: Dict[int, float] = {}
    stage_routing_hist: List[Dict[str, Any]] = []
    trace: List[Dict[str, float]] = []

    for stage_idx, true_dom in enumerate(stage_schedule):
        stage_flops = 0.0
        stage_route_counts = np.zeros((5, max(rcfg.max_regions, 4)), dtype=np.int64)
        stage_spawns_before = len(spawn_events)

        while stage_flops + B * train_flop_1 <= stage_budget:
            global_step += 1
            steps_since_spawn += 1
            batch, batch_doms = sample_messy_batch(
                rng,
                train_tokens,
                dom_indices,
                rcfg.scenario,
                rcfg.method,
                stage_schedule,
                stage_idx,
                B,
                stage_flops,
                ramp_flops,
                rcfg.junk_frac,
            )
            x_in = batch[:, :-1]
            n_reg = model.n_regions

            if variant == "fullcov_emb":
                cur_basis = (
                    frozen_emb_basis
                    if frozen_emb_basis is not None
                    else F.normalize(model.tok_emb.weight.detach(), dim=-1)
                )
                f_ov = B * (n_reg * bid_fwd_1 + fullcov_mahal_flops_per_seq(model_cfg, n_reg))
            else:
                cur_basis = None
                f_ov = B * (n_reg * bid_fwd_1 + hashed_bigram_score_flops_per_seq(model_cfg, n_reg))

            bids, _, dists = _score_variant_bids(
                model, trackers, x_in, unigram_nll,
                variant=variant, emb_basis=cur_basis,
                ood_gamma=ood_gamma, ood_margin=ood_margin,
            )
            frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
            active_ids = [e for e in range(n_reg) if not region_frozen[e]]

            _, r_ids = bids.max(dim=-1)
            min_dists, _ = dists.min(dim=-1)
            ood_mask = min_dists > spawn_dist_thresh

            # Infant maturation: route sequences that are OOD for all frozen regions to the nascent region
            if frozen_ids and active_ids and steps_since_spawn < rcfg.spawn_cooldown:
                frozen_min_d, _ = dists[:, frozen_ids].min(dim=-1)
                ood_for_frozen = frozen_min_d > spawn_dist_thresh
                if torch.any(ood_for_frozen):
                    r_ids = r_ids.clone()
                    r_ids[ood_for_frozen] = active_ids[-1]

            # Feed OOD sequences (full T+1) into coherence buffer (only after brief initial settling)
            n_new_ood = 0
            if steps_since_spawn >= 15 and n_reg < rcfg.max_regions and torch.any(ood_mask):
                ood_seqs = batch[ood_mask].detach()
                ood_buf.add(ood_seqs)
                n_new_ood = int(ood_seqs.shape[0])

            should_spawn = False
            coh_seqs: Optional[torch.Tensor] = None
            probe_loss = None
            coh_mi = 0.0

            if (
                steps_since_spawn >= rcfg.spawn_cooldown
                and n_reg < rcfg.max_regions
                and n_new_ood > 0
                and ood_buf.size >= 32
            ):
                if variant == "bigram_v2":
                    is_coh, coh_seqs, coh_mi = ood_buf.check_coherent_novelty(
                        min_buf=32, min_coherent=min_coherent, min_mi_gain=min_mi_gain
                    )
                    f_ov += float(ood_buf.size * 12 * model_cfg.seq_len)
                else:
                    # fullcov_emb ablation: trigger when >= 35% of recent batch is OOD (no bigram buffer)
                    if float(ood_mask.float().mean().item()) >= 0.35:
                        is_coh = True
                        coh_seqs = batch[ood_mask].detach()
                    else:
                        is_coh = False

                if is_coh and coh_seqs is not None and coh_seqs.shape[0] > 0:
                    probe_batch = coh_seqs[:32]
                    probe_bids, _, _ = _score_variant_bids(
                        model, trackers, probe_batch[:, :-1], unigram_nll,
                        variant=variant, emb_basis=cur_basis,
                        ood_gamma=ood_gamma, ood_margin=ood_margin,
                    )
                    probe_r = probe_bids.argmax(dim=-1)
                    with torch.no_grad():
                        probe_loss = float(model.forward_with_regions(probe_batch, probe_r).mean().item())
                    f_ov += probe_batch.shape[0] * (fwd_flop_1 + n_reg * bid_fwd_1)
                    if probe_loss > spawn_loss_thresh:
                        should_spawn = True

            if should_spawn:
                # Freeze Stage-0 learned tok_emb on first spawn (and refit R0 full-cov snapshot!)
                if variant == "fullcov_emb" and frozen_emb_basis is None:
                    frozen_emb_basis = F.normalize(model.tok_emb.weight.detach(), dim=-1).clone()
                    cur_basis = frozen_emb_basis
                    if r0_snap_tokens:
                        snap = torch.cat(r0_snap_tokens, dim=0)
                        trackers[0].refit(compute_familiarity_features(snap, frozen_emb_basis))
                        f_ov += snap.shape[0] * fullcov_mahal_flops_per_seq(model_cfg, 1)

                for old_e in range(n_reg):
                    region_frozen[old_e] = True
                    trackers[old_e].frozen = True
                    assert model.bidders is not None
                    for p in model.bidders[old_e].parameters():
                        p.requires_grad = False

                new_idx = model.spawn_new_region(freeze_existing=True)
                region_frozen.append(False)
                assert model.bidders is not None
                bid_opts.append(
                    torch.optim.AdamW(
                        model.bidders[new_idx].parameters(),
                        lr=rcfg.lr_bidder,
                        weight_decay=1e-4,
                    )
                )
                replays.append(RegionReplayBuffer(rcfg.replay_capacity, model_cfg.seq_len))
                if variant == "bigram_v2":
                    new_tr: Any = HashedBigramTracker(model_cfg.vocab_size, n_buckets=bigram_buckets)
                    if coh_seqs is not None and coh_seqs.shape[0] > 0:
                        new_tr.seed_clean(coh_seqs[:, :-1])
                    trackers.append(new_tr)
                else:
                    trackers.append(FullCovMahalTracker(4 * model_cfg.d_model, shrink=0.1, max_samples=1024))

                lm_opt = torch.optim.AdamW(
                    model.lm_parameters(), lr=rcfg.lr_lm, weight_decay=rcfg.weight_decay
                )
                spawn_events.append(
                    {
                        "stage_idx": stage_idx,
                        "true_dom": true_dom,
                        "global_step": global_step,
                        "new_region": new_idx,
                        "min_dist": round(float(min_dists.mean().item()), 3),
                        "ood_frac": round(float(ood_mask.float().mean().item()), 3),
                        "coh_mi": round(coh_mi, 3),
                        "probe_loss": round(probe_loss, 3) if probe_loss is not None else None,
                        "junk_in_batch": int((batch_doms == 4).sum()),
                    }
                )
                steps_since_spawn = 0
                ood_buf.clear()
                n_reg = model.n_regions

                # Per-sample routing on the spawn step: send familiar seqs to frozen regions,
                # ONLY OOD seqs to the newly spawned region!
                frozen_min_d, _ = dists.min(dim=-1)
                r_ids = r_ids.clone()
                r_ids[frozen_min_d > spawn_dist_thresh] = new_idx

            # Forward + backward on winning unfrozen regions
            lm_opt.zero_grad(set_to_none=True)
            losses = model.forward_with_regions(batch, r_ids)

            if skip_junk_grad and variant == "bigram_v2":
                # Optional ablation: downweight/skip sequences far worse than region baseline & global unigram
                # (zero labels: uses only tracker excess NLL & realized loss vs unigram entropy)
                seq_uni = unigram_nll[x_in].mean(dim=-1)
                min_nll = torch.stack([tr.nll(x_in) for tr in trackers], dim=1).min(dim=1).values
                keep_lm = ~((min_nll > seq_uni + 1.5) & (losses.detach() > seq_uni - 0.5))
                if keep_lm.any() and losses[keep_lm].requires_grad:
                    losses[keep_lm].mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                    lm_opt.step()
            else:
                if losses.requires_grad:
                    losses.mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.lm_parameters(), rcfg.grad_clip)
                    lm_opt.step()

            f_tr = B * (train_flop_1 + adapter_flop_1)

            l_np = losses.detach().cpu().numpy()
            targets = np.clip(-l_np, -6.0, 0.0).astype(np.float32)
            winners_np = r_ids.cpu().numpy()

            feats_cur = (
                compute_familiarity_features(x_in, cur_basis)
                if (variant == "fullcov_emb" and cur_basis is not None)
                else None
            )

            assert model.bidders is not None
            for e in range(n_reg):
                if region_frozen[e]:
                    continue
                idx_e = np.where(winners_np == e)[0]
                if len(idx_e) > 0:
                    idx_t = torch.from_numpy(idx_e)
                    if variant == "bigram_v2":
                        trackers[e].update(x_in[idx_t].detach())
                        f_ov += len(idx_e) * hashed_bigram_update_flops_per_seq(model_cfg)
                    else:
                        assert feats_cur is not None
                        trackers[e].update(feats_cur[idx_t])
                        if e == 0 and frozen_emb_basis is None:
                            r0_snap_tokens.append(x_in[idx_t].detach())
                            if sum(t.shape[0] for t in r0_snap_tokens) > 1024:
                                r0_snap_tokens = r0_snap_tokens[-32:]
                    replays[e].add(x_in[idx_t].detach(), torch.from_numpy(targets[idx_e]))
                if replays[e].size >= 16:
                    rx, ry = replays[e].sample(rcfg.replay_batch, rng)
                    bid_opts[e].zero_grad(set_to_none=True)
                    pred = model.bidders[e](rx, model.tok_emb.weight, unigram_nll)
                    F.smooth_l1_loss(pred, ry).backward()
                    torch.nn.utils.clip_grad_norm_(model.bidders[e].parameters(), 1.0)
                    bid_opts[e].step()
                    f_ov += rx.shape[0] * bid_tr_1

            total_flops_train += f_tr
            total_flops_ovh += f_ov
            stage_flops += f_tr + f_ov

            for d_b, r_b in zip(batch_doms, winners_np):
                if int(r_b) < stage_route_counts.shape[1]:
                    stage_route_counts[int(d_b), int(r_b)] += 1

            if global_step % 15 == 0:
                clean_mask = batch_doms < 4
                junk_mask = batch_doms == 4
                md_np = min_dists.cpu().numpy()
                trace.append(
                    {
                        "step": global_step,
                        "stage_idx": stage_idx,
                        "n_regions": n_reg,
                        "mean_min_dist": float(md_np.mean()),
                        "clean_min_dist": float(md_np[clean_mask].mean()) if clean_mask.any() else 0.0,
                        "junk_min_dist": float(md_np[junk_mask].mean()) if junk_mask.any() else 0.0,
                        "mean_loss": float(l_np.mean()),
                        "clean_loss": float(l_np[clean_mask].mean()) if clean_mask.any() else 0.0,
                        "junk_loss": float(l_np[junk_mask].mean()) if junk_mask.any() else 0.0,
                    }
                )

        ev = _evaluate_variant(
            model, test_tokens, audit_tokens, audit_domains, unigram_nll,
            trackers=trackers, variant=variant,
            emb_basis=(frozen_emb_basis if variant == "fullcov_emb" else None)
            if frozen_emb_basis is not None
            else (F.normalize(model.tok_emb.weight.detach(), dim=-1) if variant == "fullcov_emb" else None),
            ood_gamma=ood_gamma, ood_margin=ood_margin,
        )
        ev["stage_idx"] = stage_idx
        ev["true_dom"] = true_dom
        ev["spawns_this_stage"] = len(spawn_events) - stage_spawns_before
        stage_evals.append(ev)
        if true_dom not in mastered_loss:
            mastered_loss[true_dom] = ev["per_domain_loss"][true_dom]
        stage_routing_hist.append(
            {
                "stage_idx": stage_idx,
                "true_dom": true_dom,
                "counts": stage_route_counts[:, : model.n_regions].tolist(),
            }
        )

    final_ev = stage_evals[-1]
    forgetting_per_dom = [final_ev["per_domain_loss"][d] - mastered_loss[d] for d in range(3)]
    r0_reuse_frac = None
    if rcfg.scenario == "recurring" and len(stage_routing_hist) >= 4:
        c_s3 = np.asarray(stage_routing_hist[3]["counts"])[0]
        r0_reuse_frac = float(c_s3[0] / max(1, c_s3.sum()))

    tot_f = total_flops_train + total_flops_ovh
    method_label = f"auction_{variant}" + ("_skipj" if skip_junk_grad else "")
    return {
        "scenario": rcfg.scenario,
        "method": method_label,
        "variant": variant,
        "seed": rcfg.seed,
        "wall_sec": time.time() - t0,
        "flops": {
            "train": total_flops_train,
            "overhead": total_flops_ovh,
            "total": tot_f,
            "overhead_frac": (total_flops_ovh / tot_f) if tot_f > 0 else 0.0,
        },
        "spawn_events": spawn_events,
        "n_regions_final": model.n_regions,
        "final_per_domain": final_ev["per_domain_loss"],
        "final_mean_loss": final_ev["mean_loss"],
        "final_max_loss": float(np.max(final_ev["per_domain_loss"])),
        "forgetting_per_dom": forgetting_per_dom,
        "mean_forgetting": float(np.mean(forgetting_per_dom)),
        "final_nmi": final_ev["nmi"],
        "final_purity": final_ev["purity"],
        "final_conf_mat": final_ev["conf_mat"],
        "final_junk_routes": final_ev["junk_routes"],
        "r0_reuse_frac": r0_reuse_frac,
        "stage_evals": stage_evals,
        "stage_routing_hist": stage_routing_hist,
        "trace": trace,
    }
