"""
Equal-FLOP training & evaluation loop implementing all 5 allocators:
  1. uniform       : Random exclusive allocation (100% FLOPs to training)
  2. loss_filter   : Independent full-forward loss filtering (OBS, exact fwd FLOPs billed)
  3. indep_cheap   : Independent cheap-scorer filtering (same bidder & target, NO auction)
  4. auction       : Second-price (Vickrey) auction + budget-and-externality pacing + reserve
  5. oracle        : Upper-bound hidden-domain router (0 routing FLOPs)

Key engineering invariants:
  - Every model i has its OWN exact FLOP budget F_i = flop_budget / n_models (including all
    bidding, credit-assignment, probe-refresh, and filtering FLOPs incurred by model i).
  - Every model trains with fixed optimizer batch size B (via a per-model won-sequence queue),
    eliminating variable-batch-size AdamW step distortion.
  - Strictly untouched test_eval vs. probe_val + off-policy audit on held-out audit_pool.
"""

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from core.flops import FlopMeter, ModelConfig, gpt_train_flops_per_seq
from core.models import LowRankValGrad, SmallGPT


@dataclass
class RunConfig:
    method: str                 # 'uniform' | 'loss_filter' | 'indep_cheap' | 'auction' | 'oracle'
    regime: str = "disjoint"    # 'disjoint' | 'overlap'
    seed: int = 0
    n_models: int = 4
    batch_size: int = 16        # Exact AdamW batch size per model
    pool_size: int = 80         # Candidate sequences pulled per round (4*16 clean + 16 junk = 80)
    flop_budget: float = 0.0    # Exact global FLOP budget (split equally: flop_budget / n_models each)
    lr_lm: float = 3e-3
    lr_bidder: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_rounds: int = 4      # Shared uniform warm-up rounds for bidder-based methods (fully billed)
    probe_init_batch: int = 24  # Initial full probe gradient batch
    probe_refresh_every_steps: int = 10  # Trigger EMA probe refresh by optimizer steps (bounded FLOPs!)
    probe_batch_size: int = 12     # Large enough for low variance on both disjoint & 70/30 overlap
    probe_ema_beta: float = 0.40   # Smooth EMA tracking of moving G_val
    eps_start: float = 0.10
    eps_end: float = 0.03
    reserve_floor: float = 0.0  # Scale-invariant floor: only require positive predicted utility
    pacing_lr: float = 0.12     # Smooth dual pacing (balances responsiveness & stability)
    replay_capacity: int = 128  # Compact recency-weighted window to avoid stale labels
    replay_batch: int = 32
    eval_points: int = 8


class ReplayBuffer:
    """Compact sliding ring buffer with exponential recency sampling for non-stationary targets."""

    def __init__(self, capacity: int, seq_len: int):
        self.capacity = capacity
        self.x = torch.zeros((capacity, seq_len), dtype=torch.long)
        self.v = torch.zeros((capacity,), dtype=torch.float32)
        self.age = np.zeros((capacity,), dtype=np.int64)
        self.tick = 0
        self.size = 0
        self.ptr = 0

    def add(self, x_batch: torch.Tensor, v_batch: torch.Tensor) -> None:
        n = x_batch.shape[0]
        if n == 0:
            return
        self.tick += 1
        for i in range(n):
            self.x[self.ptr] = x_batch[i]
            self.v[self.ptr] = v_batch[i]
            self.age[self.ptr] = self.tick
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        decay: float = 0.70,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k = min(batch_size, self.size)
        ages = self.tick - self.age[: self.size]  # 0 = newest batch, 1 = prev batch, ...
        weights = np.power(decay, ages.astype(np.float64))
        probs = weights / weights.sum()
        idx = rng.choice(self.size, size=k, replace=True, p=probs)
        idx_t = torch.from_numpy(idx)
        return self.x[idx_t], self.v[idx_t]


@torch.no_grad()
def evaluate_models(
    models: List[SmallGPT],
    eval_tokens: torch.Tensor,
    batch_size: int = 64,
) -> List[float]:
    """Evaluate per-model mean cross-entropy loss on eval_tokens (n_models, N, T+1)."""
    losses = []
    for i, m in enumerate(models):
        m.eval()
        seqs = eval_tokens[i]
        total_loss = 0.0
        n_total = seqs.shape[0]
        for start in range(0, n_total, batch_size):
            batch = seqs[start : start + batch_size]
            _, loss_per_seq, _ = m(batch, return_hidden=False)
            total_loss += float(loss_per_seq.sum().item())
        losses.append(total_loss / float(n_total))
        m.train()
    return losses


@torch.no_grad()
def run_offpolicy_audit(
    models: List[SmallGPT],
    val_grads: List[LowRankValGrad],
    audit_tokens: torch.Tensor,
    unigram_nll: torch.Tensor,
    alphas: np.ndarray,
    reserve_val: float,
) -> Dict[str, float]:
    """
    Diagnostic audit on held-out audit_tokens (NEVER billed, NEVER updates weights).
    Measures bidder R^2, Spearman rank correlation overall, and won-vs-lost calibration gap.
    """
    n_models = len(models)
    x_in = audit_tokens[:, :-1]
    y_tgt = audit_tokens[:, 1:]

    preds = []
    trues = []
    for i, m in enumerate(models):
        m.eval()
        p = m.score_bids(x_in, unigram_nll).cpu().numpy()
        logits, _, h = m(audit_tokens, return_hidden=True)
        v = val_grads[i].compute_alignment(logits, y_tgt, h, update_scale=False).cpu().numpy()
        preds.append(p)
        trues.append(v)
        m.train()

    preds_arr = np.stack(preds, axis=0)
    trues_arr = np.stack(trues, axis=0)

    paced = alphas[:, None] * np.maximum(0.0, preds_arr)
    eligible = preds_arr >= reserve_val
    paced_masked = np.where(eligible, paced, -1.0)
    winners = np.argmax(paced_masked, axis=0)
    max_bids = np.max(paced_masked, axis=0)
    winners = np.where(max_bids >= 0.0, winners, -1)

    r2_list, rho_all, rho_won, rho_lost, mae_won, mae_lost = [], [], [], [], [], []
    for i in range(n_models):
        p_i = preds_arr[i]
        t_i = trues_arr[i]
        var_t = float(np.var(t_i))
        mse = float(np.mean((p_i - t_i) ** 2))
        r2_list.append(1.0 - mse / (var_t + 1e-8))
        r_val = spearmanr(p_i, t_i).correlation
        if not np.isnan(r_val):
            rho_all.append(float(r_val))

        won_mask = winners == i
        lost_mask = ~won_mask
        if won_mask.sum() >= 5:
            rw = spearmanr(p_i[won_mask], t_i[won_mask]).correlation
            if not np.isnan(rw):
                rho_won.append(float(rw))
            mae_won.append(float(np.mean(np.abs(p_i[won_mask] - t_i[won_mask]))))
        if lost_mask.sum() >= 5:
            rl = spearmanr(p_i[lost_mask], t_i[lost_mask]).correlation
            if not np.isnan(rl):
                rho_lost.append(float(rl))
            mae_lost.append(float(np.mean(np.abs(p_i[lost_mask] - t_i[lost_mask]))))

    return {
        "r2": float(np.mean(r2_list)) if r2_list else 0.0,
        "spearman_all": float(np.mean(rho_all)) if rho_all else 0.0,
        "spearman_won": float(np.mean(rho_won)) if rho_won else 0.0,
        "spearman_lost": float(np.mean(rho_lost)) if rho_lost else 0.0,
        "mae_won": float(np.mean(mae_won)) if mae_won else 0.0,
        "mae_lost": float(np.mean(mae_lost)) if mae_lost else 0.0,
    }


def _aggregate_meters(meters: List[FlopMeter]) -> Dict[str, float]:
    keys = list(meters[0].counts.keys())
    out = {k: sum(m.counts[k] for m in meters) for k in keys}
    tot = sum(out.values())
    ovh = tot - out["train_fwd_bwd"]
    out["total"] = tot
    out["overhead"] = ovh
    out["overhead_frac"] = (ovh / tot) if tot > 0 else 0.0
    return out


def run_single_experiment(
    bundle: Dict[str, Any],
    probe_tokens: torch.Tensor,
    test_tokens: torch.Tensor,
    target_weights: np.ndarray,
    model_cfg: ModelConfig,
    run_cfg: RunConfig,
) -> Dict[str, Any]:
    """
    Execute one full equal-FLOP training run for `run_cfg.method`.
    Each model i has exact individual budget flop_budget / n_models.
    """
    t0 = time.time()
    torch.manual_seed(run_cfg.seed)
    np.random.seed(run_cfg.seed)
    rng = np.random.default_rng(run_cfg.seed + 10007)

    n_models = run_cfg.n_models
    per_model_budget = run_cfg.flop_budget / float(n_models)
    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"]
    audit_tokens = bundle["audit_tokens"]
    unigram_nll = bundle["unigram_nll"]
    n_train = train_tokens.shape[0]

    stream_perm = rng.permutation(n_train)
    stream_ptr = 0

    def pull_stream(k: int) -> Tuple[torch.Tensor, np.ndarray]:
        nonlocal stream_ptr, stream_perm
        if stream_ptr + k > n_train:
            stream_perm = rng.permutation(n_train)
            stream_ptr = 0
        idx = stream_perm[stream_ptr : stream_ptr + k]
        stream_ptr += k
        idx_t = torch.from_numpy(idx)
        return train_tokens[idx_t], train_domains[idx_t].numpy()

    models: List[SmallGPT] = []
    lm_opts: List[torch.optim.Optimizer] = []
    bid_opts: List[torch.optim.Optimizer] = []
    val_grads: List[LowRankValGrad] = []
    replays: List[ReplayBuffer] = []
    meters: List[FlopMeter] = []
    queues_seq: List[List[torch.Tensor]] = [[] for _ in range(n_models)]
    queues_dom: List[List[int]] = [[] for _ in range(n_models)]

    for i in range(n_models):
        torch.manual_seed(run_cfg.seed * 100 + i)
        m = SmallGPT(model_cfg)
        models.append(m)
        lm_opts.append(
            torch.optim.AdamW(m.lm_parameters(), lr=run_cfg.lr_lm, weight_decay=run_cfg.weight_decay)
        )
        bid_opts.append(
            torch.optim.AdamW(m.bidder_parameters(), lr=run_cfg.lr_bidder, weight_decay=1e-4)
        )
        val_grads.append(LowRankValGrad(rank=model_cfg.svd_rank))
        replays.append(ReplayBuffer(run_cfg.replay_capacity, model_cfg.seq_len))
        meters.append(FlopMeter(cfg=model_cfg, budget=per_model_budget))

    alphas = np.ones(n_models, dtype=np.float64)
    thresholds = np.full(n_models, 0.35, dtype=np.float64)
    r_market = 0.35
    alpha_hist: List[List[float]] = []

    steps_per_model = np.zeros(n_models, dtype=np.int64)
    last_refresh_step = np.zeros(n_models, dtype=np.int64)
    total_trained = np.zeros(n_models, dtype=np.int64)
    domain_counts = np.zeros((n_models, 5), dtype=np.int64)
    total_junk_seen = 0
    total_junk_accepted = 0

    uses_bidder = run_cfg.method in ("auction", "indep_cheap")
    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    train_flop_batch = run_cfg.batch_size * train_flop_1

    def active_mask() -> np.ndarray:
        return np.array([m.remaining() >= train_flop_batch for m in meters], dtype=bool)

    def total_flops_now() -> float:
        return sum(m.total for m in meters)

    def refresh_probes(mask: np.ndarray, initial: bool = False) -> None:
        P = probe_tokens.shape[1]
        k_p = min(run_cfg.probe_init_batch if initial else run_cfg.probe_batch_size, P)
        beta = 1.0 if initial else run_cfg.probe_ema_beta
        for i in range(n_models):
            if not mask[i]:
                continue
            idx = rng.choice(P, size=k_p, replace=False)
            p_batch = probe_tokens[i, torch.from_numpy(idx)]
            val_grads[i].refresh(models[i], p_batch, ema_beta=beta)
            meters[i].add_probe_refresh(k_p)

    eval_thresholds = np.linspace(0.0, run_cfg.flop_budget, run_cfg.eval_points + 1).tolist()
    next_eval_idx = 0
    curve: List[Dict[str, Any]] = []

    def maybe_log_eval(force: bool = False) -> None:
        nonlocal next_eval_idx
        cur_f = total_flops_now()
        while next_eval_idx < len(eval_thresholds) and (
            force or cur_f >= eval_thresholds[next_eval_idx]
        ):
            agg = _aggregate_meters(meters)
            t_losses = evaluate_models(models, test_tokens)
            p_losses = evaluate_models(models, probe_tokens)
            entry: Dict[str, Any] = {
                "flops": agg["total"],
                "train_flops": agg["train_fwd_bwd"],
                "overhead_frac": agg["overhead_frac"],
                "test_mean": float(np.mean(t_losses)),
                "test_max": float(np.max(t_losses)),
                "test_per_model": t_losses,
                "probe_mean": float(np.mean(p_losses)),
                "gen_gap": float(np.mean(t_losses) - np.mean(p_losses)),
            }
            # Run off-policy audit only at midpoint and final to keep CPU wall-time fast
            if uses_bidder and val_grads[0].U_r is not None and next_eval_idx in (
                run_cfg.eval_points // 2,
                run_cfg.eval_points,
            ):
                eff_res = r_market if run_cfg.method == "auction" else float(np.mean(thresholds))
                entry["audit"] = run_offpolicy_audit(
                    models, val_grads, audit_tokens, unigram_nll, alphas, eff_res
                )
            curve.append(entry)
            next_eval_idx += 1
            if force:
                break

    maybe_log_eval(force=True)

    if uses_bidder:
        refresh_probes(active_mask(), initial=True)

    round_idx = 0
    max_rounds = int(run_cfg.flop_budget / (train_flop_batch * 0.25)) + 500  # Safety guard

    while np.any(active_mask()) and round_idx < max_rounds:
        round_idx += 1
        act = active_mask()
        act_ids = np.where(act)[0]
        frac_done = min(1.0, total_flops_now() / run_cfg.flop_budget)
        eps = run_cfg.eps_start + (run_cfg.eps_end - run_cfg.eps_start) * frac_done

        if uses_bidder:
            need_refresh = act & (
                (steps_per_model - last_refresh_step) >= run_cfg.probe_refresh_every_steps
            )
            if np.any(need_refresh):
                refresh_probes(need_refresh)
                last_refresh_step[need_refresh] = steps_per_model[need_refresh]
                act = active_mask()
                act_ids = np.where(act)[0]
                if len(act_ids) == 0:
                    break

        # ------------------------------------------------------------------
        # Step A: Allocate from exclusive stream into per-model queues
        # ------------------------------------------------------------------
        won_this_round = np.zeros(n_models, dtype=np.float64)
        round_cost = np.zeros(n_models, dtype=np.float64)

        if run_cfg.method == "uniform" or (uses_bidder and round_idx <= run_cfg.warmup_rounds):
            # Uniform exclusive assignment among active models (also used for brief bidder warm-up)
            k_pull = len(act_ids) * run_cfg.batch_size
            cand_seqs, cand_doms = pull_stream(k_pull)
            total_junk_seen += int((cand_doms == 4).sum())
            owners = rng.choice(act_ids, size=k_pull)
            for idx_m, owner in enumerate(owners):
                queues_seq[owner].append(cand_seqs[idx_m])
                queues_dom[owner].append(int(cand_doms[idx_m]))
                won_this_round[owner] += 1.0
                if cand_doms[idx_m] == 4:
                    total_junk_accepted += 1

        elif run_cfg.method == "oracle":
            cand_seqs, cand_doms = pull_stream(run_cfg.pool_size)
            total_junk_seen += int((cand_doms == 4).sum())
            # Restrict routing to active models
            masked_w = target_weights * act[:, None]
            col_sums = masked_w.sum(axis=0, keepdims=True)
            for idx_m, d in enumerate(cand_doms):
                if d == 4 or col_sums[0, d] <= 0.0:
                    continue
                p_d = masked_w[:, d] / col_sums[0, d]
                owner = int(rng.choice(n_models, p=p_d))
                queues_seq[owner].append(cand_seqs[idx_m])
                queues_dom[owner].append(int(d))
                won_this_round[owner] += 1.0

        elif run_cfg.method == "loss_filter":
            cand_per_model = 2 * run_cfg.batch_size
            cand_seqs, cand_doms = pull_stream(len(act_ids) * cand_per_model)
            total_junk_seen += int((cand_doms == 4).sum())
            for k_idx, i in enumerate(act_ids):
                s0 = k_idx * cand_per_model
                s1 = s0 + cand_per_model
                sub_seqs = cand_seqs[s0:s1]
                sub_doms = cand_doms[s0:s1]
                with torch.no_grad():
                    models[i].eval()
                    _, losses_i, _ = models[i](sub_seqs, return_hidden=False)
                    models[i].train()
                meters[i].add_filter_fwd(cand_per_model)
                top_idx = torch.topk(losses_i, k=run_cfg.batch_size).indices.numpy()
                for j in top_idx:
                    queues_seq[i].append(sub_seqs[j])
                    queues_dom[i].append(int(sub_doms[j]))
                    won_this_round[i] += 1.0
                    if sub_doms[j] == 4:
                        total_junk_accepted += 1

        elif run_cfg.method == "indep_cheap":
            cand_seqs, cand_doms = pull_stream(run_cfg.pool_size)
            total_junk_seen += int((cand_doms == 4).sum())
            x_in = cand_seqs[:, :-1]

            v_hat = np.full((n_models, run_cfg.pool_size), -1e9, dtype=np.float64)
            with torch.no_grad():
                for i in act_ids:
                    v_hat[i] = models[i].score_bids(x_in, unigram_nll).cpu().numpy()
                    meters[i].add_bidder_fwd(run_cfg.pool_size)

            for idx_m in range(run_cfg.pool_size):
                if rng.random() < eps:
                    owner = int(rng.choice(act_ids))
                    queues_seq[owner].append(cand_seqs[idx_m])
                    queues_dom[owner].append(int(cand_doms[idx_m]))
                    won_this_round[owner] += 1.0
                    if cand_doms[idx_m] == 4:
                        total_junk_accepted += 1
                    continue

                acceptors = [
                    i for i in act_ids if v_hat[i, idx_m] >= max(run_cfg.reserve_floor, thresholds[i])
                ]
                if not acceptors:
                    continue
                # Random tie-breaking on exclusive conflict (no auction/price comparison)
                owner = int(rng.choice(acceptors))
                queues_seq[owner].append(cand_seqs[idx_m])
                queues_dom[owner].append(int(cand_doms[idx_m]))
                won_this_round[owner] += 1.0
                if cand_doms[idx_m] == 4:
                    total_junk_accepted += 1

            # Local threshold pacing toward target batch_size for active models
            for i in act_ids:
                err = (won_this_round[i] - float(run_cfg.batch_size)) / float(run_cfg.batch_size)
                thresholds[i] = float(np.clip(thresholds[i] + 0.08 * err, run_cfg.reserve_floor, 3.0))

        elif run_cfg.method == "auction":
            cand_seqs, cand_doms = pull_stream(run_cfg.pool_size)
            total_junk_seen += int((cand_doms == 4).sum())
            x_in = cand_seqs[:, :-1]

            v_hat = np.full((n_models, run_cfg.pool_size), -1e9, dtype=np.float64)
            with torch.no_grad():
                for i in act_ids:
                    v_hat[i] = models[i].score_bids(x_in, unigram_nll).cpu().numpy()
                    meters[i].add_bidder_fwd(run_cfg.pool_size)

            for idx_m in range(run_cfg.pool_size):
                if rng.random() < eps:
                    owner = int(rng.choice(act_ids))
                    queues_seq[owner].append(cand_seqs[idx_m])
                    queues_dom[owner].append(int(cand_doms[idx_m]))
                    won_this_round[owner] += 1.0
                    if cand_doms[idx_m] == 4:
                        total_junk_accepted += 1
                    continue

                # Scale-invariant quality floor (v_hat > 0) + Walrasian market-clearing reserve
                eligible = act & (v_hat[:, idx_m] > run_cfg.reserve_floor)
                if not np.any(eligible):
                    continue
                bids = np.where(eligible, alphas * v_hat[:, idx_m], -1.0)
                order = np.argsort(bids)[::-1]
                winner = int(order[0])
                if bids[winner] < r_market:
                    continue
                second_bid = float(max(r_market, bids[order[1]])) if len(order) > 1 else r_market

                queues_seq[winner].append(cand_seqs[idx_m])
                queues_dom[winner].append(int(cand_doms[idx_m]))
                won_this_round[winner] += 1.0
                if cand_doms[idx_m] == 4:
                    total_junk_accepted += 1
                # Economic cost = base compute unit (1.0) + Vickrey clearing payment (second_bid)
                round_cost[winner] += 1.0 + second_bid

            # Update Walrasian market-clearing reserve price from aggregate demand vs capacity
            target_total = float(len(act_ids) * run_cfg.batch_size)
            demand_err = (float(won_this_round[act_ids].sum()) - target_total) / max(1.0, target_total)
            r_market = float(np.clip(r_market + 0.10 * demand_err, run_cfg.reserve_floor, 3.0))

            # Smooth multiplicative dual budget pacing anchored to remaining individual FLOP budgets
            if len(act_ids) > 1:
                rem_frac = np.array([meters[i].remaining() / per_model_budget for i in act_ids])
                mean_rem = float(np.mean(rem_frac))
                mean_cost = max(float(run_cfg.batch_size), float(np.mean(round_cost[act_ids])))
                for idx_a, i in enumerate(act_ids):
                    cost_err = (mean_cost - round_cost[i]) / (mean_cost + 1e-8)
                    budget_err = (rem_frac[idx_a] - mean_rem) / (mean_rem + 1e-6)
                    alphas[i] = float(
                        np.clip(
                            alphas[i] * np.exp(run_cfg.pacing_lr * (0.5 * cost_err + 0.5 * budget_err)),
                            0.4,
                            2.5,
                        )
                    )
                gm = float(np.exp(np.mean(np.log(alphas[act_ids]))))
                alphas[act_ids] = alphas[act_ids] / gm
                alpha_hist.append(alphas.tolist())

        else:
            raise ValueError(f"Unknown method: {run_cfg.method}")

        # ------------------------------------------------------------------
        # Step B: Pop fixed-size batches (B=16) from each model's queue & train
        # ------------------------------------------------------------------
        for i in range(n_models):
            while len(queues_seq[i]) >= run_cfg.batch_size and meters[i].remaining() >= train_flop_batch:
                batch_seqs = queues_seq[i][: run_cfg.batch_size]
                batch_doms = queues_dom[i][: run_cfg.batch_size]
                queues_seq[i] = queues_seq[i][run_cfg.batch_size :]
                queues_dom[i] = queues_dom[i][run_cfg.batch_size :]

                batch = torch.stack(batch_seqs, dim=0)
                B_i = batch.shape[0]
                steps_per_model[i] += 1
                total_trained[i] += B_i
                for d in batch_doms:
                    domain_counts[i, d] += 1

                lm_opts[i].zero_grad(set_to_none=True)
                logits, loss_per_seq, hidden = models[i](batch, return_hidden=uses_bidder)
                loss_per_seq.mean().backward()
                torch.nn.utils.clip_grad_norm_(models[i].lm_parameters(), run_cfg.grad_clip)
                lm_opts[i].step()
                meters[i].add_train(B_i)

                if uses_bidder and hidden is not None:
                    v_true = val_grads[i].compute_alignment(logits, batch[:, 1:], hidden, update_scale=True)
                    meters[i].add_credit_assign(B_i)
                    replays[i].add(batch[:, :-1].detach(), v_true.detach())

                    if replays[i].size >= 16:
                        rx, rv = replays[i].sample(run_cfg.replay_batch, rng)
                        bid_opts[i].zero_grad(set_to_none=True)
                        pred = models[i].score_bids(rx, unigram_nll)
                        F.smooth_l1_loss(pred, rv).backward()
                        torch.nn.utils.clip_grad_norm_(models[i].bidder_parameters(), 1.0)
                        bid_opts[i].step()
                        meters[i].add_bidder_train(rx.shape[0])

        maybe_log_eval(force=False)

    # Final evaluation
    agg_flops = _aggregate_meters(meters)
    final_test = evaluate_models(models, test_tokens)
    final_probe = evaluate_models(models, probe_tokens)
    eff_res_final = r_market if run_cfg.method == "auction" else float(np.mean(thresholds))
    final_audit = (
        run_offpolicy_audit(models, val_grads, audit_tokens, unigram_nll, alphas, eff_res_final)
        if uses_bidder
        else None
    )

    purity_per_model = []
    weighted_match = []
    for i in range(n_models):
        tot_i = max(1, int(total_trained[i]))
        target_mask = target_weights[i] > 0.0
        matched = sum(int(domain_counts[i, d]) for d in range(4) if target_mask[d])
        purity_per_model.append(matched / float(tot_i))
        score = sum(float(target_weights[i, d]) * int(domain_counts[i, d]) for d in range(4))
        weighted_match.append(score / float(tot_i))

    junk_accept_rate = float(total_junk_accepted) / float(max(1, total_junk_seen))
    alpha_vol = (
        float(np.mean(np.std(np.log(np.asarray(alpha_hist)), axis=0)))
        if len(alpha_hist) >= 2
        else 0.0
    )

    # Ensure curve has final endpoint at exact completion
    if not curve or abs(curve[-1]["flops"] - agg_flops["total"]) > 1e6:
        curve.append(
            {
                "flops": agg_flops["total"],
                "train_flops": agg_flops["train_fwd_bwd"],
                "overhead_frac": agg_flops["overhead_frac"],
                "test_mean": float(np.mean(final_test)),
                "test_max": float(np.max(final_test)),
                "test_per_model": final_test,
                "probe_mean": float(np.mean(final_probe)),
                "gen_gap": float(np.mean(final_test) - np.mean(final_probe)),
            }
        )

    return {
        "method": run_cfg.method,
        "regime": run_cfg.regime,
        "seed": run_cfg.seed,
        "rounds": round_idx,
        "wall_sec": time.time() - t0,
        "flops": agg_flops,
        "steps_per_model": steps_per_model.tolist(),
        "final_test_mean": float(np.mean(final_test)),
        "final_test_max": float(np.max(final_test)),
        "final_test_per_model": final_test,
        "final_probe_mean": float(np.mean(final_probe)),
        "final_gen_gap": float(np.mean(final_test) - np.mean(final_probe)),
        "assigned_per_model": total_trained.tolist(),
        "domain_counts": domain_counts.tolist(),
        "purity_mean": float(np.mean(purity_per_model)),
        "purity_per_model": purity_per_model,
        "weighted_match_mean": float(np.mean(weighted_match)),
        "junk_accept_rate": junk_accept_rate,
        "alpha_log_std": alpha_vol,
        "final_audit": final_audit,
        "curve": curve,
    }
