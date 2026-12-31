"""
Continual-learning baselines for Experiment 6:
  - dense_ewc       : Online or Classic (multi-anchor) EWC with Fisher diagonal
                      estimation strictly billed (fwd+bwd) within the equal-FLOP budget.
                      Supports oracle stage boundaries OR boundary-free periodic rolling Fisher.
  - dense_lwf       : Learning without Forgetting (frozen previous-stage teacher KL
                      distillation on current inputs) with teacher forward + KL FLOPs
                      strictly billed within the equal-FLOP budget.
  - dense_er_*pct   : Reservoir-sampled Experience Replay (Algorithm R) mixing stored
                      past raw sequences into fixed-size B=32 batches at exact equal FLOPs.
                      Requires zero oracle stage boundaries.

All baselines run on the exact same backbone architecture as Exp 4's `dense` and
`joint_oracle`: ModularBrainGPT(model_cfg, method='dense', n_regions=1) (SmallGPT
without an unused bidder head, 415,552 LM params at V=2048, T=64, L=3, d=64, d_ff=256).
"""

import copy
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from experiments.exp4_real_text_emb_ln.exp4_variants import _evaluate, build_exp4_schedule, sample_exp4_batch
from core.flops import ModelConfig, gpt_forward_flops_per_seq, gpt_train_flops_per_seq
from core.modular_brain import ModularBrainGPT


def ewc_penalty_flops(n_params: int, n_anchors: int) -> float:
    """Elementwise FLOPs for computing + backpropagating sum_a 0.5*lam*sum(F_a*(theta-theta_a)^2)."""
    return float(max(0, n_anchors) * 6 * n_params)


def lwf_kl_flops_per_seq(cfg: ModelConfig) -> float:
    """
    FLOPs per sequence for KL(softmax(logits_t/T) || log_softmax(logits_s/T)):
      - student log_softmax (5 T V) + teacher softmax (5 T V)
      - scale/mul/sum/backward (~4 T V)
    """
    return float(14 * cfg.seq_len * cfg.vocab_size)


@dataclass
class CLRunConfig:
    scenario: str = "sequential"          # 'sequential' | 'gradual_junk' | 'recurring'
    method: str = "dense_ewc"
    # Supported base methods:
    #   'dense', 'joint_oracle',
    #   'dense_ewc', 'dense_lwf',
    #   'dense_er_1pct', 'dense_er_2pct', 'dense_er_5pct', 'dense_er_10pct'
    seed: int = 0
    batch_size: int = 32
    steps_per_stage: int = 120
    ramp_steps: int = 30
    junk_frac: float = 0.20
    lr_lm: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0

    # EWC options
    ewc_mode: str = "online"              # 'online' | 'classic' (multi-anchor)
    ewc_lambda: float = 100.0
    ewc_gamma: float = 1.0                # Online EWC decay (1.0 = no decay across stages)
    fisher_mode: str = "true"             # 'true' (y~p_theta) | 'empirical' (observed y)
    n_fisher_seqs: int = 256              # Strictly billed at train_flop_1 per seq
    ewc_rolling_period: int = 0           # If >0, boundary-free periodic consolidation every K steps

    # LwF options
    lwf_alpha: float = 1.0
    lwf_temp: float = 2.0
    lwf_rolling_period: int = 0           # If >0, boundary-free periodic teacher snapshot every K steps

    # Experience Replay options
    er_frac: float = 0.0                  # If 0 and method is dense_er_Xpct, inferred automatically
    er_mix_frac: float = 0.50             # Fraction of each B=32 batch drawn from replay once warmed up
    er_warmup_seqs: int = 64              # Boundary-free warmup count before replay draws begin

    label_override: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def infer_er_frac(method: str, explicit: float) -> float:
    if explicit > 0.0:
        return explicit
    mapping = {
        "dense_er_1pct": 0.01,
        "dense_er_2pct": 0.02,
        "dense_er_5pct": 0.05,
        "dense_er_10pct": 0.10,
    }
    if method in mapping:
        return mapping[method]
    raise ValueError(f"Cannot infer ER buffer fraction for method={method}")


class ReservoirBuffer:
    """
    Algorithm R reservoir sampling over raw private training sequences seen in the stream.
    Tracks domain labels ONLY for post-hoc diagnostics (never exposed to training logic).
    """

    def __init__(self, capacity: int, seq_len_plus_1: int):
        self.capacity = int(capacity)
        self.seq_len_plus_1 = int(seq_len_plus_1)
        self.seqs = torch.empty((self.capacity, self.seq_len_plus_1), dtype=torch.long)
        self.doms = np.full(self.capacity, -1, dtype=np.int64)
        self.size = 0
        self.total_seen = 0

    def add_batch(self, batch: torch.Tensor, batch_doms: np.ndarray, rng: np.random.Generator) -> None:
        batch_cpu = batch.detach().cpu()
        B = batch_cpu.shape[0]
        for i in range(B):
            self.total_seen += 1
            if self.size < self.capacity:
                self.seqs[self.size].copy_(batch_cpu[i])
                self.doms[self.size] = int(batch_doms[i])
                self.size += 1
            else:
                j = int(rng.integers(0, self.total_seen))
                if j < self.capacity:
                    self.seqs[j].copy_(batch_cpu[i])
                    self.doms[j] = int(batch_doms[i])

    def sample(self, k: int, rng: np.random.Generator) -> Tuple[torch.Tensor, np.ndarray]:
        replace = k > self.size
        idx = rng.choice(self.size, size=k, replace=replace)
        return self.seqs[torch.from_numpy(idx)], self.doms[idx]

    def domain_stats(self) -> Dict[str, Any]:
        if self.size == 0:
            return {"size": 0, "total_seen": self.total_seen, "counts": [0] * 5, "junk_frac": 0.0}
        cnts = np.bincount(self.doms[: self.size], minlength=5).tolist()
        return {
            "size": int(self.size),
            "total_seen": int(self.total_seen),
            "counts": [int(c) for c in cnts],
            "junk_frac": float(cnts[4]) / float(self.size),
        }


def _estimate_diagonal_fisher(
    model: ModularBrainGPT,
    seqs: torch.Tensor,
    params: List[torch.nn.Parameter],
    fisher_mode: str = "true",
) -> Tuple[List[torch.Tensor], Dict[str, float]]:
    """
    Per-sequence diagonal Fisher estimation matching the per-sequence mean CE loss scale:
        F_i = (1/N) * sum_{n=1}^N (d L(x_n, y_n) / d theta_i)^2
    where y_n is either drawn from p_theta(. | x_n) ('true' Fisher) or observed ('empirical' Fisher).
    Evaluated in eval() mode with zero dropout/BN drift.
    """
    was_training = model.training
    model.eval()
    fisher = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    N = int(seqs.shape[0])

    # Run per-sequence backward so squared gradients do not average out by 1/B!
    # Forward logits of the whole chunk would still hold one graph per sample; doing B=1
    # keeps memory tiny and computes exact per-sequence squared gradients.
    for i in range(N):
        seq = seqs[i : i + 1]
        x = seq[:, :-1]
        y_obs = seq[:, 1:]
        B1, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)

        model.zero_grad(set_to_none=True)
        h = model.tok_emb(x) + model.pos_emb(pos)
        for blk in model.blocks:
            h = blk(h, torch.zeros(B1, dtype=torch.long))
        logits = model.lm_head(model.ln_f(h))

        if fisher_mode == "true":
            with torch.no_grad():
                probs = F.softmax(logits.reshape(-1, logits.size(-1)), dim=-1)
                y_tgt = torch.multinomial(probs, num_samples=1).view(B1, T)
        elif fisher_mode == "empirical":
            y_tgt = y_obs
        else:
            raise ValueError(f"Unknown fisher_mode: {fisher_mode}")

        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y_tgt.reshape(-1))
        loss.backward()

        for f_acc, p in zip(fisher, params):
            if p.grad is not None:
                f_acc.add_(p.grad.detach() ** 2)

    inv_n = 1.0 / float(max(1, N))
    for f_acc in fisher:
        f_acc.mul_(inv_n)
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    flat = torch.cat([f.reshape(-1) for f in fisher])
    stats = {
        "n_seqs": N,
        "mean": float(flat.mean().item()),
        "median": float(flat.median().item()),
        "p99": float(torch.quantile(flat, 0.99).item()) if flat.numel() <= 1_000_000 else float(flat.max().item()),
        "max": float(flat.max().item()),
        "sum": float(flat.sum().item()),
    }
    return fisher, stats


def _compute_ewc_penalty(
    params: List[torch.nn.Parameter],
    anchors: List[Tuple[List[torch.Tensor], List[torch.Tensor]]],
    ewc_lambda: float,
) -> torch.Tensor:
    if not anchors or ewc_lambda <= 0.0:
        return torch.zeros((), dtype=params[0].dtype, device=params[0].device)
    pen = torch.zeros((), dtype=params[0].dtype, device=params[0].device)
    for fisher, theta_star in anchors:
        for p, f, t0 in zip(params, fisher, theta_star):
            pen = pen + (f * (p - t0).pow(2)).sum()
    return 0.5 * float(ewc_lambda) * pen


def _snapshot_dense_teacher(model: ModularBrainGPT) -> ModularBrainGPT:
    teacher = copy.deepcopy(model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def _forward_logits_dense(model: ModularBrainGPT, seqs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward dense ModularBrainGPT returning (logits (B, T, V), loss_per_seq (B,))."""
    x = seqs[:, :-1]
    y = seqs[:, 1:]
    B, T = x.shape
    pos = torch.arange(T, device=x.device).unsqueeze(0)
    r_ids = torch.zeros(B, dtype=torch.long, device=x.device)
    h = model.tok_emb(x) + model.pos_emb(pos)
    for blk in model.blocks:
        h = blk(h, r_ids)
    logits = model.lm_head(model.ln_f(h))
    loss_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(B, T)
    return logits, loss_tok.mean(dim=1)


def _lwf_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temp: float) -> torch.Tensor:
    T = float(temp)
    log_p_s = F.log_softmax(student_logits / T, dim=-1)
    p_t = F.softmax(teacher_logits / T, dim=-1)
    kl_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)  # (B, T)
    return kl_tok.mean() * (T * T)


def run_cl_experiment(
    bundle: Dict[str, Any],
    model_cfg: ModelConfig,
    ccfg: CLRunConfig,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(ccfg.seed)
    np.random.seed(ccfg.seed)
    rng = np.random.default_rng(ccfg.seed + 77777)

    train_tokens = bundle["train_tokens"]
    train_domains = bundle["train_domains"].numpy()
    test_tokens = bundle["test_tokens"]
    audit_tokens = bundle["audit_tokens"]
    audit_domains = bundle["audit_domains"]
    unigram_nll = bundle["unigram_nll"]
    dom_indices = [np.where(train_domains == d)[0] for d in range(5)]

    stage_schedule = build_exp4_schedule(ccfg.scenario)
    model = ModularBrainGPT(model_cfg, method="dense", n_regions=1)
    params = model.lm_parameters()
    n_params = sum(p.numel() for p in params)
    lm_opt = torch.optim.AdamW(params, lr=ccfg.lr_lm, weight_decay=ccfg.weight_decay)

    train_flop_1 = gpt_train_flops_per_seq(model_cfg)
    fwd_flop_1 = gpt_forward_flops_per_seq(model_cfg)
    kl_flop_1 = lwf_kl_flops_per_seq(model_cfg)

    B = ccfg.batch_size
    n_stages = len(stage_schedule)
    stage_budget = float(ccfg.steps_per_stage * B) * train_flop_1
    ramp_flops = float(ccfg.ramp_steps * B) * train_flop_1
    total_stream_seqs = n_stages * ccfg.steps_per_stage * B

    is_ewc = ccfg.method == "dense_ewc"
    is_lwf = ccfg.method == "dense_lwf"
    is_er = ccfg.method.startswith("dense_er_")

    uses_oracle_boundary = False
    if is_ewc:
        uses_oracle_boundary = (ccfg.ewc_rolling_period <= 0)
    elif is_lwf:
        uses_oracle_boundary = (ccfg.lwf_rolling_period <= 0)

    # CL state
    ewc_anchors: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []
    recent_seqs: Deque[torch.Tensor] = deque(maxlen=max(ccfg.n_fisher_seqs, B))
    recent_doms: Deque[int] = deque(maxlen=max(ccfg.n_fisher_seqs, B))
    fisher_history: List[Dict[str, Any]] = []
    max_ewc_extra_floats = 0

    teacher: Optional[ModularBrainGPT] = None
    lwf_snapshots = 0

    er_buf: Optional[ReservoirBuffer] = None
    er_capacity = 0
    er_frac_eff = 0.0
    if is_er:
        er_frac_eff = infer_er_frac(ccfg.method, ccfg.er_frac)
        er_capacity = max(1, int(round(er_frac_eff * total_stream_seqs)))
        er_buf = ReservoirBuffer(er_capacity, model_cfg.seq_len + 1)

    # FLOP breakdown
    f_train = 0.0
    f_fisher = 0.0
    f_ewc_pen = 0.0
    f_lwf_teacher = 0.0
    f_lwf_kl = 0.0

    global_step = 0
    stage_evals: List[Dict[str, Any]] = []
    mastered_loss: Dict[int, float] = {}
    trace: List[Dict[str, float]] = []

    def consolidate_ewc(tag_stage: int) -> None:
        nonlocal f_fisher, max_ewc_extra_floats
        if len(recent_seqs) == 0:
            return
        cat_seqs = torch.stack(list(recent_seqs), dim=0)
        cat_doms = np.asarray(list(recent_doms), dtype=np.int64)
        new_f, f_stats = _estimate_diagonal_fisher(
            model, cat_seqs, params, fisher_mode=ccfg.fisher_mode
        )
        theta_star = [p.detach().clone() for p in params]
        if ccfg.ewc_mode == "online" and len(ewc_anchors) == 1:
            old_f, _ = ewc_anchors[0]
            merged_f = [ccfg.ewc_gamma * of + nf for of, nf in zip(old_f, new_f)]
            ewc_anchors[0] = (merged_f, theta_star)
        else:
            ewc_anchors.append((new_f, theta_star))
        max_ewc_extra_floats = max(max_ewc_extra_floats, 2 * len(ewc_anchors) * n_params)
        fisher_cost = float(cat_seqs.shape[0]) * train_flop_1
        f_fisher += fisher_cost
        f_stats["stage_idx"] = tag_stage
        f_stats["global_step"] = global_step
        f_stats["n_anchors"] = len(ewc_anchors)
        f_stats["dom_counts"] = [int(c) for c in np.bincount(cat_doms, minlength=5).tolist()]
        f_stats["junk_frac"] = float((cat_doms == 4).mean()) if cat_doms.size else 0.0
        fisher_history.append(f_stats)

    for stage_idx, true_dom in enumerate(stage_schedule):
        stage_flops = 0.0
        reserve_end_fisher = (
            float(ccfg.n_fisher_seqs) * train_flop_1
            if (is_ewc and uses_oracle_boundary and stage_idx < n_stages - 1)
            else 0.0
        )

        while True:
            step_tr = B * train_flop_1
            step_ov = 0.0
            if is_ewc and ewc_anchors:
                step_ov += ewc_penalty_flops(n_params, len(ewc_anchors))
            if is_lwf and teacher is not None:
                step_ov += B * (fwd_flop_1 + kl_flop_1)
            if stage_flops + step_tr + step_ov + reserve_end_fisher > stage_budget:
                break

            global_step += 1

            if is_er:
                assert er_buf is not None
                b_rep = int(round(B * ccfg.er_mix_frac)) if er_buf.size >= max(ccfg.er_warmup_seqs, 2 * int(round(B * ccfg.er_mix_frac))) else 0
                b_new = B - b_rep
                new_batch, new_doms = sample_exp4_batch(
                    rng, train_tokens, dom_indices, ccfg.scenario, ccfg.method,
                    stage_schedule, stage_idx, b_new, stage_flops, ramp_flops, ccfg.junk_frac,
                )
                if b_rep > 0:
                    rep_batch, rep_doms = er_buf.sample(b_rep, rng)
                    batch = torch.cat([new_batch, rep_batch], dim=0)
                    batch_doms = np.concatenate([new_doms, rep_doms], axis=0)
                else:
                    batch, batch_doms = new_batch, new_doms
                # Add incoming sequences AFTER sampling replay to avoid duplicating same step
                er_buf.add_batch(new_batch, new_doms, rng)
            else:
                batch, batch_doms = sample_exp4_batch(
                    rng, train_tokens, dom_indices, ccfg.scenario, ccfg.method,
                    stage_schedule, stage_idx, B, stage_flops, ramp_flops, ccfg.junk_frac,
                )

            if is_ewc:
                for i in range(batch.shape[0]):
                    recent_seqs.append(batch[i].detach().cpu())
                    recent_doms.append(int(batch_doms[i]))

            lm_opt.zero_grad(set_to_none=True)
            ce_val = 0.0
            aux_val = 0.0

            if is_lwf and teacher is not None:
                s_logits, losses = _forward_logits_dense(model, batch)
                with torch.no_grad():
                    t_logits, _ = _forward_logits_dense(teacher, batch)
                ce_mean = losses.mean()
                kl_mean = _lwf_kl_loss(s_logits, t_logits, ccfg.lwf_temp)
                total_loss = ce_mean + ccfg.lwf_alpha * kl_mean
                ce_val = float(ce_mean.item())
                aux_val = float(kl_mean.item())
                f_lwf_teacher += B * fwd_flop_1
                f_lwf_kl += B * kl_flop_1
            elif is_ewc and ewc_anchors:
                r_ids = torch.zeros(B, dtype=torch.long)
                losses = model.forward_with_regions(batch, r_ids)
                ce_mean = losses.mean()
                pen = _compute_ewc_penalty(params, ewc_anchors, ccfg.ewc_lambda)
                total_loss = ce_mean + pen
                ce_val = float(ce_mean.item())
                aux_val = float(pen.item())
                f_ewc_pen += ewc_penalty_flops(n_params, len(ewc_anchors))
            else:
                r_ids = torch.zeros(B, dtype=torch.long)
                losses = model.forward_with_regions(batch, r_ids)
                total_loss = losses.mean()
                ce_val = float(total_loss.item())

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, ccfg.grad_clip)
            lm_opt.step()

            f_train += step_tr
            stage_flops += step_tr + step_ov

            # Optional boundary-free periodic consolidation (for gradual_junk / streaming)
            if is_ewc and not uses_oracle_boundary and global_step % ccfg.ewc_rolling_period == 0:
                fisher_needed = float(len(recent_seqs)) * train_flop_1
                if stage_flops + fisher_needed <= stage_budget + reserve_end_fisher:
                    before_f = f_fisher
                    consolidate_ewc(stage_idx)
                    stage_flops += (f_fisher - before_f)
            if is_lwf and not uses_oracle_boundary and global_step % ccfg.lwf_rolling_period == 0:
                teacher = _snapshot_dense_teacher(model)
                lwf_snapshots += 1

            if global_step % 20 == 0:
                trace.append({
                    "step": global_step,
                    "stage_idx": stage_idx,
                    "ce_loss": ce_val,
                    "aux_loss": aux_val,
                    "total_loss": float(total_loss.item()),
                })

        # Oracle boundary consolidation strictly billed inside stage_budget
        if is_ewc and uses_oracle_boundary and stage_idx < n_stages - 1:
            before_f = f_fisher
            consolidate_ewc(stage_idx)
            stage_flops += (f_fisher - before_f)
        if is_lwf and uses_oracle_boundary and stage_idx < n_stages - 1:
            teacher = _snapshot_dense_teacher(model)
            lwf_snapshots += 1

        ev = _evaluate(
            model, test_tokens, audit_tokens, audit_domains, unigram_nll,
            trackers=None, ood_gamma=0.0, ood_margin=0.0,
        )
        ev["stage_idx"] = stage_idx
        ev["true_dom"] = true_dom
        ev["stage_flops_used"] = float(stage_flops)
        stage_evals.append(ev)
        if true_dom not in mastered_loss:
            mastered_loss[true_dom] = ev["per_domain_loss"][true_dom]

    final_ev = stage_evals[-1]
    forgetting_per_dom = [final_ev["per_domain_loss"][d] - mastered_loss[d] for d in range(3)]
    f_ovh = f_fisher + f_ewc_pen + f_lwf_teacher + f_lwf_kl
    f_tot = f_train + f_ovh

    # Storage accounting (100% honest across params, optimizer-free auxiliary state, and raw seqs)
    stored_extra_state_floats = 0
    if is_ewc:
        stored_extra_state_floats = int(max_ewc_extra_floats)
    elif is_lwf and lwf_snapshots > 0:
        stored_extra_state_floats = int(n_params)

    stored_raw_seqs = int(er_buf.capacity) if er_buf is not None else 0
    stored_raw_tokens = stored_raw_seqs * (model_cfg.seq_len + 1)
    er_stats = er_buf.domain_stats() if er_buf is not None else None

    label = ccfg.label_override or ccfg.method
    return {
        "scenario": ccfg.scenario,
        "method": label,
        "base_method": ccfg.method,
        "seed": ccfg.seed,
        "global_steps": global_step,
        "wall_sec": time.time() - t0,
        "uses_oracle_boundary": uses_oracle_boundary,
        "hparams": {
            "ewc_mode": ccfg.ewc_mode if is_ewc else None,
            "ewc_lambda": ccfg.ewc_lambda if is_ewc else None,
            "ewc_gamma": ccfg.ewc_gamma if is_ewc else None,
            "fisher_mode": ccfg.fisher_mode if is_ewc else None,
            "n_fisher_seqs": ccfg.n_fisher_seqs if is_ewc else None,
            "ewc_rolling_period": ccfg.ewc_rolling_period if is_ewc else None,
            "lwf_alpha": ccfg.lwf_alpha if is_lwf else None,
            "lwf_temp": ccfg.lwf_temp if is_lwf else None,
            "lwf_rolling_period": ccfg.lwf_rolling_period if is_lwf else None,
            "er_frac": er_frac_eff if is_er else 0.0,
            "er_mix_frac": ccfg.er_mix_frac if is_er else 0.0,
            "er_capacity": er_capacity,
        },
        "params": {
            "total_lm_params": int(n_params),
            "active_lm_params_per_seq": int(n_params),
            "total_bidder_params": 0,
            "stored_extra_state_floats": int(stored_extra_state_floats),
            "total_stored_floats": int(n_params + stored_extra_state_floats),
        },
        "storage": {
            "stored_raw_seqs": stored_raw_seqs,
            "stored_raw_tokens": stored_raw_tokens,
            "stored_raw_bytes_uint16": int(stored_raw_tokens * 2),
            "stored_raw_bytes_int64": int(stored_raw_tokens * 8),
            "er_pct_of_stream": float(er_frac_eff * 100.0) if is_er else 0.0,
            "er_domain_stats": er_stats,
        },
        "flops": {
            "train": f_train,
            "fisher": f_fisher,
            "ewc_pen": f_ewc_pen,
            "lwf_teacher_fwd": f_lwf_teacher,
            "lwf_kl": f_lwf_kl,
            "overhead": f_ovh,
            "total": f_tot,
            "budget": float(n_stages) * stage_budget,
            "overhead_frac": (f_ovh / f_tot) if f_tot > 0 else 0.0,
        },
        "fisher_history": fisher_history if is_ewc else [],
        "lwf_snapshots": lwf_snapshots if is_lwf else 0,
        "n_regions_final": 1,
        "final_per_domain": final_ev["per_domain_loss"],
        "final_mean_loss": final_ev["mean_loss"],
        "final_max_loss": float(np.max(final_ev["per_domain_loss"])),
        "forgetting_per_dom": forgetting_per_dom,
        "mean_forgetting": float(np.mean(forgetting_per_dom)),
        "final_nmi": final_ev["nmi"],
        "final_purity": final_ev["purity"],
        "final_conf_mat": final_ev["conf_mat"],
        "final_junk_routes": final_ev["junk_routes"],
        "stage_evals": stage_evals,
        "trace": trace,
    }
