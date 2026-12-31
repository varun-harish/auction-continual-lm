"""
Generalized N-domain Continual-Learning baseline primitives for Track A.
Copied cleanly from Exp 6's cl_baselines.py (without modifying exp6-cl-baselines)
and generalized from hardcoded 5 domains to arbitrary N domains + junk.
"""

import copy
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from core.flops import ModelConfig
from core.modular_brain import ModularBrainGPT


def ewc_penalty_flops(n_params: int, n_anchors: int) -> float:
    return float(max(0, n_anchors) * 6 * n_params)


def lwf_kl_flops_per_seq(cfg: ModelConfig) -> float:
    return float(14 * cfg.seq_len * cfg.vocab_size)


class ReservoirBufferN:
    """Algorithm R reservoir sampling over raw sequences (uint16-equivalent accounting)."""

    def __init__(self, capacity: int, seq_len_plus_1: int, n_dom_slots: int = 13):
        self.capacity = int(capacity)
        self.seq_len_plus_1 = int(seq_len_plus_1)
        self.n_dom_slots = int(n_dom_slots)
        self.seqs = torch.empty((self.capacity, self.seq_len_plus_1), dtype=torch.int32)
        self.doms = np.full(self.capacity, -1, dtype=np.int64)
        self.size = 0
        self.total_seen = 0

    def add_batch(self, batch: torch.Tensor, batch_doms: np.ndarray, rng: np.random.Generator) -> None:
        batch_cpu = batch.detach().cpu().to(torch.int32)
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
        return self.seqs[torch.from_numpy(idx)].long(), self.doms[idx]


def _estimate_diagonal_fisher(
    model: ModularBrainGPT,
    seqs: torch.Tensor,
    params: List[torch.nn.Parameter],
    fisher_mode: str = "true",
) -> Tuple[List[torch.Tensor], Dict[str, float]]:
    was_training = model.training
    model.eval()
    fisher = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    N = int(seqs.shape[0])
    for i in range(N):
        seq = seqs[i : i + 1]
        x, y_obs = seq[:, :-1], seq[:, 1:]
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
        else:
            y_tgt = y_obs
        F.cross_entropy(logits.reshape(-1, logits.size(-1)), y_tgt.reshape(-1)).backward()
        for f_acc, p in zip(fisher, params):
            if p.grad is not None:
                f_acc.add_(p.grad.detach() ** 2)
    inv_n = 1.0 / float(max(1, N))
    for f_acc in fisher:
        f_acc.mul_(inv_n)
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()
    return fisher, {"n_seqs": N}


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
    x, y = seqs[:, :-1], seqs[:, 1:]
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
    return F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1).mean() * (T * T)
