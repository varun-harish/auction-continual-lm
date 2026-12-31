"""
Outlier-resistant density trackers & causal OOD coherence buffer for messy continual streams.

Provides three familiarity/density estimators sharing a common API:
  1. HashedBigramTracker : Compact per-region hashed bigram density model (H=16381 buckets,
                           scales to arbitrary vocab sizes). Uses self-purifying outlier
                           rejection so unlearnable token-shuffled junk cannot poison counts
                           or variance, and tracks an EMA in-distribution baseline NLL so
                           excess surprise is comparable across domains of different entropy.
  2. FullCovMahalTracker : Shrunk full-covariance Mahalanobis tracker on 4*d embedding+bigram
                           features (supports either fixed random basis or frozen Stage-0
                           learned tok_emb), used for Experiment 2's embedding-layer ablation.
  3. OODCoherenceBuffer  : Tiny FIFO buffer of sequences flagged OOD by all existing regions.
                           Computes strictly causal leave-one-out bigram mutual information
                           I(X_{t-1}; X_t) = H_LOO(X_t) - H_LOO(X_t | X_{t-1}) strictly from
                           the buffer itself (zero labels, zero future-domain priors).
                           Distinguishes unlearnable random junk (MI <= 0) from coherent
                           novel domains (MI >> 0.5 nats) even when junk dominates a batch.
"""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from core.flops import ModelConfig


def _bigram_hash(u: np.ndarray, v: np.ndarray, n_buckets: int) -> np.ndarray:
    """Fast deterministic non-negative bigram hash avoiding power-of-2 low-bit bias."""
    return ((u.astype(np.int64) * 1000003) + (v.astype(np.int64) * 9176)) % n_buckets


def hashed_bigram_score_flops_per_seq(cfg: ModelConfig, n_regions: int) -> float:
    """~10 FLOPs per token position per region (hash, lookup, Dirichlet smooth, log)."""
    return float(n_regions * 10 * cfg.seq_len)


def hashed_bigram_update_flops_per_seq(cfg: ModelConfig) -> float:
    return float(4 * cfg.seq_len)


def fullcov_mahal_flops_per_seq(cfg: ModelConfig, n_regions: int) -> float:
    d4 = 4 * cfg.d_model
    return float(6 * cfg.seq_len * cfg.d_model + n_regions * 2 * d4 * d4)


class HashedBigramTracker:
    """
    Self-purifying per-region smoothed hashed bigram NLL density estimator.
    Permanently frozen when a new region is spawned -> zero drift on old domains.
    """

    def __init__(
        self,
        vocab_size: int,
        n_buckets: int = 16381,
        alpha: float = 2.0,
        warmup_seqs: int = 64,
        purify_until_seqs: int = 192,
    ):
        self.vocab_size = int(vocab_size)
        self.n_buckets = int(n_buckets)
        self.alpha = float(alpha)
        self.warmup_seqs = int(warmup_seqs)
        self.purify_until_seqs = int(purify_until_seqs)

        self.uni_counts = np.zeros(self.vocab_size, dtype=np.float64)
        self.prev_counts = np.zeros(self.vocab_size, dtype=np.float64)
        self.bi_counts = np.zeros(self.n_buckets, dtype=np.float64)
        self.total_tokens = 0.0
        self.n_seqs = 0

        # EMA tracking of CURRENT in-distribution NLL (avoids upward bias from cold counts)
        self.mu_ema = 2.0
        self.var_ema = 0.25
        self.clean_updates = 0
        self.frozen = False

    def _raw_nll_np(self, x_np: np.ndarray) -> np.ndarray:
        B = x_np.shape[0]
        if self.total_tokens < 64.0:
            return np.full(B, 2.0, dtype=np.float32)
        u = x_np[:, :-1]
        v = x_np[:, 1:]
        h = _bigram_hash(u, v, self.n_buckets)
        up_v = (self.uni_counts[v] + 0.5) / (self.total_tokens + 0.5 * self.vocab_size)
        p_bi = (self.bi_counts[h] + self.alpha * up_v) / (self.prev_counts[u] + self.alpha)
        return (-np.log(np.clip(p_bi, 1e-12, 1.0)).mean(axis=1)).astype(np.float32)

    @torch.no_grad()
    def nll(self, x_in: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(self._raw_nll_np(x_in.cpu().numpy()))

    @torch.no_grad()
    def distance(self, x_in: torch.Tensor) -> torch.Tensor:
        """
        Excess bigram surprise above this region's in-distribution baseline:
          excess = max(0, nll_e(x) - mu_ema)
        Returns ~0.0-0.3 in-dist, ~3.0-10.0 OOD domain, ~5.0-9.0 junk.
        """
        nll_vals = self._raw_nll_np(x_in.cpu().numpy())
        if self.n_seqs < self.warmup_seqs:
            return torch.zeros(x_in.shape[0], dtype=torch.float32)
        return torch.from_numpy(nll_vals - float(self.mu_ema)).float()

    def _add_counts(self, x_np: np.ndarray) -> None:
        if x_np.shape[0] == 0:
            return
        u = x_np[:, :-1].ravel()
        v = x_np[:, 1:].ravel()
        h = _bigram_hash(u, v, self.n_buckets)
        np.add.at(self.uni_counts, x_np.ravel(), 1.0)
        np.add.at(self.prev_counts, u, 1.0)
        np.add.at(self.bi_counts, h, 1.0)
        self.total_tokens += float(x_np.size)
        self.n_seqs += int(x_np.shape[0])

    @torch.no_grad()
    def update(self, x_in: torch.Tensor, force_clean: bool = False) -> int:
        """
        Update bigram density with self-purifying outlier rejection so unlearnable junk
        never poisons counts or baseline NLL. Returns number of accepted sequences.
        """
        if self.frozen or x_in.shape[0] == 0:
            return 0
        x_np = x_in.cpu().numpy()

        if force_clean or self.n_seqs < self.warmup_seqs:
            self._add_counts(x_np)
            if self.n_seqs >= self.warmup_seqs:
                cur_nll = self._raw_nll_np(x_np)
                # Initialize clean baseline conservatively at the lower half (median)
                med = float(np.median(cur_nll))
                self.mu_ema = med
                self.var_ema = max(0.09, float(np.var(cur_nll[cur_nll <= med + 1.5])))
                self.clean_updates = 1
            return int(x_np.shape[0])

        cur_nll = self._raw_nll_np(x_np)
        if self.n_seqs < self.purify_until_seqs or self.clean_updates < 3:
            # Handles up to ~49% junk during early infant maturation
            thresh = float(np.median(cur_nll)) + 1.5
        else:
            std = max(0.20, float(np.sqrt(self.var_ema)))
            thresh = float(self.mu_ema) + max(1.5, 3.0 * std)

        keep = cur_nll <= thresh
        if not np.any(keep):
            return 0

        acc_x = x_np[keep]
        self._add_counts(acc_x)

        # Re-evaluate baseline with a fresh EMA (faster while warming up so cold bias fades)
        acc_nll = self._raw_nll_np(acc_x)
        b_mu = float(acc_nll.mean())
        b_var = float(acc_nll.var())
        beta = 0.25 if self.clean_updates < 12 else 0.08
        self.mu_ema = (1.0 - beta) * self.mu_ema + beta * b_mu
        self.var_ema = (1.0 - beta) * self.var_ema + beta * max(0.04, b_var)
        self.clean_updates += 1
        return int(acc_x.shape[0])

    @torch.no_grad()
    def seed_clean(self, x_in: torch.Tensor) -> None:
        """Seed a newly spawned region with coherent OOD sequences that triggered the spawn."""
        if x_in.shape[0] == 0:
            return
        self._add_counts(x_in.cpu().numpy())
        # Leave clean_updates low so baseline quickly converges as full domain arrives
        cur_nll = self._raw_nll_np(x_in.cpu().numpy())
        self.mu_ema = float(np.median(cur_nll))
        self.var_ema = 0.25
        self.clean_updates = 1


class OODCoherenceBuffer:
    """
    FIFO buffer holding recent sequences rejected as OOD by all existing regions.
    Tests strictly causal leave-one-out bigram mutual information inside the buffer:
      MI_i = H_LOO_uni(x_i) - H_LOO_bi(x_i)
    Pure token-shuffled junk yields MI_i <= 0; coherent novel domains yield MI_i >> 0.5 nats.
    """

    def __init__(self, vocab_size: int, seq_len: int, capacity: int = 96, n_buckets: int = 16381):
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.capacity = int(capacity)
        self.n_buckets = int(n_buckets)
        # Store full (T+1) sequences when supplied so probe_loss evaluates exact coherent OOD samples
        self.buf = np.zeros((capacity, seq_len + 1), dtype=np.int64)
        self.size = 0
        self.ptr = 0
        self._has_target = False

    def clear(self) -> None:
        self.size = 0
        self.ptr = 0

    @torch.no_grad()
    def add(self, seqs_in: torch.Tensor) -> None:
        arr = seqs_in.cpu().numpy()
        w = arr.shape[1]
        self._has_target = (w == self.seq_len + 1)
        for i in range(arr.shape[0]):
            self.buf[self.ptr, :w] = arr[i]
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def check_coherent_novelty(
        self,
        min_buf: int = 32,
        min_coherent: int = 16,
        min_mi_gain: float = 0.50,
        alpha: float = 2.0,
    ) -> Tuple[bool, Optional[torch.Tensor], float]:
        """
        Returns (should_candidate_spawn, coherent_seqs_tensor_or_None, mean_mi_of_coherent).
        Uses zero global/future priors: unigram baseline is also leave-one-out inside buf.
        """
        if self.size < max(min_buf, min_coherent):
            return False, None, 0.0

        raw = self.buf[: self.size]
        seqs = raw[:, : self.seq_len]  # (N, T)
        N, T = seqs.shape
        u = seqs[:, :-1]
        v = seqs[:, 1:]
        h = _bigram_hash(u, v, self.n_buckets)

        tot_h = np.bincount(h.ravel(), minlength=self.n_buckets).astype(np.float64)
        tot_u = np.bincount(u.ravel(), minlength=self.vocab_size).astype(np.float64)
        tot_v = np.bincount(v.ravel(), minlength=self.vocab_size).astype(np.float64)
        tot_pairs = float(N * (T - 1))

        gains = np.empty(N, dtype=np.float32)
        for i in range(N):
            sh = np.bincount(h[i], minlength=self.n_buckets)
            su = np.bincount(u[i], minlength=self.vocab_size)
            sv = np.bincount(v[i], minlength=self.vocab_size)
            bh = np.maximum(0.0, tot_h[h[i]] - sh[h[i]])
            bu = np.maximum(0.0, tot_u[u[i]] - su[u[i]])
            pv = (np.maximum(0.0, tot_v[v[i]] - sv[v[i]]) + 0.5) / (
                tot_pairs - float(T - 1) + 0.5 * self.vocab_size
            )
            p_bi = (bh + alpha * pv) / (bu + alpha)
            h_uni = -np.log(np.clip(pv, 1e-12, 1.0)).mean()
            h_bi = -np.log(np.clip(p_bi, 1e-12, 1.0)).mean()
            gains[i] = float(h_uni - h_bi)

        coh_mask = gains > min_mi_gain
        n_coh = int(coh_mask.sum())
        if n_coh >= min_coherent:
            out_w = self.seq_len + 1 if self._has_target else self.seq_len
            coh_seqs = torch.from_numpy(raw[coh_mask, :out_w].copy()).long()
            return True, coh_seqs, float(gains[coh_mask].mean())
        return False, None, float(gains.mean())


class FullCovMahalTracker:
    """
    Shrunk full-covariance Mahalanobis distance tracker on 4*d unigram+bigram embedding features.
    Used to test embedding-layer / full-covariance alternatives to diagonal Mahalanobis.
    """

    def __init__(self, feat_dim: int, shrink: float = 0.1, max_samples: int = 1024):
        self.feat_dim = int(feat_dim)
        self.shrink = float(shrink)
        self.max_samples = int(max_samples)
        self.samples: Optional[torch.Tensor] = None
        self.count = 0
        self.mu = torch.zeros(feat_dim, dtype=torch.float32)
        self.inv_cov: Optional[torch.Tensor] = None
        self.frozen = False

    def _recompute(self) -> None:
        assert self.samples is not None
        x = self.samples[: self.count]
        self.mu = x.mean(dim=0)
        if self.count >= 32:
            xc = x - self.mu
            cov = (xc.T @ xc) / float(self.count)
            diag_mean = float(cov.diag().mean().item())
            reg = cov + (self.shrink * max(diag_mean, 1e-6) + 1e-6) * torch.eye(self.feat_dim)
            self.inv_cov = torch.linalg.inv(reg)

    @torch.no_grad()
    def update(self, feats: torch.Tensor) -> None:
        if self.frozen or feats.shape[0] == 0:
            return
        if self.samples is None:
            self.samples = torch.zeros((self.max_samples, self.feat_dim), dtype=torch.float32)
        n_b = feats.shape[0]
        if self.count + n_b <= self.max_samples:
            self.samples[self.count : self.count + n_b] = feats
            self.count += n_b
        else:
            # Keep reservoir of most recent / evenly strided samples up to max_samples
            take = min(n_b, self.max_samples)
            if self.count < self.max_samples:
                rem = self.max_samples - self.count
                self.samples[self.count : self.max_samples] = feats[:rem]
                self.count = self.max_samples
            else:
                idx = torch.randint(0, self.max_samples, (take,))
                self.samples[idx] = feats[:take]
        self._recompute()

    @torch.no_grad()
    def refit(self, feats: torch.Tensor) -> None:
        """Refit cleanly on a snapshot of features (e.g. when freezing Stage-0 tok_emb)."""
        self.samples = feats[: self.max_samples].clone()
        self.count = int(self.samples.shape[0])
        self._recompute()

    @torch.no_grad()
    def distance(self, feats: torch.Tensor) -> torch.Tensor:
        if self.count < 32 or self.inv_cov is None:
            return torch.full((feats.shape[0],), 0.7, dtype=torch.float32)
        xc = feats - self.mu
        d2 = ((xc @ self.inv_cov) * xc).sum(dim=-1) / float(self.feat_dim)
        return torch.sqrt(torch.clamp(d2, min=0.0))
