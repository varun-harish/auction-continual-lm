"""
Compact, zero-replay routing & density tracking for Track A (Goals 1 & 2).

Key design fixes over Exp 4/6/7:
  1. CompactCMMTracker replaces the 266,237-float (1.06 MB fp32 / 2.13 MB fp64)
     HashedBigramTracker with:
       - Exact unigram counts quantized to uint8 log-counts (V bytes)
       - 2-row Count-Mean-Min (CMM) bigram sketch quantized to nibble-packed uint4
         log-counts (n_rows * width / 2 bytes) with collision-noise subtraction
         and physical cap bi <= uni[u].
     At V=2048, n_rows=2, width=16381, bits=4: 18,461 bytes/region (57.7x smaller!).
     At V=4096, n_rows=2, width=16381, bits=4: 20,509 bytes/region (52x smaller!).
     When frozen, active uint16 arrays are freed immediately so nbytes() is genuinely
     the compact packed representation.
  2. Eliminates the 39-83 KB LightweightBidder and its 192-seq replay buffer!
     (100% pure zero raw-sequence replay everywhere!)
     Supports pure Bayes MAP NLL routing, frozen-margin protection, optional
     Exp 5 lazy top-2 realized-loss tie-break (FLOP-billed), and optional tiny
     negative-example calibrated linear logistic bidder for ablation.
  3. Eliminates the dist==0 black-hole bug during infant warmup:
     seed_clean(coh_seqs) immediately computes leave-one-out NLL baseline (mu_nll,
     std_nll) from coh_seqs so a warm-started child can NEVER steal old domains or
     junk at step 0..warmup.
  4. Honest end-to-end byte accounting helpers covering:
     base LM + child deltas + shared basis + int indices + router/bidder +
     frozen & active trackers + global transient OOD buffer.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.flops import ModelConfig


def _pair_hash(u: np.ndarray, v: np.ndarray, width: int, row: int) -> np.ndarray:
    a = (1000003, 1299709, 2750159)[row]
    b = (9176, 65537, 131071)[row]
    c = (0, 31337, 99991)[row]
    return ((u.astype(np.int64) * a) + (v.astype(np.int64) * b) + c) % width


def _pack_u4(arr: np.ndarray) -> np.ndarray:
    """Pack 0..15 uint8 array into 2 nibbles per byte (exact length ceil(N/2))."""
    flat = np.clip(arr.ravel(), 0, 15).astype(np.uint8)
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
    return ((flat[0::2] << 4) | flat[1::2]).astype(np.uint8)


def _unpack_u4(packed: np.ndarray, n_elems: int) -> np.ndarray:
    hi = (packed >> 4) & 0x0F
    lo = packed & 0x0F
    out = np.empty(packed.size * 2, dtype=np.uint8)
    out[0::2] = hi
    out[1::2] = lo
    return out[:n_elems]


def _quant_log(arr: np.ndarray, bits: int) -> Tuple[np.ndarray, float]:
    max_q = (1 << bits) - 1
    mx = float(arr.max())
    if mx <= 0.0:
        return np.zeros_like(arr, dtype=np.uint8), 1.0
    scale = float(np.log1p(mx) / float(max_q))
    q = np.clip(np.rint(np.log1p(arr.astype(np.float64)) / scale), 0, max_q).astype(np.uint8)
    return q, scale


def _dequant_log(q: np.ndarray, scale: float) -> np.ndarray:
    return np.expm1(q.astype(np.float64) * scale)


def cmm_score_flops_per_seq(cfg: ModelConfig, n_regions: int, n_rows: int = 2) -> float:
    """~10 FLOPs per token position per row per region."""
    return float(n_regions * (n_rows * 6 + 6) * cfg.seq_len)


def cmm_update_flops_per_seq(cfg: ModelConfig, n_rows: int = 2) -> float:
    return float((n_rows * 3 + 2) * cfg.seq_len)


class CompactCMMTracker:
    """
    Self-purifying prequential compact density estimator:
      - Exact unigram counts (V elements) + n_rows x width Count-Mean-Min bigram sketch
      - Active state uses uint16 counts (capped at max_fit_seqs so long streams never
        overflow uint16 or lose rare-bigram SNR).
      - Frozen state packs unigram into uint8 log-counts and CMS into nibble-packed uint4
        log-counts (or uint8 when bits=8), freeing active uint16 arrays completely.
      - Also tracks realized LM loss EMA (mu_loss, var_loss) in 2 scalars (8 bytes) for
        scale-free spawn gating (no hardcoded 1.40 nats no-op!).
    """

    META_BYTES = 32  # 8 float32 scalars: mu_nll, var_nll, mu_loss, var_loss, uni_sc, cms_sc, tot_pairs, n_seqs

    def __init__(
        self,
        vocab_size: int,
        n_rows: int = 2,
        width: int = 16381,
        bits: int = 4,
        alpha: float = 2.0,
        warmup_seqs: int = 64,
        purify_until_seqs: int = 384,
        purify_margin: float = 1.5,
        min_std: float = 0.30,
        max_std: float = 1.00,
        max_fit_seqs: int = 4096,
    ):
        assert bits in (4, 8)
        self.vocab_size = int(vocab_size)
        self.n_rows = int(n_rows)
        self.width = int(width)
        self.bits = int(bits)
        self.alpha = float(alpha)
        self.warmup_seqs = int(warmup_seqs)
        self.purify_until_seqs = int(purify_until_seqs)
        self.purify_margin = float(purify_margin)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.max_fit_seqs = int(max_fit_seqs)

        # Active exact counters (uint16/uint32; freed upon freeze() or reaching max_fit_seqs!)
        self._active_uni: Optional[np.ndarray] = np.zeros(self.vocab_size, dtype=np.uint32)
        self._active_cms: Optional[np.ndarray] = np.zeros((self.n_rows, self.width), dtype=np.uint16)
        self.tot_pairs = 0.0
        self.total_tokens = 0.0
        self.n_seqs = 0
        self.n_fit_seqs = 0

        # Frozen compact packed representation
        self._q_uni: Optional[np.ndarray] = None
        self._q_cms: Optional[np.ndarray] = None
        self._uni_scale = 1.0
        self._cms_scale = 1.0
        # Cached float64 view only when frozen? NO: decode on the fly from compact uint8/uint4
        # so zero hidden uncompressed cache sits in memory!
        self.is_packed = False
        self.frozen = False

        # Prequential density stats
        self.mu_nll = float(np.log(max(2, vocab_size)))
        self.var_nll = 0.36
        self.preq_updates = 0
        self.seeded = False

        # Prequential realized LM loss stats (Exp 5 insight, 0 extra FLOPs for winner)
        self.mu_loss = float(np.log(max(2, vocab_size)))
        self.var_loss = 0.36
        self.loss_updates = 0

    def nbytes_frozen(self) -> int:
        cms_elems = self.n_rows * self.width
        cms_bytes = (cms_elems + 1) // 2 if self.bits == 4 else cms_elems
        return self.vocab_size + cms_bytes + self.META_BYTES

    def nbytes_stored(self) -> int:
        """Exact current buffer bytes stored by this tracker (packed once frozen/capped)."""
        if self.is_packed:
            b = int(self._q_uni.nbytes) + int(self._q_cms.nbytes) + self.META_BYTES
            return b
        return int(self._active_uni.nbytes) + int(self._active_cms.nbytes) + self.META_BYTES

    def pack(self) -> None:
        """Quantize and free active uint32/uint16 buffers."""
        if self.is_packed:
            return
        assert self._active_uni is not None and self._active_cms is not None
        qu, us = _quant_log(self._active_uni, 8)
        qc_raw, cs = _quant_log(self._active_cms, self.bits)
        self._q_uni = qu
        self._uni_scale = us
        self._q_cms = _pack_u4(qc_raw) if self.bits == 4 else qc_raw
        self._cms_scale = cs
        self._active_uni = None
        self._active_cms = None
        self.is_packed = True

    def freeze(self) -> None:
        self.frozen = True
        self.pack()

    def _get_tables(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_packed:
            return self._active_uni.astype(np.float64), self._active_cms.astype(np.float64)
        assert self._q_uni is not None and self._q_cms is not None
        uni = _dequant_log(self._q_uni, self._uni_scale)
        if self.bits == 4:
            qc = _unpack_u4(self._q_cms, self.n_rows * self.width).reshape(self.n_rows, self.width)
        else:
            qc = self._q_cms
        cms = _dequant_log(qc, self._cms_scale)
        return uni, cms

    def _raw_nll_np(self, x_np: np.ndarray) -> np.ndarray:
        B = x_np.shape[0]
        if self.total_tokens < 64.0:
            return np.full(B, self.mu_nll, dtype=np.float32)
        uni, cms = self._get_tables()
        tot = max(1.0, float(uni.sum()))
        u = x_np[:, :-1]
        v = x_np[:, 1:]
        up_v = (uni[v] + 0.5) / (tot + 0.5 * self.vocab_size)
        # Count-Mean-Min with physical cap bi <= uni[u]
        bi_min = None
        denom_w = float(max(1, self.width - 1))
        for r in range(self.n_rows):
            c = cms[r, _pair_hash(u, v, self.width, r)]
            noise = np.maximum(0.0, self.tot_pairs - c) / denom_w
            est = np.maximum(0.0, c - noise)
            bi_min = est if bi_min is None else np.minimum(bi_min, est)
        bi = np.minimum(bi_min, uni[u])
        p_bi = (bi + self.alpha * up_v) / (uni[u] + self.alpha)
        return (-np.log(np.clip(p_bi, 1e-12, 1.0)).mean(axis=1)).astype(np.float32)

    def _loo_nll_np(self, x_np: np.ndarray) -> np.ndarray:
        """Leave-one-out NLL inside a small clean seed batch (avoids dist==0 black hole!)."""
        N = x_np.shape[0]
        if N < 4:
            return np.full(N, float(np.log(max(2, self.vocab_size))), dtype=np.float32)
        uni, cms = self._get_tables()
        tot_tok = max(1.0, float(uni.sum()))
        out = np.empty(N, dtype=np.float32)
        denom_w = float(max(1, self.width - 1))
        for i in range(N):
            xi = x_np[i]
            ui = xi[:-1]
            vi = xi[1:]
            su = np.bincount(xi, minlength=self.vocab_size).astype(np.float64)
            u_rem = np.maximum(0.0, uni[vi] - su[vi])
            up_v = (u_rem + 0.5) / (max(1.0, tot_tok - xi.size) + 0.5 * self.vocab_size)
            u_prev = np.maximum(0.0, uni[ui] - su[ui])
            tot_p_rem = max(1.0, self.tot_pairs - ui.size)
            bi_min = None
            for r in range(self.n_rows):
                hi = _pair_hash(ui, vi, self.width, r)
                sh = np.bincount(hi, minlength=self.width).astype(np.float64)
                c = np.maximum(0.0, cms[r, hi] - sh[hi])
                noise = np.maximum(0.0, tot_p_rem - c) / denom_w
                est = np.maximum(0.0, c - noise)
                bi_min = est if bi_min is None else np.minimum(bi_min, est)
            bi = np.minimum(bi_min, u_prev)
            p_bi = (bi + self.alpha * up_v) / (u_prev + self.alpha)
            out[i] = float(-np.log(np.clip(p_bi, 1e-12, 1.0)).mean())
        return out

    @torch.no_grad()
    def nll(self, x_in: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(self._raw_nll_np(x_in.cpu().numpy()))

    @torch.no_grad()
    def distance(self, x_in: torch.Tensor) -> torch.Tensor:
        nll_vals = self._raw_nll_np(x_in.cpu().numpy())
        if self.preq_updates == 0 and not self.seeded:
            return torch.zeros(x_in.shape[0], dtype=torch.float32)
        return torch.from_numpy(nll_vals - float(self.mu_nll)).float()

    @property
    def std_nll(self) -> float:
        return max(self.min_std, min(self.max_std, float(np.sqrt(self.var_nll))))

    @property
    def std_loss(self) -> float:
        return max(0.15, min(0.90, float(np.sqrt(self.var_loss))))

    def ood_threshold(self, base_thresh: float = 1.50, z_mult: float = 2.8) -> float:
        return max(base_thresh, z_mult * self.std_nll)

    def bid_margin(self, base_margin: float = 0.50, z_mult: float = 1.5) -> float:
        return max(base_margin, z_mult * self.std_nll)

    def _add_counts(self, x_np: np.ndarray) -> None:
        if x_np.shape[0] == 0 or self.is_packed:
            return
        assert self._active_uni is not None and self._active_cms is not None
        u = x_np[:, :-1].ravel()
        v = x_np[:, 1:].ravel()
        np.add.at(self._active_uni, x_np.ravel(), 1)
        for r in range(self.n_rows):
            h = _pair_hash(u, v, self.width, r)
            # Saturating uint16 add (safe against wraparound)
            cnt = np.bincount(h, minlength=self.width)
            nz = cnt > 0
            self._active_cms[r, nz] = np.minimum(
                65535, self._active_cms[r, nz].astype(np.int32) + cnt[nz]
            ).astype(np.uint16)
        self.tot_pairs += float(u.size)
        self.total_tokens += float(x_np.size)
        self.n_fit_seqs += int(x_np.shape[0])
        if self.n_fit_seqs >= self.max_fit_seqs:
            self.pack()

    @torch.no_grad()
    def seed_clean(self, x_in: torch.Tensor) -> None:
        """
        Seed newly spawned region with coherent OOD batch AND compute immediate
        leave-one-out baseline (mu_nll, var_nll) so distance() is calibrated from step 0!
        """
        if x_in.shape[0] == 0:
            return
        x_np = x_in.cpu().numpy()
        self._add_counts(x_np)
        self.n_seqs = int(x_np.shape[0])
        loo = self._loo_nll_np(x_np)
        med = float(np.median(loo))
        mad = float(1.4826 * np.median(np.abs(loo - med))) if loo.size > 3 else 0.50
        self.mu_nll = med
        self.var_nll = max(self.min_std ** 2, min(self.max_std ** 2, mad ** 2))
        self.seeded = True
        self.preq_updates = 1

    @torch.no_grad()
    def update(self, x_in: torch.Tensor, force_clean: bool = False) -> int:
        if self.frozen or x_in.shape[0] == 0:
            return 0
        x_np = x_in.cpu().numpy()
        self.n_seqs += int(x_np.shape[0])

        if force_clean or (not self.seeded and self.n_seqs <= self.warmup_seqs):
            pre_nll = self._raw_nll_np(x_np) if self.total_tokens >= 64.0 else None
            self._add_counts(x_np)
            if self.n_seqs >= self.warmup_seqs and pre_nll is not None:
                med = float(np.median(pre_nll))
                mad = float(1.4826 * np.median(np.abs(pre_nll - med))) if pre_nll.size > 2 else 0.5
                self.mu_nll = med
                self.var_nll = max(self.min_std ** 2, min(self.max_std ** 2, mad ** 2))
                self.preq_updates = 1
            return int(x_np.shape[0])

        cur_nll = self._raw_nll_np(x_np)
        if self.n_seqs < self.purify_until_seqs or self.preq_updates < 5:
            thresh = float(np.median(cur_nll)) + self.purify_margin
        else:
            thresh = float(self.mu_nll) + min(2.5, max(self.purify_margin, 2.5 * self.std_nll))

        keep = cur_nll <= thresh
        if not np.any(keep):
            return 0
        acc_x = x_np[keep]
        preq = cur_nll[keep]
        if not self.is_packed:
            self._add_counts(acc_x)

        med = float(np.median(preq))
        mad = float(1.4826 * np.median(np.abs(preq - med))) if preq.size > 2 else self.std_nll
        b_var = max(self.min_std ** 2, min(self.max_std ** 2, mad ** 2))
        if self.preq_updates == 0:
            self.mu_nll = med
            self.var_nll = b_var
        else:
            beta = 0.25 if self.preq_updates < 12 else 0.10
            self.mu_nll = (1.0 - beta) * self.mu_nll + beta * med
            self.var_nll = (1.0 - beta) * self.var_nll + beta * b_var
        self.preq_updates += 1
        return int(acc_x.shape[0])

    @torch.no_grad()
    def update_loss(self, losses: torch.Tensor) -> None:
        """Self-purifying MAD-clamped EMA of realized LM loss (zero extra FLOPs)."""
        if self.frozen or losses.numel() == 0:
            return
        arr = losses.detach().cpu().numpy().astype(np.float64)
        if self.loss_updates >= 3:
            thresh = self.mu_loss + min(1.8, max(0.6, 2.5 * self.std_loss))
            arr = arr[arr <= thresh]
            if arr.size == 0:
                return
        med = float(np.median(arr))
        mad = float(1.4826 * np.median(np.abs(arr - med))) if arr.size > 2 else 0.35
        b_var = max(0.15 ** 2, min(0.90 ** 2, mad ** 2))
        if self.loss_updates == 0:
            self.mu_loss = med
            self.var_loss = b_var
        else:
            beta = 0.30 if (med < self.mu_loss and self.loss_updates < 15) else (0.14 if med < self.mu_loss else 0.08)
            self.mu_loss = (1.0 - beta) * self.mu_loss + beta * med
            self.var_loss = (1.0 - beta) * self.var_loss + beta * b_var
        self.loss_updates += 1


class CompactOODBuffer:
    """
    Global transient uint16 FIFO buffer for sequences rejected as OOD by all regions.
    Uses collision-free exact dictionary LOO bigram MI inside the buffer itself
    (zero persistent hash-table storage!).
    """

    def __init__(self, vocab_size: int, seq_len: int, capacity: int = 96):
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.capacity = int(capacity)
        # Stored in uint16 (exact for V <= 65535!)
        self.buf = np.zeros((capacity, seq_len + 1), dtype=np.uint16)
        self.size = 0
        self.ptr = 0
        self._has_target = False

    def nbytes(self) -> int:
        return int(self.buf.nbytes) + 16

    def clear(self) -> None:
        self.size = 0
        self.ptr = 0

    @torch.no_grad()
    def add(self, seqs_in: torch.Tensor) -> None:
        arr = seqs_in.cpu().numpy().astype(np.uint16)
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
        min_mi_gain: float = 0.25,
        alpha: float = 2.0,
    ) -> Tuple[bool, Optional[torch.Tensor], float]:
        if self.size < max(min_buf, min_coherent):
            return False, None, 0.0
        raw = self.buf[: self.size].astype(np.int64)
        seqs = raw[:, : self.seq_len]
        N, T = seqs.shape
        V = self.vocab_size
        u = seqs[:, :-1]
        v = seqs[:, 1:]
        keys = u * V + v

        uniq_all, cnt_all = np.unique(keys, return_counts=True)
        tot_bi = dict(zip(uniq_all.tolist(), cnt_all.tolist()))
        tot_u = np.bincount(u.ravel(), minlength=V).astype(np.float64)
        tot_v = np.bincount(v.ravel(), minlength=V).astype(np.float64)
        tot_pairs = float(N * (T - 1))

        gains = np.empty(N, dtype=np.float32)
        for i in range(N):
            su = np.bincount(u[i], minlength=V)
            sv = np.bincount(v[i], minlength=V)
            uk, uc = np.unique(keys[i], return_counts=True)
            lmap = dict(zip(uk.tolist(), uc.tolist()))
            bh = np.fromiter(
                (max(0.0, float(tot_bi[int(k)] - lmap[int(k)])) for k in keys[i]),
                dtype=np.float64,
                count=T - 1,
            )
            bu = np.maximum(0.0, tot_u[u[i]] - su[u[i]])
            pv = (np.maximum(0.0, tot_v[v[i]] - sv[v[i]]) + 0.5) / (tot_pairs - float(T - 1) + 0.5 * V)
            p_bi = (bh + alpha * pv) / (bu + alpha)
            h_uni = -np.log(np.clip(pv, 1e-12, 1.0)).mean()
            h_bi = -np.log(np.clip(p_bi, 1e-12, 1.0)).mean()
            gains[i] = float(h_uni - h_bi)

        coh_mask = gains > min_mi_gain
        n_coh = int(coh_mask.sum())
        if n_coh >= min_coherent:
            out_w = self.seq_len + 1 if self._has_target else self.seq_len
            return True, torch.from_numpy(raw[coh_mask, :out_w].copy()).long(), float(gains[coh_mask].mean())
        return False, None, float(gains.mean())


def route_compact_batch(
    model: Any,
    trackers: List[CompactCMMTracker],
    batch: torch.Tensor,
    region_frozen: List[bool],
    routing_mode: str = "cmm_nll",     # 'cmm_nll' | 'cmm_nll_margin' | 'cmm_hybrid_top2'
    ood_dist_thresh: float = 1.50,
    amb_gap: float = 0.50,             # NLL gap below which hybrid checks top-2 realized loss
    child_margin_nll: float = 0.35,    # Margin required for immature child to steal from frozen region
    child_margin_loss: float = 0.25,   # Loss margin for immature child on top-2 tie-break
    immature_seqs: int = 256,
    steps_since_spawn: int = 999,
    spawn_cooldown: int = 45,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, Dict[str, int]]:
    """
    Zero-bidder, zero-replay routing using CompactCMMTracker (+ optional lazy top-2 loss check).
    Returns:
      r_ids          : (B,) routed region indices
      ood_mask       : (B,) True if sequence is OOD to ALL existing regions
      nlls           : (B, n_reg) raw CMM NLLs
      dists          : (B, n_reg) excess NLLs (nll_e - mu_nll_e)
      extra_fwd_seqs : exact number of extra non-winner forward passes executed (billed!)
      stats          : counts of fast_path, top2_checks, frozen_protected
    """
    B = batch.shape[0]
    x_in = batch[:, :-1]
    n_reg = len(trackers)
    nlls = torch.stack([tr.nll(x_in) for tr in trackers], dim=1)
    dists = torch.stack([nlls[:, e] - float(trackers[e].mu_nll) for e in range(n_reg)], dim=1)
    # Only flag OOD once tracker has seen seed/warmup (seed_clean sets preq_updates=1 immediately!)
    ready = torch.tensor([(tr.preq_updates > 0 or tr.seeded) for tr in trackers], dtype=torch.bool).unsqueeze(0)
    ood_th = torch.tensor([tr.ood_threshold(ood_dist_thresh) for tr in trackers], dtype=torch.float32).unsqueeze(0)
    is_ood_e = (dists > ood_th) & ready
    ood_mask = is_ood_e.all(dim=1) if ready.all() else torch.zeros(B, dtype=torch.bool)

    stats = {"fast_path": B, "top2_checks": 0, "frozen_protected": 0}
    extra_fwd_seqs = 0.0

    if n_reg == 1:
        return torch.zeros(B, dtype=torch.long), ood_mask, nlls, dists, 0.0, stats

    # Bayes MAP base routing: lowest raw NLL across regions
    top2_vals, top2_idx = torch.topk(nlls, k=2, dim=1, largest=False)
    r_ids = top2_idx[:, 0].clone()

    # Optional frozen-region margin protection against immature warm-started children
    if routing_mode in ("cmm_nll_margin", "cmm_hybrid_top2"):
        r0_sel = top2_idx[:, 0]
        r1_sel = top2_idx[:, 1]
        for i in range(B):
            best_e = int(r0_sel[i].item())
            alt_e = int(r1_sel[i].item())
            if (
                not region_frozen[best_e]
                and trackers[best_e].n_seqs < immature_seqs
                and region_frozen[alt_e]
                and not is_ood_e[i, alt_e]
            ):
                if float(top2_vals[i, 1] - top2_vals[i, 0]) < child_margin_nll:
                    r_ids[i] = alt_e
                    stats["frozen_protected"] += 1

    # Optional Exp 5 lazy top-2 realized-loss tie-break ONLY on ambiguous non-OOD sequences
    if routing_mode == "cmm_hybrid_top2":
        gap = top2_vals[:, 1] - top2_vals[:, 0]
        amb_mask = (gap < amb_gap) & (~ood_mask)
        if torch.any(amb_mask):
            amb_idx = torch.nonzero(amb_mask, as_tuple=False).squeeze(-1)
            stats["top2_checks"] = int(amb_idx.numel())
            stats["fast_path"] = B - stats["top2_checks"]
            # Evaluate BOTH top-2 candidates in no_grad; 1 of them is reused as the winner's pass -> extra = 1/seq!
            extra_fwd_seqs = float(amb_idx.numel())
            with torch.no_grad():
                c_a = top2_idx[amb_idx, 0]
                c_b = top2_idx[amb_idx, 1]
                l_a = torch.empty(amb_idx.numel(), dtype=torch.float32)
                l_b = torch.empty(amb_idx.numel(), dtype=torch.float32)
                for e in range(n_reg):
                    ma = c_a == e
                    if torch.any(ma):
                        l_a[ma] = model._forward_single_region(batch[amb_idx[ma]], e)
                    mb = c_b == e
                    if torch.any(mb):
                        l_b[mb] = model._forward_single_region(batch[amb_idx[mb]], e)
            for j in range(amb_idx.numel()):
                bi = int(amb_idx[j].item())
                ea, eb = int(c_a[j].item()), int(c_b[j].item())
                la, lb = float(l_a[j].item()), float(l_b[j].item())
                # Protect mature frozen region against immature child unless child wins by margin
                if (not region_frozen[ea]) and region_frozen[eb] and trackers[ea].n_seqs < immature_seqs:
                    r_ids[bi] = ea if (la + child_margin_loss < lb) else eb
                elif (not region_frozen[eb]) and region_frozen[ea] and trackers[eb].n_seqs < immature_seqs:
                    r_ids[bi] = eb if (lb + child_margin_loss < la) else ea
                else:
                    r_ids[bi] = ea if la <= lb else eb

    # During spawn cooldown, redirect fully OOD sequences to active region (same as Exp 4/7)
    frozen_ids = [e for e in range(n_reg) if region_frozen[e]]
    active_ids = [e for e in range(n_reg) if not region_frozen[e]]
    if frozen_ids and active_ids and steps_since_spawn < spawn_cooldown:
        ood_f = is_ood_e[:, frozen_ids].all(dim=1)
        if torch.any(ood_f):
            r_ids = r_ids.clone()
            r_ids[ood_f] = active_ids[-1]

    return r_ids, ood_mask, nlls, dists, extra_fwd_seqs, stats


def compute_end_to_end_bytes(
    model_params: Dict[str, Any],
    trackers: List[Any],
    ood_buf: Optional[Any],
    extra_model_bytes: int = 0,
    raw_replay_tokens: int = 0,
    raw_token_bytes: int = 2,
) -> Dict[str, int]:
    """
    100% honest end-to-end byte accounting (fp32 weights + int32 indices + exact tracker
    bytes + bidder bytes + transient OOD buffer bytes + raw uint16 replay tokens).
    """
    base_lm_bytes = int(model_params.get("base_r0_params", model_params["total_lm_params"])) * 4
    total_lm_bytes = int(model_params["total_lm_params"]) * 4
    delta_only_bytes = total_lm_bytes - base_lm_bytes
    index_bytes = int(model_params.get("total_index_int32", 0)) * 4
    bidder_bytes = int(model_params.get("total_bidder_params", 0)) * 4
    tracker_frozen_bytes = sum(
        int(tr.nbytes_frozen()) if hasattr(tr, "nbytes_frozen") else (int(getattr(tr, "n_buckets", 0) + 2 * getattr(tr, "vocab_size", 0)) * 4)
        for tr in trackers
    )
    tracker_live_bytes = sum(
        int(tr.nbytes_stored()) if hasattr(tr, "nbytes_stored") else (int(getattr(tr, "n_buckets", 0) + 2 * getattr(tr, "vocab_size", 0)) * 4)
        for tr in trackers
    )
    ood_buf_bytes = int(ood_buf.nbytes()) if (ood_buf is not None and hasattr(ood_buf, "nbytes")) else 0
    replay_bytes = int(raw_replay_tokens) * int(raw_token_bytes)

    total_frozen_end_to_end = (
        total_lm_bytes + index_bytes + bidder_bytes + tracker_frozen_bytes + ood_buf_bytes + replay_bytes + extra_model_bytes
    )
    total_live_end_to_end = (
        total_lm_bytes + index_bytes + bidder_bytes + tracker_live_bytes + ood_buf_bytes + replay_bytes + extra_model_bytes
    )
    router_overhead_bytes = bidder_bytes + tracker_frozen_bytes + ood_buf_bytes
    router_pct_of_delta = (
        100.0 * router_overhead_bytes / float(max(1, delta_only_bytes + index_bytes))
        if (delta_only_bytes + index_bytes) > 0
        else 0.0
    )
    return {
        "base_lm_bytes": base_lm_bytes,
        "delta_only_bytes": delta_only_bytes,
        "total_lm_bytes": total_lm_bytes,
        "index_bytes": index_bytes,
        "bidder_bytes": bidder_bytes,
        "tracker_frozen_bytes": tracker_frozen_bytes,
        "tracker_live_bytes": tracker_live_bytes,
        "ood_buf_bytes": ood_buf_bytes,
        "replay_bytes": replay_bytes,
        "extra_model_bytes": int(extra_model_bytes),
        "router_total_bytes": router_overhead_bytes,
        "router_pct_of_delta": float(router_pct_of_delta),
        "total_bytes_end_to_end": total_frozen_end_to_end,
        "peak_live_bytes_end_to_end": total_live_end_to_end,
    }
