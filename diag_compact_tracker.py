"""
Offline diagnostic for Goal 1: compare compact density/routing trackers on real_v2048
(prose, python, math_gsm8k, sql, junk) measuring:
  - Honest end-to-end serialized bytes per region (exact dtype)
  - 4-domain classification accuracy & NMI (using raw NLL vs excess surprise)
  - OOD AUROC (novel domain vs seen regions, and unigram-matched junk vs clean)
  - Collision / calibration behavior from only 120 batches (~3840 seqs) and from 32 seed seqs
"""

import time
from typing import Tuple
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, "/Users/varunharish/Desktop/bids/.worktrees/track-a-zero-replay-deltas")
from real_data import load_or_build_real_dataset


def hash_pair(u: np.ndarray, v: np.ndarray, width: int, seed_idx: int) -> np.ndarray:
    a = (1000003, 1299709, 2750159)[seed_idx]
    b = (9176, 65537, 131071)[seed_idx]
    c = (0, 31337, 99991)[seed_idx]
    return ((u.astype(np.int64) * a) + (v.astype(np.int64) * b) + c) % width


class SketchEvaluator:
    def __init__(
        self,
        vocab_size: int,
        n_rows: int = 1,
        width: int = 4096,
        alpha: float = 2.0,
        dtype_mode: str = "fp32",   # 'fp32' | 'uint16' | 'uint8_log' | 'uint4_log' | 'uni_only'
        use_uni: bool = True,
        bigrams_only_in_cms: bool = False,
        log_base: float = 1.08,
    ):
        self.V = int(vocab_size)
        self.n_rows = int(n_rows)
        self.width = int(width)
        self.alpha = float(alpha)
        self.dtype_mode = dtype_mode
        self.use_uni = use_uni
        self.log_base = float(log_base)
        self.uni = np.zeros(self.V, dtype=np.float64)
        self.prev = np.zeros(self.V, dtype=np.float64)
        self.cms = np.zeros((self.n_rows, self.width), dtype=np.float64) if self.n_rows > 0 else None
        self.total_tok = 0.0
        # Frozen quantized views
        self.q_uni = None
        self.q_prev = None
        self.q_cms = None
        self.uni_scale = 1.0
        self.cms_scale = 1.0

    def fit(self, x_np: np.ndarray) -> None:
        u = x_np[:, :-1].ravel()
        v = x_np[:, 1:].ravel()
        np.add.at(self.uni, x_np.ravel(), 1.0)
        np.add.at(self.prev, u, 1.0)
        if self.cms is not None:
            for r in range(self.n_rows):
                h = hash_pair(u, v, self.width, r)
                np.add.at(self.cms[r], h, 1.0)
        self.total_tok += float(x_np.size)
        self._quantize()

    def _quant_log(self, arr: np.ndarray, bits: int) -> Tuple:
        max_q = (1 << bits) - 1
        mx = float(arr.max())
        if mx <= 0.0:
            return np.zeros_like(arr, dtype=np.uint8), 1.0
        scale = np.log1p(mx) / float(max_q)
        q = np.clip(np.rint(np.log1p(arr) / scale), 0, max_q).astype(np.uint8)
        return q, scale

    def _dequant_log(self, q: np.ndarray, scale: float) -> np.ndarray:
        return np.expm1(q.astype(np.float64) * scale)

    def _quantize(self) -> None:
        if self.dtype_mode == "uint16":
            self.q_uni = np.clip(self.uni, 0, 65535).astype(np.uint16)
            self.q_prev = np.clip(self.prev, 0, 65535).astype(np.uint16)
            if self.cms is not None:
                self.q_cms = np.clip(self.cms, 0, 65535).astype(np.uint16)
        elif self.dtype_mode in ("uint8_log", "uint4_log"):
            bits = 8 if self.dtype_mode == "uint8_log" else 4
            self.q_uni, self.uni_scale = self._quant_log(self.uni, bits)
            self.q_prev, self.prev_scale = self._quant_log(self.prev, bits)
            if self.cms is not None:
                self.q_cms, self.cms_scale = self._quant_log(self.cms, bits)
        elif self.dtype_mode == "uni_only":
            self.q_uni, self.uni_scale = self._quant_log(self.uni, 8)

    def nbytes(self) -> int:
        meta = 24  # mu_ema, var_ema, total_tok, scales, n_seqs
        if self.dtype_mode == "uni_only":
            return self.V * 1 + meta
        if self.dtype_mode == "fp32":
            return (2 * self.V + self.n_rows * self.width) * 4 + meta
        if self.dtype_mode == "uint16":
            return (2 * self.V + self.n_rows * self.width) * 2 + meta
        if self.dtype_mode == "uint8_log":
            return (2 * self.V + self.n_rows * self.width) * 1 + meta
        if self.dtype_mode == "uint4_log":
            return (2 * self.V + self.n_rows * self.width + 1) // 2 + meta
        raise ValueError(self.dtype_mode)

    def nll(self, x_np: np.ndarray) -> np.ndarray:
        if self.dtype_mode == "uni_only":
            uni = self._dequant_log(self.q_uni, self.uni_scale)
            tot = uni.sum()
            p_v = (uni[x_np] + 0.5) / (tot + 0.5 * self.V)
            return (-np.log(np.clip(p_v, 1e-12, 1.0)).mean(axis=1)).astype(np.float32)

        if self.dtype_mode == "fp32":
            uni, prev, cms = self.uni, self.prev, self.cms
        elif self.dtype_mode == "uint16":
            uni = self.q_uni.astype(np.float64)
            prev = self.q_prev.astype(np.float64)
            cms = self.q_cms.astype(np.float64)
        else:
            uni = self._dequant_log(self.q_uni, self.uni_scale)
            prev = self._dequant_log(self.q_prev, self.prev_scale)
            cms = self._dequant_log(self.q_cms, self.cms_scale)

        u = x_np[:, :-1]
        v = x_np[:, 1:]
        tot = uni.sum()
        up_v = (uni[v] + 0.5) / (tot + 0.5 * self.V)
        bi = cms[0, hash_pair(u, v, self.width, 0)]
        for r in range(1, self.n_rows):
            bi = np.minimum(bi, cms[r, hash_pair(u, v, self.width, r)])
        p_bi = (bi + self.alpha * up_v) / (prev[u] + self.alpha)
        return (-np.log(np.clip(p_bi, 1e-12, 1.0)).mean(axis=1)).astype(np.float32)


class QuantizedLogProbSketch:
    """
    Ultra-compact variant: DO NOT store prev_counts!
    Instead estimate bigram count via CMS + store uni probs in uint8 log-prob, OR
    store joint bigram probability / PMI sketch: log(P(u,v) / (P(u)P(v)))!
    Wait: for Dirichlet smoothing with total_pairs N,
      prev[u] ≈ uni[u] (exact up to 1 token per seq = 1.5%!), saving V bytes!
    """
    def __init__(self, vocab_size: int, n_rows: int = 2, width: int = 4096, alpha: float = 2.0, bits: int = 8):
        self.V = int(vocab_size)
        self.n_rows = int(n_rows)
        self.width = int(width)
        self.alpha = float(alpha)
        self.bits = int(bits)
        self.uni = np.zeros(self.V, dtype=np.float64)
        self.cms = np.zeros((self.n_rows, self.width), dtype=np.float64)
        self.q_uni = None
        self.q_cms = None
        self.uni_scale = 1.0
        self.cms_scale = 1.0

    def _ql(self, arr: np.ndarray) -> Tuple:
        mq = (1 << self.bits) - 1
        mx = float(arr.max())
        if mx <= 0.0:
            return np.zeros_like(arr, dtype=np.uint8), 1.0
        sc = np.log1p(mx) / float(mq)
        return np.clip(np.rint(np.log1p(arr) / sc), 0, mq).astype(np.uint8), sc

    def fit(self, x_np: np.ndarray) -> None:
        u = x_np[:, :-1].ravel()
        v = x_np[:, 1:].ravel()
        np.add.at(self.uni, x_np.ravel(), 1.0)
        for r in range(self.n_rows):
            np.add.at(self.cms[r], hash_pair(u, v, self.width, r), 1.0)
        self.q_uni, self.uni_scale = self._ql(self.uni)
        self.q_cms, self.cms_scale = self._ql(self.cms)

    def nbytes(self) -> int:
        elems = self.V + self.n_rows * self.width
        return (elems * self.bits + 7) // 8 + 20

    def nll(self, x_np: np.ndarray) -> np.ndarray:
        uni = np.expm1(self.q_uni.astype(np.float64) * self.uni_scale)
        cms = np.expm1(self.q_cms.astype(np.float64) * self.cms_scale)
        u = x_np[:, :-1]
        v = x_np[:, 1:]
        tot = uni.sum()
        up_v = (uni[v] + 0.5) / (tot + 0.5 * self.V)
        bi = cms[0, hash_pair(u, v, self.width, 0)]
        for r in range(1, self.n_rows):
            bi = np.minimum(bi, cms[r, hash_pair(u, v, self.width, r)])
        # prev[u] ≈ uni[u] (drop prev table completely!)
        p_bi = (bi + self.alpha * up_v) / (uni[u] + self.alpha)
        return (-np.log(np.clip(p_bi, 1e-12, 1.0)).mean(axis=1)).astype(np.float32)


class BinaryBloomSketch:
    """
    Tiny unigram (uint8 log-count) + k-hash 1-bit/2-bit bigram Bloom sketch!
    Tests whether pure bigram membership + exact unigram separates domains AND junk.
    """
    def __init__(self, vocab_size: int, n_bits: int = 32768, k_hashes: int = 3, bonus: float = 2.0):
        self.V = int(vocab_size)
        self.n_bits = int(n_bits)
        self.k = int(k_hashes)
        self.bonus = float(bonus)
        self.uni = np.zeros(self.V, dtype=np.float64)
        self.bits = np.zeros(self.n_bits, dtype=np.uint8)
        self.q_uni = None
        self.uni_scale = 1.0

    def fit(self, x_np: np.ndarray) -> None:
        u = x_np[:, :-1].ravel()
        v = x_np[:, 1:].ravel()
        np.add.at(self.uni, x_np.ravel(), 1.0)
        for r in range(self.k):
            self.bits[hash_pair(u, v, self.n_bits, r)] = 1
        mx = float(self.uni.max())
        self.uni_scale = np.log1p(mx) / 255.0
        self.q_uni = np.clip(np.rint(np.log1p(self.uni) / self.uni_scale), 0, 255).astype(np.uint8)

    def nbytes(self) -> int:
        return self.V + (self.n_bits + 7) // 8 + 16

    def nll(self, x_np: np.ndarray) -> np.ndarray:
        uni = np.expm1(self.q_uni.astype(np.float64) * self.uni_scale)
        tot = uni.sum()
        v = x_np[:, 1:]
        u = x_np[:, :-1]
        p_v = (uni[v] + 0.5) / (tot + 0.5 * self.V)
        h_uni = -np.log(np.clip(p_v, 1e-12, 1.0))
        seen = np.ones(u.shape, dtype=bool)
        for r in range(self.k):
            seen &= (self.bits[hash_pair(u, v, self.n_bits, r)] == 1)
        return (h_uni - self.bonus * seen.astype(np.float64)).mean(axis=1).astype(np.float32)


def main():
    from typing import Tuple
    b = load_or_build_real_dataset(
        cache_dir="/Volumes/Extreme SSD/bids_experiments/exp4_real_text_emb_ln/real_data_cache",
        vocab_size=2048,
        seq_len=64,
        train_per_domain=6000,
    )
    V = int(b["vocab_size"])
    tr_tok = b["train_tokens"].numpy()
    tr_dom = b["train_domains"].numpy()
    te_tok = b["test_tokens"].numpy()  # (4, 512, 65)
    au_tok = b["audit_tokens"].numpy()
    au_dom = b["audit_domains"].numpy()
    junk = au_tok[au_dom == 4, :-1]

    rng = np.random.default_rng(0)
    dom_tr = []
    for d in range(4):
        idx = np.where(tr_dom == d)[0]
        pick = rng.choice(idx, size=3840, replace=False)  # 120 * 32 seqs
        dom_tr.append(tr_tok[pick, :-1])
    dom_te = [te_tok[d, :, :-1] for d in range(4)]

    configs = [
        ("Exp6/7: H=262141 fp32", lambda: SketchEvaluator(V, 1, 262141, dtype_mode="fp32")),
        ("Single H=16381 fp32",   lambda: SketchEvaluator(V, 1, 16381, dtype_mode="fp32")),
        ("Single H=8192 u8log",   lambda: QuantizedLogProbSketch(V, 1, 8192, bits=8)),
        ("CMS2x4096 u8log",       lambda: QuantizedLogProbSketch(V, 2, 4096, bits=8)),
        ("CMS2x2048 u8log",       lambda: QuantizedLogProbSketch(V, 2, 2048, bits=8)),
        ("CMS2x4096 u4log",       lambda: QuantizedLogProbSketch(V, 2, 4096, bits=4)),
        ("CMS3x2048 u4log",       lambda: QuantizedLogProbSketch(V, 3, 2048, bits=4)),
        ("CMS2x8192 u4log",       lambda: QuantizedLogProbSketch(V, 2, 8192, bits=4)),
        ("CMS2x8192 u8log",       lambda: QuantizedLogProbSketch(V, 2, 8192, bits=8)),
        ("CMS2x2048 u4log",       lambda: QuantizedLogProbSketch(V, 2, 2048, bits=4)),
        ("UniOnly u8log",         lambda: SketchEvaluator(V, 0, 0, dtype_mode="uni_only")),
        ("Uni+Bloom32k (k=3)",    lambda: BinaryBloomSketch(V, 32768, 3, bonus=2.0)),
        ("Uni+Bloom16k (k=3)",    lambda: BinaryBloomSketch(V, 16384, 3, bonus=2.0)),
        ("Uni+Bloom8k (k=3)",     lambda: BinaryBloomSketch(V, 8192, 3, bonus=2.0)),
    ]

    print(f"{'Tracker':<24} | {'Bytes/R':>9} | {'fp32eq':>7} | {'AccRaw':>6} | {'AccExc':>6} | {'OOD_AUC':>7} | {'JunkAUC':>7} | {'Gap(OOD)':>8} | {'SQL->Py':>7} | {'ms/2k':>6}")
    print("-" * 116)
    for name, fn in configs:
        t0 = time.time()
        trs = [fn() for _ in range(4)]
        for d in range(4):
            trs[d].fit(dom_tr[d])
        # Holdout baseline mu from last 512 train seqs (Wait: use first 512 test? No, split dom_tr into 3328 fit + 512 val!)
        trs_val = [fn() for _ in range(4)]
        mus = []
        for d in range(4):
            trs_val[d].fit(dom_tr[d][:3328])
            mus.append(float(trs_val[d].nll(dom_tr[d][3328:]).mean()))
        nb = trs[0].nbytes()
        # Evaluate test matrix (4, 512, 4)
        nlls = np.stack([[trs_val[e].nll(dom_te[d]) for e in range(4)] for d in range(4)], axis=-1)  # (4, 512, 4)
        exc = nlls - np.asarray(mus)[None, None, :]
        pred_raw = nlls.argmin(axis=-1)
        pred_exc = exc.argmin(axis=-1)
        acc_raw = float(np.mean([np.mean(pred_raw[d] == d) for d in range(4)]))
        acc_exc = float(np.mean([np.mean(pred_exc[d] == d) for d in range(4)]))
        sql_to_py = int((pred_raw[3] == 1).sum())

        # OOD AUC: for each domain d vs unseen domain d'>d using min excess across 0..d
        ood_aucs = []
        gaps = []
        for d in range(3):
            in_scores = exc[d, :, : d + 1].min(axis=-1)
            ood_scores = np.concatenate([exc[dd, :, : d + 1].min(axis=-1) for dd in range(d + 1, 4)])
            y = np.concatenate([np.zeros(len(in_scores)), np.ones(len(ood_scores))])
            s = np.concatenate([in_scores, ood_scores])
            ood_aucs.append(roc_auc_score(y, s))
            gaps.append(float(ood_scores.mean() - in_scores.mean()))

        # Junk AUC: junk vs clean test across all 4 mature regions
        clean_min = np.concatenate([exc[d].min(axis=-1) for d in range(4)])
        junk_min = np.stack([trs_val[e].nll(junk) - mus[e] for e in range(4)], axis=-1).min(axis=-1)
        jy = np.concatenate([np.zeros(len(clean_min)), np.ones(len(junk_min))])
        js = np.concatenate([clean_min, junk_min])
        junk_auc = roc_auc_score(jy, js)
        dt = (time.time() - t0) * 1000.0
        print(f"{name:<24} | {nb:9,} | {nb/4:7,.0f} | {acc_raw*100:5.1f}% | {acc_exc*100:5.1f}% | {np.mean(ood_aucs):7.4f} | {junk_auc:7.4f} | {np.mean(gaps):8.2f} | {sql_to_py:4d}/512 | {dt:6.0f}")


if __name__ == "__main__":
    from typing import Tuple
    main()
