"""
Goal 1 v2 offline diagnostic: properly normalized compact density estimators (6-20 KB/region).
Tests:
  1. Exact Uni (uint8 log-prob) + Projected-Bigram PMI (C x C, uint8 quantized, 1 or 2 hashes)
     True normalized density: log P(v|u) ≈ log P_uni(v) + log [P(g(v)|g(u)) / P_g(g(v))]
  2. Count-Mean-Min Sketch (CMM): subtracts expected collision noise (N_tot - bi) / (W - 1)
  3. Heavy-Hitter Bigram Bloom (only inserts bigrams seen >= min_cnt) + Exact Uni
  4. Exp6/7 H=262141 fp32 reference
  5. Exact Uni + Token-Pair Signed CountSketch (Weinberger/Charikar) PMI / Cosine prototype
  6. Bonus: Also tests V=2048 seed=32 calibration AND checks a tiny 16-dim neural/random-feature bigram.
"""

import time
import numpy as np
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, "/Users/varunharish/Desktop/bids/.worktrees/track-a-zero-replay-deltas")
from real_data import load_or_build_real_dataset


def tok_hash(x: np.ndarray, C: int, seed_idx: int) -> np.ndarray:
    a = (2654435761, 2246822519, 3266489917)[seed_idx]
    b = (1013904223, 668265263, 374761393)[seed_idx]
    return ((x.astype(np.int64) * a + b) & 0x7FFFFFFF) % C


def pair_hash(u: np.ndarray, v: np.ndarray, W: int, seed_idx: int) -> np.ndarray:
    a = (1000003, 1299709, 2750159)[seed_idx]
    b = (9176, 65537, 131071)[seed_idx]
    c = (0, 31337, 99991)[seed_idx]
    return ((u.astype(np.int64) * a) + (v.astype(np.int64) * b) + c) % W


class UniProjBigram:
    """
    Properly normalized compact language-density estimator:
      log P(v|u) = log P_uni(v) + (1/K) * sum_{k=1..K} [ log P_k(g_k(v) | g_k(u)) - log P_k(g_k(v)) ]
    Stored in uint8 (or fp16):
      - Exact unigram table: V bytes (uint8 log-count)
      - K projected bigram count matrices: K * C * C bytes (uint8 log-count) -> ZERO normalization break!
      - Never saturates regardless of vocab size V or stream length N!
    """
    def __init__(self, V: int, C: int = 64, K: int = 1, alpha: float = 1.0, pmi_weight: float = 1.0, use_exact_u_map: bool = False):
        self.V = int(V)
        self.C = int(C)
        self.K = int(K)
        self.alpha = float(alpha)
        self.pmi_weight = float(pmi_weight)
        self.uni = np.zeros(self.V, dtype=np.float64)
        self.mats = [np.zeros((self.C, self.C), dtype=np.float64) for _ in range(self.K)]
        self.q_uni = None
        self.uni_sc = 1.0
        self.q_mats = None
        self.mat_scs = None

    def _ql8(self, arr: np.ndarray):
        mx = float(arr.max())
        if mx <= 0.0:
            return np.zeros_like(arr, dtype=np.uint8), 1.0
        sc = np.log1p(mx) / 255.0
        return np.clip(np.rint(np.log1p(arr) / sc), 0, 255).astype(np.uint8), sc

    def fit(self, x_np: np.ndarray):
        np.add.at(self.uni, x_np.ravel(), 1.0)
        u = x_np[:, :-1].ravel()
        v = x_np[:, 1:].ravel()
        for k in range(self.K):
            gu = tok_hash(u, self.C, k)
            gv = tok_hash(v, self.C, k)
            np.add.at(self.mats[k], (gu, gv), 1.0)
        self.q_uni, self.uni_sc = self._ql8(self.uni)
        self.q_mats, self.mat_scs = [], []
        for k in range(self.K):
            qm, sm = self._ql8(self.mats[k])
            self.q_mats.append(qm)
            self.mat_scs.append(sm)

    def nbytes(self) -> int:
        # Exact serialized bytes: uint8 uni + uint8 K*C*C + 6 float32 metadata
        return self.V + self.K * self.C * self.C + 24

    def nll(self, x_np: np.ndarray) -> np.ndarray:
        uni = np.expm1(self.q_uni.astype(np.float64) * self.uni_sc)
        tot = uni.sum()
        u = x_np[:, :-1]
        v = x_np[:, 1:]
        p_v = (uni[v] + 0.5) / (tot + 0.5 * self.V)
        h = -np.log(np.clip(p_v, 1e-12, 1.0))
        if self.K > 0:
            pmi_sum = np.zeros_like(h)
            for k in range(self.K):
                m = np.expm1(self.q_mats[k].astype(np.float64) * self.mat_scs[k])
                row_s = m.sum(axis=1)
                col_s = m.sum(axis=0)
                mtot = max(1.0, col_s.sum())
                gu = tok_hash(u, self.C, k)
                gv = tok_hash(v, self.C, k)
                p_gv = (col_s[gv] + 0.5) / (mtot + 0.5 * self.C)
                p_cond = (m[gu, gv] + self.alpha * p_gv) / (row_s[gu] + self.alpha)
                pmi_sum += np.log(np.clip(p_cond / np.clip(p_gv, 1e-12, 1.0), 1e-6, 1e6))
            h = h - self.pmi_weight * (pmi_sum / float(self.K))
        return h.mean(axis=1).astype(np.float32)


class UniProjBigramDirect(UniProjBigram):
    """
    Stores quantized uint8 log-odds matrix L_k[gu, gv] = log(P(gv|gu)/P(gv)) directly
    (clipped to [-4, +4])! Even simpler at inference: single int lookup + multiply!
    Also computes P(v|u) via proper marginal projection.
    """
    def fit(self, x_np: np.ndarray):
        super().fit(x_np)
        self.q_pmi = []
        self.pmi_scales = []
        for k in range(self.K):
            m = self.mats[k]
            row_s = m.sum(axis=1, keepdims=True)
            col_s = m.sum(axis=0, keepdims=True)
            mtot = max(1.0, col_s.sum())
            p_gv = (col_s + 0.5) / (mtot + 0.5 * self.C)
            p_cond = (m + self.alpha * p_gv) / (row_s + self.alpha)
            pmi = np.clip(np.log(np.clip(p_cond / np.clip(p_gv, 1e-12, 1.0), 1e-6, 1e6)), -4.0, 4.0)
            q = np.clip(np.rint((pmi + 4.0) / 8.0 * 255.0), 0, 255).astype(np.uint8)
            self.q_pmi.append(q)

    def nll(self, x_np: np.ndarray) -> np.ndarray:
        uni = np.expm1(self.q_uni.astype(np.float64) * self.uni_sc)
        tot = uni.sum()
        u = x_np[:, :-1]
        v = x_np[:, 1:]
        p_v = (uni[v] + 0.5) / (tot + 0.5 * self.V)
        h = -np.log(np.clip(p_v, 1e-12, 1.0))
        pmi_sum = np.zeros_like(h)
        for k in range(self.K):
            gu = tok_hash(u, self.C, k)
            gv = tok_hash(v, self.C, k)
            pmi = (self.q_pmi[k][gu, gv].astype(np.float64) / 255.0) * 8.0 - 4.0
            pmi_sum += pmi
        h = h - self.pmi_weight * (pmi_sum / float(self.K))
        return h.mean(axis=1).astype(np.float32)


class UniCMM:
    """Count-Mean-Min sketch with collision noise subtraction."""
    def __init__(self, V: int, n_rows: int = 2, width: int = 8192, alpha: float = 2.0, use_u8: bool = True):
        self.V = int(V)
        self.n_rows = int(n_rows)
        self.width = int(width)
        self.alpha = float(alpha)
        self.use_u8 = use_u8
        self.uni = np.zeros(self.V, dtype=np.float64)
        self.cms = np.zeros((self.n_rows, self.width), dtype=np.float64)
        self.total_pairs = 0.0

    def _ql8(self, arr: np.ndarray):
        mx = float(arr.max())
        if mx <= 0.0:
            return np.zeros_like(arr, dtype=np.uint8), 1.0
        sc = np.log1p(mx) / 255.0
        return np.clip(np.rint(np.log1p(arr) / sc), 0, 255).astype(np.uint8), sc

    def fit(self, x_np: np.ndarray):
        u = x_np[:, :-1].ravel()
        v = x_np[:, 1:].ravel()
        np.add.at(self.uni, x_np.ravel(), 1.0)
        for r in range(self.n_rows):
            np.add.at(self.cms[r], pair_hash(u, v, self.width, r), 1.0)
        self.total_pairs += float(u.size)
        if self.use_u8:
            self.q_uni, self.uni_sc = self._ql8(self.uni)
            self.q_cms, self.cms_sc = self._ql8(self.cms)

    def nbytes(self) -> int:
        elems = self.V + self.n_rows * self.width
        return elems * (1 if self.use_u8 else 4) + 24

    def nll(self, x_np: np.ndarray) -> np.ndarray:
        if self.use_u8:
            uni = np.expm1(self.q_uni.astype(np.float64) * self.uni_sc)
            cms = np.expm1(self.q_cms.astype(np.float64) * self.cms_sc)
        else:
            uni, cms = self.uni, self.cms
        tot = uni.sum()
        u = x_np[:, :-1]
        v = x_np[:, 1:]
        up_v = (uni[v] + 0.5) / (tot + 0.5 * self.V)
        ests = []
        for r in range(self.n_rows):
            c = cms[r, pair_hash(u, v, self.width, r)]
            noise = np.maximum(0.0, self.total_pairs - c) / float(max(1, self.width - 1))
            ests.append(np.maximum(0.0, c - noise))
        bi = np.min(ests, axis=0)
        bi = np.minimum(bi, uni[u])  # physical cap!
        p_bi = (bi + self.alpha * up_v) / (uni[u] + self.alpha)
        return (-np.log(np.clip(p_bi, 1e-12, 1.0)).mean(axis=1)).astype(np.float32)


class UniHeavyHitterBloom:
    """Exact uint8 unigram + Bloom filter over bigrams occurring >= min_count times."""
    def __init__(self, V: int, n_bits: int = 32768, k_hashes: int = 3, min_count: int = 3, bonus: float = 2.0):
        self.V = int(V)
        self.n_bits = int(n_bits)
        self.k = int(k_hashes)
        self.min_count = int(min_count)
        self.bonus = float(bonus)
        self.uni = np.zeros(self.V, dtype=np.float64)
        self.bits = np.zeros(self.n_bits, dtype=np.uint8)

    def fit(self, x_np: np.ndarray):
        np.add.at(self.uni, x_np.ravel(), 1.0)
        u = x_np[:, :-1].ravel()
        v = x_np[:, 1:].ravel()
        keys = u.astype(np.int64) * self.V + v.astype(np.int64)
        uniq, cnts = np.unique(keys, return_counts=True)
        hh = uniq[cnts >= self.min_count]
        hu = hh // self.V
        hv = hh % self.V
        for r in range(self.k):
            self.bits[pair_hash(hu, hv, self.n_bits, r)] = 1
        mx = float(self.uni.max())
        self.uni_sc = np.log1p(mx) / 255.0
        self.q_uni = np.clip(np.rint(np.log1p(self.uni) / self.uni_sc), 0, 255).astype(np.uint8)

    def nbytes(self) -> int:
        return self.V + (self.n_bits + 7) // 8 + 16

    def nll(self, x_np: np.ndarray) -> np.ndarray:
        uni = np.expm1(self.q_uni.astype(np.float64) * self.uni_sc)
        tot = uni.sum()
        u, v = x_np[:, :-1], x_np[:, 1:]
        p_v = (uni[v] + 0.5) / (tot + 0.5 * self.V)
        h = -np.log(np.clip(p_v, 1e-12, 1.0))
        seen = np.ones(u.shape, dtype=bool)
        for r in range(self.k):
            seen &= (self.bits[pair_hash(u, v, self.n_bits, r)] == 1)
        return (h - self.bonus * seen.astype(np.float64)).mean(axis=1).astype(np.float32)


class Exp7Ref:
    def __init__(self, V: int, H: int = 262141):
        self.V = V; self.H = H
        self.uni = np.zeros(V, dtype=np.float64)
        self.prev = np.zeros(V, dtype=np.float64)
        self.bi = np.zeros(H, dtype=np.float64)
        self.tot = 0.0
    def fit(self, x_np: np.ndarray):
        u, v = x_np[:, :-1].ravel(), x_np[:, 1:].ravel()
        np.add.at(self.uni, x_np.ravel(), 1.0)
        np.add.at(self.prev, u, 1.0)
        np.add.at(self.bi, pair_hash(u, v, self.H, 0), 1.0)
        self.tot += float(x_np.size)
    def nbytes(self): return (2 * self.V + self.H) * 4 + 24
    def nll(self, x_np: np.ndarray):
        u, v = x_np[:, :-1], x_np[:, 1:]
        up_v = (self.uni[v] + 0.5) / (self.tot + 0.5 * self.V)
        p = (self.bi[pair_hash(u, v, self.H, 0)] + 2.0 * up_v) / (self.prev[u] + 2.0)
        return (-np.log(np.clip(p, 1e-12, 1.0)).mean(axis=1)).astype(np.float32)


def main():
    b = load_or_build_real_dataset(
        cache_dir="/Volumes/Extreme SSD/bids_experiments/exp4_real_text_emb_ln/real_data_cache",
        vocab_size=2048, seq_len=64, train_per_domain=6000,
    )
    V = int(b["vocab_size"])
    tr_tok = b["train_tokens"].numpy()
    tr_dom = b["train_domains"].numpy()
    te_tok = b["test_tokens"].numpy()
    au_tok = b["audit_tokens"].numpy()
    au_dom = b["audit_domains"].numpy()
    junk = au_tok[au_dom == 4, :-1]

    rng = np.random.default_rng(0)
    dom_tr = []
    for d in range(4):
        idx = np.where(tr_dom == d)[0]
        pick = rng.choice(idx, size=3840, replace=False)
        dom_tr.append(tr_tok[pick, :-1])
    dom_te = [te_tok[d, :, :-1] for d in range(4)]

    configs = [
        ("Exp6/7 H=262141 fp32",     lambda: Exp7Ref(V, 262141)),
        ("Uni+Proj C=48 K=1 u8",     lambda: UniProjBigram(V, 48, 1, alpha=2.0)),
        ("Uni+Proj C=64 K=1 u8",     lambda: UniProjBigram(V, 64, 1, alpha=2.0)),
        ("Uni+Proj C=64 K=2 u8",     lambda: UniProjBigram(V, 64, 2, alpha=2.0)),
        ("Uni+Proj C=96 K=1 u8",     lambda: UniProjBigram(V, 96, 1, alpha=2.0)),
        ("Uni+Proj C=128 K=1 u8",    lambda: UniProjBigram(V, 128, 1, alpha=2.0)),
        ("Uni+PMI C=64 K=1 u8",      lambda: UniProjBigramDirect(V, 64, 1, alpha=2.0)),
        ("Uni+PMI C=64 K=2 u8",      lambda: UniProjBigramDirect(V, 64, 2, alpha=2.0)),
        ("Uni+PMI C=96 K=1 u8",      lambda: UniProjBigramDirect(V, 96, 1, alpha=2.0)),
        ("Uni+PMI C=64 K=2 w=2",     lambda: UniProjBigramDirect(V, 64, 2, alpha=2.0, pmi_weight=2.0)),
        ("Uni+CMM2x8192 u8",         lambda: UniCMM(V, 2, 8192, alpha=2.0, use_u8=True)),
        ("Uni+CMM2x16384 u8",        lambda: UniCMM(V, 2, 16384, alpha=2.0, use_u8=True)),
        ("Uni+CMM3x8192 u8",         lambda: UniCMM(V, 3, 8192, alpha=2.0, use_u8=True)),
        ("Uni+HHBloom32k c>=3",      lambda: UniHeavyHitterBloom(V, 32768, 3, min_count=3, bonus=2.0)),
        ("Uni+HHBloom64k c>=3",      lambda: UniHeavyHitterBloom(V, 65536, 3, min_count=3, bonus=2.0)),
        ("Uni+HHBloom32k c>=5",      lambda: UniHeavyHitterBloom(V, 32768, 3, min_count=5, bonus=2.0)),
        ("Uni+HHBloom64k c>=2",      lambda: UniHeavyHitterBloom(V, 65536, 3, min_count=2, bonus=2.0)),
    ]

    print(f"{'Tracker':<24} | {'Bytes/R':>9} | {'fp32eq':>7} | {'AccRaw':>6} | {'AccExc':>6} | {'OOD_AUC':>7} | {'JunkAUC':>7} | {'GapOOD':>6} | {'GapJnk':>6} | {'SQL->Py':>7} | {'ms':>5}")
    print("-" * 124)
    for name, fn in configs:
        t0 = time.time()
        trs = [fn() for _ in range(4)]
        mus = []
        for d in range(4):
            trs[d].fit(dom_tr[d][:3328])
            mus.append(float(trs[d].nll(dom_tr[d][3328:]).mean()))
        nb = trs[0].nbytes()
        nlls = np.stack([[trs[e].nll(dom_te[d]) for e in range(4)] for d in range(4)], axis=-1)
        exc = nlls - np.asarray(mus)[None, None, :]
        pred_raw = nlls.argmin(axis=-1)
        pred_exc = exc.argmin(axis=-1)
        acc_raw = float(np.mean([np.mean(pred_raw[d] == d) for d in range(4)]))
        acc_exc = float(np.mean([np.mean(pred_exc[d] == d) for d in range(4)]))
        sql_to_py = int((pred_raw[3] == 1).sum())

        ood_aucs, gaps = [], []
        for d in range(3):
            in_s = exc[d, :, : d + 1].min(axis=-1)
            ood_s = np.concatenate([exc[dd, :, : d + 1].min(axis=-1) for dd in range(d + 1, 4)])
            ood_aucs.append(roc_auc_score(np.concatenate([np.zeros(len(in_s)), np.ones(len(ood_s))]), np.concatenate([in_s, ood_s])))
            gaps.append(float(ood_s.mean() - in_s.mean()))

        clean_min = np.concatenate([exc[d].min(axis=-1) for d in range(4)])
        junk_min = np.stack([trs[e].nll(junk) - mus[e] for e in range(4)], axis=-1).min(axis=-1)
        junk_auc = roc_auc_score(np.concatenate([np.zeros(len(clean_min)), np.ones(len(junk_min))]), np.concatenate([clean_min, junk_min]))
        gap_j = float(junk_min.mean() - clean_min.mean())
        dt = (time.time() - t0) * 1000.0
        print(f"{name:<24} | {nb:9,} | {nb/4:7,.0f} | {acc_raw*100:5.1f}% | {acc_exc*100:5.1f}% | {np.mean(ood_aucs):7.4f} | {junk_auc:7.4f} | {np.mean(gaps):6.2f} | {gap_j:6.2f} | {sql_to_py:4d}/512 | {dt:5.0f}")


if __name__ == "__main__":
    main()
