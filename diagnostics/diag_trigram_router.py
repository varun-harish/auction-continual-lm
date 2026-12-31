"""
Fast Diagnostic 4 (~10s): Test whether a tiny frozen hashed trigram + bigram
interpolated density tracker (strictly trained on each region's own stream,
still <0.03% FLOP overhead!) crushes real_v2048 warm-stream false switches
below 1-2% with fast lag and high recall.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from core.paths import results_dir
from core.density_trackers import _bigram_hash
from diagnostics.diag_router_and_kv import _route_cusum_raw, _route_hmm_hamilton, _switch_metrics
from experiments.exp8a_span_kv_handoff.run_exp8a import load_benchmark
from experiments.exp8a_span_kv_handoff.span_kv_handoff import _per_token_tracker_scores, build_mixed_eval_suite


OUT_DIR = results_dir('track_b_kv_handoff')
SRC_DIR = results_dir('exp8a_span_kv_handoff')


def _trigram_hash(u: np.ndarray, v: np.ndarray, w: np.ndarray, n_buckets: int) -> np.ndarray:
    return (
        (u.astype(np.int64) * 1000003)
        + (v.astype(np.int64) * 9176)
        + (w.astype(np.int64) * 1315423911)
    ) % n_buckets


class SimpleNGramScorer:
    """Strictly single-domain hashed 1+2+3-gram Dirichlet-smoothed LM (zero cross-domain data)."""

    def __init__(self, vocab_size: int, n_bi: int = 262141, n_tri: int = 524287, alpha_bi: float = 2.0, alpha_tri: float = 2.0):
        self.V = vocab_size
        self.n_bi = n_bi
        self.n_tri = n_tri
        self.alpha_bi = alpha_bi
        self.alpha_tri = alpha_tri
        self.uni = np.zeros(vocab_size, dtype=np.float64)
        self.bi = np.zeros(n_bi, dtype=np.float64)
        self.tri = np.zeros(n_tri, dtype=np.float64)
        self.tot = 0.0

    def fit(self, x_np: np.ndarray) -> None:
        np.add.at(self.uni, x_np.ravel(), 1.0)
        self.tot += float(x_np.size)
        h2 = _bigram_hash(x_np[:, :-1], x_np[:, 1:], self.n_bi)
        np.add.at(self.bi, h2.ravel(), 1.0)
        h3 = _trigram_hash(x_np[:, :-2], x_np[:, 1:-1], x_np[:, 2:], self.n_tri)
        np.add.at(self.tri, h3.ravel(), 1.0)

    def scores(self, x_np: np.ndarray, order: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """Return per-token log-prob (B, T) and x[0] unigram log-prob (B,)."""
        B, T = x_np.shape
        out = np.zeros((B, T), dtype=np.float32)
        p_u0 = (self.uni[x_np[:, 0]] + 0.5) / (self.tot + 0.5 * self.V)
        u0 = np.log(np.clip(p_u0, 1e-12, 1.0)).astype(np.float32)
        # t=1: bigram
        u1, v1 = x_np[:, 0], x_np[:, 1]
        p_v1 = (self.uni[v1] + 0.5) / (self.tot + 0.5 * self.V)
        p_b1 = (self.bi[_bigram_hash(u1, v1, self.n_bi)] + self.alpha_bi * p_v1) / (self.uni[u1] + self.alpha_bi)
        out[:, 1] = np.log(np.clip(p_b1, 1e-12, 1.0)).astype(np.float32)

        u = x_np[:, :-2]
        v = x_np[:, 1:-1]
        w = x_np[:, 2:]
        p_w = (self.uni[w] + 0.5) / (self.tot + 0.5 * self.V)
        c_uv = self.bi[_bigram_hash(u, v, self.n_bi)]
        c_vw = self.bi[_bigram_hash(v, w, self.n_bi)]
        p_bi = (c_vw + self.alpha_bi * p_w) / (self.uni[v] + self.alpha_bi)
        if order == 2:
            out[:, 2:] = np.log(np.clip(p_bi, 1e-12, 1.0)).astype(np.float32)
        else:
            c_uvw = self.tri[_trigram_hash(u, v, w, self.n_tri)]
            p_tri = (c_uvw + self.alpha_tri * p_bi) / (c_uv + self.alpha_tri)
            out[:, 2:] = np.log(np.clip(p_tri, 1e-12, 1.0)).astype(np.float32)
        return out, u0


def main() -> None:
    src = SRC_DIR
    bundle, sc, tcfg, mcfg = load_benchmark("real_v2048", src)
    tr_x = bundle["train_tokens"].numpy()
    tr_d = bundle["train_domains"].numpy()
    V = int(bundle["vocab_size"])

    # Fit on 3840 seqs per domain (same volume as 120 steps * B=32!)
    ngrams = []
    for d in range(4):
        idx = np.where(tr_d == d)[0][:3840]
        ng = SimpleNGramScorer(V, alpha_bi=2.0, alpha_tri=2.0)
        ng.fit(tr_x[idx, :-1])
        ngrams.append(ng)

    # Also test using probe_tokens (CALIB) vs test_tokens (EVAL)
    dom_owner = {0: 0, 1: 1, 2: 2, 3: 3}
    for split_name, toks in [("calib_probe", bundle["probe_tokens"]), ("eval_test", bundle["test_tokens"])]:
        T = toks.shape[2] - 1
        pure_seqs = torch.cat([toks[d] for d in range(4)], dim=0)
        p_d1 = np.concatenate([np.full(toks.shape[1], d, dtype=np.int64) for d in range(4)])
        pure_doms = np.broadcast_to(p_d1[:, None], (pure_seqs.shape[0], T)).copy()
        mixed = build_mixed_eval_suite(toks, bundle["unigram_nll"], n_per_pair=48 if split_name=="calib_probe" else 64, n_inter4=128 if split_name=="calib_probe" else 192, seed=20260)
        c2_seqs = torch.cat([v["seqs"] for v in mixed["concat2"].values()], dim=0)
        c2_doms = np.concatenate([v["tok_doms"] for v in mixed["concat2"].values()], axis=0)
        i4q_seqs = mixed["inter4_quad"]["seqs"]
        i4q_doms = mixed["inter4_quad"]["tok_doms"]

        print(f"\n=== real_v2048 ({split_name}) ===")
        for order in (2, 3):
            bp = np.stack([ng.scores(pure_seqs[:, :-1].numpy(), order)[0] for ng in ngrams], axis=-1)
            up = np.stack([ng.scores(pure_seqs[:, :-1].numpy(), order)[1] for ng in ngrams], axis=-1)
            bc = np.stack([ng.scores(c2_seqs[:, :-1].numpy(), order)[0] for ng in ngrams], axis=-1)
            uc = np.stack([ng.scores(c2_seqs[:, :-1].numpy(), order)[1] for ng in ngrams], axis=-1)
            bq = np.stack([ng.scores(i4q_seqs[:, :-1].numpy(), order)[0] for ng in ngrams], axis=-1)
            uq = np.stack([ng.scores(i4q_seqs[:, :-1].numpy(), order)[1] for ng in ngrams], axis=-1)

            up_w = np.full_like(up, -1e6); up_w[np.arange(len(p_d1)), p_d1] = 0.0
            uc_w = np.full_like(uc, -1e6); uc_w[np.arange(len(c2_doms)), c2_doms[:, 0]] = 0.0
            uq_w = np.full_like(uq, -1e6); uq_w[np.arange(len(i4q_doms)), i4q_doms[:, 0]] = 0.0

            print(f"  -- Order={order} --")
            for name, fn in [
                ("cusum_k1.0_T20_inf", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 20.0, 0.0)),
                ("cusum_k1.0_T24_inf", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 24.0, 0.0)),
                ("cusum_k1.0_T28_inf", lambda b, u: _route_cusum_raw(None, b, u, 1.0, 28.0, 0.0)),
                ("cusum_k1.5_T20_inf", lambda b, u: _route_cusum_raw(None, b, u, 1.5, 20.0, 0.0)),
                ("cusum_k1.5_T24_inf", lambda b, u: _route_cusum_raw(None, b, u, 1.5, 24.0, 0.0)),
                ("cusum_k1.0_T20_c6",  lambda b, u: _route_cusum_raw(None, b, u, 1.0, 20.0, 6.0)),
                ("cusum_k1.0_T24_c8",  lambda b, u: _route_cusum_raw(None, b, u, 1.0, 24.0, 8.0)),
                ("hmm_e1e-10_t1_c0_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-10, 1.0, 0.0, 0.9)),
                ("hmm_e1e-12_t1_c0_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-12, 1.0, 0.0, 0.9)),
                ("hmm_e1e-14_t1_c0_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-14, 1.0, 0.0, 0.9)),
                ("hmm_e1e-16_t1_c0_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-16, 1.0, 0.0, 0.9)),
                ("hmm_e1e-18_t1_c0_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-18, 1.0, 0.0, 0.9)),
                ("hmm_e1e-12_t1_c8_h0.9", lambda b, u: _route_hmm_hamilton(b, u, 1e-12, 1.0, 8.0, 0.9)),
            ]:
                mpw = _switch_metrics(fn(bp, up_w), pure_doms, dom_owner, [])
                mcw = _switch_metrics(fn(bc, uc_w), c2_doms, dom_owner, [32])
                mqw = _switch_metrics(fn(bq, uq_w), i4q_doms, dom_owner, [16, 32, 48])
                mpc = _switch_metrics(fn(bp, up), pure_doms, dom_owner, [])
                print(
                    f"    {name:<23} | WARM fsw={mpw['fsw_any']*100:5.2f}% p_acc={mpw['tok_acc']*100:5.1f}% "
                    f"c2_rec={mcw['recall']*100:5.1f}% lag={mcw['lag']:4.2f} i4_acc={mqw['tok_acc']*100:5.1f}% "
                    f"| COLD p_acc={mpc['tok_acc']*100:5.1f}% p8={mpc['fsw_p8']*100:4.1f}%"
                )


if __name__ == "__main__":
    main()
