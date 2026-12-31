"""
Comprehensive real-text diagnostic for Experiment 4 (Part B).

Measures:
  1. Decoded sample snippets from each domain (verifying cleanliness / zero leakage).
  2. Unigram entropy & pairwise unigram cosine similarity across the 4 real domains.
  3. Fixed-embedding diagonal Mahalanobis Cohen-d separation (why Exp 1/2 baseline struggles).
  4. HashedBigramTracker collision rate & 4x5 excess-NLL matrix for H=16381, 65537, 262141, Exact.
  5. Cold-start bias: in-dist bigram NLL after 64, 192, 512, 1500, 3000 seqs.
  6. OODCoherenceBuffer LOO bigram MI distributions (real domains vs junk vs mixed)
     for capacity=96, 192 and H=16381, 65537, exact.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from core.paths import results_dir
from core.continual_brain import RegionFamiliarityTracker, compute_familiarity_features
from core.density_trackers import HashedBigramTracker, OODCoherenceBuffer, _bigram_hash
from experiments.exp4_real_text_emb_ln.exp4_variants import ExactBigramTracker, _check_coherence_ext


def compute_bigram_collision_stats(seqs: np.ndarray, buckets: int, V: int) -> Dict[str, float]:
    u = seqs[:, :-1].ravel()
    v = seqs[:, 1:].ravel()
    exact_keys = u.astype(np.int64) * V + v.astype(np.int64)
    uniq_exact = np.unique(exact_keys)
    hashes = _bigram_hash(uniq_exact // V, uniq_exact % V, buckets)
    uniq_h = np.unique(hashes)
    coll_frac = 1.0 - float(len(uniq_h)) / max(1.0, float(len(uniq_exact)))
    return {
        "n_unique_bigrams": int(len(uniq_exact)),
        "n_used_buckets": int(len(uniq_h)),
        "bucket_fill_frac": float(len(uniq_h)) / float(buckets),
        "collision_frac": coll_frac,
    }


def eval_loo_mi_dist(
    seqs_pool: np.ndarray,
    V: int,
    T: int,
    capacity: int,
    n_buckets: int,
    alpha: float = 2.0,
    use_exact: bool = False,
) -> Dict[str, float]:
    """Compute per-sequence LOO bigram MI values for a single buffer snapshot."""
    buf = OODCoherenceBuffer(V, T, capacity=capacity, n_buckets=n_buckets)
    buf.add(torch.from_numpy(seqs_pool[:capacity]))
    raw = buf.buf[: buf.size]
    seqs = raw[:, :T]
    N = seqs.shape[0]
    u = seqs[:, :-1]
    v = seqs[:, 1:]
    if use_exact:
        keys = (u.astype(np.int64) * V) + v.astype(np.int64)
        tot_bi: Dict[int, float] = {}
        uk_all, uc_all = np.unique(keys, return_counts=True)
        for k, c in zip(uk_all.tolist(), uc_all.tolist()):
            tot_bi[k] = float(c)
        tot_u = np.bincount(u.ravel(), minlength=V).astype(np.float64)
        tot_v = np.bincount(v.ravel(), minlength=V).astype(np.float64)
        tot_pairs = float(N * (T - 1))
        gains = np.empty(N, dtype=np.float32)
        for i in range(N):
            su = np.bincount(u[i], minlength=V)
            sv = np.bincount(v[i], minlength=V)
            uk, uc = np.unique(keys[i], return_counts=True)
            lmap = {int(k): float(c) for k, c in zip(uk.tolist(), uc.tolist())}
            bh = np.fromiter((max(0.0, tot_bi[int(k)] - lmap[int(k)]) for k in keys[i]), dtype=np.float64, count=T - 1)
            bu = np.maximum(0.0, tot_u[u[i]] - su[u[i]])
            pv = (np.maximum(0.0, tot_v[v[i]] - sv[v[i]]) + 0.5) / (tot_pairs - float(T - 1) + 0.5 * V)
            p_bi = (bh + alpha * pv) / (bu + alpha)
            gains[i] = float(-np.log(np.clip(pv, 1e-12, 1.0)).mean() + np.log(np.clip(p_bi, 1e-12, 1.0)).mean())
    else:
        h = _bigram_hash(u, v, n_buckets)
        tot_h = np.bincount(h.ravel(), minlength=n_buckets).astype(np.float64)
        tot_u = np.bincount(u.ravel(), minlength=V).astype(np.float64)
        tot_v = np.bincount(v.ravel(), minlength=V).astype(np.float64)
        tot_pairs = float(N * (T - 1))
        gains = np.empty(N, dtype=np.float32)
        for i in range(N):
            sh = np.bincount(h[i], minlength=n_buckets)
            su = np.bincount(u[i], minlength=V)
            sv = np.bincount(v[i], minlength=V)
            bh = np.maximum(0.0, tot_h[h[i]] - sh[h[i]])
            bu = np.maximum(0.0, tot_u[u[i]] - su[u[i]])
            pv = (np.maximum(0.0, tot_v[v[i]] - sv[v[i]]) + 0.5) / (tot_pairs - float(T - 1) + 0.5 * V)
            p_bi = (bh + alpha * pv) / (bu + alpha)
            gains[i] = float(-np.log(np.clip(pv, 1e-12, 1.0)).mean() + np.log(np.clip(p_bi, 1e-12, 1.0)).mean())
    return {
        "mean": float(gains.mean()),
        "median": float(np.median(gains)),
        "p10": float(np.percentile(gains, 10)),
        "p90": float(np.percentile(gains, 90)),
        "frac_gt_0.80": float((gains > 0.80).mean()),
        "frac_gt_0.50": float((gains > 0.50).mean()),
        "frac_gt_0.30": float((gains > 0.30).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir",
        type=str,
        default=str(results_dir('exp4_real_text_emb_ln', 'real_data_cache')),
    )
    ap.add_argument("--tag", type=str, default="real_v2048_T64_tr6000_te512_j20_s42")
    ap.add_argument("--out-json", type=str, default=str(results_dir('exp4_real_text_emb_ln', 'real_text_diag.json')))
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    bundle = torch.load(cache / f"dataset_{args.tag}.pt", map_location="cpu")
    tok = Tokenizer.from_file(str(cache / f"tokenizer_{args.tag}.json"))

    V = int(bundle["vocab_size"])
    T = int(bundle["seq_len"])
    names = list(bundle["domain_names"])
    tr_tok = bundle["train_tokens"]
    tr_dom = bundle["train_domains"].numpy()
    te_tok = bundle["test_tokens"]
    au_tok = bundle["audit_tokens"]
    au_dom = bundle["audit_domains"].numpy()

    print(f"=== Real Text Diagnostic: V={V}, T={T}, domains={names} ===")
    print("\n--- Sample decoded test chunks (first 180 chars) ---")
    for d in range(4):
        txt = tok.decode(te_tok[d, 0].tolist()).replace("\n", "\\n")
        print(f"  [{names[d]:<10}]: {txt[:180]}")

    # 1. Unigram entropy & cosine similarity
    uni_dists = []
    uni_ents = []
    for d in range(4):
        idx = np.where(tr_dom == d)[0]
        c = np.bincount(tr_tok[idx].numpy().ravel(), minlength=V).astype(np.float64) + 1e-9
        p = c / c.sum()
        uni_dists.append(p)
        uni_ents.append(float(-np.sum(p * np.log(p))))
    cos_mat = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            cos_mat[i, j] = float(
                np.dot(uni_dists[i], uni_dists[j])
                / (np.linalg.norm(uni_dists[i]) * np.linalg.norm(uni_dists[j]))
            )
    print("\n--- Unigram Entropy (nats) ---")
    for d in range(4):
        print(f"  {names[d]:<10}: {uni_ents[d]:.3f} (max ln(V)={np.log(V):.3f})")
    print("--- Pairwise Unigram Cosine ---")
    print(np.round(cos_mat, 3))

    # 2. Fixed-emb diagonal Mahalanobis separation
    g = torch.Generator().manual_seed(9999)
    ref = F.normalize(torch.randn(V, 64, generator=g), dim=-1)
    idx_sets = [np.where(tr_dom == d)[0] for d in range(5)]
    trks_m = []
    for d in range(4):
        t = RegionFamiliarityTracker(4 * 64)
        feats_d = compute_familiarity_features(tr_tok[idx_sets[d][:1500], :-1], ref)
        t.update(feats_d)
        trks_m.append(t)
    z_list = []
    m_mat = np.zeros((4, 5))
    for i in range(4):
        fi = compute_familiarity_features(tr_tok[idx_sets[i][1500:2000], :-1], ref)
        di = trks_m[i].distance(fi).numpy()
        for j in range(5):
            fj = compute_familiarity_features(tr_tok[idx_sets[j][1500:2000], :-1], ref)
            dj = trks_m[i].distance(fj).numpy()
            m_mat[i, j] = float(dj.mean())
            if i != j and j < 4:
                z_list.append(float((dj.mean() - di.mean()) / np.sqrt(0.5 * (dj.std() ** 2 + di.std() ** 2) + 1e-8)))
    print(f"\n--- Diagonal Mahal Cohen-d: mean={np.mean(z_list):.2f} [{np.min(z_list):.2f}, {np.max(z_list):.2f}] ---")
    print(np.round(m_mat, 3))

    # 3. Hash collision stats across ALL 4 domains combined and per-domain
    coll_out = {}
    all_clean_sample = np.concatenate([tr_tok[idx_sets[d][:3000], :-1].numpy() for d in range(4)], axis=0)
    print("\n--- Bigram Hash Collision Stats (3000 seqs/domain) ---")
    for H in [16381, 65537, 262141]:
        st_all = compute_bigram_collision_stats(all_clean_sample, H, V)
        st_d0 = compute_bigram_collision_stats(tr_tok[idx_sets[0][:3000], :-1].numpy(), H, V)
        coll_out[str(H)] = {"all4_3k": st_all, "d0_3k": st_d0}
        print(
            f"  H={H:<6} | d0 uniq={st_d0['n_unique_bigrams']:>7} fill={st_d0['bucket_fill_frac']*100:5.1f}% coll={st_d0['collision_frac']*100:5.1f}%"
            f" | all4 uniq={st_all['n_unique_bigrams']:>7} fill={st_all['bucket_fill_frac']*100:5.1f}% coll={st_all['collision_frac']*100:5.1f}%"
        )

    # 4. Bigram tracker excess-NLL matrix + cold-start curve
    bi_out = {}
    for label, buckets, is_exact in [("H16381", 16381, False), ("H65537", 65537, False), ("H262141", 262141, False), ("Exact", 0, True)]:
        trks_b = []
        cold_curves = {}
        for d in range(4):
            tr = ExactBigramTracker(V) if is_exact else HashedBigramTracker(V, n_buckets=buckets)
            seq_d = tr_tok[idx_sets[d], :-1]
            c_pts = {}
            pos = 0
            for target_n in [64, 192, 512, 1500, 3000]:
                while pos < target_n and pos < seq_d.shape[0]:
                    tr.update(seq_d[pos : pos + 32], force_clean=True)
                    pos += 32
                te_nll = float(tr.nll(te_tok[d, :256, :-1]).mean().item())
                c_pts[str(target_n)] = {"mu_ema": round(float(tr.mu_ema), 3), "test_nll": round(te_nll, 3)}
            cold_curves[names[d]] = c_pts
            trks_b.append(tr)

        ex_mat = np.zeros((4, 5))
        std_in = []
        for i in range(4):
            di = trks_b[i].distance(te_tok[i, :, :-1]).numpy()
            std_in.append(float(di.std()))
            for j in range(4):
                ex_mat[i, j] = float(trks_b[i].distance(te_tok[j, :, :-1]).mean().item())
            ex_mat[i, 4] = float(trks_b[i].distance(au_tok[au_dom == 4, :-1]).mean().item())
        bi_out[label] = {"excess_mat": ex_mat.tolist(), "indist_std": std_in, "cold_curves": cold_curves}
        print(f"\n--- {label} Excess NLL Matrix (rows=tracker, cols=d0,d1,d2,d3,junk) [fit=3000 seqs] ---")
        print(np.round(ex_mat, 3))
        print(f"  in-dist std: {[round(x, 3) for x in std_in]}")
        if label in ("H16381", "Exact"):
            print("  cold-start (n_seqs -> test_nll / mu_ema):")
            for d in range(4):
                cs = ", ".join(f"{k}:{v['test_nll']:.2f}/{v['mu_ema']:.2f}" for k, v in cold_curves[names[d]].items())
                print(f"    {names[d]:<10}: {cs}")

    # 5. OODCoherenceBuffer LOO bigram MI distributions
    print("\n--- OODCoherenceBuffer LOO Bigram MI Distributions ---")
    mi_out = {}
    junk_pool = tr_tok[idx_sets[4][:512], :-1].numpy()
    for cap in [96, 192]:
        for label, H, is_ex in [("H16381", 16381, False), ("H262141", 262141, False), ("Exact", 16381, True)]:
            key = f"cap{cap}_{label}"
            mi_out[key] = {}
            print(f"  [{key}]")
            for d in range(4):
                st = eval_loo_mi_dist(te_tok[d, :cap, :-1].numpy(), V, T, cap, H, use_exact=is_ex)
                mi_out[key][names[d]] = st
                print(
                    f"    {names[d]:<10}: mean={st['mean']:.3f} med={st['median']:.3f} "
                    f"p10={st['p10']:.3f} p90={st['p90']:.3f} | >0.8:{st['frac_gt_0.80']*100:5.1f}% "
                    f">0.5:{st['frac_gt_0.50']*100:5.1f}% >0.3:{st['frac_gt_0.30']*100:5.1f}%"
                )
            st_j = eval_loo_mi_dist(junk_pool[:cap], V, T, cap, H, use_exact=is_ex)
            mi_out[key]["junk"] = st_j
            print(
                f"    {'junk':<10}: mean={st_j['mean']:.3f} med={st_j['median']:.3f} "
                f"p10={st_j['p10']:.3f} p90={st_j['p90']:.3f} | >0.8:{st_j['frac_gt_0.80']*100:5.1f}% "
                f">0.5:{st_j['frac_gt_0.50']*100:5.1f}% >0.3:{st_j['frac_gt_0.30']*100:5.1f}%"
            )
            # Also 50% prose + 50% junk (hardest real mixed case)
            half = cap // 2
            mixed = np.concatenate([te_tok[0, :half, :-1].numpy(), junk_pool[:half]], axis=0)
            st_mix = eval_loo_mi_dist(mixed, V, T, cap, H, use_exact=is_ex)
            mi_out[key]["mix50_prose_junk"] = st_mix
            print(
                f"    {'mix50_pj':<10}: mean={st_mix['mean']:.3f} med={st_mix['median']:.3f} "
                f"p10={st_mix['p10']:.3f} p90={st_mix['p90']:.3f} | >0.8:{st_mix['frac_gt_0.80']*100:5.1f}% "
                f">0.5:{st_mix['frac_gt_0.50']*100:5.1f}% >0.3:{st_mix['frac_gt_0.30']*100:5.1f}%"
            )

    out = {
        "vocab_size": V,
        "seq_len": T,
        "unigram_entropy": uni_ents,
        "unigram_cosine": cos_mat.tolist(),
        "mahal_cohen_d": z_list,
        "mahal_mat": m_mat.tolist(),
        "collisions": coll_out,
        "bigram": bi_out,
        "loo_mi": mi_out,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nSaved diagnostic JSON: {args.out_json}")


if __name__ == "__main__":
    main()
