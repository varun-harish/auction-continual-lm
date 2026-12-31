"""
Compositional continual-learning benchmarks for Experiment 8B:
  1. real_v2048_comp:
       Reuses the cached Exp 4/7 real public-text dataset (V=2048, T=64:
       prose, python, math_gsm8k, sql, junk) with STRICT split separation
       (train / probe / test / audit). Builds compositional hybrid streams
       where BOTH domains co-occur inside every single 64-token context window
       (interleaved 16-token spans and paired 32-token halves).
       Primary Stage 4 recurring stream: python+sql (interleaved real workflows).
       Zero-shot eval pairs cover same-parent (math_gsm8k+sql), parent-child
       (python+sql, python+math_gsm8k), and cross-branch (prose+python,
       prose+math_gsm8k, prose+sql).
  2. comp_synth:
       Controlled multi-skill compositional benchmark (V=512, T=64) where
       Stages 0-3 teach 4 atomic skills sharing the same key/value vocab:
         0 (skill_A): deterministic key permutation perm_A + random val + marker s_A
         1 (skill_B): random key + Fib-add mod 8 val + marker s_B
         2 (skill_C): deterministic key permutation perm_C + random val + marker s_C
         3 (skill_D): random key + Fib-sub mod 8 val + marker s_D
         4 (junk)   : unigram-matched token-shuffled distractors
       Stage 4 (A o B coupled) combines Rule A (keys) AND Rule B (values) on
       the EXACT SAME triples with a true cross-token interaction term:
         v_t = (v_{t-1} + v_{t-2} + (k_t mod 4)) mod 8
       so neither pure specialist nor naive chunk switching can solve it alone.
       Zero-shot eval sets also include uncoupled A o B, uncoupled/coupled C o D,
       and cross-pair A o D.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from core.data import _make_shuffled_junk
from experiments.exp4_real_text_emb_ln.real_data import REAL_DOMAIN_NAMES, load_or_build_real_dataset


COMP_REAL_PAIRS: List[Tuple[int, int, str]] = [
    (1, 3, "python+sql"),
    (2, 3, "math_gsm8k+sql"),
    (0, 1, "prose+python"),
    (0, 2, "prose+math_gsm8k"),
    (1, 2, "python+math_gsm8k"),
    (0, 3, "prose+sql"),
]

COMP_SYNTH_DOMAIN_NAMES = ["skill_A", "skill_B", "skill_C", "skill_D", "junk"]
COMP_SYNTH_PAIR_NAMES = [
    "AoB_coupled",
    "AoB_uncoupled",
    "CoD_coupled",
    "CoD_uncoupled",
    "AoD_uncoupled",
]

# Fixed token layout for comp_synth (V=512; remaining slots unused padding)
_N_KEYS = 16
_N_VALS = 8
_KEY_BASE = 4          # 4..19
_VAL_BASE = 20         # 20..27
_MARK_BASES = [32, 36, 40, 44]  # 4 marker tokens per skill A, B, C, D
_N_MARKS = 4
_PERM_A = np.array([5, 11, 2, 14, 7, 13, 0, 9, 15, 3, 12, 6, 1, 10, 4, 8], dtype=np.int64)
_PERM_C = np.array([9, 4, 13, 0, 14, 7, 10, 2, 11, 6, 15, 3, 8, 1, 12, 5], dtype=np.int64)


def _splice_interleaved(
    pool_a: np.ndarray,
    pool_b: np.ndarray,
    n_seqs: int,
    seq_len: int,
    span_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Build (n_seqs, seq_len+1) hybrid sequences by splicing contiguous spans of length
    span_len alternating between real chunks from pool_a and pool_b.
    Every sequence randomly starts with A or B (50/50) so boundary position is unbiased.
    """
    stride = seq_len + 1
    out = np.empty((n_seqs, stride), dtype=np.int64)
    na = pool_a.shape[0]
    nb = pool_b.shape[0]
    for i in range(n_seqs):
        ia = int(rng.integers(0, na))
        ib = int(rng.integers(0, nb))
        oa = int(rng.integers(0, max(1, stride - span_len)))
        ob = int(rng.integers(0, max(1, stride - span_len)))
        use_a = bool(rng.integers(0, 2) == 0)
        pos = 0
        while pos < stride:
            take = min(span_len, stride - pos)
            if use_a:
                if oa + take > stride:
                    ia = int(rng.integers(0, na))
                    oa = 0
                out[i, pos : pos + take] = pool_a[ia, oa : oa + take]
                oa += take
            else:
                if ob + take > stride:
                    ib = int(rng.integers(0, nb))
                    ob = 0
                out[i, pos : pos + take] = pool_b[ib, ob : ob + take]
                ob += take
            pos += take
            use_a = not use_a
    return out


def build_real_comp_bundle(
    real_cache_dir: str,
    vocab_size: int = 2048,
    seq_len: int = 64,
    train_per_domain: int = 6000,
    comp_train_seqs: int = 6000,
    comp_test_seqs: int = 512,
    comp_audit_seqs: int = 64,
    primary_pair: Tuple[int, int] = (1, 3),
    interleave_span: int = 16,
    data_seed: int = 42,
) -> Dict[str, Any]:
    """
    Load the cached Exp 4/7 real public-text bundle and attach strictly split-separated
    compositional hybrid datasets (train/test/audit).
    """
    base = load_or_build_real_dataset(
        cache_dir=real_cache_dir,
        vocab_size=vocab_size,
        seq_len=seq_len,
        train_per_domain=train_per_domain,
        data_seed=data_seed,
    )
    rng = np.random.default_rng(data_seed + 88001)
    tr_tok = base["train_tokens"].numpy()
    tr_dom = base["train_domains"].numpy()
    te_tok = base["test_tokens"].numpy()      # (4, 512, 65)
    au_tok = base["audit_tokens"].numpy()
    au_dom = base["audit_domains"].numpy()

    tr_pools = [tr_tok[tr_dom == d] for d in range(4)]
    au_pools = [au_tok[au_dom == d] for d in range(4)]

    da, db = primary_pair
    comp_train = _splice_interleaved(
        tr_pools[da], tr_pools[db], comp_train_seqs, seq_len, interleave_span, rng
    )
    comp_audit = _splice_interleaved(
        au_pools[da], au_pools[db], comp_audit_seqs, seq_len, interleave_span, rng
    )

    hybrid_tests: Dict[str, torch.Tensor] = {}
    hybrid_meta: Dict[str, Dict[str, Any]] = {}
    for i, j, pname in COMP_REAL_PAIRS:
        arr_int = _splice_interleaved(te_tok[i], te_tok[j], comp_test_seqs, seq_len, interleave_span, rng)
        arr_half = _splice_interleaved(te_tok[i], te_tok[j], comp_test_seqs, seq_len, (seq_len + 1) // 2, rng)
        hybrid_tests[f"{pname}_int{interleave_span}"] = torch.from_numpy(arr_int)
        hybrid_tests[f"{pname}_half"] = torch.from_numpy(arr_half)
        hybrid_meta[f"{pname}_int{interleave_span}"] = {"d1": i, "d2": j, "pair": pname, "mode": f"int{interleave_span}"}
        hybrid_meta[f"{pname}_half"] = {"d1": i, "d2": j, "pair": pname, "mode": "half"}

    primary_name = f"{REAL_DOMAIN_NAMES[da]}+{REAL_DOMAIN_NAMES[db]}_int{interleave_span}"

    # Recompute no unigram leakage: keep base unigram_nll computed purely from pure Stages 0-3 train_tokens
    out = dict(base)
    out["comp_train_tokens"] = torch.from_numpy(comp_train)
    out["comp_test_tokens"] = hybrid_tests[primary_name]
    out["comp_audit_tokens"] = torch.from_numpy(comp_audit)
    out["comp_primary_name"] = primary_name
    out["comp_primary_pair"] = (int(da), int(db))
    out["hybrid_tests"] = hybrid_tests
    out["hybrid_meta"] = hybrid_meta
    return out


def _gen_comp_synth_seq(
    rng: np.random.Generator,
    seq_len: int,
    mode: str,
) -> np.ndarray:
    """
    Generate one (seq_len + 1,) sequence of triples [k_t, v_t, m_t].
      - 'A': k follows perm_A, v uniform, m cycles _MARK_BASES[0]
      - 'B': k uniform, v = (v_{t-1} + v_{t-2}) mod 8, m cycles _MARK_BASES[1]
      - 'C': k follows perm_C, v uniform, m cycles _MARK_BASES[2]
      - 'D': k uniform, v = (v_{t-1} - v_{t-2}) mod 8, m cycles _MARK_BASES[3]
      - 'AoB_uncoupled': k follows perm_A, v = (v_{t-1} + v_{t-2}) mod 8, m alternates A/B markers
      - 'AoB_coupled'  : k follows perm_A, v = (v_{t-1} + v_{t-2} + (k_t mod 4)) mod 8, m alternates A/B markers
      - 'CoD_uncoupled': k follows perm_C, v = (v_{t-1} - v_{t-2}) mod 8, m alternates C/D markers
      - 'CoD_coupled'  : k follows perm_C, v = (v_{t-1} - v_{t-2} + (k_t mod 4)) mod 8, m alternates C/D markers
      - 'AoD_uncoupled': k follows perm_A, v = (v_{t-1} - v_{t-2}) mod 8, m alternates A/D markers
    """
    stride = seq_len + 1
    n_triples = (stride + 2) // 3
    seq = np.empty(n_triples * 3, dtype=np.int64)

    k = int(rng.integers(0, _N_KEYS))
    v_prev2 = int(rng.integers(0, _N_VALS))
    v_prev1 = int(rng.integers(0, _N_VALS))
    m_step = int(rng.integers(0, _N_MARKS))

    for t in range(n_triples):
        if mode == "A":
            k = int(_PERM_A[k])
            v = int(rng.integers(0, _N_VALS))
            m = _MARK_BASES[0] + (m_step % _N_MARKS)
        elif mode == "B":
            k = int(rng.integers(0, _N_KEYS))
            v = (v_prev1 + v_prev2) % _N_VALS if t >= 2 else (v_prev1 if t == 1 else v_prev2)
            m = _MARK_BASES[1] + (m_step % _N_MARKS)
        elif mode == "C":
            k = int(_PERM_C[k])
            v = int(rng.integers(0, _N_VALS))
            m = _MARK_BASES[2] + (m_step % _N_MARKS)
        elif mode == "D":
            k = int(rng.integers(0, _N_KEYS))
            v = (v_prev1 - v_prev2) % _N_VALS if t >= 2 else (v_prev1 if t == 1 else v_prev2)
            m = _MARK_BASES[3] + (m_step % _N_MARKS)
        elif mode == "AoB_uncoupled":
            k = int(_PERM_A[k])
            v = (v_prev1 + v_prev2) % _N_VALS if t >= 2 else (v_prev1 if t == 1 else v_prev2)
            m = _MARK_BASES[0 if (t % 2 == 0) else 1] + ((m_step // 2) % _N_MARKS)
        elif mode == "AoB_coupled":
            k = int(_PERM_A[k])
            if t >= 2:
                v = (v_prev1 + v_prev2 + (k % 4)) % _N_VALS
            else:
                v = v_prev1 if t == 1 else v_prev2
            m = _MARK_BASES[0 if (t % 2 == 0) else 1] + ((m_step // 2) % _N_MARKS)
        elif mode == "CoD_uncoupled":
            k = int(_PERM_C[k])
            v = (v_prev1 - v_prev2) % _N_VALS if t >= 2 else (v_prev1 if t == 1 else v_prev2)
            m = _MARK_BASES[2 if (t % 2 == 0) else 3] + ((m_step // 2) % _N_MARKS)
        elif mode == "CoD_coupled":
            k = int(_PERM_C[k])
            if t >= 2:
                v = (v_prev1 - v_prev2 + (k % 4)) % _N_VALS
            else:
                v = v_prev1 if t == 1 else v_prev2
            m = _MARK_BASES[2 if (t % 2 == 0) else 3] + ((m_step // 2) % _N_MARKS)
        elif mode == "AoD_uncoupled":
            k = int(_PERM_A[k])
            v = (v_prev1 - v_prev2) % _N_VALS if t >= 2 else (v_prev1 if t == 1 else v_prev2)
            m = _MARK_BASES[0 if (t % 2 == 0) else 3] + ((m_step // 2) % _N_MARKS)
        else:
            raise ValueError(f"Unknown comp_synth mode: {mode}")

        seq[3 * t] = _KEY_BASE + k
        seq[3 * t + 1] = _VAL_BASE + v
        seq[3 * t + 2] = m

        if t >= 2:
            v_prev2, v_prev1 = v_prev1, v
        m_step += 1

    return seq[:stride]


def _gen_comp_synth_pool(mode: str, n_seqs: int, seq_len: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([_gen_comp_synth_seq(rng, seq_len, mode) for _ in range(n_seqs)], axis=0)


def load_or_build_comp_synth_dataset(
    cache_dir: str,
    vocab_size: int = 512,
    seq_len: int = 64,
    train_per_domain: int = 6000,
    comp_train_seqs: int = 6000,
    junk_fraction: float = 0.20,
    probe_per_domain: int = 64,
    test_per_domain: int = 512,
    audit_per_slice: int = 64,
    data_seed: int = 42,
) -> Dict[str, Any]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    tag = f"comp_synth_v{vocab_size}_T{seq_len}_tr{train_per_domain}_te{test_per_domain}_s{data_seed}"
    pt_file = cache_path / f"dataset_{tag}.pt"
    if pt_file.exists():
        return torch.load(pt_file, map_location="cpu")

    modes = ["A", "B", "C", "D"]
    tr_clean = [_gen_comp_synth_pool(m, train_per_domain, seq_len, data_seed + i * 10) for i, m in enumerate(modes)]
    pr_clean = [_gen_comp_synth_pool(m, probe_per_domain, seq_len, data_seed + 1000 + i * 10) for i, m in enumerate(modes)]
    te_clean = [_gen_comp_synth_pool(m, test_per_domain, seq_len, data_seed + 2000 + i * 10) for i, m in enumerate(modes)]
    au_clean = [_gen_comp_synth_pool(m, audit_per_slice, seq_len, data_seed + 3000 + i * 10) for i, m in enumerate(modes)]

    all_tr_clean = np.concatenate(tr_clean, axis=0)
    n_junk = int(round(all_tr_clean.shape[0] * junk_fraction / (1.0 - junk_fraction)))
    tr_junk = _make_shuffled_junk(all_tr_clean, n_junk, seed=data_seed + 999)
    all_au_clean = np.concatenate(au_clean, axis=0)
    au_junk = _make_shuffled_junk(all_au_clean, audit_per_slice, seed=data_seed + 1999)

    tr_tokens = np.concatenate(tr_clean + [tr_junk], axis=0)
    tr_domains = np.concatenate(
        [np.full(train_per_domain, d, dtype=np.int64) for d in range(4)]
        + [np.full(n_junk, 4, dtype=np.int64)],
        axis=0,
    )
    rng = np.random.default_rng(data_seed + 777)
    perm = rng.permutation(tr_tokens.shape[0])
    tr_tokens = tr_tokens[perm]
    tr_domains = tr_domains[perm]

    au_tokens = np.concatenate(au_clean + [au_junk], axis=0)
    au_domains = np.concatenate(
        [np.full(audit_per_slice, d, dtype=np.int64) for d in range(4)]
        + [np.full(audit_per_slice, 4, dtype=np.int64)],
        axis=0,
    )

    counts = np.bincount(tr_tokens.ravel(), minlength=vocab_size).astype(np.float64) + 1.0
    unigram_nll = -np.log(counts / counts.sum()).astype(np.float32)

    comp_train = _gen_comp_synth_pool("AoB_coupled", comp_train_seqs, seq_len, data_seed + 5000)
    comp_audit = _gen_comp_synth_pool("AoB_coupled", audit_per_slice, seq_len, data_seed + 5500)

    hybrid_tests: Dict[str, torch.Tensor] = {}
    hybrid_meta: Dict[str, Dict[str, Any]] = {}
    pair_specs = [
        ("AoB_coupled", 0, 1),
        ("AoB_uncoupled", 0, 1),
        ("CoD_coupled", 2, 3),
        ("CoD_uncoupled", 2, 3),
        ("AoD_uncoupled", 0, 3),
    ]
    for idx, (pname, d1, d2) in enumerate(pair_specs):
        arr = _gen_comp_synth_pool(pname, test_per_domain, seq_len, data_seed + 6000 + idx * 50)
        hybrid_tests[pname] = torch.from_numpy(arr)
        hybrid_meta[pname] = {"d1": d1, "d2": d2, "pair": pname, "mode": pname}

    bundle: Dict[str, Any] = {
        "vocab_size": int(vocab_size),
        "seq_len": int(seq_len),
        "domain_names": COMP_SYNTH_DOMAIN_NAMES,
        "train_tokens": torch.from_numpy(tr_tokens),
        "train_domains": torch.from_numpy(tr_domains),
        "probe_tokens": torch.stack([torch.from_numpy(x) for x in pr_clean], dim=0),
        "test_tokens": torch.stack([torch.from_numpy(x) for x in te_clean], dim=0),
        "audit_tokens": torch.from_numpy(au_tokens),
        "audit_domains": torch.from_numpy(au_domains),
        "unigram_nll": torch.from_numpy(unigram_nll),
        "comp_train_tokens": torch.from_numpy(comp_train),
        "comp_test_tokens": hybrid_tests["AoB_coupled"],
        "comp_audit_tokens": torch.from_numpy(comp_audit),
        "comp_primary_name": "AoB_coupled",
        "comp_primary_pair": (0, 1),
        "hybrid_tests": hybrid_tests,
        "hybrid_meta": hybrid_meta,
    }
    torch.save(bundle, pt_file)
    return bundle
