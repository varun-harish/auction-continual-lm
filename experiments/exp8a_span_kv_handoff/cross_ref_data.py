"""
Clean Cross-Boundary Reference Continual Benchmark (`cross_ref_v512`) for Experiment 8A.

Four strictly distinct domains trained continually with ZERO cross-domain sequences,
ZERO stage notifications, and ZERO replay, yet sharing a unified, token-ID-invariant
entity vocabulary (24 names, 16 places, 16 items, 32 numbers):

  0: spec_prose  — Prose briefs defining & repeating (name, place, item, num)
  1: py_impl     — Python functions binding & referencing (name, place, item, num)
  2: math_calc   — Ledger calculations verifying (name, place, item, num)
  3: sql_query   — SQL DDL + SELECT queries referencing (name, place, item, num)
  4: junk        — Unigram-matched token-shuffled distractors

Crucial design:
  - Uses a clean WordLevel tokenizer so EVERY entity token (name, place, item, num)
    maps to the EXACT SAME single integer token ID across all 4 domain syntaxes
    (zero BPE leading-space split confounders!).
  - During training, every sequence is 100% pure single-domain AND repeats its own
    entities within the same 64-token chunk, so each specialist region learns natural
    in-context entity copying via the shared frozen Stage-0 attention.
  - At test time, Cross-Boundary Reference prompts place the entity definitions in
    Span 1 (Domain A, tokens 0..31) and reference those EXACT entities for the FIRST
    time inside Span 2 (Domain B, tokens 32..64).
    Random chance NLL across the 4 referenced slots = ~3.05 nats (~5% top-1 acc).
    Any model unable to attend across the region handoff (isolated_kv / reset_kv)
    is mathematically trapped near chance!
"""

import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from core.paths import results_dir


CROSS_REF_DOMAINS = ["spec_prose", "py_impl", "math_calc", "sql_query", "junk"]

_NAMES = [
    "alice", "ben", "clara", "david", "elena", "felix",
    "grace", "henry", "iris", "jack", "kira", "leo",
    "maya", "noah", "olive", "paul", "quinn", "rosa",
    "sam", "tara", "uma", "victor", "wendy", "zara",
]
_PLACES = [
    "harbor", "beacon", "meadow", "ridge", "bridge", "tower",
    "depot", "vault", "quarry", "clinic", "bunker", "studio",
    "foundry", "pier", "tunnel", "arcade",
]
_ITEMS = [
    "compass", "lantern", "ledger", "wrench", "beacon_box", "valve",
    "sensor", "cipher", "beacon_key", "relay", "turbine", "scanner",
    "piston", "modem", "cable", "filter",
]
_NUMS = [str(i) for i in range(10, 42)]  # 32 numbers

# Distinct filler words per domain so HashedBigramTracker cleanly separates all 4 domains!
_PROSE_VERBS = ["reports", "confirms", "checks", "tracks", "records", "verifies"]
_PROSE_NOTES = ["brief", "memo", "update", "notice", "summary", "dispatch"]
_PY_FNS = ["sync_job", "run_task", "eval_node", "load_cfg", "check_ops", "pack_row"]
_PY_VARS = ["buf", "acc", "res", "tmp", "out", "val"]
_MATH_OPS = ["plus", "add", "sum", "delta", "gain", "shift"]
_SQL_TBLS = ["orders", "assets", "events", "grants", "nodes", "tasks"]

# Exact 32-token Span-1 definitions & exact 33-token Span-2 queries (fixed slot indices!)
# Every template produces an exact list of whitespace-separated word tokens.

def _sample_entities(rng: random.Random) -> Tuple[str, str, str, str]:
    return (
        rng.choice(_NAMES),
        rng.choice(_PLACES),
        rng.choice(_ITEMS),
        rng.choice(_NUMS),
    )


def _prose_def_32(rng: random.Random, n: str, p: str, it: str, num: str) -> List[str]:
    note = rng.choice(_PROSE_NOTES)
    verb = rng.choice(_PROSE_VERBS)
    toks = [
        note, ":", "the", "assigned", "owner", "is", n, ",",
        "the", "active", "site", "is", p, ",",
        "the", "primary", "tool", "is", it, ",",
        "and", "the", "cap", "is", num, ".",
        "please", verb, "all", "details", "now", ".",
    ]
    assert len(toks) == 32
    return toks


def _prose_ref_33(rng: random.Random, n: str, p: str, it: str, num: str) -> Tuple[List[str], List[int]]:
    verb = rng.choice(_PROSE_VERBS)
    toks = [
        "follow", "up", ":", "clerk", verb, "that", "owner", n,
        "at", "site", p, "carried", "tool", it,
        "under", "cap", num, "before", "closing", "the", "daily",
        "log", "entry", "for", "audit", "review", "with", "full",
        "sign", "off", "today", ".", "<eos>",
    ]
    assert len(toks) == 33
    return toks, [7, 10, 13, 16]


def _python_def_32(rng: random.Random, n: str, p: str, it: str, num: str) -> List[str]:
    fn = rng.choice(_PY_FNS)
    v = rng.choice(_PY_VARS)
    toks = [
        "def", fn, "(", ")", ":",
        "owner", "=", n, ";",
        "site", "=", p, ";",
        "tool", "=", it, ";",
        "cap", "=", num, ";",
        v, "=", "dict", "(", "id", "=", "1", ")", ";",
        "pass", ";",
    ]
    assert len(toks) == 32
    return toks


def _python_ref_33(rng: random.Random, n: str, p: str, it: str, num: str) -> Tuple[List[str], List[int]]:
    v = rng.choice(_PY_VARS)
    toks = [
        "try", ":",
        v, "[", "owner", "]", "=", n, ";",
        v, "[", "site", "]", "=", p, ";",
        v, "[", "tool", "]", "=", it, ";",
        v, "[", "cap", "]", "=", num, ";",
        "return", v, "<eos>",
    ]
    assert len(toks) == 33
    return toks, [7, 14, 21, 28]


def _math_def_32(rng: random.Random, n: str, p: str, it: str, num: str) -> List[str]:
    op = rng.choice(_MATH_OPS)
    k = rng.randint(1, 5)
    toks = [
        "problem", ":", "let", "owner", "=", n, ";",
        "let", "site", "=", p, ";",
        "let", "tool", "=", it, ";",
        "let", "cap", "=", num, ";",
        "step", op, str(k), "gives", "base", "=", str(k), ".",
        "now", "compute",
    ]
    assert len(toks) == 32
    return toks


def _math_ref_33(rng: random.Random, n: str, p: str, it: str, num: str) -> Tuple[List[str], List[int]]:
    op = rng.choice(_MATH_OPS)
    k = rng.randint(1, 5)
    toks = [
        "verify", "record", ":", "owner", "=", n, ",",
        "site", "=", p, ",",
        "tool", "=", it, ",",
        "and", "cap", "=", num, ";",
        "eval", op, "count", "by", str(k), "then", "write", "exact",
        "ledger", "check", "done", ".", "<eos>",
    ]
    assert len(toks) == 33
    return toks, [5, 9, 13, 18]


def _sql_def_32(rng: random.Random, n: str, p: str, it: str, num: str) -> List[str]:
    tbl = rng.choice(_SQL_TBLS)
    toks = [
        "CREATE", "SCHEMA", tbl, ";",
        "SET", "owner", "=", n, ";",
        "SET", "site", "=", p, ";",
        "SET", "tool", "=", it, ";",
        "SET", "cap", "=", num, ";",
        "BEGIN", "WORK", ";",
        "INSERT", "INTO", tbl, "NOW", ";",
    ]
    assert len(toks) == 32
    return toks


def _sql_ref_33(rng: random.Random, n: str, p: str, it: str, num: str) -> Tuple[List[str], List[int]]:
    tbl = rng.choice(_SQL_TBLS)
    toks = [
        "SELECT", "*", "FROM", tbl, "WHERE",
        "owner", "=", n, "AND",
        "site", "=", p, "AND",
        "tool", "=", it, "AND",
        "cap", ">=", num, "ORDER", "BY", "id",
        "DESC", "LIMIT", "5", ";",
        "COMMIT", "WORK", "END", "TX", ";", "<eos>",
    ]
    assert len(toks) == 33
    return toks, [7, 11, 15, 19]


_DEF_FNS = [_prose_def_32, _python_def_32, _math_def_32, _sql_def_32]
_REF_FNS = [_prose_ref_33, _python_ref_33, _math_ref_33, _sql_ref_33]


def _build_vocab(all_toks: List[str]) -> Dict[str, int]:
    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for t in sorted(set(all_toks)):
        if t not in vocab:
            vocab[t] = len(vocab)
    return vocab


def _gen_pure_domain(rng: random.Random, d: int, n_seqs: int) -> List[List[str]]:
    def_fn = _DEF_FNS[d]
    ref_fn = _REF_FNS[d]
    out = []
    for _ in range(n_seqs):
        n, p, it, num = _sample_entities(rng)
        s1 = def_fn(rng, n, p, it, num)
        s2, _ = ref_fn(rng, n, p, it, num)
        out.append(s1 + s2)
    return out


def _encode(seqs: List[List[str]], vocab: Dict[str, int]) -> np.ndarray:
    arr = np.empty((len(seqs), 65), dtype=np.int64)
    unk = vocab["<unk>"]
    for i, s in enumerate(seqs):
        for j, tok in enumerate(s):
            arr[i, j] = vocab.get(tok, unk)
    return arr


def load_or_build_cross_ref_dataset(
    cache_dir: str,
    train_per_domain: int = 4000,
    probe_per_domain: int = 64,
    test_per_domain: int = 512,
    audit_per_slice: int = 64,
    n_xref_per_pair: int = 256,
    data_seed: int = 42,
) -> Dict[str, object]:
    """
    Build or load `cross_ref` dataset bundle + exact cross-boundary reference eval sets.
    Also asserts exact token-ID invariance for every entity across all 4 domain templates.
    """
    cp = Path(cache_dir)
    cp.mkdir(parents=True, exist_ok=True)
    pt_file = cp / f"dataset_crossref_tr{train_per_domain}_te{test_per_domain}_s{data_seed}.pt"
    if pt_file.exists():
        return torch.load(pt_file, map_location="cpu")

    rng = random.Random(data_seed)
    tr_raw = [_gen_pure_domain(rng, d, train_per_domain) for d in range(4)]
    pr_raw = [_gen_pure_domain(random.Random(data_seed + 100 + d), d, probe_per_domain) for d in range(4)]
    te_raw = [_gen_pure_domain(random.Random(data_seed + 200 + d), d, test_per_domain) for d in range(4)]
    au_raw = [_gen_pure_domain(random.Random(data_seed + 300 + d), d, audit_per_slice) for d in range(4)]

    # Include extra filler tokens 1..5 explicitly
    all_toks: List[str] = list(_NAMES + _PLACES + _ITEMS + _NUMS + [str(i) for i in range(1, 6)])
    for dom_seqs in tr_raw:
        for s in dom_seqs:
            all_toks.extend(s)
    vocab = _build_vocab(all_toks)
    V = len(vocab)

    # Sanity assertion: every entity exists uniquely and matches across all 4 templates!
    for ent_list in (_NAMES, _PLACES, _ITEMS, _NUMS):
        ids = [vocab[e] for e in ent_list]
        assert len(set(ids)) == len(ent_list), f"Entity collision in vocab: {ent_list}"

    tr_clean = [_encode(tr_raw[d], vocab) for d in range(4)]
    pr_clean = [_encode(pr_raw[d], vocab) for d in range(4)]
    te_clean = [_encode(te_raw[d], vocab) for d in range(4)]
    au_clean = [_encode(au_raw[d], vocab) for d in range(4)]

    # Unigram-matched shuffled junk
    from core.data import _make_shuffled_junk
    all_tr_c = np.concatenate(tr_clean, axis=0)
    n_junk = int(round(all_tr_c.shape[0] * 0.20 / 0.80))
    tr_junk = _make_shuffled_junk(all_tr_c, n_junk, seed=data_seed + 999)
    au_junk = _make_shuffled_junk(np.concatenate(au_clean, axis=0), audit_per_slice, seed=data_seed + 1999)

    tr_tokens = np.concatenate(tr_clean + [tr_junk], axis=0)
    tr_domains = np.concatenate(
        [np.full(train_per_domain, d, dtype=np.int64) for d in range(4)]
        + [np.full(n_junk, 4, dtype=np.int64)],
        axis=0,
    )
    perm = np.random.default_rng(data_seed + 777).permutation(tr_tokens.shape[0])
    tr_tokens = tr_tokens[perm]
    tr_domains = tr_domains[perm]

    au_tokens = np.concatenate(au_clean + [au_junk], axis=0)
    au_domains = np.concatenate(
        [np.full(audit_per_slice, d, dtype=np.int64) for d in range(4)]
        + [np.full(audit_per_slice, 4, dtype=np.int64)],
        axis=0,
    )

    counts = np.bincount(tr_tokens.ravel(), minlength=V).astype(np.float64) + 1.0
    unigram_nll = -np.log(counts / counts.sum()).astype(np.float32)

    # Cross-Boundary Reference eval sets (UNSEEN entity combinations from separate RNG!)
    # Pairs: prose->python, prose->sql, prose->math, sql->python, sql->math, math->python
    xref_rng = random.Random(data_seed + 88888)
    xref_pairs = [(0, 1), (0, 3), (0, 2), (3, 1), (3, 2), (2, 1)]
    cross_ref_sets: Dict[str, Dict[str, object]] = {}
    for a, b in xref_pairs:
        seqs_ab = []
        doms_ab = []
        masks_ab = []
        for _ in range(n_xref_per_pair):
            n, p, it, num = _sample_entities(xref_rng)
            s1 = _DEF_FNS[a](xref_rng, n, p, it, num)
            s2, slot_offsets = _REF_FNS[b](xref_rng, n, p, it, num)
            full_s = s1 + s2
            assert len(full_s) == 65
            # Double-check exact token ID match across boundary!
            for off, ent in zip(slot_offsets, (n, p, it, num)):
                assert full_s[32 + off] == ent
                assert ent in s1
            seqs_ab.append(full_s)
            d_arr = np.empty(64, dtype=np.int64)
            d_arr[:32] = a
            d_arr[32:] = b
            doms_ab.append(d_arr)
            # In causal LM, y[t] = seq[t+1], so predicting seq[32 + off] happens at t = 31 + off!
            rm = np.zeros(64, dtype=bool)
            for off in slot_offsets:
                rm[31 + off] = True
            masks_ab.append(rm)
        key = f"{CROSS_REF_DOMAINS[a]}->{CROSS_REF_DOMAINS[b]}"
        cross_ref_sets[key] = {
            "pair": (a, b),
            "seqs": torch.from_numpy(_encode(seqs_ab, vocab)),
            "tok_doms": np.stack(doms_ab, axis=0),
            "ref_mask": np.stack(masks_ab, axis=0),
            "switch_pts": [32],
        }

    # Exact uniform-chance entropy across the 4 referenced entity slots
    chance_nll = float(np.mean([np.log(len(_NAMES)), np.log(len(_PLACES)), np.log(len(_ITEMS)), np.log(len(_NUMS))]))
    chance_acc = float(np.mean([1.0 / len(_NAMES), 1.0 / len(_PLACES), 1.0 / len(_ITEMS), 1.0 / len(_NUMS)]))

    bundle = {
        "vocab_size": V,
        "seq_len": 64,
        "domain_names": CROSS_REF_DOMAINS,
        "vocab": vocab,
        "train_tokens": torch.from_numpy(tr_tokens),
        "train_domains": torch.from_numpy(tr_domains),
        "probe_tokens": torch.stack([torch.from_numpy(x) for x in pr_clean], dim=0),
        "test_tokens": torch.stack([torch.from_numpy(x) for x in te_clean], dim=0),
        "audit_tokens": torch.from_numpy(au_tokens),
        "audit_domains": torch.from_numpy(au_domains),
        "unigram_nll": torch.from_numpy(unigram_nll),
        "cross_ref_sets": cross_ref_sets,
        "xref_chance_nll": chance_nll,
        "xref_chance_acc": chance_acc,
    }
    torch.save(bundle, pt_file)
    return bundle


if __name__ == "__main__":
    b = load_or_build_cross_ref_dataset(
        cache_dir=str(results_dir('exp8a_span_kv_handoff', 'data_cache'))
    )
    print(
        f"Built cross_ref dataset: V={b['vocab_size']} chance_nll={b['xref_chance_nll']:.3f} "
        f"chance_acc={b['xref_chance_acc']*100:.2f}% pairs={list(b['cross_ref_sets'].keys())}"
    )
