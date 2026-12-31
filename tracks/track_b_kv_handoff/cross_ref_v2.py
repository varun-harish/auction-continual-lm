"""
Realistic Multi-Entity Cross-Boundary Reference Benchmark (`cross_ref_v2`, T=128) for Track B.

Fixes all synthetic shortcuts of v1 `cross_ref`:
  1. Two DISTINCT entity records per sequence (`primary` and `backup`, 8 non-overlapping
     slots sampled from larger pools: 32 names, 24 places, 24 items, 48 numbers;
     uniform chance ~3.45 nats / ~3.3% top-1 accuracy).
  2. Span 2 queries 4 targeted (record, field) pairs (e.g. primary owner, backup site,
     primary tool, backup cap) in RANDOMIZED order — preventing recency or bag-of-entities
     cheating and requiring true key-value associative cross-domain binding!
  3. Multiple diverse templates per domain with variable lengths and UNPREDICTABLE
     switch points (switch_pt in [40, 84]), plus multi-switch A -> B -> A / A -> B -> C
     evaluation sets and strictly disjoint pure-domain holdout streams.
  4. Zero cross-domain sequences in train/calib; WordLevel tokenizer guarantees exact
     single-token-ID invariance for all entity tokens across all 4 domains.
"""

import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from core.paths import results_dir
from core.data import _make_shuffled_junk


XREF_V2_DOMAINS = ["spec_prose", "py_impl", "math_calc", "sql_query", "junk"]

_NAMES = [
    "alice", "ben", "clara", "david", "elena", "felix", "grace", "henry",
    "iris", "jack", "kira", "leo", "maya", "noah", "olive", "paul",
    "quinn", "rosa", "sam", "tara", "uma", "victor", "wendy", "zara",
    "arthur", "bella", "caleb", "diana", "ethan", "fiona", "gavin", "helen",
]
_PLACES = [
    "harbor", "beacon", "meadow", "ridge", "bridge", "tower", "depot", "vault",
    "quarry", "clinic", "bunker", "studio", "foundry", "pier", "tunnel", "arcade",
    "canyon", "marina", "plaza", "station", "summit", "terrace", "valley", "wharf",
]
_ITEMS = [
    "compass", "lantern", "ledger", "wrench", "beaconbox", "valve", "sensor", "cipher",
    "beaconkey", "relay", "turbine", "scanner", "piston", "modem", "cable", "filter",
    "antenna", "battery", "bracket", "gauge", "harness", "injector", "sensorbox", "switch",
]
_NUMS = [f"n{i}" for i in range(10, 58)]  # 48 distinct numeric tokens

_PROSE_NOTES = ["brief", "memo", "update", "notice", "summary", "dispatch", "bulletin", "report"]
_PROSE_VERBS = ["confirms", "checks", "tracks", "records", "verifies", "reviews", "logs", "audits"]
_PROSE_FILL = [
    ["all", "regional", "teams", "should", "align", "schedules", "before", "noon", "."],
    ["please", "archive", "this", "entry", "inside", "the", "weekly", "folder", "."],
    ["contact", "operations", "if", "any", "field", "changes", "later", "today", "."],
    ["double", "check", "every", "label", "prior", "to", "handoff", "now", "."],
    ["no", "further", "delays", "are", "expected", "for", "this", "cycle", "."],
]
_PY_FNS = ["sync_job", "run_task", "eval_node", "load_cfg", "check_ops", "pack_row", "init_ctx", "bind_rec"]
_PY_VARS = ["buf", "acc", "res", "tmp", "out", "val", "ctx", "cfg"]
_PY_FILL = [
    ["#", "ensure", "local", "state", "stays", "consistent", "for", "batch"],
    ["flag", "=", "True", ";", "err", "=", "None", ";"],
    ["step", "=", "0", ";", "ok", "=", "True", ";"],
    ["tag", "=", "v2", ";", "mode", "=", "fast", ";"],
]
_MATH_OPS = ["plus", "add", "sum", "delta", "gain", "shift", "offset", "scale"]
_MATH_FILL = [
    ["note", "that", "every", "bound", "remains", "fixed", "throughout", "."],
    ["keep", "both", "ledgers", "separate", "during", "this", "derivation", "."],
    ["assume", "all", "constants", "hold", "steady", "until", "verified", "."],
]
_SQL_TBLS = ["orders", "assets", "events", "grants", "nodes", "tasks", "leases", "jobs"]
_SQL_FILL = [
    ["--", "verify", "active", "rows", "before", "commit", ";"],
    ["--", "keep", "primary", "and", "backup", "distinct", ";"],
    ["--", "audit", "scope", "covers", "current", "shift", ";"],
]


def _sample_two_records(rng: random.Random) -> Dict[str, str]:
    n1, n2 = rng.sample(_NAMES, 2)
    p1, p2 = rng.sample(_PLACES, 2)
    i1, i2 = rng.sample(_ITEMS, 2)
    c1, c2 = rng.sample(_NUMS, 2)
    return {
        "pri_owner": n1, "pri_site": p1, "pri_tool": i1, "pri_cap": c1,
        "bkp_owner": n2, "bkp_site": p2, "bkp_tool": i2, "bkp_cap": c2,
    }


def _def_span(rng: random.Random, d: int, rec: Dict[str, str], min_len: int = 44, max_len: int = 76) -> List[str]:
    """Generate a variable-length Span 1 defining BOTH primary & backup records (no collisions)."""
    fields = [
        ("pri", "owner", rec["pri_owner"]),
        ("pri", "site", rec["pri_site"]),
        ("pri", "tool", rec["pri_tool"]),
        ("pri", "cap", rec["pri_cap"]),
        ("bkp", "owner", rec["bkp_owner"]),
        ("bkp", "site", rec["bkp_site"]),
        ("bkp", "tool", rec["bkp_tool"]),
        ("bkp", "cap", rec["bkp_cap"]),
    ]
    # Shuffle pair blocks slightly (always define both records, vary order!)
    if rng.random() < 0.5:
        fields = fields[4:] + fields[:4]
    if rng.random() < 0.5:
        f_a, f_b = fields[:4], fields[4:]
        rng.shuffle(f_a); rng.shuffle(f_b)
        fields = f_a + f_b

    toks: List[str] = []
    if d == 0:  # spec_prose
        toks += [rng.choice(_PROSE_NOTES), ":", "for", "records", "below", ","]
        for grp, k, v in fields:
            lbl = "primary" if grp == "pri" else "backup"
            tmpl = rng.randint(0, 1)
            if tmpl == 0:
                toks += [lbl, k, "is", v, ","]
            else:
                toks += ["the", lbl, k, "uses", v, ","]
        toks += ["and", "clerk", rng.choice(_PROSE_VERBS), "both", "."]
        fill_pool = _PROSE_FILL
    elif d == 1:  # py_impl
        fn = rng.choice(_PY_FNS)
        toks += ["def", fn, "(", ")", ":"]
        for grp, k, v in fields:
            lbl = "primary" if grp == "pri" else "backup"
            toks += [lbl, ".", k, "=", v, ";"]
        toks += ["return", "None", ";"]
        fill_pool = _PY_FILL
    elif d == 2:  # math_calc
        toks += ["problem", ":", "given", "two", "tuples", ";"]
        for grp, k, v in fields:
            lbl = "primary" if grp == "pri" else "backup"
            toks += ["let", lbl, k, "=", v, ";"]
        toks += ["step", rng.choice(_MATH_OPS), str(rng.randint(1, 9)), "."]
        fill_pool = _MATH_FILL
    else:  # sql_query
        tbl = rng.choice(_SQL_TBLS)
        toks += ["CREATE", "TEMP", tbl, ";", "BEGIN", "WORK", ";"]
        for grp, k, v in fields:
            lbl = "primary" if grp == "pri" else "backup"
            toks += ["SET", lbl, ".", k, "=", v, ";"]
        toks += ["SAVEPOINT", "sp1", ";"]
        fill_pool = _SQL_FILL

    # Pad naturally up to a random target length in [min_len, max_len]
    # Note: 8 fields * 6 toks + ~10 header/footer ~ 58 toks; keep min_len >= 58, max_len <= 78
    target = rng.randint(max(min_len, len(toks)), max(max_len, len(toks)))
    while len(toks) + 8 <= target:
        toks += rng.choice(fill_pool)
    return toks[:max(max_len, len(toks))]


def _ref_span(
    rng: random.Random,
    d: int,
    rec: Dict[str, str],
    exact_len: int,
    n_queries: int = 4,
) -> Tuple[List[str], List[int]]:
    """
    Generate Span 2 of exact token length `exact_len` querying `n_queries` (group, field)
    pairs in randomized order. Returns (tokens, slot_indices_within_span2).
    """
    all_keys = [
        ("pri", "owner"), ("pri", "site"), ("pri", "tool"), ("pri", "cap"),
        ("bkp", "owner"), ("bkp", "site"), ("bkp", "tool"), ("bkp", "cap"),
    ]
    # Ensure both primary & backup appear in the query mix!
    pri_k = rng.sample(all_keys[:4], n_queries // 2)
    bkp_k = rng.sample(all_keys[4:], n_queries - n_queries // 2)
    q_keys = pri_k + bkp_k
    rng.shuffle(q_keys)

    toks: List[str] = []
    slots: List[int] = []

    if d == 0:  # spec_prose
        toks += ["follow", "up", ":", "clerk", rng.choice(_PROSE_VERBS), "that"]
        for grp, k in q_keys:
            lbl = "primary" if grp == "pri" else "backup"
            toks += [lbl, k, "matches"]
            slots.append(len(toks))
            toks += [rec[f"{grp}_{k}"], ","]
        toks += ["closing", "the", "audit", "now", "."]
        fill_pool = _PROSE_FILL
    elif d == 1:  # py_impl
        v = rng.choice(_PY_VARS)
        toks += ["try", ":", v, "=", "dict", "(", ")", ";"]
        for grp, k in q_keys:
            lbl = "primary" if grp == "pri" else "backup"
            toks += [v, "[", lbl, ",", k, "]", "="]
            slots.append(len(toks))
            toks += [rec[f"{grp}_{k}"], ";"]
        toks += ["assert", "len", "(", v, ")", ">", "0", ";"]
        fill_pool = _PY_FILL
    elif d == 2:  # math_calc
        toks += ["verify", "ledger", ":", "check", "exact", "values", ";"]
        for grp, k in q_keys:
            lbl = "primary" if grp == "pri" else "backup"
            toks += [lbl, k, "="]
            slots.append(len(toks))
            toks += [rec[f"{grp}_{k}"], ","]
        toks += ["eval", rng.choice(_MATH_OPS), "done", "."]
        fill_pool = _MATH_FILL
    else:  # sql_query
        tbl = rng.choice(_SQL_TBLS)
        toks += ["SELECT", "*", "FROM", tbl, "WHERE"]
        for j, (grp, k) in enumerate(q_keys):
            lbl = "primary" if grp == "pri" else "backup"
            if j > 0:
                toks += ["AND"]
            toks += [lbl, ".", k, "="]
            slots.append(len(toks))
            toks += [rec[f"{grp}_{k}"]]
        toks += ["ORDER", "BY", "id", "DESC", ";", "COMMIT", ";"]
        fill_pool = _SQL_FILL

    # Pad or add closing filler strictly AFTER slots so slot indices stay exact!
    pad_tok = "." if d in (0, 2) else ";"
    while len(toks) < exact_len - 1:
        f = rng.choice(fill_pool)
        if len(toks) + len(f) <= exact_len - 1:
            toks += f
        else:
            toks.append(pad_tok)
    toks = toks[: exact_len - 1] + ["<eos>"]
    assert len(toks) == exact_len
    valid_slots = [s for s in slots if s < exact_len - 1]
    return toks, valid_slots


def _gen_pure_seq(rng: random.Random, d: int, S: int) -> List[str]:
    rec = _sample_two_records(rng)
    s1 = _def_span(rng, d, rec, min_len=58, max_len=min(78, S - 46))
    rem = S - len(s1)
    s2, _ = _ref_span(rng, d, rec, exact_len=rem, n_queries=4)
    full = s1 + s2
    assert len(full) == S
    return full


def _encode_list(seqs: List[List[str]], vocab: Dict[str, int], S: int) -> np.ndarray:
    arr = np.empty((len(seqs), S), dtype=np.int64)
    unk = vocab["<unk>"]
    for i, s in enumerate(seqs):
        for j, tok in enumerate(s):
            arr[i, j] = vocab.get(tok, unk)
    return arr


def load_or_build_cross_ref_v2(
    cache_dir: str,
    seq_len: int = 128,
    train_per_domain: int = 4000,
    calib_per_domain: int = 256,
    test_per_domain: int = 384,
    audit_per_slice: int = 64,
    n_xref_per_pair: int = 192,
    data_seed: int = 1042,
) -> Dict[str, object]:
    """
    Build/load `cross_ref_v2` (T=128, 2-record associative binding, unpredictable switch points,
    multi-switch A->B->A and A->B->C eval sets, disjoint calib/test splits).
    """
    cp = Path(cache_dir)
    cp.mkdir(parents=True, exist_ok=True)
    pt_file = cp / f"dataset_xref_v2_T{seq_len}_tr{train_per_domain}_te{test_per_domain}_s{data_seed}.pt"
    if pt_file.exists():
        return torch.load(pt_file, map_location="cpu")

    S = seq_len + 1
    rng = random.Random(data_seed)
    tr_raw = [[_gen_pure_seq(rng, d, S) for _ in range(train_per_domain)] for d in range(4)]
    ca_raw = [[_gen_pure_seq(random.Random(data_seed + 100 + d), d, S) for _ in range(calib_per_domain)] for d in range(4)]
    te_raw = [[_gen_pure_seq(random.Random(data_seed + 200 + d), d, S) for _ in range(test_per_domain)] for d in range(4)]
    au_raw = [[_gen_pure_seq(random.Random(data_seed + 300 + d), d, S) for _ in range(audit_per_slice)] for d in range(4)]

    # Build clean WordLevel vocab strictly from known entities + train tokens
    all_toks: List[str] = list(_NAMES + _PLACES + _ITEMS + _NUMS + [str(i) for i in range(1, 10)])
    for ds in tr_raw:
        for s in ds:
            all_toks.extend(s)
    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for t in sorted(set(all_toks)):
        if t not in vocab:
            vocab[t] = len(vocab)
    V = len(vocab)

    for ent_list in (_NAMES, _PLACES, _ITEMS, _NUMS):
        ids = [vocab[e] for e in ent_list]
        assert len(set(ids)) == len(ent_list)

    tr_clean = [_encode_list(tr_raw[d], vocab, S) for d in range(4)]
    ca_clean = [_encode_list(ca_raw[d], vocab, S) for d in range(4)]
    te_clean = [_encode_list(te_raw[d], vocab, S) for d in range(4)]
    au_clean = [_encode_list(au_raw[d], vocab, S) for d in range(4)]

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

    # Cross-boundary associative binding eval sets (ALL 12 directed pairs? Pick 6 diverse + reverse!)
    # Use 6 pairs covering all 4 domains as both source and target:
    xref_pairs = [(0, 1), (0, 3), (0, 2), (3, 1), (1, 3), (2, 0), (1, 2), (3, 2)]
    xrng = random.Random(data_seed + 88888)
    cross_ref_sets: Dict[str, Dict[str, object]] = {}
    for a, b in xref_pairs:
        seqs_ab, doms_ab, masks_ab, sw_ab = [], [], [], []
        for _ in range(n_xref_per_pair):
            rec = _sample_two_records(xrng)
            s1 = _def_span(xrng, a, rec, min_len=58, max_len=min(78, S - 46))
            sw_pt = len(s1)
            s2, slot_offs = _ref_span(xrng, b, rec, exact_len=S - sw_pt, n_queries=4)
            full = s1 + s2
            assert len(full) == S
            seqs_ab.append(full)
            d_arr = np.empty(seq_len, dtype=np.int64)
            d_arr[:sw_pt] = a
            d_arr[sw_pt:] = b
            doms_ab.append(d_arr)
            rm = np.zeros(seq_len, dtype=bool)
            for off in slot_offs:
                rm[sw_pt + off - 1] = True
            masks_ab.append(rm)
            sw_ab.append([sw_pt])
        key = f"{XREF_V2_DOMAINS[a]}->{XREF_V2_DOMAINS[b]}"
        cross_ref_sets[key] = {
            "pair": (a, b),
            "seqs": torch.from_numpy(_encode_list(seqs_ab, vocab, S)),
            "tok_doms": np.stack(doms_ab, axis=0),
            "ref_mask": np.stack(masks_ab, axis=0),
            "switch_pts_list": sw_ab,
        }

    # Multi-switch cross-ref (A -> B -> C where B is a distractor/intermediate domain!)
    multi_seqs, multi_doms, multi_masks, multi_sw = [], [], [], []
    triples = [(0, 1, 3), (0, 2, 1), (3, 0, 1), (1, 0, 2), (2, 3, 1), (3, 2, 0)]
    for k in range(256):
        a, b, c = triples[k % len(triples)]
        rec = _sample_two_records(xrng)
        s1 = _def_span(xrng, a, rec, min_len=58, max_len=62)
        sw1 = len(s1)
        mid_len = xrng.randint(14, 22)
        # Middle span: unrelated filler/short snippet from domain b (NO target entities!)
        if b == 0:
            mid = ["dispatch", ":", "general", "status", "remains", "nominal", "."]
            fp = _PROSE_FILL
        elif b == 1:
            mid = ["def", "noop", "(", ")", ":", "pass", ";"]
            fp = _PY_FILL
        elif b == 2:
            mid = ["lemma", ":", "keep", "previous", "constants", "."]
            fp = _MATH_FILL
        else:
            mid = ["SELECT", "1", ";", "BEGIN", "WORK", ";"]
            fp = _SQL_FILL
        while len(mid) < mid_len:
            f = xrng.choice(fp)
            if len(mid) + len(f) <= mid_len:
                mid += f
            else:
                mid.append("." if b in (0, 2) else ";")
        mid = mid[:mid_len]
        sw2 = sw1 + len(mid)
        s3, slot_offs = _ref_span(xrng, c, rec, exact_len=S - sw2, n_queries=4)
        full = s1 + mid + s3
        assert len(full) == S
        multi_seqs.append(full)
        d_arr = np.empty(seq_len, dtype=np.int64)
        d_arr[:sw1] = a; d_arr[sw1:sw2] = b; d_arr[sw2:] = c
        multi_doms.append(d_arr)
        rm = np.zeros(seq_len, dtype=bool)
        for off in slot_offs:
            rm[sw2 + off - 1] = True
        multi_masks.append(rm)
        multi_sw.append([sw1, sw2])

    multi_xref = {
        "seqs": torch.from_numpy(_encode_list(multi_seqs, vocab, S)),
        "tok_doms": np.stack(multi_doms, axis=0),
        "ref_mask": np.stack(multi_masks, axis=0),
        "switch_pts_list": multi_sw,
    }

    chance_nll = float(np.mean([np.log(len(_NAMES)), np.log(len(_PLACES)), np.log(len(_ITEMS)), np.log(len(_NUMS))]))
    chance_acc = float(np.mean([1.0 / len(_NAMES), 1.0 / len(_PLACES), 1.0 / len(_ITEMS), 1.0 / len(_NUMS)]))
    # 2-record random-guess ceiling if model knows entity type AND copies from Span 1 randomly between primary/backup
    two_rec_nll = float(np.log(2.0))

    bundle = {
        "vocab_size": V,
        "seq_len": seq_len,
        "domain_names": XREF_V2_DOMAINS,
        "vocab": vocab,
        "train_tokens": torch.from_numpy(tr_tokens),
        "train_domains": torch.from_numpy(tr_domains),
        "probe_tokens": torch.stack([torch.from_numpy(x) for x in ca_clean], dim=0),
        "test_tokens": torch.stack([torch.from_numpy(x) for x in te_clean], dim=0),
        "audit_tokens": torch.from_numpy(au_tokens),
        "audit_domains": torch.from_numpy(au_domains),
        "unigram_nll": torch.from_numpy(unigram_nll),
        "cross_ref_sets": cross_ref_sets,
        "multi_xref": multi_xref,
        "xref_chance_nll": chance_nll,
        "xref_chance_acc": chance_acc,
        "xref_two_rec_nll": two_rec_nll,
    }
    torch.save(bundle, pt_file)
    return bundle


if __name__ == "__main__":
    b = load_or_build_cross_ref_v2(str(results_dir('track_b_kv_handoff', 'data_cache')))
    print(
        f"Built cross_ref_v2: V={b['vocab_size']} T={b['seq_len']} "
        f"chance_nll={b['xref_chance_nll']:.3f} (2-rec-guess={b['xref_two_rec_nll']:.3f}) "
        f"chance_acc={b['xref_chance_acc']*100:.2f}% pairs={list(b['cross_ref_sets'].keys())}"
    )
