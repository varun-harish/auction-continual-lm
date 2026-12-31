"""
Self-contained multi-domain sequence dataset + shared BPE tokenizer for Data Networks experiments.

Domains (all tokenized with ONE shared BPE tokenizer, V=512):
  0: Narrative micro-stories (rich templated English prose with entities, actions, causal clauses)
  1: Mini-Python programs (functions, loops, conditionals, variable reuse, return statements)
  2: Step-by-step arithmetic & symbolic algebra derivations (exact arithmetic consistency)
  3: Structured JSON / SQL records & queries (nested records, SELECT/WHERE/GROUP BY)
  4: Junk / distractor slice (unigram-matched token-shuffled sequences drawn from domains 0-3)

Crucially, slice 4 (junk) is token-shuffled from the EXACT marginal token distribution of the
clean domains, so naive unigram/bag-of-words detectors cannot trivially separate junk from
clean data without local syntactic/order sensitivity.
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


DOMAIN_NAMES = ["stories", "python", "math", "json_sql", "junk"]


# ---------------------------------------------------------------------------
# Domain 0: Narrative micro-stories
# ---------------------------------------------------------------------------
_NAMES = [
    "Alice", "Ben", "Clara", "David", "Elena", "Felix", "Grace", "Henry",
    "Iris", "Jack", "Kira", "Leo", "Maya", "Noah", "Olive", "Paul",
    "Quinn", "Rosa", "Sam", "Tara", "Uma", "Victor", "Wendy", "Zara",
]
_PLACES = [
    "the quiet library", "the old harbor", "a sunny meadow", "the wooden cabin",
    "the corner bakery", "a misty hilltop", "the village square", "the stone bridge",
    "a small garden", "the narrow alley", "the train station", "the glass greenhouse",
]
_OBJECTS = [
    "a brass compass", "a worn notebook", "a blue lantern", "a silver key",
    "a ceramic cup", "a folded map", "a painted box", "a green scarf",
    "a pocket watch", "a wooden flute", "a glass jar", "a leather pouch",
]
_VERBS_FIND = ["found", "discovered", "noticed", "spotted", "picked up", "uncovered"]
_FEELINGS = ["curious", "relieved", "excited", "thoughtful", "careful", "hopeful", "surprised"]
_WEATHERS = [
    "Rain tapped softly on the window",
    "Morning light spilled across the floor",
    "A cool breeze drifted through the trees",
    "Clouds gathered slowly above the roof",
    "Golden sunlight warmed the quiet path",
    "Shadows stretched long across the yard",
]
_OUTCOMES = [
    "and decided to carry it safely back home before dusk.",
    "and showed it to a close friend who knew its secret.",
    "and wrote a careful note describing every small detail.",
    "and smiled because the long search was finally over.",
    "and placed it gently inside a bag for tomorrow's trip.",
    "and wondered who had left such a curious treasure behind.",
]


def _gen_story(rng: random.Random) -> str:
    parts = []
    for _ in range(3):
        p1, p2 = rng.sample(_NAMES, 2)
        place = rng.choice(_PLACES)
        obj = rng.choice(_OBJECTS)
        verb = rng.choice(_VERBS_FIND)
        feel = rng.choice(_FEELINGS)
        weather = rng.choice(_WEATHERS)
        outcome = rng.choice(_OUTCOMES)
        num = rng.randint(2, 19)
        story = (
            f"{weather}. {p1} walked to {place} with {p2} after {num} minutes. "
            f"Near the corner, {p1} {verb} {obj} hidden under a cloth. "
            f"Feeling {feel}, {p1} called {p2} over {outcome}"
        )
        parts.append(story)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Domain 1: Mini-Python code snippets
# ---------------------------------------------------------------------------
_FN_NAMES = [
    "compute_total", "filter_items", "scale_values", "count_matches",
    "merge_scores", "find_best", "normalize_list", "running_sum",
    "clip_bounds", "check_limit", "transform_row", "eval_window",
]
_VAR_NAMES = [
    "total", "count", "result", "value", "score", "limit",
    "delta", "step", "index", "weight", "offset", "bound",
]
_OPS = ["+", "-", "*"]


def _gen_python(rng: random.Random) -> str:
    blocks = []
    for _ in range(2):
        fn = rng.choice(_FN_NAMES)
        v_acc, v_item, v_lim, v_tmp = rng.sample(_VAR_NAMES, 4)
        init_val = rng.randint(0, 12)
        thresh = rng.randint(2, 25)
        factor = rng.randint(2, 9)
        op = rng.choice(_OPS)
        pattern = rng.randint(0, 2)
        if pattern == 0:
            code = (
                f"def {fn}(items, {v_lim}={thresh}):\n"
                f"    {v_acc} = {init_val}\n"
                f"    for {v_item} in items:\n"
                f"        if {v_item} > {v_lim}:\n"
                f"            {v_acc} = {v_acc} {op} ({v_item} - {v_lim})\n"
                f"        else:\n"
                f"            {v_acc} = {v_acc} + {factor}\n"
                f"    return {v_acc}\n"
            )
        elif pattern == 1:
            code = (
                f"def {fn}(values, scale={factor}):\n"
                f"    {v_acc} = []\n"
                f"    for idx, {v_item} in enumerate(values):\n"
                f"        {v_tmp} = ({v_item} * scale) + idx\n"
                f"        if {v_tmp} >= {thresh}:\n"
                f"            {v_acc}.append({v_tmp})\n"
                f"    return len({v_acc})\n"
            )
        else:
            code = (
                f"def {fn}(a, b, {v_lim}={thresh}):\n"
                f"    {v_tmp} = (a + b) * {factor}\n"
                f"    if {v_tmp} > {v_lim}:\n"
                f"        return {v_tmp} - {v_lim}\n"
                f"    return {v_tmp} + {init_val}\n"
            )
        blocks.append(code)
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Domain 2: Step-by-step arithmetic & symbolic derivations
# ---------------------------------------------------------------------------
_MATH_VARS = ["x", "y", "z", "a", "b", "c", "m", "n", "p", "q"]


def _gen_math(rng: random.Random) -> str:
    lines = []
    for _ in range(4):
        v1, v2, v3 = rng.sample(_MATH_VARS, 3)
        a = rng.randint(3, 45)
        b = rng.randint(2, 35)
        c = rng.randint(2, 15)
        mode = rng.randint(0, 2)
        if mode == 0:
            s1 = a + b
            s2 = s1 - c
            lines.append(
                f"Problem: {v1} = {a} + {b}; {v2} = {v1} - {c}. "
                f"Steps: {a} + {b} = {s1}; {s1} - {c} = {s2}. Answer: {v2} = {s2}."
            )
        elif mode == 1:
            k = rng.randint(2, 6)
            p1 = k * a
            s2 = p1 + b
            lines.append(
                f"Solve: {v1} = {k} * {a} + {b}. "
                f"Step 1: {k} * {a} = {p1}. Step 2: {p1} + {b} = {s2}. Result: {v1} = {s2}."
            )
        else:
            s1 = a + b
            s2 = s1 + c
            lines.append(
                f"Chain: {v1} = {a}, {v2} = {v1} + {b} = {s1}, "
                f"{v3} = {v2} + {c} = {s2}. Check: {s2} - {c} = {s1}."
            )
    return " ".join(lines)


# ---------------------------------------------------------------------------
# Domain 3: Structured JSON records & SQL queries
# ---------------------------------------------------------------------------
_TABLES = ["orders", "users", "events", "metrics", "items", "accounts"]
_ROLES = ["admin", "member", "guest", "editor", "viewer", "owner"]
_REGIONS = ["north", "south", "east", "west", "central"]
_STATUSES = ["active", "pending", "closed", "paused", "verified"]


def _gen_json_sql(rng: random.Random) -> str:
    chunks = []
    for _ in range(3):
        if rng.random() < 0.5:
            rec = {
                "id": rng.randint(100, 999),
                "user": rng.choice(_NAMES).lower(),
                "role": rng.choice(_ROLES),
                "region": rng.choice(_REGIONS),
                "status": rng.choice(_STATUSES),
                "score": rng.randint(10, 99),
                "count": rng.randint(1, 20),
            }
            chunks.append(json.dumps(rec, separators=(", ", ": ")))
        else:
            tbl = rng.choice(_TABLES)
            reg = rng.choice(_REGIONS)
            st = rng.choice(_STATUSES)
            lim = rng.randint(5, 50)
            min_s = rng.randint(10, 80)
            chunks.append(
                f"SELECT id, user, score FROM {tbl} "
                f"WHERE region = '{reg}' AND status = '{st}' AND score >= {min_s} "
                f"ORDER BY score DESC LIMIT {lim};"
            )
    return " ".join(chunks)


_GENERATORS = [_gen_story, _gen_python, _gen_math, _gen_json_sql]


def _generate_raw_texts(n_per_domain: int, seed: int) -> List[List[str]]:
    rng = random.Random(seed)
    return [[gen(rng) for _ in range(n_per_domain)] for gen in _GENERATORS]


def _train_shared_bpe(texts: List[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def _encode_to_chunks(
    tok: Tokenizer,
    texts: List[str],
    seq_len: int,
    n_chunks: int,
    seed: int,
) -> np.ndarray:
    """Pack tokenized documents with <eos> separators into exact (n_chunks, seq_len+1) arrays."""
    eos_id = tok.token_to_id("<eos>")
    all_ids: List[int] = []
    stride = seq_len + 1
    needed = n_chunks * stride
    rng = random.Random(seed)
    order = list(range(len(texts)))
    rng.shuffle(order)

    idx = 0
    while len(all_ids) < needed:
        if idx >= len(order):
            rng.shuffle(order)
            idx = 0
        enc = tok.encode(texts[order[idx]]).ids
        all_ids.extend(enc)
        all_ids.append(eos_id)
        idx += 1

    arr = np.asarray(all_ids[:needed], dtype=np.int64).reshape(n_chunks, stride)
    return arr


def _make_shuffled_junk(clean_chunks: np.ndarray, n_junk: int, seed: int) -> np.ndarray:
    """
    Create unigram-matched token-shuffled junk sequences from the clean domain chunks.
    Each junk sequence picks a clean sequence from one of the 4 domains and randomly
    permutes all its tokens — preserving exact unigram frequencies while destroying order.
    """
    rng = np.random.default_rng(seed)
    total_clean = clean_chunks.shape[0]
    chosen = clean_chunks[rng.integers(0, total_clean, size=n_junk)].copy()
    for i in range(n_junk):
        rng.shuffle(chosen[i])
    return chosen


def load_or_build_dataset(
    cache_dir: str,
    vocab_size: int = 512,
    seq_len: int = 64,
    train_per_domain: int = 8000,
    junk_fraction: float = 0.20,
    probe_per_domain: int = 64,
    test_per_domain: int = 512,
    audit_per_slice: int = 64,
    data_seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Build (or load cached) strictly separated train_pool, probe_val, test_eval, audit_pool.
    Also returns unigram log-probs computed strictly on train_pool for cheap surface features.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    tag = f"v{vocab_size}_T{seq_len}_tr{train_per_domain}_j{int(junk_fraction*100)}_s{data_seed}"
    pt_file = cache_path / f"dataset_{tag}.pt"
    tok_file = cache_path / f"tokenizer_{tag}.json"

    if pt_file.exists():
        return torch.load(pt_file, map_location="cpu")

    # Generate disjoint raw text pools for train / probe / test / audit
    train_texts = _generate_raw_texts(n_per_domain=max(train_per_domain // 2, 2000), seed=data_seed)
    probe_texts = _generate_raw_texts(n_per_domain=200, seed=data_seed + 1000)
    test_texts = _generate_raw_texts(n_per_domain=1000, seed=data_seed + 2000)
    audit_texts = _generate_raw_texts(n_per_domain=200, seed=data_seed + 3000)

    # Train shared BPE tokenizer strictly on train_texts
    flat_train_texts = [t for dom in train_texts for t in dom]
    tok = _train_shared_bpe(flat_train_texts, vocab_size=vocab_size)
    tok.save(str(tok_file))
    actual_vocab = tok.get_vocab_size()

    # Encode per-domain clean chunks
    tr_clean = [
        _encode_to_chunks(tok, train_texts[d], seq_len, train_per_domain, seed=data_seed + d)
        for d in range(4)
    ]
    pr_clean = [
        _encode_to_chunks(tok, probe_texts[d], seq_len, probe_per_domain, seed=data_seed + 100 + d)
        for d in range(4)
    ]
    te_clean = [
        _encode_to_chunks(tok, test_texts[d], seq_len, test_per_domain, seed=data_seed + 200 + d)
        for d in range(4)
    ]
    au_clean = [
        _encode_to_chunks(tok, audit_texts[d], seq_len, audit_per_slice, seed=data_seed + 300 + d)
        for d in range(4)
    ]

    # Build token-shuffled junk slice for train_pool and audit_pool
    all_tr_clean = np.concatenate(tr_clean, axis=0)
    n_clean_total = all_tr_clean.shape[0]
    n_junk = int(round(n_clean_total * junk_fraction / (1.0 - junk_fraction)))
    tr_junk = _make_shuffled_junk(all_tr_clean, n_junk, seed=data_seed + 999)

    all_au_clean = np.concatenate(au_clean, axis=0)
    au_junk = _make_shuffled_junk(all_au_clean, audit_per_slice, seed=data_seed + 1999)

    # Combine train_pool with ground-truth labels (labels hidden from learners; used only for Oracle & diagnostics)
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

    # Audit pool (balanced across 4 clean + 1 junk)
    au_tokens = np.concatenate(au_clean + [au_junk], axis=0)
    au_domains = np.concatenate(
        [np.full(audit_per_slice, d, dtype=np.int64) for d in range(4)]
        + [np.full(audit_per_slice, 4, dtype=np.int64)],
        axis=0,
    )

    # Static unigram negative log-prob table from train_pool (cheap surface feature)
    counts = np.bincount(tr_tokens.ravel(), minlength=actual_vocab).astype(np.float64) + 1.0
    probs = counts / counts.sum()
    unigram_nll = -np.log(probs).astype(np.float32)

    bundle = {
        "vocab_size": actual_vocab,
        "seq_len": seq_len,
        "domain_names": DOMAIN_NAMES,
        "train_tokens": torch.from_numpy(tr_tokens),       # (N_train, T+1)
        "train_domains": torch.from_numpy(tr_domains),     # (N_train,)
        "probe_tokens": torch.stack([torch.from_numpy(x) for x in pr_clean], dim=0),  # (4, P, T+1)
        "test_tokens": torch.stack([torch.from_numpy(x) for x in te_clean], dim=0),   # (4, E, T+1)
        "audit_tokens": torch.from_numpy(au_tokens),       # (5*A, T+1)
        "audit_domains": torch.from_numpy(au_domains),     # (5*A,)
        "unigram_nll": torch.from_numpy(unigram_nll),      # (V,)
    }
    torch.save(bundle, pt_file)
    return bundle


def get_target_splits(
    bundle: Dict[str, torch.Tensor],
    regime: str = "disjoint",
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """
    Build per-model (probe_val, test_eval, target_domain_weights) for three regimes:
      - 'disjoint':   model i targets 100% domain i.
      - 'overlap':    model i targets 70% domain i + 30% domain (i+1)%4.
      - 'asymmetric': models 0,1 are specialists (100% d0, 100% d1); models 2,3 are
                      generalists with uncontested substitutes (50% d0+50% d2, 50% d1+50% d3).
    """
    probe = bundle["probe_tokens"]  # (4, P, T+1)
    test = bundle["test_tokens"]    # (4, E, T+1)
    n_models = 4

    if regime == "disjoint":
        weights = np.eye(n_models, dtype=np.float32)
        return probe, test, weights

    if regime == "overlap":
        rng = np.random.default_rng(seed + 12345)
        P = probe.shape[1]
        E = test.shape[1]
        p_main = int(round(0.70 * P))
        p_sec = P - p_main
        e_main = int(round(0.70 * E))
        e_sec = E - e_main

        probe_out = []
        test_out = []
        weights = np.zeros((n_models, n_models), dtype=np.float32)
        for i in range(n_models):
            j = (i + 1) % n_models
            weights[i, i] = 0.70
            weights[i, j] = 0.30
            p_idx1 = rng.choice(P, size=p_main, replace=False)
            p_idx2 = rng.choice(P, size=p_sec, replace=False)
            probe_out.append(torch.cat([probe[i, p_idx1], probe[j, p_idx2]], dim=0))
            e_idx1 = rng.choice(E, size=e_main, replace=False)
            e_idx2 = rng.choice(E, size=e_sec, replace=False)
            test_out.append(torch.cat([test[i, e_idx1], test[j, e_idx2]], dim=0))
        return torch.stack(probe_out, dim=0), torch.stack(test_out, dim=0), weights

    if regime == "asymmetric":
        rng = np.random.default_rng(seed + 54321)
        P = probe.shape[1]
        E = test.shape[1]
        p_half = P // 2
        e_half = E // 2

        probe_out = [probe[0], probe[1]]
        test_out = [test[0], test[1]]
        weights = np.zeros((n_models, n_models), dtype=np.float32)
        weights[0, 0] = 1.0
        weights[1, 1] = 1.0
        for g_idx, (d_scarce, d_sub) in enumerate([(0, 2), (1, 3)], start=2):
            weights[g_idx, d_scarce] = 0.50
            weights[g_idx, d_sub] = 0.50
            p_i1 = rng.choice(P, size=p_half, replace=False)
            p_i2 = rng.choice(P, size=P - p_half, replace=False)
            probe_out.append(torch.cat([probe[d_scarce, p_i1], probe[d_sub, p_i2]], dim=0))
            e_i1 = rng.choice(E, size=e_half, replace=False)
            e_i2 = rng.choice(E, size=E - e_half, replace=False)
            test_out.append(torch.cat([test[d_scarce, e_i1], test[d_sub, e_i2]], dim=0))
        return torch.stack(probe_out, dim=0), torch.stack(test_out, dim=0), weights

    raise ValueError(f"Unknown regime: {regime}")
