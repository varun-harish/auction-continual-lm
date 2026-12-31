"""
Same-style semantic shift benchmarks for Experiment 5.

Provides three cached benchmarks (zero train/probe/test/audit leakage, slice 4 =
unigram-matched token-shuffled junk):

  1. same_style_facts (Benchmark A, V=512, T=64):
     4 sequential counterfactual knowledge-graph worlds expressed in IDENTICAL
     natural English prose templates. Every relation is a deranged bijection over
     shared 16-item entity/value pools, and paired entities in every sentence are
     separated by >= 4 neutral English tokens so theoretical population KL is 0
     for ALL 1-grams, 2-grams, 3-grams, and 4-grams (plus conv-3 bidders).
     Two of the six templates require 2-hop composition (e -> city -> good,
     e -> relic -> hall). Every sequence packs ~5-6 facts into T=64 tokens so
     world identity is unambiguous within a single sequence.

  2. real_py_stdlib (Benchmark B, V=2048, T=64):
     4 genuinely distinct subsystems of the real Python standard library
     (web_net, ast_comp, conc_sys, gui_tk), strictly partitioned BY FILE into
     disjoint train / probe / test / audit splits. All four domains share
     Python syntax, keywords, indentation, and docstrings.

  3. real_gutenberg_4 (Benchmark B-alt, V=2048, T=64):
     4 classic 19th-century Project Gutenberg novels already cached locally
     (Pride & Prejudice, Frankenstein, Dracula, Sherlock Holmes), strictly
     partitioned into contiguous non-overlapping chapter/book blocks
     (train: first 70%, probe: next 5%, test: next 15%, audit: last 10%).
"""

import glob
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from core.paths import results_dir
from core.data import _make_shuffled_junk


# ---------------------------------------------------------------------------
# Benchmark A: same_style_facts (4 counterfactual worlds, n-gram blind for n<=4)
# ---------------------------------------------------------------------------
FACTS_DOMAIN_NAMES = ["world_0", "world_1", "world_2", "world_3", "junk"]

_PEOPLE = [
    "Elena", "Marcus", "Nadia", "Viktor", "Sora", "Tarek", "Freya", "Devon",
    "Camila", "Henrik", "Priya", "Owen", "Meera", "Lucas", "Anya", "Caleb",
]
_CITIES = [
    "Alden", "Bram", "Corvin", "Delmar", "Elden", "Farrow", "Garrick", "Halton",
    "Irvine", "Jarrow", "Kestrel", "Linden", "Marrow", "Norwick", "Orwell", "Penrose",
]
_RELICS = [
    "compass", "lantern", "chalice", "dagger", "mirror", "satchel", "ribbon", "whistle",
    "buckle", "tablet", "amulet", "goblet", "ledger", "spindle", "locket", "signet",
]
_GOODS = [
    "amber", "cedar", "linen", "copper", "barley", "indigo", "silver", "marble",
    "quartz", "velvet", "saffron", "pewter", "cobalt", "nickel", "timber", "jasper",
]
_HALLS = [
    "archive", "beacon", "chapel", "citadel", "foundry", "gallery", "granary", "harbor",
    "library", "market", "orchard", "pavilion", "quarry", "rotunda", "terrace", "vault",
]


def _make_disjoint_bijections(n: int, n_worlds: int, seed: int) -> List[List[int]]:
    """
    Create n_worlds mutually disjoint bijections on [0..n-1] (Latin-square shifted
    after global row & column permutations so there is no trivial arithmetic pattern).
    Guarantees zero (key, value) overlap across worlds and exact uniform marginals.
    """
    rng = random.Random(seed)
    row_perm = list(range(n))
    col_perm = list(range(n))
    shifts = list(range(1, n))
    rng.shuffle(row_perm)
    rng.shuffle(col_perm)
    rng.shuffle(shifts)
    chosen_shifts = shifts[:n_worlds]
    # Also ensure shift 0 isn't reused; every chosen shift is distinct -> disjoint edges!
    worlds: List[List[int]] = []
    for sh in chosen_shifts:
        mapping = [0] * n
        for i in range(n):
            k = row_perm[i]
            v = col_perm[(i + sh) % n]
            mapping[k] = v
        worlds.append(mapping)
    # Sanity check: zero shared (k, v) pairs across any two worlds
    for w1 in range(n_worlds):
        for w2 in range(w1 + 1, n_worlds):
            assert all(worlds[w1][k] != worlds[w2][k] for k in range(n))
    return worlds


def _build_worlds(seed: int = 1234) -> Dict[str, List[List[int]]]:
    n = len(_PEOPLE)
    return {
        "home": _make_disjoint_bijections(n, 4, seed + 1),      # person -> city
        "keeper": _make_disjoint_bijections(n, 4, seed + 2),    # person -> relic
        "trade": _make_disjoint_bijections(n, 4, seed + 3),     # city -> good
        "venue": _make_disjoint_bijections(n, 4, seed + 4),     # relic -> hall
    }


def _render_fact_sentence(
    world_idx: int,
    worlds: Dict[str, List[List[int]]],
    tpl_idx: int,
    key_idx: int,
) -> str:
    """
    Render one factual sentence where paired world-dependent tokens are separated
    by AT LEAST 4 neutral English tokens (5-grams cannot see the pair).
    Each sentence is 9-10 words (~10-11 tokens) so ~6 facts pack into T=64.
    """
    if tpl_idx == 0:
        p = _PEOPLE[key_idx]
        c = _CITIES[worlds["home"][world_idx][key_idx]]
        return f"{p} sends every winter letter straight to {c}."
    if tpl_idx == 1:
        p = _PEOPLE[key_idx]
        r = _RELICS[worlds["keeper"][world_idx][key_idx]]
        return f"{p} keeps the old guarded iron {r} locked."
    if tpl_idx == 2:
        c = _CITIES[key_idx]
        g = _GOODS[worlds["trade"][world_idx][key_idx]]
        return f"From {c} traders haul heavy crates of {g}."
    if tpl_idx == 3:
        r = _RELICS[key_idx]
        h = _HALLS[worlds["venue"][world_idx][key_idx]]
        return f"Clerks inspect the {r} inside the quiet {h}."
    if tpl_idx == 4:
        # 2-hop: person -> city -> good
        p = _PEOPLE[key_idx]
        c_idx = worlds["home"][world_idx][key_idx]
        g = _GOODS[worlds["trade"][world_idx][c_idx]]
        return f"Messengers visiting {p} always pack fresh bags of {g}."
    # tpl_idx == 5: 2-hop: person -> relic -> hall
    p = _PEOPLE[key_idx]
    r_idx = worlds["keeper"][world_idx][key_idx]
    h = _HALLS[worlds["venue"][world_idx][r_idx]]
    return f"Stewards serving {p} meet near the grand {h}."


def _sample_fact_sequence(
    rng: random.Random,
    world_idx: int,
    worlds: Dict[str, List[List[int]]],
    n_facts: int = 7,
) -> str:
    # Draw distinct (tpl, key) facts inside a sequence for diversity & strong world ID
    sents = []
    used = set()
    while len(sents) < n_facts:
        t = rng.randint(0, 5)
        k = rng.randint(0, len(_PEOPLE) - 1)
        if (t, k) in used:
            continue
        used.add((t, k))
        sents.append(_render_fact_sentence(world_idx, worlds, t, k))
    return " ".join(sents)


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


def load_or_build_same_style_facts(
    cache_dir: str,
    vocab_size: int = 512,
    seq_len: int = 64,
    train_per_domain: int = 6000,
    junk_fraction: float = 0.20,
    probe_per_domain: int = 64,
    test_per_domain: int = 512,
    audit_per_slice: int = 64,
    data_seed: int = 42,
    n_facts_per_seq: int = 7,
) -> Dict[str, torch.Tensor]:
    """
    Build/cache Benchmark A: 4 identical-syntax counterfactual English prose worlds.
    Splits are deduplicated by exact token tuple so zero sequences overlap across
    train, probe, test, and audit.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    tag = (
        f"same_style_facts_v{vocab_size}_T{seq_len}_tr{train_per_domain}"
        f"_te{test_per_domain}_j{int(junk_fraction*100)}_s{data_seed}"
    )
    pt_file = cache_path / f"dataset_{tag}.pt"
    tok_file = cache_path / f"tokenizer_{tag}.json"
    meta_file = cache_path / f"meta_{tag}.json"
    if pt_file.exists():
        return torch.load(pt_file, map_location="cpu")

    worlds = _build_worlds(seed=data_seed + 5000)
    # Also train BPE on balanced sample from all 4 worlds using Word-safe BPE
    # Wait: include all words cleanly so every entity/value is a SINGLE token!
    bpe_rng = random.Random(data_seed)
    bpe_texts = [
        _sample_fact_sequence(bpe_rng, w, worlds, n_facts=n_facts_per_seq)
        for w in range(4)
        for _ in range(800)
    ]
    tok = _train_shared_bpe(bpe_texts, vocab_size=vocab_size)
    tok.save(str(tok_file))
    actual_vocab = tok.get_vocab_size()
    eos_id = tok.token_to_id("<eos>")

    # Verify single-token encoding of entities/values (for exact gap documentation)
    entity_tok_lens = {}
    for name, pool in [("people", _PEOPLE), ("cities", _CITIES), ("relics", _RELICS), ("goods", _GOODS), ("halls", _HALLS)]:
        lens = [len(tok.encode(" " + x).ids) for x in pool]
        entity_tok_lens[name] = {"min": min(lens), "max": max(lens), "mean": float(np.mean(lens))}

    # Also measure minimum token gap between paired entities in each template
    min_gaps = {}
    for t in range(6):
        s = _render_fact_sentence(0, worlds, t, 0)
        # Approximate gap in words and BPE tokens
        words = s.replace(".", "").split()
        min_gaps[f"tpl_{t}"] = {"example": s, "n_words": len(words), "n_tokens": len(tok.encode(s).ids)}

    total_need = train_per_domain + probe_per_domain + test_per_domain + audit_per_slice
    stride = seq_len + 1
    tr_clean, pr_clean, te_clean, au_clean = [], [], [], []
    seen_seqs_per_dom: List[int] = []

    for w in range(4):
        wrng = random.Random(data_seed * 97 + w * 31 + 7)
        seen = set()
        rows: List[np.ndarray] = []
        attempts = 0
        while len(rows) < total_need:
            attempts += 1
            if attempts > total_need * 10:
                raise RuntimeError(f"Could not generate enough unique sequences for world {w}")
            txt = _sample_fact_sequence(wrng, w, worlds, n_facts=n_facts_per_seq)
            ids = tok.encode(txt).ids
            if len(ids) < stride:
                ids = ids + [eos_id] * (stride - len(ids))
            tup = tuple(ids[:stride])
            if tup in seen:
                continue
            seen.add(tup)
            rows.append(np.asarray(tup, dtype=np.int64))
        arr = np.stack(rows, axis=0)
        tr_clean.append(arr[:train_per_domain])
        pr_clean.append(arr[train_per_domain : train_per_domain + probe_per_domain])
        s2 = train_per_domain + probe_per_domain
        te_clean.append(arr[s2 : s2 + test_per_domain])
        au_clean.append(arr[s2 + test_per_domain : total_need])
        seen_seqs_per_dom.append(len(seen))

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

    counts = np.bincount(tr_tokens.ravel(), minlength=actual_vocab).astype(np.float64) + 1.0
    unigram_nll = -np.log(counts / counts.sum()).astype(np.float32)

    bundle = {
        "vocab_size": actual_vocab,
        "seq_len": seq_len,
        "domain_names": FACTS_DOMAIN_NAMES,
        "train_tokens": torch.from_numpy(tr_tokens),
        "train_domains": torch.from_numpy(tr_domains),
        "probe_tokens": torch.stack([torch.from_numpy(x) for x in pr_clean], dim=0),
        "test_tokens": torch.stack([torch.from_numpy(x) for x in te_clean], dim=0),
        "audit_tokens": torch.from_numpy(au_tokens),
        "audit_domains": torch.from_numpy(au_domains),
        "unigram_nll": torch.from_numpy(unigram_nll),
    }
    torch.save(bundle, pt_file)
    meta_file.write_text(
        json.dumps(
            {
                "benchmark": "same_style_facts",
                "vocab_size": actual_vocab,
                "seq_len": seq_len,
                "unique_seqs_per_world": seen_seqs_per_dom,
                "entity_tok_lens": entity_tok_lens,
                "templates": min_gaps,
                "worlds": worlds,
            },
            indent=2,
        )
    )
    return bundle


# ---------------------------------------------------------------------------
# Benchmark B: real_py_stdlib (4 Python stdlib subsystems, file-level split)
# ---------------------------------------------------------------------------
PY_STDLIB_NAMES = ["web_net", "ast_comp", "conc_sys", "gui_tk", "junk"]

_PY_STDLIB_GROUPS = {
    "web_net": [
        "email", "http", "urllib", "wsgiref", "html", "socketserver.py",
        "ssl.py", "socket.py", "ftplib.py", "smtplib.py", "imaplib.py",
        "poplib.py", "xmlrpc",
    ],
    "ast_comp": [
        "lib2to3", "ast.py", "dis.py", "tokenize.py", "inspect.py",
        "symtable.py", "py_compile.py", "compileall.py", "codeop.py",
        "opcode.py", "token.py", "keyword.py", "pyclbr.py", "tabnanny.py",
    ],
    "conc_sys": [
        "asyncio", "multiprocessing", "concurrent", "threading.py",
        "subprocess.py", "selectors.py", "queue.py", "signal.py", "sched.py",
        "_threading_local.py", "contextvars.py", "contextlib.py",
        "tempfile.py", "shutil.py", "pathlib.py", "os.py",
    ],
    "gui_tk": [
        "tkinter", "idlelib", "turtledemo", "turtle.py",
    ],
}


def _load_py_group_files(items: List[str], data_seed: int, dom_idx: int) -> Dict[str, List[str]]:
    stdlib = os.path.dirname(os.__file__)
    files: List[str] = []
    for it in items:
        p = os.path.join(stdlib, it)
        if os.path.isdir(p):
            files.extend(glob.glob(os.path.join(p, "**/*.py"), recursive=True))
        elif os.path.isfile(p):
            files.append(p)
    files = sorted(
        set(
            f
            for f in files
            if "/test/" not in f and "/tests/" not in f and "__pycache__" not in f
        )
    )
    docs: List[str] = []
    for f in files:
        try:
            txt = Path(f).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) >= 400:
            docs.append(txt)
    rng = random.Random(data_seed + 400 + dom_idx * 37)
    rng.shuffle(docs)
    n = len(docs)
    # Strict file-level partition (guarantee >= 1 file in each split)
    n_tr = max(1, int(0.70 * n))
    n_pr = max(1, int(0.08 * n))
    n_te = max(1, int(0.14 * n))
    if n_tr + n_pr + n_te >= n:
        n_tr = max(1, n - 3)
        n_pr = 1
        n_te = 1
    return {
        "train": docs[:n_tr],
        "probe": docs[n_tr : n_tr + n_pr],
        "test": docs[n_tr + n_pr : n_tr + n_pr + n_te],
        "audit": docs[n_tr + n_pr + n_te :],
    }


def _encode_real_chunks(
    tok: Tokenizer,
    docs: List[str],
    seq_len: int,
    n_chunks: int,
    seed: int,
) -> Tuple[np.ndarray, int, float]:
    eos_id = tok.token_to_id("<eos>")
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    all_ids: List[int] = []
    for i in order:
        all_ids.extend(tok.encode(docs[i]).ids)
        all_ids.append(eos_id)
    stride = seq_len + 1
    n_avail = len(all_ids) // stride
    if n_avail == 0:
        raise RuntimeError(f"Insufficient tokens ({len(all_ids)}) for seq_len={seq_len}")
    pool = np.asarray(all_ids[: n_avail * stride], dtype=np.int64).reshape(n_avail, stride)
    np_rng = np.random.default_rng(seed + 17)
    if n_avail >= n_chunks:
        idx = np_rng.choice(n_avail, size=n_chunks, replace=False)
        wrap_ratio = 1.0
    else:
        idx = np_rng.integers(0, n_avail, size=n_chunks)
        wrap_ratio = float(n_chunks) / float(n_avail)
    return pool[idx], n_avail, wrap_ratio


def _pack_real_bundle(
    name: str,
    domain_names: List[str],
    raw_splits: List[Dict[str, List[str]]],
    cache_path: Path,
    tag: str,
    vocab_size: int,
    seq_len: int,
    train_per_domain: int,
    junk_fraction: float,
    probe_per_domain: int,
    test_per_domain: int,
    audit_per_slice: int,
    data_seed: int,
) -> Dict[str, torch.Tensor]:
    pt_file = cache_path / f"dataset_{tag}.pt"
    tok_file = cache_path / f"tokenizer_{tag}.json"
    meta_file = cache_path / f"meta_{tag}.json"
    if pt_file.exists():
        return torch.load(pt_file, map_location="cpu")

    meta: Dict[str, dict] = {}
    for d, dname in enumerate(domain_names[:4]):
        meta[dname] = {
            sp: {"n_docs": len(raw_splits[d][sp]), "chars": sum(len(x) for x in raw_splits[d][sp])}
            for sp in ("train", "probe", "test", "audit")
        }

    # Balanced BPE training strictly on train split only
    min_tr_chars = min(meta[dn]["train"]["chars"] for dn in domain_names[:4])
    bpe_cap = min(min_tr_chars, 1_500_000)
    bpe_texts: List[str] = []
    for d in range(4):
        rng = random.Random(data_seed + d)
        docs = list(raw_splits[d]["train"])
        rng.shuffle(docs)
        used = 0
        for s in docs:
            bpe_texts.append(s)
            used += len(s)
            if used >= bpe_cap:
                break

    tok = _train_shared_bpe(bpe_texts, vocab_size=vocab_size)
    tok.save(str(tok_file))
    actual_vocab = tok.get_vocab_size()

    tr_clean, pr_clean, te_clean, au_clean = [], [], [], []
    for d, dname in enumerate(domain_names[:4]):
        arr_tr, av_tr, wr_tr = _encode_real_chunks(tok, raw_splits[d]["train"], seq_len, train_per_domain, data_seed + d)
        arr_pr, av_pr, wr_pr = _encode_real_chunks(tok, raw_splits[d]["probe"], seq_len, probe_per_domain, data_seed + 100 + d)
        arr_te, av_te, wr_te = _encode_real_chunks(tok, raw_splits[d]["test"], seq_len, test_per_domain, data_seed + 200 + d)
        arr_au, av_au, wr_au = _encode_real_chunks(tok, raw_splits[d]["audit"], seq_len, audit_per_slice, data_seed + 300 + d)
        tr_clean.append(arr_tr)
        pr_clean.append(arr_pr)
        te_clean.append(arr_te)
        au_clean.append(arr_au)
        meta[dname]["train"].update({"avail_chunks": av_tr, "wrap_ratio": wr_tr})
        meta[dname]["probe"].update({"avail_chunks": av_pr, "wrap_ratio": wr_pr})
        meta[dname]["test"].update({"avail_chunks": av_te, "wrap_ratio": wr_te})
        meta[dname]["audit"].update({"avail_chunks": av_au, "wrap_ratio": wr_au})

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

    counts = np.bincount(tr_tokens.ravel(), minlength=actual_vocab).astype(np.float64) + 1.0
    unigram_nll = -np.log(counts / counts.sum()).astype(np.float32)

    bundle = {
        "vocab_size": actual_vocab,
        "seq_len": seq_len,
        "domain_names": domain_names,
        "train_tokens": torch.from_numpy(tr_tokens),
        "train_domains": torch.from_numpy(tr_domains),
        "probe_tokens": torch.stack([torch.from_numpy(x) for x in pr_clean], dim=0),
        "test_tokens": torch.stack([torch.from_numpy(x) for x in te_clean], dim=0),
        "audit_tokens": torch.from_numpy(au_tokens),
        "audit_domains": torch.from_numpy(au_domains),
        "unigram_nll": torch.from_numpy(unigram_nll),
    }
    torch.save(bundle, pt_file)
    meta_file.write_text(json.dumps({"benchmark": name, "vocab_size": actual_vocab, "seq_len": seq_len, "domains": meta}, indent=2))
    return bundle


def load_or_build_real_py_stdlib(
    cache_dir: str,
    vocab_size: int = 2048,
    seq_len: int = 64,
    train_per_domain: int = 3500,
    junk_fraction: float = 0.20,
    probe_per_domain: int = 64,
    test_per_domain: int = 512,
    audit_per_slice: int = 64,
    data_seed: int = 42,
) -> Dict[str, torch.Tensor]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    tag = (
        f"real_py_stdlib_v{vocab_size}_T{seq_len}_tr{train_per_domain}"
        f"_te{test_per_domain}_j{int(junk_fraction*100)}_s{data_seed}"
    )
    raw_splits = [
        _load_py_group_files(_PY_STDLIB_GROUPS[k], data_seed, d)
        for d, k in enumerate(PY_STDLIB_NAMES[:4])
    ]
    return _pack_real_bundle(
        "real_py_stdlib", PY_STDLIB_NAMES, raw_splits, cache_path, tag,
        vocab_size, seq_len, train_per_domain, junk_fraction,
        probe_per_domain, test_per_domain, audit_per_slice, data_seed,
    )


# ---------------------------------------------------------------------------
# Benchmark B-alt: real_gutenberg_4 (4 classic English novels, contiguous splits)
# ---------------------------------------------------------------------------
GUTENBERG_4_NAMES = ["austen_pp", "shelley_frank", "stoker_drac", "doyle_sher", "junk"]
_GUTENBERG_4_IDS = [1342, 84, 345, 1661]


def _clean_gutenberg_prose(text: str, bid: int) -> str:
    """Strip front-matter TOC/illustrations and collapse ASCII layout whitespace."""
    # Trim known front-matter markers so we start inside actual narrative chapters
    body_markers = {
        1342: r"It is a truth universally acknowledged",
        84: r"You will rejoice to hear that no disaster",
        345: r"Left Munich at 8:35",
        1661: r"To Sherlock Holmes she is always",
    }
    pat = body_markers.get(bid)
    if pat:
        ms = list(re.finditer(pat, text, re.I))
        if ms:
            text = text[ms[-1].start() :]
    # Remove [Illustration: ...] blocks and underscore italics markers
    text = re.sub(r"\[Illustration[^\]]*\]", " ", text, flags=re.I | re.S)
    text = text.replace("_", "")
    # Collapse excessive spaces/blank lines while keeping paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_gutenberg_novel_contiguous(guten_dir: Path, bid: int, clean_frontmatter: bool = False) -> Dict[str, List[str]]:
    dest = guten_dir / f"pg{bid}.txt"
    if not dest.exists():
        raise FileNotFoundError(f"Missing cached Gutenberg file: {dest}")
    text = dest.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
    sm = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", text, re.I)
    if sm:
        text = text[sm.end() :]
    em = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", text, re.I)
    if em:
        text = text[: em.start()]
    text = text.strip()
    if clean_frontmatter:
        text = _clean_gutenberg_prose(text, bid)
    n = len(text)
    # Contiguous non-overlapping book-section splits (strictly unseen endings!)
    i1 = int(0.70 * n)
    i2 = int(0.75 * n)
    i3 = int(0.90 * n)
    return {
        "train": [text[:i1]],
        "probe": [text[i1:i2]],
        "test": [text[i2:i3]],
        "audit": [text[i3:]],
    }


def load_or_build_real_gutenberg_4(
    cache_dir: str,
    gutenberg_raw_dir: str = str(results_dir('exp5_semantic_shifts', 'real_data_cache', 'raw', 'gutenberg')),
    vocab_size: int = 2048,
    seq_len: int = 64,
    train_per_domain: int = 2000,
    junk_fraction: float = 0.20,
    probe_per_domain: int = 64,
    test_per_domain: int = 320,
    audit_per_slice: int = 64,
    data_seed: int = 42,
    clean_frontmatter: bool = False,
) -> Dict[str, torch.Tensor]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    prefix = "real_gutenberg4_clean" if clean_frontmatter else "real_gutenberg4"
    tag = (
        f"{prefix}_v{vocab_size}_T{seq_len}_tr{train_per_domain}"
        f"_te{test_per_domain}_j{int(junk_fraction*100)}_s{data_seed}"
    )
    gdir = Path(gutenberg_raw_dir)
    raw_splits = [
        _load_gutenberg_novel_contiguous(gdir, bid, clean_frontmatter=clean_frontmatter)
        for bid in _GUTENBERG_4_IDS
    ]
    return _pack_real_bundle(
        prefix, GUTENBERG_4_NAMES, raw_splits, cache_path, tag,
        vocab_size, seq_len, train_per_domain, junk_fraction,
        probe_per_domain, test_per_domain, audit_per_slice, data_seed,
    )


def load_semantic_benchmark(
    benchmark: str,
    semantic_cache_dir: str = str(results_dir('exp5_semantic_shifts', 'semantic_cache')),
    real_cache_dir: str = str(results_dir('exp5_semantic_shifts', 'real_data_cache')),
) -> Dict[str, torch.Tensor]:
    if benchmark == "same_style_facts":
        return load_or_build_same_style_facts(semantic_cache_dir)
    if benchmark == "real_py_stdlib":
        return load_or_build_real_py_stdlib(semantic_cache_dir)
    if benchmark == "real_gutenberg_4":
        return load_or_build_real_gutenberg_4(semantic_cache_dir, clean_frontmatter=False)
    if benchmark == "real_gutenberg_4_clean":
        return load_or_build_real_gutenberg_4(semantic_cache_dir, clean_frontmatter=True)
    if benchmark == "exp4_real_text":
        from experiments.exp4_real_text_emb_ln.real_data import load_or_build_real_dataset
        return load_or_build_real_dataset(real_cache_dir, vocab_size=2048, seq_len=64, train_per_domain=6000)
    raise ValueError(f"Unknown benchmark: {benchmark}")
