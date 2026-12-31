"""
Track B Realistic Multi-Domain Benchmark Suite:
  1. `real_v2048_T128`: Builds T=128, V=2048 real public-text continual benchmark
     (prose/Gutenberg, python/stdlib, math_gsm8k, sql/PostgreSQL, junk) from the
     existing cached raw corpora (strict book/file-level train/probe/test/audit splits,
     zero network access, read-only access to raw cache).
  2. `real_doc_code_T128`: Mines GENUINE held-out natural cross-domain reference pairs
     strictly from the `test` split files (and separate `probe` files for calibration!):
       - Python stdlib: `def ... \"\"\"<prose docstring>\"\"\"\\n<body>` sharing >=2 real
         non-stopword identifier words between docstring and body!
       - PostgreSQL:    `-- <comment block>\\n<SQL statement>;` sharing >=2 real
         non-stopword identifier words between comment and query!
     For every pair, constructs BOTH:
       - `matched`    : real docstring/comment + real body/query (unpredictable switch pt)
       - `mismatched` : length-matched docstring/comment from a DIFFERENT file + same body
     with exact `ref_mask` over repeated identifier subword tokens in Span 2!
  3. `build_realistic_mixed_suite`:
     - `unpred_sw1`      : all 12 directed pairs A->B, random switch_pt in [28, T-28]
     - `multi_sw_pair`   : A->B->A / A->B->A->B with random segment lengths [20, 44]
     - `multi_sw_quad`   : 4 distinct domains d0->d1->d2->d3, random segments [20, 40]
     - `real_shared_rare`: natural held-out pairs (A, B) sharing >=2 RARE content BPE tokens
                           (top-100 stopwords/spaces/punct excluded!) across random boundary
"""

import glob
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer

from core.paths import results_dir
from core.data import _make_shuffled_junk
from experiments.exp4_real_text_emb_ln.real_data import (
    REAL_DOMAIN_NAMES,
    _GUTENBERG_SPLITS,
    _encode_real_chunks,
    _sample_text_for_bpe,
    _strip_gutenberg,
    _train_shared_bpe,
)


RAW_CACHE_DIR = results_dir('exp4_real_text_emb_ln', 'real_data_cache', 'raw')
TRACK_B_CACHE = results_dir('track_b_kv_handoff', 'data_cache')

_PY_STOP = {
    "self", "return", "none", "true", "false", "this", "that", "with", "from", "list",
    "dict", "type", "value", "string", "object", "raises", "args", "kwargs", "given",
    "when", "then", "also", "will", "should", "must", "only", "have", "been", "into",
    "more", "some", "such", "each", "both", "than", "other", "about", "after", "before",
    "default", "optional", "class", "function", "method", "module", "returns", "raise",
    "error", "exception", "instance", "else", "elif", "pass", "import", "yield", "lambda",
    "assert", "break", "continue", "while", "except", "finally", "global", "nonlocal",
}
_SQL_STOP = {
    "this", "that", "with", "from", "select", "create", "table", "where", "should",
    "test", "have", "will", "into", "values", "null", "true", "false", "check", "must",
    "also", "when", "then", "some", "more", "other", "about", "after", "before", "only",
    "both", "insert", "update", "delete", "alter", "drop", "index", "begin", "commit",
    "default", "exists", "error", "using", "order", "group", "having", "limit", "join",
    "inner", "outer", "left", "right", "union", "distinct", "case", "cast", "between",
}


def _load_local_raw_splits(data_seed: int = 42) -> List[Dict[str, List[str]]]:
    """Read raw corpora strictly from local cache (exact same split RNG as real_data.py!)."""
    # 0: prose (Gutenberg)
    prose: Dict[str, List[str]] = {}
    for split, ids in _GUTENBERG_SPLITS.items():
        docs = []
        for bid in ids:
            txt = _strip_gutenberg((RAW_CACHE_DIR / "gutenberg" / f"pg{bid}.txt").read_text(encoding="utf-8", errors="ignore"))
            docs.extend([p.strip() for p in re.split(r"\n\s*\n", txt) if len(p.strip()) >= 80])
        prose[split] = docs

    # 1: python (stdlib)
    stdlib = os.path.dirname(os.__file__)
    py_files = sorted(
        p for p in glob.glob(os.path.join(stdlib, "**/*.py"), recursive=True)
        if "site-packages" not in p and "/test/" not in p and "/tests/" not in p
    )
    py_docs, py_paths = [], []
    for p in py_files:
        try:
            txt = Path(p).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) >= 500:
            py_docs.append(txt)
            py_paths.append(p)
    order_py = list(range(len(py_docs)))
    random.Random(data_seed + 101).shuffle(order_py)
    py_docs = [py_docs[i] for i in order_py]
    n = len(py_docs)
    n_tr, n_pr, n_te = int(0.75 * n), int(0.05 * n), int(0.15 * n)
    python = {
        "train": py_docs[:n_tr],
        "probe": py_docs[n_tr : n_tr + n_pr],
        "test": py_docs[n_tr + n_pr : n_tr + n_pr + n_te],
        "audit": py_docs[n_tr + n_pr + n_te :],
    }

    # 2: math_gsm8k
    def load_jsonl(p: Path) -> List[str]:
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out.append(f"Question: {obj['question'].strip()}\nSolution: {obj['answer'].strip()}")
        return out

    g_tr = load_jsonl(RAW_CACHE_DIR / "gsm8k" / "train.jsonl")
    g_te = load_jsonl(RAW_CACHE_DIR / "gsm8k" / "test.jsonl")
    random.Random(data_seed + 202).shuffle(g_te)
    gsm8k = {"train": g_tr, "probe": g_te[:160], "test": g_te[160:1159], "audit": g_te[1159:]}

    # 3: sql (PostgreSQL regression files)
    sdir = RAW_CACHE_DIR / "pg_sql"
    sql_docs = []
    for p in sorted(sdir.glob("*.sql")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if len(txt) >= 500:
            sql_docs.append(txt)
    sql_docs.sort()
    random.Random(data_seed + 303).shuffle(sql_docs)
    ns = len(sql_docs)
    ns_tr, ns_pr, ns_te = int(0.70 * ns), int(0.08 * ns), int(0.15 * ns)
    sql = {
        "train": sql_docs[:ns_tr],
        "probe": sql_docs[ns_tr : ns_tr + ns_pr],
        "test": sql_docs[ns_tr + ns_pr : ns_tr + ns_pr + ns_te],
        "audit": sql_docs[ns_tr + ns_pr + ns_te :],
    }
    return [prose, python, gsm8k, sql]


def _extract_real_doc_code_pairs(
    tok: Tokenizer,
    py_docs: List[str],
    sql_docs: List[str],
    seq_len: int,
    seed: int = 20261,
    max_per_kind: int = 192,
) -> Dict[str, Dict[str, Any]]:
    """
    Extract real docstring->python and comment->sql counterfactual pairs strictly
    from held-out docs (e.g. `test` split!).
    Marks repeated real identifier tokens inside Span 2 via exact BPE word-boundary matching.
    """
    rng = random.Random(seed)
    S = seq_len + 1
    out: Dict[str, Dict[str, Any]] = {}

    def build_kind(kind: str, raw_pairs: List[Tuple[str, str, set]], dom_a: int, dom_b: int) -> Optional[Dict[str, Any]]:
        rng.shuffle(raw_pairs)
        entries = []
        for idx, (doc_txt, code_txt, shared_words) in enumerate(raw_pairs):
            d_ids = tok.encode(doc_txt.strip() + "\n").ids
            c_enc = tok.encode(code_txt)
            c_ids = c_enc.ids
            c_offs = c_enc.offsets
            # Keep docstring within [20, seq_len - 40] so both spans are substantial and switch_pt is unpredictable!
            if len(d_ids) < 20 or len(c_ids) < 36:
                continue
            max_d = min(seq_len - 36, 72)
            if len(d_ids) > max_d:
                d_ids = d_ids[:max_d]
            sw = len(d_ids)
            rem = S - sw
            if len(c_ids) < rem:
                continue
            c_ids_cut = c_ids[:rem]
            c_offs_cut = c_offs[:rem]

            # Build exact ref_mask over tokens inside code_txt[:rem] that overlap shared identifier spans
            # Match whole words in code_txt (case-insensitive)
            char_is_ref = np.zeros(len(code_txt) + 1, dtype=bool)
            for wm in re.finditer(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", code_txt):
                if wm.group(0).lower() in shared_words:
                    char_is_ref[wm.start() : wm.end()] = True
            # Also confirm token appears in docstring ids (or exact shared word exists in truncated docstring)
            d_str = tok.decode(d_ids).lower()
            d_words = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", d_str))
            eff_shared = shared_words & d_words
            if len(eff_shared) < 1:
                continue
            char_is_ref[:] = False
            for wm in re.finditer(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", code_txt):
                if wm.group(0).lower() in eff_shared:
                    char_is_ref[wm.start() : wm.end()] = True

            rm = np.zeros(seq_len, dtype=bool)
            n_ref = 0
            for j, (st, en) in enumerate(c_offs_cut):
                if j == 0:
                    continue
                if en > st and char_is_ref[st:en].any():
                    # Predicting c_ids_cut[j] occurs at position t = sw + j - 1
                    t_pos = sw + j - 1
                    if sw <= t_pos < seq_len:
                        rm[t_pos] = True
                        n_ref += 1
            if n_ref < 2:
                continue
            entries.append((idx, d_ids, c_ids_cut, sw, rm, eff_shared))
            if len(entries) >= max_per_kind:
                break

        if len(entries) < 8:
            return None

        # Pair each entry with a DISJOINT entry's docstring of nearest length (counterfactual control!)
        matched_seqs, mis_seqs, tok_doms, ref_masks, sw_list = [], [], [], [], []
        n_ent = len(entries)
        for i, (_, d_i, c_i, sw_i, rm_i, sh_i) in enumerate(entries):
            # Pick mismatched docstring j != i with closest length and zero shared target words
            best_j = (i + n_ent // 2) % n_ent
            for off in range(1, n_ent):
                j = (i + n_ent // 2 + off) % n_ent
                d_j = entries[j][1]
                # Require no overlap with target identifiers
                d_j_words = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", tok.decode(d_j).lower()))
                if not (d_j_words & sh_i):
                    best_j = j
                    break
            d_j_raw = entries[best_j][1]
            # Pad or truncate d_j_raw to EXACT length sw_i so switch_pt & pos embeddings match bit-for-bit!
            if len(d_j_raw) >= sw_i:
                d_mis = d_j_raw[:sw_i]
            else:
                reps = (sw_i // max(1, len(d_j_raw))) + 1
                d_mis = (d_j_raw * reps)[:sw_i]

            matched_seqs.append(torch.tensor(d_i + c_i, dtype=torch.long))
            mis_seqs.append(torch.tensor(d_mis + c_i, dtype=torch.long))
            da = np.empty(seq_len, dtype=np.int64)
            da[:sw_i] = dom_a
            da[sw_i:] = dom_b
            tok_doms.append(da)
            ref_masks.append(rm_i)
            sw_list.append([sw_i])

        return {
            "kind": kind,
            "pair": (dom_a, dom_b),
            "seqs": torch.stack(matched_seqs, dim=0),
            "mismatched_seqs": torch.stack(mis_seqs, dim=0),
            "tok_doms": np.stack(tok_doms, axis=0),
            "ref_mask": np.stack(ref_masks, axis=0),
            "switch_pts_list": sw_list,
        }

    # Python docstring -> body
    py_pairs = []
    for txt in py_docs:
        for m in re.finditer(r'def\s+(\w+)\s*\([^)]{0,100}\):\s*\n\s+"""([^"]{70,500})"""\s*\n((?:[ \t]+[^\n]*\n){4,25})', txt):
            doc, body = m.group(2), m.group(3)
            dw = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", doc.lower()))
            bw = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", body.lower()))
            sh = (dw & bw) - _PY_STOP
            if len(sh) >= 2:
                py_pairs.append((doc, body, sh))
    res_py = build_kind("py_docstring_to_code", py_pairs, dom_a=0, dom_b=1)
    if res_py is not None:
        out["py_docstring_to_code"] = res_py

    # PostgreSQL comment -> query
    sql_pairs = []
    for txt in sql_docs:
        for m in re.finditer(r"((?:^--[^\n]*\n){2,})((?:CREATE|SELECT|INSERT|UPDATE|ALTER)[^;]{60,400};)", txt, re.M):
            com, qry = re.sub(r"^--\s?", "", m.group(1), flags=re.M), m.group(2)
            cw = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", com.lower()))
            qw = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", qry.lower()))
            sh = (cw & qw) - _SQL_STOP
            if len(sh) >= 2:
                sql_pairs.append((com, qry, sh))
    res_sql = build_kind("sql_comment_to_query", sql_pairs, dom_a=0, dom_b=3)
    if res_sql is not None:
        out["sql_comment_to_query"] = res_sql

    return out


def load_or_build_real_T128(
    cache_dir: str = str(TRACK_B_CACHE),
    vocab_size: int = 2048,
    seq_len: int = 128,
    train_per_domain: int = 6000,
    probe_per_domain: int = 200,
    test_per_domain: int = 384,
    audit_per_slice: int = 64,
    junk_fraction: float = 0.20,
    data_seed: int = 42,
) -> Dict[str, Any]:
    cp = Path(cache_dir)
    cp.mkdir(parents=True, exist_ok=True)
    tag = f"real_v{vocab_size}_T{seq_len}_tr{train_per_domain}_pr{probe_per_domain}_te{test_per_domain}_s{data_seed}"
    pt_file = cp / f"dataset_{tag}.pt"
    tok_file = cp / f"tokenizer_{tag}.json"
    if pt_file.exists():
        return torch.load(pt_file, map_location="cpu")

    print(f"Building {tag} from cached local raw corpora...", flush=True)
    raw_splits = _load_local_raw_splits(data_seed=data_seed)
    min_tr_chars = min(sum(len(x) for x in raw_splits[d]["train"]) for d in range(4))
    bpe_cap = min(min_tr_chars, 3_000_000)
    bpe_texts = []
    for d in range(4):
        bpe_texts.extend(_sample_text_for_bpe(raw_splits[d]["train"], bpe_cap, data_seed + d))
    tok = _train_shared_bpe(bpe_texts, vocab_size=vocab_size)
    tok.save(str(tok_file))
    V = tok.get_vocab_size()

    tr_c, pr_c, te_c, au_c = [], [], [], []
    meta = {}
    for d, name in enumerate(REAL_DOMAIN_NAMES[:4]):
        a_tr, av_tr, wr_tr = _encode_real_chunks(tok, raw_splits[d]["train"], seq_len, train_per_domain, data_seed + d)
        a_pr, av_pr, wr_pr = _encode_real_chunks(tok, raw_splits[d]["probe"], seq_len, probe_per_domain, data_seed + 100 + d)
        a_te, av_te, wr_te = _encode_real_chunks(tok, raw_splits[d]["test"], seq_len, test_per_domain, data_seed + 200 + d)
        a_au, av_au, wr_au = _encode_real_chunks(tok, raw_splits[d]["audit"], seq_len, audit_per_slice, data_seed + 300 + d)
        tr_c.append(a_tr); pr_c.append(a_pr); te_c.append(a_te); au_c.append(a_au)
        meta[name] = {
            "tr_avail": av_tr, "tr_wrap": round(wr_tr, 2),
            "pr_avail": av_pr, "pr_wrap": round(wr_pr, 2),
            "te_avail": av_te, "te_wrap": round(wr_te, 2),
            "au_avail": av_au, "au_wrap": round(wr_au, 2),
        }
        print(f"  {name:<11}: tr={av_tr}({wr_tr:.2f}x) pr={av_pr}({wr_pr:.2f}x) te={av_te}({wr_te:.2f}x) au={av_au}", flush=True)

    all_tr_c = np.concatenate(tr_c, axis=0)
    n_junk = int(round(all_tr_c.shape[0] * junk_fraction / (1.0 - junk_fraction)))
    tr_junk = _make_shuffled_junk(all_tr_c, n_junk, seed=data_seed + 999)
    au_junk = _make_shuffled_junk(np.concatenate(au_c, axis=0), audit_per_slice, seed=data_seed + 1999)

    tr_tokens = np.concatenate(tr_c + [tr_junk], axis=0)
    tr_domains = np.concatenate(
        [np.full(train_per_domain, d, dtype=np.int64) for d in range(4)] + [np.full(n_junk, 4, dtype=np.int64)],
        axis=0,
    )
    perm = np.random.default_rng(data_seed + 777).permutation(tr_tokens.shape[0])
    tr_tokens = tr_tokens[perm]; tr_domains = tr_domains[perm]

    au_tokens = np.concatenate(au_c + [au_junk], axis=0)
    au_domains = np.concatenate(
        [np.full(audit_per_slice, d, dtype=np.int64) for d in range(4)] + [np.full(audit_per_slice, 4, dtype=np.int64)],
        axis=0,
    )

    counts = np.bincount(tr_tokens.ravel(), minlength=V).astype(np.float64) + 1.0
    unigram_nll = -np.log(counts / counts.sum()).astype(np.float32)

    # Extract genuine held-out real docstring->code and comment->sql counterfactual suites!
    doc_code_test = _extract_real_doc_code_pairs(tok, raw_splits[1]["test"], raw_splits[3]["test"], seq_len=seq_len, seed=20261, max_per_kind=192)
    for k, v in doc_code_test.items():
        print(f"  real_doc_code[{k}]: {v['seqs'].shape[0]} counterfactual pairs, {int(v['ref_mask'].sum())} ref tokens", flush=True)

    bundle = {
        "vocab_size": V,
        "seq_len": seq_len,
        "domain_names": REAL_DOMAIN_NAMES,
        "train_tokens": torch.from_numpy(tr_tokens),
        "train_domains": torch.from_numpy(tr_domains),
        "probe_tokens": torch.stack([torch.from_numpy(x) for x in pr_c], dim=0),
        "test_tokens": torch.stack([torch.from_numpy(x) for x in te_c], dim=0),
        "audit_tokens": torch.from_numpy(au_tokens),
        "audit_domains": torch.from_numpy(au_domains),
        "unigram_nll": torch.from_numpy(unigram_nll),
        "doc_code_test": doc_code_test,
        "split_meta": meta,
    }
    torch.save(bundle, pt_file)
    return bundle


def build_realistic_mixed_suite(
    tokens: torch.Tensor,
    unigram_nll: torch.Tensor,
    n_sw1_per_dir: int = 32,
    n_multi_pair: int = 192,
    n_multi_quad: int = 256,
    n_shared_rare: int = 192,
    seed: int = 30301,
) -> Dict[str, Any]:
    """
    Build realistic mid-sequence suite with UNPREDICTABLE switch points and multi-switch segments.
    Works for any T >= 64 (scales segment bounds proportionally to T!).
    """
    rng = np.random.default_rng(seed)
    n_dom, n_seq, S = tokens.shape
    T = S - 1
    lo_s = max(16, int(0.22 * T))
    hi_s = max(lo_s + 2, int(0.78 * T))

    # 1. Unpredictable single-switch A -> B (all 12 directed pairs)
    sw1_seqs, sw1_doms, sw1_pts = [], [], []
    for a in range(n_dom):
        for b in range(n_dom):
            if a == b:
                continue
            for _ in range(n_sw1_per_dir):
                ia = int(rng.integers(0, n_seq))
                ib = int(rng.integers(0, n_seq))
                sp = int(rng.integers(lo_s, hi_s))
                seq = torch.cat([tokens[a, ia, :sp], tokens[b, ib, : S - sp]], dim=0)
                d_arr = np.empty(T, dtype=np.int64)
                d_arr[:sp] = a; d_arr[sp:] = b
                sw1_seqs.append(seq); sw1_doms.append(d_arr); sw1_pts.append([sp])

    # 2. Multi-switch alternating pair (A->B->A or A->B->A->B, variable segments!)
    mp_seqs, mp_doms, mp_pts = [], [], []
    seg_lo = max(14, int(0.16 * T))
    seg_hi = max(seg_lo + 4, int(0.34 * T))
    pairs = [(a, b) for a in range(n_dom) for b in range(n_dom) if a != b]
    for k in range(n_multi_pair):
        a, b = pairs[k % len(pairs)]
        sa = tokens[a, int(rng.integers(0, n_seq))]
        sb = tokens[b, int(rng.integers(0, n_seq))]
        parts, pts = [], []
        d_arr = np.empty(T, dtype=np.int64)
        pos, off_a, off_b, turn = 0, 0, 0, 0
        while pos < S:
            dom = a if (turn % 2 == 0) else b
            src = sa if dom == a else sb
            off = off_a if dom == a else off_b
            ln = int(rng.integers(seg_lo, seg_hi))
            if S - (pos + ln) < seg_lo:
                ln = S - pos
            seg = src[off : off + ln]
            if seg.shape[0] < ln:
                seg = src[:ln]
            parts.append(seg)
            d_arr[pos : min(pos + ln, T)] = dom
            if pos > 0:
                pts.append(pos)
            pos += ln
            if dom == a:
                off_a = (off_a + ln) % max(1, S - seg_hi)
            else:
                off_b = (off_b + ln) % max(1, S - seg_hi)
            turn += 1
        mp_seqs.append(torch.cat(parts, dim=0)); mp_doms.append(d_arr); mp_pts.append(pts)

    # 3. 4-way distinct multi-switch d0 -> d1 -> d2 -> d3 (variable segments!)
    mq_seqs, mq_doms, mq_pts = [], [], []
    orders = [
        [0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1],
        [3, 0, 1, 2], [0, 2, 1, 3], [3, 1, 2, 0],
    ]
    q_lo = max(14, int(0.18 * T))
    q_hi = max(q_lo + 4, int(0.32 * T))
    for k in range(n_multi_quad):
        ord_k = orders[k % len(orders)]
        lens = [int(rng.integers(q_lo, q_hi)) for _ in range(3)]
        rem = S - sum(lens)
        if rem < q_lo:
            lens = [S // 4, S // 4, S // 4]
            rem = S - sum(lens)
        lens.append(rem)
        parts, pts = [], []
        d_arr = np.empty(T, dtype=np.int64)
        pos = 0
        for j, (dom, ln) in enumerate(zip(ord_k, lens)):
            parts.append(tokens[dom, int(rng.integers(0, n_seq)), :ln])
            d_arr[pos : min(pos + ln, T)] = dom
            if j > 0:
                pts.append(pos)
            pos += ln
        mq_seqs.append(torch.cat(parts, dim=0)); mq_doms.append(d_arr); mq_pts.append(pts)

    # 4. Natural rare shared-content-token cross-boundary pairs (zero synthetic tokens!)
    uni_np = unigram_nll.numpy()
    rare_thresh = float(np.sort(uni_np)[min(100, uni_np.size - 1)])
    tok_np = tokens.numpy()
    sr_seqs, sr_doms, sr_masks, sr_pts = [], [], [], []
    per_dir = max(6, n_shared_rare // (n_dom * (n_dom - 1)))
    mid_lo = max(24, int(0.35 * T))
    mid_hi = max(mid_lo + 2, int(0.65 * T))
    for a in range(n_dom):
        for b in range(n_dom):
            if a == b:
                continue
            found, tries = 0, 0
            while found < per_dir and tries < 6000:
                tries += 1
                ia = int(rng.integers(0, n_seq))
                ib = int(rng.integers(0, n_seq))
                sp = int(rng.integers(mid_lo, mid_hi))
                s1 = set(int(t) for t in tok_np[a, ia, :sp] if uni_np[int(t)] >= rare_thresh)
                s2 = set(int(t) for t in tok_np[b, ib, : S - sp] if uni_np[int(t)] >= rare_thresh)
                sh = s1 & s2
                if len(sh) < 2:
                    continue
                seq = torch.cat([tokens[a, ia, :sp], tokens[b, ib, : S - sp]], dim=0)
                y_np = seq[1:].numpy()
                rm = np.zeros(T, dtype=bool)
                for t in range(sp, T):
                    if int(y_np[t]) in sh:
                        rm[t] = True
                if rm.sum() < 2:
                    continue
                da = np.empty(T, dtype=np.int64)
                da[:sp] = a; da[sp:] = b
                sr_seqs.append(seq); sr_doms.append(da); sr_masks.append(rm); sr_pts.append([sp])
                found += 1

    return {
        "unpred_sw1": {
            "seqs": torch.stack(sw1_seqs, dim=0),
            "tok_doms": np.stack(sw1_doms, axis=0),
            "switch_pts_list": sw1_pts,
        },
        "multi_sw_pair": {
            "seqs": torch.stack(mp_seqs, dim=0),
            "tok_doms": np.stack(mp_doms, axis=0),
            "switch_pts_list": mp_pts,
        },
        "multi_sw_quad": {
            "seqs": torch.stack(mq_seqs, dim=0),
            "tok_doms": np.stack(mq_doms, axis=0),
            "switch_pts_list": mq_pts,
        },
        "real_shared_rare": (
            {
                "seqs": torch.stack(sr_seqs, dim=0),
                "tok_doms": np.stack(sr_doms, axis=0),
                "ref_mask": np.stack(sr_masks, axis=0),
                "switch_pts_list": sr_pts,
            }
            if sr_seqs
            else None
        ),
    }


if __name__ == "__main__":
    b = load_or_build_real_T128()
    print(f"Built real_v2048_T128: V={b['vocab_size']} T={b['seq_len']}")
