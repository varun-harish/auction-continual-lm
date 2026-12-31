"""
Real public-text multi-domain continual learning benchmark for Experiment 4 (Part B).

Four genuinely distinct, non-templated, public real-text domains tokenized with ONE
shared ByteLevel BPE tokenizer (default V=2048, T=64), with STRICT document/book/file
level separation between train, probe, test, and audit splits:

  0: prose       — Project Gutenberg classic English novels (stripped of headers/footers)
                   Train: Pride & Prejudice (1342), Frankenstein (84), Dracula (345),
                          Sherlock Holmes (1661)
                   Probe: Alice's Adventures in Wonderland (11)
                   Test : A Tale of Two Cities (98)
                   Audit: The Picture of Dorian Gray (174)
  1: python      — Real Python stdlib `.py` source files (excluding site-packages & test/),
                   strictly partitioned by file into train / probe / test / audit.
  2: math_gsm8k  — OpenAI GSM8K human-written math word problems + step-by-step solutions
                   (official train.jsonl for train; test.jsonl partitioned into probe/test/audit).
  3: sql         — Real PostgreSQL regression `.sql` files (postgres/postgres src/test/regress/sql),
                   strictly partitioned by file into train / probe / test / audit.
  4: junk        — Unigram-matched token-shuffled sequences from clean domains 0..3.

All downloads and built tensors are cached under the specified cache_dir (fast <2 min).
"""

import concurrent.futures
import glob
import json
import os
import random
import re
import subprocess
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


REAL_DOMAIN_NAMES = ["prose", "python", "math_gsm8k", "sql", "junk"]

_GUTENBERG_SPLITS = {
    "train": [1342, 84, 345, 1661],
    "probe": [11],
    "test": [98],
    "audit": [174],
}

_GSM8K_URLS = {
    "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
}

_PG_SQL_API = "https://api.github.com/repos/postgres/postgres/contents/src/test/regress/sql"


def _strip_gutenberg(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", text, re.I)
    if start_m:
        text = text[start_m.end() :]
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", text, re.I)
    if end_m:
        text = text[: end_m.start()]
    return text.strip()


def _download_file(url: str, dest: Path, timeout: int = 30) -> Path:
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    res = subprocess.run(
        ["curl", "-fsSL", "--max-time", str(timeout), "-A", "bids-exp4-research/1.0", "-o", str(tmp), url],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"curl failed for {url}: {res.stderr.strip()}")
    tmp.replace(dest)
    return dest


def _fetch_prose(raw_dir: Path) -> Dict[str, List[str]]:
    prose_dir = raw_dir / "gutenberg"
    prose_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, List[str]] = {}
    for split, ids in _GUTENBERG_SPLITS.items():
        docs: List[str] = []
        for bid in ids:
            dest = prose_dir / f"pg{bid}.txt"
            url = f"https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt"
            _download_file(url, dest, timeout=30)
            txt = _strip_gutenberg(dest.read_text(encoding="utf-8", errors="ignore"))
            # Split into paragraph blocks so chunk packing shuffles document order naturally
            paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if len(p.strip()) >= 80]
            docs.extend(paras)
        out[split] = docs
    return out


def _fetch_python(data_seed: int) -> Dict[str, List[str]]:
    stdlib = os.path.dirname(os.__file__)
    py_files = sorted(
        p
        for p in glob.glob(os.path.join(stdlib, "**/*.py"), recursive=True)
        if "site-packages" not in p and "/test/" not in p and "/tests/" not in p
    )
    readable: List[str] = []
    for p in py_files:
        try:
            txt = Path(p).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) >= 500:
            readable.append(txt)
    rng = random.Random(data_seed + 101)
    rng.shuffle(readable)
    n = len(readable)
    n_tr = int(0.75 * n)
    n_pr = int(0.05 * n)
    n_te = int(0.15 * n)
    return {
        "train": readable[:n_tr],
        "probe": readable[n_tr : n_tr + n_pr],
        "test": readable[n_tr + n_pr : n_tr + n_pr + n_te],
        "audit": readable[n_tr + n_pr + n_te :],
    }


def _fetch_gsm8k(raw_dir: Path, data_seed: int) -> Dict[str, List[str]]:
    gdir = raw_dir / "gsm8k"
    gdir.mkdir(parents=True, exist_ok=True)
    tr_path = _download_file(_GSM8K_URLS["train"], gdir / "train.jsonl", timeout=30)
    te_path = _download_file(_GSM8K_URLS["test"], gdir / "test.jsonl", timeout=30)

    def load_jsonl(p: Path) -> List[str]:
        docs = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            docs.append(f"Question: {obj['question'].strip()}\nSolution: {obj['answer'].strip()}")
        return docs

    tr_docs = load_jsonl(tr_path)
    te_docs = load_jsonl(te_path)
    rng = random.Random(data_seed + 202)
    rng.shuffle(te_docs)
    return {
        "train": tr_docs,
        "probe": te_docs[:160],
        "test": te_docs[160:1159],
        "audit": te_docs[1159:],
    }


def _fetch_postgres_sql(raw_dir: Path, data_seed: int) -> Dict[str, List[str]]:
    sdir = raw_dir / "pg_sql"
    sdir.mkdir(parents=True, exist_ok=True)
    manifest = sdir / "_manifest.json"
    if manifest.exists():
        items = json.loads(manifest.read_text())
    else:
        tmp_m = manifest.with_suffix(".tmp")
        _download_file(_PG_SQL_API, tmp_m, timeout=30)
        items = [x for x in json.loads(tmp_m.read_text()) if x.get("name", "").endswith(".sql") and x.get("download_url")]
        manifest.write_text(json.dumps(items, indent=1))
        tmp_m.unlink(missing_ok=True)

    def get_one(item: dict) -> str:
        dest = sdir / item["name"]
        _download_file(item["download_url"], dest, timeout=25)
        return dest.read_text(encoding="utf-8", errors="ignore")

    docs: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(get_one, it) for it in items]
        for fut in concurrent.futures.as_completed(futs):
            try:
                txt = fut.result()
                if len(txt) >= 500:
                    docs.append(txt)
            except Exception:
                continue

    # Sort deterministically before shuffling (since as_completed order varies)
    docs.sort()
    rng = random.Random(data_seed + 303)
    rng.shuffle(docs)
    n = len(docs)
    n_tr = int(0.70 * n)
    n_pr = int(0.08 * n)
    n_te = int(0.15 * n)
    return {
        "train": docs[:n_tr],
        "probe": docs[n_tr : n_tr + n_pr],
        "test": docs[n_tr + n_pr : n_tr + n_pr + n_te],
        "audit": docs[n_tr + n_pr + n_te :],
    }


def _sample_text_for_bpe(docs: List[str], max_chars: int, seed: int) -> List[str]:
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    out: List[str] = []
    used = 0
    for i in order:
        d = docs[i]
        out.append(d)
        used += len(d)
        if used >= max_chars:
            break
    return out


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


def _encode_real_chunks(
    tok: Tokenizer,
    docs: List[str],
    seq_len: int,
    n_chunks: int,
    seed: int,
) -> Tuple[np.ndarray, int, float]:
    """
    Encode all docs once (disjoint!), pack with <eos>, slice non-overlapping (T+1) chunks,
    and deterministically sample n_chunks (reporting total unique chunks available and wrap ratio).
    """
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


def load_or_build_real_dataset(
    cache_dir: str,
    vocab_size: int = 2048,
    seq_len: int = 64,
    train_per_domain: int = 6000,
    junk_fraction: float = 0.20,
    probe_per_domain: int = 64,
    test_per_domain: int = 512,
    audit_per_slice: int = 64,
    data_seed: int = 42,
) -> Dict[str, torch.Tensor]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    raw_dir = cache_path / "raw"
    tag = (
        f"real_v{vocab_size}_T{seq_len}_tr{train_per_domain}"
        f"_te{test_per_domain}_j{int(junk_fraction*100)}_s{data_seed}"
    )
    pt_file = cache_path / f"dataset_{tag}.pt"
    tok_file = cache_path / f"tokenizer_{tag}.json"
    meta_file = cache_path / f"meta_{tag}.json"

    if pt_file.exists():
        return torch.load(pt_file, map_location="cpu")

    print("Fetching / loading real public text corpora...", flush=True)
    raw_splits = [
        _fetch_prose(raw_dir),
        _fetch_python(data_seed),
        _fetch_gsm8k(raw_dir, data_seed),
        _fetch_postgres_sql(raw_dir, data_seed),
    ]

    meta: Dict[str, dict] = {}
    for d, name in enumerate(REAL_DOMAIN_NAMES[:4]):
        meta[name] = {
            sp: {
                "n_docs": len(raw_splits[d][sp]),
                "chars": sum(len(x) for x in raw_splits[d][sp]),
            }
            for sp in ("train", "probe", "test", "audit")
        }
        print(
            f"  {name:<11}: "
            + " | ".join(
                f"{sp}={meta[name][sp]['n_docs']} docs ({meta[name][sp]['chars']/1e6:.2f}MB)"
                for sp in ("train", "probe", "test", "audit")
            ),
            flush=True,
        )

    # Balanced BPE training budget across all 4 domains (strictly train split only!)
    min_tr_chars = min(meta[n]["train"]["chars"] for n in REAL_DOMAIN_NAMES[:4])
    bpe_cap = min(min_tr_chars, 3_000_000)
    bpe_texts: List[str] = []
    for d in range(4):
        bpe_texts.extend(_sample_text_for_bpe(raw_splits[d]["train"], bpe_cap, data_seed + d))

    print(f"Training shared ByteLevel BPE (V={vocab_size}, ~{bpe_cap/1e6:.2f}MB/domain)...", flush=True)
    tok = _train_shared_bpe(bpe_texts, vocab_size=vocab_size)
    tok.save(str(tok_file))
    actual_vocab = tok.get_vocab_size()

    tr_clean, pr_clean, te_clean, au_clean = [], [], [], []
    for d, name in enumerate(REAL_DOMAIN_NAMES[:4]):
        arr_tr, av_tr, wr_tr = _encode_real_chunks(tok, raw_splits[d]["train"], seq_len, train_per_domain, data_seed + d)
        arr_pr, av_pr, wr_pr = _encode_real_chunks(tok, raw_splits[d]["probe"], seq_len, probe_per_domain, data_seed + 100 + d)
        arr_te, av_te, wr_te = _encode_real_chunks(tok, raw_splits[d]["test"], seq_len, test_per_domain, data_seed + 200 + d)
        arr_au, av_au, wr_au = _encode_real_chunks(tok, raw_splits[d]["audit"], seq_len, audit_per_slice, data_seed + 300 + d)
        tr_clean.append(arr_tr)
        pr_clean.append(arr_pr)
        te_clean.append(arr_te)
        au_clean.append(arr_au)
        meta[name]["train"]["avail_chunks"] = av_tr
        meta[name]["train"]["wrap_ratio"] = wr_tr
        meta[name]["probe"]["avail_chunks"] = av_pr
        meta[name]["test"]["avail_chunks"] = av_te
        meta[name]["audit"]["avail_chunks"] = av_au
        print(
            f"  encoded {name:<11}: tr_avail={av_tr} (wrap={wr_tr:.2f}x), "
            f"pr_avail={av_pr}, te_avail={av_te}, au_avail={av_au}",
            flush=True,
        )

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
        "domain_names": REAL_DOMAIN_NAMES,
        "train_tokens": torch.from_numpy(tr_tokens),
        "train_domains": torch.from_numpy(tr_domains),
        "probe_tokens": torch.stack([torch.from_numpy(x) for x in pr_clean], dim=0),
        "test_tokens": torch.stack([torch.from_numpy(x) for x in te_clean], dim=0),
        "audit_tokens": torch.from_numpy(au_tokens),
        "audit_domains": torch.from_numpy(au_domains),
        "unigram_nll": torch.from_numpy(unigram_nll),
    }
    torch.save(bundle, pt_file)
    meta_file.write_text(json.dumps({"vocab_size": actual_vocab, "seq_len": seq_len, "domains": meta}, indent=2))
    return bundle


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir",
        type=str,
        default=str(results_dir('exp4_real_text_emb_ln', 'real_data_cache')),
    )
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--train-per-domain", type=int, default=6000)
    args = ap.parse_args()
    b = load_or_build_real_dataset(
        cache_dir=args.cache_dir,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        train_per_domain=args.train_per_domain,
    )
    print("Built real dataset:", {k: (tuple(v.shape) if torch.is_tensor(v) else v) for k, v in b.items()})
