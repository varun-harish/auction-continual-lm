"""
12-Domain Real Public-Text Continual Learning Benchmark for Track A (Goals 3 & 4).

Twelve genuinely distinct, non-templated public corpora tokenized with ONE shared
ByteLevel BPE tokenizer trained STRICTLY on the `train` split (balanced char cap),
with STRICT document / book / play / RFC / source-file level separation between
`train`, `probe`, `test`, and `audit` splits:

  Natural Language / Prose (4 domains):
    0: prose_en    — Project Gutenberg Victorian novels (reuses Exp 4 cache read-only)
    1: shakespeare — Project Gutenberg individual Shakespeare plays (verse/dialogue)
    2: prose_fr    — Project Gutenberg French classics (Dumas/Verne/Voltaire/Flaubert/Hugo)
    3: prose_es    — Project Gutenberg Spanish classics (Cervantes/Clarín/Rojas/Unamuno/Blasco Ibáñez)

  Technical / Formal Text (3 domains):
    4: math_gsm8k  — OpenAI GSM8K word problems + arithmetic solutions (reuses Exp 4 cache)
    5: latex_math  — Stacks Project `.tex` algebraic geometry proofs & equations
    6: ietf_rfc    — Plain-text IETF RFC network/security protocol specifications

  Code / Structured Languages (5 domains):
    7: python      — Local Python stdlib `.py` source files (no site-packages/tests)
    8: sql         — PostgreSQL regression `.sql` files (reuses Exp 4 cache)
    9: c_code      — Redis `src/*.c` systems C source files
   10: rust_code   — ripgrep `crates/**/*.rs` Rust source files
   11: javascript  — webpack `lib/**/*.js` JavaScript source files

  OOD Noise (index 12):
   12: junk        — Unigram-matched token-shuffled sequences from clean domains 0..11.
"""

import concurrent.futures
import glob
import io
import json
import os
import random
import re
import tarfile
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
from experiments.exp4_real_text_emb_ln.real_data import _download_file, _encode_real_chunks, _sample_text_for_bpe, _strip_gutenberg, _train_shared_bpe


EXP4_RAW_DIR = results_dir('exp4_real_text_emb_ln', 'real_data_cache', 'raw')

DOMAIN_NAMES_12 = [
    "prose_en",
    "shakespeare",
    "prose_fr",
    "prose_es",
    "math_gsm8k",
    "latex_math",
    "ietf_rfc",
    "python",
    "sql",
    "c_code",
    "rust_code",
    "javascript",
    "junk",
]

_GUT_PROSE_EN = {"train": [1342, 84, 345, 1661], "probe": [11], "test": [98], "audit": [174]}
_GUT_SHAKESPEARE = {"train": [1513, 1524, 1533, 1515, 1522, 1532, 1531, 1540], "probe": [1519], "test": [1514, 1526], "audit": [1523]}
_GUT_FR = {"train": [17989, 13951, 5097, 4650], "probe": [13846], "test": [14155], "audit": [17489]}
_GUT_ES = {"train": [2000, 17073, 1619], "probe": [14765], "test": [49836], "audit": [24536]}

_RFC_IDS = [
    791, 793, 1035, 2616, 3261, 3986, 4122, 4648, 5246, 5321, 5322,
    6455, 6749, 7231, 7519, 7540, 8259, 8446, 9000, 9110, 9111, 9112, 9114,
]


def _split_files_deterministic(docs: List[str], seed: int, fracs=(0.70, 0.08, 0.15)) -> Dict[str, List[str]]:
    docs = sorted(docs)
    rng = random.Random(seed)
    rng.shuffle(docs)
    n = len(docs)
    n_tr = max(1, int(fracs[0] * n))
    n_pr = max(1, int(fracs[1] * n))
    n_te = max(1, int(fracs[2] * n))
    if n_tr + n_pr + n_te >= n:
        n_tr = max(1, n - 3)
        n_pr, n_te = 1, 1
    return {
        "train": docs[:n_tr],
        "probe": docs[n_tr : n_tr + n_pr],
        "test": docs[n_tr + n_pr : n_tr + n_pr + n_te],
        "audit": docs[n_tr + n_pr + n_te :],
    }


def _fetch_gutenberg_group(raw_dir: Path, splits_map: Dict[str, List[int]], subdir: str, reuse_dir: Path = None) -> Dict[str, List[str]]:
    out_dir = raw_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, List[str]] = {}
    for sp, ids in splits_map.items():
        docs: List[str] = []
        for bid in ids:
            fname = f"pg{bid}.txt"
            if reuse_dir is not None and (reuse_dir / fname).exists():
                src = reuse_dir / fname
            else:
                src = out_dir / fname
                _download_file(f"https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt", src, timeout=45)
            txt = _strip_gutenberg(src.read_text(encoding="utf-8", errors="ignore"))
            paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if len(p.strip()) >= 80]
            docs.extend(paras)
        out[sp] = docs
    return out


def _fetch_tarball_texts(
    cache_dir: Path,
    name: str,
    url: str,
    path_pred,
    min_len: int = 500,
    max_total_chars: int = 12_000_000,
    data_seed: int = 42,
) -> Dict[str, List[str]]:
    """Download a GitHub codeload tarball once, extract matching source files, cache JSONL, delete tarball."""
    extracted = cache_dir / f"{name}_docs.json"
    if extracted.exists():
        docs = json.loads(extracted.read_text(encoding="utf-8"))
        return _split_files_deterministic(docs, data_seed)

    tar_path = cache_dir / f"{name}.tar.gz"
    print(f"  downloading {name} from {url}...", flush=True)
    _download_file(url, tar_path, timeout=90)
    docs: List[str] = []
    tot_chars = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        members = sorted([m for m in tf.getmembers() if m.isfile() and path_pred(m.name)], key=lambda m: m.name)
        for m in members:
            if m.size < min_len or m.size > 400_000:
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            txt = f.read().decode("utf-8", errors="ignore")
            if len(txt) >= min_len:
                docs.append(txt)
                tot_chars += len(txt)
                if tot_chars >= max_total_chars:
                    break
    tar_path.unlink(missing_ok=True)
    if len(docs) < 10:
        raise RuntimeError(f"Too few files extracted for {name}: {len(docs)}")
    extracted.write_text(json.dumps(docs), encoding="utf-8")
    return _split_files_deterministic(docs, data_seed)


def _fetch_rfcs(raw_dir: Path, data_seed: int) -> Dict[str, List[str]]:
    rdir = raw_dir / "rfcs"
    rdir.mkdir(parents=True, exist_ok=True)

    def get_one(rid: int) -> str:
        dest = rdir / f"rfc{rid}.txt"
        _download_file(f"https://www.rfc-editor.org/rfc/rfc{rid}.txt", dest, timeout=30)
        return dest.read_text(encoding="utf-8", errors="ignore")

    docs: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(get_one, rid) for rid in _RFC_IDS]
        for fut in concurrent.futures.as_completed(futs):
            try:
                txt = fut.result()
                if len(txt) >= 5000:
                    # Strip form-feed pagination headers
                    txt = re.sub(r"\n.*\[Page \d+\]\s*\f.*\n", "\n", txt)
                    docs.append(txt)
            except Exception:
                continue
    return _split_files_deterministic(docs, data_seed + 505, fracs=(0.65, 0.10, 0.15))


def _fetch_python(data_seed: int) -> Dict[str, List[str]]:
    stdlib = os.path.dirname(os.__file__)
    py_files = sorted(
        p for p in glob.glob(os.path.join(stdlib, "**/*.py"), recursive=True)
        if "site-packages" not in p and "/test/" not in p and "/tests/" not in p
    )
    readable = []
    for p in py_files:
        try:
            txt = Path(p).read_text(encoding="utf-8", errors="ignore")
            if len(txt) >= 500:
                readable.append(txt)
        except Exception:
            continue
    return _split_files_deterministic(readable, data_seed + 101, fracs=(0.75, 0.05, 0.15))


def _load_cached_gsm8k(data_seed: int) -> Dict[str, List[str]]:
    gdir = EXP4_RAW_DIR / "gsm8k"
    def load_jsonl(p: Path) -> List[str]:
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out.append(f"Question: {obj['question'].strip()}\nSolution: {obj['answer'].strip()}")
        return out
    tr = load_jsonl(gdir / "train.jsonl")
    te = load_jsonl(gdir / "test.jsonl")
    rng = random.Random(data_seed + 202)
    rng.shuffle(te)
    return {"train": tr, "probe": te[:160], "test": te[160:1159], "audit": te[1159:]}


def _load_cached_pg_sql(data_seed: int) -> Dict[str, List[str]]:
    sdir = EXP4_RAW_DIR / "pg_sql"
    docs = []
    for p in sorted(sdir.glob("*.sql")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if len(txt) >= 500:
            docs.append(txt)
    return _split_files_deterministic(docs, data_seed + 303, fracs=(0.70, 0.08, 0.15))


def load_or_build_12dom_dataset(
    cache_dir: str = str(results_dir('track_a_zero_replay_deltas', 'real_12dom_cache')),
    vocab_size: int = 4096,
    seq_len: int = 128,
    train_per_domain: int = 4000,
    junk_fraction: float = 0.20,
    probe_per_domain: int = 64,
    test_per_domain: int = 384,
    audit_per_slice: int = 64,
    data_seed: int = 42,
) -> Dict[str, torch.Tensor]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    raw_dir = cache_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    tag = (
        f"real12_v{vocab_size}_T{seq_len}_tr{train_per_domain}"
        f"_te{test_per_domain}_j{int(junk_fraction*100)}_s{data_seed}"
    )
    pt_file = cache_path / f"dataset_{tag}.pt"
    tok_file = cache_path / f"tokenizer_{tag}.json"
    meta_file = cache_path / f"meta_{tag}.json"

    if pt_file.exists():
        return torch.load(pt_file, map_location="cpu")

    print("Building 12-domain real public-text continual benchmark...", flush=True)
    raw_splits = [
        _fetch_gutenberg_group(raw_dir, _GUT_PROSE_EN, "gutenberg_en", reuse_dir=EXP4_RAW_DIR / "gutenberg"),
        _fetch_gutenberg_group(raw_dir, _GUT_SHAKESPEARE, "shakespeare"),
        _fetch_gutenberg_group(raw_dir, _GUT_FR, "gutenberg_fr"),
        _fetch_gutenberg_group(raw_dir, _GUT_ES, "gutenberg_es"),
        _load_cached_gsm8k(data_seed),
        _fetch_tarball_texts(
            raw_dir, "stacks_tex",
            "https://codeload.github.com/stacks/stacks-project/tar.gz/refs/heads/master",
            lambda n: n.endswith(".tex") and "/" in n and n.count("/") == 1 and "tags" not in n,
            min_len=2000, max_total_chars=12_000_000, data_seed=data_seed + 601,
        ),
        _fetch_rfcs(raw_dir, data_seed),
        _fetch_python(data_seed),
        _load_cached_pg_sql(data_seed),
        _fetch_tarball_texts(
            raw_dir, "redis_c",
            "https://codeload.github.com/redis/redis/tar.gz/refs/heads/unstable",
            lambda n: "/src/" in n and n.endswith(".c") and "/modules/" not in n,
            min_len=1000, max_total_chars=10_000_000, data_seed=data_seed + 701,
        ),
        _fetch_tarball_texts(
            raw_dir, "ripgrep_rs",
            "https://codeload.github.com/BurntSushi/ripgrep/tar.gz/refs/heads/master",
            lambda n: n.endswith(".rs") and "/tests/" not in n and "/benches/" not in n,
            min_len=500, max_total_chars=10_000_000, data_seed=data_seed + 801,
        ),
        _fetch_tarball_texts(
            raw_dir, "webpack_js",
            "https://codeload.github.com/webpack/webpack/tar.gz/refs/heads/main",
            lambda n: "/lib/" in n and n.endswith(".js") and "/test/" not in n,
            min_len=500, max_total_chars=10_000_000, data_seed=data_seed + 901,
        ),
    ]

    meta: Dict[str, dict] = {}
    for d, name in enumerate(DOMAIN_NAMES_12[:12]):
        meta[name] = {
            sp: {"n_docs": len(raw_splits[d][sp]), "chars": sum(len(x) for x in raw_splits[d][sp])}
            for sp in ("train", "probe", "test", "audit")
        }
        print(
            f"  {d:2d} {name:<12}: "
            + " | ".join(f"{sp}={meta[name][sp]['n_docs']} ({meta[name][sp]['chars']/1e6:.2f}MB)" for sp in ("train", "probe", "test", "audit")),
            flush=True,
        )

    # Train shared ByteLevel BPE STRICTLY on train split (balanced across all 12 domains)
    min_tr_chars = min(meta[n]["train"]["chars"] for n in DOMAIN_NAMES_12[:12])
    bpe_cap = min(min_tr_chars, 1_000_000)
    bpe_texts: List[str] = []
    for d in range(12):
        bpe_texts.extend(_sample_text_for_bpe(raw_splits[d]["train"], bpe_cap, data_seed + d))

    print(f"Training shared ByteLevel BPE (V={vocab_size}, ~{bpe_cap/1e6:.2f}MB/domain x 12, TRAIN ONLY)...", flush=True)
    tok = _train_shared_bpe(bpe_texts, vocab_size=vocab_size)
    tok.save(str(tok_file))
    actual_vocab = tok.get_vocab_size()

    tr_clean, pr_clean, te_clean, au_clean = [], [], [], []
    for d, name in enumerate(DOMAIN_NAMES_12[:12]):
        arr_tr, av_tr, wr_tr = _encode_real_chunks(tok, raw_splits[d]["train"], seq_len, train_per_domain, data_seed + d)
        arr_pr, av_pr, wr_pr = _encode_real_chunks(tok, raw_splits[d]["probe"], seq_len, probe_per_domain, data_seed + 100 + d)
        arr_te, av_te, wr_te = _encode_real_chunks(tok, raw_splits[d]["test"], seq_len, test_per_domain, data_seed + 200 + d)
        arr_au, av_au, wr_au = _encode_real_chunks(tok, raw_splits[d]["audit"], seq_len, audit_per_slice, data_seed + 300 + d)
        tr_clean.append(arr_tr)
        pr_clean.append(arr_pr)
        te_clean.append(arr_te)
        au_clean.append(arr_au)
        meta[name]["train"].update({"avail_chunks": av_tr, "wrap_ratio": wr_tr})
        meta[name]["probe"].update({"avail_chunks": av_pr, "wrap_ratio": wr_pr})
        meta[name]["test"].update({"avail_chunks": av_te, "wrap_ratio": wr_te})
        meta[name]["audit"].update({"avail_chunks": av_au, "wrap_ratio": wr_au})
        print(
            f"  encoded {name:<12}: tr={av_tr} (w={wr_tr:.2f}x) pr={av_pr} te={av_te} (w={wr_te:.2f}x) au={av_au}",
            flush=True,
        )

    all_tr_clean = np.concatenate(tr_clean, axis=0)
    n_junk = int(round(all_tr_clean.shape[0] * junk_fraction / (1.0 - junk_fraction)))
    tr_junk = _make_shuffled_junk(all_tr_clean, n_junk, seed=data_seed + 999)

    all_au_clean = np.concatenate(au_clean, axis=0)
    au_junk = _make_shuffled_junk(all_au_clean, audit_per_slice, seed=data_seed + 1999)

    tr_tokens = np.concatenate(tr_clean + [tr_junk], axis=0)
    tr_domains = np.concatenate(
        [np.full(train_per_domain, d, dtype=np.int64) for d in range(12)]
        + [np.full(n_junk, 12, dtype=np.int64)],
        axis=0,
    )
    rng = np.random.default_rng(data_seed + 777)
    perm = rng.permutation(tr_tokens.shape[0])
    tr_tokens = tr_tokens[perm]
    tr_domains = tr_domains[perm]

    au_tokens = np.concatenate(au_clean + [au_junk], axis=0)
    au_domains = np.concatenate(
        [np.full(audit_per_slice, d, dtype=np.int64) for d in range(12)]
        + [np.full(audit_per_slice, 12, dtype=np.int64)],
        axis=0,
    )

    counts = np.bincount(tr_tokens.ravel(), minlength=actual_vocab).astype(np.float64) + 1.0
    unigram_nll = -np.log(counts / counts.sum()).astype(np.float32)

    bundle = {
        "vocab_size": actual_vocab,
        "seq_len": seq_len,
        "n_domains": 12,
        "domain_names": DOMAIN_NAMES_12,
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
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--train-per-domain", type=int, default=4000)
    ap.add_argument("--test-per-domain", type=int, default=384)
    args = ap.parse_args()
    b = load_or_build_12dom_dataset(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        train_per_domain=args.train_per_domain,
        test_per_domain=args.test_per_domain,
    )
    print("Built 12-dom dataset:", {k: (tuple(v.shape) if torch.is_tensor(v) else v) for k, v in b.items()})
