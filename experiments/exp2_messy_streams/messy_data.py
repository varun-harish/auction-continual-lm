"""
Realistic high-overlap English multi-domain dataset (2-3 sigma Mahalanobis separation)
for falsification stress-testing of continual routing & familiarity fingerprints.

Unlike data.py's disjoint-syntax domains (stories/python/math/json_sql, >6 sigma apart),
these 4 English sub-domains (cooking, sports, clinic, travel) share everyday English
grammar, stopwords, people, times, connectors, adjectives, and boilerplate sentences
(unigram cosine ~0.85-0.91), while keeping distinct domain-specific vocabulary, idioms,
and syntactic frames that a transformer LM must preserve to avoid forgetting.
"""

import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from core.data import _encode_to_chunks, _make_shuffled_junk


OVERLAP_DOMAIN_NAMES = ["cooking", "sports", "clinic", "travel", "junk"]

_NAMES = [
    "Alice", "Ben", "Clara", "David", "Elena", "Felix", "Grace", "Henry",
    "Iris", "Jack", "Kira", "Leo", "Maya", "Noah", "Olive", "Paul",
]
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_TIMES = ["early morning", "late afternoon", "midday", "early evening", "late night", "next morning"]
_CONNECTORS = [
    "After checking the notes carefully,",
    "Because the schedule changed again,",
    "Before making the final choice,",
    "While everyone waited near the table,",
    "Even though the first plan was slow,",
    "Later that day, after a short break,",
    "Once the main details were clear,",
    "When the group gathered in the room,",
]
_COMMON_ENDINGS = [
    "and everyone agreed that the result looked better than before.",
    "which helped the team stay organized through the rest of the week.",
    "so they wrote a brief summary and kept it for the next meeting.",
    "and noted two small details that might matter again very soon.",
    "until it was finally time to wrap up and head back home.",
    "while keeping track of the time and checking the list one more time.",
]
_ADJS = [
    "simple", "quick", "careful", "steady", "fresh", "warm", "clear", "small",
    "large", "bright", "quiet", "strong", "soft", "sharp", "light", "heavy",
]
_VERBS_GEN = [
    "checked", "reviewed", "adjusted", "updated", "measured", "prepared",
    "marked", "noted", "compared", "listed", "sorted", "confirmed",
]
_COMMON_PLACES = ["the main hall", "the front desk", "the side room", "the back office", "the open area"]
_COMMON_ITEMS = ["folder", "binder", "sheet", "packet", "notice", "report", "record", "draft"]


_TOPIC_SPECS = {
    "cooking": {
        "nouns": [
            "oven", "pan", "bowl", "spoon", "salt", "garlic", "butter", "broth",
            "pepper", "flour", "tomato", "onion", "sauce", "herb", "lemon", "cream",
            "dough", "skillet", "ladle", "kettle", "ginger", "basil", "olive", "stock",
        ],
        "verbs": [
            "chopped", "simmered", "stirred", "baked", "roasted", "whisked",
            "sliced", "heated", "folded", "toasted", "seasoned", "blended",
        ],
        "clauses": [
            lambda r, n, a, v, t1, t2, t3: (
                f"{n} {v} the {a} {t1} in a {t2} with {t3} for {r.randint(5, 25)} minutes"
            ),
            lambda r, n, a, v, t1, t2, t3: (
                f"the dish needed a spoon of {t1}, less {t2}, and {a} {t3} before serving warm"
            ),
            lambda r, n, a, v, t1, t2, t3: (
                f"if the {t1} turned {a}, {n} {v} extra {t2} over low heat beside the {t3}"
            ),
        ],
    },
    "sports": {
        "nouns": [
            "ball", "court", "track", "goal", "pass", "coach", "bench", "clock",
            "match", "score", "whistle", "line", "field", "relay", "drill", "sprint",
            "guard", "midfield", "keeper", "league", "trophy", "squad", "pitch", "round",
        ],
        "verbs": [
            "passed", "sprinted", "blocked", "scored", "defended", "dribbled",
            "kicked", "timed", "tackled", "cleared", "chased", "rallied",
        ],
        "clauses": [
            lambda r, n, a, v, t1, t2, t3: (
                f"{n} {v} across the {a} {t1} toward the {t2} with {r.randint(5, 25)} seconds on the {t3}"
            ),
            lambda r, n, a, v, t1, t2, t3: (
                f"the club protected the {t1}, pressed the {t2}, and held a {a} {t3} until the horn"
            ),
            lambda r, n, a, v, t1, t2, t3: (
                f"when the {t1} moved fast, {n} {v} near the {t2} and watched the {a} {t3}"
            ),
        ],
    },
    "clinic": {
        "nouns": [
            "chart", "pulse", "dose", "ward", "nurse", "test", "scan", "rest",
            "fever", "cough", "wrist", "band", "tablet", "fluid", "clinic", "patient",
            "vitals", "swab", "gauge", "blanket", "serum", "breath", "charting", "saline",
        ],
        "verbs": [
            "logged", "monitored", "recorded", "examined", "tracked", "dressed",
            "calmed", "sampled", "stabilized", "charted", "rinsed", "tended",
        ],
        "clauses": [
            lambda r, n, a, v, t1, t2, t3: (
                f"{n} {v} the {a} {t1} beside the {t2} and {t3} every {r.randint(5, 25)} minutes"
            ),
            lambda r, n, a, v, t1, t2, t3: (
                f"the visit showed steady {t1}, lower {t2}, and a {a} {t3} before discharge"
            ),
            lambda r, n, a, v, t1, t2, t3: (
                f"once the {t1} stayed calm, {n} {v} the {t2} and ordered {a} {t3}"
            ),
        ],
    },
    "travel": {
        "nouns": [
            "train", "gate", "bag", "map", "ticket", "harbor", "bridge", "road",
            "hotel", "seat", "path", "station", "ferry", "compass", "cabin", "route",
            "border", "luggage", "platform", "meadow", "alley", "trail", "dock", "tunnel",
        ],
        "verbs": [
            "carried", "booked", "crossed", "boarded", "walked", "packed",
            "followed", "reached", "mapped", "strolled", "steered", "transferred",
        ],
        "clauses": [
            lambda r, n, a, v, t1, t2, t3: (
                f"{n} {v} the {a} {t1} past the {t2} toward the {t3} after {r.randint(5, 25)} minutes"
            ),
            lambda r, n, a, v, t1, t2, t3: (
                f"the trip passed the {t1}, stopped near the {t2}, and left a {a} {t3} before dusk"
            ),
            lambda r, n, a, v, t1, t2, t3: (
                f"after the {t1} opened late, {n} {v} across the {t2} and found a {a} {t3}"
            ),
        ],
    },
}


def _gen_topic_doc(topic: str, rng: random.Random, n_common_sents: int = 1) -> str:
    spec = _TOPIC_SPECS[topic]
    parts: List[str] = []
    for _ in range(2):
        # Heavy shared English prose framing
        for _ in range(n_common_sents):
            p1, p2 = rng.sample(_NAMES, 2)
            parts.append(
                f"On {rng.choice(_DAYS)} {rng.choice(_TIMES)}, {p1} met {p2} at "
                f"{rng.choice(_COMMON_PLACES)} and {rng.choice(_VERBS_GEN)} the "
                f"{rng.choice(_ADJS)} {rng.choice(_COMMON_ITEMS)} before noon."
            )
        p1, p2 = rng.sample(_NAMES, 2)
        t1, t2, t3 = rng.sample(spec["nouns"], 3)
        a = rng.choice(_ADJS)
        v = rng.choice(spec["verbs"])
        clause_fn = rng.choice(spec["clauses"])
        c1 = clause_fn(rng, p1, a, v, t1, t2, t3)
        t4, t5, t6 = rng.sample(spec["nouns"], 3)
        clause_fn2 = rng.choice(spec["clauses"])
        c2 = clause_fn2(rng, p2, rng.choice(_ADJS), rng.choice(spec["verbs"]), t4, t5, t6)
        parts.append(
            f"{rng.choice(_CONNECTORS)} {c1}, and {c2}, {rng.choice(_COMMON_ENDINGS)}"
        )
    return " ".join(parts)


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


def load_or_build_overlap_dataset(
    cache_dir: str,
    vocab_size: int = 512,
    seq_len: int = 64,
    train_per_domain: int = 8000,
    junk_fraction: float = 0.20,
    probe_per_domain: int = 64,
    test_per_domain: int = 512,
    audit_per_slice: int = 64,
    n_common_sents: int = 1,
    data_seed: int = 42,
) -> Dict[str, torch.Tensor]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    tag = (
        f"overlap_v{vocab_size}_T{seq_len}_tr{train_per_domain}"
        f"_c{n_common_sents}_j{int(junk_fraction*100)}_s{data_seed}"
    )
    pt_file = cache_path / f"dataset_{tag}.pt"
    tok_file = cache_path / f"tokenizer_{tag}.json"

    if pt_file.exists():
        return torch.load(pt_file, map_location="cpu")

    def gen_pool(n_per_dom: int, seed: int) -> List[List[str]]:
        r = random.Random(seed)
        return [
            [_gen_topic_doc(tn, r, n_common_sents=n_common_sents) for _ in range(n_per_dom)]
            for tn in OVERLAP_DOMAIN_NAMES[:4]
        ]

    train_texts = gen_pool(max(train_per_domain // 2, 2000), data_seed)
    probe_texts = gen_pool(200, data_seed + 1000)
    test_texts = gen_pool(1000, data_seed + 2000)
    audit_texts = gen_pool(200, data_seed + 3000)

    tok = _train_shared_bpe([t for dom in train_texts for t in dom], vocab_size=vocab_size)
    tok.save(str(tok_file))
    actual_vocab = tok.get_vocab_size()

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
        "domain_names": OVERLAP_DOMAIN_NAMES,
        "train_tokens": torch.from_numpy(tr_tokens),
        "train_domains": torch.from_numpy(tr_domains),
        "probe_tokens": torch.stack([torch.from_numpy(x) for x in pr_clean], dim=0),
        "test_tokens": torch.stack([torch.from_numpy(x) for x in te_clean], dim=0),
        "audit_tokens": torch.from_numpy(au_tokens),
        "audit_domains": torch.from_numpy(au_domains),
        "unigram_nll": torch.from_numpy(unigram_nll),
    }
    torch.save(bundle, pt_file)
    return bundle
