# Auction-Routed Continual Language Models (`auction-continual-lm`)

Research codebase investigating **zero-replay, task-free continual language modeling** through modular region specialization, autonomous market-triggered spawning, compressed parent-delta parameterization, and mid-sequence causal specialist switching via selective shared-KV handoff.

---

## Motivation & Experimental Discipline

Standard continual learning approaches either store raw historical data (Experience Replay), rely on known task boundaries to freeze/regularize weights (EWC, LwF), or route with dense learned gates that drift under non-stationary streams.

This repository explores an alternative architecture—a single causal Transformer whose frozen base is incrementally extended with specialized **regions**—while enforcing strict falsification controls across every experiment:

- **Zero task notifications**: The model receives an unlabeled non-stationary token stream (sequential, recurring, gradual transition, interleaved, and junk/OOD bursts) and must decide on its own when to route to an existing specialist vs. spawn a new region.
- **Zero raw-sequence replay** (culminating in Track A): Once a region is frozen, its parameters have `requires_grad = False` (verified `0.00e+00` weight drift) and no past sequences are retained for rehearsal.
- **Exact analytical FLOP billing** (`core/flops.py`): Every routing probe, density lookup, lazy loss check, forward/backward pass, and replay step is billed at 2 FLOPs/MAC so all baselines and modular variants are compared at matched compute budgets.
- **Honest end-to-end byte accounting**: Reported storage includes the base LM, child weight deltas, sparse index buffers, router/bidder weights, frozen density trackers, and any transient OOD buffer—not just delta parameter counts.
- **Locked dev thresholds**: Routing and spawning thresholds for held-out multi-domain streams are calibrated once on a 4-domain dev stream (`tracks/track_a_zero_replay_deltas/locked_thresholds.json`) and evaluated without retuning on held-out 12-domain corpora and longer contexts.

---

## Two Flagship Research Tracks

### Track A — Zero-Replay Continual Deltas & Compact Routing (`tracks/track_a_zero_replay_deltas/`)

Solves two bottlenecks surfaced during Experiments 4–7: (1) hidden byte overhead from large float32 hashed bigram tables (`~1.06 MB/region`) and neural bidders, and (2) warm-start routing aliasing during infant region warmup.

- **`CompactCMMTracker`** (`compact_routing.py`): Replaces float32 hash tables with exact unigram log-counts (`uint8`, `V` bytes) plus a 2-row nibble-packed `uint4` Count-Mean-Min (CMM) bigram sketch with collision-noise subtraction and physical cap `bi <= uni[u]`. Active `uint16` accumulators are freed upon freezing, reducing router state to **18.5 KB/region** at `V=2048` (**20.5 KB/region** at `V=4096`)—a >50× reduction over the Exp 4–7 tracker.
- **Zero-bidder, zero-replay routing**: Removes the `LightweightBidder` and its 192-sequence replay buffer completely. Uses prequential Bayes MAP NLL routing with frozen-margin protection, immediate leave-one-out warmup seeding (`seed_clean`), and optional FLOP-billed lazy top-2 realized-loss tie-breaking.
- **Shared-subspace parent-delta compression** (`zero_replay_brain.py`): Initializes a global low-rank token basis `U_shared` (`V × r_shared`) from the frozen base region; each spawned child `e >= 1` stores only compact coefficient matrices (`emb_B_sh`, `head_B_sh`), FFN LoRA deltas (`r_ff`), LayerNorm parameters, and optional head bias/sparse rows.
- **12-domain real public-text benchmark** (`real_12dom.py`): Twelve non-templated public corpora (English/French/Spanish prose, Shakespeare, GSM8K math, Stacks Project LaTeX, IETF RFCs, Python stdlib, PostgreSQL SQL, Redis C, ripgrep Rust, webpack JS) + token-shuffled junk, tokenized with a single shared ByteLevel BPE vocabulary (`V=2048`/`4096`) and strict document/file-level split separation. Evaluated head-to-head against Dense, EWC, LwF, Experience Replay (1%–20% and byte-matched), and Joint IID Oracle.

### Track B — Mid-Sequence Causal Switching & Selective Shared-KV Handoff (`tracks/track_b_kv_handoff/`)

Extends document-level routing to **within-sequence** domain switches (e.g., prose → code → SQL or cross-domain entity references inside a single `T=128` context) at **1.00× active transformer FLOPs/token**.

- **Gibbs-consistent strictly causal routers** (`track_b_routing.py`):
  - `route_hmm_hamilton`: Exact Bayesian forward regime-switching HMM filter over per-token raw bigram log-likelihood ratios with sticky transition prior `(1 - p_switch)` and posterior hysteresis.
  - `route_cusum_v2`: Raw-LLR CUSUM change-point detector (fixing the Gibbs-inequality bias in excess-NLL sliding windows that caused high pure-stream false-switch rates in Exp 8A).
- **Selective shared-KV handoff** (`forward_span_selective`):
  - Because attention projections remain frozen and shared across regions, specialist KV caches live in a common geometric space.
  - `l0_head_gate` shares Layer-0 KV across region boundaries **gated per `(token, head)`** on `max_cross - max_self > margin` (allowing cross-boundary induction/entity retrieval when attention peaks sharply) while isolating Layers `1..L-1` (preventing semantic KV contamination).
- **Verified streaming invariants** (`verify_track_b_invariants`): Programmatically verifies single-region bit-exactness, exact equivalence between parallel span execution and token-by-token streaming KV caching, and strict zero-lookahead causality under future-token mutation.

---

## Repository Layout

```text
auction-continual-lm/
├── core/                                    # Shared primitives & foundational prototypes
│   ├── paths.py                             # Centralized repo-relative results/cache paths
│   ├── flops.py                             # Exact analytical FLOP accounting (2 FLOPs/MAC)
│   ├── data.py                              # Synthetic multi-domain benchmark + shared BPE
│   ├── models.py                            # SmallGPT, LightweightBidder, credit assignment
│   ├── allocators.py                        # Baseline 5-allocator equal-FLOP data auction
│   ├── modular_brain.py                     # Single-model auction-routed ModularBrainGPT
│   ├── continual_brain.py                   # Zero-replay continual brain + autonomous spawning
│   └── density_trackers.py                  # HashedBigram+LOO tracker & OOD coherence buffer
├── experiments/                             # Chronological falsification arc (Baseline -> Exp 8B)
│   ├── baseline/                            # Multi-model data auction & initial modular/continual runs
│   ├── exp2_messy_streams/                  # High-overlap, gradual, recurring & junk stress tests
│   ├── exp3_composition_scaling/            # Top-2 cross-region composition & Net2Net width scaling
│   ├── exp4_real_text_emb_ln/               # Per-region emb/head/LN + 4-domain real public-text suite
│   ├── exp5_semantic_shifts/                # Same-style counterfactual shifts & lazy neural-loss hybrid
│   ├── exp6_cl_baselines/                   # Equal-FLOP EWC, LwF, and Experience Replay (1%–10%)
│   ├── exp7_transfer_compression/           # Parent-selection warm start & parent-delta compression
│   ├── exp8a_span_kv_handoff/               # Mid-sequence causal span/CUSUM routing & KV handoff
│   └── exp8b_bridge_delta_composition/      # Zero-shot LoRA Soup composition & multi-parent bridges
├── tracks/                                  # Flagship research tracks
│   ├── track_a_zero_replay_deltas/          # Compact CMM routing, 0% replay deltas, 12-domain scale
│   └── track_b_kv_handoff/                  # Locked raw-LLR HMM/CUSUM + L0-HeadGate selective KV
├── diagnostics/                             # Focused mechanistic probes & offline ablations
└── docs/
    └── EXPERIMENTS.md                       # Detailed stage-by-stage research log & findings
```

> **Note on `exp/1-attn-adapters`**: The early Experiment 1 exploration (per-region attention LoRA adapters prior to the shared-attention design adopted in Exp 2–Track B) is preserved on its own git branch `exp/1-attn-adapters`.

See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the complete experiment-by-experiment breakdown of hypotheses, falsifications, and design fixes.

---

## Setup

Python 3.8+ with PyTorch (CPU or CUDA/MPS):

```bash
pip install -r requirements.txt
# Optional editable install (lets you run scripts from any working directory):
pip install -e . --no-build-isolation
```

By default, all experiment outputs, figures, and downloaded public-corpus caches are written under `./results/`. To redirect outputs and caches elsewhere (e.g., an external drive), set:

```bash
export AUCTION_CLM_RESULTS_DIR=/path/to/results
```

> Real-text benchmarks (`real_data.py`, `real_12dom.py`, `track_b_data.py`) automatically fetch public corpora (Project Gutenberg, GSM8K, PostgreSQL SQL, Stacks Project, IETF RFCs, Redis, ripgrep, webpack) via `curl` on first run and cache tokenized tensors locally. Synthetic benchmarks (`core/data.py`, `messy_data.py`, `cross_ref_data.py`, `cross_ref_v2.py`) run completely offline.

---

## Quickstart Commands

Run all entrypoints as Python modules from the repository root (`python -m ...`):

### 1. Track A — Zero-Replay Continual Deltas

```bash
# 4-domain real public-text dev benchmark (prose, python, math_gsm8k, sql)
python -m tracks.track_a_zero_replay_deltas.run_track_a \
  --dataset real4_v2048 \
  --schedule sequential \
  --methods dense dense_er_5pct zr_full_warm zr_delta_shU16_r8 joint_oracle \
  --seeds 0 \
  --steps-per-stage 120 \
  --tag dev4_quick

# 12-domain real public-text benchmark with locked dev thresholds
python -m tracks.track_a_zero_replay_deltas.run_track_a \
  --dataset real12_v2048_T64 \
  --schedule sequential \
  --methods dense dense_ewc dense_lwf dense_er_5pct zr_delta_shU16_r8 joint_oracle \
  --seeds 0 \
  --steps-per-stage 80 \
  --tag main12_quick

# Generate statistical tables and summary plots
python -m tracks.track_a_zero_replay_deltas.analyze_track_a --help
```

### 2. Track B — Mid-Sequence Causal Switching & Selective KV Handoff

```bash
# Step 1: Calibrate & lock HMM/CUSUM thresholds on calib split (<= 3% warm false-switch cap)
python -m tracks.track_b_kv_handoff.run_track_b --phase calibrate --steps-real 180

# Step 2: Evaluate locked policies on held-out T=128 real text, high-overlap, and cross_ref_v2
python -m tracks.track_b_kv_handoff.run_track_b \
  --phase eval \
  --benchmarks real_v2048_T128 cross_ref_v2 \
  --seeds 0 1 2 \
  --tag track_b_eval

# Step 3: Render publication plots
python -m tracks.track_b_kv_handoff.plot_track_b
```

### 3. Earlier Chronological Experiments (Offline / Fast Entrypoints)

```bash
# Baseline equal-FLOP 4-model data auction (offline synthetic)
python -m experiments.baseline.run_experiment --help

# Modular brain prototype & 4-stage zero-replay continual scaling (offline synthetic)
python -m experiments.baseline.run_modular_experiment --help
python -m experiments.baseline.run_continual_experiment --help

# Experiment 2: Messy continual streams (high-overlap, gradual, recurring + junk)
python -m experiments.exp2_messy_streams.run_messy_continual --help

# Experiment 4: Per-region full emb/head/LN on real public text
python -m experiments.exp4_real_text_emb_ln.run_exp4 --help

# Experiment 5: Same-style semantic shifts & lazy neural-loss hybrid routing
python -m experiments.exp5_semantic_shifts.run_exp5 --help

# Experiment 6: Equal-FLOP continual learning baselines (EWC, LwF, ER)
python -m experiments.exp6_cl_baselines.run_exp6 --help

# Experiment 7: Warm-start parent transfer & parent-delta compression
python -m experiments.exp7_transfer_compression.run_exp7 --help

# Experiment 8A / 8B: Span KV handoff & LoRA Soup / bridge regions
python -m experiments.exp8a_span_kv_handoff.run_exp8a --help
python -m experiments.exp8b_bridge_delta_composition.run_exp8b --help
```

---

## License

MIT — see [LICENSE](LICENSE).
