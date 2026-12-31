# Research Arc & Experiment Guide

This document traces the chronological progression of hypotheses, falsifications, and architectural fixes across the codebase—from initial equal-FLOP data auctions through the two flagship tracks (**Track A** and **Track B**).

---

## Stage 0 — Foundations (`core/`, `experiments/baseline/`)

1. **Equal-FLOP Data Auction (`core/allocators.py`, `experiments/baseline/run_experiment.py`)**
   - *Question*: When multiple small causal transformers compete for batches from a multi-domain stream under a strict equal-total-FLOP budget (`core/flops.py`), does auction-based allocation outperform uniform random routing and loss filtering?
   - *Mechanism*: Lightweight convolutional bidder heads (`LightweightBidder`) paired with low-lag EMA validation probes and low-rank LM-head gradient credit assignment (`core/models.py`).
2. **Single-Model Modular Brain (`core/modular_brain.py`, `experiments/baseline/run_modular_experiment.py`)**
   - *Question*: Can auction routing move *inside* a single shared-backbone Transformer (`ModularBrainGPT`), giving each region its own FFN parameters while sharing embeddings and attention?
   - *Comparison*: Evaluated against Dense and Standard Load-Balanced MoE at matched total FLOPs.
3. **Zero-Replay Continual Brain (`core/continual_brain.py`, `experiments/baseline/run_continual_experiment.py`)**
   - *Question*: Can a modular brain start with a single region on a 4-stage sequential curriculum (0% old-domain replay, 0 task labels), freeze mature regions, and autonomously spawn new regions when out-of-distribution (OOD) loss and distance spike?

---

## Experiment 1 — Per-Region Attention LoRA (`exp/1-attn-adapters` branch)

- *Question*: Does adding per-region LoRA adapters to attention projections improve continual specialization enough to justify the extra compute and breaking a shared attention geometry?
- *Outcome*: Preserved on branch `exp/1-attn-adapters`. Subsequent experiments (Exp 4 onward, especially Track B's shared-KV handoff) deliberately keep attention frozen and shared after Stage 0 so cross-region representations and KV caches remain aligned.

---

## Experiment 2 — Messy Continual Streams (`experiments/exp2_messy_streams/`)

- *Stress tests* (`messy_data.py`, `run_messy_continual.py`): Designed to break the initial `continual_brain.py` prototype under:
  1. High-overlap English domains (2–3σ Mahalanobis separation instead of clean synthetic domains),
  2. Gradual transitions and recurring domains, and
  3. Unigram-matched token-shuffled **junk** bursts (testing whether the spawner hallucinates regions on pure noise).
- *Fix* (`core/density_trackers.py`, `messy_variants.py`): Replaced naive density scoring with an outlier-resistant `HashedBigramTracker` + causal `OODCoherenceBuffer` using leave-one-out (LOO) bigram mutual information so incoherent junk fails to trigger spawning while coherent novel domains pass.

---

## Experiment 3 — Top-2 Composition & Capacity Scaling (`experiments/exp3_composition_scaling/`)

- *Part A*: Tests cross-region **Top-2 composition** vs. Top-1 routing, Dense, and Switch MoE at equal FLOPs (`composition_scaling.py`).
- *Part B*: Tests **demand-driven asymmetric capacity scaling** via function-preserving Net2Net width expansion (`ffn` widening) when a single region absorbs sustained high load.

---

## Experiment 4 — Real Public Text & Full Per-Region Emb/Head/LN (`experiments/exp4_real_text_emb_ln/`)

- *Benchmark* (`real_data.py`): Moves off synthetic templates to 4 genuinely distinct public corpora tokenized with a single shared `V=2048` ByteLevel BPE tokenizer and strict book/file-level split separation:
  - `prose` (Project Gutenberg novels), `python` (stdlib `.py`), `math_gsm8k` (GSM8K word problems), `sql` (PostgreSQL regression `.sql`), plus token-shuffled `junk`.
- *Failure mode uncovered* (`diagnostics/diag_real_text.py`, `plot_real_diag.py`):
  1. Sharing `tok_emb`, `lm_head`, and `LayerNorm` across vastly different real-text distributions creates a severe representational bottleneck.
  2. With `V=2048`, a small bigram hash table (`H=16381`) suffers ~67–87% bucket collisions, collapsing excess-NLL separation and causing the OOD coherence buffer to hallucinate high mutual information on shuffled junk.
- *Fixes* (`exp4_models.py`, `exp4_variants.py`):
  1. Per-region full `tok_emb`, `lm_head`, and `LayerNorm` (plus optional positional embeddings).
  2. `PrequentialBigramTracker` with `H=262141` and out-of-sample prequential baseline tracking (`mu_nll`, `std_nll`), restoring 3–5 nat domain separation while keeping junk rejected.

---

## Experiment 5 — Subtle Same-Style Semantic Shifts (`experiments/exp5_semantic_shifts/`)

- *Falsification test* (`semantic_data.py`): Constructs counterfactual knowledge-graph worlds in identical natural English templates where paired entities are separated by ≥4 neutral tokens—making theoretical 1-gram through 4-gram KL divergence **zero**—alongside same-syntax real corpora (`real_py_stdlib` subsystems and 4 individual Gutenberg novels).
- *Outcome* (`neural_familiarity.py`, `run_exp5.py`): Cleanly falsifies both pure bigram density trackers and frozen Stage-0 hidden-state prototype routing on same-style shifts, and validates a **lazy neural-loss hybrid** that invokes FLOP-billed realized-loss tie-breaking only on ambiguous sequences.

---

## Experiment 6 — Steelmanned Continual-Learning Baselines (`experiments/exp6_cl_baselines/`)

- *Benchmark* (`cl_baselines.py`, `run_exp6.py`): Head-to-head comparison on `real_v2048` at strict equal total FLOPs against:
  - Online & classic multi-anchor **EWC** (diagonal Fisher, given oracle task boundaries),
  - **Learning without Forgetting (LwF)** (distillation from previous snapshot, oracle boundaries),
  - **Reservoir Experience Replay (ER)** at 1%, 2%, 5%, and 10% replay budgets,
  - **Dense** sequential baseline and **Joint IID Oracle**.
- *Takeaway*: Establishes the exact loss, forgetting, and storage Pareto frontier that later compression tracks must beat honestly.

---

## Experiment 7 — Warm-Start Forward Transfer & Parent-Delta Compression (`experiments/exp7_transfer_compression/`)

- *Question*: Can a newly spawned child select its best frozen parent by realized loss (positive forward transfer) and store only a **compressed delta** relative to that parent instead of full per-region weights?
- *Architecture* (`transfer_models.py`, `run_exp7.py`): Evaluates parent-selection warm starts and low-rank / sparse / shared-`U` embedding+head deltas + FFN LoRA deltas (`delta_eh_shU32_hb_r8`, `delta_eh_shU16_hb_r8`).
- *Audit findings motivating Track A*:
  1. Even when child LM weights were compressed, the `H=262141` float32 bigram tracker (~1.06 MB/region) and `LightweightBidder` dominated real end-to-end bytes.
  2. During infant warmup, `dist == 0` allowed warm-started children to alias and steal traffic from older regions.

---

## Experiment 8A & 8B — Within-Sequence Routing & Multi-Parent Composition

- **Experiment 8A (`experiments/exp8a_span_kv_handoff/`)**:
  - Introduces mid-sequence span/CUSUM routing over frozen shared-attention KV caches (`span_kv_handoff.py`) and the `cross_ref_v512` cross-boundary entity reference benchmark (`cross_ref_data.py`).
  - Surfacing two issues solved in Track B: excess-NLL sliding windows had high pure-stream false-switch rates due to Gibbs-inequality bias, and un-gated full cross-region KV sharing contaminated deeper layers.
- **Experiment 8B (`experiments/exp8b_bridge_delta_composition/`)**:
  - Tests zero-shot on-the-fly linear delta composition (**"LoRA Soup"**) at ~1.0× active FLOPs and autonomous multi-parent **bridge regions** on mixed compositional benchmarks (`exp8b_data.py`, `exp8b_models.py`, `run_exp8b.py`).

---

## Track A — Zero-Replay Continual Deltas at 12-Domain Scale (`tracks/track_a_zero_replay_deltas/`)

Resolves the Experiment 7 audit end-to-end:

1. **Compact CMM routing (`compact_routing.py`)**: `CompactCMMTracker` packs unigram (`uint8`) + 2-row nibble-packed `uint4` Count-Mean-Min bigram sketches into **18.5 KB/region** (`V=2048`) / **20.5 KB/region** (`V=4096`), freeing active `uint16` counters on freeze.
2. **Zero-bidder, zero-replay routing**: Eliminates `LightweightBidder` and its replay buffer; seeds infant LOO baselines (`seed_clean`) immediately from coherent OOD sequences to prevent warm-start traffic stealing.
3. **Shared-subspace parent deltas (`zero_replay_brain.py`)**: `V2ChildDelta` stores tiny `(r_shared, d)` coefficients against a frozen global SVD basis `U_shared` plus FFN LoRA (`r_ff`) and LayerNorms.
4. **Locked-threshold scaling & ER crossover (`real_12dom.py`, `run_track_a.py`, `plot_fig3_crossover.py`, `plot_fig4_scale12.py`)**:
   - Hyperparameters locked on `real4_v2048` (`locked_thresholds.json`) and evaluated untouched on 12 held-out real public-text domains (`V=2048, T=64` and scaled `L=4, d=128, T=128, V=4096`).
   - Measures real 1-pass long-stream storage scaling against ER-1%..20% and byte-matched ER (no extrapolations).

---

## Track B — Locked-Threshold Causal Switching & Selective KV Handoff (`tracks/track_b_kv_handoff/`)

Resolves the Experiment 8A routing stability and KV-contamination bottlenecks at `T=128`:

1. **Realistic `T=128` benchmarks (`track_b_data.py`, `cross_ref_v2.py`)**: Longer real-text multi-domain sequences (`real_v2048_T128`), high-overlap streams, and multi-entity cross-boundary reference tasks (`cross_ref_v2`).
2. **Calibration-locked raw-LLR routers (`track_b_routing.py`, `run_track_b.py`)**: `route_hmm_hamilton` (Bayesian forward regime-switching HMM) and `route_cusum_v2` (raw-LLR CUSUM) calibrated strictly on the calibration split under a warm false-switch cap (`--target-warm-fsw 0.030`), then locked for 5-seed held-out evaluation.
3. **Layer-0 head-gated selective KV (`l0_head_gate`)**: Isolates Layers `1..L-1` across region boundaries while gating Layer-0 cross-region KV per `(token, head)` on `max_cross - max_self > margin`—preserving cross-boundary induction/entity retrieval without deeper-layer contamination, verified bit-for-bit against a streaming KV-cache reference (`verify_track_b_invariants`).
4. **Mechanistic diagnostics (`diagnostics/diag_router_and_kv.py`, `diag_kv_and_scale.py`, `diag_sparse_gate.py`, `diag_trigram_router.py`)**: Isolate Gibbs-inequality bias, layer-by-layer KV transfer, sparse peak-margin gating, and trigram router ablations.
