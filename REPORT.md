# Cairn Technical Report #02: Anti-Cheat Fuzzing, Token-Entropy Diagnostics & Budget-Matched RLVR for Compact Models (`1.7B–2B` Class)

- **Report ID:** `CAIRN-TR-2026-02`
- **Status:** `Active — Round 1 Verified, Round 2 (LFM3-1.7B + 3-Arm RLVR) In Progress` (December 2026)
- **Organization:** [Cairn Artificial Intelligence](https://cairnlab.cv) (`Cairn-Artificial-intelligence/cairn-posttrain`)
- **Hardware:** Free Kaggle `GPU T4 x2` (`32 GB` total VRAM, Turing `sm_75`, no native `bf16`)
- **Machine-Readable Data:** [`report.json`](report.json)

---

## 1. Abstract & Motivation

Standard coding benchmarks overstate the real-world reliability of compact (`1.7B–4B`) models because models frequently pass visible prompt examples via brittle edge-case omissions, hardcoded lookups, or $O(N^2)$ heuristics — and under Reinforcement Learning with Verifiable Rewards (RLVR), naive binary rewards encourage either **reward hacking** or **infinite thinking loops**.

We build an end-to-end verification and post-training stack for Cairn's compact **Motif** model series:

1. **Parametric Anti-Cheat Fuzzing Harness:** 18 algorithmic tasks (`easy / medium / hard`) separating visible prompt tests from hidden edge cases, seeded random fuzzing, and asymptotic complexity traps, backed by static AST cheat filtering and an isolated `python -I` subprocess sandbox.
2. **Zero-Extra-Forward Token-Entropy Profiler:** Exact FP32 Shannon entropy $H_t$, log-probability, top-2 margin, top-20% high-entropy fork tags, and whitespace-safe 10-gram loop spans computed in 64-token VRAM-safe chunks directly from generation logits and persisted to Parquet + DuckDB.
3. **Equal-Rollout-Budget 3-Arm RLVR Ablation (`G = 4` leaves/prompt):** Comparing `Vanilla GRPO` against `Dr.GRPO + DAPO (Clip-Higher + Dynamic Sampling + Token-Level Loss) + 80/20 High-Entropy Mask` and `SAPO (Qwen arXiv:2511.20347) + Equal-Budget Tree-GRPO (2 pilot stems forked at peak H_t → 4 leaves)`.

---

## 2. Verified Round 1 Results (Kaggle `2×T4`, Dec 2026)

![Round 1 Kaggle 2xT4 Diagnostics](assets/kaggle_baseline_round1_overthinking_trap.png)

| Model | Mode | Budget (`max_new_tokens`) | Full Fuzz Pass@1 | Public Pass | Anti-Cheat Gap | Loop% | Avg Tokens | Pass / 1k Tok | Mean $H_t$ | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `google/gemma-4-E2B-it` | `non_thinking` | 1024 | **83.3%** (`15/18`) | 83.3% | **0.0%** | 11.1% | 679.6 | 1.23 | 0.152 | 1076.6s |
| `Qwen/Qwen3.5-2B` | `non_thinking` | 1024 | **55.6%** (`10/18`) | 63.9% | **8.3%** | 5.6% | **272.8** | **2.04** | 0.369 | 453.4s |
| `LiquidAI/LFM3-1.7B` | `non_thinking` | 1024 | **44.4%** (`8/18`) | 44.4% | **0.0%** | **0.0%** | 964.7 | 0.46 | 0.584 | 2762.7s *(no-cache)* |
| `LiquidAI/LFM3-1.7B` | `thinking` | 2048 | **33.3%** (`6/18`) | 33.3% | **0.0%** | **44.4%** | 1845.0 | 0.18 | 0.629 | 9877.3s *(no-cache)* |
| `google/gemma-4-E2B-it` | `thinking` | 1024 | `0.0%` (`0/18`) | 0.0% | 0.0% | 5.6% | 1024.0 | 0.00 | — | — |
| `Qwen/Qwen3.5-2B` | `thinking` | 1024 | `0.0%` (`0/18`) | 0.0% | 0.0% | 5.6% | 1024.0 | 0.00 | — | — |

### 2.1 Empirical Findings Confirmed Across All 3 Late-2026 Architectures

1. **Monotonic Entropy–Accuracy Law:** Across three distinct model families (`Gemma 4` PLE-Transformer, `Qwen3.5` DeltaNet-Hybrid, `LFM3` Conv-Hybrid), mean token entropy $H_t$ scales inversely with full-fuzz Pass@1: `0.152 nats → 83.3%`, `0.369 nats → 55.6%`, `0.584 nats → 44.4%`, `0.629 nats → 33.3%`.
2. **Thinking-Mode Regression & Overthinking Cliff:** Even with a doubled `2048`-token budget, `LFM3-1.7B` **dropped** from `44.4%` (`0.0%` loops) in `non_thinking` to `33.3%` (**`44.4%` loop rate**) in `thinking`. Under `1024` tokens, both `Gemma 4 E2B-it` and `Qwen3.5-2B` truncated mid-thought on `18/18` tasks (`0.0%`).
3. **Real Anti-Cheat Gap & Live 80/20 Fork Tokens:** `Qwen3.5-2B (non_thinking)` exhibited an **`8.3%` Anti-Cheat Gap** (`63.9%` public vs `55.6%` full fuzz) while achieving the highest compute efficiency (**`2.04 pass/1k tok`**). Live top-20% entropy fork logging on `LFM3-1.7B` surfaced exact reasoning pivot tokens: `'Let'` (`H=1.956`), `'But'` (`H=1.952`), `'we'` (`H=1.920`), `'but'` (`H=1.816`), `'for'` (`H=1.780`).
4. **Entropy Signatures Distinguish Failure Modes:** Passing trajectories stay in `0.10–0.30 nats` with a clean mid-generation planning peak around `35%`; non-loop failures hover at `0.40–0.50 nats`; repetition loops spike early (`0.53 nats`) before collapsing downward (`→ 0.31 nats`).

---

## 3. Active Stage Queue (In Progress via `kaggle_2xt4_staged_suite.ipynb`)

| Stage | Experiment | Status |
|---|---|---|
| **Stage 1–4** | Full 3-way late-2026 architecture comparison (`LiquidAI/LFM3-1.7B` vs `Qwen/Qwen3.5-2B` vs `google/gemma-4-E2B-it`, `non_thinking @ 1024` + `thinking @ 2048`) | Ready to execute |
| **Stage 5 (Arm 1)** | `Vanilla GRPO` (`G = 4`, binary reward, symmetric clip `[0.8, 1.2]`, std norm, all tokens) | Ready to execute |
| **Stage 6 (Arm 2)** | `Dr.GRPO + DAPO (Clip-Higher [0.80, 1.28], Dynamic Sampling, Token-Level Loss) + 80/20 High-Entropy Mask + Compute-Budgeted Reward` | Ready to execute |
| **Stage 7 (Arm 3)** | `SAPO (Qwen arXiv:2511.20347) + Equal-Budget Tree-GRPO (2×2 = 4 leaves from peak H_t) + 80/20 Mask` | Ready to execute |
| **Stage 8** | Post-RLVR held-out generalization eval across all 18 tasks (including unseen `hard` tasks + fresh `fuzz_seed = 2027`) | Ready to execute |

---

## 4. Failed Experiments & Systems Lessons (Documented Live)

1. **`LiquidAI/LFM3-1.7B` Dual Failure Under `transformers 5.27` (Hub Kernel Crash + Conv-Cache Desync):** First, `transformers 5.27` auto-downloaded `kernels-community/mamba-ssm (v7)` whose `causal_conv1d_fn` signature mismatched `LFM3` (`Fix: USE_HUB_KERNELS=NO + use_kernels=False`). Second, with `use_cache=True` under `transformers 5.x`'s new cache API, `LFM3`'s hybrid short-conv state desynchronized and collapsed into `100%` repetition loops (`p80 H = 1.008` identical across tasks). Forcing `use_cache=False` fully restored coding accuracy (`8/18 = 44.4%`, `0%` loops), at the cost of quadratic decode latency (`2762s` in `non_thinking`, `9877s` in `thinking @ 2048`) — disqualifying `LFM3` as a fast `transformers 5.x` RLVR base in favor of `Qwen/Qwen3.5-2B`.
2. **Silent Software-Emulated `bf16` Slowdown on Tesla T4:** PyTorch `2.11`'s `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`, falsely reporting `bf16` support on Turing `sm_75` (`Gemma 4` decoded at `~11 tok/s`). **Fix:** check `torch.cuda.is_bf16_supported(including_emulation=False)` so Gemma 4 routes cleanly to `4-bit NF4 + fp32` compute on T4 without `fp16` NaN overflow.
3. **`tracemalloc` Timing Distortion:** Enabling `tracemalloc` during `perf_counter()` execution slowed `hard_min_ship_capacity` to `126.7 ms` (failing the `120 ms` complexity threshold on the true oracle). **Fix:** decoupled into a clean wall-clock timing pass followed by a separate `tracemalloc` memory-measurement pass.
4. **Python Indentation False Positives in Loop Detection:** Naive token n-gram matching flagged standard 4-space Python indentation blocks as repetition loops (`88.9%` false positive rate in toy smoke tests). **Fix:** non-overlapping 10-grams ignoring whitespace-only tokens.

---

## 5. Citation

```bibtex
@techreport{cairn2026posttrain02,
  title       = {Anti-Cheat Fuzzing, Token-Entropy Diagnostics, and Budget-Matched RLVR for Compact Language Models},
  author      = {{Cairn Artificial Intelligence}},
  year        = {2026},
  month       = {December},
  number      = {CAIRN-TR-2026-02},
  url         = {https://github.com/Cairn-Artificial-intelligence/cairn-posttrain},
  note        = {Open research report (Active), https://cairnlab.cv}
}
```
