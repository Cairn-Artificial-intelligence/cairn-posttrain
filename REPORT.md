# Cairn Technical Report #02: Anti-Cheat Fuzzing, Token-Entropy Diagnostics & Budget-Matched RLVR for Compact Models (`1.7B–2B` Class)

- **Report ID:** `CAIRN-TR-2026-02`
- **Status:** `Completed — Round 1 Architecture Showdown & Round 2 Equal-Budget 3-Arm RLVR Ablation Verified` (December 2026)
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

## 3. Verified Round 2 Results — Equal-Budget 3-Arm RLVR Ablation (Kaggle `2×T4`, `15,253.8s`)

All three RLVR arms were trained from the exact same `Qwen/Qwen3.5-2B` checkpoint (`non_thinking` mode, LoRA `r=32, α=64`, FP32 master adapter weights, `25` steps × `2` prompts/step × `G = 4` leaves/prompt = `200` rollouts per arm) strictly on the `12` `[easy, medium]` tasks, then evaluated blind on all `18` tasks (including `6` unseen `hard` tasks) under a fresh `fuzz_seed = 2027`.

![3-Arm RLVR Training Curves](assets/kaggle_rlvr_3arm_ablation.png)

![Post-RLVR Held-Out Generalization Diagnostics](assets/kaggle_post_rlvr_heldout_diagnostics.png)

| Variant (`Qwen/Qwen3.5-2B`, `seed=2027`) | Pass@1 (All 18) | Easy (6) | Med (6) | Hard (6, unseen) | Anti-Cheat Gap | Hack% | Loop% | Avg Tokens | Pass / 1k Tok | Runtime | Mean $H_t$ | P80 $H_t$ | Train Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Arm 2: Dr.GRPO + DAPO + 80/20`** | **50.0%** (`9/18`) | **83.3%** | **50.0%** | 16.7% | **6.5%** | **0.0%** | **0.0%** | **155.8** | **3.21** | **0.87 ms** | **0.192** | **0.256** | 3872.3s |
| `Base Qwen3.5-2B` | **50.0%** (`9/18`) | 66.7% | **50.0%** | **33.3%** | 8.3% | **0.0%** | **0.0%** | 233.5 | 2.14 | 3.24 ms | 0.321 | 0.578 | — |
| `Arm 1: Vanilla GRPO` | 44.4% (`8/18`) | 66.7% | 33.3% | **33.3%** | 16.7% | 5.6% | 5.6% | 328.1 | 1.35 | 176.67 ms | 0.457 | 0.912 | 6327.7s |
| `Arm 3: SAPO + Tree-GRPO` | 38.9% (`7/18`) | 66.7% | 33.3% | 16.7% | 15.7% | 11.1% | **0.0%** | 169.9 | 2.29 | 197.13 ms | 0.220 | 0.322 | 3369.7s |

### 3.1 Key Empirical Takeaways from Equal-Budget RLVR

1. **`Dr.GRPO + DAPO + 80/20` (`Arm 2`) Decisively Beats `Vanilla GRPO` (`Arm 1`):**
   - **Zero reward hacking & zero loops** (`0.0%` vs `5.6%` hack and `5.6%` loop in `Vanilla GRPO`), shrinking the Anti-Cheat Gap from `8.3% → 6.5%` (while `Vanilla GRPO` doubled it to `16.7%`).
   - **Pareto compute-efficiency jump:** cut mean generation length by **`-33.3%`** (`233.5 → 155.8 tok`), lifted **`Pass / 1k Tok` by `+50.0%`** (`2.14 → 3.21`), cut generated-code execution latency by **`3.7×`** (`3.24 ms → 0.87 ms`), and boosted `Easy` Pass@1 from `66.7% → 83.3%` (`+16.6%`).
   - **Clean entropy convergence:** converged to `100%` pass rate on train batches by step 25 (`mean_entropy 0.093`, held-out `0.192`), whereas `Vanilla GRPO` suffered entropy explosion (`0.457` held-out, `P80 = 0.912`) and response bloat (`328.1 tok`, `1.63×` slower training wall time).
2. **Honest Failure Analysis — Why Unseen `Hard` Dipped (`Arm 2`) and `Arm 3` Over-Sharpened:**
   - On only `12` training tasks (`[easy, medium]`), `Arm 2`'s immediate length-budget reward pressure shortened outputs globally (`Hard` avg tokens dropped `314.8 → 173.3 tok`), under-allocating code structure on unseen `Hard` tasks (`33.3% → 16.7%`).
   - `Arm 3 (SAPO + Tree-GRPO)` ran fastest (`3369.7s`) and reached `87.5%` on train batches, but without a KL anchor or broader task pool its peak-entropy tree forks sharpened memorization on the `12` tasks, producing `11.1%` (`2/18`) `hardcoding_hack` failures and `38.9%` held-out Pass@1.
3. **Direct Engineering Transfer to `CAIRN-TR-2026-03` (`Motif-Rust`):**
   - Adopt **`Dr.GRPO + DAPO + 80/20`** as Cairn's default RLVR objective.
   - Replace the 12-task toy pool with **`126+` disjoint compiler-verified tasks** (`MultiPL-E humaneval-rs [30..155]`) preceded by broad `Strandset-Rust-v1` SFT.
   - Decouple length control into **Two-Phase `Long2Short` RLVR** (Phase 1: pure accuracy + compiler soundness with zero length penalty; Phase 2: conciseness bonus *only* on passing code) combined with **`MGPO` difficulty weighting** (`w(q) ∝ p(q)(1 - p(q))`).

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
  note        = {Open research report (Completed), https://cairnlab.cv}
}
```
