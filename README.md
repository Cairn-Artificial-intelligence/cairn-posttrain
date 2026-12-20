# Cairn Post-Train — Anti-Cheat Fuzzing, Token-Entropy Diagnostics & Late-2026 RLVR

<p align="left">
  <a href="https://cairnlab.cv"><img src="https://img.shields.io/badge/Lab-Cairn%20AI-111111?style=flat-square" alt="Cairn AI"></a>
  <a href="https://huggingface.co/CairnLab"><img src="https://img.shields.io/badge/Hugging%20Face-CairnLab-FFD21E?style=flat-square" alt="Hugging Face"></a>
  <a href="REPORT.md"><img src="https://img.shields.io/badge/Report-TR--02%20Verified-059669?style=flat-square" alt="Technical Report"></a>
  <img src="https://img.shields.io/badge/Tests-25%2F25%20Passing-059669?style=flat-square" alt="Tests">
  <img src="https://img.shields.io/badge/Stack-Pure%20PyTorch%20%2B%20DuckDB-EA580C?style=flat-square" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748B?style=flat-square" alt="Apache 2.0">
</p>

**Cairn Post-Train** is the open post-training, verification, and trajectory-diagnostics stack of **[Cairn Artificial Intelligence](https://cairnlab.cv)**. It is built to turn compact open-weight models (`1.7B–4B`, powering the **Motif** model series such as `motif-code-2b` and future `motif-rust-3b`) into reliable, non-reward-hacking domain specialists on accessible hardware (**Kaggle `GPU T4 x2`**, 32 GB VRAM).

> **Full Technical Report (website & publication ready):** [`REPORT.md`](REPORT.md) · Machine-readable metrics: [`report.json`](report.json)

---

## Live Kaggle `2×T4` Diagnostics — Round 1 Findings

![Kaggle 2xT4 Baseline Round 1 — Overthinking Cliff & Entropy Separation](assets/kaggle_baseline_round1_overthinking_trap.png)

| Model (`Kaggle 2×T4`, `seed = 1337`) | Mode | Full Fuzz Pass@1 | Public Pass | Anti-Cheat Gap | Loop% | Avg Tokens | Pass / 1k Tok | Mean $H_t$ | P80 $H_t$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `google/gemma-4-E2B-it` | `non_thinking @ 1024` | **83.3%** (`15/18`) | 83.3% | **0.0%** | 11.1% | 679.6 | 1.23 | 0.152 | — |
| `Qwen/Qwen3.5-2B` | `non_thinking @ 1024` | **55.6%** (`10/18`) | 63.9% | **8.3%** | 5.6% | **272.8** | **2.04** | 0.369 | — |
| `LiquidAI/LFM3-1.7B` *(no-cache fix)* | `non_thinking @ 1024` | **44.4%** (`8/18`) | 44.4% | **0.0%** | **0.0%** | 964.7 | 0.46 | 0.584 | 1.150 |
| `LiquidAI/LFM3-1.7B` *(no-cache fix)* | `thinking @ 2048` | **33.3%** (`6/18`) | 33.3% | **0.0%** | **44.4%** | 1845.0 | 0.18 | 0.629 | 1.288 |
| `google/gemma-4-E2B-it` | `thinking @ 1024` | `0.0%` (`0/18`) | 0.0% | 0.0% | 5.6% | 1024.0 | 0.00 | — | — |
| `Qwen/Qwen3.5-2B` | `thinking @ 1024` | `0.0%` (`0/18`) | 0.0% | 0.0% | 5.6% | 1024.0 | 0.00 | — | — |

**Key empirical discoveries (3-Architecture Showdown):**
- **Monotonic Entropy–Accuracy Law Across 3 Distinct Architectures:** Mean generation entropy $H_t$ predicts full-fuzz Pass@1 monotonically across PLE-Transformer (`Gemma 4 E2B`: `0.152 nats → 83.3%`), DeltaNet-Hybrid (`Qwen3.5-2B`: `0.369 nats → 55.6%`), and Conv-Hybrid (`LFM3-1.7B`: `0.584 nats → 44.4%`).
- **Overthinking Hurts Small Models:** Enabling `thinking @ 2048` on `LFM3-1.7B` **dropped** Pass@1 from `44.4%` to `33.3%` while spiking `Loop%` from `0.0%` to **`44.4%`** (and `thinking @ 1024` collapsed both `Gemma 4` and `Qwen3.5` to `0/18` mid-thought).
- **80/20 Fork Tokens Confirmed Live:** Top high-entropy fork tokens in `LFM3-1.7B` are discourse/branch pivots (`'Let'` `H=1.956`, `'But'` `H=1.952`, `'we'` `H=1.920`, `'but'` `H=1.816`, `'for'` `H=1.780`).
- **Clear RLVR Base Winner:** `Qwen/Qwen3.5-2B` (`non_thinking`) dominates Pareto efficiency (**`2.04 pass/1k tok`**, `272.8` tokens, native KV cache) with ideal `55.6%` headroom and an `8.3%` Anti-Cheat Gap to eliminate via RLVR.

---

## Round 2 Verified Results — Equal-Budget 3-Arm RLVR (`Qwen/Qwen3.5-2B`, `4.2h` on `2×T4`)

![3-Arm Equal-Budget RLVR Ablation Curves](assets/kaggle_rlvr_3arm_ablation.png)

| Variant (`held-out seed=2027`) | Pass@1 (All) | Easy | Med | Hard (unseen) | Anti-Cheat Gap | Hack% | Loop% | Avg Toks | Pass / 1k Tok | Runtime | Mean $H_t$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Arm 2: Dr.GRPO + DAPO + 80/20`** | **50.0%** | **83.3%** | **50.0%** | 16.7% | **6.5%** | **0.0%** | **0.0%** | **155.8** | **3.21** | **0.87 ms** | **0.192** |
| `Base Qwen3.5-2B` | **50.0%** | 66.7% | **50.0%** | **33.3%** | 8.3% | 0.0% | 0.0% | 233.5 | 2.14 | 3.24 ms | 0.321 |
| `Arm 1: Vanilla GRPO` | 44.4% | 66.7% | 33.3% | **33.3%** | 16.7% | 5.6% | 5.6% | 328.1 | 1.35 | 176.7 ms | 0.457 |
| `Arm 3: SAPO + Tree-GRPO` | 38.9% | 66.7% | 33.3% | 16.7% | 15.7% | 11.1% | 0.0% | 169.9 | 2.29 | 197.1 ms | 0.220 |

> **Full analysis (including honest failure diagnosis for unseen `Hard` dip & `Arm 3` memorization):** see [`REPORT.md`](REPORT.md#3-verified-round-2-results--equal-budget-3-arm-rlvr-ablation-kaggle-2t4-152538s). All lessons transfer directly into **[`Cairn-Artificial-intelligence/cairn-motif-rust`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust)** (`CAIRN-TR-2026-03`).

---

## Architecture & Modules

| Module | File(s) | Capabilities |
|---|---|---|
| **1. Parametric Anti-Cheat Fuzzing Harness** | [`tasks.py`](src/track_b/tasks.py), [`verifier.py`](src/track_b/verifier.py) | 18 parametric algorithmic tasks (`6 easy / 6 medium / 6 hard`), AST cheat/escape/hardcoding blocker, isolated `python -I` subprocess sandbox, decoupled clean latency vs `tracemalloc` pass, asymptotic $O(N^2)$/exponential stress traps, compute-budgeted shaped reward |
| **2. Zero-Extra-Forward Entropy Profiler** | [`entropy_profiler.py`](src/track_b/entropy_profiler.py), [`eval_baseline.py`](scripts/eval_baseline.py), [`merge_eval_runs.py`](scripts/merge_eval_runs.py) | Exact FP32 Shannon entropy $H_t$ (`-inf`-safe) in VRAM-safe chunks directly from generation logits, top-20% fork tagging (*Beyond the 80/20 Rule*), whitespace-safe 10-gram loop detector, Parquet + pure-Python DuckDB SQL analytics, 4-panel PNG & offline HTML heatmaps |
| **3. Late-2026 Pure-PyTorch RLVR Engine** | [`rlvr.py`](src/track_b/rlvr.py), [`plot_rlvr_ablation.py`](scripts/plot_rlvr_ablation.py) | Equal-leaf-budget (`G = 4`) 3-arm suite: **Arm 1** `Vanilla GRPO` vs **Arm 2** `Dr.GRPO + DAPO (Clip-Higher [0.80, 1.28], Dynamic Sampling, Token-Level Loss) + 80/20 High-Entropy Mask + Auto-Curriculum` vs **Arm 3** `SAPO (Qwen arXiv:2511.20347) + Equal-Budget Tree-GRPO (2×2 = 4 leaves forked at peak H_t)` |
| **4. Universal 2026 Model Loader** | [`hf_loader.py`](src/track_b/hf_loader.py), [`formatting.py`](src/track_b/formatting.py) | Supports `LiquidAI/LFM3-*` (auto `trust_remote_code`, disables broken Hub mamba kernels), `google/gemma-4-*` (`AutoModelForMultimodalLM` + T4 `sm_75` 4-bit NF4 + `fp32` NaN-overflow guard + `<|channel>thought`), `Qwen/Qwen3.5-*` (`AutoModelForImageTextToText` + `<think>`) |
| **5. Dual-Mode SFT, Sequential RW-OPD & Leak Audit** | [`sft.py`](src/track_b/sft.py), [`rw_opd.py`](src/track_b/rw_opd.py), [`audit.py`](src/track_b/audit.py) | Masked `thinking`/`non_thinking` SFT + parallel tool calling, 4-stage sequential Low-VRAM `RW-OPD` (`Qwen3.5-2B ← Qwen3.5-9B` 4-bit), 6-filter benchmark leakage auditor |

---

## Quick Start

### Staged Kaggle `2×T4` Notebook (Recommended)

Open **[`notebooks/kaggle_2xt4_staged_suite.ipynb`](notebooks/kaggle_2xt4_staged_suite.ipynb)** on Kaggle (**Accelerator: `GPU T4 x2`**, **Internet: `ON`**, Secret **`HF_TOKEN`** for gated Gemma 4 & CairnLab push). Every model eval and every RLVR arm runs in its **own independent cell** with automatic Parquet merging (`scripts/merge_eval_runs.py`) and post-RLVR held-out generalization eval (`fuzz_seed=2027`).

### Local Unit Tests & Smoke Run (CPU / Windows / Linux)

```bash
git clone https://github.com/Cairn-Artificial-intelligence/cairn-posttrain.git
cd cairn-posttrain
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
pytest -v
python scripts/eval_baseline.py --backend toy --out-dir runs/toy_eval
python -m track_b.rlvr --config configs/rlvr_toy_local.yaml
```

---

## Related Cairn Repositories

- **[`Cairn-Artificial-intelligence/cairn-arch`](https://github.com/Cairn-Artificial-intelligence/cairn-arch)** — Pre-training architecture & optimizer scaling (`50M → 150M`, Pure JAX / TPU v5e-1).
- **[`huggingface.co/CairnLab`](https://huggingface.co/CairnLab)** — Model weights (**Motif / Chord / Cadenza**), evaluation trace datasets, and interactive Entropy Explorer Space.
- **[`cairnlab.cv`](https://cairnlab.cv)** — Cairn Artificial Intelligence research portal.
