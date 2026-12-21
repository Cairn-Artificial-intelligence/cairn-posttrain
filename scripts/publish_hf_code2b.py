#!/usr/bin/env python3
"""Publish CairnLab/motif-code-2b-rlvr (CAIRN-TR-2026-02 Arm 2 Dr.GRPO+DAPO+80/20 LoRA adapter on Qwen3.5-2B)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")


def _retry(label: str, fn: Callable[[], T], attempts: int = 8, base_delay: float = 2.0) -> T:
    last_exc: Exception | None = None
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}".lower()
            transient = any(
                k in msg
                for k in ("eof", "ssl", "connect", "timeout", "remoteprotocol", "reset", "broken pipe", "502", "503", "504")
            )
            if not transient or i == attempts:
                raise
            last_exc = exc
            wait = min(base_delay * i, 12.0)
            print(f"  [retry {i}/{attempts}] {label} -> {type(exc).__name__}; waiting {wait:.1f}s...", flush=True)
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc


MODEL_CARD = """---
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
library_name: peft
base_model: Qwen/Qwen3.5-2B
tags:
  - cairn
  - motif
  - python
  - code
  - rlvr
  - dapo
  - dr-grpo
  - ablation
---

<p align="center">
  <img src="https://huggingface.co/spaces/CairnLab/README/resolve/main/assets/motif.jpg" alt="Motif" width="140" style="border-radius: 10px;" />
</p>

# Cairn `Motif-Code-2B-RLVR` (`CAIRN-TR-2026-02` — 3-Arm Equal-Budget RLVR Ablation Winner)

This repository publishes the winning **`Arm 2: Dr.GRPO + DAPO + 80/20 High-Entropy Fork Mask`** LoRA adapter trained on top of Apache-2.0 [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) from **[Cairn Artificial Intelligence](https://cairnlab.cv)** Technical Report **`CAIRN-TR-2026-02`**.

- **Code & Anti-Cheat Fuzz Harness (Apache-2.0):** [`Cairn-Artificial-intelligence/cairn-posttrain`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain)
- **Full Technical Report:** [`REPORT.md`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain/blob/main/REPORT.md)
- **Companion Post-Mortem (`CAIRN-TR-2026-03B`):** [`CairnLab/motif-rust-3b/POSTMORTEM_PAPER.md`](https://huggingface.co/CairnLab/motif-rust-3b/blob/main/POSTMORTEM_PAPER.md)

<p align="center">
  <img src="assets/rlvr_ablation.png" alt="3-Arm RLVR Ablation" width="96%" />
</p>

---

## Verified 3-Arm Equal-Budget RLVR Results (`25` steps, `G=4`, Held-Out `seed=2027`, Kaggle `2×T4`)

| Variant | Pass@1 (All 18) | Easy | Med | Hard *(unseen)* | Anti-Cheat Gap | Hack% | Loop% | Avg Toks | Pass/1k Tok | Runtime | Mean H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Arm 2: Dr.GRPO + DAPO + 80/20` (This Adapter)** | **50.0%** | **83.3%** | **50.0%** | 16.7% | **6.5%** | **0.0%** | **0.0%** | **155.8** | **3.21** | **0.87 ms** | **0.192** |
| `Base Qwen/Qwen3.5-2B` | **50.0%** | 66.7% | 50.0% | 33.3% | 8.3% | 0.0% | 0.0% | 233.5 | 2.14 | 3.24 ms | 0.321 |
| `Arm 1: Vanilla GRPO` | 44.4% | 66.7% | 33.3% | 33.3% | 16.7% | 5.6% | 5.6% | 328.1 | 1.35 | 176.7 ms | 0.457 |
| `Arm 3: SAPO + Tree-GRPO` | 38.9% | 66.7% | 33.3% | 16.7% | 15.7% | 11.1% | 0.0% | 169.9 | 2.29 | 197.1 ms | 0.220 |

## Honest Findings & Limitations
- **What Worked:** `Arm 2` decisively beat `Vanilla GRPO` (`-33%` fewer tokens, `+50%` Pass/1k tokens, `3.7×` faster generated code runtime, `0.0%` anti-cheat hacking, `0.0%` loop collapse, `+16.7 pp` on `easy`).
- **What Failed (Published Honestly):** Training only on `12` `[easy, medium]` prompts with early Phase-1 length shaping compressed unseen `hard` algorithmic tasks (`33.3% → 16.7%`). This is an **ablation research artifact**, not a general production coding assistant.
"""


def main() -> int:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN env var not set.")

    from huggingface_hub import HfApi

    repo_root = Path(__file__).resolve().parent.parent
    art = repo_root / "artifacts" / "cairn-motif-code-2b-rlvr" / "out"
    arm2_dir = art / "rlvr" / "rlvr_arm2_dapo_drgrpo_8020" / "step_0025"
    assert arm2_dir.exists(), f"Missing Arm 2 adapter: {arm2_dir}"

    api = HfApi(token=token)
    repo_id = "CairnLab/motif-code-2b-rlvr"
    _retry("create_repo", lambda: api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True))

    stage = repo_root / "runs" / "hf_code2b_card"
    stage.mkdir(parents=True, exist_ok=True)
    readme_path = stage / "README.md"
    readme_path.write_text(MODEL_CARD, encoding="utf-8")

    uploads = [
        (readme_path, "README.md"),
        (arm2_dir / "adapter_config.json", "adapter_config.json"),
        (arm2_dir / "adapter_model.safetensors", "adapter_model.safetensors"),
        (arm2_dir / "tokenizer_config.json", "tokenizer_config.json"),
        (arm2_dir / "tokenizer.json", "tokenizer.json"),
        (arm2_dir / "chat_template.jinja", "chat_template.jinja"),
        (art / "rlvr" / "rlvr_arm2_dapo_drgrpo_8020" / "metrics.jsonl", "metrics.jsonl"),
        (art / "rlvr" / "rlvr_ablation.png", "assets/rlvr_ablation.png"),
        (art / "post_eval_merged" / "entropy_diagnostics.png", "assets/entropy_diagnostics.png"),
    ]
    for lp, rp in uploads:
        if not lp.exists():
            print(f"[skip] missing: {lp}", flush=True)
            continue
        print(f"[upload] {repo_id}/{rp} ({lp.stat().st_size / 1e6:.2f} MB)...", flush=True)
        _retry(
            f"upload({rp})",
            lambda local_p=lp, remote_p=rp: api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=remote_p,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload {remote_p} for CAIRN-TR-2026-02 Arm 2 RLVR",
            ),
        )
    print(f"[done] Live at: https://huggingface.co/{repo_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
