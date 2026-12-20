"""Unit tests for the autonomous Kaggle 2xT4 CLI runner."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

RUNNER_PATH = Path(__file__).resolve().parent.parent / "scripts" / "kaggle_run.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("kaggle_run", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kernel_metadata_t4x2_schema():
    kr = _load_runner()
    meta = kr.build_kernel_metadata(owner="shuriv", slug="cairn-rlvr-qwen35-2b")
    assert meta["id"] == "shuriv/cairn-rlvr-qwen35-2b"
    assert meta["title"] == "cairn rlvr qwen35 2b"
    assert meta["kernel_type"] == "script"
    assert meta["language"] == "python"
    assert meta["enable_gpu"] is True
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"


def test_rendered_scripts_are_valid_python():
    kr = _load_runner()
    smoke = kr.render_smoke_script(kr.REPO_URL, "main")
    rlvr = kr.render_rlvr_script(
        repo_url=kr.REPO_URL,
        branch="main",
        model="Qwen/Qwen3.5-2B",
        steps=25,
        arms=["arm1", "arm2", "arm3"],
        eval_fuzz_seed=2027,
        eval_max_new_tokens=512,
    )
    ev = kr.render_eval_script(
        repo_url=kr.REPO_URL,
        branch="main",
        models=["Qwen/Qwen3.5-2B"],
        modes=["non_thinking"],
        max_new_tokens=1024,
        thinking_max_new_tokens=2048,
        temperature=0.6,
        fuzz_seed=1337,
        limit=2,
    )
    for src in (smoke, rlvr, ev):
        ast.parse(src)
        assert "/tmp/cairn-posttrain" in src
        assert "/kaggle/working/out" in src
        assert 'USE_HUB_KERNELS"] = "NO"' in src
