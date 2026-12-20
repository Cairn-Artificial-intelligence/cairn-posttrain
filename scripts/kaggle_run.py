#!/usr/bin/env python3
"""Autonomous Kaggle 2xT4 CLI runner for Cairn AI (cairn-posttrain).

Eliminates manual notebook copy-paste by generating clean Python script kernels,
pushing via official Kaggle CLI 2.x (`--accelerator NvidiaTeslaT4`), streaming/polling
status & logs, and downloading all output artifacts into local `artifacts/<slug>/`.

Examples:
    python scripts/kaggle_run.py check
    python scripts/kaggle_run.py smoke --wait
    python scripts/kaggle_run.py rlvr --model Qwen/Qwen3.5-2B --steps 25 --wait
    python scripts/kaggle_run.py eval --models Qwen/Qwen3.5-2B --modes non_thinking --wait
    python scripts/kaggle_run.py status cairn-rlvr-qwen35-2b
    python scripts/kaggle_run.py logs cairn-rlvr-qwen35-2b -f
    python scripts/kaggle_run.py pull cairn-rlvr-qwen35-2b
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/Cairn-Artificial-intelligence/cairn-posttrain.git"
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGING_ROOT = PROJECT_ROOT / ".kaggle_runs"
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"

ARM_CONFIGS: dict[str, tuple[str, str]] = {
    "arm1": ("rlvr_arm1_vanilla_grpo", "configs/rlvr_arm1_vanilla_grpo.yaml"),
    "arm2": ("rlvr_arm2_dapo_drgrpo_8020", "configs/rlvr_arm2_dapo_drgrpo_8020.yaml"),
    "arm3": ("rlvr_arm3_sapo_tree_grpo", "configs/rlvr_arm3_sapo_tree_grpo.yaml"),
}

TRANSIENT_MARKERS = (
    "EOF",
    "SSLEOFError",
    "ConnectionResetError",
    "RemoteDisconnected",
    "ReadTimeout",
    "ConnectTimeout",
    "ConnectError",
    "Connection aborted",
    "Temporary failure",
    "502",
    "503",
    "504",
)


def slugify_title(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "cairn-job"


def title_from_slug(slug: str) -> str:
    """Return a clean title that Kaggle slugifies identically back to `slug`."""
    cleaned = slugify_title(slug)
    return " ".join(part for part in cleaned.split("-") if part)


def _run_kaggle_cmd(
    args: list[str],
    *,
    retries: int = 5,
    stream: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd = ["kaggle", *args]
    last_proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, retries + 1):
        if stream:
            proc = subprocess.run(cmd, text=True)
            if proc.returncode == 0 or not check:
                return proc
            last_proc = proc
        else:
            proc = subprocess.run(cmd, text=True, capture_output=True)
            if proc.returncode == 0:
                return proc
            combined = f"{proc.stdout}\n{proc.stderr}"
            last_proc = proc
            if any(m in combined for m in TRANSIENT_MARKERS) and attempt < retries:
                wait_s = min(15.0, 2.0 * attempt)
                print(
                    f"[retry {attempt}/{retries}] `{' '.join(cmd)}` hit transient network error; waiting {wait_s:.0f}s...",
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            if not check:
                return proc
            raise RuntimeError(
                f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        if attempt < retries:
            time.sleep(min(10.0, 2.0 * attempt))
    assert last_proc is not None
    raise RuntimeError(f"Command failed after {retries} retries: {' '.join(cmd)}")


def detect_kaggle_username(explicit_owner: str | None = None) -> str:
    if explicit_owner:
        return explicit_owner.strip()
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        return env_user
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        user = api.get_config_value("username")
        if user:
            return str(user).strip()
    except SystemExit:
        pass
    except Exception as exc:
        print(f"[warn] Could not introspect Kaggle username via SDK: {exc}", file=sys.stderr)
    raise RuntimeError(
        "Kaggle CLI is not authenticated yet. Run `kaggle auth login` once in PowerShell "
        "(or save your API token to ~/.kaggle/access_token), then re-run this script."
    )


def build_kernel_metadata(
    *,
    owner: str,
    slug: str,
    code_file: str = "run.py",
    accelerator: str = DEFAULT_ACCELERATOR,
    is_private: bool = True,
    enable_internet: bool = True,
) -> dict[str, Any]:
    clean_slug = slugify_title(slug)
    if len(clean_slug) < 5:
        clean_slug = f"cairn-{clean_slug}"
    is_tpu = "tpu" in accelerator.lower()
    is_gpu = (not is_tpu) and accelerator.lower() != "none"
    return {
        "id": f"{owner}/{clean_slug}",
        "title": title_from_slug(clean_slug),
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": is_private,
        "enable_gpu": is_gpu,
        "enable_tpu": is_tpu,
        "enable_internet": enable_internet,
        "machine_shape": None if accelerator.lower() == "none" else accelerator,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def _bootstrap_header(repo_url: str, branch: str) -> str:
    return textwrap.dedent(
        f"""\
        #!/usr/bin/env python3
        import json
        import os
        import platform
        import subprocess
        import sys
        import time
        from pathlib import Path

        os.environ["USE_HUB_KERNELS"] = "NO"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["HF_HOME"] = "/tmp/hf_cache"
        os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"

        REPO_URL = {repo_url!r}
        BRANCH = {branch!r}
        WORK_REPO = Path("/tmp/cairn-posttrain")
        OUT_DIR = Path("/kaggle/working/out")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        T0 = time.time()


        def run(cmd, cwd=None, env=None):
            print(f"[cmd] {{' '.join(map(str, cmd))}}", flush=True)
            subprocess.check_call(list(map(str, cmd)), cwd=cwd, env=env)


        def load_hf_secret():
            if os.environ.get("HF_TOKEN"):
                return
            try:
                from kaggle_secrets import UserSecretsClient

                tok = UserSecretsClient().get_secret("HF_TOKEN")
                if tok:
                    os.environ["HF_TOKEN"] = tok
                    print("[secret] HF_TOKEN loaded from Kaggle Secrets.", flush=True)
            except Exception as exc:
                print(f"[secret] HF_TOKEN not attached ({{exc}}); open models still run fine.", flush=True)


        def bootstrap_repo(install_deps=True):
            load_hf_secret()
            if install_deps:
                run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "-U",
                        "transformers",
                        "peft",
                        "accelerate",
                        "bitsandbytes",
                        "duckdb",
                        "pyarrow",
                        "pyyaml",
                        "matplotlib",
                        "pytest",
                        "huggingface_hub",
                        "pillow",
                    ]
                )

            import torch

            gpu_info = []
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                gpu_info.append({{"index": i, "name": p.name, "vram_gb": round(p.total_memory / 1024**3, 2)}})
            print(
                f"[env] Python={{platform.python_version()}} PyTorch={{torch.__version__}} "
                f"CUDA={{torch.cuda.is_available()}} GPUs={{gpu_info}}",
                flush=True,
            )

            if WORK_REPO.exists():
                run(["git", "-C", str(WORK_REPO), "pull", "--ff-only"])
            else:
                run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(WORK_REPO)])

            sha = subprocess.check_output(
                ["git", "-C", str(WORK_REPO), "rev-parse", "--short", "HEAD"], text=True
            ).strip()
            src_dir = str(WORK_REPO / "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            if str(WORK_REPO) not in sys.path:
                sys.path.insert(0, str(WORK_REPO))
            os.environ["PYTHONPATH"] = src_dir
            os.chdir(WORK_REPO)
            run([sys.executable, "-m", "pytest", "-q"], cwd=str(WORK_REPO), env=dict(os.environ))
            return {{"git_sha": sha, "gpus": gpu_info, "pytorch": torch.__version__}}
        """
    )


def render_smoke_script(repo_url: str, branch: str) -> str:
    body = textwrap.dedent(
        """\
        def main():
            info = bootstrap_repo(install_deps=False)
            import torch

            assert torch.cuda.is_available(), "CUDA GPU was NOT provisioned!"
            x = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
            y = (x @ x).float().mean().item()
            manifest = {
                "job": "smoke_2xt4",
                "status": "ok",
                "elapsed_sec": round(time.time() - T0, 2),
                "cuda_matmul_check": round(y, 6),
                **info,
            }
            (OUT_DIR / "smoke_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print("[done]", json.dumps(manifest, indent=2), flush=True)


        if __name__ == "__main__":
            main()
        """
    )
    return _bootstrap_header(repo_url, branch) + "\n" + body


def render_rlvr_script(
    *,
    repo_url: str,
    branch: str,
    model: str,
    steps: int,
    arms: list[str],
    eval_fuzz_seed: int,
    eval_max_new_tokens: int,
) -> str:
    selected_arms = [(a, ARM_CONFIGS[a][0], ARM_CONFIGS[a][1]) for a in arms]
    body = textwrap.dedent(
        f"""\
        def main():
            import gc
            import torch

            info = bootstrap_repo(install_deps=True)
            from track_b.config import load_rlvr_config
            from track_b.rlvr import run_rlvr_training
            from scripts.plot_rlvr_ablation import plot_rlvr_ablation

            base_model = {model!r}
            steps = {steps!r}
            selected_arms = {selected_arms!r}
            rlvr_root = OUT_DIR / "rlvr"
            rlvr_root.mkdir(parents=True, exist_ok=True)

            arm_summaries = {{}}
            for short_name, run_name, cfg_rel in selected_arms:
                t_arm = time.time()
                cfg = load_rlvr_config(WORK_REPO / cfg_rel)
                cfg.student_model = base_model
                cfg.steps = steps
                cfg.save_every = steps
                cfg.output_dir = str(rlvr_root)
                history = run_rlvr_training(cfg)
                arm_summaries[run_name] = {{
                    "short_name": short_name,
                    "steps": len(history),
                    "elapsed_sec": round(time.time() - t_arm, 2),
                    "last": history[-1] if history else {{}},
                }}
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            plot_rlvr_ablation(rlvr_root, rlvr_root / "rlvr_ablation.png")

            # Held-out anti-cheat generalization eval on fresh fuzz seed
            eval_specs = [("base_non_thinking", None)]
            for _, run_name, _ in selected_arms:
                ckpt = rlvr_root / run_name / f"step_{{steps:04d}}"
                if ckpt.exists():
                    eval_specs.append((run_name, str(ckpt)))
                else:
                    print(f"[warn] Missing checkpoint: {{ckpt}}", flush=True)

            eval_dirs = []
            env = dict(os.environ, USE_HUB_KERNELS="NO", PYTHONPATH=str(WORK_REPO / "src"))
            model_short = base_model.split("/")[-1]
            for alias, adapter in eval_specs:
                out_d = OUT_DIR / f"post_eval_{{alias}}"
                cmd = [
                    sys.executable,
                    str(WORK_REPO / "scripts" / "eval_baseline.py"),
                    "--backend", "hf",
                    "--models", base_model,
                    "--model-alias", f"{{model_short}}+{{alias}}",
                    "--modes", "non_thinking",
                    "--max-new-tokens", str({eval_max_new_tokens!r}),
                    "--temperature", "0.0",
                    "--fuzz-seed", str({eval_fuzz_seed!r}),
                    "--out-dir", str(out_d),
                ]
                if adapter:
                    cmd.extend(["--adapter-path", adapter])
                run(cmd, cwd=str(WORK_REPO), env=env)
                eval_dirs.append(str(out_d))

            if eval_dirs:
                run(
                    [
                        sys.executable,
                        str(WORK_REPO / "scripts" / "merge_eval_runs.py"),
                        "--dirs", *eval_dirs,
                        "--out-dir", str(OUT_DIR / "post_eval_merged"),
                        "--title", f"Cairn AI - Post-RLVR Held-Out Generalization ({{base_model}}, seed={eval_fuzz_seed})",
                    ],
                    cwd=str(WORK_REPO),
                    env=env,
                )

            manifest = {{
                "job": "rlvr_ablation",
                "status": "ok",
                "base_model": base_model,
                "steps": steps,
                "arms": arm_summaries,
                "elapsed_sec": round(time.time() - T0, 2),
                **info,
            }}
            (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print("[done]", json.dumps(manifest, indent=2), flush=True)


        if __name__ == "__main__":
            main()
        """
    )
    return _bootstrap_header(repo_url, branch) + "\n" + body


def render_eval_script(
    *,
    repo_url: str,
    branch: str,
    models: list[str],
    modes: list[str],
    max_new_tokens: int,
    thinking_max_new_tokens: int,
    temperature: float,
    fuzz_seed: int,
    limit: int | None,
) -> str:
    body = textwrap.dedent(
        f"""\
        def main():
            info = bootstrap_repo(install_deps=True)
            env = dict(os.environ, USE_HUB_KERNELS="NO", PYTHONPATH=str(WORK_REPO / "src"))
            cmd = [
                sys.executable,
                str(WORK_REPO / "scripts" / "eval_baseline.py"),
                "--backend", "hf",
                "--models", *{models!r},
                "--modes", *{modes!r},
                "--max-new-tokens", str({max_new_tokens!r}),
                "--thinking-max-new-tokens", str({thinking_max_new_tokens!r}),
                "--temperature", str({temperature!r}),
                "--top-p", "0.95",
                "--fuzz-seed", str({fuzz_seed!r}),
                "--out-dir", str(OUT_DIR / "eval"),
            ]
            if {limit!r} is not None:
                cmd.extend(["--limit", str({limit!r})])
            run(cmd, cwd=str(WORK_REPO), env=env)
            manifest = {{
                "job": "eval_baseline",
                "status": "ok",
                "models": {models!r},
                "modes": {modes!r},
                "elapsed_sec": round(time.time() - T0, 2),
                **info,
            }}
            (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print("[done]", json.dumps(manifest, indent=2), flush=True)


        if __name__ == "__main__":
            main()
        """
    )
    return _bootstrap_header(repo_url, branch) + "\n" + body


def stage_and_push(
    *,
    owner: str,
    slug: str,
    script_text: str,
    accelerator: str,
    timeout: int | None,
    dry_run: bool,
) -> tuple[str, Path]:
    meta = build_kernel_metadata(owner=owner, slug=slug, accelerator=accelerator)
    kernel_ref = meta["id"]
    clean_slug = kernel_ref.split("/", 1)[1]
    stage_dir = STAGING_ROOT / clean_slug
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (stage_dir / "run.py").write_text(script_text, encoding="utf-8")
    print(f"[stage] Prepared {kernel_ref} in {stage_dir}", flush=True)
    if dry_run:
        print("[dry-run] Skipping `kaggle kernels push`.", flush=True)
        return kernel_ref, stage_dir

    push_args = ["kernels", "push", "-p", str(stage_dir)]
    if accelerator and accelerator.lower() != "none":
        push_args.extend(["--accelerator", accelerator])
    if timeout:
        push_args.extend(["--timeout", str(timeout)])
    proc = _run_kaggle_cmd(push_args)
    print(proc.stdout.strip(), flush=True)
    if proc.stderr.strip():
        print(proc.stderr.strip(), flush=True)
    return kernel_ref, stage_dir


def wait_for_kernel(kernel_ref: str, poll_interval: int = 20) -> str:
    t0 = time.time()
    last_line = ""
    while True:
        proc = _run_kaggle_cmd(["kernels", "status", kernel_ref], check=False)
        status_text = (proc.stdout or proc.stderr or "").strip()
        elapsed = int(time.time() - t0)
        if status_text != last_line or elapsed % 60 < poll_interval:
            print(f"[{elapsed:4d}s] {status_text}", flush=True)
            last_line = status_text
        lower = status_text.lower()
        if "complete" in lower:
            return "complete"
        if "error" in lower or "cancel" in lower:
            return "error"
        time.sleep(poll_interval)


def pull_kernel_artifacts(kernel_ref: str, out_dir: Path | None = None) -> Path:
    slug = kernel_ref.split("/", 1)[-1]
    target = out_dir or (ARTIFACTS_ROOT / slug)
    target.mkdir(parents=True, exist_ok=True)
    proc = _run_kaggle_cmd(["kernels", "output", kernel_ref, "-p", str(target), "-o"])
    print(proc.stdout.strip(), flush=True)
    print(f"[pull] Artifacts saved to {target}", flush=True)
    return target


def resolve_ref(slug_or_ref: str, owner: str | None) -> str:
    if "/" in slug_or_ref:
        return slug_or_ref
    return f"{detect_kaggle_username(owner)}/{slugify_title(slug_or_ref)}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Cairn AI Autonomous Kaggle 2xT4 CLI Runner")
    p.add_argument("--owner", default=None, help="Kaggle username (auto-detected if omitted)")
    p.add_argument("--repo-url", default=REPO_URL, help="Git repo URL cloned inside Kaggle")
    p.add_argument("--branch", default="main", help="Git branch cloned inside Kaggle")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Verify Kaggle CLI auth and weekly GPU/TPU quota")

    p_smoke = sub.add_parser("smoke", help="Push 1-minute 2xT4 GPU + pytest smoke check")
    p_smoke.add_argument("--slug", default="cairn-2xt4-smoke")
    p_smoke.add_argument("--accelerator", default=DEFAULT_ACCELERATOR)
    p_smoke.add_argument("--wait", action="store_true")
    p_smoke.add_argument("--dry-run", action="store_true")

    p_rlvr = sub.add_parser("rlvr", help="Run autonomous 3-Arm RLVR ablation + held-out eval")
    p_rlvr.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p_rlvr.add_argument("--steps", type=int, default=25)
    p_rlvr.add_argument("--arms", default="arm1,arm2,arm3", help="Comma-separated subset of arm1,arm2,arm3")
    p_rlvr.add_argument("--eval-fuzz-seed", type=int, default=2027)
    p_rlvr.add_argument("--eval-max-new-tokens", type=int, default=512)
    p_rlvr.add_argument("--slug", default=None)
    p_rlvr.add_argument("--accelerator", default=DEFAULT_ACCELERATOR)
    p_rlvr.add_argument("--timeout", type=int, default=None)
    p_rlvr.add_argument("--wait", action="store_true")
    p_rlvr.add_argument("--dry-run", action="store_true")

    p_eval = sub.add_parser("eval", help="Run autonomous baseline evaluation")
    p_eval.add_argument("--models", nargs="+", required=True)
    p_eval.add_argument("--modes", nargs="+", default=["non_thinking"])
    p_eval.add_argument("--max-new-tokens", type=int, default=1024)
    p_eval.add_argument("--thinking-max-new-tokens", type=int, default=2048)
    p_eval.add_argument("--temperature", type=float, default=0.6)
    p_eval.add_argument("--fuzz-seed", type=int, default=1337)
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument("--slug", default="cairn-eval-2xt4")
    p_eval.add_argument("--accelerator", default=DEFAULT_ACCELERATOR)
    p_eval.add_argument("--timeout", type=int, default=None)
    p_eval.add_argument("--wait", action="store_true")
    p_eval.add_argument("--dry-run", action="store_true")

    p_status = sub.add_parser("status", help="Check kernel execution status")
    p_status.add_argument("slug")

    p_logs = sub.add_parser("logs", help="Show or stream live kernel logs")
    p_logs.add_argument("slug")
    p_logs.add_argument("-f", "--follow", action="store_true")

    p_pull = sub.add_parser("pull", help="Download kernel outputs to local artifacts/")
    p_pull.add_argument("slug")
    p_pull.add_argument("--out", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "check":
        user = detect_kaggle_username(args.owner)
        print(f"[auth] Kaggle user: {user}", flush=True)
        proc = _run_kaggle_cmd(["quota"], check=False)
        print((proc.stdout or proc.stderr).strip(), flush=True)
        return 0 if proc.returncode == 0 else proc.returncode

    if args.cmd == "status":
        ref = resolve_ref(args.slug, args.owner)
        proc = _run_kaggle_cmd(["kernels", "status", ref])
        print(proc.stdout.strip(), flush=True)
        return 0

    if args.cmd == "logs":
        ref = resolve_ref(args.slug, args.owner)
        cmd = ["kernels", "logs"]
        if args.follow:
            cmd.append("-f")
        cmd.append(ref)
        _run_kaggle_cmd(cmd, stream=True, check=False)
        return 0

    if args.cmd == "pull":
        ref = resolve_ref(args.slug, args.owner)
        pull_kernel_artifacts(ref, Path(args.out) if args.out else None)
        return 0

    owner = args.owner or ("dryrun" if getattr(args, "dry_run", False) else detect_kaggle_username(None))

    if args.cmd == "smoke":
        script = render_smoke_script(args.repo_url, args.branch)
        ref, _ = stage_and_push(
            owner=owner,
            slug=args.slug,
            script_text=script,
            accelerator=args.accelerator,
            timeout=600,
            dry_run=args.dry_run,
        )
    elif args.cmd == "rlvr":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        invalid = [a for a in arms if a not in ARM_CONFIGS]
        if invalid:
            raise ValueError(f"Unknown arms {invalid}; valid: {sorted(ARM_CONFIGS)}")
        slug = args.slug or slugify_title(f"cairn-rlvr-{args.model.split('/')[-1]}-{'-'.join(arms)}")
        script = render_rlvr_script(
            repo_url=args.repo_url,
            branch=args.branch,
            model=args.model,
            steps=args.steps,
            arms=arms,
            eval_fuzz_seed=args.eval_fuzz_seed,
            eval_max_new_tokens=args.eval_max_new_tokens,
        )
        ref, _ = stage_and_push(
            owner=owner,
            slug=slug,
            script_text=script,
            accelerator=args.accelerator,
            timeout=args.timeout,
            dry_run=args.dry_run,
        )
    elif args.cmd == "eval":
        script = render_eval_script(
            repo_url=args.repo_url,
            branch=args.branch,
            models=args.models,
            modes=args.modes,
            max_new_tokens=args.max_new_tokens,
            thinking_max_new_tokens=args.thinking_max_new_tokens,
            temperature=args.temperature,
            fuzz_seed=args.fuzz_seed,
            limit=args.limit,
        )
        ref, _ = stage_and_push(
            owner=owner,
            slug=args.slug,
            script_text=script,
            accelerator=args.accelerator,
            timeout=args.timeout,
            dry_run=args.dry_run,
        )
    else:
        raise ValueError(f"Unsupported command: {args.cmd}")

    if args.dry_run:
        return 0

    if args.wait:
        outcome = wait_for_kernel(ref)
        print(f"[logs] Fetching logs for {ref} ...", flush=True)
        _run_kaggle_cmd(["kernels", "logs", ref], stream=True, check=False)
        if outcome == "complete":
            pull_kernel_artifacts(ref)
            return 0
        print(f"[error] Kernel {ref} ended with status: {outcome}", file=sys.stderr, flush=True)
        return 1

    print(f"[submitted] {ref}")
    print(f"  status: python scripts/kaggle_run.py status {ref}")
    print(f"  logs:   python scripts/kaggle_run.py logs {ref} -f")
    print(f"  pull:   python scripts/kaggle_run.py pull {ref}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
