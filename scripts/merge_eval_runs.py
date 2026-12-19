"""Merge multiple staged eval directories (Parquet runs/tokens) into one combined Cairn report.

Enables running each model or RLVR checkpoint in its own isolated Kaggle/Colab cell
and then merging all completed stages into a unified DuckDB summary, 4-panel PNG,
Markdown table, and website-ready `cairn_report_data.json`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from track_b.entropy_profiler import analyze_parquet_dir, plot_entropy_diagnostics


def merge_eval_dirs(
    stage_dirs: list[str | Path],
    out_dir: str | Path,
    *,
    report_title: str = "Cairn Post-Training Evaluation",
) -> dict[str, Any]:
    """Concatenate runs.parquet and tokens.parquet from all existing stage_dirs with deduplication."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    run_rows_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    token_rows_by_key: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    included_stages: list[str] = []

    for d in stage_dirs:
        p = Path(d)
        runs_pq = p / "runs.parquet"
        tokens_pq = p / "tokens.parquet"
        if not runs_pq.exists() or not tokens_pq.exists():
            print(f"[skip] Missing parquet files in {p}", flush=True)
            continue
        included_stages.append(str(p))

        for row in pq.read_table(runs_pq).to_pylist():
            key = (str(row["run_id"]), str(row["task_id"]), int(row["rollout_idx"]))
            run_rows_by_key[key] = row

        for row in pq.read_table(tokens_pq).to_pylist():
            key = (str(row["run_id"]), str(row["task_id"]), int(row["rollout_idx"]), int(row["pos"]))
            token_rows_by_key[key] = row

    if not run_rows_by_key:
        raise FileNotFoundError(f"No valid runs.parquet found across: {stage_dirs}")

    runs_path = out / "runs.parquet"
    tokens_path = out / "tokens.parquet"
    pq.write_table(pa.Table.from_pylist(list(run_rows_by_key.values())), runs_path, compression="snappy")
    pq.write_table(pa.Table.from_pylist(list(token_rows_by_key.values())), tokens_path, compression="snappy")

    analysis = analyze_parquet_dir(out)
    png_path = plot_entropy_diagnostics(analysis, out / "entropy_diagnostics.png")

    md_lines = [
        f"## {report_title}",
        "",
        "| Model | Mode | Pass@1 | Public | Anti-Cheat Gap | Hack% | Loop% | Avg Tokens | Pass/1k Tok | Mean H | P80 H |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in analysis.get("model_summary", []):
        md_lines.append(
            f"| `{row['model_name']}` | `{row['mode']}` | **{row['pass_at_1']*100:.1f}%** "
            f"| {row['public_pass_rate']*100:.1f}% | {row['anti_cheat_gap']*100:.1f}% "
            f"| {row['reward_hack_rate']*100:.1f}% | {row['loop_rate']*100:.1f}% "
            f"| {row['mean_tokens']:.1f} | {(row['pass_per_1k_tokens'] or 0.0):.2f} "
            f"| {row['mean_entropy']:.3f} | {row['p80_entropy']:.3f} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    (out / "summary_table.md").write_text(md_text, encoding="utf-8")

    web_report = {
        "schema_version": "1.0",
        "organization": "Cairn Artificial Intelligence",
        "website": "https://cairnlab.cv",
        "title": report_title,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "merged_stages": included_stages,
        "total_rollouts": len(run_rows_by_key),
        "total_tokens_profiled": len(token_rows_by_key),
        "summary": analysis,
        "markdown_table": md_text,
    }
    (out / "cairn_report_data.json").write_text(
        json.dumps(web_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(md_text, flush=True)
    print(f"Merged {len(included_stages)} stage(s) -> {out}")
    print(f"  PNG:         {png_path}")
    print(f"  Web JSON:    {out / 'cairn_report_data.json'}")
    print(f"  Markdown:    {out / 'summary_table.md'}")
    return web_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge staged Cairn Parquet evaluation directories")
    parser.add_argument("--dirs", nargs="+", required=True, help="Stage directories containing runs/tokens.parquet")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for merged report & plots")
    parser.add_argument("--title", type=str, default="Cairn Post-Training Evaluation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_eval_dirs(args.dirs, args.out_dir, report_title=args.title)


if __name__ == "__main__":
    main()
