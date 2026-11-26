#!/usr/bin/env python3
"""汇总 experiments/metrics 下 CSV 为论文表格（§十六）。"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _latest_files(results: Path, pat: str) -> list[str]:
    files = sorted(glob.glob(str(results / pat), recursive=True))
    if not files:
        return []
    # 每个父目录只保留最新一份（按路径排序后 group by parent）
    by_parent: dict[str, str] = {}
    for f in files:
        parent = str(Path(f).parent)
        by_parent[parent] = f
    return sorted(by_parent.values())


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate paper tables from metrics CSVs")
    ap.add_argument("--results-dir", default="experiments/metrics")
    ap.add_argument("--output-dir", default="experiments/tables")
    args = ap.parse_args()

    results = REPO_ROOT / args.results_dir
    out = REPO_ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    patterns = {
        "bot_only": "**/bot_only_metrics.csv",
        "mixed_population": "**/mixed_population_metrics.csv",
        "cross_detector": "**/cross_detector_results.csv",
        "cross_epoch_bot_only": "**/cross_epoch_bot_only.csv",
        "cross_epoch_mixed": "**/cross_epoch_mixed_population.csv",
        "text_style": "**/text_style_metrics.csv",
        "propagation_summary": "**/propagation_summary.csv",
        "sentiment_metrics": "**/sentiment_metrics.csv",
        "symbolic_pipeline": "**/symbolic_pipeline_statistics.csv",
        "efficiency_summary": "**/efficiency_summary.csv",
        "statistical_tests": "**/statistical_tests.csv",
    }

    nsc_stats = REPO_ROOT / "results/neighborhood_semantic_consistency/neighborhood_semantic_statistics.csv"
    if nsc_stats.is_file():
        df = pd.read_csv(nsc_stats)
        df.to_csv(out / "nsc_statistics_combined.csv", index=False)
        print(f"nsc_statistics: {len(df)} rows")

    for name, pat in patterns.items():
        files = _latest_files(results, pat)
        if not files:
            continue
        frames = [pd.read_csv(f) for f in files]
        df = pd.concat(frames, ignore_index=True)
        csv_path = out / f"{name}_combined.csv"
        tex_path = out / f"{name}_combined.tex"
        df.to_csv(csv_path, index=False)
        try:
            df.to_latex(tex_path, index=False, float_format="%.4f")
        except Exception:
            tex_path.write_text("% install pandas latex deps for auto tex\n", encoding="utf-8")
        print(f"{name}: {len(df)} rows -> {csv_path}")


if __name__ == "__main__":
    main()
