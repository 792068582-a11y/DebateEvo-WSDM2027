#!/usr/bin/env python3
"""§14 统计显著性：Wilcoxon + Holm（基于已有 metrics CSV）。"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.io import load_yaml, save_run_metadata, setup_logging, write_json  # noqa: E402
from evaluation.common.paths import eval_reports_root, make_run_dir, resolve_repo_path  # noqa: E402


def _holm_correction(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order, start=1):
        val = min(1.0, pvals[idx] * (m - rank + 1))
        prev = max(prev, val)
        adj[idx] = prev
    return adj.tolist()


def _wilcoxon_safe(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    from scipy.stats import wilcoxon

    if len(a) < 3 or len(b) < 3 or len(a) != len(b):
        return float("nan"), float("nan")
    try:
        stat, p = wilcoxon(a, b, zero_method="wilcox")
        return float(stat), float(p)
    except Exception:
        return float("nan"), float("nan")


def _effect_size(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    if len(diff) == 0 or np.std(diff, ddof=1) == 0:
        return float("nan")
    return float(np.mean(diff) / np.std(diff, ddof=1))


def run_significance(cfg: dict) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for comp in cfg.get("comparisons", []):
        metric = str(comp["metric"])
        a_name = str(comp["method_a"])
        b_name = str(comp["method_b"])
        if comp.get("source_csv"):
            source = resolve_repo_path(str(comp["source_csv"]))
        else:
            source = ""
        if not source or not os.path.isfile(source):
            import glob

            pat = comp.get("source_glob", "")
            if pat:
                hits = sorted(glob.glob(resolve_repo_path(pat)))
                if hits:
                    source = hits[-1]
        if not source or not os.path.isfile(source):
            logging.warning("MISSING source for comparison %s vs %s", a_name, b_name)
            continue
        df = pd.read_csv(source)
        if comp.get("evaluation_mode") and "evaluation_mode" in df.columns:
            df = df[df["evaluation_mode"] == comp["evaluation_mode"]]
        if "method" not in df.columns:
            continue
        pivot = df.pivot_table(index=comp.get("pair_key", "detector_type"), columns="method", values=metric, aggfunc="first")
        if a_name not in pivot.columns or b_name not in pivot.columns:
            logging.warning("SKIP comparison %s vs %s on %s", a_name, b_name, source)
            continue
        sub = pivot[[a_name, b_name]].dropna()
        a = sub[a_name].to_numpy(dtype=float)
        b = sub[b_name].to_numpy(dtype=float)
        stat, p = _wilcoxon_safe(a, b)
        rows.append(
            {
                "comparison": f"{b_name}_vs_{a_name}",
                "metric": metric,
                "source": os.path.basename(source),
                "n_pairs": int(len(sub)),
                "mean_a": float(np.mean(a)),
                "mean_b": float(np.mean(b)),
                "mean_diff_b_minus_a": float(np.mean(b - a)),
                "wilcoxon_stat": stat,
                "p_value_raw": p,
                "effect_size_paired_d": _effect_size(b, a),
                "note": comp.get("note", ""),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_value_holm"] = _holm_correction(out["p_value_raw"].fillna(1.0).tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Statistical significance tests")
    ap.add_argument("--config", default="evaluation/configs/significance_comm4.yaml")
    ap.add_argument("--output-dir", default="")
    args = ap.parse_args()

    raw = load_yaml(resolve_repo_path(args.config))
    cfg = raw.get("significance", raw)
    out_dir = resolve_repo_path(args.output_dir) if args.output_dir else make_run_dir("significance")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config)

    df = run_significance(cfg)
    if df.empty:
        logging.error("No significance tests produced")
        sys.exit(1)

    csv_path = os.path.join(out_dir, "statistical_tests.csv")
    df.to_csv(csv_path, index=False)

    md_path = os.path.join(eval_reports_root(), "statistical_analysis.md")
    os.makedirs(eval_reports_root(), exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Statistical Analysis (comm_4)\n\n")
        f.write(
            "> Note: cross-detector rows provide **held-out detector strata** as paired units, "
            "not independent multi-seed runs. Full §14 compliance requires ≥3 training seeds.\n\n"
        )
        f.write(df.to_markdown(index=False))
        f.write("\n")

    write_json(os.path.join(out_dir, "summary.json"), {"csv": csv_path, "report_md": md_path})
    logging.info("Significance -> %s", csv_path)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
