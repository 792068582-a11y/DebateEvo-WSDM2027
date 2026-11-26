#!/usr/bin/env python3
"""§11.1 Group Sentiment Simulation — 从 jsonl 或 per-step CSV 计算轨迹指标。"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.heuristic_sentiment import heuristic_sentiment, mean_sentiment  # noqa: E402
from evaluation.common.io import load_yaml, save_run_metadata, set_global_seed, setup_logging, write_json  # noqa: E402
from evaluation.common.jsonl_io import load_jsonl, pick_text  # noqa: E402
from evaluation.common.paths import make_run_dir, resolve_repo_path  # noqa: E402
from evaluation.common.trajectory_metrics import jensen_shannon_divergence, rmse  # noqa: E402


def _sentiment_trajectory_from_jsonl(path: str, time_field: str = "time_step") -> pd.DataFrame:
    by_step: Dict[int, List[float]] = defaultdict(list)
    for row in load_jsonl(path):
        text = pick_text(row)
        if not text:
            continue
        step = int(row.get(time_field, 0))
        by_step[step].append(heuristic_sentiment(text))
    rows = []
    for step in sorted(by_step):
        vals = by_step[step]
        rows.append({"time_step": step, "mean_sentiment": float(np.mean(vals)), "std_sentiment": float(np.std(vals))})
    return pd.DataFrame(rows)


def _metrics_vs_human(human: pd.DataFrame, method: pd.DataFrame, method_name: str, community: int) -> Dict[str, Any]:
    merged = human.merge(method, on="time_step", suffixes=("_human", "_method"))
    if merged.empty:
        return {}
    h_mean = merged["mean_sentiment_human"].to_numpy()
    m_mean = merged["mean_sentiment_method"].to_numpy()
    h_std = merged["std_sentiment_human"].to_numpy()
    m_std = merged["std_sentiment_method"].to_numpy()
    return {
        "community": community,
        "method": method_name,
        "trajectory_mae": float(np.mean(np.abs(h_mean - m_mean))),
        "trajectory_rmse": rmse(h_mean, m_mean),
        "bias_error": float(abs(float(np.mean(m_mean)) - float(np.mean(h_mean)))),
        "diversity_error": float(abs(float(np.mean(m_std)) - float(np.mean(h_std)))),
        "jsd": jensen_shannon_divergence(h_mean, m_mean),
        "mean_sentiment": float(np.mean(m_mean)),
        "std_sentiment": float(np.mean(m_std)),
        "mean_human_sentiment": float(np.mean(h_mean)),
        "std_human_sentiment": float(np.mean(h_std)),
        "n_time_steps_overlap": int(len(merged)),
        "sentiment_mode": "heuristic",
    }


def run_sentiment(cfg: dict) -> pd.DataFrame:
    community = int(cfg.get("community", 4))
    human_path = resolve_repo_path(str(cfg["human_jsonl"]))
    human_traj = _sentiment_trajectory_from_jsonl(human_path)

    rows: List[Dict[str, Any]] = []
    per_step_dir = cfg.get("per_step_archive_dir")
    if per_step_dir and os.path.isdir(resolve_repo_path(per_step_dir)):
        base = resolve_repo_path(per_step_dir)
        for method, fname in (("evobot", "group_opinion_per_step_evobot.csv"), ("debateevo", "group_opinion_per_step_ours.csv")):
            p = os.path.join(base, fname)
            if not os.path.isfile(p):
                continue
            mdf = pd.read_csv(p)
            if "evobot_mean_opinion" in mdf.columns:
                if method == "evobot":
                    mean_col, std_col = "evobot_mean_opinion", "evobot_std_opinion"
                else:
                    mean_col = "ours_mean_opinion" if "ours_mean_opinion" in mdf.columns else "debateevo_mean_opinion"
                    std_col = "ours_std_opinion" if "ours_std_opinion" in mdf.columns else "debateevo_std_opinion"
                method_traj = pd.DataFrame(
                    {
                        "time_step": mdf["time_step"],
                        "mean_sentiment": mdf[mean_col],
                        "std_sentiment": mdf[std_col] if std_col in mdf.columns else 0.0,
                    }
                )
            else:
                continue
            row = _metrics_vs_human(human_traj, method_traj, method, community)
            if row:
                rows.append(row)

    for method in cfg.get("methods", []):
        name = str(method["name"])
        path = resolve_repo_path(str(method["jsonl"]))
        if not os.path.isfile(path):
            logging.warning("MISSING sentiment jsonl %s", path)
            continue
        traj = _sentiment_trajectory_from_jsonl(path)
        row = _metrics_vs_human(human_traj, traj, name, community)
        if row:
            rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Group sentiment simulation metrics")
    ap.add_argument("--config", default="evaluation/configs/sentiment_comm4.yaml")
    ap.add_argument("--output-dir", default="")
    args = ap.parse_args()

    raw = load_yaml(resolve_repo_path(args.config))
    cfg = raw.get("sentiment", raw)
    out_dir = resolve_repo_path(args.output_dir) if args.output_dir else make_run_dir("sentiment")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config, seed=seed)

    df = run_sentiment(cfg)
    if df.empty:
        logging.error("No sentiment metrics produced")
        sys.exit(1)
    out_csv = os.path.join(out_dir, "sentiment_metrics.csv")
    df.to_csv(out_csv, index=False)
    write_json(os.path.join(out_dir, "summary.json"), {"csv": out_csv, "n_rows": len(df)})
    logging.info("Sentiment metrics -> %s", out_csv)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
