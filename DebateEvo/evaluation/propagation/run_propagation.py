#!/usr/bin/env python3
"""§12 信息传播定量评价：归档 CSV 或 jsonl 活动曲线。"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.io import load_yaml, save_run_metadata, set_global_seed, setup_logging, write_json  # noqa: E402
from evaluation.common.jsonl_io import cumulative_activity_curve, load_jsonl  # noqa: E402
from evaluation.common.paths import eval_figures_root, eval_tables_root, make_run_dir, resolve_repo_path  # noqa: E402
from evaluation.common.trajectory_metrics import summarize_trajectory  # noqa: E402


def _load_curve_csv(path: str, y_col: str = "cumulative_unique_participants") -> pd.DataFrame:
    df = pd.read_csv(path)
    if y_col not in df.columns:
        for alt in ("cumulative_informed_users", "cumulative_unique_participants"):
            if alt in df.columns:
                y_col = alt
                break
    if "time_step" not in df.columns:
        df = df.reset_index().rename(columns={"index": "time_step"})
    return df[["time_step", y_col]].rename(columns={y_col: "value"})


def _curve_from_jsonl(path: str, event_regex: str) -> pd.DataFrame:
    rows = load_jsonl(path)
    curve = cumulative_activity_curve(rows, event_regex=event_regex or None)
    if not curve:
        return pd.DataFrame(columns=["time_step", "value"])
    df = pd.DataFrame(curve)
    return df.rename(columns={"cumulative_unique_participants": "value"})


def _plot_event(
    real: pd.DataFrame,
    sims: Dict[str, pd.DataFrame],
    title: str,
    out: str,
    *,
    sim_stdev: Optional[Dict[str, pd.Series]] = None,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(real["time_step"], real["value"], label="human(real)", linewidth=2)
    for name, df in sims.items():
        ax.plot(df["time_step"], df["value"], label=name, alpha=0.85)
        if sim_stdev and name in sim_stdev:
            std = sim_stdev[name]
            ax.fill_between(
                df["time_step"],
                df["value"] - std,
                df["value"] + std,
                alpha=0.15,
            )
    ax.set_xlabel("Time step")
    ax.set_ylabel("Cumulative participants")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _find_ic_manifest(cfg: dict) -> Optional[str]:
    explicit = cfg.get("ic_manifest_path")
    if explicit and os.path.isfile(resolve_repo_path(str(explicit))):
        return resolve_repo_path(str(explicit))
    pattern = cfg.get("ic_manifest_glob", "experiments/metrics/propagation_ic/*/ic_simulation_manifest.json")
    hits = sorted(glob.glob(resolve_repo_path(str(pattern))))
    return hits[-1] if hits else None


def _load_ic_manifest_events(manifest_path: str) -> List[Dict[str, Any]]:
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    events: List[Dict[str, Any]] = []
    for ev in manifest.get("events", []):
        event_name = ev["event"]
        real_csv = ev["real_csv"]
        for mname, minfo in ev.get("methods", {}).items():
            events.append(
                {
                    "name": event_name,
                    "query": ev.get("query", ""),
                    "real_csv": real_csv,
                    "method": mname,
                    "run_csvs": minfo.get("run_csvs", []),
                    "n_runs": minfo.get("n_runs", len(minfo.get("run_csvs", []))),
                }
            )
    return events


def run_propagation_from_ic(cfg: dict, out_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    manifest_path = _find_ic_manifest(cfg)
    if not manifest_path:
        return pd.DataFrame(), pd.DataFrame()

    logging.info("Loading IC manifest %s", manifest_path)
    ic_events = _load_ic_manifest_events(manifest_path)
    rows: List[Dict[str, Any]] = []
    run_rows: List[Dict[str, Any]] = []
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    by_event: Dict[str, Dict[str, Any]] = {}
    for item in ic_events:
        by_event.setdefault(item["name"], {"real_csv": item["real_csv"], "methods": {}})
        by_event[item["name"]]["methods"][item["method"]] = item["run_csvs"]

    for event_name, bundle in by_event.items():
        real_df = _load_curve_csv(bundle["real_csv"])
        real_y = real_df["value"].to_numpy()
        sim_plot: Dict[str, pd.DataFrame] = {}
        sim_stdev: Dict[str, pd.Series] = {}

        for mname, run_csvs in bundle["methods"].items():
            if not run_csvs:
                continue
            maes, rmses, curves = [], [], []
            for run_id, csv_path in enumerate(run_csvs):
                sim_df = _load_curve_csv(csv_path)
                sim_y = sim_df["value"].to_numpy()
                m = summarize_trajectory(real_y, sim_y)
                maes.append(m["mae"])
                rmses.append(m["rmse"])
                curves.append(sim_y)
                for i in range(len(sim_df)):
                    run_rows.append(
                        {
                            "event": event_name,
                            "method": mname,
                            "run_id": run_id,
                            "time_step": int(sim_df.iloc[i]["time_step"]),
                            "sim_value": float(sim_df.iloc[i]["value"]),
                            "real_value": float(real_df.iloc[i]["value"]) if i < len(real_df) else float("nan"),
                        }
                    )

            mean_curve = np.mean(np.stack([c[: len(real_y)] for c in curves], axis=0), axis=0)
            std_curve = np.std(np.stack([c[: len(real_y)] for c in curves], axis=0), axis=0)
            sim_plot[mname] = pd.DataFrame({"time_step": real_df["time_step"], "value": mean_curve})
            sim_stdev[mname] = pd.Series(std_curve)

            row = {
                "community": cfg.get("community"),
                "event": event_name,
                "method": mname,
                "reference": "human_ic_real",
                "n_runs": len(run_csvs),
                "mae_mean": float(np.mean(maes)),
                "mae_std": float(np.std(maes)),
                "rmse_mean": float(np.mean(rmses)),
                "rmse_std": float(np.std(rmses)),
            }
            # also store metrics from mean curve for compatibility
            row.update(summarize_trajectory(real_y, mean_curve))
            row["mae"] = row["mae_mean"]
            row["rmse"] = row["rmse_mean"]
            rows.append(row)

        if sim_plot:
            _plot_event(
                real_df,
                sim_plot,
                f"IC Propagation — {event_name} (mean of {len(next(iter(bundle['methods'].values())))} runs)",
                os.path.join(fig_dir, f"propagation_event_{event_name}.pdf"),
                sim_stdev=sim_stdev,
            )

    return pd.DataFrame(rows), pd.DataFrame(run_rows)


def run_propagation_legacy(cfg: dict, out_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    run_rows: List[Dict[str, Any]] = []
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    for ev in cfg.get("events", []):
        event = str(ev["name"])
        event_regex = str(ev.get("query", "") or "")

        real_df = None
        if ev.get("real_csv"):
            real_df = _load_curve_csv(resolve_repo_path(str(ev["real_csv"])), str(ev.get("real_y_col", "cumulative_unique_participants")))
        elif ev.get("human_jsonl"):
            real_df = _curve_from_jsonl(resolve_repo_path(str(ev["human_jsonl"])), event_regex)

        if real_df is None or real_df.empty:
            logging.warning("SKIP event %s: missing real curve", event)
            continue

        sim_dfs: Dict[str, pd.DataFrame] = {}
        for method in ev.get("methods", cfg.get("methods", [])):
            mname = str(method["name"])
            if method.get("sim_csv"):
                sim_df = _load_curve_csv(resolve_repo_path(str(method["sim_csv"])), str(method.get("sim_y_col", "cumulative_unique_participants")))
            elif method.get("jsonl"):
                sim_df = _curve_from_jsonl(resolve_repo_path(str(method["jsonl"])), event_regex)
            else:
                continue
            if sim_df.empty:
                logging.warning("SKIP %s/%s empty sim curve", event, mname)
                continue
            sim_dfs[mname] = sim_df
            metrics = summarize_trajectory(real_df["value"].to_numpy(), sim_df["value"].to_numpy())
            row = {
                "community": cfg.get("community"),
                "event": event,
                "method": mname,
                "reference": "human",
                **metrics,
            }
            rows.append(row)
            for i in range(len(sim_df)):
                run_rows.append(
                    {
                        "event": event,
                        "method": mname,
                        "run_id": 0,
                        "time_step": int(sim_df.iloc[i]["time_step"]),
                        "sim_value": float(sim_df.iloc[i]["value"]),
                        "real_value": float(real_df.iloc[i]["value"]) if i < len(real_df) else float("nan"),
                    }
                )

        if sim_dfs:
            _plot_event(
                real_df,
                sim_dfs,
                f"Propagation — {event}",
                os.path.join(fig_dir, f"propagation_event_{event}.pdf"),
            )

    return pd.DataFrame(rows), pd.DataFrame(run_rows)


def run_propagation(cfg: dict, out_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if cfg.get("ic_manifest_glob") or cfg.get("ic_manifest_path"):
        df, runs = run_propagation_from_ic(cfg, out_dir)
        if not df.empty:
            return df, runs
    return run_propagation_legacy(cfg, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Propagation quantitative evaluation")
    ap.add_argument("--config", default="evaluation/configs/propagation_comm4.yaml")
    ap.add_argument("--output-dir", default="")
    args = ap.parse_args()

    raw = load_yaml(resolve_repo_path(args.config))
    cfg = raw.get("propagation", raw)
    out_dir = resolve_repo_path(args.output_dir) if args.output_dir else make_run_dir("propagation")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config, seed=seed)

    summary_df, runs_df = run_propagation(cfg, out_dir)
    if summary_df.empty:
        logging.error("No propagation metrics produced")
        sys.exit(1)

    summary_path = os.path.join(out_dir, "propagation_summary.csv")
    runs_path = os.path.join(out_dir, "propagation_runs.csv")
    summary_df.to_csv(summary_path, index=False)
    runs_df.to_csv(runs_path, index=False)

    tables_dir = eval_tables_root()
    os.makedirs(tables_dir, exist_ok=True)
    tex_path = os.path.join(tables_dir, "propagation_results.tex")
    try:
        summary_df.to_latex(tex_path, index=False, float_format="%.4f")
    except Exception:
        tex_path = ""

    write_json(os.path.join(out_dir, "summary.json"), {"summary_csv": summary_path, "runs_csv": runs_path, "tex": tex_path})
    logging.info("Propagation summary -> %s (%d rows)", summary_path, len(summary_df))
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
