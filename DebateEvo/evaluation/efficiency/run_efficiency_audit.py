#!/usr/bin/env python3
"""§9 效率与成本：从训练日志提取 wall-clock / DPO / symbolic 耗时（不编造 API 单价）。"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from typing import Any, Dict, List

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.io import load_yaml, save_run_metadata, setup_logging, write_json  # noqa: E402
from evaluation.common.paths import make_run_dir, resolve_repo_path  # noqa: E402

_EPOCH = re.compile(r"=== epoch:\s*(\d+)\s*===")
_DPO_RT = re.compile(r"'train_runtime':\s*([\d.]+)")
_SYM = re.compile(r"\[Symbolic\].*共\s*(\d+)\s*条样本")
_API = re.compile(r"\[Symbolic\].*remote=([\w\-]+)")


def parse_train_log(path: str, label: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    current_epoch = None
    dpo_runtimes: List[float] = []
    sym_samples = None
    api_model = None

    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _EPOCH.search(line)
            if m:
                if current_epoch is not None and dpo_runtimes:
                    rows.append(
                        {
                            "log_file": label,
                            "epoch": current_epoch,
                            "dpo_train_runtime_sec": sum(dpo_runtimes),
                            "dpo_train_segments": len(dpo_runtimes),
                            "symbolic_samples": sym_samples,
                            "symbolic_api_model": api_model,
                        }
                    )
                current_epoch = int(m.group(1))
                dpo_runtimes = []
                sym_samples = None
                api_model = None
            rt = _DPO_RT.search(line)
            if rt and current_epoch is not None:
                dpo_runtimes.append(float(rt.group(1)))
            sm = _SYM.search(line)
            if sm:
                sym_samples = int(sm.group(1))
            am = _API.search(line)
            if am:
                api_model = am.group(1)

    if current_epoch is not None and dpo_runtimes:
        rows.append(
            {
                "log_file": label,
                "epoch": current_epoch,
                "dpo_train_runtime_sec": sum(dpo_runtimes),
                "dpo_train_segments": len(dpo_runtimes),
                "symbolic_samples": sym_samples,
                "symbolic_api_model": api_model,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Efficiency audit from train logs")
    ap.add_argument("--config", default="evaluation/configs/efficiency_comm4.yaml")
    ap.add_argument("--output-dir", default="")
    args = ap.parse_args()

    raw = load_yaml(resolve_repo_path(args.config))
    cfg = raw.get("efficiency", raw)
    out_dir = resolve_repo_path(args.output_dir) if args.output_dir else make_run_dir("efficiency")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config)

    all_rows: List[Dict[str, Any]] = []
    for item in cfg.get("logs", []):
        path = resolve_repo_path(str(item["path"]))
        label = str(item.get("label", os.path.basename(path)))
        if not os.path.isfile(path):
            logging.warning("MISSING log %s", path)
            continue
        all_rows.extend(parse_train_log(path, label))

    if not all_rows:
        logging.error("No efficiency rows parsed")
        sys.exit(1)

    df = pd.DataFrame(all_rows)
    csv_path = os.path.join(out_dir, "efficiency_summary.csv")
    df.to_csv(csv_path, index=False)
    total_dpo = float(df["dpo_train_runtime_sec"].sum())
    md_path = os.path.join(out_dir, "efficiency_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Efficiency Summary (comm_4)\n\n")
        f.write(f"- Total logged DPO train_runtime (sum of segments): **{total_dpo:.1f}s** (~{total_dpo/3600:.2f} h)\n")
        f.write("- API token cost: **not computed** (no pricing assumed)\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")

    write_json(os.path.join(out_dir, "summary.json"), {"csv": csv_path, "report_md": md_path})
    logging.info("Efficiency -> %s", csv_path)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
