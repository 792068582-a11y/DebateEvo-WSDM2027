#!/usr/bin/env python3
"""§8.2 Symbolic pipeline statistics from human_gate_*.json."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from typing import Any, Dict, List

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.io import load_yaml, save_run_metadata, setup_logging, write_json  # noqa: E402
from evaluation.common.paths import make_run_dir, resolve_repo_path  # noqa: E402


def _parse_judge(rec: Dict[str, Any]) -> Dict[str, str]:
    jr = rec.get("judge_result") or {}
    if isinstance(jr, str):
        try:
            jr = json.loads(jr)
        except json.JSONDecodeError:
            jr = {}
    winner = str(jr.get("winner", "")).lower()
    label = str(jr.get("label", "")).lower()
    if not winner and rec.get("judge_raw"):
        try:
            raw = json.loads(rec["judge_raw"])
            winner = str(raw.get("winner", "")).lower()
            label = str(raw.get("label", label)).lower()
        except json.JSONDecodeError:
            pass
    return {"winner": winner or "unknown", "label": label or "unknown"}


def summarize_gate(path: str, epoch: int) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("debate_records_by_uid", {})
    winners = Counter()
    labels = Counter()
    parse_ok = 0
    has_rewrite = 0
    for rec in records.values():
        if rec.get("positive_opening_statement") and rec.get("negative_opening_statement"):
            parse_ok += 1
        if rec.get("positive_rebuttal") or rec.get("negative_question_and_rebuttal"):
            has_rewrite += 1
        j = _parse_judge(rec)
        winners[j["winner"]] += 1
        labels[j["label"]] += 1
    n = len(records)
    return {
        "epoch": epoch,
        "debate_robot_uids": len(data.get("debate_robot_uids", [])),
        "debate_records": n,
        "parse_complete": parse_ok,
        "records_with_rebuttal": has_rewrite,
        "parse_success_rate": parse_ok / n if n else 0.0,
        "judge_positive_wins": winners.get("positive", 0),
        "judge_negative_wins": winners.get("negative", 0),
        "judge_bot_labels": labels.get("bot", 0),
        "judge_human_labels": labels.get("human", 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Symbolic pipeline statistics")
    ap.add_argument("--config", default="evaluation/configs/symbolic_comm4.yaml")
    ap.add_argument("--output-dir", default="")
    args = ap.parse_args()

    raw = load_yaml(resolve_repo_path(args.config))
    cfg = raw.get("symbolic", raw)
    gate_dir = resolve_repo_path(str(cfg["human_gate_dir"]))
    epochs = list(cfg.get("epochs", range(5)))

    out_dir = resolve_repo_path(args.output_dir) if args.output_dir else make_run_dir("symbolic_pipeline")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config)

    rows: List[Dict[str, Any]] = []
    for ep in epochs:
        path = os.path.join(gate_dir, f"human_gate_{ep}.json")
        if not os.path.isfile(path):
            logging.warning("MISSING %s", path)
            continue
        rows.append(summarize_gate(path, int(ep)))

    if not rows:
        logging.error("No human_gate files found in %s", gate_dir)
        sys.exit(1)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "symbolic_pipeline_statistics.csv")
    df.to_csv(csv_path, index=False)
    write_json(os.path.join(out_dir, "summary.json"), {"csv": csv_path, "n_epochs": len(df)})
    logging.info("Symbolic stats -> %s", csv_path)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
