#!/usr/bin/env python3
"""
文本 marker 与风格指标（§3.1）。

Real Human / EvoBot / DebateEvo 使用完全相同的统计流程。
"""
from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from typing import Any, Dict, List

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.io import load_yaml, save_run_metadata, set_global_seed, setup_logging, write_json  # noqa: E402
from evaluation.common.paths import eval_reports_root, make_run_dir, resolve_repo_path  # noqa: E402
from evaluation.text_style.metrics import (  # noqa: E402
    compute_text_style_metrics,
    load_id_tweet_texts,
    marker_counts,
    wasserstein_1d,
)


def _sample_lines(texts: List[str], k: int, seed: int) -> List[str]:
    if len(texts) <= k:
        return list(texts)
    rng = random.Random(seed)
    return rng.sample(texts, k)


def main() -> None:
    ap = argparse.ArgumentParser(description="Text style and marker audit")
    ap.add_argument("--config", default="evaluation/configs/text_style_comm4.yaml")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_yaml(resolve_repo_path(args.config))
    block = cfg.get("text_style", cfg)
    community = int(block.get("community", 4))
    seed = int(block.get("seed", args.seed))
    max_tweets = int(block.get("max_tweets_per_user", 20))
    corpora: Dict[str, str] = block.get("corpora", {})
    audit_samples = int(block.get("audit_sample_size", 50))

    out_dir = resolve_repo_path(args.output_dir) if args.output_dir else make_run_dir("text_style")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    set_global_seed(seed)
    save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config, seed=seed)

    rows: List[Dict[str, Any]] = []
    marker_rows: List[Dict[str, Any]] = []
    audit_lines: List[str] = []
    ref_lengths: List[int] = []

    for name, path in corpora.items():
        rp = resolve_repo_path(path)
        if not os.path.isfile(rp):
            logging.warning("MISSING corpus %s: %s", name, rp)
            continue
        texts = load_id_tweet_texts(rp, max_tweets)
        m = compute_text_style_metrics(texts, method=name, community=community, seed=seed)
        rows.append(m)
        if name.lower() in ("human", "real_human", "real"):
            ref_lengths = [len(t) for t in texts]

        mc = marker_counts(texts)
        for pat, cnt in mc.items():
            marker_rows.append({"method": name, "pattern": pat, "count": cnt})

        for line in _sample_lines(texts, audit_samples, seed):
            audit_lines.append(f"[{name}]\t{line[:500]}")

    df = pd.DataFrame(rows)
    style_csv = os.path.join(out_dir, "text_style_metrics.csv")
    df.to_csv(style_csv, index=False)

    if ref_lengths and len(rows) > 1:
        for i, r in enumerate(rows):
            method = r["method"]
            rp = resolve_repo_path(corpora.get(method, ""))
            if not os.path.isfile(rp):
                continue
            texts = load_id_tweet_texts(rp, max_tweets)
            rows[i]["length_wasserstein_vs_human"] = wasserstein_1d([len(t) for t in texts], ref_lengths)

    pd.DataFrame(marker_rows).to_csv(os.path.join(out_dir, "text_marker_counts.csv"), index=False)
    df.to_csv(style_csv, index=False)

    audit_md = os.path.join(eval_reports_root(), "text_preprocessing_audit.md")
    os.makedirs(eval_reports_root(), exist_ok=True)
    with open(audit_md, "w", encoding="utf-8") as f:
        f.write("# Text Preprocessing Audit\n\n")
        f.write(f"- community: {community}\n")
        f.write(f"- seed: {seed}\n")
        f.write(f"- corpora: {list(corpora.keys())}\n\n")
        f.write("## Sample lines (random)\n\n")
        for line in audit_lines[: audit_samples * max(1, len(corpora))]:
            f.write(f"- {line}\n")

    write_json(os.path.join(out_dir, "summary.json"), {"style_csv": style_csv, "audit_md": audit_md})
    logging.info("Text style metrics -> %s", style_csv)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
