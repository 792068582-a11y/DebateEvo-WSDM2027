#!/usr/bin/env python3
"""§3.1 Human Mention/URL 审计：解释预处理是否移除 @ / URL。"""
from __future__ import annotations

import argparse
import logging
import os
import random
import re
import sys
from typing import List

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.constants import MENTION_PATTERNS, URL_PATTERNS  # noqa: E402
from evaluation.common.io import save_run_metadata, setup_logging, write_json  # noqa: E402
from evaluation.common.paths import eval_reports_root, make_run_dir, resolve_repo_path  # noqa: E402
from evaluation.text_style.metrics import load_id_tweet_texts  # noqa: E402


def _count_patterns(texts: List[str], patterns: tuple) -> int:
    total = 0
    for t in texts:
        for p in patterns:
            total += len(re.findall(p, t, flags=re.IGNORECASE))
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="Human text mention/url audit")
    ap.add_argument("--human-path", default="data/processed_data_backup_comm4/id_tweet.json")
    ap.add_argument("--raw-path", default="")
    ap.add_argument("--sample-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="")
    args = ap.parse_args()

    out_dir = resolve_repo_path(args.output_dir) if args.output_dir else make_run_dir("text_audit")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    save_run_metadata(out_dir, command=" ".join(sys.argv))

    human_path = resolve_repo_path(args.human_path)
    texts = load_id_tweet_texts(human_path, max_tweets_per_user=20)
    n_tweets = len(texts)
    n_mention = _count_patterns(texts, MENTION_PATTERNS)
    n_url = _count_patterns(texts, URL_PATTERNS)

    rng = random.Random(args.seed)
    samples = rng.sample(texts, min(args.sample_size, len(texts))) if texts else []

    conclusion = (
        "Human Mention/URL rates near zero in processed id_tweet.json. "
        "This is consistent with upstream preprocessing that strips or replaces @mentions and URLs "
        "(see data/raw_data/preprocess.py URL removal). Mention/URL rates on **generated** bots "
        "should be interpreted relative to this already-sanitized human baseline, not raw Twitter."
    )
    if n_mention > 0 or n_url > 0:
        conclusion = (
            "Processed human tweets still contain some mention/url-like tokens; "
            "review samples below for placeholder vs literal patterns."
        )

    report_md = os.path.join(eval_reports_root(), "human_mention_url_audit.md")
    os.makedirs(eval_reports_root(), exist_ok=True)
    lines = [
        "# Human Mention / URL Audit (comm_4)",
        "",
        f"- Processed human file: `{human_path}`",
        f"- Total tweet strings scanned: **{n_tweets}**",
        f"- Mention pattern hits: **{n_mention}** ({n_mention/max(n_tweets,1):.6%})",
        f"- URL pattern hits: **{n_url}** ({n_url/max(n_tweets,1):.6%})",
        "",
        "## Conclusion",
        "",
        conclusion,
        "",
        "## Random samples",
        "",
    ]
    for i, s in enumerate(samples[:30], 1):
        lines.append(f"{i}. {s[:300]}")
    with open(report_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    write_json(
        os.path.join(out_dir, "audit_summary.json"),
        {
            "n_tweets": n_tweets,
            "mention_hits": n_mention,
            "url_hits": n_url,
            "report_md": report_md,
        },
    )
    logging.info("Human audit -> %s", report_md)
    print(f"mention_hits={n_mention} url_hits={n_url} report={report_md}")


if __name__ == "__main__":
    main()
