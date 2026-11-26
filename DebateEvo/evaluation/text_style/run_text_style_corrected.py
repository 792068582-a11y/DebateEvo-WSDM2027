#!/usr/bin/env python3
"""
修正版 text-style 统计（不覆盖旧表）。

修正点：
1. Mention 仅用 @\\w+ / <user> / [USER]，去掉 \\bUSER\\b 假阳性。
2. 分 corpus_scope：
   - mixed_full：全 id_tweet（含未改动的真人推文，与旧表口径相同但 mention 修正）
   - real_human_users：4721 真人用户推文（对照基线）
   - bot_generated_only：839 bot 位 DPO 生成推文（评估生成质量）
   - orig_bot_accounts：839 bot 位 human 文件中的原始 bot 推文
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.io import load_yaml, save_run_metadata, set_global_seed, setup_logging, write_json  # noqa: E402
from evaluation.common.paths import make_run_dir, resolve_repo_path  # noqa: E402
from evaluation.text_style.metrics import (  # noqa: E402
    _MENTION_RES_CORRECTED,
    compute_text_style_metrics,
    load_id_tweet_texts,
)


def _load_id_tweet(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _user_tweets(value: Any, cap: int) -> List[str]:
    tweets = [value] if isinstance(value, str) else [str(x) for x in value if isinstance(x, str)]
    tweets = [t.strip() for t in tweets if t and t.strip()]
    if cap > 0:
        tweets = tweets[:cap]
    return tweets


def _split_bot_human_uids(
    human_data: Dict[str, Any],
    method_data: Dict[str, Any],
    cap: int,
) -> Tuple[List[str], List[str]]:
    bot_uids: List[str] = []
    human_uids: List[str] = []
    for uid in method_data:
        if uid not in human_data:
            continue
        if _user_tweets(human_data[uid], cap) != _user_tweets(method_data[uid], cap):
            bot_uids.append(uid)
        else:
            human_uids.append(uid)
    return bot_uids, human_uids


def _collect_uids(data: Dict[str, Any], uids: Sequence[str], cap: int) -> List[str]:
    texts: List[str] = []
    for uid in uids:
        if uid not in data:
            continue
        texts.extend(_user_tweets(data[uid], cap))
    return texts


def _metric_row(
    texts: Sequence[str],
    *,
    method: str,
    community: int,
    seed: int,
    corpus_scope: str,
    n_users: int,
    cap: int,
) -> Dict[str, Any]:
    return compute_text_style_metrics(
        texts,
        method=method,
        community=community,
        seed=seed,
        mention_patterns=_MENTION_RES_CORRECTED,
        corpus_scope=corpus_scope,
        n_users=n_users,
        max_tweets_per_user=cap,
    )


def build_rows(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    block = cfg.get("text_style", cfg)
    community = int(block.get("community", 4))
    seed = int(block.get("seed", 42))
    cap_full = int(block.get("max_tweets_per_user", 20))
    cap_bot = int(block.get("bot_slot_max_tweets_per_user", 7))
    corpora: Dict[str, str] = block.get("corpora", {})
    human_path = resolve_repo_path(corpora["human"])
    human_data = _load_id_tweet(human_path)

    mixed_rows: List[Dict[str, Any]] = []
    bot_rows: List[Dict[str, Any]] = []

    ref_method_data = _load_id_tweet(resolve_repo_path(corpora.get("evobot", corpora.get("debateevo", ""))))
    bot_uids, human_uids = _split_bot_human_uids(human_data, ref_method_data, cap_full)

    for name, rel_path in corpora.items():
        path = resolve_repo_path(rel_path)
        if not os.path.isfile(path):
            continue
        data = _load_id_tweet(path)

        mixed_rows.append(
            _metric_row(
                load_id_tweet_texts(path, cap_full),
                method=name,
                community=community,
                seed=seed,
                corpus_scope="mixed_full",
                n_users=len(data),
                cap=cap_full,
            )
        )

        if name == "human":
            bot_rows.append(
                _metric_row(
                    _collect_uids(human_data, human_uids, cap_full),
                    method="real_human_users",
                    community=community,
                    seed=seed,
                    corpus_scope="real_human_users",
                    n_users=len(human_uids),
                    cap=cap_full,
                )
            )
            bot_rows.append(
                _metric_row(
                    _collect_uids(human_data, human_uids, cap_bot),
                    method="real_human_users_cap7",
                    community=community,
                    seed=seed,
                    corpus_scope="real_human_users_matched_cap",
                    n_users=len(human_uids),
                    cap=cap_bot,
                )
            )
            bot_rows.append(
                _metric_row(
                    _collect_uids(human_data, bot_uids, cap_bot),
                    method="orig_bot_accounts",
                    community=community,
                    seed=seed,
                    corpus_scope="orig_bot_accounts",
                    n_users=len(bot_uids),
                    cap=cap_bot,
                )
            )
            continue

        if name in ("evobot", "debateevo", "evobot_a0", "debateevo_a5"):
            display = name
            if name == "evobot_a0":
                display = "evobot"
            elif name == "debateevo_a5":
                display = "debateevo"
            bot_rows.append(
                _metric_row(
                    _collect_uids(data, bot_uids, cap_bot),
                    method=f"{display}_generated",
                    community=community,
                    seed=seed,
                    corpus_scope="bot_generated_only",
                    n_users=len(bot_uids),
                    cap=cap_bot,
                )
            )

    meta = {
        "community": community,
        "seed": seed,
        "n_bot_users": len(bot_uids),
        "n_human_users": len(human_uids),
        "cap_full": cap_full,
        "cap_bot": cap_bot,
        "mention_patterns": ["@\\w+", "<user>", "[USER]"],
        "note_mixed_full": "含未改动的真人推文；EvoBot/DebateEvo 约 93.7% 推文与 human 文件相同",
        "note_bot_only": "仅 839 bot 位生成推文；cap=7 对齐 DPO 平均输出条数",
    }
    for rows in (mixed_rows, bot_rows):
        for row in rows:
            row.update(
                {
                    "n_bot_users_ref": len(bot_uids),
                    "n_human_users_ref": len(human_uids),
                }
            )
    return mixed_rows, bot_rows, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Corrected text-style metrics (new tables only)")
    ap.add_argument("--config", default="evaluation/configs/text_style_comm4.yaml")
    ap.add_argument(
        "--output-mixed",
        default="reviewer_response_ready/tables/text_style_corrected_mixed_comm4.csv",
    )
    ap.add_argument(
        "--output-bot-only",
        default="reviewer_response_ready/tables/text_style_corrected_bot_only_comm4.csv",
    )
    ap.add_argument(
        "--output-meta",
        default="reviewer_response_ready/tables/text_style_corrected_comm4_meta.json",
    )
    ap.add_argument("--metrics-dir", default="", help="Optional experiments/metrics copy")
    args = ap.parse_args()

    cfg = load_yaml(resolve_repo_path(args.config))
    os.chdir(REPO_ROOT)
    set_global_seed(int(cfg.get("text_style", cfg).get("seed", 42)))

    mixed_rows, bot_rows, meta = build_rows(cfg)
    mixed_df = pd.DataFrame(mixed_rows)
    bot_df = pd.DataFrame(bot_rows)

    mixed_out = resolve_repo_path(args.output_mixed)
    bot_out = resolve_repo_path(args.output_bot_only)
    meta_out = resolve_repo_path(args.output_meta)
    os.makedirs(os.path.dirname(mixed_out), exist_ok=True)
    mixed_df.to_csv(mixed_out, index=False)
    bot_df.to_csv(bot_out, index=False)
    write_json(meta_out, meta)

    if args.metrics_dir:
        out_dir = resolve_repo_path(args.metrics_dir)
        os.makedirs(out_dir, exist_ok=True)
        setup_logging(os.path.join(out_dir, "run.log"))
        save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config, seed=meta["seed"])
        mixed_df.to_csv(os.path.join(out_dir, "text_style_corrected_mixed.csv"), index=False)
        bot_df.to_csv(os.path.join(out_dir, "text_style_corrected_bot_only.csv"), index=False)
        write_json(os.path.join(out_dir, "text_style_corrected_meta.json"), meta)

    print("=== mixed_full (corrected mention) ===")
    print(mixed_df.to_string(index=False))
    print("\n=== bot-only / real-human slices ===")
    print(bot_df.to_string(index=False))
    print(f"\nWrote:\n  {mixed_out}\n  {bot_out}\n  {meta_out}")


if __name__ == "__main__":
    main()
