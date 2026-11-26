"""Rule-based / multi-criteria DPO preference ranking (EXP-A6 RuleRank-DPO)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from evaluation.common.constants import HASHTAG_PATTERN, MENTION_PATTERNS, URL_PATTERNS

WORD_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)
EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "]+",
    flags=re.UNICODE,
)
_MENTION_RES = [re.compile(p, re.IGNORECASE) for p in MENTION_PATTERNS]
_URL_RES = [re.compile(p, re.IGNORECASE) for p in URL_PATTERNS]
_HASHTAG_RE = re.compile(HASHTAG_PATTERN)

FEATURE_NAMES: Tuple[str, ...] = (
    "text_length",
    "word_count",
    "hashtag_count",
    "hashtag_rate",
    "mention_count",
    "mention_rate",
    "url_count",
    "url_rate",
    "emoji_count",
    "emoji_rate",
)


def _count_matches(text: str, patterns: Sequence[re.Pattern]) -> int:
    total = 0
    for p in patterns:
        total += len(p.findall(text))
    return total


def extract_text_features(text: str) -> Dict[str, float]:
    t = (text or "").strip()
    wc = max(1, len(WORD_RE.findall(t)))
    text_len = float(len(t))
    hashtag_count = float(len(_HASHTAG_RE.findall(t)))
    mention_count = float(_count_matches(t, _MENTION_RES))
    url_count = float(_count_matches(t, _URL_RES))
    emoji_count = float(len(EMOJI_RE.findall(t)))
    return {
        "text_length": text_len,
        "word_count": float(wc),
        "hashtag_count": hashtag_count,
        "hashtag_rate": hashtag_count / wc,
        "mention_count": mention_count,
        "mention_rate": mention_count / wc,
        "url_count": url_count,
        "url_rate": url_count / wc,
        "emoji_count": emoji_count,
        "emoji_rate": emoji_count / wc,
    }


def compute_style_score(text: str, reference: Dict[str, Any]) -> float:
    """style_distance = mean(|z_i|); style_score = exp(-style_distance). std=0 的特征跳过。"""
    feats = extract_text_features(text)
    means = reference["means"]
    stds = reference["stds"]
    z_abs: List[float] = []
    for name in FEATURE_NAMES:
        std = float(stds.get(name, 0.0))
        if std <= 1e-9:
            continue
        z = abs(float(feats[name]) - float(means[name])) / std
        z_abs.append(z)
    if not z_abs:
        return 1.0
    return float(math.exp(-sum(z_abs) / len(z_abs)))


def combine_rule_score(human_score: float, style_score: float, lambda_rule: float) -> float:
    return float(human_score) + float(lambda_rule) * float(style_score)


def load_human_style_reference(
    comm: int,
    *,
    raw_data_folder: Optional[str] = None,
    processed_data_folder: Optional[str] = None,
) -> Dict[str, Any]:
    """从真实 human tweets 估计各文本特征的 mean/std。"""
    raw = Path(raw_data_folder or f"data/raw_data/community_{comm}")
    proc = Path(processed_data_folder or f"data/processed_data/community_{comm}")
    labels = pd.read_csv(raw / "label.csv")
    user_ids = labels["id"].astype(str).tolist()
    label_vals = labels["label"].astype(str).tolist()
    with open(proc / "id_tweet.json", "r", encoding="utf-8") as f:
        id_tweet = json.load(f)

    rows: List[Dict[str, float]] = []
    for key, tweets in id_tweet.items():
        try:
            idx = int(key)
        except (TypeError, ValueError):
            continue
        if idx < 0 or idx >= len(label_vals):
            continue
        if label_vals[idx] != "human":
            continue
        if isinstance(tweets, str):
            tweet_list = [tweets]
        else:
            tweet_list = [str(x) for x in tweets if isinstance(x, str)]
        for tw in tweet_list:
            tw = tw.strip()
            if tw:
                rows.append(extract_text_features(tw))

    if not rows:
        raise RuntimeError(f"comm_{comm}: 无法从 human tweets 构建 style reference（0 条）")

    arr = {name: np.array([r[name] for r in rows], dtype=float) for name in FEATURE_NAMES}
    means = {name: float(arr[name].mean()) for name in FEATURE_NAMES}
    stds = {name: float(arr[name].std(ddof=0)) for name in FEATURE_NAMES}
    return {
        "community": comm,
        "n_human_tweets": len(rows),
        "feature_names": list(FEATURE_NAMES),
        "means": means,
        "stds": stds,
    }


def save_human_style_reference(reference: Dict[str, Any], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reference, f, ensure_ascii=False, indent=2)


def build_dpo_rule_rank_rows(
    prompts: Sequence[str],
    response_1: Sequence[str],
    response_2: Sequence[str],
    human_scores_1: Sequence[float],
    human_scores_2: Sequence[float],
    style_scores_1: Sequence[float],
    style_scores_2: Sequence[float],
    *,
    lambda_rule: float,
    target_uids: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i, prompt in enumerate(prompts):
        p1 = float(human_scores_1[i])
        p2 = float(human_scores_2[i])
        st1 = float(style_scores_1[i])
        st2 = float(style_scores_2[i])
        s1 = combine_rule_score(p1, st1, lambda_rule)
        s2 = combine_rule_score(p2, st2, lambda_rule)
        if s1 >= s2:
            chosen, rejected = response_1[i], response_2[i]
            p_ch, p_rej = p1, p2
            st_ch, st_rej = st1, st2
            s_ch, s_rej = s1, s2
            det_only_winner = 0 if p1 >= p2 else 1
        else:
            chosen, rejected = response_2[i], response_1[i]
            p_ch, p_rej = p2, p1
            st_ch, st_rej = st2, st1
            s_ch, s_rej = s2, s1
            det_only_winner = 0 if p1 >= p2 else 1
        final_winner = 0 if s1 >= s2 else 1
        row = {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "botrgcn_p_human": p_ch,
            "botrgcn_p_human_rejected": p_rej,
            "dpo_chosen_p_human": p_ch,
            "dpo_rejected_p_human": p_rej,
            "detector_score_chosen": p_ch,
            "detector_score_rejected": p_rej,
            "style_score_chosen": st_ch,
            "style_score_rejected": st_rej,
            "rule_score_chosen": s_ch,
            "rule_score_rejected": s_rej,
            "final_score_chosen": s_ch,
            "final_score_rejected": s_rej,
            "dpo_score_margin": float(s_ch - s_rej),
            "botrgcn_confidence": abs(p_ch - 0.5),
            "salf_weight": float(abs(s_ch - s_rej)) + 1e-8,
            "whether_rule_changed_ranking": bool(det_only_winner != final_winner),
            "dpo_preference_score_mode": "detector+lambda_rule*style",
            "dpo_lambda_rule": float(lambda_rule),
        }
        if target_uids is not None and i < len(target_uids):
            row["dpo_target_uid"] = target_uids[i]
        rows.append(row)
    return rows
