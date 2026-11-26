"""文本风格与 marker 统计（§3.1）。"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from evaluation.common.constants import (
    HASHTAG_PATTERN,
    MENTION_PATTERNS,
    MENTION_PATTERNS_CORRECTED,
    URL_PATTERNS,
)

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
_MENTION_RES_CORRECTED = [re.compile(p, re.IGNORECASE) for p in MENTION_PATTERNS_CORRECTED]
_URL_RES = [re.compile(p, re.IGNORECASE) for p in URL_PATTERNS]
_HASHTAG_RE = re.compile(HASHTAG_PATTERN)


def load_id_tweet_texts(path: str, max_tweets_per_user: int = 0) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    texts: List[str] = []
    for key in sorted(data.keys(), key=lambda x: int(x) if str(x).isdigit() else 0):
        v = data[key]
        tweets = [v] if isinstance(v, str) else [str(x) for x in v if isinstance(x, str)]
        tweets = [t.strip() for t in tweets if t and t.strip()]
        if max_tweets_per_user > 0:
            tweets = tweets[:max_tweets_per_user]
        texts.extend(tweets)
    return texts


def _match_any(text: str, patterns: Sequence[re.Pattern]) -> bool:
    return any(p.search(text) for p in patterns)


def marker_counts(
    texts: Sequence[str],
    *,
    mention_patterns: Sequence[re.Pattern] | None = None,
) -> Dict[str, int]:
    mention_res = list(mention_patterns) if mention_patterns is not None else _MENTION_RES
    c = Counter()
    for t in texts:
        if _match_any(t, mention_res):
            c["mention"] += 1
        if _match_any(t, _URL_RES):
            c["url"] += 1
        if _HASHTAG_RE.search(t):
            c["hashtag"] += 1
        if EMOJI_RE.search(t):
            c["emoji"] += 1
        for p in mention_res:
            for m in p.findall(t):
                c[f"mention_pattern:{p.pattern}"] += 1
        for p in _URL_RES:
            for m in p.findall(t):
                c[f"url_pattern:{p.pattern}"] += 1
    return dict(c)


def dist_n(tokens: Sequence[str], n: int) -> float:
    if n < 1 or len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def shannon_entropy(tokens: Sequence[str]) -> float:
    if not tokens:
        return 0.0
    c = Counter(tokens)
    total = sum(c.values())
    h = 0.0
    for v in c.values():
        p = v / total
        h -= p * np.log2(max(p, 1e-300))
    return float(h)


def tokenize_corpus(texts: Sequence[str], lowercase: bool = True) -> List[str]:
    out: List[str] = []
    for t in texts:
        s = (t or "").strip()
        if not s:
            continue
        if lowercase:
            s = s.lower()
        out.extend(WORD_RE.findall(s))
    return out


def exact_duplicate_rate(texts: Sequence[str]) -> float:
    if not texts:
        return 0.0
    norm = [t.strip().lower() for t in texts if t.strip()]
    if not norm:
        return 0.0
    return 1.0 - len(set(norm)) / len(norm)


def compute_text_style_metrics(
    texts: Sequence[str],
    *,
    method: str,
    community: int,
    seed: int = 0,
    mention_patterns: Sequence[re.Pattern] | None = None,
    corpus_scope: str = "",
    n_users: int = 0,
    max_tweets_per_user: int = 0,
) -> Dict[str, Any]:
    n = len(texts)
    tokens = tokenize_corpus(texts)
    lengths = [len(t) for t in texts]
    word_counts = [len(WORD_RE.findall(t)) for t in texts]
    mc = marker_counts(texts, mention_patterns=mention_patterns)
    row: Dict[str, Any] = {
        "method": method,
        "community": community,
        "seed": seed,
        "n_tweets": n,
        "mention_rate": mc.get("mention", 0) / n if n else 0.0,
        "url_rate": mc.get("url", 0) / n if n else 0.0,
        "hashtag_rate": mc.get("hashtag", 0) / n if n else 0.0,
        "emoji_rate": mc.get("emoji", 0) / n if n else 0.0,
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "median_length": float(np.median(lengths)) if lengths else 0.0,
        "mean_word_count": float(np.mean(word_counts)) if word_counts else 0.0,
        "duplicate_rate": exact_duplicate_rate(texts),
        "dist_1": dist_n(tokens, 1),
        "dist_2": dist_n(tokens, 2),
        "dist_3": dist_n(tokens, 3),
        "entropy": shannon_entropy(tokens),
        "vocab_size": len(set(tokens)),
        "total_tokens": len(tokens),
    }
    if corpus_scope:
        row["corpus_scope"] = corpus_scope
    if n_users:
        row["n_users"] = n_users
    if max_tweets_per_user:
        row["max_tweets_per_user"] = max_tweets_per_user
    return row


def wasserstein_1d(a: Sequence[float], b: Sequence[float]) -> float:
    try:
        from scipy.stats import wasserstein_distance

        if not a or not b:
            return float("nan")
        return float(wasserstein_distance(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))
    except ImportError:
        return float("nan")
