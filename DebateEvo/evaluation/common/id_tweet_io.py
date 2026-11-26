"""Load comm_* archive id_tweet JSON for propagation / activity indexing."""
from __future__ import annotations

import csv
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Set

from evaluation.common.jsonl_io import pick_text


def load_uid_index_from_label_csv(label_csv: str) -> List[str]:
    """Return ordered user ids; id_tweet keys index into this list."""
    uids: List[str] = []
    with open(label_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = str(row.get("id", "")).strip()
            if uid:
                uids.append(uid)
    return uids


def load_id_tweet(path: str) -> Dict[str, List[str]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"id_tweet must be dict, got {type(data)} from {path}")
    out: Dict[str, List[str]] = {}
    for key, val in data.items():
        if isinstance(val, str):
            out[str(key)] = [val]
        elif isinstance(val, list):
            out[str(key)] = [str(x) if x is not None else "" for x in val]
        else:
            out[str(key)] = []
    return out


def iter_id_tweet_activity_rows(
    id_tweet_path: str,
    uid_index: List[str],
    *,
    max_step: Optional[int] = None,
) -> Iterable[Dict[str, Any]]:
    """Yield rows compatible with jsonl activity builders."""
    data = load_id_tweet(id_tweet_path)
    for key in sorted(data.keys(), key=lambda x: int(x) if str(x).isdigit() else 0):
        ui = int(key)
        if ui < 0 or ui >= len(uid_index):
            continue
        uid = uid_index[ui]
        tweets = data[key]
        limit = len(tweets) if max_step is None else min(len(tweets), max_step)
        for step in range(limit):
            text = str(tweets[step] or "").strip()
            if not text:
                continue
            yield {
                "user_id": uid,
                "uid": uid,
                "id": uid,
                "user_index": ui,
                "time_step": step,
                "text": text,
                "tweet": text,
                "generated": text,
            }


def build_activity_index_from_id_tweet(
    id_tweet_path: str,
    uid_index: List[str],
    *,
    event_regex: Optional[str] = None,
    max_step: Optional[int] = None,
) -> Dict[int, Set[str]]:
    from collections import defaultdict

    pat = re.compile(event_regex, re.I) if event_regex else None
    active: Dict[int, Set[str]] = defaultdict(set)
    for row in iter_id_tweet_activity_rows(id_tweet_path, uid_index, max_step=max_step):
        text = pick_text(row)
        if pat and (not text or not pat.search(text)):
            continue
        uid = str(row["user_id"])
        step = int(row["time_step"])
        if max_step is not None and step >= max_step:
            continue
        active[step].add(uid)
    return dict(active)


def discover_event_seeds_from_id_tweet(
    id_tweet_path: str,
    uid_index: List[str],
    event_regex: str,
    n: int,
    *,
    max_step: Optional[int] = None,
) -> List[str]:
    pat = re.compile(event_regex, re.I) if event_regex else None
    seen: List[str] = []
    seen_set: Set[str] = set()
    for row in iter_id_tweet_activity_rows(id_tweet_path, uid_index, max_step=max_step):
        text = pick_text(row)
        if pat and (not text or not pat.search(text)):
            continue
        uid = str(row["user_id"])
        if uid not in seen_set:
            seen_set.add(uid)
            seen.append(uid)
            if len(seen) >= n:
                break
    return seen
