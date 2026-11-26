"""JSONL helpers for evaluation inputs."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def pick_text(row: Dict[str, Any], candidates: Optional[List[str]] = None) -> str:
    keys = candidates or ["text", "tweet", "generated"]
    for k in keys:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def cumulative_activity_curve(
    rows: Iterable[Dict[str, Any]],
    *,
    event_regex: Optional[str] = None,
    time_field: str = "time_step",
    user_field: str = "user_id",
    text_candidates: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    pat = re.compile(event_regex, re.I) if event_regex else None
    seen: Set[str] = set()
    by_step: Dict[int, Set[str]] = defaultdict(set)
    for row in rows:
        text = pick_text(row, text_candidates)
        if pat and text and not pat.search(text):
            continue
        if pat and not text:
            continue
        uid = str(row.get(user_field) or row.get("uid") or row.get("id") or "")
        if not uid:
            continue
        step = int(row.get(time_field, 0))
        by_step[step].add(uid)
    out: List[Dict[str, Any]] = []
    cumulative = 0
    for step in sorted(by_step):
        cumulative += len(by_step[step] - seen)
        seen.update(by_step[step])
        out.append({"time_step": step, "cumulative_unique_participants": cumulative})
    return out
