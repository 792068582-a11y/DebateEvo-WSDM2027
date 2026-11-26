"""Lightweight heuristic sentiment scorer (matches archived 'heuristic' mode)."""
from __future__ import annotations

import re
from typing import Iterable

_POS = re.compile(
    r"\b(good|great|awesome|happy|love|win|won|congrat|best|excited|amazing|thanks|celebr|beautiful|strong|believe)\b",
    re.I,
)
_NEG = re.compile(
    r"\b(bad|sad|hate|lose|lost|fail|worst|angry|attack|war|fake|bot|spam|terrible|awful|wrong|threat)\b",
    re.I,
)


def heuristic_sentiment(text: str) -> float:
    if not text or not str(text).strip():
        return 0.0
    t = str(text)
    pos = len(_POS.findall(t))
    neg = len(_NEG.findall(t))
    if pos + neg == 0:
        return 0.0
    return float((pos - neg) / (pos + neg))


def mean_sentiment(texts: Iterable[str]) -> float:
    vals = [heuristic_sentiment(x) for x in texts if str(x).strip()]
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))
