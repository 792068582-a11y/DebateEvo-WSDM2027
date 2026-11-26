"""Independent Cascade (IC) style propagation on following graph + jsonl activity."""
from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

from evaluation.common.jsonl_io import load_jsonl, pick_text


@dataclass
class Graph:
    followers: Dict[str, Set[str]]  # user -> users who follow them

    @classmethod
    def from_edge_csv(
        cls,
        edge_csv: str,
        *,
        relation_keep: Iterable[str] = ("following", "followers"),
    ) -> "Graph":
        keep = {r.lower() for r in relation_keep}
        followers: Dict[str, Set[str]] = defaultdict(set)
        with open(edge_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rel = str(row.get("relation", "")).strip().lower()
                if rel not in keep:
                    continue
                s = str(row.get("source_id", "")).strip()
                t = str(row.get("target_id", "")).strip()
                if not s or not t:
                    continue
                # source follows target -> s is a follower of t
                followers[t].add(s)
        return cls(followers=dict(followers))


def load_bot_seeds(label_csv: str, n: int = 30) -> List[str]:
    bots: List[str] = []
    with open(label_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("label", "")).strip().lower() == "bot":
                uid = str(row.get("id", "")).strip()
                if uid:
                    bots.append(uid)
    return bots[:n]


def discover_event_seeds(
    jsonl_path: str,
    event_regex: str,
    n: int,
    *,
    time_field: str = "time_step",
    user_field: str = "user_id",
) -> List[str]:
    pat = re.compile(event_regex, re.I) if event_regex else None
    seen: List[str] = []
    seen_set: Set[str] = set()
    for row in load_jsonl(jsonl_path):
        text = pick_text(row)
        if pat and (not text or not pat.search(text)):
            continue
        uid = str(row.get(user_field) or row.get("uid") or row.get("id") or "").strip()
        if uid and uid not in seen_set:
            seen_set.add(uid)
            seen.append(uid)
            if len(seen) >= n:
                break
    return seen


def build_activity_index(
    jsonl_path: str,
    *,
    event_regex: Optional[str] = None,
    max_step: Optional[int] = None,
    time_field: str = "time_step",
    user_field: str = "user_id",
) -> Dict[int, Set[str]]:
    pat = re.compile(event_regex, re.I) if event_regex else None
    active: Dict[int, Set[str]] = defaultdict(set)
    for row in load_jsonl(jsonl_path):
        text = pick_text(row)
        if pat and (not text or not pat.search(text)):
            continue
        uid = str(row.get(user_field) or row.get("uid") or row.get("id") or "").strip()
        if not uid:
            continue
        step = int(row.get(time_field, 0))
        if max_step is not None and step >= max_step:
            continue
        active[step].add(uid)
    return dict(active)


def simulate_ic_cascade(
    graph: Graph,
    seeds: List[str],
    activity: Dict[int, Set[str]],
    *,
    max_steps: int = 96,
    propagation_prob: float = 1.0,
    rng: random.Random,
    include_posters: bool = True,
) -> pd.DataFrame:
    """
    At each time step, users who post (activity) infect their followers with IC probability.
    Posters matching the event also join the participant set directly.
    """
    participants: Set[str] = set(seeds)
    rows: List[Dict[str, int]] = []

    for t in range(max_steps):
        new_participants: Set[str] = set()
        posters = activity.get(t, set())

        if include_posters:
            new_participants.update(posters)

        for v in posters:
            for follower in graph.followers.get(v, ()):
                if follower in participants or follower in new_participants:
                    continue
                if propagation_prob >= 1.0 or rng.random() < propagation_prob:
                    new_participants.add(follower)

        n_new = len(new_participants - participants)
        participants |= new_participants
        rows.append(
            {
                "time_step": t,
                "time_bucket": t,
                "new_participants": n_new,
                "cumulative_unique_participants": len(participants),
            }
        )

    return pd.DataFrame(rows)


def simulate_real_reference(
    graph: Graph,
    seeds: List[str],
    human_activity: Dict[int, Set[str]],
    *,
    max_steps: int = 96,
) -> pd.DataFrame:
    """Real reference: cumulative users who posted (event-matching) plus IC spread on human activity."""
    return simulate_ic_cascade(
        graph,
        seeds,
        human_activity,
        max_steps=max_steps,
        propagation_prob=1.0,
        rng=random.Random(0),
        include_posters=True,
    )
