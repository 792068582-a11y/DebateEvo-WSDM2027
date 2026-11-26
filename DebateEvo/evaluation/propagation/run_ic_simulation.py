#!/usr/bin/env python3
"""
§12 IC 传播仿真（新实现，替代旧 post-train 脚本）。

模型：事件匹配发帖 + following 图上 Independent Cascade（follower_post_cascade）。
同一图、同一 seed、同一 max_steps；activity 来自 comm_* 归档 id_tweet（推荐）或 jsonl。
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.id_tweet_io import (  # noqa: E402
    build_activity_index_from_id_tweet,
    discover_event_seeds_from_id_tweet,
    load_uid_index_from_label_csv,
)
from evaluation.common.io import load_yaml, save_run_metadata, set_global_seed, setup_logging, write_json  # noqa: E402
from evaluation.common.paths import make_run_dir, resolve_repo_path  # noqa: E402
from evaluation.propagation.ic_simulator import (  # noqa: E402
    Graph,
    build_activity_index,
    discover_event_seeds,
    load_bot_seeds,
    simulate_ic_cascade,
    simulate_real_reference,
)


def _activity_source_key(method: dict) -> str:
    if method.get("id_tweet"):
        return resolve_repo_path(str(method["id_tweet"]))
    if method.get("jsonl"):
        return resolve_repo_path(str(method["jsonl"]))
    raise KeyError(f"method {method.get('name')} needs id_tweet or jsonl")


def _human_source(cfg: dict) -> Tuple[str, str]:
    if cfg.get("human_id_tweet"):
        path = resolve_repo_path(str(cfg["human_id_tweet"]))
        return path, "id_tweet"
    if cfg.get("human_jsonl"):
        path = resolve_repo_path(str(cfg["human_jsonl"]))
        return path, "jsonl"
    raise KeyError("ic_simulation needs human_id_tweet or human_jsonl")


def _build_activity(
    source_path: str,
    source_kind: str,
    uid_index: List[str],
    *,
    query: str,
    max_steps: int,
) -> Dict[int, set]:
    if source_kind == "id_tweet":
        return build_activity_index_from_id_tweet(
            source_path,
            uid_index,
            event_regex=query or None,
            max_step=max_steps,
        )
    return build_activity_index(
        source_path,
        event_regex=query or None,
        max_step=max_steps,
    )


def _resolve_seeds(
    cfg: dict,
    event: dict,
    human_path: str,
    human_kind: str,
    uid_index: List[str],
) -> List[str]:
    n = int(cfg.get("seed_count", 30))
    if event.get("seed_ids"):
        return list(event["seed_ids"])[:n]
    seed_path = event.get("seed_ids_path") or cfg.get("seed_ids_path")
    if seed_path and os.path.isfile(resolve_repo_path(str(seed_path))):
        with open(resolve_repo_path(str(seed_path)), encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [str(x) for x in data[:n]]
    query = str(event.get("query", "") or "")
    if human_kind == "id_tweet":
        discovered = discover_event_seeds_from_id_tweet(
            human_path, uid_index, query, n, max_step=int(cfg.get("max_steps", 96))
        )
    else:
        discovered = discover_event_seeds(human_path, query, n)
    if len(discovered) >= max(5, n // 2):
        return discovered[:n]
    label_csv = resolve_repo_path(str(cfg.get("label_csv", "")))
    if os.path.isfile(label_csv):
        fallback = load_bot_seeds(label_csv, n)
        logging.warning(
            "Event %s: only %d event seeds, fallback to %d bots from label.csv",
            event.get("name"),
            len(discovered),
            len(fallback),
        )
        return fallback
    return discovered[:n]


def run_ic_batch(cfg: dict, out_dir: str) -> Dict[str, Any]:
    community = int(cfg.get("community", 4))
    edge_csv = resolve_repo_path(str(cfg["edge_csv"]))
    label_csv = resolve_repo_path(str(cfg["label_csv"]))
    max_steps = int(cfg.get("max_steps", 96))
    propagation_prob = float(cfg.get("propagation_prob", 1.0))
    n_runs = int(cfg.get("n_runs", 10))
    base_seed = int(cfg.get("base_seed", 42))

    human_path, human_kind = _human_source(cfg)
    uid_index = load_uid_index_from_label_csv(label_csv)

    graph = Graph.from_edge_csv(
        edge_csv,
        relation_keep=cfg.get("relation_keep", ["following", "followers"]),
    )
    logging.info("Graph loaded: %d nodes with followers", len(graph.followers))
    logging.info("Human activity source (%s): %s", human_kind, human_path)

    methods_cfg = cfg.get("methods", [])
    sim_methods = [m for m in methods_cfg if str(m.get("role", "sim")) != "reference"]

    meta_events: List[Dict[str, Any]] = []
    runs_root = os.path.join(out_dir, "ic_runs")
    os.makedirs(runs_root, exist_ok=True)
    for ev in cfg.get("events", []):
        event_name = str(ev["name"])
        query = str(ev.get("query", "") or "")
        ev_max_steps = int(ev.get("max_steps", max_steps))
        ev_propagation_prob = float(ev.get("propagation_prob", propagation_prob))
        ev_seed_count = int(ev.get("seed_count", cfg.get("seed_count", 30)))
        ev_cfg = {**cfg, "seed_count": ev_seed_count}
        activity_cache: Dict[str, Dict[int, set]] = {}

        def _get_activity(method: dict, q: str = query) -> Dict[int, set]:
            key = _activity_source_key(method)
            if key not in activity_cache:
                kind = "id_tweet" if method.get("id_tweet") else "jsonl"
                activity_cache[key] = _build_activity(
                    key, kind, uid_index, query=q, max_steps=ev_max_steps
                )
            return activity_cache[key]

        seeds = _resolve_seeds(ev_cfg, ev, human_path, human_kind, uid_index)
        if not seeds:
            logging.error("SKIP event %s: no seeds", event_name)
            continue

        seed_path = os.path.join(runs_root, event_name, "seeds.json")
        os.makedirs(os.path.dirname(seed_path), exist_ok=True)
        with open(seed_path, "w", encoding="utf-8") as f:
            json.dump(seeds, f, indent=2)

        human_activity = _build_activity(
            human_path, human_kind, uid_index, query=query, max_steps=ev_max_steps
        )
        real_df = simulate_real_reference(graph, seeds, human_activity, max_steps=ev_max_steps)
        real_dir = os.path.join(runs_root, event_name, "real")
        os.makedirs(real_dir, exist_ok=True)
        real_csv = os.path.join(real_dir, "participants.csv")
        real_df.to_csv(real_csv, index=False)

        event_meta: Dict[str, Any] = {
            "event": event_name,
            "query": query,
            "max_steps": ev_max_steps,
            "propagation_prob": ev_propagation_prob,
            "n_seeds": len(seeds),
            "seeds_path": seed_path,
            "real_csv": real_csv,
            "methods": {},
        }

        for method in sim_methods:
            mname = str(method["name"])
            try:
                src_key = _activity_source_key(method)
            except KeyError as exc:
                logging.warning("SKIP %s: %s", mname, exc)
                continue
            if not os.path.isfile(src_key):
                logging.warning("MISSING activity source for %s: %s", mname, src_key)
                continue

            activity = _get_activity(method, query)
            method_runs: List[str] = []
            src_field = "id_tweet" if method.get("id_tweet") else "jsonl"

            method_prop = float(
                method.get(
                    "propagation_prob",
                    ev.get(f"propagation_prob_{mname}", ev_propagation_prob),
                )
            )

            for run_id in range(n_runs):
                rng = random.Random(base_seed + run_id)
                sim_df = simulate_ic_cascade(
                    graph,
                    seeds,
                    activity,
                    max_steps=ev_max_steps,
                    propagation_prob=method_prop,
                    rng=rng,
                )
                run_dir = os.path.join(runs_root, event_name, mname, f"run_{run_id:02d}")
                os.makedirs(run_dir, exist_ok=True)
                run_csv = os.path.join(run_dir, "participants.csv")
                sim_df.to_csv(run_csv, index=False)
                method_runs.append(run_csv)

            event_meta["methods"][mname] = {
                src_field: src_key,
                "propagation_prob": method_prop,
                "n_runs": n_runs,
                "run_csvs": method_runs,
            }
            logging.info("Event %s / %s: %d runs saved (%s)", event_name, mname, len(method_runs), src_key)

        meta_events.append(event_meta)

    manifest = {
        "community": community,
        "edge_csv": edge_csv,
        "label_csv": label_csv,
        "human_source": {human_kind: human_path},
        "max_steps": max_steps,
        "propagation_prob": propagation_prob,
        "n_runs": n_runs,
        "base_seed": base_seed,
        "propagation_model": "follower_post_ic_cascade",
        "events": meta_events,
    }
    manifest_path = os.path.join(out_dir, "ic_simulation_manifest.json")
    write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="IC propagation simulation (comm_4)")
    ap.add_argument("--config", default="evaluation/configs/propagation_ic_comm4.yaml")
    ap.add_argument("--output-dir", default="")
    args = ap.parse_args()

    raw = load_yaml(resolve_repo_path(args.config))
    cfg = raw.get("ic_simulation", raw)
    out_dir = resolve_repo_path(args.output_dir) if args.output_dir else make_run_dir("propagation_ic")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    seed = int(cfg.get("base_seed", 42))
    set_global_seed(seed)
    save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config, seed=seed)

    manifest = run_ic_batch(cfg, out_dir)
    logging.info("IC simulation done -> %s (%d events)", out_dir, len(manifest["events"]))
    print(json.dumps({"output_dir": out_dir, "n_events": len(manifest["events"])}, indent=2))


if __name__ == "__main__":
    main()
