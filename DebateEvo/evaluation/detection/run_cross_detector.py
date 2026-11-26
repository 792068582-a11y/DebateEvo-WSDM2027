#!/usr/bin/env python3
"""
跨检测器泛化评价（§6.2）。

对每种生成方法，在 BotRGCN / BIC / LMBot / SATAR 上统一报告 bot-only 与 mixed-population。
in-loop 与 held-out 角色由配置指定，禁止混称 external。
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Dict, List

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

import torch  # noqa: E402

from evaluation.common.constants import DETECTOR_HELD_OUT, DETECTOR_IN_LOOP  # noqa: E402
from evaluation.common.io import load_yaml, save_run_metadata, set_global_seed, setup_logging, write_json  # noqa: E402
from evaluation.common.paths import make_run_dir, resolve_repo_path, train_detector_dir, train_processed_data_dir  # noqa: E402
from evaluation.detection.loader import (  # noqa: E402
    apply_detector_type,
    display_detector_name,
    evaluate_on_indices,
    load_config,
    load_detector,
    load_graph_batch,
    tweets_tensor_dpo_path,
)


def _run_one(
    *,
    community: int,
    method: str,
    detector_type: str,
    detector_role: str,
    detector_epoch: int,
    dpo_epoch: int,
    processed_dir: str,
    dpo_dir: str,
    detector_folder: str,
    device: str,
    seed: int,
    modes: List[str],
) -> List[Dict[str, Any]]:
    config = load_config("config.json")
    config = apply_detector_type(config, detector_type)
    dpo_path = tweets_tensor_dpo_path(dpo_dir, dpo_epoch)
    if not os.path.isfile(dpo_path):
        logging.warning("SKIP missing %s for method=%s", dpo_path, method)
        return []

    inputs, _, test_idx = load_graph_batch(processed_dir, device)
    inputs = inputs.copy()
    inputs[1] = torch.load(dpo_path, map_location=device, weights_only=True)
    model = load_detector(config, community, detector_epoch, device, detector_folder)

    rows = []
    for mode in modes:
        m = evaluate_on_indices(model, inputs, test_idx, mode=mode)
        rows.append(
            {
                "community": community,
                "method": method,
                "detector_type": detector_type,
                "detector_display": display_detector_name(detector_type),
                "detector_role": detector_role,
                "detector_epoch": detector_epoch,
                "dpo_epoch": dpo_epoch,
                "evaluation_mode": mode,
                "seed": seed,
                **m,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-detector generalization evaluation")
    ap.add_argument("--config", required=True, help="evaluation/configs/cross_detector_comm4.yaml")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    raw = load_yaml(resolve_repo_path(args.config))
    cfg = raw.get("cross_detector", raw)
    community = int(cfg["community"])
    seed = int(cfg.get("seed", 42))
    modes = list(cfg.get("modes", ["bot_only", "mixed_population"]))
    in_loop = str(cfg.get("in_loop_detector", "botrgcn")).lower()

    out_dir = resolve_repo_path(args.output_dir) if args.output_dir else make_run_dir("cross_detector")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    set_global_seed(seed)
    save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config)

    all_rows: List[Dict[str, Any]] = []
    for gen in cfg.get("generators", []):
        method = str(gen["name"])
        processed = resolve_repo_path(gen["processed_data_dir"])
        dpo_dir = resolve_repo_path(gen.get("dpo_tweets_dir", processed))
        dpo_epoch = int(gen.get("dpo_epoch", 4))
        for det in cfg.get("detectors", []):
            det_type = str(det["type"]).lower()
            role = DETECTOR_IN_LOOP if det_type == in_loop else DETECTOR_HELD_OUT
            det_folder = resolve_repo_path(det.get("detector_folder", train_detector_dir()))
            det_epoch = int(det.get("epoch", 4))
            rows = _run_one(
                community=community,
                method=method,
                detector_type=det_type,
                detector_role=role,
                detector_epoch=det_epoch,
                dpo_epoch=dpo_epoch,
                processed_dir=processed,
                dpo_dir=dpo_dir,
                detector_folder=det_folder,
                device=args.device,
                seed=seed,
                modes=modes,
            )
            all_rows.extend(rows)

    if not all_rows:
        logging.error("No cross-detector rows produced — check paths and checkpoints")
        sys.exit(1)

    df = pd.DataFrame(all_rows)
    csv_path = os.path.join(out_dir, "cross_detector_results.csv")
    df.to_csv(csv_path, index=False)
    write_json(os.path.join(out_dir, "cross_detector_results.json"), all_rows)
    logging.info("Cross-detector: %d rows -> %s", len(df), csv_path)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
