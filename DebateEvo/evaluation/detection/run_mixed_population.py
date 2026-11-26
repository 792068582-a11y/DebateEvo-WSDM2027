#!/usr/bin/env python3
"""
Mixed-population 检测评价（§3.3）。

测试集：test_idx 上全部节点（真实 human + 指定方法生成的 bot 推文嵌入）。
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.constants import DETECTOR_HELD_OUT, DETECTOR_IN_LOOP  # noqa: E402
from evaluation.common.io import load_yaml, save_run_metadata, set_global_seed, setup_logging, write_json  # noqa: E402
from evaluation.common.paths import is_archive_path, make_run_dir, resolve_input_dir, resolve_repo_path, train_detector_dir, train_processed_data_dir  # noqa: E402
from evaluation.detection.loader import (  # noqa: E402
    apply_detector_type,
    display_detector_name,
    evaluate_on_indices,
    load_config,
    load_detector,
    load_graph_batch,
    tweets_tensor_dpo_path,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Mixed-population detection evaluation")
    ap.add_argument("--config", default="")
    ap.add_argument("--community", type=int, default=4)
    ap.add_argument("--detector-epoch", type=int, default=4)
    ap.add_argument("--dpo-epoch", type=int, default=4)
    ap.add_argument("--detector-type", default="")
    ap.add_argument("--detector-role", choices=(DETECTOR_IN_LOOP, DETECTOR_HELD_OUT), default=DETECTOR_HELD_OUT)
    ap.add_argument("--method", default="debateevo")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="")
    args = ap.parse_args()

    cfg: dict = {}
    if args.config and os.path.isfile(args.config):
        raw = load_yaml(args.config)
        cfg = raw.get("mixed_population", raw)

    community = int(cfg.get("community", args.community))
    detector_epoch = int(cfg.get("detector_epoch", args.detector_epoch))
    dpo_epoch = int(cfg.get("dpo_epoch", args.dpo_epoch))
    method = str(cfg.get("method", args.method))
    seed = int(cfg.get("seed", args.seed))
    device = str(cfg.get("device", args.device))
    detector_role = str(cfg.get("detector_role", args.detector_role))

    allow_arch = bool(cfg.get("allow_archive", False))
    if cfg.get("processed_data_dir"):
        processed = resolve_repo_path(str(cfg["processed_data_dir"]))
        if is_archive_path(processed) and not allow_arch:
            os.environ["EVAL_ALLOW_ARCHIVE"] = "1"
    else:
        processed = resolve_input_dir(
            "EVAL_PROCESSED_DATA_DIR",
            train_processed_data_dir(community),
            "processed_data",
            allow_archive=allow_arch,
        )
    if cfg.get("dpo_tweets_dir"):
        dpo_dir = resolve_repo_path(str(cfg["dpo_tweets_dir"]))
    else:
        dpo_dir = resolve_input_dir(
            "EVAL_DPO_TWEETS_DIR",
            processed,
            "dpo_tweets",
            allow_archive=allow_arch,
        )
    if cfg.get("detector_folder"):
        det_folder = resolve_repo_path(str(cfg["detector_folder"]))
    else:
        det_folder = resolve_input_dir(
            "EVAL_DETECTOR_FOLDER",
            train_detector_dir(),
            "detector_folder",
            allow_archive=allow_arch,
        )

    out_dir = args.output_dir or make_run_dir("mixed_population")
    if args.output_dir:
        out_dir = resolve_repo_path(out_dir)
        os.makedirs(out_dir, exist_ok=True)

    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    set_global_seed(seed)
    save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config, seed=seed)

    config = load_config(cfg.get("config_json", "config.json"))
    det_type = str(cfg.get("detector_type") or args.detector_type or config.get("discriminator", {}).get("type", "botrgcn"))
    config = apply_detector_type(config, det_type)

    dpo_path = tweets_tensor_dpo_path(dpo_dir, dpo_epoch)
    if not os.path.isfile(dpo_path):
        raise FileNotFoundError(f"缺少 DPO tweets tensor: {dpo_path}")

    inputs, _, test_idx = load_graph_batch(processed, device, tweets_path="tweets_tensor.pt")
    import torch

    dpo_tweets = torch.load(dpo_path, map_location=device, weights_only=True)
    inputs = inputs.copy()
    inputs[1] = dpo_tweets

    model = load_detector(config, community, detector_epoch, device, det_folder)
    metrics = evaluate_on_indices(model, inputs, test_idx, mode="mixed_population")
    row = {
        "community": community,
        "method": method,
        "detector_type": det_type,
        "detector_display": display_detector_name(det_type),
        "detector_role": detector_role,
        "detector_epoch": detector_epoch,
        "dpo_epoch": dpo_epoch,
        "seed": seed,
        **metrics,
    }
    df = pd.DataFrame([row])
    csv_path = os.path.join(out_dir, "mixed_population_metrics.csv")
    df.to_csv(csv_path, index=False)
    write_json(os.path.join(out_dir, "mixed_population_metrics.json"), row)
    logging.info("Mixed-population macro_f1=%.4f -> %s", row.get("macro_f1", float("nan")), csv_path)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
