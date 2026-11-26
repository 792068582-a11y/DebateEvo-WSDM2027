#!/usr/bin/env python3
"""
Cross-epoch 交叉检测（§七）。

detector epoch i 评价 generator/DPO epoch j 的 bot 推文嵌入。
输出 bot-only 与 mixed-population 两套矩阵 CSV。
"""
from __future__ import annotations

import argparse
import copy
import logging
import os
import re
import sys
from typing import Any, Dict, List, Optional

import pandas as pd
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from utils.hf_env import apply_hf_hub_endpoint

apply_hf_hub_endpoint()
os.environ.setdefault("WANDB_DISABLED", "true")

from evaluation.common.io import load_yaml, save_run_metadata, set_global_seed, setup_logging, write_json  # noqa: E402
from evaluation.common.paths import make_run_dir, resolve_input_dir, resolve_repo_path, train_detector_dir, train_processed_data_dir  # noqa: E402
from evaluation.detection.loader import (  # noqa: E402
    apply_detector_type,
    evaluate_on_indices,
    load_config,
    load_detector,
    load_graph_batch,
    scan_dpo_epochs,
    tweets_tensor_dpo_path,
)
from models.discriminator import build_detector, detector_ckpt_candidates, detector_type_from_config, train_discrim  # noqa: E402


def _train_or_load_detector(
    *,
    community: int,
    epoch: int,
    config: dict,
    all_inputs: dict,
    device: str,
    detector_folder: str,
    use_saved: bool,
) -> torch.nn.Module:
    model = build_detector(config, device=device)
    det_type = detector_type_from_config(config)
    if use_saved and epoch >= 0:
        for bn in detector_ckpt_candidates(community, epoch, det_type):
            ckpt = os.path.join(detector_folder, bn)
            if os.path.isfile(ckpt):
                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
                logging.info("Loaded detector %s", ckpt)
                return model
        logging.warning("No saved detector for epoch %s, training on the fly", epoch)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=config["discriminator"]["lr"],
        weight_decay=config["discriminator"]["weight_decay"],
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    train_discrim(model=model, loss_func=loss_fn, optimizer=opt, epochs=config["discriminator"]["pretrain_epochs"], inputs=all_inputs)
    return model


def _build_all_inputs(inputs_base: list, dpo_dir: str, dpo_epochs: List[int], device: str) -> dict:
    out = {"original bot": copy.deepcopy(inputs_base)}
    for ep in dpo_epochs:
        p = tweets_tensor_dpo_path(dpo_dir, ep)
        if not os.path.isfile(p):
            continue
        tw = torch.load(p, map_location=device, weights_only=True)
        inp = copy.deepcopy(inputs_base)
        inp[1] = tw
        out[f"DPO{ep} bot"] = inp
    return out


def _detector_input_subset(all_inputs: dict, detector_epoch: int) -> dict:
    subset = {}
    for k, v in all_inputs.items():
        if "DPO" not in k:
            subset[k] = v
            continue
        m = re.search(r"DPO(\d+)", k)
        if m and int(m.group(1)) <= detector_epoch:
            subset[k] = v
    return subset


def run_cross_epoch(cfg: dict) -> pd.DataFrame:
    community = int(cfg["community"])
    device = str(cfg.get("device", os.environ.get("CROSS_EVAL_DEVICE", "cuda:0")))
    seed = int(cfg.get("seed", 42))
    use_saved = bool(
        cfg.get("use_saved_detectors", True)
        or os.environ.get("CROSS_EVAL_USE_SAVED_DETECTORS", "").strip().lower() in ("1", "true", "yes")
    )
    modes = cfg.get("modes", ["bot_only", "mixed_population"])
    allow_arch = bool(cfg.get("allow_archive", False))

    train_proc = train_processed_data_dir(community)
    if os.environ.get("CROSS_EVAL_PROCESSED_DATA_DIR", "").strip():
        train_proc = os.environ["CROSS_EVAL_PROCESSED_DATA_DIR"].strip().rstrip(os.sep) + os.sep
    if cfg.get("processed_data_dir"):
        processed = resolve_repo_path(str(cfg["processed_data_dir"]))
    else:
        processed = resolve_input_dir(
            "EVAL_PROCESSED_DATA_DIR",
            train_proc,
            "processed_data",
            allow_archive=allow_arch,
        )
    if os.environ.get("CROSS_EVAL_DPO_TWEETS_DIR", "").strip():
        dpo_dir = os.environ["CROSS_EVAL_DPO_TWEETS_DIR"].strip().rstrip(os.sep) + os.sep
    elif cfg.get("dpo_tweets_dir"):
        dpo_dir = resolve_repo_path(str(cfg["dpo_tweets_dir"]))
    else:
        dpo_dir = resolve_input_dir("EVAL_DPO_TWEETS_DIR", processed, "dpo_tweets", allow_archive=allow_arch)
    if os.environ.get("CROSS_EVAL_DETECTOR_FOLDER", "").strip():
        det_folder = os.environ["CROSS_EVAL_DETECTOR_FOLDER"].strip().rstrip(os.sep) + os.sep
    elif cfg.get("detector_folder"):
        det_folder = resolve_repo_path(str(cfg["detector_folder"]))
    else:
        det_folder = resolve_input_dir("EVAL_DETECTOR_FOLDER", train_detector_dir(), "detector_folder", allow_archive=allow_arch)

    config = load_config(cfg.get("config_json", "config.json"))
    if cfg.get("detector_type"):
        config = apply_detector_type(config, str(cfg["detector_type"]))

    inputs_base, _, test_idx = load_graph_batch(processed, device)
    dpo_epochs = scan_dpo_epochs(dpo_dir)
    if not dpo_epochs:
        raise FileNotFoundError(f"未找到 tweets_tensor_dpo_*.pt in {dpo_dir}")

    all_inputs = _build_all_inputs(inputs_base, dpo_dir, dpo_epochs, device)
    rows: List[Dict[str, Any]] = []

    for det_ep in dpo_epochs:
        det_inputs = _detector_input_subset(all_inputs, det_ep)
        model = _train_or_load_detector(
            community=community,
            epoch=det_ep,
            config=config,
            all_inputs=det_inputs,
            device=device,
            detector_folder=det_folder,
            use_saved=use_saved,
        )
        for dpo_ep in dpo_epochs:
            inp = all_inputs.get(f"DPO{dpo_ep} bot")
            if inp is None:
                continue
            for mode in modes:
                m = evaluate_on_indices(model, inp, test_idx, mode=mode)
                rows.append(
                    {
                        "community": community,
                        "detector_epoch": det_ep,
                        "dpo_epoch": dpo_ep,
                        "evaluation_mode": mode,
                        "detector_type": config.get("discriminator", {}).get("type"),
                        **m,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-epoch detection matrices")
    ap.add_argument("--config", default="")
    ap.add_argument("--community", type=int, default=4)
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--output-csv", default="", help="兼容旧 CROSS_EVAL_OUTPUT_CSV")
    args = ap.parse_args()

    cfg: dict = {"community": int(os.environ.get("TARGET_COMM", "4")), "use_saved_detectors": True}
    if args.config and os.path.isfile(args.config):
        raw = load_yaml(args.config)
        cfg.update(raw.get("cross_epoch", raw))
    cfg["community"] = int(os.environ.get("TARGET_COMM", cfg.get("community", 4)))

    out_dir = resolve_repo_path(args.output_dir) if args.output_dir else make_run_dir("cross_epoch")
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(REPO_ROOT)
    setup_logging(os.path.join(out_dir, "run.log"))
    set_global_seed(int(cfg.get("seed", 42)))
    save_run_metadata(out_dir, command=" ".join(sys.argv), config_path=args.config)

    df = run_cross_epoch(cfg)
    main_csv = args.output_csv or os.path.join(out_dir, f"cross_epoch_comm_{cfg['community']}.csv")
    df.to_csv(main_csv, index=False)

    for mode in df["evaluation_mode"].unique():
        sub = df[df["evaluation_mode"] == mode]
        sub.to_csv(os.path.join(out_dir, f"cross_epoch_{mode}.csv"), index=False)

    write_json(os.path.join(out_dir, "summary.json"), {"n_rows": len(df), "main_csv": main_csv})
    logging.info("Cross-epoch saved %d rows -> %s", len(df), main_csv)
    print(df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
