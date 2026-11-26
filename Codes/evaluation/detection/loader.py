"""检测器加载与图数据推理（基于 train.py 产物）。"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from evaluation.common.constants import BOT_LABEL, DETECTOR_DISPLAY
from evaluation.common.detection_metrics import bot_only_metrics, mixed_population_metrics
from evaluation.common.paths import REPO_ROOT, resolve_repo_path, train_detector_dir

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from utils.hf_env import apply_hf_hub_endpoint

apply_hf_hub_endpoint()
os.environ.setdefault("WANDB_DISABLED", "true")

from models.discriminator import build_detector, detector_ckpt_candidates, detector_type_from_config  # noqa: E402
from utils.dataset import Twibot22  # noqa: E402


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    path = resolve_repo_path(config_path or "config.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_detector_type(config: Dict[str, Any], detector_type: str) -> Dict[str, Any]:
    cfg = copy.deepcopy(config)
    d = detector_type.strip().lower()
    if d in ("rgcn", "botrgcn"):
        d = "botrgcn"
    cfg.setdefault("discriminator", {})
    cfg["discriminator"]["type"] = d
    return cfg


def detector_checkpoint_path(
    community: int,
    detector_epoch: int,
    detector_type: str,
    detector_folder: Optional[str] = None,
) -> Optional[str]:
    folder = detector_folder or train_detector_dir()
    det_key = detector_type.strip().lower()
    if det_key in ("rgcn", "botrgcn"):
        det_key = "botrgcn"
    for bn in detector_ckpt_candidates(community, detector_epoch, det_key):
        p = os.path.join(folder, bn)
        if os.path.isfile(p):
            return p
    return None


def load_detector(
    config: Dict[str, Any],
    community: int,
    detector_epoch: int,
    device: str,
    detector_folder: Optional[str] = None,
) -> torch.nn.Module:
    det_type = detector_type_from_config(config)
    model = build_detector(config, device=device)
    ckpt = detector_checkpoint_path(community, detector_epoch, det_type, detector_folder)
    if not ckpt:
        raise FileNotFoundError(
            f"未找到检测器权重 community={community} epoch={detector_epoch} type={det_type}"
        )
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return model


def load_graph_batch(
    processed_data_dir: str,
    device: str,
    tweets_path: str = "tweets_tensor.pt",
) -> Tuple[List[Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    dataset = Twibot22(root=processed_data_dir, device=device, process=False, save=False)
    des, tweets, num_prop, cat_prop, edge_index, edge_type, labels, train_idx, val_idx, test_idx = (
        dataset.dataloader(tweets_path=tweets_path)
    )
    inputs = [des, tweets, num_prop, cat_prop, edge_index, edge_type, labels, train_idx, val_idx, test_idx]
    return inputs, labels, test_idx


def predict(
    model: torch.nn.Module,
    inputs: Sequence[Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    des, tweets, num_prop, cat_prop, edge_index, edge_type = inputs[:6]
    model.eval()
    with torch.no_grad():
        logits = model(des, tweets, num_prop, cat_prop, edge_index, edge_type)
        probs = torch.softmax(logits, dim=1)[:, BOT_LABEL].cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
    labels = inputs[6].cpu().numpy()
    return preds, probs, labels


def evaluate_on_indices(
    model: torch.nn.Module,
    inputs: Sequence[Any],
    eval_idx: torch.Tensor,
    *,
    mode: str,
) -> Dict[str, Any]:
    preds, probs, labels = predict(model, inputs)
    idx = eval_idx.cpu().numpy()
    yt = labels[idx]
    yp = preds[idx]
    ys = probs[idx]
    if mode == "bot_only":
        bot_mask = yt == BOT_LABEL
        return bot_only_metrics(yt[bot_mask], yp[bot_mask], ys[bot_mask])
    if mode == "mixed_population":
        return mixed_population_metrics(yt, yp, ys)
    raise ValueError(f"unknown mode: {mode}")


def scan_dpo_epochs(dpo_tweets_dir: str) -> List[int]:
    epochs = set()
    if not os.path.isdir(dpo_tweets_dir):
        return []
    for fn in os.listdir(dpo_tweets_dir):
        m = re.search(r"tweets_tensor_dpo_(\d+)\.pt", fn)
        if m:
            epochs.add(int(m.group(1)))
    return sorted(epochs)


def tweets_tensor_dpo_path(dpo_tweets_dir: str, epoch: int) -> str:
    return os.path.join(dpo_tweets_dir, f"tweets_tensor_dpo_{epoch}.pt")


def display_detector_name(detector_type: str) -> str:
    return DETECTOR_DISPLAY.get(detector_type.strip().lower(), detector_type)
