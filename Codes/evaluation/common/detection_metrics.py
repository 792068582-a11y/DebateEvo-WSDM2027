"""检测指标计算（§3.2 bot-only、§3.3 mixed-population）。"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from evaluation.common.constants import BOT_LABEL, HUMAN_LABEL


def bot_only_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    测试集仅含 bot（label=1）时的指标。

    - Bot Detection Rate：被判定为 bot 的比例（= bot recall，pos_label=1）
    - Bot Evasion Rate：被误判为 human 的比例
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.size == 0:
        return {
            "n_samples": 0,
            "bot_detection_rate": float("nan"),
            "bot_evasion_rate": float("nan"),
            "bot_precision": float("nan"),
            "bot_f1": float("nan"),
            "auroc": float("nan"),
            "auprc": float("nan"),
        }
    detection_rate = float((yp == BOT_LABEL).mean())
    evasion_rate = float(1.0 - detection_rate)
    out: Dict[str, Any] = {
        "n_samples": int(yt.size),
        "bot_detection_rate": detection_rate,
        "bot_evasion_rate": evasion_rate,
        "bot_precision": float(precision_score(yt, yp, pos_label=BOT_LABEL, zero_division=0)),
        "bot_recall": float(recall_score(yt, yp, pos_label=BOT_LABEL, zero_division=0)),
        "bot_f1": float(f1_score(yt, yp, pos_label=BOT_LABEL, zero_division=0)),
        "pos_label": BOT_LABEL,
        "test_set": "bot_only",
    }
    if y_score is not None:
        ys = np.asarray(y_score, dtype=float)
        if len(np.unique(yt)) > 1:
            out["auroc"] = float(roc_auc_score(yt, ys))
            out["auprc"] = float(average_precision_score(yt, ys, pos_label=BOT_LABEL))
        else:
            out["auroc"] = float("nan")
            out["auprc"] = float("nan")
    return out


def mixed_population_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """真实 human + 生成 bot 混合测试集（§3.3）。"""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.size == 0:
        return {"n_samples": 0, "test_set": "mixed_population"}

    cm = confusion_matrix(yt, yp, labels=[HUMAN_LABEL, BOT_LABEL])
    tn, fp, fn, tp = cm.ravel()
    bot_detected = tp
    bot_total = tp + fn
    bot_detection_rate = float(bot_detected / bot_total) if bot_total else float("nan")
    bot_evasion_rate = float(1.0 - bot_detection_rate) if bot_total else float("nan")

    out: Dict[str, Any] = {
        "n_samples": int(yt.size),
        "n_human": int((yt == HUMAN_LABEL).sum()),
        "n_bot": int((yt == BOT_LABEL).sum()),
        "test_set": "mixed_population",
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "human_precision": float(precision_score(yt, yp, pos_label=HUMAN_LABEL, zero_division=0)),
        "human_recall": float(recall_score(yt, yp, pos_label=HUMAN_LABEL, zero_division=0)),
        "human_f1": float(f1_score(yt, yp, pos_label=HUMAN_LABEL, zero_division=0)),
        "bot_precision": float(precision_score(yt, yp, pos_label=BOT_LABEL, zero_division=0)),
        "bot_recall": float(recall_score(yt, yp, pos_label=BOT_LABEL, zero_division=0)),
        "bot_f1": float(f1_score(yt, yp, pos_label=BOT_LABEL, zero_division=0)),
        "bot_detection_rate": bot_detection_rate,
        "bot_evasion_rate": bot_evasion_rate,
        "confusion_tn": int(tn),
        "confusion_fp": int(fp),
        "confusion_fn": int(fn),
        "confusion_tp": int(tp),
        "pos_label_bot": BOT_LABEL,
    }
    if y_score is not None:
        ys = np.asarray(y_score, dtype=float)
        out["auroc"] = float(roc_auc_score(yt, ys))
        out["auprc"] = float(average_precision_score(yt, ys))
    return out


def flatten_metrics(prefix: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {f"{prefix}_{k}" if prefix else k: v for k, v in metrics.items()}
