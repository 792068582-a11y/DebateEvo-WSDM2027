"""Trajectory comparison metrics (§12.3, §11.1)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def _align_series(real: np.ndarray, sim: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = min(len(real), len(sim))
    if n == 0:
        return np.array([]), np.array([])
    return real[:n].astype(float), sim[:n].astype(float)


def mae(real: np.ndarray, sim: np.ndarray) -> float:
    r, s = _align_series(real, sim)
    if len(r) == 0:
        return float("nan")
    return float(np.mean(np.abs(r - s)))


def rmse(real: np.ndarray, sim: np.ndarray) -> float:
    r, s = _align_series(real, sim)
    if len(r) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((r - s) ** 2)))


def normalized_rmse(real: np.ndarray, sim: np.ndarray) -> float:
    r, s = _align_series(real, sim)
    if len(r) == 0:
        return float("nan")
    denom = float(np.max(r) - np.min(r)) if len(r) > 1 else (float(np.max(r)) or 1.0)
    if denom <= 0:
        denom = 1.0
    return rmse(r, s) / denom


def stage_slice(arr: np.ndarray, stage: str) -> np.ndarray:
    n = len(arr)
    if n == 0:
        return arr
    if stage == "early":
        return arr[: max(1, int(np.ceil(0.3 * n)))]
    if stage == "middle":
        lo = int(np.floor(0.3 * n))
        hi = max(lo + 1, int(np.ceil(0.7 * n)))
        return arr[lo:hi]
    if stage == "late":
        lo = int(np.floor(0.7 * n))
        return arr[lo:] if lo < n else arr[-1:]
    raise ValueError(stage)


def final_size_error(real: np.ndarray, sim: np.ndarray) -> float:
    r, s = _align_series(real, sim)
    if len(r) == 0:
        return float("nan")
    return float(abs(r[-1] - s[-1]))


def peak_size_error(real: np.ndarray, sim: np.ndarray) -> float:
    r, s = _align_series(real, sim)
    if len(r) == 0:
        return float("nan")
    return float(abs(float(np.max(r)) - float(np.max(s))))


def peak_time_error(real: np.ndarray, sim: np.ndarray) -> float:
    r, s = _align_series(real, sim)
    if len(r) == 0:
        return float("nan")
    return float(abs(int(np.argmax(r)) - int(np.argmax(s))))


def auc_error(real: np.ndarray, sim: np.ndarray) -> float:
    r, s = _align_series(real, sim)
    if len(r) == 0:
        return float("nan")
    return float(abs(np.trapz(r) - np.trapz(s)))


def dtw_distance(real: np.ndarray, sim: np.ndarray) -> float:
    r, s = _align_series(real, sim)
    n, m = len(r), len(s)
    if n == 0 or m == 0:
        return float("nan")
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(r[i - 1] - s[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m])


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    n = min(len(p), len(q))
    if n == 0:
        return float("nan")
    p, q = p[:n], q[:n]
    p = p - p.min()
    q = q - q.min()
    ps = p.sum() + eps
    qs = q.sum() + eps
    p = p / ps
    q = q / qs
    m = 0.5 * (p + q)

    def _kl(a, b):
        a = np.clip(a, eps, None)
        b = np.clip(b, eps, None)
        return float(np.sum(a * np.log(a / b)))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def summarize_trajectory(real: np.ndarray, sim: np.ndarray) -> Dict[str, float]:
    r, s = _align_series(real, sim)
    out = {
        "mae": mae(r, s),
        "rmse": rmse(r, s),
        "normalized_rmse": normalized_rmse(r, s),
        "early_mae": mae(stage_slice(r, "early"), stage_slice(s, "early")),
        "middle_mae": mae(stage_slice(r, "middle"), stage_slice(s, "middle")),
        "late_mae": mae(stage_slice(r, "late"), stage_slice(s, "late")),
        "final_size_error": final_size_error(r, s),
        "peak_size_error": peak_size_error(r, s),
        "peak_time_error": peak_time_error(r, s),
        "auc_error": auc_error(r, s),
        "dtw_distance": dtw_distance(r, s),
        "jsd": jensen_shannon_divergence(r, s),
        "n_steps_overlap": int(len(r)),
    }
    return out
