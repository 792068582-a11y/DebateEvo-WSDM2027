"""路径解析：train 产物、评估输出、可选归档只读输入。"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from typing import Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def train_processed_data_dir(community: int) -> str:
    return os.path.join(REPO_ROOT, "data", "processed_data", f"community_{community}")


def train_detector_dir() -> str:
    return os.path.join(REPO_ROOT, "models", "Detector")


def train_raw_data_dir(community: int) -> str:
    return os.path.join(REPO_ROOT, "data", "raw_data", f"community_{community}")


def experiments_root() -> str:
    return os.path.join(REPO_ROOT, "experiments")


def eval_output_root() -> str:
    return os.path.join(experiments_root(), "metrics")


def eval_reports_root() -> str:
    return os.path.join(experiments_root(), "reports")


def eval_tables_root() -> str:
    return os.path.join(experiments_root(), "tables")


def eval_figures_root() -> str:
    return os.path.join(experiments_root(), "figures")


def make_run_dir(module: str, run_id: Optional[str] = None) -> str:
    stamp = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(eval_output_root(), module, stamp)
    os.makedirs(path, exist_ok=True)
    return path


def resolve_repo_path(path: str) -> str:
    if not path:
        return path
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def is_archive_path(path: str) -> bool:
    norm = os.path.normpath(os.path.abspath(path)).replace("\\", "/")
    return "/comm_" in norm and ("/SALFEvo-" in norm or "/SAlFEvo-" in norm or "/EvoBot-" in norm)


def resolve_input_dir(
    env_key: str,
    train_default: str,
    label: str,
    *,
    allow_archive: bool = False,
) -> str:
    override = os.environ.get(env_key, "").strip()
    path = os.path.abspath(override if override else train_default)
    allow = allow_archive or os.environ.get("EVAL_ALLOW_ARCHIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if is_archive_path(path) and not allow:
        raise SystemExit(
            f"[evaluation] {label} 指向归档目录: {path}\n"
            f"  默认应使用 train 产物: {train_default}\n"
            f"  若仅做只读评价，请设置 EVAL_ALLOW_ARCHIVE=1"
        )
    return path
