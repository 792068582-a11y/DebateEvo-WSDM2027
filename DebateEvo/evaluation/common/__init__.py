"""DebateEvo 统一评估公共模块。"""

from evaluation.common.constants import (
    BOT_LABEL,
    DETECTOR_HELD_OUT,
    DETECTOR_IN_LOOP,
    HUMAN_LABEL,
)
from evaluation.common.paths import REPO_ROOT

__all__ = [
    "REPO_ROOT",
    "BOT_LABEL",
    "HUMAN_LABEL",
    "DETECTOR_IN_LOOP",
    "DETECTOR_HELD_OUT",
]
