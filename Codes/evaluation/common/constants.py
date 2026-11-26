"""指标与检测器角色常量（对齐 意见.md §3.2、§6.1）。"""

from __future__ import annotations

# TwiBot-22 社区约定：human=0, bot=1
HUMAN_LABEL = 0
BOT_LABEL = 1

DETECTOR_IN_LOOP = "in_loop"
DETECTOR_HELD_OUT = "held_out"

DETECTOR_TYPES = ("botrgcn", "bic", "lmbot", "satar")

DETECTOR_DISPLAY = {
    "botrgcn": "BotRGCN",
    "rgcn": "BotRGCN",
    "bic": "BIC",
    "lmbot": "LMBot",
    "satar": "SATAR",
}

# 文本 marker 模式（§3.1）：human / 生成文本使用同一套规则
MENTION_PATTERNS = (
    r"@\w+",
    r"<user>",
    r"\[USER\]",
    r"\bUSER\b",
    r"\bUSERNAME\b",
)

# 修正版 mention：仅 Twitter @ 与显式占位符，不含英文单词 user/username（避免假阳性）
MENTION_PATTERNS_CORRECTED = (
    r"@\w+",
    r"<user>",
    r"\[USER\]",
)
URL_PATTERNS = (
    r"https?://\S+",
    r"\bwww\.\S+",
    r"\bt\.co/\S+",
    r"<url>",
    r"\[URL\]",
    r"\bHTTPURL\b",
)
HASHTAG_PATTERN = r"#\w+"
