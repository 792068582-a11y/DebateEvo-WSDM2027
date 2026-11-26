#!/usr/bin/env python3
"""主链路评测：环内 bot-only，以及 BotRGCN / BIC / LMBot / SATAR 对比检测。"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent


def _run(script: str, extra: list[str]) -> int:
    cmd = [sys.executable, str(EVAL_DIR / script)] + extra
    print("[evaluate_all]", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(REPO_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description="DebateEvo evaluation")
    sub = ap.add_subparsers(dest="task", required=True)

    p_bot = sub.add_parser("bot-only", help="环内检测器的 bot-only 指标")
    p_bot.add_argument("--config", default="evaluation/configs/detection_comm4.yaml")
    p_bot.add_argument("--community", type=int, default=4)
    p_bot.add_argument("--detector-epoch", type=int, default=4)
    p_bot.add_argument("--dpo-epoch", type=int, default=4)
    p_bot.add_argument("--method", default="debateevo")
    p_bot.add_argument("--output-dir", default="")

    p_cd = sub.add_parser("cross-detector", help="BotRGCN、BIC、LMBot、SATAR")
    p_cd.add_argument("--config", default="evaluation/configs/cross_detector_comm4.yaml")
    p_cd.add_argument("--output-dir", default="")

    args = ap.parse_args()

    if args.task == "bot-only":
        extra = [
            "--community", str(args.community),
            "--detector-epoch", str(args.detector_epoch),
            "--dpo-epoch", str(args.dpo_epoch),
            "--method", args.method,
        ]
        if args.config:
            extra += ["--config", args.config]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("detection/run_bot_only.py", extra))

    extra = ["--config", args.config]
    if args.output_dir:
        extra += ["--output-dir", args.output_dir]
    sys.exit(_run("detection/run_cross_detector.py", extra))


if __name__ == "__main__":
    main()
