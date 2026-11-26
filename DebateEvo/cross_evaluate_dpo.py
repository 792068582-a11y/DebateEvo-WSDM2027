#!/usr/bin/env python3
"""兼容入口：全量测试集交叉检测 → evaluation/detection/run_cross_epoch.py"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
script = os.path.join(ROOT, "evaluation", "detection", "run_cross_epoch.py")
cfg = os.path.join(ROOT, "evaluation", "configs", "cross_epoch_comm4.yaml")
extra = ["--config", cfg]
if os.environ.get("CROSS_EVAL_OUTPUT_CSV", "").strip():
    extra += ["--output-csv", os.environ["CROSS_EVAL_OUTPUT_CSV"].strip()]
sys.exit(subprocess.call([sys.executable, script] + extra, cwd=ROOT, env=os.environ.copy()))
