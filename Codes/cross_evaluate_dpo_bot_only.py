#!/usr/bin/env python3
"""兼容入口：bot-only 交叉检测 → evaluation/detection/run_cross_epoch.py（仅 bot_only 模式）"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
script = os.path.join(ROOT, "evaluation", "detection", "run_cross_epoch.py")

# 临时 config：仅 bot_only（对齐旧 cross_evaluate_dpo_bot_only.py）
comm = os.environ.get("TARGET_COMM", "4")
yaml_text = f"""
cross_epoch:
  community: {comm}
  seed: 42
  device: {os.environ.get("CROSS_EVAL_DEVICE", "cuda:0")}
  use_saved_detectors: true
  allow_archive: false
  modes: [bot_only]
  config_json: config.json
"""
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tf:
    tf.write(yaml_text)
    tmp_cfg = tf.name

extra = ["--config", tmp_cfg]
if os.environ.get("CROSS_EVAL_OUTPUT_CSV", "").strip():
    extra += ["--output-csv", os.environ["CROSS_EVAL_OUTPUT_CSV"].strip()]
try:
    sys.exit(subprocess.call([sys.executable, script] + extra, cwd=ROOT, env=os.environ.copy()))
finally:
    try:
        os.remove(tmp_cfg)
    except OSError:
        pass
