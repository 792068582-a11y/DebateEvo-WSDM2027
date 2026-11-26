#!/usr/bin/env python3
"""
项目与实验审计（§二）。

生成：
  experiments/reports/code_and_experiment_audit.md
  experiments/reports/missing_information.md
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from evaluation.common.io import load_json, write_json  # noqa: E402
from evaluation.common.paths import REPO_ROOT as ROOT, eval_reports_root, resolve_repo_path, train_processed_data_dir  # noqa: E402
from evaluation.detection.loader import scan_dpo_epochs  # noqa: E402


def _safe_get(d: dict, *keys, default="MISSING"):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _file_exists(path: str) -> str:
    return "OK" if os.path.isfile(path) else "MISSING"


def _grep_symbolic_locations() -> List[str]:
    hits = []
    for rel in ("train.py", "utils/symbolic_finetune.py", "utils/salf_debate.py", "utils/human_gate.py"):
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            hits.append(rel)
    return hits


def build_audit() -> Tuple[str, str, Dict[str, Any]]:
    config_path = os.path.join(ROOT, "config.json")
    missing: List[str] = []
    audit_lines: List[str] = [
        "# Code and Experiment Audit",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 1. Generator & Training Config (from config.json)",
        "",
    ]

    if not os.path.isfile(config_path):
        missing.append("config.json")
        cfg = {}
    else:
        cfg = load_json(config_path)

    fields = [
        ("Generator base model (llm)", _safe_get(cfg, "llm_model", "name"), "config.json llm_model / models/pretrained"),
        ("SFT merged checkpoint", "models/SFT/sft_merged_ckp_{comm}", "train.py / models/SFT"),
        ("Tokenizer", "same as base LLM", "models/pretrained"),
        ("DPO β", _safe_get(cfg, "DPO_trainer", "beta"), "config.json"),
        ("DPO batch size", _safe_get(cfg, "DPO_trainer", "per_device_train_batch_size"), "config.json"),
        ("LoRA r", _safe_get(cfg, "peft", "r"), "config.json"),
        ("LoRA alpha", _safe_get(cfg, "peft", "lora_alpha"), "config.json"),
        ("λ_sym", _safe_get(cfg, "pipeline", "dpo_lambda_symbolic"), "config.json pipeline"),
        ("Bottom-K (human_detector_rank_top)", _safe_get(cfg, "pipeline", "human_detector_rank_top"), "config.json pipeline"),
        ("Debate max calls", _safe_get(cfg, "pipeline", "human_debate_max_calls"), "config.json pipeline"),
        ("Debate / judge model", _safe_get(cfg, "salf_debate", "api_model"), "config.json salf_debate"),
        ("Internal detector F^k", _safe_get(cfg, "discriminator", "type"), "config.json discriminator"),
        ("Feature extractor", _safe_get(cfg, "feature_extractor", "model"), "config.json"),
    ]
    for name, val, src in fields:
        audit_lines.append(f"- **{name}**: `{val}` (source: {src})")
        if val == "MISSING":
            missing.append(name)

    audit_lines.extend(
        [
            "",
            "## 2. Module Implementation Locations",
            "",
            "- Debate Gate: `utils/human_gate.py`, `utils/salf_debate.py`",
            "- Symbolic Candidate Assistance: `utils/symbolic_finetune.py` (DPO preference), `config.json pipeline.dpo_symbolic_in_preference`",
            "- Post-DPO Symbolic SFT: `utils/symbolic_finetune.py`, `train.py` symbolic merge checkpoints",
            "",
            "## 3. Evaluation Scripts (new evaluation/)",
            "",
            "| Module | Script |",
            "|--------|--------|",
            "| Bot-only | `evaluation/detection/run_bot_only.py` |",
            "| Mixed-population | `evaluation/detection/run_mixed_population.py` |",
            "| Cross-epoch | `evaluation/detection/run_cross_epoch.py` |",
            "| Cross-detector | `evaluation/detection/run_cross_detector.py` |",
            "| Text style | `evaluation/text_style/run_text_style.py` |",
            "| Unified entry | `evaluation/evaluate_all.py` |",
            "",
            "## 4. Symbolic / debate code files present",
            "",
        ]
    )
    for p in _grep_symbolic_locations():
        audit_lines.append(f"- `{p}`")

    audit_lines.extend(["", "## 5. Checkpoint availability (community 4 example)", ""])
    comm = 4
    proc = train_processed_data_dir(comm)
    dpo_eps = scan_dpo_epochs(proc)
    audit_lines.append(f"- processed_data: {_file_exists(proc)} `{proc}`")
    audit_lines.append(f"- DPO tweet epochs at train path: {dpo_eps or 'MISSING'}")
    audit_lines.append(f"- DebateEvo archive dpo_4: {_file_exists(os.path.join(ROOT, 'comm_4/SALFEvo-BotRGCN/data/processed_data/community_4/id_tweet_dpo_4.json'))}")

    audit_lines.extend(
        [
            "",
            "## 6. Experiments requiring re-training vs re-evaluation only",
            "",
            "| Experiment | Re-train? | Notes |",
            "|------------|-----------|-------|",
            "| Cross-epoch / cross-detector on existing archives | No | Need detector .pt + tweets_tensor_dpo_*.pt |",
            "| Core ablation A0–A5 | Yes | Requires train.py mode switches — verify in train.py |",
            "| Text style recompute | No | id_tweet JSON only |",
            "| Mixed-population | No | tweets_tensor + detector weights |",
            "",
            "## 7. Paper artifacts",
            "",
            "- DebateEvo.pdf: **MISSING in repo** (add path if external)",
            "- DEBATEEvo.md: **MISSING in repo**",
            "- Old Table 2/3/4 scripts: **removed**; regenerate via `evaluation/generate_paper_tables.py`",
            "",
        ]
    )

    if not os.path.isfile(os.path.join(ROOT, "DebateEvo.pdf")):
        missing.append("DebateEvo.pdf")
    if not os.path.isfile(os.path.join(ROOT, "DEBATEEvo.md")):
        missing.append("DEBATEEvo.md")

    miss_lines = ["# Missing Information", "", f"Generated: {datetime.now().isoformat(timespec='seconds')}", ""]
    for item in sorted(set(missing)):
        miss_lines.append(f"- {item}")

    meta = {"missing_count": len(set(missing)), "dpo_epochs_comm4_train": dpo_eps}
    return "\n".join(audit_lines), "\n".join(miss_lines), meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Project audit report")
    ap.add_argument("--output-dir", default="")
    args = ap.parse_args()

    out = resolve_repo_path(args.output_dir) if args.output_dir else eval_reports_root()
    os.makedirs(out, exist_ok=True)

    audit_md, miss_md, meta = build_audit()
    audit_path = os.path.join(out, "code_and_experiment_audit.md")
    miss_path = os.path.join(out, "missing_information.md")
    with open(audit_path, "w", encoding="utf-8") as f:
        f.write(audit_md)
    with open(miss_path, "w", encoding="utf-8") as f:
        f.write(miss_md)
    write_json(os.path.join(out, "audit_meta.json"), meta)
    print(f"Wrote {audit_path}\nWrote {miss_path}")


if __name__ == "__main__":
    main()
