#!/usr/bin/env python3
"""
统一评估入口（§十八）。

示例：
  python evaluation/evaluate_all.py audit
  python evaluation/evaluate_all.py text-style --config evaluation/configs/text_style_comm4.yaml
  python evaluation/evaluate_all.py bot-only --community 4 --dpo-epoch 4
  python evaluation/evaluate_all.py mixed --config evaluation/configs/detection_comm4.yaml
  python evaluation/evaluate_all.py cross-epoch --config evaluation/configs/cross_epoch_comm4.yaml
  python evaluation/evaluate_all.py cross-detector --config evaluation/configs/cross_detector_comm4.yaml
"""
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
    ap = argparse.ArgumentParser(description="DebateEvo unified evaluation entry")
    sub = ap.add_subparsers(dest="task", required=True)

    p_audit = sub.add_parser("audit", help="§二 项目审计")
    p_audit.add_argument("--output-dir", default="")

    p_text = sub.add_parser("text-style", help="§3.1 文本 marker / 风格")
    p_text.add_argument("--config", default="evaluation/configs/text_style_comm4.yaml")
    p_text.add_argument("--output-dir", default="")

    p_bot = sub.add_parser("bot-only", help="§3.2 bot-only 检测")
    p_bot.add_argument("--config", default="")
    p_bot.add_argument("--community", type=int, default=4)
    p_bot.add_argument("--detector-epoch", type=int, default=4)
    p_bot.add_argument("--dpo-epoch", type=int, default=4)
    p_bot.add_argument("--method", default="debateevo")
    p_bot.add_argument("--output-dir", default="")

    p_mix = sub.add_parser("mixed", help="§3.3 mixed-population")
    p_mix.add_argument("--config", default="evaluation/configs/detection_comm4.yaml")
    p_mix.add_argument("--output-dir", default="")

    p_ce = sub.add_parser("cross-epoch", help="§七 cross-epoch 矩阵")
    p_ce.add_argument("--config", default="evaluation/configs/cross_epoch_comm4.yaml")
    p_ce.add_argument("--output-csv", default="")
    p_ce.add_argument("--output-dir", default="")

    p_cd = sub.add_parser("cross-detector", help="§6.2 跨检测器")
    p_cd.add_argument("--config", default="evaluation/configs/cross_detector_comm4.yaml")
    p_cd.add_argument("--output-dir", default="")

    p_sym = sub.add_parser("symbolic", help="§8.2 symbolic pipeline 统计")
    p_sym.add_argument("--config", default="evaluation/configs/symbolic_comm4.yaml")
    p_sym.add_argument("--output-dir", default="")

    p_eff = sub.add_parser("efficiency", help="§9 训练效率审计")
    p_eff.add_argument("--config", default="evaluation/configs/efficiency_comm4.yaml")
    p_eff.add_argument("--output-dir", default="")

    p_haudit = sub.add_parser("human-audit", help="§3.1 human Mention/URL 审计")
    p_haudit.add_argument("--output-dir", default="")

    p_prop = sub.add_parser("propagation", help="§12 传播定量")
    p_prop.add_argument("--config", default="evaluation/configs/propagation_comm4.yaml")
    p_prop.add_argument("--output-dir", default="")

    p_ic = sub.add_parser("ic-simulation", help="§12 IC 传播仿真（新实现）")
    p_ic.add_argument("--config", default="evaluation/configs/propagation_ic_comm4.yaml")
    p_ic.add_argument("--output-dir", default="")

    p_icall = sub.add_parser("propagation-ic", help="IC 仿真 + 传播定量评估")
    p_icall.add_argument("--config", default="evaluation/configs/propagation_ic_comm4.yaml")
    p_icall.add_argument("--output-dir", default="")

    p_sent = sub.add_parser("sentiment", help="§11.1 Group Sentiment")
    p_sent.add_argument("--config", default="evaluation/configs/sentiment_comm4.yaml")
    p_sent.add_argument("--output-dir", default="")

    p_sig = sub.add_parser("significance", help="§14 统计显著性")
    p_sig.add_argument("--config", default="evaluation/configs/significance_comm4.yaml")
    p_sig.add_argument("--output-dir", default="")

    p_tables = sub.add_parser("tables", help="汇总论文表格")
    p_tables.add_argument("--results-dir", default="experiments/metrics")

    p_figs = sub.add_parser("figures", help="汇总论文图")
    p_figs.add_argument("--results-dir", default="experiments/metrics")

    p_all = sub.add_parser("phase-a", help="阶段 A：审计 + 文本统计（不重训）")
    p_all.add_argument("--community", type=int, default=4)

    p_p1 = sub.add_parser("phase-one", help="类别一+二：不重训评估与脚本实验")
    p_p1.add_argument("--skip-gpu", action="store_true", help="跳过 cross-epoch 等 GPU 任务")

    args = ap.parse_args()

    if args.task == "audit":
        extra = []
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("audit/run_project_audit.py", extra))

    if args.task == "text-style":
        extra = ["--config", args.config]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("text_style/run_text_style.py", extra))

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

    if args.task == "mixed":
        extra = ["--config", args.config]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("detection/run_mixed_population.py", extra))

    if args.task == "cross-epoch":
        extra = ["--config", args.config]
        if args.output_csv:
            extra += ["--output-csv", args.output_csv]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("detection/run_cross_epoch.py", extra))

    if args.task == "cross-detector":
        extra = ["--config", args.config]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("detection/run_cross_detector.py", extra))

    if args.task == "symbolic":
        extra = ["--config", args.config]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("symbolic/run_symbolic_stats.py", extra))

    if args.task == "efficiency":
        extra = ["--config", args.config]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("efficiency/run_efficiency_audit.py", extra))

    if args.task == "human-audit":
        extra = []
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("audit/run_human_text_audit.py", extra))

    if args.task == "propagation":
        extra = ["--config", args.config]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("propagation/run_propagation.py", extra))

    if args.task == "ic-simulation":
        extra = ["--config", args.config]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("propagation/run_ic_simulation.py", extra))

    if args.task == "propagation-ic":
        extra_ic = ["--config", args.config]
        if args.output_dir:
            extra_ic += ["--output-dir", args.output_dir]
        rc = _run("propagation/run_ic_simulation.py", extra_ic)
        if rc != 0:
            sys.exit(rc)
        extra_prop = ["--config", args.config]
        sys.exit(_run("propagation/run_propagation.py", extra_prop))

    if args.task == "sentiment":
        extra = ["--config", args.config]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("sentiment/run_sentiment.py", extra))

    if args.task == "significance":
        extra = ["--config", args.config]
        if args.output_dir:
            extra += ["--output-dir", args.output_dir]
        sys.exit(_run("stats/run_significance.py", extra))

    if args.task == "tables":
        sys.exit(_run("generate_paper_tables.py", ["--results-dir", args.results_dir]))

    if args.task == "figures":
        sys.exit(_run("generate_paper_figures.py", ["--results-dir", args.results_dir]))

    if args.task == "phase-a":
        rc = _run("audit/run_project_audit.py", [])
        rc |= _run("text_style/run_text_style.py", ["--config", "evaluation/configs/text_style_comm4.yaml"])
        sys.exit(rc)

    if args.task == "phase-one":
        steps = [
            ("audit/run_project_audit.py", []),
            ("audit/run_human_text_audit.py", []),
            ("text_style/run_text_style.py", ["--config", "evaluation/configs/text_style_comm4.yaml"]),
            ("symbolic/run_symbolic_stats.py", ["--config", "evaluation/configs/symbolic_comm4.yaml"]),
            ("efficiency/run_efficiency_audit.py", ["--config", "evaluation/configs/efficiency_comm4.yaml"]),
            ("propagation/run_propagation.py", ["--config", "evaluation/configs/propagation_comm4.yaml"]),
            ("sentiment/run_sentiment.py", ["--config", "evaluation/configs/sentiment_comm4.yaml"]),
            ("stats/run_significance.py", ["--config", "evaluation/configs/significance_comm4.yaml"]),
            ("generate_paper_tables.py", ["--results-dir", "experiments/metrics"]),
            ("generate_paper_figures.py", ["--results-dir", "experiments/metrics"]),
        ]
        if not args.skip_gpu:
            steps.insert(
                5,
                (
                    "detection/run_cross_epoch.py",
                    ["--config", "evaluation/configs/cross_epoch_comm4_evobot.yaml"],
                ),
            )
        rc = 0
        for script, extra in steps:
            rc |= _run(script, extra)
        sys.exit(rc)


if __name__ == "__main__":
    main()
