#!/usr/bin/env python3
"""将 ablation_completed/ 与 experiments/metrics 合并写入 experiments/tables/（§十六扩展）。"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ABL = ROOT / "ablation_completed" / "cross_epoch"
OUT = ROOT / "experiments" / "tables"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="experiments/tables")
    args = ap.parse_args()
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    if not ABL.is_dir():
        print(f"[skip] missing {ABL}")
        return

    # 消融 ep4×ep4 摘要
    ep44 = ABL / "ablation_ep44_bot_only_summary.csv"
    if ep44.is_file():
        df = pd.read_csv(ep44)
        df.to_csv(out / "ablation_ep44_bot_only_summary.csv", index=False)
        print(f"ablation_ep44: {len(df)} rows")

    # 消融五组 cross-epoch 合并
    for name in ("cross_epoch_bot_only_combined.csv", "cross_epoch_mixed_combined.csv"):
        src = ABL / name
        if src.is_file():
            df = pd.read_csv(src)
            dst = out / f"ablation_{name}"
            df.to_csv(dst, index=False)
            print(f"{dst.name}: {len(df)} rows")

    # 单方法 CSV → 长表
    bot_rows, mix_rows = [], []
    for csv in sorted(ABL.glob("A*_*.csv")):
        df = pd.read_csv(csv)
        if "bot_only" in csv.name:
            bot_rows.append(df)
        elif "mixed" in csv.name:
            mix_rows.append(df)
    if bot_rows:
        pd.concat(bot_rows, ignore_index=True).to_csv(out / "ablation_per_method_bot_only.csv", index=False)
    if mix_rows:
        pd.concat(mix_rows, ignore_index=True).to_csv(out / "ablation_per_method_mixed.csv", index=False)

    # 与既有 cross_epoch 主线表合并（若存在）
    main_bot = out / "cross_epoch_bot_only_combined.csv"
    abl_bot = out / "ablation_cross_epoch_bot_only_combined.csv"
    if (ABL / "cross_epoch_bot_only_combined.csv").is_file():
        abl_df = pd.read_csv(ABL / "cross_epoch_bot_only_combined.csv")
        abl_df.to_csv(abl_bot, index=False)
        if main_bot.is_file():
            merged = pd.concat([pd.read_csv(main_bot), abl_df], ignore_index=True)
            merged.to_csv(out / "cross_epoch_bot_only_with_ablation.csv", index=False)
            print(f"cross_epoch_bot_only_with_ablation: {len(merged)} rows")


if __name__ == "__main__":
    main()
