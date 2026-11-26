#!/usr/bin/env python3
"""从 metrics CSV 生成基础 figures（cross-epoch heatmap 等）。"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _heatmap(df: pd.DataFrame, value_col: str, title: str, out: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skip figures")
        return
    pivot = df.pivot_table(index="detector_epoch", columns="dpo_epoch", values=value_col, aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("DPO epoch")
    ax.set_ylabel("Detector epoch")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("Wrote", out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate paper figures")
    ap.add_argument("--results-dir", default="experiments/metrics")
    ap.add_argument("--output-dir", default="experiments/figures")
    args = ap.parse_args()

    metrics = REPO_ROOT / args.results_dir
    out = REPO_ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    for csv_name, col, title in (
        ("cross_epoch_bot_only.csv", "bot_evasion_rate", "Bot Evasion Rate (bot-only)"),
        ("cross_epoch_mixed_population.csv", "macro_f1", "Macro-F1 (mixed-population)"),
    ):
        matches = sorted(metrics.glob(f"**/{csv_name}"))
        if not matches:
            continue
        df = pd.read_csv(matches[-1])
        _heatmap(df, col, title, out / csv_name.replace(".csv", ".pdf"))

    cd = sorted(metrics.glob("**/cross_detector_results.csv"))
    if cd:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            plt = None
        df = pd.read_csv(cd[-1])
        bot = df[df["evaluation_mode"] == "bot_only"]
        if not bot.empty and plt is not None:
            pivot = bot.pivot_table(index="detector_display", columns="method", values="bot_evasion_rate")
            fig, ax = plt.subplots(figsize=(5, 4))
            pivot.plot(kind="bar", ax=ax, rot=0)
            ax.set_ylabel("Bot Evasion Rate")
            ax.set_title("Cross-detector Bot Evasion (bot-only)")
            ax.legend(title="Method")
            fig.tight_layout()
            fig.savefig(out / "cross_detector_evasion.pdf", dpi=160)
            plt.close(fig)
            print("Wrote", out / "cross_detector_evasion.pdf")


if __name__ == "__main__":
    main()
