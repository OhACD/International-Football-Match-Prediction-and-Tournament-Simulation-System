"""Phase 6 evaluation visualization pipeline.

Generates core evaluation plots from Milestone 5.5 artifacts and stores them
under reports/figures/phase6.

Usage:
    python scripts/run_phase6_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import M5_DIR
from src.visualization.model_plots import generate_phase6_figures


def _write_summary(leaderboard_path: Path, output_path: Path) -> None:
    leaderboard = pd.read_csv(leaderboard_path).sort_values("accuracy", ascending=False).reset_index(drop=True)
    best_acc = leaderboard.iloc[0]
    best_draw = leaderboard.sort_values("draw_recall", ascending=False).iloc[0]
    best_macro = leaderboard.sort_values("macro_f1", ascending=False).iloc[0]

    lines = [
        "# Phase 6 Evaluation Snapshot",
        "",
        "## Current leaderboard source",
        f"- {leaderboard_path}",
        "",
        "## Key leaders",
        f"- Best accuracy: {best_acc['model']} ({best_acc['accuracy']:.6f})",
        f"- Best macro F1: {best_macro['model']} ({best_macro['macro_f1']:.6f})",
        f"- Best draw recall: {best_draw['model']} ({best_draw['draw_recall']:.6f})",
        "",
        "## Notes",
        "- This summary is generated from milestone5 artifacts.",
        "- Use the exported figures for detailed calibration/context analysis.",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))


def main() -> None:
    output_dir = PROJECT_ROOT / "reports" / "figures" / "phase6"
    figures = generate_phase6_figures(M5_DIR, output_dir)

    summary_path = PROJECT_ROOT / "reports" / "phase6_evaluation_summary.md"
    _write_summary(M5_DIR / "leaderboard.csv", summary_path)

    print("=" * 72)
    print("Phase 6 figure generation complete")
    for name, path in figures.items():
        print(f"{name:28s}: {path}")
    print(f"summary                     : {summary_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
