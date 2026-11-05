#!/usr/bin/env python3
"""Regenerate Figure 6 with readable text at the manuscript's printed size.

Run: python figures/plot_error_distributions.py
Requires matplotlib and numpy. Reads the aggregate classification CSVs and
preserves the existing row order, counts, percentages, and displayed datasets.
Panel widths share the 0.53:0.44 ratio in Images/error_anal_fig.tex. The 7-point
cell text prints at about 5.9 points in the NeurIPS 5.5-inch text block.
Do not use bbox_inches='tight',
which would change the final text scale.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
ROOT = DATA_DIR
SOURCE = ROOT / "vslm_paper_data_package/05_error_analysis/error_analysis_classification"
LABELS = {
    "MISC": "MISC",
    "Calculation/Mathematical Error": "Calculation /\nMathematical Error",
    "Conceptual/Factual Recall Error": "Conceptual / Factual\nRecall Error",
    "Format Error": "Format Error",
    "Incomplete/Partial Response": "Incomplete /\nPartial Response",
    "Incorrect Rationale": "Incorrect Rationale",
    "Question Interpretation Error": "Question\nInterpretation Error",
    "Reasoning Error": "Reasoning Error",
}


def plot_panel(kind, columns, column_labels, width, left, grid_width, show_rows):
    with (SOURCE / f"error_by_{kind}.csv").open(newline="") as source:
        rows = {row["error_label"].strip(): row for row in csv.DictReader(source)}
    counts = np.array([[int(rows[label][column]) for column in columns] for label in LABELS])
    totals = np.array([int(rows["TOTAL"][column]) for column in columns])
    if not np.array_equal(counts.sum(axis=0), totals):
        raise ValueError("Category counts do not sum to column totals")
    percentages = 100 * counts / totals

    height, bottom, grid_height = 222, 32, 184
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((left / width, bottom / height, grid_width / width, grid_height / height))
    heatmap = ax.imshow(percentages, cmap="Blues", aspect="auto", vmin=0, vmax=percentages.max())
    ax.set_xticks(range(len(columns)), column_labels, fontsize=7.5)
    ax.set_yticks(range(len(LABELS)), list(LABELS.values()) if show_rows else [""] * len(LABELS), fontsize=7.5)
    ax.tick_params(axis="both", length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(LABELS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    for row in range(len(LABELS)):
        for col in range(len(columns)):
            share = percentages[row, col]
            ax.text(col, row, f"{counts[row, col]}\n({share:.1f}%)", ha="center", va="center",
                    fontsize=7, linespacing=1.12,
                    color="white" if share / percentages.max() > 0.55 else "black")
    color_ax = fig.add_axes(((left + grid_width + 5) / width, bottom / height, 6 / width, grid_height / height))
    colorbar = fig.colorbar(heatmap, cax=color_ax)
    colorbar.ax.tick_params(labelsize=7, length=2, pad=2)
    colorbar.set_label("Within-column (%)", fontsize=7.5, labelpad=3)
    colorbar.outline.set_linewidth(0.4)
    output = FIGURES_DIR / f"error_by_{kind}.pdf"
    fig.savefig(output)
    plt.close(fig)
    print(f"Wrote {output} ({width:.2f} x {height} pt; cell text 7 pt)")


def main():
    plt.rcParams.update({"font.family": "DejaVu Serif", "pdf.fonttype": 42})
    plot_panel("mode", ["image", "mixed", "text"], ["Pure\nImage", "Instr.+\nImage", "Pure\nText"],
               width=468 * 0.53, left=91, grid_width=116, show_rows=True)
    plot_panel("dataset", ["arc", "gpqa", "gsm8k", "humaneval", "mmlu"],
               ["ARC", "GPQA", "GSM8K", "Human\nEval", "MMLU"],
               width=468 * 0.44, left=1, grid_width=164, show_rows=False)


if __name__ == "__main__":
    main()
