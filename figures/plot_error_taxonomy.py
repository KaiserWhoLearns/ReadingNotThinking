#!/usr/bin/env python3
"""Regenerate Figure 5 (``output/figures/error_taxonomy.pdf``).

Draws a frequency bar on top and one card per category with its share and
description, from the classification:

    vslm_paper_data_package/05_error_analysis/error_analysis_classification/general_error.csv

(n = 5,245 errors, 40 model--dataset pairs, six datasets).  Cards are ordered by
frequency, so Reasoning (13.9%) precedes Calculation (13.1%).  The MISC bucket is left out of the cards and the bar.

    python figures/plot_error_taxonomy.py
"""

from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
REPO = str(DATA_DIR)
SOURCE_CSV = os.path.join(REPO, "vslm_paper_data_package", "05_error_analysis",
                          "error_analysis_classification", "general_error.csv")
OUT_PDF = os.path.join(FIGURES_DIR, "error_taxonomy.pdf")

# csv label -> (card title, description lines, fill colour, accent colour)
CATEGORIES = {
    "Conceptual/Factual Recall Error": (
        "Conceptual / Factual Recall",
        ["Confusion or misunderstanding of foundational concepts,",
         "factual inaccuracies, or domain knowledge misapplication."],
        "#6c5ce7", "#6c5ce7"),
    "Incomplete/Partial Response": (
        "Incomplete / Partial Response",
        ["The model does not provide an answer in its response,",
         "or its output is truncated, empty, or incomplete."],
        "#a29bfe", "#a29bfe"),
    "Calculation/Mathematical Error": (
        "Calculation / Mathematical",
        ["Errors in arithmetic, computation,", "or numerical reasoning."],
        "#fd79a8", "#fd79a8"),
    "Format Error": (
        "Format / Output Error",
        ["Incorrect formatting, failure to follow output",
         "structure instructions (e.g., missing answer tags)."],
        "#fdcb6e", "#f0b429"),
    "Reasoning Error": (
        "Reasoning Error",
        ["Incorrect logic, flawed inference,", "or faulty causal reasoning."],
        "#55efc4", "#00b894"),
    "Question Interpretation Error": (
        "Question Interpretation Error",
        ["Misreading, misunderstanding, or misinterpreting",
         "the intent or phrasing of the question."],
        "#74b9ff", "#74b9ff"),
    "Incorrect Rationale": (
        "Incorrect Rationale",
        ["The model selects the correct answer but provides",
         "a contradictory or unsupported explanation."],
        "#b2bec3", "#b2bec3"),
}
ROWS = [2, 3, 2]  # cards per row, filled in frequency order

# layout in points (figure is 720 x 180 pt, as before)
W, H = 720.0, 180.0
LEFT, RIGHT, GAP = 15.0, 700.5, 9.0
BAR_TOP, BAR_H = 6.0, 9.0
ROW_TOP, ROW_H, ROW_GAP = 22.5, 43.5, 7.5
INK, MUTED = "#1a1a1a", "#9e9e9e"


def load_shares():
    shares = {}
    with open(SOURCE_CSV) as fh:
        for r in csv.DictReader(fh):
            label = r["error_label"].strip()
            if label in CATEGORIES:
                shares[label] = float(r["percentage"].rstrip("%"))
    missing = set(CATEGORIES) - set(shares)
    if missing:
        raise SystemExit(f"missing categories in {SOURCE_CSV}: {sorted(missing)}")
    return sorted(shares.items(), key=lambda kv: -kv[1])


def plot(shares):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    # frequency bar
    total = sum(s for _l, s in shares)
    x = LEFT
    span = RIGHT - LEFT - 1.1 * (len(shares) - 1)
    for label, share in shares:
        w = span * share / total
        ax.add_patch(FancyBboxPatch((x, BAR_TOP), w, BAR_H, boxstyle="round,pad=0,rounding_size=2",
                                    fc=CATEGORIES[label][2], ec="none"))
        x += w + 1.1

    # cards
    it = iter(shares)
    for row, n in enumerate(ROWS):
        top = ROW_TOP + row * (ROW_H + ROW_GAP)
        width = (RIGHT - LEFT - GAP * (n - 1)) / n
        for k in range(n):
            label, share = next(it)
            title, lines, fill, accent = CATEGORIES[label]
            x0 = LEFT + k * (width + GAP)
            ax.add_patch(FancyBboxPatch((x0, top), width, ROW_H,
                                        boxstyle="round,pad=0,rounding_size=4",
                                        fc=fill, ec="none", alpha=0.08))
            ax.add_patch(FancyBboxPatch((x0, top), width, ROW_H,
                                        boxstyle="round,pad=0,rounding_size=4",
                                        fc="none", ec=accent if fill != accent else fill,
                                        lw=1.125))
            ax.add_patch(Rectangle((x0 + 3, top + 3.75), 3, ROW_H - 7.5, fc=accent, ec="none"))
            ax.text(x0 + 13.5, top + 6, title, fontsize=9, fontweight="bold", color=INK,
                    va="top", ha="left")
            ax.text(x0 + width - 9, top + 7.5, f"{share:.1f}%", fontsize=7.1, fontweight="bold",
                    color=MUTED, va="top", ha="right")
            for j, line in enumerate(lines):
                ax.text(x0 + 13.5, top + 20.5 + 9.7 * j, line, fontsize=7.5, color=INK,
                        va="top", ha="left")
            print(f"{title:<32} {share:5.1f}%")

    fig.savefig(OUT_PDF)
    print(f"wrote {OUT_PDF}")


def main():
    plot(load_shares())


if __name__ == "__main__":
    main()
