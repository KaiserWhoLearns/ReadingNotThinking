#!/usr/bin/env python3
"""Regenerate Figure 3 (``output/figures/typefacecolor.pdf``).

One marker per (dataset, model) pair,
showing the *paired* accuracy change of each rendering against the default
rendering, with its 95% paired-bootstrap interval.  Within each column the pairs
are grouped by dataset (A = ARC, G = GSM8K, H = HumanEval, M = MMLU).  Filled markers are
significant after Holm correction over the 60 condition-vs-default tests
(McNemar exact; paired bootstrap for HumanEval, whose ablation arms hold 10
samples per problem); hollow markers are not.  The bar in each column is the mean
over the 20 pairs, the shaded band its 95% bootstrap interval over pairs.

Everything is read from ``output/analysis/sig_rendering_contrasts.csv``, which
``sig_rendering.py`` computes from the per-record prediction files (default = the
Table-1 ``Pure Image`` file).  Run that first, then (needs matplotlib)::

    python figures/plot_typeface_ablation.py
"""

from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
REPO = str(DATA_DIR)
CONTRASTS_CSV = os.path.join(ANALYSIS_DIR, "sig_rendering_contrasts.csv")
OUT_PDF = os.path.join(FIGURES_DIR, "typefacecolor.pdf")

DATASETS = [("ARC", "A"), ("GSM8K", "G"), ("HumanEval", "H"), ("MMLU", "M")]
CONDITIONS = [("blackbg", "Inverted"), ("mono", "Mono"), ("handwriting", "Handwriting")]
# canonical model name -> (legend label, marker, colour); same encoding as before
MODELS = {
    "InternVL3-8B":   ("InternVL3-8B",   "s", "#E69F00"),
    "Pixtral-12B":    ("Pixtral-12B",    "D", "#009E73"),
    "Qwen2.5-32B-VL": ("Qwen2.5-VL-32B", "v", "#0072B2"),
    "Qwen2.5-7B-VL":  ("Qwen2.5-VL-7B",  "^", "#CC79A7"),
    "Qwen3-VL-8B":    ("Qwen3-VL-8B",    "o", "#D55E00"),
}


def load_contrasts():
    """``{(condition, dataset, model): (delta_pp, ci_lo, ci_hi, significant)}``."""
    rows = {}
    with open(CONTRASTS_CSV) as fh:
        for r in csv.DictReader(fh):
            rows[(r["condition"], r["dataset"], r["model"])] = (
                float(r["delta_pp"]), float(r["ci_lo"]), float(r["ci_hi"]),
                r["significant_holm_05"] == "yes")
    for cond, _l in CONDITIONS:
        for dataset, _s in DATASETS:
            for model in MODELS:
                if (cond, dataset, model) not in rows:
                    raise SystemExit(f"missing {dataset}/{model}/{cond} in {CONTRASTS_CSV}")
    return rows


def plot(rows):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})
    fig, ax = plt.subplots(figsize=(8.66, 5.0))
    rng = np.random.default_rng(1)
    slot = 0.8 / len(DATASETS)  # one sub-slot per dataset inside each column

    for x, (cond, _label) in enumerate(CONDITIONS):
        for g, (dataset, short) in enumerate(DATASETS):
            x0 = x - 0.4 + g * slot
            if g % 2 == 0:
                ax.axvspan(x0, x0 + slot, color="#000000", alpha=0.04, lw=0, zorder=0)
            ax.text(x0 + slot / 2, 1.01, short, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=17, color="#555555")
            for m, model in enumerate(MODELS):
                d, lo, hi, sig = rows[(cond, dataset, model)]
                _name, marker, colour = MODELS[model]
                xi = x0 + slot * (m + 0.5) / len(MODELS)
                ax.vlines(xi, lo, hi, color=colour, lw=1.6, zorder=2)
                ax.scatter(xi, d, marker=marker, s=90, zorder=3, linewidths=1.5,
                           facecolors=colour if sig else "white", edgecolors=colour)
        vals = np.array([rows[(cond, ds, m)][0] for ds, _s in DATASETS for m in MODELS])
        boots = rng.choice(vals, (10000, len(vals))).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ax.hlines(vals.mean(), x - 0.42, x + 0.42, color="#333333", lw=2.5, zorder=4)
        ax.fill_between([x - 0.42, x + 0.42], lo, hi, color="#333333", alpha=0.13, lw=0,
                        zorder=1)
        n_sig = sum(rows[(cond, ds, m)][3] for ds, _s in DATASETS for m in MODELS)
        print(f"{cond:<12} mean {vals.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]  "
              f"significant {n_sig}/{len(vals)}  range [{vals.min():+.2f}, {vals.max():+.2f}]")

    ax.axhline(0, color="#999999", ls="--", lw=1.5, zorder=1)
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels([label for _c, label in CONDITIONS], fontsize=24)
    ax.set_xlim(-0.5, len(CONDITIONS) - 0.5)
    ax.set_ylabel(r"$\Delta$ vs. Default (pp)", fontsize=20, fontweight="bold")
    ax.tick_params(axis="y", labelsize=16)
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    handles = [Line2D([], [], marker=mk, ls="", ms=12, color=c, label=name)
               for name, mk, c in MODELS.values()]
    handles += [Line2D([], [], color="#333333", lw=2.5, label="Mean (95% CI)"),
                Line2D([], [], marker="o", ls="", ms=12, mfc="#777777", mec="#777777",
                       label="Holm $p<.05$"),
                Line2D([], [], marker="o", ls="", ms=12, mfc="white", mec="#777777",
                       mew=1.5, label="n.s.")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=16, frameon=True,
               bbox_to_anchor=(0.5, 0.0), columnspacing=0.8, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.2, 1, 0.97))
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"wrote {OUT_PDF}")


def main():
    plot(load_contrasts())


if __name__ == "__main__":
    main()
