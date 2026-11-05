"""
Figure: Resolution sensitivity across models on HumanEval and ARC.
Two-panel vertical plot showing accuracy vs. resolution scale for each model,
with a 10pt column.

Output: output/figures/resolution_curves.pdf
"""

import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

from paths import DATA_DIR, FIGURES_DIR

# --- Configuration ---
COMPRESSION_DIR = os.path.join(DATA_DIR, "VSLM_output", "eval_and_compress", "compression")
OUTPUT_DIR = str(FIGURES_DIR)

# Model name mapping: JSON model_name -> display name
MODEL_DISPLAY = {
    "qwen3vl8b":      "Qwen3-VL-8B",
    "qwen25vl7b":     "Qwen2.5-VL-7B",
    "qwen3vl32b":     "Qwen3-VL-32B",
    "internvl35_8b":  "InternVL3.5-8B",
    "internvl35_38b": "InternVL3.5-38B",
    "pixtral":        "Pixtral-12B",
    "internvl3_8b":   "InternVL3-8B",
}

# Datasets and their resolution configs
ARC_RESOLUTIONS = {
    "320x180":  0.25,
    "640x360":  0.50,
    "960x540":  0.75,
    "1280x720": 1.00,
}

HUMANEVAL_RESOLUTIONS = {
    "400x300":   0.25,
    "800x600":   0.50,
    "1200x900":  0.75,
    "1600x1200": 1.00,
}

# Colors and markers per model
COLORS = {
    "Qwen3-VL-8B":      "#D55E00",
    "Qwen2.5-VL-7B":    "#CC78BC",
    "Qwen3-VL-32B":     "#E69F00",
    "InternVL3.5-8B":   "#56B4E9",
    "InternVL3.5-38B":  "#009E73",
    "Pixtral-12B":      "#0173B2",
    "InternVL3-8B":     "#DE8F05",
}

MARKERS = {
    "Qwen3-VL-8B":      "o",
    "Qwen2.5-VL-7B":    "^",
    "Qwen3-VL-32B":     "P",
    "InternVL3.5-8B":   "s",
    "InternVL3.5-38B":  "D",
    "Pixtral-12B":      "v",
    "InternVL3-8B":     "X",
}


def load_results(dataset_prefix, resolution_map):
    """Load results for a given dataset from JSON files."""
    results = defaultdict(dict)  # model_display -> {scale: accuracy}
    text_baselines = {}          # model_display -> accuracy
    tenpt_results = {}           # model_display -> accuracy

    for fpath in sorted(glob.glob(os.path.join(COMPRESSION_DIR,
                                               f"{dataset_prefix}_*_evaluated.json"))):
        fname = os.path.basename(fpath)

        # Skip thinking/special variants
        if "thinking" in fname:
            continue

        with open(fpath) as f:
            data = json.load(f)

        model_key = data["model_name"]
        data_type = data["data_type"]
        acc = data["accuracy"] * 100  # to percentage

        display = MODEL_DISPLAY.get(model_key)
        if display is None:
            continue

        # Text baseline
        if data_type in ("text", "text_v2"):
            if data_type == "text_v2" or display not in text_baselines:
                text_baselines[display] = acc
            continue

        # 10pt dynamic AA results
        if "10pt_dynamic_aa" in data_type:
            tenpt_results[display] = acc
            continue

        # Resolution-based pureimg
        for res_str, scale in resolution_map.items():
            if f"pureimg_{res_str}" in data_type:
                results[display][scale] = acc
                break

    return results, text_baselines, tenpt_results


def main():
    # Set publication style
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'dejavuserif'

    fig, axes = plt.subplots(2, 1, figsize=(6, 8), sharey=False)

    # 10pt x-position: placed to the LEFT of 0.25, per dataset
    # (~21% scale for HumanEval, ~27% for ARC)
    TENPT_X = 0.15  # single position on x-axis for the 10pt column

    # Vertical separator between 10pt column and resolution curves
    SEP_X = 0.20  # midpoint between 0.15 (10pt) and 0.25

    datasets = [
        ("humaneval", HUMANEVAL_RESOLUTIONS, "HumanEval (pass@1)"),
        ("arc",       ARC_RESOLUTIONS,       "ARC (Accuracy)"),
    ]

    for idx, (ax, (prefix, res_map, title)) in enumerate(zip(axes, datasets)):
        results, text_baselines, tenpt_results = load_results(prefix, res_map)

        scales = sorted(res_map.values())  # [0.25, 0.5, 0.75, 1.0]

        # Sort models by their text baseline (descending) for legend order
        sorted_models = sorted(text_baselines.keys(),
                               key=lambda m: text_baselines.get(m, 0),
                               reverse=True)

        for model in sorted_models:
            if model not in results:
                continue
            model_data = results[model]
            xs = [s for s in scales if s in model_data]
            ys = [model_data[s] for s in xs]

            if not xs:
                continue

            color = COLORS.get(model, "#333333")
            marker = MARKERS.get(model, "o")

            # Plot resolution curve
            ax.plot(xs, ys, marker=marker, color=color, linewidth=2,
                    markersize=8, markeredgecolor='white', markeredgewidth=1,
                    label=model, zorder=5)

            # Plot 10pt marker on the LEFT
            if model in tenpt_results:
                ax.plot(TENPT_X, tenpt_results[model], marker=marker,
                        color=color, markersize=8, markeredgecolor='white',
                        markeredgewidth=1, zorder=5)

        # Black dashed separator line between 10pt column and resolution curves
        ax.axvline(SEP_X, color='black', linestyle='--', linewidth=1.5, alpha=0.7,
                   zorder=3)

        ax.set_ylabel("")
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks([TENPT_X] + scales)
        ax.set_xticklabels(["10pt"] + [f"{s:.0%}" for s in scales], fontsize=10)
        ax.set_xlim(0.08, 1.08)
        ax.tick_params(axis='y', labelsize=10)
        ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.6, color='gray')
        ax.set_axisbelow(True)

        # Only show x-axis label on the bottom panel
        if idx == 1:
            ax.set_xlabel("Resolution Scale (fraction of original)", fontsize=11)
        else:
            ax.set_xlabel("")

    # Single shared legend below the bottom panel
    handles, labels = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    seen = set(labels)
    for h, l in zip(h2, l2):
        if l not in seen:
            handles.append(h)
            labels.append(l)
            seen.add(l)

    fig.legend(handles, labels, loc='lower center', ncol=4,
               frameon=True, fancybox=False, shadow=False,
               fontsize=9, edgecolor='gray',
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12, hspace=0.25)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "resolution_curves.pdf")
    plt.savefig(output_path, bbox_inches='tight', dpi=300, format='pdf')
    print(f"Saved figure to: {output_path}")
    plt.close()


if __name__ == "__main__":
    main()
