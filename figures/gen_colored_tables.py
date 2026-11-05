#!/usr/bin/env python3
"""Generate LaTeX tables with diverging blue-white-red cell shading.

Blue = cell worse than Pure Text, Red = cell better than Pure Text.
Pure Text column is white (no shading).

The tables in the paper were then rearranged by hand (``figures/tables/``), so this
script writes its own copies to ``output/tables/shaded/``.  ``table1_data`` is kept in
sync with ``figures/paper_values.TABLE1`` for the shading values.
"""

import math

from paths import TABLES_DIR

SHADED = TABLES_DIR / "shaded"
SHADED.mkdir(exist_ok=True)

# Maximum delta for full saturation
MAX_DELTA = 60.0
# Maximum color intensity percentage for \cellcolor
MAX_INTENSITY = 55
# Minimum visible intensity (avoid invisible blue!1 / red!1)
MIN_INTENSITY = 5


def delta_to_color(delta):
    """Map delta (text - cell) to a LaTeX cellcolor string.

    delta > 0 means cell is worse than text → blue shading
    delta < 0 means cell is better than text → red shading
    delta == 0 means no shading

    Uses sqrt scaling so small differences (1-10 pp) are still visible.
    """
    if delta is None:
        return ""
    if abs(delta) < 0.01:
        return ""

    # Clamp to [-MAX_DELTA, MAX_DELTA]
    clamped = max(-MAX_DELTA, min(MAX_DELTA, delta))
    # Linear scaling
    frac = abs(clamped) / MAX_DELTA
    intensity = int(round(MIN_INTENSITY + frac * (MAX_INTENSITY - MIN_INTENSITY)))
    intensity = max(MIN_INTENSITY, min(MAX_INTENSITY, intensity))

    if delta > 0:
        # Cell worse than text → blue
        return f"\\cellcolor{{blue!{intensity}}}"
    else:
        # Cell better than text → red
        return f"\\cellcolor{{red!{intensity}}}"


def format_cell(value, text_value, is_text_col=False, fmt=".2f"):
    """Format a single table cell with color."""
    if value is None:
        return "-"

    val_str = f"{value:{fmt}}"

    if is_text_col:
        return val_str

    delta = text_value - value
    color = delta_to_color(delta)
    if color:
        return f"{color}{{{val_str}}}"
    else:
        return val_str


# ============================================================
# TABLE 1: overall_perf.tex
# ============================================================
# Columns: Pure Text, Instr.+Image, Pure Image, OCR-1P, OCR-2P
# Data structure: dataset -> list of (model, [text, instr, image, ocr1p, ocr2p])

table1_data = {
    "MMLU": [
        ("GPT-5.2",         [92.33, 91.06, 90.93, 86.54, 86.72]),
        ("InternVL3-8B",    [59.83, 69.09, 33.93, 60.40, 71.86]),
        ("InternVL3.5-8B",  [63.97, 63.70, 62.27, 77.65, 80.75]),
        ("Pixtral-12B",     [37.89, 41.60, 42.76, 49.54, 44.25]),
        ("Qwen2.5-7B-VL",   [67.80, 67.97, 67.36, 65.46, 67.08]),
        ("Qwen2.5-32B-VL",  [78.34, 75.47, 73.79, 76.55, 80.38]),
        ("Qwen3-VL-8B",        [78.44, 72.29, 71.01, 72.98, 73.61]),
    ],
    "HumanEval": [
        ("GPT-5.2",         [100.00, 71.34, 100.00, 98.17, 100.00]),
        ("InternVL3-8B",    [56.71, 71.95, 45.12, 71.34, 78.05]),
        ("InternVL3.5-8B",  [90.24, 90.24, 89.02, 84.76, 86.59]),
        ("Pixtral-12B",     [39.02, 79.27, 47.56, 52.44, 0.00]),
        ("Qwen2.5-7B-VL",   [59.15, 83.54, 65.24, 52.44, 64.02]),
        ("Qwen2.5-32B-VL",  [69.51, 22.56, 85.98, 84.76, 82.32]),
        ("Qwen3-VL-8B",        [76.22, 82.93, 82.93, 85.37, 87.20]),
    ],
    "ARC": [
        ("GPT-5.2",         [96.25, 92.24, 95.48, 97.70, 97.18]),
        ("InternVL3-8B",    [92.24, 91.30, 90.27, 86.26, 90.53]),
        ("InternVL3.5-8B",  [92.66, 92.41, 92.66, 93.26, 93.52]),
        ("Pixtral-12B",     [84.64, 71.25, 61.77, 72.10, 38.74]),
        ("Qwen2.5-7B-VL",   [87.20, 85.92, 89.42, 87.71, 86.35]),
        ("Qwen2.5-32B-VL",  [93.09, 91.30, 90.02, 94.62, 94.37]),
        ("Qwen3-VL-8B",        [91.72, 91.38, 91.04, 92.92, 92.75]),
    ],
    "GSM8K": [
        ("GPT-5.2",         [95.83, 85.14, 96.51, 77.86, 68.16]),
        ("InternVL3-8B",    [78.01, 49.51, 42.53, 73.92, 87.87]),
        ("InternVL3.5-8B",  [95.30, 95.22, 95.30, 95.60, 94.47]),
        ("Pixtral-12B",     [3.79, 4.93, 8.11, 75.89, 55.12]),
        ("Qwen2.5-7B-VL",   [19.48, 20.24, 24.79, 20.09, 20.17]),
        ("Qwen2.5-32B-VL",  [95.07, 4.47, 94.92, 66.41, 96.13]),
        ("Qwen3-VL-8B",        [93.56, 39.58, 30.71, 56.94, 94.77]),
    ],
    "GPQA": [
        ("GPT-5.2",         [81.25, 81.25, 80.13, 77.90, 80.58]),
        ("InternVL3-8B",    [33.71, 32.14, 32.81, 30.58, 33.26]),
        ("InternVL3.5-8B",  [42.63, 40.40, 34.60, 40.18, 46.21]),
        ("Pixtral-12B",     [31.25, 30.36, 27.23, 29.69, 30.36]),
        ("Qwen2.5-7B-VL",   [34.15, 34.15, 30.58, 29.02, 32.59]),
        ("Qwen2.5-32B-VL",  [42.41, 41.52, 43.97, 43.08, 43.30]),
        ("Qwen3-VL-8B",        [43.75, 39.29, 35.04, 37.28, 36.38]),
    ],
}

# Pair datasets side by side
side_by_side = [
    ("MMLU", "HumanEval"),
    ("ARC", "GSM8K"),
    ("GPQA", None),  # GPQA alone on left
]


def gen_row(model, values, is_first=False, dataset_label=None, nmodels=7, dataset_label_tex=None):
    """Generate one row of the table for the left or right side."""
    text_val = values[0]
    cells = []
    for i, v in enumerate(values):
        cells.append(format_cell(v, text_val, is_text_col=(i == 0)))

    if is_first:
        label = dataset_label_tex or f"\\textbf{{{dataset_label}}}"
        prefix = f"\\multirow{{{nmodels}}}{{*}}{{{label}}}"
    else:
        prefix = ""

    return prefix, f"\\tiny{{{model}}}", cells


def gen_empty_right():
    """Generate empty right-side cells."""
    return "", "", ["", "", "", "", ""]


def build_table1():
    lines = []
    lines.append(r"\begin{table*}[ht]")
    lines.append(r"\centering")
    lines.append(r"\scriptsize")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}cl|ccccc|cl|ccccc@{}}")
    lines.append(r"\toprule")
    # Header
    lines.append(
        r"\textbf{Dataset} & \textbf{Model} & "
        r"\makecell{\scriptsize\textbf{Pure}\\\scriptsize\textbf{Text}\\\scriptsize(\TextCircle)} & "
        r"\makecell{\scriptsize\textbf{Instr.+}\\\scriptsize\textbf{Image}\\\scriptsize(\TextCircle\ImageCircle)} & "
        r"\makecell{\scriptsize\textbf{Pure}\\\scriptsize\textbf{Image}\\\scriptsize(\ImageCircle)} & "
        r"\makecell{\scriptsize\textbf{OCR-1P}\\\scriptsize(\ImageCircle→\TextCircle)} & "
        r"\makecell{\scriptsize\textbf{OCR-2P}\\\scriptsize(\ImageCircle→\TextCircle)} & "
        r"\textbf{Dataset} & \textbf{Model} & "
        r"\makecell{\scriptsize\textbf{Pure}\\\scriptsize\textbf{Text}\\\scriptsize(\TextCircle)} & "
        r"\makecell{\scriptsize\textbf{Instr.+}\\\scriptsize\textbf{Image}\\\scriptsize(\TextCircle\ImageCircle)} & "
        r"\makecell{\scriptsize\textbf{Pure}\\\scriptsize\textbf{Image}\\\scriptsize(\ImageCircle)} & "
        r"\makecell{\scriptsize\textbf{OCR-1P}\\\scriptsize(\ImageCircle→\TextCircle)} & "
        r"\makecell{\scriptsize\textbf{OCR-2P}\\\scriptsize(\ImageCircle→\TextCircle)} \\\\"
    )
    lines.append(r"\midrule")

    dataset_labels = {
        "HumanEval": r"\makecell{\textbf{Human}\\\textbf{Eval}}",
    }

    for pair_idx, (left_ds, right_ds) in enumerate(side_by_side):
        left_data = table1_data[left_ds]
        right_data = table1_data.get(right_ds, None) if right_ds else None
        nmodels = len(left_data)

        for i in range(nmodels):
            is_first = (i == 0)

            # Left side
            l_prefix, l_model, l_cells = gen_row(
                left_data[i][0], left_data[i][1],
                is_first=is_first, dataset_label=left_ds, nmodels=nmodels,
                dataset_label_tex=dataset_labels.get(left_ds)
            )

            # Right side
            if right_data:
                r_prefix, r_model, r_cells = gen_row(
                    right_data[i][0], right_data[i][1],
                    is_first=is_first, dataset_label=right_ds, nmodels=nmodels,
                    dataset_label_tex=dataset_labels.get(right_ds)
                )
                row = (f"{l_prefix} & {l_model} & "
                       f"{' & '.join(l_cells)} & "
                       f"{r_prefix} & {r_model} & "
                       f"{' & '.join(r_cells)} \\\\")
            else:
                # Empty right side
                row = (f"{l_prefix} & {l_model} & "
                       f"{' & '.join(l_cells)} & "
                       f" &  &  &  &  &  \\\\")

            lines.append(row)
            lines.append("")  # blank line for readability

        if pair_idx < len(side_by_side) - 1:
            lines.append(r"\midrule")
            lines.append("")

    lines.append(r"\bottomrule")
    lines.append("")
    lines.append(r"\end{tabular}%")
    lines.append(r"}% end resizebox")
    lines.append(r"\vspace{2mm}")
    lines.append(
        r"\caption{Performance of different input modalities on four synthetic-image datasets "
        r"(MMLU, ARC, HumanEval, GSM8K) and the graduate-level science benchmark GPQA. "
        r"Cell shading indicates the performance difference relative to \texttt{Pure Text}: "
        r"\colorbox{red!30}{red} indicates the modality outperforms text, "
        r"\colorbox{blue!30}{blue} indicates it underperforms text, "
        r"and stronger shading reflects larger gaps.}"
    )
    lines.append(r"\label{tab:overall_across_tasks}")
    lines.append(r"\vspace{2mm}")
    lines.append(r"\end{table*}")

    return "\n".join(lines)


# ============================================================
# TABLE 2: qasper_result.tex
# ============================================================
# Columns: Pure Text, Instr.+Image, Pure Image, OCR-2P, OCR-1P
# Note: column order differs from Table 1!

table2_data = {
    "Qasper": [
        # model, [text, instr+img, pure_img, ocr2p, ocr1p]
        ("GPT-5", [51.92, 75.10, 77.25, None, 74.27]),
        ("Qwen2.5-7B-VL", [30.49, 66.32, 64.38, None, 57.05]),
        ("Qwen3-VL-8B", [53.27, 76.25, 70.75, None, 56.89]),
        ("InternVL3-8B", [44.02, 69.36, 54.43, None, 56.15]),
        ("InternVL3.5-8B", [49.38, 57.66, 61.07, None, 55.68]),
    ],
    "SQuAD v2": [
        ("GPT-5", [97.5, 85.5, 71.69, 67.11, 84.74]),
        ("Qwen2.5-7B-VL", [80, 82.5, 83.5, 81.5, 77]),
        ("Qwen3-VL-8B", [95.00, 85.50, 85.50, 84.00, 84.50]),
        ("InternVL3-8B", [82.5, 84, 76.5, 73.5, 69.5]),
        ("InternVL3.5-8B", [98.00, 83.50, 86.00, 79.50, 84.00]),
        ("Pixtral-12B", [91.5, 81, 83.5, 82.5, 84.5]),
    ],
}


def format_cell_t2(value, text_value, is_text_col=False):
    """Format cell for table 2 (may have None for missing OCR-2P)."""
    if value is None:
        return "-"

    # Use appropriate decimal format
    if value == int(value):
        val_str = f"{value:.1f}" if value < 100 else f"{value:.2f}"
    else:
        val_str = f"{value:.2f}" if len(f"{value}".split('.')[-1]) > 1 else f"{value:.1f}"
    # Just use the original precision from input
    # Simplify: use 2 decimal places consistently
    val_str = f"{value:.2f}"

    if is_text_col:
        return val_str

    delta = text_value - value
    color = delta_to_color(delta)
    if color:
        return f"{color}{{{val_str}}}"
    else:
        return val_str


def build_table2():
    lines = []
    lines.append(r"\begin{table*}[ht]")
    lines.append(r"\centering")
    lines.append(r"\tiny")
    lines.append(r"\begin{tabular}{@{}llccccc@{}}")
    lines.append(r"\toprule")
    lines.append(
        r"\textbf{Dataset} & \textbf{Model} &"
    )
    lines.append(
        r"\makecell{\textbf{Pure Text}\\(\TextCircle)} "
        r"& \makecell{\textbf{Instr.+Image}\\(\TextCircle\ImageCircle)} "
        r"& \makecell{\textbf{Pure}\\\textbf{Image}\\(\ImageCircle)} "
        r"& \makecell{\textbf{OCR-2P}\\(\ImageCircle→\TextCircle)}  "
        r"& \makecell{\textbf{OCR-1P}\\(\ImageCircle)}  \\"
    )
    lines.append(r"\midrule")
    lines.append("")

    for ds_idx, (ds_name, ds_rows) in enumerate(table2_data.items()):
        nmodels = len(ds_rows)
        ds_tex = ds_name
        if ds_name == "Qasper":
            ds_tex = r"\textbf{\textsc{Qasper}}"
        elif ds_name == "SQuAD v2":
            ds_tex = r"\textbf{SQuAD v2}"

        for i, (model, values) in enumerate(ds_rows):
            text_val = values[0]

            cells = []
            for j, v in enumerate(values):
                cells.append(format_cell_t2(v, text_val, is_text_col=(j == 0)))

            if i == 0:
                prefix = f"\\multirow{{{nmodels}}}{{*}}{{{ds_tex}}}"
            else:
                prefix = ""

            row = f"{prefix} & {model} & {' & '.join(cells)} \\\\"
            lines.append(row)

        if ds_idx < len(table2_data) - 1:
            lines.append("")
            lines.append(r"\midrule")
            lines.append("")

    lines.append("")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\vspace{2mm}")
    lines.append(
        r"\caption{\small Performance of different input modalities on two real-image dataset "
        r"\textsc{Qasper} and SQuAD v2. "
        r"Cell shading indicates the performance difference relative to \texttt{Pure Text}: "
        r"\colorbox{red!30}{red} indicates the modality outperforms text, "
        r"\colorbox{blue!30}{blue} indicates it underperforms text. "
        r"Image-based inputs such as \texttt{Pure Image} and \texttt{Instr.+Image} outperform "
        r"\texttt{Pure Text} on \textsc{Qasper}, indicating that MLLMs can benefit from "
        r"naturally occurring visual text.\protect\footnotemark}"
    )
    lines.append(r"\label{tab:qasper_results}")
    lines.append(r"\footnotetext{OCR-2P is omitted for \textsc{Qasper} due to the computational cost of running OCR on extremely long documents.}")
    lines.append(r"\vspace{2mm}")
    lines.append(r"\end{table*}")

    return "\n".join(lines)


if __name__ == "__main__":
    t1 = build_table1()
    t2 = build_table2()

    print("=" * 60)
    print("TABLE 1: overall_perf.tex")
    print("=" * 60)
    print(t1)
    print()
    print("=" * 60)
    print("TABLE 2: qasper_result.tex")
    print("=" * 60)
    print(t2)

    # Write files
    with open(SHADED / "overall_perf.tex", "w") as f:
        f.write(t1 + "\n")

    with open(SHADED / "qasper_result.tex", "w") as f:
        f.write(t2 + "\n")

    print("\nFiles written successfully.")
