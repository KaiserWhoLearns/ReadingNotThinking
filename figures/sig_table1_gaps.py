#!/usr/bin/env python3
"""Uncertainty quantification for Table 1: per-cell CIs and paired mode contrasts.

This script produces, for every one of the 175 Table-1 / Table-6 cells:

* the accuracy with a 95% Wilson interval, and
* the paired contrast against that model's ``Pure Text`` accuracy on the *same
  items*: the difference in percentage points, a 95% paired-bootstrap percentile
  CI, and an exact McNemar p-value, Holm-corrected within each family of
  contrasts.

Why paired.  All five modes of a cell are run on the same benchmark items, keyed
by ``sample_idx``, so item difficulty is a shared nuisance factor that cancels in
the within-item difference.  Reporting two independent Wilson intervals and
checking whether they overlap is the wrong test here and is far too conservative: on MMLU
it would need a ~1.6 pp separation before calling a difference real, while the
paired test resolves differences of ~0.5 pp.

Cell -> file resolution reuses ``gen_table1_lengths.pick_file``: each cell is read
from the archived file whose recomputed accuracy reproduces the accuracy printed
in the paper, so the intervals describe exactly the numbers in the table.

Outputs (output/analysis/):
    sig_table1_cells.csv       accuracy + Wilson CI, one row per cell
    sig_table1_contrasts.csv   paired Pure-Text-vs-mode contrasts
    sig_table1_gap_ci.tex      Table-1 layout, text-image gap with CI and p
    sig_table1.md              readable digest
"""

from __future__ import annotations

import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from common import DATASETS, MODE_LABEL, MODELS, MODES  # noqa: E402
from gen_table1_lengths import load_index, pick_file  # noqa: E402
from paper_values import TABLE1  # noqa: E402
from sigtest_common import (OUT_DIR, REPO, align, diff_stat, fmt_p, holm,  # noqa: E402
                            load_keyed, mcnemar_exact, paired_binary,
                            pattern_bootstrap, stars, wilson_ci)

CONTRAST_MODES = ["mixed", "image", "ocr_1p", "ocr_2p"]


# ---------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------


def collect_cells():
    """``{(dataset, model, mode): cell}`` with the per-item outcome vector."""
    index = load_index()
    cells = {}
    for dataset in DATASETS:
        for model in MODELS:
            for mode in MODES:
                target = TABLE1[dataset][model][mode]
                row, provenance = pick_file(index, dataset, model, mode, target)
                if row is None:
                    cells[(dataset, model, mode)] = {"provenance": "missing",
                                                     "paper_accuracy": target}
                    continue
                path = os.path.join(REPO, row["path"])
                keyed, field = load_keyed(path)
                if keyed is None:
                    cells[(dataset, model, mode)] = {"provenance": "missing",
                                                     "paper_accuracy": target}
                    continue
                k = sum(keyed.values())
                n = len(keyed)
                lo, hi = wilson_ci(k, n)
                cells[(dataset, model, mode)] = {
                    "provenance": provenance,
                    "paper_accuracy": target,
                    "accuracy": 100.0 * k / n,
                    "n": n, "k": k, "ci_lo": lo, "ci_hi": hi,
                    "scoring_field": field,
                    "path": row["path"],
                    "keyed": keyed,
                }
    return cells


def contrasts(cells):
    """Paired Pure-Text-vs-mode contrasts for every cell that has both arms."""
    rows = []
    for dataset in DATASETS:
        for model in MODELS:
            base = cells[(dataset, model, "text")]
            if base.get("provenance") != "matched":
                continue
            for mode in CONTRAST_MODES:
                other = cells[(dataset, model, mode)]
                if other.get("provenance") != "matched":
                    continue
                mat, keys = align(base["keyed"], other["keyed"])
                if mat is None:
                    continue
                boot = pattern_bootstrap(mat, diff_stat(0, 1))
                b, c = paired_binary(mat, 0, 1)
                p = mcnemar_exact(b, c)
                rows.append({
                    "dataset": dataset, "model": model,
                    "mode": mode, "mode_label": MODE_LABEL[mode],
                    "n_paired": len(keys),
                    "acc_text": 100.0 * float(np.mean(mat[:, 0])),
                    "acc_mode": 100.0 * float(np.mean(mat[:, 1])),
                    "delta_pp": boot.point,
                    "ci_lo": boot.lo, "ci_hi": boot.hi,
                    "boot_p": boot.p,
                    "text_only_correct": b, "mode_only_correct": c,
                    "mcnemar_p": p,
                    "provenance": ("matched"
                                   if base["provenance"] == other["provenance"] == "matched"
                                   else "unverified"),
                })
    # Holm within two declared families: the headline text-vs-image family
    # (one test per dataset x model) and the remaining mode contrasts.
    fam_image = [r for r in rows if r["mode"] == "image"]
    fam_other = [r for r in rows if r["mode"] != "image"]
    for family, name in ((fam_image, "text-vs-image (35)"),
                         (fam_other, "text-vs-other-modes (105)")):
        planned_n = 35 if family is fam_image else 105
        # Preserve the planned family size; missing raw outcomes cannot support a test.
        adj = holm([r["mcnemar_p"] for r in family] + [1.0] * (planned_n - len(family)))[:len(family)]
        for r, a in zip(family, adj):
            r["family"] = f"{name} [{len(family)} available / {planned_n} planned tests]"
            r["mcnemar_p_holm"] = a
    return rows


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def write_cells_csv(cells):
    path = os.path.join(OUT_DIR, "sig_table1_cells.csv")
    fields = ["dataset", "model", "mode", "mode_label", "provenance", "paper_accuracy",
              "accuracy", "n", "n_correct", "wilson_lo", "wilson_hi", "wilson_halfwidth",
              "scoring_field", "source_file"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for dataset in DATASETS:
            for model in MODELS:
                for mode in MODES:
                    c = cells[(dataset, model, mode)]
                    row = {"dataset": dataset, "model": model, "mode": mode,
                           "mode_label": MODE_LABEL[mode],
                           "provenance": c["provenance"],
                           "paper_accuracy": f"{c['paper_accuracy']:.2f}"}
                    if c["provenance"] != "missing":
                        row.update({
                            "accuracy": f"{c['accuracy']:.2f}", "n": c["n"],
                            "n_correct": c["k"],
                            "wilson_lo": f"{c['ci_lo']:.2f}",
                            "wilson_hi": f"{c['ci_hi']:.2f}",
                            "wilson_halfwidth": f"{(c['ci_hi'] - c['ci_lo']) / 2:.2f}",
                            "scoring_field": c["scoring_field"],
                            "source_file": c["path"]})
                    w.writerow(row)
    print(f"wrote {path}")


def write_contrasts_csv(rows):
    path = os.path.join(OUT_DIR, "sig_table1_contrasts.csv")
    fields = ["dataset", "model", "mode", "mode_label", "n_paired", "acc_text", "acc_mode",
              "delta_pp", "ci_lo", "ci_hi", "boot_p", "text_only_correct",
              "mode_only_correct", "mcnemar_p", "mcnemar_p_holm", "significant_holm_05",
              "family", "provenance"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({
                "dataset": r["dataset"], "model": r["model"], "mode": r["mode"],
                "mode_label": r["mode_label"], "n_paired": r["n_paired"],
                "acc_text": f"{r['acc_text']:.2f}", "acc_mode": f"{r['acc_mode']:.2f}",
                "delta_pp": f"{r['delta_pp']:.2f}",
                "ci_lo": f"{r['ci_lo']:.2f}", "ci_hi": f"{r['ci_hi']:.2f}",
                "boot_p": f"{r['boot_p']:.5f}",
                "text_only_correct": r["text_only_correct"],
                "mode_only_correct": r["mode_only_correct"],
                "mcnemar_p": f"{r['mcnemar_p']:.3e}",
                "mcnemar_p_holm": f"{r['mcnemar_p_holm']:.3e}",
                "significant_holm_05": "yes" if r["mcnemar_p_holm"] < 0.05 else "no",
                "family": r["family"], "provenance": r["provenance"]})
    print(f"wrote {path}")


CAP_GAP = (r"\textbf{Modality gap with uncertainty.} Paired \texttt{Pure Text} $-$ "
           r"\texttt{Pure Image} accuracy difference in percentage points for every "
           r"model--benchmark cell of \cref{tab:overall_across_tasks}, with a 95\% "
           r"paired-bootstrap percentile interval (10{,}000 resamples over items) and an "
           r"exact McNemar test on the same items. Positive = text mode is better. "
           r"Since both modes are evaluated on identical items, the contrast is "
           r"within-item; $p$-values are Holm-corrected across the 35 cells. "
           r"\textbf{Bold} = significant at Holm-adjusted $p<0.05$; cells in grey are "
           r"\emph{not} distinguishable from zero, which is the honest reading of the "
           r"narrow gaps.")


def write_gap_tex(rows):
    by = {(r["dataset"], r["model"]): r for r in rows if r["mode"] == "image"}
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{@{}l" + "c" * len(DATASETS) + r"@{}}", r"\toprule",
             r"\textbf{Model} & " + " & ".join(rf"\textbf{{{d}}}" for d in DATASETS) + r" \\",
             r"\midrule"]
    for model in MODELS:
        cells = []
        for dataset in DATASETS:
            r = by.get((dataset, model))
            if r is None:
                cells.append("--")
                continue
            sig = r["mcnemar_p_holm"] < 0.05
            body = (rf"{r['delta_pp']:+.2f}"
                    rf"\,\tiny[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]")
            if sig:
                cells.append(rf"\textbf{{{r['delta_pp']:+.2f}}}"
                             rf"\,{{\tiny[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]}}")
            else:
                cells.append(rf"\cellcolor{{black!8}}{body}")
        lines.append(f"{model} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}% end resizebox", r"\vspace{1mm}",
              rf"\caption{{{CAP_GAP}}}", r"\label{tab:modality_gap_ci}", r"\end{table*}"]
    path = os.path.join(OUT_DIR, "sig_table1_gap_ci.tex")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def write_markdown(cells, rows):
    img = [r for r in rows if r["mode"] == "image"]
    sig = [r for r in img if r["mcnemar_p_holm"] < 0.05]
    ns = [r for r in img if r["mcnemar_p_holm"] >= 0.05]
    text_better = [r for r in sig if r["delta_pp"] > 0]
    image_better = [r for r in sig if r["delta_pp"] < 0]

    lines = [
        "# Table 1 with uncertainty: per-cell CIs and paired mode contrasts",
        "",
        "95% Wilson intervals on every cell; paired bootstrap CIs (10,000 resamples over",
        "items) and exact McNemar tests on every Pure-Text-vs-mode contrast. p-values are",
        "Holm-corrected within the 35-cell text-vs-image family and, separately, within the",
        "105-cell family of the other three mode contrasts.",
        "",
        "## Headline: Pure Text vs Pure Image, all 35 cells",
        "",
        f"- **{len(sig)} of {len(img)}** cells have a text-image difference distinguishable",
        f"  from zero (Holm-adjusted p < 0.05): {len(text_better)} favour text,",
        f"  {len(image_better)} favour image.",
        f"- **{len(ns)} of {len(img)}** are not distinguishable from zero.",
        "",
        "| Dataset | Model | n | Text | Image | Δ (pp) | 95% CI | McNemar p | Holm p | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in img:
        verdict = ("text > image" if r["mcnemar_p_holm"] < 0.05 and r["delta_pp"] > 0 else
                   "image > text" if r["mcnemar_p_holm"] < 0.05 else "n.s.")
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['n_paired']} | {r['acc_text']:.2f} | "
            f"{r['acc_mode']:.2f} | {r['delta_pp']:+.2f} | "
            f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {fmt_p(r['mcnemar_p'])} | "
            f"{fmt_p(r['mcnemar_p_holm'])} | {verdict} |")

    lines += ["", "## Cells where the gap is *not* significant", "",
              "The CI is the useful output: it bounds how large the gap could still be.", ""]
    for r in sorted(ns, key=lambda r: abs(r["delta_pp"])):
        lines.append(f"- **{r['dataset']} / {r['model']}**: Δ = {r['delta_pp']:+.2f} pp, "
                     f"95% CI [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}], "
                     f"McNemar p = {fmt_p(r['mcnemar_p'])} (n = {r['n_paired']})")

    lines += ["", "## Why we pair: interval width, paired vs. unpaired", "",
              "Half-width of the 95% CI on the text-image *difference*, computed two ways:",
              "the paired bootstrap we report, and the two-independent-proportions interval",
              "that comparing two separate error bars would imply. Pairing removes the shared",
              "item-difficulty variance, so the same data resolves a smaller effect.", "",
              "| Dataset | n | median paired half-width (pp) | median unpaired half-width (pp) | ratio |",
              "|---|---|---|---|---|"]
    for dataset in DATASETS:
        sub = [r for r in rows if r["dataset"] == dataset]
        if not sub:
            continue
        paired = [(r["ci_hi"] - r["ci_lo"]) / 2 for r in sub]
        unpaired = []
        for r in sub:
            p1, p2, n = r["acc_text"] / 100, r["acc_mode"] / 100, r["n_paired"]
            unpaired.append(100 * 1.959963984540054
                            * math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n))
        n = sub[0]["n_paired"]
        lines.append(f"| {dataset} | {n} | {np.median(paired):.2f} | "
                     f"{np.median(unpaired):.2f} | "
                     f"{np.median(paired) / np.median(unpaired):.2f}× |")

    lines += ["", "## Other mode contrasts (Instr.+Image, OCR-1P, OCR-2P vs Pure Text)", "",
              "| Dataset | Model | Mode | Δ (pp) | 95% CI | Holm p | verdict |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["mode"] == "image":
            continue
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['mode_label']} | {r['delta_pp']:+.2f} | "
            f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {fmt_p(r['mcnemar_p_holm'])} | "
            f"{stars(r['mcnemar_p_holm'])} |")
    lines.append("")

    path = os.path.join(OUT_DIR, "sig_table1.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cells = collect_cells()
    rows = contrasts(cells)
    write_cells_csv(cells)
    write_contrasts_csv(rows)
    write_gap_tex(rows)
    write_markdown(cells, rows)


if __name__ == "__main__":
    main()
