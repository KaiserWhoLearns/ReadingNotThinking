#!/usr/bin/env python3
"""Output-length statistics for every Table-1 cell, split by correctness.

Reports output and reasoning length across all models, benchmarks and modes,
conditioned on correctness (correct vs. erroneous responses).

Provenance rule: a cell's lengths are computed from the file whose *recomputed*
accuracy matches the accuracy printed in the paper for that cell (tolerance
0.011 pp).  Several (dataset, model, mode) triples have more than one candidate
file on disk from different evaluation vintages; matching on the published
accuracy guarantees we measure the responses that actually produced the
published number.  Cells with no accuracy-matching file are emitted with
``provenance = unverified`` and marked with a dagger in the LaTeX.

Outputs (all under output/analysis/):
    table1_output_lengths.csv        full statistics, one row per cell
    table1_output_lengths.tex        Table-1 layout, mean words per response
    table1_lengths_by_correctness.tex  Table-1 layout, correct / incorrect means
    humaneval_output_lengths.tex     appendix HumanEval table, same two views
    table1_output_lengths.md         human-readable summary + ratio digest
"""

from __future__ import annotations

import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (DATASETS, DATASET_N, MODE_LABEL, MODELS, MODES, length_stats,  # noqa: E402
                    load_records)
from paper_values import TABLE1  # noqa: E402

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
REPO = str(DATA_DIR)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = str(ANALYSIS_DIR)
INDEX = os.path.join(OUT_DIR, "file_index.csv")

TOL = 0.011  # pp; the paper prints two decimals
MAIN_DATASETS = ["MMLU", "ARC", "GPQA", "GSM8K"]


# ---------------------------------------------------------------------------
# cell -> file resolution
# ---------------------------------------------------------------------------


def load_index():
    with open(INDEX) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["accuracy_recomputed"] = float(r["accuracy_recomputed"])
        r["n"] = int(r["n"])
    return rows


def pick_file(index, dataset, model, mode, target):
    """The indexed file reproducing ``target``; else the closest candidate."""
    cands = [r for r in index
             if r["dataset"] == dataset and r["model"] == model and r["mode"] == mode
             and r["n"] == DATASET_N[dataset]]
    if not cands:
        return None, "missing"
    hits = [r for r in cands if abs(r["accuracy_recomputed"] - target) <= TOL]
    if hits:
        # prefer a scored `_evaluated` file over the raw `_vllm` generation it was
        # built from, then the shortest path (the working copy rather than a nested
        # archive duplicate).  Remaining ties are byte-identical runs.
        hits.sort(key=lambda r: ("_evaluated" not in r["path"], len(r["path"]), r["path"]))
        return hits[0], "matched"
    cands.sort(key=lambda r: abs(r["accuracy_recomputed"] - target))
    return cands[0], "unverified"


# ---------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------


def collect():
    index = load_index()
    cells = {}
    for dataset in DATASETS:
        for model in MODELS:
            for mode in MODES:
                target = TABLE1[dataset][model][mode]
                row, provenance = pick_file(index, dataset, model, mode, target)
                if row is None:
                    cells[(dataset, model, mode)] = {
                        "provenance": "missing", "paper_accuracy": target}
                    print(f"  MISSING {dataset:<10} {model:<15} {mode}")
                    continue
                records, meta = load_records(os.path.join(REPO, row["path"]))
                stats = length_stats(records)
                cells[(dataset, model, mode)] = {
                    "provenance": provenance,
                    "paper_accuracy": target,
                    "recomputed_accuracy": stats["accuracy"],
                    "path": row["path"],
                    "scoring_field": meta.get("scoring_field", ""),
                    **stats,
                }
                if provenance == "unverified":
                    print(f"  UNVERIFIED {dataset:<10} {model:<15} {mode:<7} "
                          f"paper={target:.2f} file={stats['accuracy']:.2f} "
                          f"({row['path']})")
    return cells


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

CSV_FIELDS = [
    "dataset", "model", "mode", "mode_label", "provenance",
    "paper_accuracy", "recomputed_accuracy", "n",
    "mean_words_all", "median_words_all", "sd_words_all", "mean_chars_all",
    "n_correct", "mean_words_correct", "median_words_correct", "mean_chars_correct",
    "n_incorrect", "mean_words_incorrect", "median_words_incorrect", "mean_chars_incorrect",
    "ratio_incorrect_over_correct", "ratio_words_vs_pure_text",
    "empty_frac_all", "scoring_field", "source_file",
]


def _f(x, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return f"{x:.{nd}f}"


def write_csv(cells):
    path = os.path.join(OUT_DIR, "table1_output_lengths.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for dataset in DATASETS:
            for model in MODELS:
                text_mean = cells[(dataset, model, "text")].get("all", {}).get("mean_words")
                for mode in MODES:
                    c = cells[(dataset, model, mode)]
                    if c["provenance"] == "missing":
                        w.writerow({"dataset": dataset, "model": model, "mode": mode,
                                    "mode_label": MODE_LABEL[mode], "provenance": "missing",
                                    "paper_accuracy": _f(c["paper_accuracy"], 2)})
                        continue
                    a, cor, inc = c["all"], c["correct"], c["incorrect"]
                    ratio_ci = (inc["mean_words"] / cor["mean_words"]
                                if cor["n"] and cor["mean_words"] else None)
                    ratio_txt = (a["mean_words"] / text_mean
                                 if text_mean else None)
                    w.writerow({
                        "dataset": dataset, "model": model, "mode": mode,
                        "mode_label": MODE_LABEL[mode], "provenance": c["provenance"],
                        "paper_accuracy": _f(c["paper_accuracy"], 2),
                        "recomputed_accuracy": _f(c["recomputed_accuracy"], 2),
                        "n": a["n"],
                        "mean_words_all": _f(a["mean_words"]),
                        "median_words_all": _f(a["median_words"]),
                        "sd_words_all": _f(a["sd_words"]),
                        "mean_chars_all": _f(a["mean_chars"]),
                        "n_correct": cor["n"],
                        "mean_words_correct": _f(cor["mean_words"]),
                        "median_words_correct": _f(cor["median_words"]),
                        "mean_chars_correct": _f(cor["mean_chars"]),
                        "n_incorrect": inc["n"],
                        "mean_words_incorrect": _f(inc["mean_words"]),
                        "median_words_incorrect": _f(inc["median_words"]),
                        "mean_chars_incorrect": _f(inc["mean_chars"]),
                        "ratio_incorrect_over_correct": _f(ratio_ci, 2),
                        "ratio_words_vs_pure_text": _f(ratio_txt, 2),
                        "empty_frac_all": _f(a["empty_frac"], 3),
                        "scoring_field": c["scoring_field"],
                        "source_file": c["path"],
                    })
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
# LaTeX, in the layout of figures/tables/overall_perf.tex
# ---------------------------------------------------------------------------

HEADER_CELL = (r"\makecell{\scriptsize\textbf{Pure}\\\scriptsize\textbf{Text}\\\scriptsize(\TextCircle)} & "
               r"\makecell{\scriptsize\textbf{Instr.+}\\\scriptsize\textbf{Image}\\\scriptsize(\TextCircle\ImageCircle)} & "
               r"\makecell{\scriptsize\textbf{Pure}\\\scriptsize\textbf{Image}\\\scriptsize(\ImageCircle)} & "
               r"\makecell{\scriptsize\textbf{OCR-1P}\\\scriptsize(\ImageCircle$\to$\TextCircle)} & "
               r"\makecell{\scriptsize\textbf{OCR-2P}\\\scriptsize(\ImageCircle$\to$\TextCircle)}")


def shade(ratio):
    """Cell colour relative to Pure Text: red = longer, blue = shorter."""
    if ratio is None or ratio <= 0 or math.isnan(ratio):
        return ""
    lr = math.log10(ratio)
    if abs(lr) < 0.02:
        return ""
    intensity = min(55, max(5, int(round(abs(lr) * 55))))
    colour = "red" if lr > 0 else "blue"
    return f"\\cellcolor{{{colour}!{intensity}}}"


def fmt_mean(c):
    if c["provenance"] == "missing":
        return "--"
    v = c["all"]["mean_words"]
    dagger = "$^{\\dagger}$" if c["provenance"] == "unverified" else ""
    return f"{v:,.0f}{dagger}" if v >= 100 else f"{v:.1f}{dagger}"


def fmt_split(c):
    if c["provenance"] == "missing":
        return "--"
    cor, inc = c["correct"], c["incorrect"]

    def one(s):
        if not s["n"]:
            return "--"
        v = s["mean_words"]
        return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"

    dagger = "$^{\\dagger}$" if c["provenance"] == "unverified" else ""
    return f"{one(cor)}\\,/\\,{one(inc)}{dagger}"


def _row(cells, dataset, model, formatter, shaded):
    out = []
    text_mean = cells[(dataset, model, "text")].get("all", {}).get("mean_words")
    for mode in MODES:
        c = cells[(dataset, model, mode)]
        body = formatter(c)
        if shaded and c["provenance"] != "missing" and text_mean:
            ratio = c["all"]["mean_words"] / text_mean if text_mean else None
            colour = shade(ratio) if mode != "text" else ""
            out.append(f"{colour}{{{body}}}" if colour else body)
        else:
            out.append(body)
    return out


def paired_table(cells, formatter, caption, label, shaded=True):
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{@{}cl|ccccc|cl|ccccc@{}}", r"\toprule",
             (r"\textbf{Dataset} & \textbf{Model} & " + HEADER_CELL +
              r" & \textbf{Dataset} & \textbf{Model} & " + HEADER_CELL + r" \\"),
             r"\midrule"]
    pairs = [("MMLU", "GPQA"), ("ARC", "GSM8K")]
    for bi, (left, right) in enumerate(pairs):
        for mi, model in enumerate(MODELS):
            lcells = _row(cells, left, model, formatter, shaded)
            rcells = _row(cells, right, model, formatter, shaded)
            lhead = (rf"\multirow{{7}}{{*}}{{\textbf{{{left}}}}}" if mi == 0 else "")
            rhead = (rf"\multirow{{7}}{{*}}{{\textbf{{{right}}}}}" if mi == 0 else "")
            lines.append(
                f"{lhead} & \\tiny{{{model}}} & " + " & ".join(lcells) +
                f" & {rhead} & \\tiny{{{model}}} & " + " & ".join(rcells) + r" \\")
        if bi != len(pairs) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}% end resizebox",
              rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def humaneval_table(cells, formatter, caption, label, shaded=True):
    lines = [r"\begin{table}[ht]", r"\centering", r"\scriptsize",
             r"\begin{tabular}{@{}l|ccccc@{}}", r"\toprule",
             r"\textbf{Model} & " + HEADER_CELL + r" \\", r"\midrule"]
    for model in MODELS:
        cs = _row(cells, "HumanEval", model, formatter, shaded)
        lines.append(f"\\tiny{{{model}}} & " + " & ".join(cs) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\vspace{2mm}",
              rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


CAP_MEAN = (r"\textbf{Mean response length (words) across input modalities}, in the "
            r"layout of \cref{tab:overall_across_tasks}. Each cell is the mean number of "
            r"whitespace-delimited tokens in the model's generation for that "
            r"(dataset, model, mode) cell, computed over the same responses that produced "
            r"the accuracy printed in \cref{tab:overall_across_tasks}. Shading is relative "
            r"to \texttt{Pure Text}: \colorbox{blue!30}{blue} = shorter than text, "
            r"\colorbox{red!30}{red} = longer, stronger shading = larger ratio. "
            r"$^{\dagger}$provenance unverified (no archived file reproduces the printed accuracy).")

CAP_SPLIT = (r"\textbf{Mean response length (words) conditioned on correctness}, reported as "
             r"\emph{correct\,/\,incorrect}, in the layout of \cref{tab:overall_across_tasks}. "
             r"Shading is the overall (correct and incorrect pooled) length ratio relative to "
             r"\texttt{Pure Text}. ``--'' in a sub-cell means that mode produced no response of "
             r"that outcome. $^{\dagger}$provenance unverified.")


def write_latex(cells):
    specs = [
        ("table1_output_lengths.tex",
         paired_table(cells, fmt_mean, CAP_MEAN, "tab:output_length_across_tasks")),
        ("table1_lengths_by_correctness.tex",
         paired_table(cells, fmt_split, CAP_SPLIT, "tab:output_length_by_correctness")),
        ("humaneval_output_lengths.tex",
         humaneval_table(cells, fmt_mean,
                         r"\textbf{HumanEval mean response length (words)} across input "
                         r"modalities, in the layout of \cref{tab:humaneval_results}. "
                         r"Shading is relative to \texttt{Pure Text}.",
                         "tab:humaneval_output_length") +
         "\n" +
         humaneval_table(cells, fmt_split,
                         r"\textbf{HumanEval mean response length (words) conditioned on "
                         r"correctness}, reported as \emph{correct\,/\,incorrect}.",
                         "tab:humaneval_output_length_by_correctness")),
    ]
    for name, body in specs:
        path = os.path.join(OUT_DIR, name)
        with open(path, "w") as fh:
            fh.write(body)
        print(f"wrote {path}")


# ---------------------------------------------------------------------------
# markdown digest
# ---------------------------------------------------------------------------


def write_markdown(cells):
    lines = ["# Output-length statistics across models, benchmarks and modes",
             "",
             "Generated by `figures/gen_table1_lengths.py`. Response length is the",
             "number of whitespace-delimited tokens in the model's raw generation. Every",
             "cell is computed from the file whose recomputed accuracy reproduces the value",
             "printed in the paper, so the lengths and the published accuracies describe the",
             "same set of responses.",
             ""]

    # 1. mean words per cell
    for dataset in DATASETS:
        lines += [f"## {dataset} — mean words per response (correct / incorrect)", "",
                  "| Model | " + " | ".join(MODE_LABEL[m] for m in MODES) +
                  " | Image/Text ratio |", "|" + "---|" * (len(MODES) + 2)]
        for model in MODELS:
            cs = []
            for mode in MODES:
                c = cells[(dataset, model, mode)]
                if c["provenance"] == "missing":
                    cs.append("—")
                    continue
                a, cor, inc = c["all"], c["correct"], c["incorrect"]
                mark = "†" if c["provenance"] == "unverified" else ""
                cs.append(f"{a['mean_words']:.1f}{mark} ({cor['mean_words']:.0f} / "
                          f"{inc['mean_words']:.0f})" if cor["n"] and inc["n"]
                          else f"{a['mean_words']:.1f}{mark}")
            t = cells[(dataset, model, "text")]
            i = cells[(dataset, model, "image")]
            if t["provenance"] != "missing" and i["provenance"] != "missing" \
                    and t["all"]["mean_words"] > 0:
                r = i["all"]["mean_words"] / t["all"]["mean_words"]
                ratio = (f"{r:.3f}×" if r < 0.01 else f"{r:.2f}×")
                if 0 < r < 1:
                    ratio += f" ({1 / r:.1f}× shorter)"
            else:
                ratio = "—"
            lines.append(f"| {model} | " + " | ".join(cs) + f" | {ratio} |")
        lines.append("")

    # 2. the headline shortening factors
    lines += ["## Pure Image vs. Pure Text shortening factor", "",
              "Text mean / image mean, per cell. Values > 1 mean image mode is shorter.",
              "", "| Model | " + " | ".join(DATASETS) + " |",
              "|" + "---|" * (len(DATASETS) + 1)]
    for model in MODELS:
        row = []
        for dataset in DATASETS:
            t = cells[(dataset, model, "text")]
            i = cells[(dataset, model, "image")]
            if t["provenance"] == "missing" or i["provenance"] == "missing" \
                    or i["all"]["mean_words"] == 0:
                row.append("—")
            else:
                row.append(f"{t['all']['mean_words'] / i['all']['mean_words']:.2f}×")
        lines.append(f"| {model} | " + " | ".join(row) + " |")
    lines.append("")

    # 3. correctness conditioning digest
    lines += ["## Does the length gap survive conditioning on correctness?", "",
              "Text-vs-image mean-word ratio computed within correct responses only, and",
              "within incorrect responses only. If reasoning collapse were an artefact of",
              "image mode simply being wrong more often, these two columns would diverge",
              "from the pooled ratio.", "",
              "| Dataset | Model | pooled | correct only | incorrect only |",
              "|---|---|---|---|---|"]
    for dataset in DATASETS:
        for model in MODELS:
            t = cells[(dataset, model, "text")]
            i = cells[(dataset, model, "image")]
            if t["provenance"] == "missing" or i["provenance"] == "missing":
                continue

            def ratio(key):
                a, b = t[key]["mean_words"], i[key]["mean_words"]
                if not t[key]["n"] or not i[key]["n"] or b == 0:
                    return "—"
                return f"{a / b:.2f}×"

            lines.append(f"| {dataset} | {model} | {ratio('all')} | "
                         f"{ratio('correct')} | {ratio('incorrect')} |")
    lines.append("")

    path = os.path.join(OUT_DIR, "table1_output_lengths.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cells = collect()
    write_csv(cells)
    write_latex(cells)
    write_markdown(cells)


if __name__ == "__main__":
    main()
