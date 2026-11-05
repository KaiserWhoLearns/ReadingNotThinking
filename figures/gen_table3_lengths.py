#!/usr/bin/env python3
"""Output-length statistics for the self-distillation results (Table 3).

Same question as ``gen_table1_lengths.py``, asked of the remedy: if image input
causes a reasoning collapse, self-distillation should be visible as the image
response length climbing back up towards the text response length.  This script
reports, for every Table-3 cell, the mean response length in the base model and
in the distilled model, in text and image mode, split by correctness -- and the
text:image length ratio before and after distillation, mirroring Table 3's
$|\\Delta|$ (baseline$\\to$distilled) column.

Cell -> file resolution follows the same rule as Table 1: pick the file whose
recomputed accuracy reproduces the printed number.  Base cells come from the
Table-1 sources; distilled cells from
``vslm_paper_data_package/03_self_distillation_table3``.  Naming conventions:
``pureimg2`` (and ``_pi`` for the InternVL3+MMLU MMMU-Pro cells) is the reported
PI+TT recipe, and for MMMU-Pro ``_std`` is text mode while ``_vision`` is image
mode.

MMMU-Pro targets are the corrected post-rescoring values.

Outputs (output/analysis/):
    table3_output_lengths.csv
    table3_output_lengths.tex
    table3_lengths_by_correctness.tex
    table3_output_lengths.md
"""

from __future__ import annotations

import csv
import glob
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import length_stats, load_records  # noqa: E402
from gen_table1_lengths import load_index, pick_file  # noqa: E402
from paper_values import TABLE1, TABLE3  # noqa: E402

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
REPO = str(DATA_DIR)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = str(ANALYSIS_DIR)
DISTILL_ROOT = os.path.join(REPO, "vslm_paper_data_package", "03_self_distillation_table3")

TOL = 0.011

# Table-3 row order, matching figures/tables/self_distill_result.tex
ROWS = [(model, train, ev)
        for model in ("Qwen3-VL-8B", "InternVL3-8B")
        for train in ("GSM8K", "MMLU")
        for ev in ("GSM8K", "ARC", "MMLU", "MMMU-Pro")]

# on-disk prefix for each eval benchmark
DS_PREFIX = {"GSM8K": "gsm8k", "ARC": "arc", "MMLU": "mmlu", "MMMU-Pro": "mmmu_pro"}
DS_N = {"GSM8K": 1319, "ARC": 1172, "MMLU": 14042, "MMMU-Pro": 1730}

# tokens that identify the model in a distilled filename.  The Qwen3-VL+GSM8K
# block lives in `self-distillation_result/` where files carry no model token
# (they are all Qwen3-VL), so an empty token is allowed for that block only.
MODEL_TOKENS = {"Qwen3-VL-8B": ("qwen3vl", "distill_lm_only"), "InternVL3-8B": ("internvl3",)}

# mode tokens: MMMU-Pro uses std/vision, everything else text/image
MODE_TOKENS = {
    ("MMMU-Pro", "text"): ("_std_",),
    ("MMMU-Pro", "image"): ("_vision_",),
}


def mode_tokens(eval_set, mode):
    return MODE_TOKENS.get((eval_set, mode), (f"_{mode}_",))


def index_distilled():
    """(path, n, accuracy) for every record-bearing file under the 03 folder."""
    entries = []
    for path in sorted(glob.glob(os.path.join(DISTILL_ROOT, "**", "*.json"), recursive=True)):
        try:
            records, meta = load_records(path)
        except Exception:
            continue
        if not records:
            continue
        entries.append({"path": path, "n": len(records),
                        "accuracy": 100.0 * sum(r.correct for r in records) / len(records),
                        "scoring_field": meta.get("scoring_field", "")})
    return entries


def pick_distilled(entries, model, train, eval_set, mode, target):
    """The distilled file reproducing ``target`` for this cell."""
    prefix = DS_PREFIX[eval_set] + "_"
    train_token = train.lower() + "train"
    cands = []
    for e in entries:
        base = os.path.basename(e["path"]).lower()
        if not base.startswith(prefix) or e["n"] != DS_N[eval_set]:
            continue
        if not any(tok in base for tok in mode_tokens(eval_set, mode)):
            continue
        if not any(tok in base for tok in MODEL_TOKENS[model]):
            continue
        # `self-distillation_result/*_distill_lm_only_*` is the Qwen3-VL+GSM8K
        # block and carries no train-set token; everything else must name it.
        if "distill_lm_only" not in base and train_token not in base:
            continue
        if "distill_lm_only" in base and not (model == "Qwen3-VL-8B" and train == "GSM8K"):
            continue
        cands.append(e)

    hits = [e for e in cands if abs(e["accuracy"] - target) <= TOL]
    if not hits:
        return None, "missing", cands
    hits.sort(key=lambda e: (0 if "CORRECTED_mmmu_pro_results" in e["path"] else 1,
                             len(e["path"]), e["path"]))
    return hits[0], "matched", cands


def base_cell(index, model, eval_set, mode, target):
    """Base-model cell.  MMMU-Pro is not in Table 1, so it is resolved separately."""
    if eval_set != "MMMU-Pro":
        row, provenance = pick_file(index, eval_set, model, mode, target)
        return (os.path.join(REPO, row["path"]) if row else None), provenance
    token = "qwen3vl" if model == "Qwen3-VL-8B" else "internvl3"
    suffix = "std" if mode == "text" else "vision"
    path = os.path.join(DISTILL_ROOT, "CORRECTED_mmmu_pro_results",
                        f"mmmu_pro_{token}_base_{suffix}_evaluated.json")
    return (path if os.path.exists(path) else None), ("matched" if os.path.exists(path) else "missing")


def collect():
    index = load_index()
    entries = index_distilled()
    cells = {}
    for model, train, eval_set in ROWS:
        targets = TABLE3[(model, train, eval_set)]
        for arm, mode, key in (("base", "text", "base_text"), ("base", "image", "base_image"),
                               ("dist", "text", "dist_text"), ("dist", "image", "dist_image")):
            target = targets[key]
            if arm == "base":
                path, provenance = base_cell(index, model, eval_set, mode, target)
                alts = []
            else:
                hit, provenance, alts = pick_distilled(entries, model, train, eval_set, mode, target)
                path = hit["path"] if hit else None

            entry = {"provenance": provenance, "paper_accuracy": target}
            if path is None:
                near = sorted(alts, key=lambda e: abs(e["accuracy"] - target))[:3]
                print(f"  MISSING {model:<14} +{train:<6} {eval_set:<9} {arm}/{mode:<5} "
                      f"paper={target:.2f}" +
                      ("" if not near else "  nearest: " +
                       ", ".join(f"{os.path.basename(e['path'])}={e['accuracy']:.2f}" for e in near)))
            else:
                records, meta = load_records(path)
                stats = length_stats(records)
                entry.update({"path": os.path.relpath(path, REPO),
                              "recomputed_accuracy": stats["accuracy"],
                              "scoring_field": meta.get("scoring_field", ""), **stats})
                if abs(stats["accuracy"] - target) > TOL:
                    entry["provenance"] = "unverified"
                    print(f"  UNVERIFIED {model} +{train} {eval_set} {arm}/{mode}: "
                          f"paper={target:.2f} file={stats['accuracy']:.2f}")
            cells[(model, train, eval_set, arm, mode)] = entry
    return cells


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def _mean(c):
    return c["all"]["mean_words"] if c.get("provenance") not in (None, "missing") else None


def _num(v):
    if v is None or math.isnan(v):
        return "--"
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


def _ratio(t, i):
    if t is None or i is None or i == 0:
        return None
    return t / i


def _ratio_str(r):
    if r is None:
        return "--"
    if r >= 100:
        return f"{r:,.0f}$\\times$"
    return f"{r:.2f}$\\times$"


def write_csv(cells):
    path = os.path.join(OUT_DIR, "table3_output_lengths.csv")
    fields = ["model", "train_set", "eval_set", "arm", "mode", "provenance",
              "paper_accuracy", "recomputed_accuracy", "n",
              "mean_words_all", "median_words_all", "sd_words_all",
              "n_correct", "mean_words_correct", "median_words_correct",
              "n_incorrect", "mean_words_incorrect", "median_words_incorrect",
              "scoring_field", "source_file"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for model, train, ev in ROWS:
            for arm in ("base", "dist"):
                for mode in ("text", "image"):
                    c = cells[(model, train, ev, arm, mode)]
                    row = {"model": model, "train_set": train, "eval_set": ev,
                           "arm": arm, "mode": mode, "provenance": c["provenance"],
                           "paper_accuracy": f"{c['paper_accuracy']:.2f}"}
                    if c["provenance"] != "missing":
                        a, cor, inc = c["all"], c["correct"], c["incorrect"]
                        row.update({
                            "recomputed_accuracy": f"{c['recomputed_accuracy']:.2f}",
                            "n": a["n"],
                            "mean_words_all": f"{a['mean_words']:.1f}",
                            "median_words_all": f"{a['median_words']:.1f}",
                            "sd_words_all": f"{a['sd_words']:.1f}",
                            "n_correct": cor["n"],
                            "mean_words_correct": f"{cor['mean_words']:.1f}" if cor["n"] else "",
                            "median_words_correct": f"{cor['median_words']:.1f}" if cor["n"] else "",
                            "n_incorrect": inc["n"],
                            "mean_words_incorrect": f"{inc['mean_words']:.1f}" if inc["n"] else "",
                            "median_words_incorrect": f"{inc['median_words']:.1f}" if inc["n"] else "",
                            "scoring_field": c["scoring_field"],
                            "source_file": c["path"]})
                    w.writerow(row)
    print(f"wrote {path}")


CAP_MEAN = (r"\textbf{Mean response length (words) before and after self-distillation}, in "
            r"the layout of \cref{tab:self_distill}. Each cell is the mean number of "
            r"whitespace-delimited tokens in the model's generation, computed over the same "
            r"responses that produced the corresponding accuracy in \cref{tab:self_distill}. "
            r"The final column is the text:image length ratio, baseline$\to$distilled: a "
            r"ratio near $1\times$ means the model reasons at the same length whether the "
            r"question arrives as text or as pixels. $^{\star}$MMMU-Pro uses its "
            r"\texttt{standard} / \texttt{vision} configurations for \TextCircle/\ImageCircle, "
            r"at the corrected scores. ``--'' = no archived file reproduces the printed accuracy.")

CAP_SPLIT = (r"\textbf{Mean response length (words) before and after self-distillation, "
             r"conditioned on correctness}, reported as \emph{correct\,/\,incorrect} in the "
             r"layout of \cref{tab:self_distill}. The length recovery in image mode is "
             r"present within both correct and incorrect responses, so it is not an artefact "
             r"of the distilled model simply being right more often.")


def _cells_for(cells, model, train, ev, formatter):
    out = []
    for arm in ("base", "dist"):
        for mode in ("text", "image"):
            out.append(formatter(cells[(model, train, ev, arm, mode)]))
    bt = _mean(cells[(model, train, ev, "base", "text")])
    bi = _mean(cells[(model, train, ev, "base", "image")])
    dt = _mean(cells[(model, train, ev, "dist", "text")])
    di = _mean(cells[(model, train, ev, "dist", "image")])
    out.append(f"{_ratio_str(_ratio(bt, bi))}${{\\to}}${_ratio_str(_ratio(dt, di))}")
    return out


def fmt_mean(c):
    if c["provenance"] == "missing":
        return "--"
    s = _num(c["all"]["mean_words"])
    return s + ("$^{\\dagger}$" if c["provenance"] == "unverified" else "")


def fmt_split(c):
    if c["provenance"] == "missing":
        return "--"
    cor, inc = c["correct"], c["incorrect"]
    a = _num(cor["mean_words"]) if cor["n"] else "--"
    b = _num(inc["mean_words"]) if inc["n"] else "--"
    return f"{a}\\,/\\,{b}" + ("$^{\\dagger}$" if c["provenance"] == "unverified" else "")


def latex_table(cells, formatter, caption, label):
    lines = [r"\begin{table*}[h]", r"\centering", r"\scriptsize",
             r"\setlength{\tabcolsep}{2.5pt}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{@{}l l cc cc c|l l cc cc c@{}}", r"\toprule",
             (r"& & \multicolumn{2}{c}{\textbf{Base}} & \multicolumn{2}{c}{\textbf{Distilled}} & "
              r"& & & \multicolumn{2}{c}{\textbf{Base}} & \multicolumn{2}{c}{\textbf{Distilled}} & \\"),
             r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){10-11} \cmidrule(lr){12-13}",
             (r"\textbf{Train} & \textbf{Eval} & \TextCircle & \ImageCircle & \TextCircle & "
              r"\ImageCircle & \makecell{\scriptsize\TextCircle\,:\,\ImageCircle} & \textbf{Train} & "
              r"\textbf{Eval} & \TextCircle & \ImageCircle & \TextCircle & \ImageCircle & "
              r"\makecell{\scriptsize\TextCircle\,:\,\ImageCircle} \\"),
             r"\midrule",
             (r"\multicolumn{7}{@{}c|}{\textbf{Qwen3-VL-8B}} & "
              r"\multicolumn{7}{c@{}}{\textbf{InternVL3-8B}} \\"),
             r"\midrule"]
    evals = ["GSM8K", "ARC", "MMLU", "MMMU-Pro"]
    for ti, train in enumerate(("GSM8K", "MMLU")):
        for ei, ev in enumerate(evals):
            label_ev = ev + r"$^{\star}$" if ev == "MMMU-Pro" else ev
            head = rf"\multirow{{4}}{{*}}{{{train}}}" if ei == 0 else ""
            left = _cells_for(cells, "Qwen3-VL-8B", train, ev, formatter)
            right = _cells_for(cells, "InternVL3-8B", train, ev, formatter)
            lines.append(f"{head} & {label_ev} & " + " & ".join(left) +
                         f" & {head} & {label_ev} & " + " & ".join(right) + r" \\")
        if ti == 0:
            lines += [r"\hdashline", r"\noalign{\vskip 2pt}"]
    lines += [r"\bottomrule", r"\end{tabular}%", r"}% end resizebox", r"\vspace{2mm}",
              rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def write_latex(cells):
    for name, body in (
        ("table3_output_lengths.tex",
         latex_table(cells, fmt_mean, CAP_MEAN, "tab:self_distill_output_length")),
        ("table3_lengths_by_correctness.tex",
         latex_table(cells, fmt_split, CAP_SPLIT, "tab:self_distill_length_by_correctness")),
    ):
        path = os.path.join(OUT_DIR, name)
        with open(path, "w") as fh:
            fh.write(body)
        print(f"wrote {path}")


def write_markdown(cells):
    lines = ["# Self-distillation output-length statistics (Table 3 layout)", "",
             "Mean response length in words. `T` = text / MMMU-Pro `standard`,",
             "`I` = image / MMMU-Pro `vision`. Every cell is computed from the file whose",
             "recomputed accuracy reproduces the corresponding accuracy in Table 3",
             "(MMMU-Pro at the corrected scores).", "",
             "| Model | Train | Eval | Base T | Base I | Dist T | Dist I | T:I base | T:I distilled |",
             "|---|---|---|---|---|---|---|---|---|"]
    for model, train, ev in ROWS:
        vals = {}
        for arm in ("base", "dist"):
            for mode in ("text", "image"):
                vals[(arm, mode)] = _mean(cells[(model, train, ev, arm, mode)])

        def s(v):
            return "—" if v is None or math.isnan(v) else f"{v:.1f}"

        rb = _ratio(vals[("base", "text")], vals[("base", "image")])
        rd = _ratio(vals[("dist", "text")], vals[("dist", "image")])
        lines.append(
            f"| {model} | {train} | {ev} | " +
            " | ".join(s(vals[k]) for k in (("base", "text"), ("base", "image"),
                                            ("dist", "text"), ("dist", "image"))) +
            f" | {'—' if rb is None else f'{rb:.2f}×'} | {'—' if rd is None else f'{rd:.2f}×'} |")

    lines += ["", "## Conditioned on correctness (mean words, correct / incorrect)", "",
              "| Model | Train | Eval | Base T | Base I | Dist T | Dist I |", "|---|---|---|---|---|---|---|"]
    for model, train, ev in ROWS:
        cs = []
        for arm in ("base", "dist"):
            for mode in ("text", "image"):
                c = cells[(model, train, ev, arm, mode)]
                if c["provenance"] == "missing":
                    cs.append("—")
                    continue
                cor, inc = c["correct"], c["incorrect"]
                cs.append(f"{cor['mean_words']:.0f} / {inc['mean_words']:.0f}"
                          if cor["n"] and inc["n"] else
                          f"{c['all']['mean_words']:.0f}")
        lines.append(f"| {model} | {train} | {ev} | " + " | ".join(cs) + " |")
    lines.append("")

    path = os.path.join(OUT_DIR, "table3_output_lengths.md")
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
