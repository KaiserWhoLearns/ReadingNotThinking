#!/usr/bin/env python3
"""Update SQuAD from per-question results and paginate the full-results table.

Preserves the archived QASPER blocks, correcting the documented column swaps;
the five Table-2 subset accuracy rows are copied from the manuscript itself.
The known F1 value copied into a QASPER accuracy cell is left unavailable.
"""
import csv
import json
import re
from pathlib import Path
from statistics import mean

from paper_values import TABLE1
from common import DATASETS, MODELS

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
ROOT = DATA_DIR
OUT = ANALYSIS_DIR
SQUAD = ROOT / "VSLM_output/complete_results/SQuAD"
TOKENS = [("internvl3_5", "InternVL3.5-8B"), ("qwen3_8b", "Qwen3-VL-8B"),
          ("qwen_32b", "Qwen2.5-32B-VL"), ("qwen_7b", "Qwen2.5-7B-VL"),
          ("internvl", "InternVL3-8B"), ("pixtral", "Pixtral-12B"), ("gpt", "GPT-5.2")]
MODES = ["pure_text", "instr_img", "pure_img", "ocr1", "ocr2", "rendered_pure_img", "rendered_instr_img"]


def squad_results():
    cells = {}
    # Prefer the organized archive; the earlier five models live in output/.
    paths = sorted((SQUAD / "all_qa_results").glob("*/*/*gpt_eval.json")) + sorted((SQUAD / "output").glob("*/*gpt_eval.json"))
    for path in paths:
        name = path.parent.name.lower()
        model = next((model for token, model in TOKENS if token in name), None)
        if path.parent.parent.name in MODES:
            mode = path.parent.parent.name
        else:
            mode = next((m for m in MODES if m in name.replace("intr_img", "instr_img")), None)
        if model is None or mode is None or (model, mode) in cells:
            continue
        blob = json.loads(path.read_text())
        rows = [r for c in blob["context_results"] for r in c["results"]]
        assert len(rows) == 100 and len({r["question_id"] for r in rows}) == 100
        cells[model, mode] = {"accuracy": 100 * mean(r["gpt_score"] for r in rows),
                              "f1": 100 * mean(r["f1_score"] for r in rows),
                              "source": str(path.relative_to(ROOT)),
                              "ids": {r["question_id"] for r in rows}}
    assert len(cells) == 49, (len(cells), set((m, c) for m in MODELS for c in MODES) - cells.keys())
    assert all(c["ids"] == next(iter(cells.values()))["ids"] for c in cells.values())
    with (OUT / "squad_cells.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "mode", "n", "accuracy", "f1", "source_file"])
        for (m, mode), c in cells.items():
            w.writerow([m, mode, 100, f"{c['accuracy']:.2f}", f"{c['f1']:.2f}", c["source"]])
    return cells


def main_subset():
    content = (TABLES_DIR / "qasper_result.tex").read_text().split("\\midrule")[1]
    out = {}
    for line in content.splitlines():
        cols = [s.strip() for s in line.split("&")]
        if len(cols) != 7:
            continue
        model = cols[1]
        values = []
        for col in cols[2:]:
            nums = re.findall(r"\d+\.\d+", col)
            values.append(nums[-1] if nums else "--")
        # Table 2 puts OCR-2P before OCR-1P.
        out[model] = values[:3] + [values[4], values[3]] + ["--", "--"]
    assert len(out) == 5
    return out


def legacy_qasper():
    cache = Path(__file__).resolve().parent / "data/qasper_legacy.json"
    if cache.exists():
        return json.loads(cache.read_text())
    text = (TABLES_DIR / "full_six_dataset_table.tex").read_text()
    sections = {}
    for title, start, end in [("Full", "QASPER (Full)", "QASPER (Vis. Subset)"),
                              ("Subset", "QASPER (Vis. Subset)", "SQuAD")]:
        part = text.split(f"% ===================== {start} =====================")[1].split(f"% ===================== {end} =====================")[0]
        rows = re.findall(r"(GPT-5|InternVL3-8B|Pixtral-12B|Qwen2\.5-32B-VL-IT|Qwen2\.5-7B-VL-IT)\s*&\s*([^\\]+)\\\\", part)
        assert len(rows) == 10, (title, len(rows))
        sections[title] = []
        for i, (model, raw) in enumerate(rows):
            values = [v.strip().replace("-", "--") if v.strip() == "-" else v.strip() for v in raw.split("&")]
            assert len(values) == 7
            # Historical spreadsheet order: T, natural TI/I, OCR2/1, rendered TI/I.
            values[3], values[4] = values[4], values[3]
            values[5], values[6] = values[6], values[5]
            model = model.replace("-IT", "").replace("GPT-5", "GPT-5.2")
            if title == "Subset" and i >= 5 and model == "Qwen2.5-7B-VL":
                values[6] = "--"  # 24.26 was copied from the F1 row, not an accuracy.
            sections[title].append({"model": model, "metric": "F1" if i < 5 else "Acc.", "values": values})
    cache.write_text(json.dumps(sections, indent=2))
    return sections


def main():
    legacy = legacy_qasper()
    squad = squad_results()
    subset = main_subset()
    header = r"Model & Text & \makecell{Natural\\Instr.+Img.} & \makecell{Natural\\Pure Img.} & OCR-1P & OCR-2P & \makecell{Rendered\\Pure Img.} & \makecell{Rendered\\Instr.+Img.} \\"
    lines = [r"% Generated by figures/build_full_results.py.", r"\begingroup", r"\footnotesize",
             r"\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}lrrrrrrr@{}}",
             r"\caption{Performance across input modalities on all seven datasets. Values are percentages; definitions and provenance are discussed in Appendix~\ref{app:natural_rendered}.}\label{app:tab:fulltable}\label{tab:full_table_results}\\",
             r"\toprule", header, r"\midrule", r"\endfirsthead",
             r"\multicolumn{8}{l}{\tablename\ \thetable\ (continued)}\\", r"\toprule", header,
             r"\midrule", r"\endhead", r"\midrule", r"\multicolumn{8}{r}{Continued on next page}\\",
             r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    def group(name):
        lines.append(r"\multicolumn{8}{@{}l}{\textbf{" + name + r"}}\\*")
    def row(model, values):
        lines.append(model + " & " + " & ".join(values) + r" \\")
    for ds in DATASETS:
        group(ds + (" (pass@1)" if ds == "HumanEval" else " (accuracy)"))
        for model in MODELS:
            c = TABLE1[ds][model]
            row(model, [f"{c['text']:.2f}", "--", "--", f"{c['ocr_1p']:.2f}", f"{c['ocr_2p']:.2f}", f"{c['image']:.2f}", f"{c['mixed']:.2f}"])
        lines.append(r"\midrule")
    for title in ("Full", "Subset"):
        for metric in ("F1", "Acc."):
            group(f"QASPER ({'full archive' if title == 'Full' else 'Table 2 subset'}), {metric}")
            rows = [dict(r, values=list(r["values"])) for r in legacy[title] if r["metric"] == metric]
            if title == "Subset" and metric == "Acc.":
                by = {r["model"]: r for r in rows}
                for model, values in subset.items():
                    if model in by:
                        by[model]["values"][:5] = values[:5]
                    else:
                        rows.append({"model": model, "values": values})
            for r in rows:
                row(r["model"], r["values"])
            lines.append(r"\midrule")
    for metric, key in (("F1", "f1"), ("accuracy", "accuracy")):
        group("SQuAD v2 (100 matched questions), " + metric)
        for model in MODELS:
            row(model, [f"{squad[model,mode][key]:.2f}" for mode in MODES])
        if metric == "F1": lines.append(r"\midrule")
    lines += [r"\end{longtable}", r"\endgroup"]
    (TABLES_DIR / "full_six_dataset_table.tex").write_text("\n".join(lines) + "\n")
    # Keep the main SQuAD accuracy rows consistent with the per-question archive.
    path = TABLES_DIR / "qasper_result.tex"
    before, squad_tex = path.read_text().split(r"\multirow{6}{*}{\textbf{SQuAD v2}}", 1)
    def replace_row(match):
        prefix, model, rest = match.groups()
        vals = [squad[model,mode]["accuracy"] for mode in ["pure_text", "instr_img", "pure_img", "ocr2", "ocr1"]]
        cells = [f"{vals[0]:.2f}"]
        for value in vals[1:]:
            diff = vals[0] - value
            intensity = max(5, min(55, round(5 + abs(diff) / 60 * 50)))
            color = "blue" if diff > 0 else "red"
            cells.append(r"\cellcolor{" + f"{color}!{intensity}" + "}{" + f"{value:.2f}" + "}")
        return prefix + model + " & " + " & ".join(cells) + r" \\"
    squad_tex = re.sub(r"(^\s*&\s*)([^&\n]+?)\s*&\s*(.*?\\\\)", replace_row, squad_tex, flags=re.M)
    path.write_text(before + r"\multirow{6}{*}{\textbf{SQuAD v2}}" + squad_tex)
    print('Wrote paginated full-results table and reconciled main SQuAD accuracies.')


if __name__ == "__main__":
    main()
