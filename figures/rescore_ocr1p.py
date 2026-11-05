#!/usr/bin/env python3
"""Re-score the OCR-1P column of Table 1 on the *last* ``<answer>`` span (and fix two related OCR problems).

In OCR-1P the rendered image contains the answer-format instruction ("Enclose only
the final answer within <answer> and </answer> ..."), so a faithful transcription
puts the literal span ``<answer> and </answer>`` into the response before the
model's real answer.  The scorer behind most open-model files took the *first*
span, i.e. the echoed word "and" .  The
GPT-5.2 files were already scored on the last span.

This script applies one explicit scorer to every file and reports, per cell:

* ``reported``   -- the value printed in Table 1 (``paper_values.TABLE1``);
* ``stored``     -- accuracy from the file's own correctness field;
* ``first_span`` -- this scorer on the first span (sanity check vs. ``stored``);
* ``last_span``  -- this scorer on the last span (the re-score);
* ``last_span_strict`` -- last span, strict: multiple choice must give the letter
  (no option-text matching) and a GSM8K span must be just the number.

``last_span - first_span`` isolates the effect of span choice under one scorer.

Scorer:

* multiple choice (ARC, MMLU): the span is correct if it starts with the gold
  letter (``D``, ``(D)``, ``D.``, ``D)``) or equals the gold option's text.  Gold
  keys stored as integers are 0-based.  Option texts are taken from the GPT-5.2
  file of the same benchmark, which lists the same items in the same order
  (verified per record on the gold key);
* GSM8K: last number in the span equals the gold number.  Some models (notably
  InternVL3-8B) wrap their whole solution in the final span; this credits them if
  the solution ends on the right number, while ``last_span_strict`` does not;
* a response with no span is scored on its whole text only if that text is a bare
  option letter (the Qwen2.5-32B ``ocr_v1`` files answer this way); otherwise it is
  wrong.

Not covered: GPQA (its OCR-1P prompt asks for ``{X}``, no ``<answer>`` tags, so the
echo cannot occur).

Two further problems behind the same columns are fixed here as well:

* **HumanEval.** The OCR-1P files of five open models, and the OCR-2P files of
  InternVL3-8B and Qwen3-VL-8B, were never run against the unit tests: every
  ``is_correct`` is False although most responses contain correct code.  They are
  executed here (code = last non-empty ``<answer>`` span, else the last fenced
  block; program = HumanEval prompt + code + the official ``check``).  Cells that
  already have an execution-based score (GPT-5.2, InternVL3.5-8B) are left alone,
  and so is Pixtral-12B OCR-2P, whose run is empty (every response ``NO_IMAGE``).
* **ARC OCR-2P, gold index 0.** Where the key is stored as the integer ``0``, the
  original scorer never credited a correct ``A``.  The affected files are
  re-scored with the scorer above.  Pixtral-12B is left alone: its responses carry
  several spans and no rule reproduces its stored score, so the right value is
  unclear.

The cells actually changed in the paper use ``last_span`` (lenient), the same
convention as the rest of Table 1, whose ``lenient_correct`` scores also accept
option texts and untagged answers.

Outputs (output/analysis/):
    ocr1p_rescore.csv
    ocr1p_rescore.md
    ocr_rescore_cells.csv   -- every Table 1 / S3 / HumanEval-table cell that changes
"""

from __future__ import annotations

import ast
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paper_values import TABLE1  # noqa: E402

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
REPO = str(DATA_DIR)
OCR_DIR = os.path.join(REPO, "VSLM_output", "v2_ocr_1p")
OCR2P_DIR = os.path.join(REPO, "VSLM_output", "v2_ocr_2p")
HUMANEVAL_DIR = os.path.join(REPO, "VSLM_output", "v2_humaneval_complete")
OUT_DIR = str(ANALYSIS_DIR)

DATASETS = {"arc": "ARC", "gsm8k": "GSM8K", "mmlu": "MMLU"}
# on-disk token -> canonical model name; Qwen2.5-32B ARC/MMLU only exist as ocr_v1
FILES = {
    "GPT-5.2":        "v2_{ds}_gpt52_ocr_1p.json",
    "InternVL3-8B":   "v2_{ds}_internlm_ocr_1p.json",
    "InternVL3.5-8B": "v2_{ds}_internvl358b_ocr_1p.json",
    "Pixtral-12B":    "v2_{ds}_pixtral_ocr_1p.json",
    "Qwen2.5-7B-VL":  "v2_{ds}_qwen7b_ocr_1p.json",
    "Qwen2.5-32B-VL": "v2_{ds}_qwen32b_ocr_1p.json",
    "Qwen3-VL-8B":    "v2_{ds}_qwen3_8b_ocr_1p.json",
}
OCR_V1_FALLBACK = "v2_{ds}_qwen32b_ocr_v1.json"

SPAN = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
LETTER = re.compile(r"^\(?([A-J])\)?(?:[\s.):]|$)")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def load_records(path):
    with open(path) as fh:
        blob = json.load(fh)
    return blob.get("results") or blob.get("predictions")


def response_of(rec):
    return rec.get("raw_response") or rec.get("response") or ""


def stored_correct(rec):
    for key in ("is_correct", "correct"):
        if key in rec:
            return str(rec[key]) == "True"
    raise KeyError("no correctness field")


def gold_letter(gt):
    g = str(gt).strip().upper()
    return chr(65 + int(g)) if g.isdigit() else g


def norm_text(s):
    return re.sub(r"\s+", " ", str(s)).strip().rstrip(".").lower()


def choices_of(rec):
    raw = rec.get("choices")
    if not raw or raw == "[]":
        return None
    try:
        return ast.literal_eval(raw) if isinstance(raw, str) else list(raw)
    except (ValueError, SyntaxError):
        return None


def mc_correct(answer, gt, choices, allow_text=True):
    letter = gold_letter(gt)
    m = LETTER.match(answer.strip().upper())
    if m:
        return m.group(1) == letter
    if allow_text and choices:
        idx = ord(letter) - 65
        return 0 <= idx < len(choices) and norm_text(answer) == norm_text(choices[idx])
    return False


def gsm8k_correct(answer, gt, strict=False):
    if strict:
        s = re.sub(r"\\boxed\{(.*)\}", r"\1", answer.strip())
        s = s.replace("\\$", "").replace("$", "").replace(",", "").strip().rstrip(".%")
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", s):
            return False
    a = NUMBER.findall(answer.replace(",", "").replace("$", ""))
    g = NUMBER.findall(str(gt).replace(",", ""))
    return bool(a) and bool(g) and abs(float(a[-1]) - float(g[-1])) < 1e-6


def pick_answer(response, which):
    spans = SPAN.findall(response)
    if spans:
        return spans[0] if which == "first" else spans[-1]
    bare = response.strip()
    return bare if LETTER.match(bare.upper()) and len(bare) <= 4 else None


def score(rec, ds, which, choices, strict=False):
    answer = pick_answer(response_of(rec), which)
    if answer is None:
        return False
    if ds == "gsm8k":
        return gsm8k_correct(answer, rec["ground_truth"], strict)
    return mc_correct(answer, rec["ground_truth"], choices, allow_text=not strict)


def reference_choices(ds):
    """Option lists by position, from the GPT-5.2 file (the only one that stores them for every benchmark)."""
    if ds == "gsm8k":
        return None
    recs = load_records(os.path.join(OCR_DIR, FILES["GPT-5.2"].format(ds=ds)))
    return [(gold_letter(r["ground_truth"]), choices_of(r)) for r in recs]


def resolve(model, ds):
    path = os.path.join(OCR_DIR, FILES[model].format(ds=ds))
    if os.path.exists(path):
        return path
    path = os.path.join(OCR_DIR, OCR_V1_FALLBACK.format(ds=ds))
    return path if model == "Qwen2.5-32B-VL" and os.path.exists(path) else None


def pct(k, n):
    return 100.0 * k / n


def rescore():
    rows = []
    for ds, dataset in DATASETS.items():
        ref = reference_choices(ds)
        for model in FILES:
            path = resolve(model, ds)
            if path is None:
                print(f"  MISSING {dataset} / {model}")
                continue
            recs = load_records(path)
            if ref is not None and len(ref) != len(recs):
                raise SystemExit(f"{path}: {len(recs)} records vs {len(ref)} in the reference")
            n = len(recs)
            counts = {"stored": 0, "first": 0, "last": 0, "last_strict": 0,
                      "multi_span": 0, "first_is_and": 0}
            for i, rec in enumerate(recs):
                choices = None
                if ref is not None:
                    ref_gold, choices = ref[i]
                    if ref_gold != gold_letter(rec["ground_truth"]):
                        raise SystemExit(f"{path}: record {i} does not align with the reference")
                spans = SPAN.findall(response_of(rec))
                counts["multi_span"] += len(spans) > 1
                counts["first_is_and"] += bool(spans) and spans[0].strip().lower() == "and"
                counts["stored"] += stored_correct(rec)
                counts["first"] += score(rec, ds, "first", choices)
                counts["last"] += score(rec, ds, "last", choices)
                counts["last_strict"] += score(rec, ds, "last", choices, strict=True)
            rows.append({
                "dataset": dataset, "model": model, "n": n,
                "reported": TABLE1[dataset][model]["ocr_1p"],
                "stored": pct(counts["stored"], n),
                "first_span": pct(counts["first"], n),
                "last_span": pct(counts["last"], n),
                "last_span_strict": pct(counts["last_strict"], n),
                "multi_span_share": pct(counts["multi_span"], n),
                "first_span_is_and_share": pct(counts["first_is_and"], n),
                "source_file": os.path.relpath(path, REPO),
            })
    return rows


def write_csv(rows):
    path = os.path.join(OUT_DIR, "ocr1p_rescore.csv")
    cols = ["dataset", "model", "n", "reported", "stored", "first_span", "last_span",
            "last_span_strict", "multi_span_share", "first_span_is_and_share",
            "source_file"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([f"{r[c]:.2f}" if isinstance(r[c], float) else r[c] for c in cols])
    print(f"wrote {path}")


def write_markdown(rows):
    lines = [
        "# OCR-1P re-scored on the last `<answer>` span",
        "",
        "Generated by `figures/rescore_ocr1p.py`; see its docstring for the scorer.",
        "`reported` = Table 1; `stored` = the file's own correctness field;",
        "`first`/`last` = this script's scorer on the first/last span;",
        "`last (strict)` = last span; letter only for multiple choice, bare number for GSM8K;",
        "`'and' first` = share of responses whose first span is the echoed word \"and\".",
        "",
        "| Dataset | Model | reported | stored | first | last | last (strict) | Δ last−reported | 'and' first | source |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['reported']:.2f} | {r['stored']:.2f} | "
            f"{r['first_span']:.2f} | {r['last_span']:.2f} | {r['last_span_strict']:.2f} | "
            f"{r['last_span'] - r['reported']:+.2f} | {r['first_span_is_and_share']:.1f}% | "
            f"`{os.path.basename(r['source_file'])}` |")
    lines.append("")
    path = os.path.join(OUT_DIR, "ocr1p_rescore.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
# HumanEval: execute the code
# ---------------------------------------------------------------------------

# (column, model) -> file of the cells that were never execution-scored
HUMANEVAL_UNSCORED = {
    ("ocr_1p", "InternVL3-8B"):   "v2_ocr_1p/v2_humaneval_internlm_ocr_1p.json",
    ("ocr_1p", "Pixtral-12B"):    "v2_ocr_1p/v2_humaneval_pixtral_ocr_1p.json",
    ("ocr_1p", "Qwen2.5-7B-VL"):  "v2_ocr_1p/v2_humaneval_qwen7b_ocr_1p.json",
    ("ocr_1p", "Qwen2.5-32B-VL"): "v2_ocr_1p/v2_humaneval_qwen32b_ocr_1p.json",
    ("ocr_1p", "Qwen3-VL-8B"):    "v2_ocr_1p/v2_humaneval_qwen3_8b_ocr_1p.json",
    ("ocr_2p", "InternVL3-8B"):   "v2_ocr_2p/v2_humaneval_internlm_ocr_2p.json",
    ("ocr_2p", "Qwen3-VL-8B"):    "v2_ocr_2p/v2_humaneval_qwen3_8b_ocr_2p.json",
}
FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def _metadata(rec):
    md = rec.get("metadata") or {}
    return md if isinstance(md, dict) else ast.literal_eval(md)


def humaneval_tasks():
    """``task_id -> (prompt, test, entry_point)``; tests and prompts as stored with the evals."""
    tests = {}
    for rec in load_records(os.path.join(HUMANEVAL_DIR, "humaneval_pixtral_image_evaluated.json")):
        md = _metadata(rec)
        tests[md["task_id"]] = (md["test"], md["entry_point"])
    tasks = {}
    for rec in load_records(os.path.join(HUMANEVAL_DIR, "humaneval_internlm_text_evaluated.json")):
        tid = _metadata(rec)["task_id"]
        tasks[tid] = (rec["question"],) + tests[tid]
    return tasks


def extract_code(response):
    spans = [sp for sp in SPAN.findall(response) if sp.strip()]
    if spans:
        m = FENCE.search(spans[-1])
        return m.group(1) if m else spans[-1].replace("```python", "").replace("```", "")
    blocks = FENCE.findall(response)
    return blocks[-1] if blocks else response


def run_program(program, timeout=10):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "prog.py")
        with open(path, "w") as fh:
            fh.write(program)
        try:
            return subprocess.run([sys.executable, "-I", path], cwd=tmp, capture_output=True,
                                  timeout=timeout).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def humaneval_pass_rate(path, tasks):
    programs = []
    for rec in load_records(path):
        md = _metadata(rec)
        tid = (md.get("task_id") or rec.get("task_id")
               or f"HumanEval/{rec.get('sample_idx', rec.get('idx'))}")
        prompt, test, entry = tasks[tid]
        code = extract_code(response_of(rec))
        programs.append(f"{prompt}\n\n{code}\n\n{test}\n\ncheck({entry})\n")
    with ThreadPoolExecutor(8) as ex:
        passed = list(ex.map(run_program, programs))
    return pct(sum(passed), len(passed))


# ---------------------------------------------------------------------------
# ARC OCR-2P: gold index 0
# ---------------------------------------------------------------------------

ARC_OCR2P_INDEX0 = {
    "InternVL3-8B":   "v2_arc_internlm_ocr_2p.json",
    "InternVL3.5-8B": "v2_arc_internvl358b_ocr_2p.json",
    "Qwen2.5-7B-VL":  "v2_arc_qwen7b_ocr_2p.json",
    "Qwen3-VL-8B":    "v2_arc_qwen3_8b_ocr_2p.json",
}


def arc_ocr2p_accuracy(path, ref):
    recs = load_records(path)
    if len(recs) != len(ref):
        raise SystemExit(f"{path}: {len(recs)} records vs {len(ref)} in the reference")
    return pct(sum(score(rec, "arc", "last", ref[i][1]) for i, rec in enumerate(recs)), len(recs))


# ---------------------------------------------------------------------------
# cells that change in the paper
# ---------------------------------------------------------------------------


def changed_cells(rows):
    """``[(dataset, model, column, old, new, source)]`` for every cell the paper updates."""
    cells = []
    for r in rows:
        # GPT-5.2 was already last-span scored; Qwen2.5-32B ARC/MMLU (ocr_v1) answer untagged
        if r["model"] == "GPT-5.2" or "ocr_v1" in r["source_file"]:
            continue
        cells.append((r["dataset"], r["model"], "ocr_1p", r["reported"], r["last_span"],
                      r["source_file"]))
    tasks = humaneval_tasks()
    for (column, model), rel in HUMANEVAL_UNSCORED.items():
        path = os.path.join(REPO, "VSLM_output", rel)
        cells.append(("HumanEval", model, column, TABLE1["HumanEval"][model][column],
                      humaneval_pass_rate(path, tasks), os.path.relpath(path, REPO)))
    ref = reference_choices("arc")
    for model, name in ARC_OCR2P_INDEX0.items():
        path = os.path.join(OCR2P_DIR, name)
        cells.append(("ARC", model, "ocr_2p", TABLE1["ARC"][model]["ocr_2p"],
                      arc_ocr2p_accuracy(path, ref), os.path.relpath(path, REPO)))
    return cells


def write_cells(cells):
    path = os.path.join(OUT_DIR, "ocr_rescore_cells.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "model", "column", "printed", "rescored", "source_file"])
        for ds, model, column, old, new, src in cells:
            w.writerow([ds, model, column, f"{old:.2f}", f"{new:.2f}", src])
            print(f"  {ds:<9} {model:<15} {column}  {old:6.2f} -> {new:6.2f}")
    print(f"wrote {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = rescore()
    write_csv(rows)
    write_markdown(rows)
    write_cells(changed_cells(rows))


if __name__ == "__main__":
    main()
