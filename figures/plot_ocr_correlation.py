#!/usr/bin/env python3
"""Regenerate the OCR-quality figures (``output/figures/accuracy_vs_{cer,wer}.pdf``).

Per-pair WER / CER values are computed from the OCR-2P transcriptions:

* hypothesis = ``extracted_text`` (the first-pass transcription), reference =
  ``ocr_gold`` (the text that was rendered), per record in
  ``VSLM_output/v2_ocr_2p/v2_{dataset}_{model}_ocr_2p.json``;
* both sides are normalised before scoring: the answer-format instruction
  sentence is dropped (the gold string puts it after the options, the rendered
  image puts it after the question, so keeping it measures layout rather than
  recognition), ``<answer>...</answer>`` spans are dropped (some models already
  answer during the transcription pass), and whitespace is collapsed;
* WER / CER are corpus-level: total word / character edit distance over total
  reference words / characters for the pair.

Accuracy on the y-axis is the printed ``OCR-2P`` cell (``paper_values.TABLE1``), so
the figure follows Table 1 automatically if those cells change.

Pairs: the six models with ``ocr_gold`` in their OCR-2P files (InternVL3.5-8B has
none) x ARC, GSM8K, HumanEval, MMLU, minus HumanEval / Pixtral-12B, whose OCR-2P
run is empty (every response is ``NO_IMAGE``) -- 23 pairs, as in the original
figure.

Needs ``rapidfuzz`` and ``matplotlib``::

    python figures/plot_ocr_correlation.py

Outputs:
    output/figures/accuracy_vs_cer.pdf
    output/figures/accuracy_vs_wer.pdf
    output/analysis/ocr2p_wer_cer.csv
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

from paper_values import TABLE1  # noqa: E402

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
REPO = str(DATA_DIR)
OCR2P_DIR = os.path.join(REPO, "VSLM_output", "v2_ocr_2p")
OUT_CSV = os.path.join(ANALYSIS_DIR, "ocr2p_wer_cer.csv")
OUT_PDF = os.path.join(FIGURES_DIR, "accuracy_vs_{metric}.pdf")

# on-disk token -> (canonical model name, point label)
MODELS = {
    "gpt52":    ("GPT-5.2",        "GPT-5.2"),
    "internlm": ("InternVL3-8B",   "InternVL3"),
    "pixtral":  ("Pixtral-12B",    "Pixtral"),
    "qwen7b":   ("Qwen2.5-7B-VL",  "Qwen2.5-7B"),
    "qwen32b":  ("Qwen2.5-32B-VL", "Qwen2.5-32B"),
    "qwen3_8b": ("Qwen3-VL-8B",    "Qwen3-VL"),
}
# on-disk token -> (dataset, marker, colour); colours as in the original figure
DATASETS = {
    "arc":       ("ARC",       "o", "#4C72B0"),
    "gsm8k":     ("GSM8K",     "s", "#DD8452"),
    "humaneval": ("HumanEval", "^", "#55A868"),
    "mmlu":      ("MMLU",      "D", "#C44E52"),
}
SKIP = {("HumanEval", "Pixtral-12B")}  # NO_IMAGE run

INSTRUCTION = re.compile(r"Enclose only the final answer.*?inside the tags\.?", re.S | re.I)
ANSWER_SPAN = re.compile(r"<answer>.*?(?:</answer>|$)", re.S | re.I)


def normalise(text):
    text = ANSWER_SPAN.sub(" ", INSTRUCTION.sub(" ", str(text or "")))
    return re.sub(r"\s+", " ", text).strip()


def error_rates(path):
    with open(path) as fh:
        blob = json.load(fh)
    word_err = n_words = char_err = n_chars = n = 0
    for rec in blob.get("results") or blob.get("predictions"):
        ref = normalise(rec.get("ocr_gold"))
        if not ref:
            continue
        hyp = normalise(rec.get("extracted_text"))
        word_err += Levenshtein.distance(hyp.split(), ref.split())
        n_words += len(ref.split())
        char_err += Levenshtein.distance(hyp, ref)
        n_chars += len(ref)
        n += 1
    return word_err / n_words, char_err / n_chars, n


def collect():
    rows = []
    for ds_token, (dataset, _marker, _colour) in DATASETS.items():
        for m_token, (model, _label) in MODELS.items():
            if (dataset, model) in SKIP:
                continue
            path = os.path.join(OCR2P_DIR, f"v2_{ds_token}_{m_token}_ocr_2p.json")
            wer, cer, n = error_rates(path)
            rows.append({"dataset": dataset, "model": model, "n": n, "wer": wer, "cer": cer,
                         "accuracy": TABLE1[dataset][model]["ocr_2p"],
                         "source_file": path})
    return rows


def write_csv(rows):
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "model", "n", "wer", "cer", "ocr2p_accuracy", "source_file"])
        for r in rows:
            w.writerow([r["dataset"], r["model"], r["n"], f"{r['wer']:.4f}", f"{r['cer']:.4f}",
                        f"{r['accuracy']:.2f}", r["source_file"]])
    print(f"wrote {OUT_CSV}")


def place_labels(ax, points):
    """Greedy label placement: per point, the first offset that overlaps no placed label."""
    offsets = [(4, 4, "left"), (4, -10, "left"), (-4, 4, "right"), (-4, -10, "right"),
               (4, 13, "left"), (4, -19, "left"), (-4, 13, "right"), (-4, -19, "right")]
    renderer = ax.figure.canvas.get_renderer()
    # start from the markers themselves so labels do not cover points
    placed = []
    for px, py, _text in points:
        cx, cy = ax.transData.transform((px, py))
        placed.append(Bbox.from_extents(cx - 5, cy - 5, cx + 5, cy + 5))
    for px, py, text in sorted(points, key=lambda p: -p[1]):
        best = None
        for dx, dy, ha in offsets:
            ann = ax.annotate(text, (px, py), xytext=(dx, dy), textcoords="offset points",
                              fontsize=7, ha=ha)
            box = ann.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(box.overlaps(b) for b in placed):
                best = (ann, box)
                break
            ann.remove()
        if best is None:  # everything collides: fall back to the default spot
            ann = ax.annotate(text, (px, py), xytext=offsets[0][:2], textcoords="offset points",
                              fontsize=7)
            best = (ann, ann.get_window_extent(renderer))
        placed.append(best[1])


def plot(rows, metric):
    x = np.array([r[metric] for r in rows])
    y = np.array([r["accuracy"] / 100.0 for r in rows])
    r_val = float(np.corrcoef(x, y)[0, 1])

    fig, ax = plt.subplots(figsize=(7.7, 5.4))
    labels = {model: label for model, label in MODELS.values()}
    for ds_token, (dataset, marker, colour) in DATASETS.items():
        pts = [(r[metric], r["accuracy"] / 100.0) for r in rows if r["dataset"] == dataset]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker=marker, s=70, color=colour,
                   edgecolors="white", linewidths=0.6, label=dataset, zorder=3)
    ax.set_ylim(-0.05, 1.05)
    place_labels(ax, [(r[metric], r["accuracy"] / 100.0, labels[r["model"]]) for r in rows])
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 2)
    ax.plot(xs, slope * xs + intercept, color="grey", linestyle="--", linewidth=1, zorder=2)

    ax.set_xlabel(metric.upper(), fontsize=13)
    ax.set_ylabel("Task Accuracy (OCR-2P)", fontsize=13)
    ax.set_title(f"Task Accuracy v.s. {metric.upper()}  (r = {r_val:.3f})", fontsize=14)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend(title="Dataset", loc="lower center")
    fig.tight_layout()
    path = OUT_PDF.format(metric=metric)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}  (n = {len(rows)}, r = {r_val:+.3f})")


def main():
    rows = collect()
    write_csv(rows)
    for metric in ("cer", "wer"):
        plot(rows, metric)


if __name__ == "__main__":
    main()
