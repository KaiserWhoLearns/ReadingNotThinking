#!/usr/bin/env python3
"""Accuracies as printed in the paper, used to pin each length cell to the file
that actually produced the published number.

Table 1  -> figures/tables/overall_perf.tex   (MMLU, ARC, GPQA, GSM8K)
Table 6  -> figures/tables/humaneval_table.tex (HumanEval, appendix)
Table 3  -> figures/tables/self_distill_result.tex

Two Table-1 cells were corrected from earlier drafts:
  ARC / GPT-5.2 / Pure Text   97.70 -> 96.25 (97.70 is the OCR-1P cell, printed twice)
  GPQA / Qwen2.5-7B-VL / OCR-1P 27.90 -> 29.02
"""

# dataset -> model -> {mode: printed accuracy}
TABLE1 = {
    "MMLU": {
        "GPT-5.2":        {"text": 92.33, "mixed": 91.06, "image": 90.93, "ocr_1p": 86.54, "ocr_2p": 86.72},
        "InternVL3-8B":   {"text": 59.83, "mixed": 69.09, "image": 33.93, "ocr_1p": 60.40,  "ocr_2p": 71.86},
        "InternVL3.5-8B": {"text": 63.97, "mixed": 63.70, "image": 62.27, "ocr_1p": 77.65, "ocr_2p": 80.75},
        "Pixtral-12B":    {"text": 37.89, "mixed": 41.60, "image": 42.76, "ocr_1p": 49.54,  "ocr_2p": 44.25},
        "Qwen2.5-7B-VL":  {"text": 67.80, "mixed": 67.97, "image": 67.36, "ocr_1p": 65.46, "ocr_2p": 67.08},
        "Qwen2.5-32B-VL": {"text": 78.34, "mixed": 75.47, "image": 73.79, "ocr_1p": 76.55, "ocr_2p": 80.38},
        "Qwen3-VL-8B":    {"text": 78.44, "mixed": 72.29, "image": 71.01, "ocr_1p": 72.98, "ocr_2p": 73.61},
    },
    "ARC": {
        "GPT-5.2":        {"text": 96.25, "mixed": 92.24, "image": 95.48, "ocr_1p": 97.70, "ocr_2p": 97.18},
        "InternVL3-8B":   {"text": 92.24, "mixed": 91.30, "image": 90.27, "ocr_1p": 86.26,  "ocr_2p": 90.53},
        "InternVL3.5-8B": {"text": 92.66, "mixed": 92.41, "image": 92.66, "ocr_1p": 93.26, "ocr_2p": 93.52},
        "Pixtral-12B":    {"text": 84.64, "mixed": 71.25, "image": 61.77, "ocr_1p": 72.10,  "ocr_2p": 38.74},
        "Qwen2.5-7B-VL":  {"text": 87.20, "mixed": 85.92, "image": 89.42, "ocr_1p": 87.71, "ocr_2p": 86.35},
        "Qwen2.5-32B-VL": {"text": 93.09, "mixed": 91.30, "image": 90.02, "ocr_1p": 94.62, "ocr_2p": 94.37},
        "Qwen3-VL-8B":    {"text": 91.72, "mixed": 91.38, "image": 91.04, "ocr_1p": 92.92, "ocr_2p": 92.75},
    },
    "GPQA": {
        "GPT-5.2":        {"text": 81.25, "mixed": 81.25, "image": 80.13, "ocr_1p": 77.90, "ocr_2p": 80.58},
        "InternVL3-8B":   {"text": 33.71, "mixed": 32.14, "image": 32.81, "ocr_1p": 30.58, "ocr_2p": 33.26},
        "InternVL3.5-8B": {"text": 42.63, "mixed": 40.40, "image": 34.60, "ocr_1p": 40.18, "ocr_2p": 46.21},
        "Pixtral-12B":    {"text": 31.25, "mixed": 30.36, "image": 27.23, "ocr_1p": 29.69, "ocr_2p": 30.36},
        "Qwen2.5-7B-VL":  {"text": 34.15, "mixed": 34.15, "image": 30.58, "ocr_1p": 29.02, "ocr_2p": 32.59},
        "Qwen2.5-32B-VL": {"text": 42.41, "mixed": 41.52, "image": 43.97, "ocr_1p": 43.08, "ocr_2p": 43.30},
        "Qwen3-VL-8B":    {"text": 43.75, "mixed": 39.29, "image": 35.04, "ocr_1p": 37.28, "ocr_2p": 36.38},
    },
    "GSM8K": {
        "GPT-5.2":        {"text": 95.83, "mixed": 85.14, "image": 96.51, "ocr_1p": 77.86, "ocr_2p": 68.16},
        "InternVL3-8B":   {"text": 78.01, "mixed": 49.51, "image": 42.53, "ocr_1p": 73.92,  "ocr_2p": 87.87},
        "InternVL3.5-8B": {"text": 95.30, "mixed": 95.22, "image": 95.30, "ocr_1p": 95.60, "ocr_2p": 94.47},
        "Pixtral-12B":    {"text": 3.79,  "mixed": 4.93,  "image": 8.11,  "ocr_1p": 75.89,  "ocr_2p": 55.12},
        "Qwen2.5-7B-VL":  {"text": 19.48, "mixed": 20.24, "image": 24.79, "ocr_1p": 20.09, "ocr_2p": 20.17},
        "Qwen2.5-32B-VL": {"text": 95.07, "mixed": 4.47,  "image": 94.92, "ocr_1p": 66.41,  "ocr_2p": 96.13},
        "Qwen3-VL-8B":    {"text": 93.56, "mixed": 39.58, "image": 30.71, "ocr_1p": 56.94, "ocr_2p": 94.77},
    },
    "HumanEval": {
        "GPT-5.2":        {"text": 100.00, "mixed": 71.34, "image": 100.00, "ocr_1p": 98.17, "ocr_2p": 100.00},
        "InternVL3-8B":   {"text": 56.71,  "mixed": 71.95, "image": 45.12,  "ocr_1p": 71.34,  "ocr_2p": 78.05},
        "InternVL3.5-8B": {"text": 90.24,  "mixed": 90.24, "image": 89.02,  "ocr_1p": 84.76, "ocr_2p": 86.59},
        "Pixtral-12B":    {"text": 39.02,  "mixed": 79.27, "image": 47.56,  "ocr_1p": 52.44,  "ocr_2p": 0.00},
        "Qwen2.5-7B-VL":  {"text": 59.15,  "mixed": 83.54, "image": 65.24,  "ocr_1p": 52.44,  "ocr_2p": 64.02},
        "Qwen2.5-32B-VL": {"text": 69.51,  "mixed": 22.56, "image": 85.98,  "ocr_1p": 84.76,  "ocr_2p": 82.32},
        "Qwen3-VL-8B":    {"text": 76.22,  "mixed": 82.93, "image": 82.93,  "ocr_1p": 85.37,  "ocr_2p": 87.20},
    },
}

# ---------------------------------------------------------------------------
# Table 3 (self-distillation).  Keyed (model, train_set, eval_set) -> the four
# printed accuracies.  MMMU-Pro rows use the corrected post-rescoring
# values.
# ---------------------------------------------------------------------------

TABLE3 = {
    ("Qwen3-VL-8B", "GSM8K", "GSM8K"):     {"base_text": 93.56, "base_image": 30.71, "dist_text": 94.09, "dist_image": 92.72},
    ("Qwen3-VL-8B", "GSM8K", "ARC"):       {"base_text": 91.72, "base_image": 91.04, "dist_text": 91.47, "dist_image": 91.89},
    ("Qwen3-VL-8B", "GSM8K", "MMLU"):      {"base_text": 78.44, "base_image": 71.01, "dist_text": 75.49, "dist_image": 72.70},
    ("Qwen3-VL-8B", "GSM8K", "MMMU-Pro"):  {"base_text": 60.46, "base_image": 45.14, "dist_text": 58.55, "dist_image": 44.51},
    ("Qwen3-VL-8B", "MMLU", "GSM8K"):      {"base_text": 93.56, "base_image": 30.71, "dist_text": 93.63, "dist_image": 85.06},
    ("Qwen3-VL-8B", "MMLU", "ARC"):        {"base_text": 91.72, "base_image": 91.04, "dist_text": 91.21, "dist_image": 91.55},
    ("Qwen3-VL-8B", "MMLU", "MMLU"):       {"base_text": 78.44, "base_image": 71.01, "dist_text": 72.20, "dist_image": 71.73},
    ("Qwen3-VL-8B", "MMLU", "MMMU-Pro"):   {"base_text": 60.46, "base_image": 45.14, "dist_text": 57.98, "dist_image": 43.87},
    ("InternVL3-8B", "GSM8K", "GSM8K"):    {"base_text": 78.01, "base_image": 42.53, "dist_text": 90.30, "dist_image": 90.14},
    ("InternVL3-8B", "GSM8K", "ARC"):      {"base_text": 92.24, "base_image": 90.27, "dist_text": 91.38, "dist_image": 89.33},
    ("InternVL3-8B", "GSM8K", "MMLU"):     {"base_text": 59.83, "base_image": 33.93, "dist_text": 75.16, "dist_image": 68.00},
    ("InternVL3-8B", "GSM8K", "MMMU-Pro"): {"base_text": 48.09, "base_image": 33.35, "dist_text": 54.51, "dist_image": 32.54},
    ("InternVL3-8B", "MMLU", "GSM8K"):     {"base_text": 78.01, "base_image": 42.53, "dist_text": 87.95, "dist_image": 85.75},
    ("InternVL3-8B", "MMLU", "ARC"):       {"base_text": 92.24, "base_image": 90.27, "dist_text": 91.21, "dist_image": 90.61},
    ("InternVL3-8B", "MMLU", "MMLU"):      {"base_text": 59.83, "base_image": 33.93, "dist_text": 73.60, "dist_image": 72.45},
    ("InternVL3-8B", "MMLU", "MMMU-Pro"):  {"base_text": 48.09, "base_image": 33.35, "dist_text": 55.26, "dist_image": 34.68},
}

# base MMMU-Pro (corrected): Qwen3-VL 60.46 / 45.14, InternVL3 48.09 / 33.35
TABLE3_MMMU_BASE = {
    "Qwen3-VL-8B": {"text": 60.46, "image": 45.14},
    "InternVL3-8B": {"text": 48.09, "image": 33.35},
}
