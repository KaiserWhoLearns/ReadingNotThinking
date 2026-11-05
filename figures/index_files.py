#!/usr/bin/env python3
"""Index every candidate prediction file and recompute its accuracy.

Writes ``output/analysis/file_index.csv`` -- one row per record-bearing JSON, with the
(dataset, model, mode) parsed from its path, the number of records, the scoring
field used, and the accuracy recomputed from the per-record data.  Downstream
scripts pick, for each published table cell, the indexed file whose recomputed
accuracy matches the printed number.
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import DATASET_N, accuracy, load_records, parse_filename  # noqa: E402

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
REPO = str(DATA_DIR)
OUT_DIR = str(ANALYSIS_DIR)

# Directories searched, in priority order.  VSLM_output is the working copy and
# is the only place the recovered OCR-1P column lives; the data package is the
# audited archive and is searched as a fallback / cross-check.
SEARCH_ROOTS = [
    "VSLM_output/v2_mmlu_complete",
    "VSLM_output/v2_arc_complete",
    "VSLM_output/v2_gpqa_complete",
    "VSLM_output/v2_gsm8k_complete",
    "VSLM_output/v2_humaneval_complete",
    "VSLM_output/v2_ocr_1p",
    "VSLM_output/v2_ocr_2p",
    "VSLM_output/v2_internvl35_ocr2p",
    "vslm_paper_data_package/01_main_diagnostic_table1",
    "vslm_paper_data_package/03_self_distillation_table3",
]

SKIP_DIR_PARTS = {"__MACOSX", "99_superseded_and_unreported"}
SKIP_NAME_PARTS = ("_config.json", "_summary.json", "tokenizer", "adapter_config",
                   "processor_config", "trainer_state", "model.safetensors")


def iter_candidates():
    for root in SEARCH_ROOTS:
        abs_root = os.path.join(REPO, root)
        if not os.path.isdir(abs_root):
            continue
        for dirpath, dirnames, filenames in os.walk(abs_root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_PARTS]
            for fn in sorted(filenames):
                if not fn.endswith(".json"):
                    continue
                if any(part in fn for part in SKIP_NAME_PARTS):
                    continue
                yield os.path.join(dirpath, fn)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for path in iter_candidates():
        try:
            records, meta = load_records(path)
        except Exception as exc:  # unreadable / not JSON records
            print(f"  skip {path}: {exc}", file=sys.stderr)
            continue
        if not records:
            continue
        dataset, model, mode = parse_filename(path)
        # n is a strong dataset signal; use it to fill in or flag disagreement
        n = len(records)
        by_n = [d for d, size in DATASET_N.items() if size == n]
        if dataset is None and len(by_n) == 1:
            dataset = by_n[0]
        rows.append({
            "path": os.path.relpath(path, REPO),
            "dataset": dataset or "",
            "model": model or "",
            "mode": mode or "",
            "n": n,
            "n_matches_dataset": bool(dataset and DATASET_N.get(dataset) == n),
            "scoring_field": meta.get("scoring_field", ""),
            "accuracy_recomputed": round(accuracy(records), 4),
            "accuracy_header": meta.get("accuracy", ""),
        })

    out = os.path.join(OUT_DIR, "file_index.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"indexed {len(rows)} record-bearing files -> {os.path.relpath(out, REPO)}")


if __name__ == "__main__":
    main()
