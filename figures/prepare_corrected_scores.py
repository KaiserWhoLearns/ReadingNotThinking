#!/usr/bin/env python3
"""Persist per-item outcomes for the OCR corrections already applied to Table 1.

Reuses the documented scorer in rescore_ocr1p.py, including HumanEval execution.
The checksum-validated sidecar lets both the length and significance analyses use
the corrected outcomes without modifying archived predictions.
"""
import csv
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import rescore_ocr1p as scoring
from corrected_scores import CACHE, ROOT


def main():
    old = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    output = {}
    tasks = None
    for row in csv.DictReader((Path(__file__).resolve().parent / "data/ocr_rescore_cells.csv").open()):
        source = ROOT / row["source_file"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        cached = old.get(row["source_file"])
        if cached and cached["sha256"] == digest:
            outcomes = cached["correct"]
        else:
            records = scoring.load_records(source)
            if row["dataset"] == "HumanEval":
                tasks = tasks or scoring.humaneval_tasks()
                programs = []
                for rec in records:
                    md = scoring._metadata(rec)
                    tid = md.get("task_id") or rec.get("task_id") or f"HumanEval/{rec.get('sample_idx', rec.get('idx'))}"
                    prompt, test, entry = tasks[tid]
                    code = scoring.extract_code(scoring.response_of(rec))
                    programs.append(f"{prompt}\n\n{code}\n\n{test}\n\ncheck({entry})\n")
                with ThreadPoolExecutor(8) as pool:
                    outcomes = list(pool.map(scoring.run_program, programs))
            else:
                ds = row["dataset"].lower()
                ref = scoring.reference_choices(ds)
                if ref is not None:
                    assert len(records) == len(ref)
                    assert all(scoring.gold_letter(r["ground_truth"]) == ref[i][0] for i, r in enumerate(records))
                outcomes = [scoring.score(rec, ds, "last", ref[i][1] if ref else None)
                            for i, rec in enumerate(records)]
        accuracy = 100 * sum(outcomes) / len(outcomes)
        if abs(accuracy - float(row["rescored"])) > 0.011:
            raise ValueError(f"Corrected scores disagree with the paper: {row['source_file']} ({accuracy:.2f})")
        output[row["source_file"]] = {"sha256": digest, "correct": outcomes}
        print(row["dataset"], row["model"], row["column"], f"{accuracy:.2f}", flush=True)
    CACHE.write_text(json.dumps(output))
    print(f"Wrote {len(output)} corrected cells to {CACHE}")


if __name__ == "__main__":
    main()
