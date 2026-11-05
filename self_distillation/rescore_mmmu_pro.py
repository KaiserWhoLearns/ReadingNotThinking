"""Re-score saved MMMU-Pro *_evaluated.json files from their raw responses.

Fixes results produced before the per-sample letter-range fix: the vision
config was extracted with a fixed A-D range although the vision split is
mostly 10-option (52.9% of ground truths are E-J), auto-failing those
samples regardless of the model's actual answer. Raw responses are stored
in every record, so results can be corrected without re-running inference.

Rewrites, in place (atomic tmp+rename): parsed_response / prediction /
predicted, is_correct / correct on each record, and the top-level correct /
correct_predictions / accuracy counters. Raw responses are never modified,
so the operation is repeatable.

Usage:
    python rescore_mmmu_pro.py results/mmmu_pro_*_evaluated.json
    python rescore_mmmu_pro.py --dry-run results/mmmu_pro_*_evaluated.json
"""
import argparse
import json
import os

from mmmu_pro_scoring import extract_letter, sample_max_letter


def rescore_file(path, dry_run=False):
    with open(path) as f:
        data = json.load(f)

    # Top-level schema duplicates the record list under 'results' and
    # 'predictions'; json.load materializes them as separate objects, so
    # both copies must be rewritten.
    record_lists = [data[k] for k in ("results", "predictions")
                    if isinstance(data.get(k), list) and data.get(k)]
    if not record_lists:
        raise ValueError(f"{path}: no results/predictions list found")

    n = len(record_lists[0])
    old_correct = sum(1 for r in record_lists[0] if r.get("is_correct"))
    new_correct = 0
    n_changed = 0
    for records in record_lists:
        for r in records:
            pred = extract_letter(r.get("raw_response") or r.get("response") or "",
                                  max_letter=sample_max_letter(r.get("choices")))
            ok = pred == r.get("ground_truth")
            if pred != r.get("parsed_response"):
                n_changed += 1
            for k in ("parsed_response", "prediction", "predicted"):
                if k in r:
                    r[k] = pred
            for k in ("is_correct", "correct"):
                if k in r:
                    r[k] = ok
    new_correct = sum(1 for r in record_lists[0] if r.get("is_correct"))
    n_changed //= len(record_lists)

    for k, v in (("correct", new_correct),
                 ("correct_predictions", new_correct),
                 ("accuracy", new_correct / n if n else 0.0)):
        if k in data:
            data[k] = v

    print(f"{os.path.basename(path)}: {old_correct}/{n} ({old_correct/n*100:.2f}%)"
          f" -> {new_correct}/{n} ({new_correct/n*100:.2f}%)"
          f"  [{n_changed} extractions changed]"
          + ("  (dry run, not written)" if dry_run else ""))
    if not dry_run:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("files", nargs="+")
    p.add_argument("--dry-run", action="store_true",
                   help="Print corrected accuracies without rewriting files.")
    args = p.parse_args()
    for path in args.files:
        rescore_file(path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
