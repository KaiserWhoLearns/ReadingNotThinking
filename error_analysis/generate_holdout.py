#!/usr/bin/env python3
"""
Generate holdout validation set without running full Phase 1 analysis.

This script loads errors from input files, shuffles them, and saves a holdout set
for Phase 2 validation.
"""

import json
import os
import argparse
import random
from typing import List, Dict, Any
from dataclasses import dataclass, asdict


@dataclass
class ErrorInstance:
    """Represents a single error instance from the evaluation data."""
    sample_idx: int
    question: str
    choices: List[str]
    ground_truth: str
    raw_response: str
    metadata: Dict[str, Any]
    source_file: str


def _extract_ground_truth(record: Dict[str, Any]) -> str:
    """Extract ground truth from a record."""
    gt = record.get('ground_truth')
    if gt is None:
        gt = record.get('answer', '')
    if isinstance(gt, int):
        gt = chr(65 + gt)  # 0 -> "A", 1 -> "B", etc.
    else:
        gt = str(gt) if gt is not None else ''
    return gt


def _extract_raw_response(record: Dict[str, Any]) -> str:
    """Extract raw response/prediction from a record."""
    raw = record.get('raw_response')
    if raw is None:
        raw = record.get('response')
    if raw is None:
        raw = record.get('prediction', '')
    return str(raw) if raw is not None else ''


def load_errors_from_files(file_paths: List[str]) -> List[ErrorInstance]:
    """Load all incorrect predictions from input files."""
    errors = []
    for file_path in file_paths:
        with open(file_path, 'r') as f:
            content = f.read().strip()

        try:
            data = json.loads(content)
            if isinstance(data, dict):
                records = data.get('results') or data.get('predictions') or []
            elif isinstance(data, list):
                records = data
            else:
                records = []

            for record in records:
                if not record.get('is_correct', True):
                    errors.append(ErrorInstance(
                        sample_idx=record.get('sample_idx', record.get('idx', -1)),
                        question=record.get('question', ''),
                        choices=record.get('choices', []),
                        ground_truth=_extract_ground_truth(record),
                        raw_response=_extract_raw_response(record),
                        metadata=record.get('metadata', {}),
                        source_file=os.path.basename(file_path)
                    ))
        except json.JSONDecodeError:
            for line in content.split('\n'):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line.strip())
                    if not record.get('is_correct', True):
                        errors.append(ErrorInstance(
                            sample_idx=record.get('sample_idx', record.get('idx', -1)),
                            question=record.get('question', ''),
                            choices=record.get('choices', []),
                            ground_truth=_extract_ground_truth(record),
                            raw_response=_extract_raw_response(record),
                            metadata=record.get('metadata', {}),
                            source_file=os.path.basename(file_path)
                        ))
                except json.JSONDecodeError:
                    continue
    return errors


def main():
    parser = argparse.ArgumentParser(description="Generate holdout validation set")
    parser.add_argument("input_files", nargs="+", help="Input JSON files to process")
    parser.add_argument("--output-dir", "-o", default="./output/error_analysis",
                        help="Output directory for holdout file")
    parser.add_argument("--holdout", "-n", type=int, default=1000,
                        help="Number of samples in holdout set (default: 1000)")
    parser.add_argument("--seed", "-s", type=int, default=42,
                        help="Random seed for shuffling (default: 42)")

    args = parser.parse_args()

    # Validate input files
    valid_files = []
    for f in args.input_files:
        if os.path.exists(f):
            valid_files.append(f)
        else:
            print(f"Warning: File not found: {f}")

    if not valid_files:
        print("Error: No valid input files found")
        return 1

    print(f"Loading errors from {len(valid_files)} files...")
    errors = load_errors_from_files(valid_files)
    print(f"Loaded {len(errors)} total errors")

    # Shuffle with seed
    random.seed(args.seed)
    random.shuffle(errors)
    print(f"Shuffled with seed={args.seed}")

    # Take last N as holdout
    holdout_count = min(args.holdout, len(errors))
    holdout_errors = errors[-holdout_count:]
    print(f"Selected last {holdout_count} samples for holdout")

    # Save holdout set
    os.makedirs(args.output_dir, exist_ok=True)
    holdout_path = os.path.join(args.output_dir, "holdout_validation.jsonl")

    with open(holdout_path, 'w') as f:
        for instance in holdout_errors:
            record = {
                "sample_idx": instance.sample_idx,
                "question": instance.question,
                "choices": instance.choices,
                "ground_truth": instance.ground_truth,
                "raw_response": instance.raw_response,
                "metadata": instance.metadata,
                "source_file": instance.source_file,
                "is_correct": False
            }
            f.write(json.dumps(record) + "\n")

    print(f"Saved holdout set to {holdout_path}")

    # Print source distribution
    source_counts = {}
    for instance in holdout_errors:
        source_counts[instance.source_file] = source_counts.get(instance.source_file, 0) + 1

    print("\nHoldout source distribution:")
    for source, count in sorted(source_counts.items()):
        print(f"  {source}: {count}")

    return 0


if __name__ == "__main__":
    exit(main())
