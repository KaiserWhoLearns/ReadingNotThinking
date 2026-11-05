#!/usr/bin/env python3
"""
Batch evaluation script for comparing Classical, Strict, and Lenient evaluation modes.

This script evaluates existing prediction files with all three evaluation modes
and generates a CSV table and optional visualization showing the differences.

Evaluation Modes:
- Classical: Extracts letter (A-E) from response using pattern matching
- Strict: Only accepts exact <answer>LETTER</answer> format
- Lenient: Accepts format errors if content matches the correct choice

Usage:
  # Evaluate all MMLU predictions in a directory
  python benchmarks/evaluate_all_modes.py \\
    --predictions_dir output/mmlu \\
    --dataset_type mmlu \\
    --output_csv results/mmlu_eval_modes.csv

  # Evaluate a single file
  python benchmarks/evaluate_all_modes.py \\
    --predictions_file output/mmlu/gpt5-text-mmlu.jsonl \\
    --dataset_type mmlu

  # Filter by data types
  python benchmarks/evaluate_all_modes.py \\
    --predictions_dir output/mmlu \\
    --data_types text mixed image \\
    --output_csv results/mmlu_text_mixed_image.csv
"""
import os
import sys
import json
import argparse
import csv
from pathlib import Path
from typing import Dict, List, Any, Optional

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from eval_modes import (
    evaluate_mc_answer, evaluate_mc_answer_classical,
    evaluate_mc_answer_strict, evaluate_mc_answer_lenient,
    extract_answer_from_tags, extract_mc_answer
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate predictions with all three modes")
    parser.add_argument('--predictions_file', type=str, default=None,
                       help='Path to single predictions JSONL file')
    parser.add_argument('--predictions_dir', type=str, default=None,
                       help='Directory containing prediction JSONL files')
    parser.add_argument('--dataset_type', type=str, default='mmlu',
                       choices=['mmlu', 'arc'],
                       help='Type of dataset (for ground truth format)')
    parser.add_argument('--output_csv', type=str, default='eval_modes_results.csv',
                       help='Output CSV file path')
    parser.add_argument('--data_types', type=str, nargs='+',
                       default=['text', 'mixed', 'image'],
                       help='Data types to include (text, mixed, image)')
    parser.add_argument('--verbose', action='store_true',
                       help='Show detailed output for each file')
    return parser.parse_args()


def evaluate_predictions_all_modes(predictions: List[Dict]) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate predictions with all three modes.

    Returns:
        Dict with mode -> {'correct': int, 'total': int, 'accuracy': float}
    """
    results = {
        'classical': {'correct': 0, 'total': 0, 'accuracy': 0.0},
        'strict': {'correct': 0, 'total': 0, 'accuracy': 0.0},
        'lenient': {'correct': 0, 'total': 0, 'accuracy': 0.0},
    }

    for pred in predictions:
        raw_response = pred.get('raw_response', '')
        ground_truth = pred.get('ground_truth', '')
        choices = pred.get('choices', [])

        # Skip if no ground truth
        if not ground_truth:
            continue

        results['classical']['total'] += 1
        results['strict']['total'] += 1
        results['lenient']['total'] += 1

        # Evaluate with each mode
        if evaluate_mc_answer_classical(raw_response, ground_truth, choices):
            results['classical']['correct'] += 1

        if evaluate_mc_answer_strict(raw_response, ground_truth, choices):
            results['strict']['correct'] += 1

        if evaluate_mc_answer_lenient(raw_response, ground_truth, choices):
            results['lenient']['correct'] += 1

    # Calculate accuracies
    for mode in results:
        total = results[mode]['total']
        results[mode]['accuracy'] = results[mode]['correct'] / total if total > 0 else 0.0

    return results


def extract_model_data_type(filename: str) -> tuple:
    """Extract model name and data type from filename."""
    stem = Path(filename).stem

    # Pattern 1: model-datatype-dataset.jsonl or model-datatype-dataset_timestamp.jsonl
    parts = stem.split('-')
    if len(parts) >= 2:
        model = parts[0]
        data_type = parts[1]
        return model, data_type

    # Pattern 2: model_dataset_datatype.jsonl (underscore-separated)
    parts = stem.split('_')
    if len(parts) >= 2:
        model = parts[0]
        # Try to find data_type in the remaining parts
        for data_type_option in ['text', 'mixed', 'image', 'ocr_v1', 'ocr_v2', 'ocr_v3']:
            if data_type_option in stem.lower():
                return model, data_type_option
        # Default to 'text' if no data_type found
        return model, 'text'

    return stem, 'unknown'


def load_predictions(filepath: str) -> List[Dict]:
    """Load predictions from JSONL file."""
    predictions = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                predictions.append(json.loads(line))
    return predictions


def main():
    args = parse_args()

    # Collect prediction files
    prediction_files = []

    if args.predictions_file:
        if os.path.exists(args.predictions_file):
            prediction_files.append(args.predictions_file)
        else:
            print(f"Error: File not found: {args.predictions_file}")
            return 1

    if args.predictions_dir:
        if os.path.isdir(args.predictions_dir):
            for f in sorted(Path(args.predictions_dir).glob('*.jsonl')):
                # Filter by data type if specified
                _, data_type = extract_model_data_type(f.name)
                if data_type in args.data_types or 'all' in args.data_types:
                    prediction_files.append(str(f))
        else:
            print(f"Error: Directory not found: {args.predictions_dir}")
            return 1

    if not prediction_files:
        print("Error: No prediction files found. Use --predictions_file or --predictions_dir")
        return 1

    print(f"Found {len(prediction_files)} prediction files")
    print(f"Evaluating with modes: classical, strict, lenient")
    print()

    # Evaluate each file
    all_results = []

    for filepath in prediction_files:
        model, data_type = extract_model_data_type(os.path.basename(filepath))

        # Skip if data type not in filter
        if data_type not in args.data_types and 'all' not in args.data_types:
            continue

        if args.verbose:
            print(f"Processing: {filepath}")

        predictions = load_predictions(filepath)
        mode_results = evaluate_predictions_all_modes(predictions)

        result = {
            'model': model,
            'dataset': args.dataset_type.upper(),
            'data_type': data_type,
            'total_samples': mode_results['classical']['total'],
            'classical_correct': mode_results['classical']['correct'],
            'classical_accuracy': mode_results['classical']['accuracy'],
            'strict_correct': mode_results['strict']['correct'],
            'strict_accuracy': mode_results['strict']['accuracy'],
            'lenient_correct': mode_results['lenient']['correct'],
            'lenient_accuracy': mode_results['lenient']['accuracy'],
            'file': os.path.basename(filepath)
        }

        all_results.append(result)

        if args.verbose:
            print(f"  Classical: {result['classical_accuracy']:.4f}")
            print(f"  Strict: {result['strict_accuracy']:.4f}")
            print(f"  Lenient: {result['lenient_accuracy']:.4f}")
            print()

    # Sort results by model, then data_type
    all_results.sort(key=lambda x: (x['model'], x['data_type']))

    # Write CSV
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)

        # Header
        writer.writerow([
            'Model', 'Dataset', 'Data Type', 'Total Samples',
            'Classical Acc', 'Strict Acc', 'Lenient Acc',
            'Classical Correct', 'Strict Correct', 'Lenient Correct'
        ])

        # Data rows
        for r in all_results:
            writer.writerow([
                r['model'],
                r['dataset'],
                r['data_type'],
                r['total_samples'],
                f"{r['classical_accuracy']:.4f}",
                f"{r['strict_accuracy']:.4f}",
                f"{r['lenient_accuracy']:.4f}",
                r['classical_correct'],
                r['strict_correct'],
                r['lenient_correct']
            ])

    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<12} {'Data Type':<10} {'Classical':>10} {'Strict':>10} {'Lenient':>10}")
    print("-" * 60)

    for r in all_results:
        print(f"{r['model']:<12} {r['data_type']:<10} {r['classical_accuracy']:>10.4f} {r['strict_accuracy']:>10.4f} {r['lenient_accuracy']:>10.4f}")

    print(f"\n✓ CSV saved: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
