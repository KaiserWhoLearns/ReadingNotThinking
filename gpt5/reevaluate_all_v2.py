#!/usr/bin/env python3
"""
Re-evaluate all v2 results with both strict and lenient modes.
Updates format to have:
- Root level: accuracy: {strict: X, lenient: Y}, correct: {strict: X, lenient: Y}
- Row level: strict_correct and lenient_correct fields
"""

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from eval_modes import (
    evaluate_mc_answer_strict, evaluate_mc_answer_lenient,
    evaluate_numerical_answer_strict, evaluate_numerical_answer_lenient,
    evaluate_code_answer_strict, evaluate_code_answer_lenient
)


def evaluate_mc_benchmark(input_file, output_file):
    """
    Evaluate multiple-choice benchmarks (MMLU, ARC) with both modes.
    """
    print(f"Evaluating {input_file.name}...")

    with open(input_file, 'r') as f:
        data = json.load(f)

    results = data.get('results', [])
    if not results:
        print(f"  Warning: No results found in {input_file}")
        return

    # Check if this has choices (MC question) and response field
    has_choices = 'choices' in results[0]
    has_response = 'response' in results[0] or 'raw_response' in results[0]

    if not has_choices or not has_response:
        print(f"  Skipping: Not a multiple-choice benchmark or missing response field")
        return

    strict_correct = 0
    lenient_correct = 0

    for result in results:
        response = result.get('response', result.get('raw_response', ''))
        ground_truth = result.get('ground_truth')
        choices = result.get('choices', [])

        # Strict evaluation
        is_strict = evaluate_mc_answer_strict(response, ground_truth, choices)
        result['strict_correct'] = is_strict
        if is_strict:
            strict_correct += 1

        # Lenient evaluation
        is_lenient = evaluate_mc_answer_lenient(response, ground_truth, choices)
        result['lenient_correct'] = is_lenient
        if is_lenient:
            lenient_correct += 1

        # Remove old is_correct if it exists
        result.pop('is_correct', None)
        # Ensure raw_response exists
        if 'response' in result and 'raw_response' not in result:
            result['raw_response'] = result['response']

    total = len(results)
    strict_accuracy = strict_correct / total if total > 0 else 0.0
    lenient_accuracy = lenient_correct / total if total > 0 else 0.0

    # Update data with new format
    data['results'] = results
    data['accuracy'] = {
        'strict': strict_accuracy,
        'lenient': lenient_accuracy
    }
    data['correct'] = {
        'strict': strict_correct,
        'lenient': lenient_correct
    }

    # Remove old single-value fields
    data.pop('eval_mode', None)

    # Save evaluated file
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"  Total: {total}")
    print(f"  Strict: {strict_correct} ({strict_accuracy*100:.2f}%)")
    print(f"  Lenient: {lenient_correct} ({lenient_accuracy*100:.2f}%)")
    print(f"  Saved to: {output_file.name}")


def evaluate_numerical_benchmark(input_file, output_file):
    """
    For GSM8K - re-evaluate with both strict and lenient modes.
    Strict: Requires <answer>NUMBER</answer> tags
    Lenient: Accepts number from tags, \boxed{}, or free text
    """
    print(f"Processing {input_file.name} (numerical)...")

    with open(input_file, 'r') as f:
        data = json.load(f)

    results = data.get('results', [])
    if not results:
        print(f"  Warning: No results found in {input_file}")
        return

    strict_correct = 0
    lenient_correct = 0

    for result in results:
        response = result.get('response', result.get('raw_response', ''))
        ground_truth = str(result.get('ground_truth', ''))

        # Strict evaluation - requires <answer> tags
        is_strict = evaluate_numerical_answer_strict(response, ground_truth)
        result['strict_correct'] = is_strict
        if is_strict:
            strict_correct += 1

        # Lenient evaluation - accepts answer anywhere
        is_lenient = evaluate_numerical_answer_lenient(response, ground_truth)
        result['lenient_correct'] = is_lenient
        if is_lenient:
            lenient_correct += 1

        # Remove old fields
        result.pop('is_correct', None)
        result.pop('correct', None)
        # Ensure raw_response exists
        if 'response' in result and 'raw_response' not in result:
            result['raw_response'] = result['response']

    total = len(results)
    strict_accuracy = strict_correct / total if total > 0 else 0.0
    lenient_accuracy = lenient_correct / total if total > 0 else 0.0

    # Update data with new format
    data['results'] = results
    data['accuracy'] = {
        'strict': strict_accuracy,
        'lenient': lenient_accuracy
    }
    data['correct'] = {
        'strict': strict_correct,
        'lenient': lenient_correct
    }

    # Save
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"  Total: {total}")
    print(f"  Strict: {strict_correct} ({strict_accuracy*100:.2f}%)")
    print(f"  Lenient: {lenient_correct} ({lenient_accuracy*100:.2f}%)")
    print(f"  Saved to: {output_file.name}")


def evaluate_code_benchmark(input_file, output_file):
    """
    For HumanEval - re-evaluate with both strict and lenient modes.
    Strict: Requires <answer>CODE</answer> tags AND code passes tests
    Lenient: Accepts code from tags/markdown/raw AND passes tests
    """
    print(f"Processing {input_file.name} (code)...")

    with open(input_file, 'r') as f:
        data = json.load(f)

    results = data.get('results', [])
    if not results:
        print(f"  Warning: No results found in {input_file}")
        return

    strict_correct = 0
    lenient_correct = 0

    for result in results:
        response = result.get('response', result.get('raw_response', ''))

        # Get test execution result
        test_passed = result.get('is_correct', result.get('correct', result.get('passed', False)))
        test_results = {'passed': test_passed}

        # Strict evaluation - requires <answer> tags AND passes tests
        is_strict = evaluate_code_answer_strict(response, '', test_results)
        result['strict_correct'] = is_strict
        if is_strict:
            strict_correct += 1

        # Lenient evaluation - accepts code anywhere AND passes tests
        is_lenient = evaluate_code_answer_lenient(response, '', test_results)
        result['lenient_correct'] = is_lenient
        if is_lenient:
            lenient_correct += 1

        # Remove old fields
        result.pop('is_correct', None)
        result.pop('correct', None)
        # Ensure raw_response exists
        if 'response' in result and 'raw_response' not in result:
            result['raw_response'] = result['response']

    total = len(results)
    strict_accuracy = strict_correct / total if total > 0 else 0.0
    lenient_accuracy = lenient_correct / total if total > 0 else 0.0

    # Update data with new format
    data['results'] = results
    data['accuracy'] = {
        'strict': strict_accuracy,
        'lenient': lenient_accuracy
    }
    data['correct'] = {
        'strict': strict_correct,
        'lenient': lenient_correct
    }

    # Save
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"  Total: {total}")
    print(f"  Strict: {strict_correct} ({strict_accuracy*100:.2f}%)")
    print(f"  Lenient: {lenient_correct} ({lenient_accuracy*100:.2f}%)")
    print(f"  Saved to: {output_file.name}")


def process_directory(directory, benchmark_type, pattern="*_vllm.json"):
    """Process all matching raw result files in a directory."""
    dir_path = Path(directory)

    if not dir_path.exists():
        print(f"Directory not found: {directory}")
        return

    print(f"\n{'='*70}")
    print(f"Processing {dir_path.name} ({benchmark_type})")
    print('='*70)

    # Find all matching raw files
    raw_files = sorted(dir_path.glob(pattern))

    if not raw_files:
        print(f"No {pattern} files found in {directory}")
        return

    for raw_file in raw_files:
        # Skip if already evaluated
        if '_evaluated' in raw_file.stem or '_config' in raw_file.stem:
            continue

        # Generate output filename
        base_name = raw_file.stem.replace('_vllm', '').rstrip('_')
        output_file = dir_path / f"{base_name}_evaluated.json"

        try:
            if benchmark_type == 'mc':
                evaluate_mc_benchmark(raw_file, output_file)
            elif benchmark_type == 'numerical':
                evaluate_numerical_benchmark(raw_file, output_file)
            elif benchmark_type == 'code':
                evaluate_code_benchmark(raw_file, output_file)
            print()
        except Exception as e:
            print(f"Error processing {raw_file}: {e}")
            import traceback
            traceback.print_exc()
            print()


def main():
    base_dir = Path("results")

    # Process each benchmark type with appropriate pattern
    tasks = [
        (base_dir / "v2_mmlu_complete", 'mc', '*_vllm.json'),
        (base_dir / "v2_arc_complete", 'mc', 'v2_*.json'),
        (base_dir / "v2_arc_complete", 'mc', 'arc_*_vllm.json'),  # Also process arc_* files
        (base_dir / "v2_gsm8k_complete", 'numerical', '*_vllm.json'),
        (base_dir / "v2_humaneval_complete", 'code', '*_vllm.json'),
    ]

    for directory, benchmark_type, pattern in tasks:
        process_directory(directory, benchmark_type, pattern)

    print("\n" + "=" * 70)
    print("Re-evaluation complete for all directories!")
    print("=" * 70)


if __name__ == '__main__':
    main()
