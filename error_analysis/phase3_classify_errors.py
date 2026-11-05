#!/usr/bin/env python3
"""
Phase 3: Classify all errors using the final codebook.

This script loads all prediction files, identifies errors, and classifies each
error into one of the final Phase 3 codes using an LLM.

Output:
- results/error_analysis/general_error.csv - Overall error distribution
- results/error_analysis/error_by_model.csv - Error distribution per model
- results/error_analysis/error_by_dataset.csv - Error distribution per dataset
- results/error_analysis/all_classified_errors.jsonl - All classified errors
"""

import json
import os
import argparse
import csv
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path

# Optional imports for different backends
try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False


@dataclass
class ErrorCode:
    code_id: str
    label: str
    description: str


def load_phase3_codes(codes_path: str) -> List[ErrorCode]:
    """Load the final Phase 3 error codes from CSV."""
    codes = []
    with open(codes_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            codes.append(ErrorCode(
                code_id=row['code_id'],
                label=row['label'],
                description=row['description']
            ))
    return codes


def format_codes_for_prompt(codes: List[ErrorCode]) -> str:
    """Format codes for the classification prompt."""
    lines = []
    for code in codes:
        lines.append(f"- {code.label}: {code.description}")
    return "\n".join(lines)


def extract_model_name(filename: str) -> str:
    """Extract model name from filename."""
    # Patterns: v2_internlm_image.json, mmlu_qwen32b_text_vllm.json
    name = filename.replace('.json', '')
    parts = name.split('_')

    # Look for known model names (order matters: check longer names first to avoid partial matches)
    # Maps to canonical name used in existing results
    known_models = [
        ('internvl35_8b', 'internvl358b'),  # GPQA naming: internvl35_8b
        ('internvl358b', 'internvl358b'),
        ('internvl3_8b', 'internlm'),       # GPQA naming: internvl3_8b -> internlm (InternVL3-8B)
        ('qwen25vl32b', 'qwen32b'),         # GPQA naming: qwen25vl32b
        ('qwen32b', 'qwen32b'),
        ('qwen25vl7b', 'qwen7b'),           # GPQA naming: qwen25vl7b
        ('qwen7b', 'qwen7b'),
        ('qwen3vl8b', 'qwen3'),             # GPQA naming: qwen3vl8b
        ('qwen3_8b', 'qwen3'),              # normalize to match existing results
        ('internlm', 'internlm'),
        ('pixtral', 'pixtral'),
        ('gpt52', 'gpt52'),
        ('gpt5', 'gpt52'),                  # GPQA naming: gpt5 (after gpt52 to avoid false match)
    ]
    for pattern, canonical in known_models:
        if pattern in name.lower():
            return canonical

    # Fallback
    return parts[1] if len(parts) > 1 else 'unknown'


def extract_dataset_name(filepath: str, record: Dict) -> str:
    """Extract dataset name from filepath or record."""
    # First try from record
    if 'dataset_name' in record:
        name = record['dataset_name'].lower()
        # Normalize MMLU subject names (e.g. "anatomy_test") to just "mmlu"
        if name not in ('arc', 'gsm8k', 'humaneval', 'mmlu') and name != 'unknown':
            # Check filepath to see if this is an MMLU sub-dataset
            if 'mmlu' in filepath.lower():
                return 'mmlu'
        return name

    # Try from filepath
    path_parts = filepath.split('/')
    for part in path_parts:
        if 'arc' in part.lower():
            return 'arc'
        elif 'mmlu' in part.lower():
            return 'mmlu'
        elif 'gsm8k' in part.lower() or 'gsm' in part.lower():
            return 'gsm8k'
        elif 'humaneval' in part.lower():
            return 'humaneval'
        elif 'squad' in part.lower():
            return 'squad'
        elif 'qasper' in part.lower():
            return 'qasper'

    return 'unknown'


def extract_mode(filename: str) -> str:
    """Extract mode (text/image/mixed) from filename."""
    name = filename.lower()
    if '_text' in name:
        return 'text'
    elif '_image' in name:
        return 'image'
    elif '_mixed' in name:
        return 'mixed'
    return 'unknown'


class ErrorClassifier:
    """Classify errors using LLM."""

    def __init__(self, codes: List[ErrorCode], model: str = "gpt-4o-mini",
                 backend: str = "openai", api_key: Optional[str] = None):
        self.codes = codes
        self.codes_prompt = format_codes_for_prompt(codes)
        self.model = model
        self.backend = backend

        if backend == "openai":
            if not HAS_OPENAI:
                raise ImportError("openai package not installed")
            self.client = openai.OpenAI(api_key=api_key)
        elif backend == "anthropic":
            if not HAS_ANTHROPIC:
                raise ImportError("anthropic package not installed")
            self.client = anthropic.Anthropic(api_key=api_key)

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM."""
        if self.backend == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                max_completion_tokens=256,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
        elif self.backend == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=256,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text

    def classify_error(self, question: str, choices: List[str],
                       ground_truth: str, raw_response: str) -> str:
        """Classify a single error into one of the Phase 3 codes."""

        choices_str = "\n".join([f"  {chr(65+i)}. {c}" for i, c in enumerate(choices)]) if choices else "N/A"

        # Format ground truth to look like expected output
        gt_formatted = ground_truth
        # Only convert numeric answers to letters if this is multiple choice (choices available)
        if choices and ground_truth.isdigit():
            idx = int(ground_truth)
            if 0 <= idx < len(choices):
                gt_formatted = chr(65 + idx)
        # Wrap in <answer> tags to show expected format
        expected_answer = f"<answer>{gt_formatted}</answer>"

        # For long responses (e.g., chain-of-thought with <think> blocks),
        # show both the beginning and the end so the classifier can see the actual answer
        if len(raw_response) > 600:
            response_display = raw_response[:300] + '\n...[truncated]...\n' + raw_response[-300:]
        else:
            response_display = raw_response

        prompt = f"""Classify this error into ONE of the following categories:

{self.codes_prompt}

ERROR INSTANCE:
Question: {question[:500]}{'...' if len(question) > 500 else ''}
Choices:
{choices_str}
Expected Answer: {expected_answer}
Model Response: {response_display}

Which category best describes this error? Respond with ONLY the category label (e.g., "Reasoning Error" or "Format/Output Error"). Just the label, nothing else."""

        response = self._call_llm(prompt)

        # Extract the label from response
        response_clean = response.strip().strip('"').strip("'")

        # Try to match to a known code
        for code in self.codes:
            if code.label.lower() in response_clean.lower() or response_clean.lower() in code.label.lower():
                return code.label

        # If no match, return the response as-is (will be handled later)
        return response_clean


def _load_dataset_lookup(dataset_name: str) -> Dict[str, Dict]:
    """Load original dataset and return lookup dicts (by id and by index).

    Returns a dict with 'by_id' and 'by_idx' sub-dicts for flexible lookup.
    """
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    by_id = {}
    by_idx = {}

    if dataset_name == 'arc':
        path = os.path.join(base_dir, 'arc_test', 'arc_test.jsonl')
        if os.path.exists(path):
            with open(path) as f:
                for i, line in enumerate(f):
                    rec = json.loads(line)
                    by_id[rec.get('id', '')] = rec
                    by_idx[rec.get('index', i)] = rec
    elif dataset_name == 'gsm8k':
        path = os.path.join(base_dir, 'gsm8k_test', 'gsm8k_test.jsonl')
        if os.path.exists(path):
            with open(path) as f:
                for i, line in enumerate(f):
                    rec = json.loads(line)
                    by_idx[rec.get('index', i)] = rec
    elif dataset_name == 'humaneval':
        path = os.path.join(base_dir, 'humaneval_test', 'humaneval_test.jsonl')
        if os.path.exists(path):
            with open(path) as f:
                for i, line in enumerate(f):
                    rec = json.loads(line)
                    by_id[rec.get('task_id', '')] = rec
                    by_idx[rec.get('index', i)] = rec
    elif dataset_name == 'mmlu':
        mmlu_dir = os.path.join(base_dir, 'mmlu_text')
        if os.path.isdir(mmlu_dir):
            for fname in sorted(os.listdir(mmlu_dir)):
                if fname.endswith('.jsonl'):
                    with open(os.path.join(mmlu_dir, fname)) as f:
                        for line in f:
                            rec = json.loads(line)
                            idx = rec.get('index', -1)
                            if idx >= 0:
                                by_idx[idx] = rec

    return {'by_id': by_id, 'by_idx': by_idx}


# Cache for loaded dataset lookups
_dataset_cache: Dict[str, Dict] = {}


def _enrich_prediction(pred: Dict, dataset_name: str) -> Dict:
    """Enrich a prediction with question/choices from the original dataset if missing."""
    question = pred.get('question', '')
    choices = pred.get('choices', [])

    if question and choices:
        return pred  # Already has the data

    if dataset_name not in _dataset_cache:
        print(f"  Loading original {dataset_name} dataset for enrichment...")
        _dataset_cache[dataset_name] = _load_dataset_lookup(dataset_name)

    lookup = _dataset_cache[dataset_name]
    original = None

    # Try lookup by id first
    pred_id = pred.get('id', '') or pred.get('task_id', '')
    if pred_id and pred_id in lookup['by_id']:
        original = lookup['by_id'][pred_id]
    else:
        # Try by sample_idx / idx
        sample_idx = pred.get('sample_idx', pred.get('idx', -1))
        if sample_idx >= 0 and sample_idx in lookup['by_idx']:
            original = lookup['by_idx'][sample_idx]

    if original:
        if not question:
            pred['question'] = original.get('question', original.get('prompt', ''))
        if not choices:
            pred['choices'] = original.get('choices', [])

    return pred


def load_errors_from_files(file_paths: List[str]) -> List[Dict[str, Any]]:
    """Load all errors from prediction files."""
    errors = []

    for file_path in file_paths:
        filename = os.path.basename(file_path)

        with open(file_path, 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                print(f"Warning: Could not parse {file_path}")
                continue

        # Get predictions array
        if isinstance(data, dict):
            predictions = data.get('predictions') or data.get('results') or []
            model_name_from_data = data.get('model_name', '')
        else:
            predictions = data
            model_name_from_data = ''

        # Determine dataset name for potential enrichment
        dataset_name = extract_dataset_name(file_path, predictions[0] if predictions else {})

        for pred in predictions:
            # Check lenient_correct (for v2 evaluated files) or is_correct (legacy)
            is_error = not pred.get('lenient_correct', pred.get('is_correct', True))
            if is_error:
                # Enrich prediction with question/choices if missing
                pred = _enrich_prediction(pred, dataset_name)

                # Extract ground truth
                gt = pred.get('ground_truth', pred.get('answer', ''))
                if isinstance(gt, int):
                    gt = chr(65 + gt)

                errors.append({
                    'sample_idx': pred.get('sample_idx', pred.get('idx', -1)),
                    'question': pred.get('question', ''),
                    'choices': pred.get('choices', []),
                    'ground_truth': str(gt),
                    'raw_response': pred.get('raw_response', pred.get('response', '')),
                    'model': extract_model_name(filename) or model_name_from_data,
                    'dataset': extract_dataset_name(file_path, pred),
                    'mode': extract_mode(filename),
                    'source_file': filename
                })

    return errors


def write_statistics(classified_errors: List[Dict[str, Any]], output_dir: str):
    """Compute and write all statistics CSVs from classified errors."""
    print(f"Computing statistics for {output_dir}...")

    # Overall counts
    overall_counts = defaultdict(int)
    for error in classified_errors:
        overall_counts[error['error_label']] += 1

    # By model
    by_model = defaultdict(lambda: defaultdict(int))
    for error in classified_errors:
        by_model[error['model']][error['error_label']] += 1

    # By dataset
    by_dataset = defaultdict(lambda: defaultdict(int))
    for error in classified_errors:
        by_dataset[error['dataset']][error['error_label']] += 1

    # By mode
    by_mode = defaultdict(lambda: defaultdict(int))
    for error in classified_errors:
        by_mode[error['mode']][error['error_label']] += 1

    # Get all unique labels
    all_labels = sorted(set(overall_counts.keys()))

    # Write general_error.csv
    general_path = os.path.join(output_dir, "general_error.csv")
    with open(general_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['error_label', 'count', 'percentage'])
        total = sum(overall_counts.values())
        for label in sorted(overall_counts.keys(), key=lambda x: overall_counts[x], reverse=True):
            count = overall_counts[label]
            pct = (count / total * 100) if total > 0 else 0
            writer.writerow([label, count, f"{pct:.2f}%"])
    print(f"Saved {general_path}")

    # Write error_by_model.csv
    model_path = os.path.join(output_dir, "error_by_model.csv")
    models = sorted(by_model.keys())
    with open(model_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['error_label'] + models + ['total'])
        for label in all_labels:
            row = [label]
            for model in models:
                row.append(by_model[model].get(label, 0))
            row.append(sum(by_model[m].get(label, 0) for m in models))
            writer.writerow(row)
        # Add totals row
        row = ['TOTAL']
        for model in models:
            row.append(sum(by_model[model].values()))
        row.append(sum(overall_counts.values()))
        writer.writerow(row)
    print(f"Saved {model_path}")

    # Write error_by_dataset.csv
    dataset_path = os.path.join(output_dir, "error_by_dataset.csv")
    datasets = sorted(by_dataset.keys())
    with open(dataset_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['error_label'] + datasets + ['total'])
        for label in all_labels:
            row = [label]
            for dataset in datasets:
                row.append(by_dataset[dataset].get(label, 0))
            row.append(sum(by_dataset[d].get(label, 0) for d in datasets))
            writer.writerow(row)
        # Add totals row
        row = ['TOTAL']
        for dataset in datasets:
            row.append(sum(by_dataset[dataset].values()))
        row.append(sum(overall_counts.values()))
        writer.writerow(row)
    print(f"Saved {dataset_path}")

    # Write error_by_mode.csv
    mode_path = os.path.join(output_dir, "error_by_mode.csv")
    modes = sorted(by_mode.keys())
    with open(mode_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['error_label'] + modes + ['total'])
        for label in all_labels:
            row = [label]
            for mode in modes:
                row.append(by_mode[mode].get(label, 0))
            row.append(sum(by_mode[m].get(label, 0) for m in modes))
            writer.writerow(row)
        # Add totals row
        row = ['TOTAL']
        for mode in modes:
            row.append(sum(by_mode[mode].values()))
        row.append(sum(overall_counts.values()))
        writer.writerow(row)
    print(f"Saved {mode_path}")

    print(f"\nOverall error distribution:")
    for label in sorted(overall_counts.keys(), key=lambda x: overall_counts[x], reverse=True):
        count = overall_counts[label]
        pct = (count / sum(overall_counts.values()) * 100)
        print(f"  {label}: {count} ({pct:.1f}%)")


def aggregate_sibling_results(output_dir: str):
    """Aggregate all sibling subdirectories' results into the parent directory.

    If output_dir is a subdirectory (e.g., results/error_analysis/qwen3_8b_arc),
    this looks at all sibling subdirectories that contain all_classified_errors.jsonl,
    concatenates their JSONL files, and writes aggregate CSVs to the parent directory.
    """
    parent_dir = os.path.dirname(os.path.abspath(output_dir))
    abs_output_dir = os.path.abspath(output_dir)

    # Don't aggregate if output_dir is a top-level results directory
    # (i.e., has no sibling subdirectories with JSONL files)
    sibling_jsonl_dirs = []
    for entry in sorted(os.listdir(parent_dir)):
        entry_path = os.path.join(parent_dir, entry)
        if os.path.isdir(entry_path) and os.path.exists(
            os.path.join(entry_path, "all_classified_errors.jsonl")
        ):
            sibling_jsonl_dirs.append(entry_path)

    # Need at least 2 subdirectories (including the current one) to aggregate
    if len(sibling_jsonl_dirs) < 2 or abs_output_dir not in sibling_jsonl_dirs:
        return

    print(f"\nAggregating {len(sibling_jsonl_dirs)} subdirectories into {parent_dir}...")

    # Load all classified errors from all sibling subdirectories
    all_errors = []
    for subdir in sibling_jsonl_dirs:
        jsonl_path = os.path.join(subdir, "all_classified_errors.jsonl")
        with open(jsonl_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    all_errors.append(json.loads(line))

    print(f"  Total aggregated errors: {len(all_errors)}")

    # Write aggregate JSONL
    agg_jsonl_path = os.path.join(parent_dir, "all_classified_errors.jsonl")
    with open(agg_jsonl_path, 'w') as f:
        for error in all_errors:
            f.write(json.dumps(error) + "\n")
    print(f"  Saved {agg_jsonl_path}")

    # Write aggregate statistics
    write_statistics(all_errors, parent_dir)
    print(f"Aggregate results saved to {parent_dir}")


def main():
    parser = argparse.ArgumentParser(description="Classify errors using Phase 3 codes")
    parser.add_argument("input_files", nargs="+",
                        help="Input evaluated JSON files (e.g., output/v2_*/*_evaluated.json)")
    parser.add_argument("--codes", "-c", required=True, help="Path to Phase 3 codes CSV")
    parser.add_argument("--output-dir", "-o", default="./results/error_analysis",
                        help="Output directory")
    parser.add_argument("--model", "-m", default="gpt-4o-mini",
                        help="Model for classification")
    parser.add_argument("--backend", "-b", default="openai", choices=["openai", "anthropic"],
                        help="LLM backend")
    parser.add_argument("--sample", "-n", type=int, default=None,
                        help="Sample N errors (or max N per dataset if used with --p-per-dataset)")
    parser.add_argument("--p-per-dataset", type=float, default=None,
                        help="Percentage (0-1) of errors to sample from each dataset. Use with -n to set ceiling per dataset.")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load codes
    print(f"Loading Phase 3 codes from {args.codes}...")
    codes = load_phase3_codes(args.codes)
    print(f"Loaded {len(codes)} error codes")

    # Load errors
    print(f"Loading errors from {len(args.input_files)} files...")
    errors = load_errors_from_files(args.input_files)
    print(f"Loaded {len(errors)} total errors")

    if args.p_per_dataset:
        import random
        random.seed(42)
        # Group errors by dataset
        errors_by_dataset = defaultdict(list)
        for error in errors:
            errors_by_dataset[error['dataset']].append(error)
        # Sample from each dataset
        # If -n is also specified, use it as a ceiling per dataset
        sampled_errors = []
        for dataset, dataset_errors in errors_by_dataset.items():
            n_sample = max(1, int(len(dataset_errors) * args.p_per_dataset))
            # Apply -n as ceiling if specified
            if args.sample:
                n_sample = min(n_sample, args.sample)
            sampled = random.sample(dataset_errors, min(n_sample, len(dataset_errors)))
            sampled_errors.extend(sampled)
            ceiling_note = f", capped at {args.sample}" if args.sample and n_sample == args.sample else ""
            print(f"  {dataset}: sampled {len(sampled)}/{len(dataset_errors)} errors ({args.p_per_dataset*100:.1f}%{ceiling_note})")
        errors = sampled_errors
        print(f"Total sampled {len(errors)} errors across all datasets")
    elif args.sample:
        import random
        random.seed(42)
        errors = random.sample(errors, min(args.sample, len(errors)))
        print(f"Sampled {len(errors)} errors for classification")

    # Initialize classifier
    classifier = ErrorClassifier(codes, model=args.model, backend=args.backend)

    # Classify errors
    print("Classifying errors...")
    classified_errors = []

    for i, error in enumerate(errors):
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(errors)}...", flush=True)

        try:
            label = classifier.classify_error(
                error['question'],
                error['choices'],
                error['ground_truth'],
                error['raw_response']
            )
        except Exception as e:
            print(f"  Error classifying instance {i}: {e}")
            label = "Classification Error"

        error['error_label'] = label
        classified_errors.append(error)

    # Save all classified errors
    all_errors_path = os.path.join(args.output_dir, "all_classified_errors.jsonl")
    with open(all_errors_path, 'w') as f:
        for error in classified_errors:
            f.write(json.dumps(error) + "\n")
    print(f"Saved classified errors to {all_errors_path}")

    # Compute and write statistics for this run
    write_statistics(classified_errors, args.output_dir)

    # If output_dir is a subdirectory, aggregate all sibling subdirectories
    # into the parent directory (e.g., results/error_analysis_classification/)
    aggregate_sibling_results(args.output_dir)


if __name__ == "__main__":
    main()
