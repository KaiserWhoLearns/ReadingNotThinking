#!/usr/bin/env python3
"""
Generate a table of image_text_ratio from flops_accurate.json.

Outputs a CSV table with datasets as rows and models as columns.

Usage:
    python figures/make_flops_table.py
    python figures/make_flops_table.py --output custom_output.csv
"""

import json
import argparse

from paths import ANALYSIS_DIR, DATA_DIR
import os


# Model name mapping for display
MODEL_NAME_MAP = {
    'qwen7b': 'Qwen2.5-7B-VL',
    'qwen32b': 'Qwen2.5-32B-VL',
    'qwen3vl': 'Qwen3-8B',
    'pixtral': 'Pixtral-12B',
    'internlm': 'InternVL3-8B',
    'gemma': 'Gemma3-4B',
}

# Dataset name mapping for display
DATASET_MAP = {
    'arc': 'ARC',
    'gsm8k': 'GSM8K',
    'humaneval': 'HumanEval',
    'mathvista': 'MathVista',
    'mmlu': 'MMLU',
    'squad': 'SQuAD',
    'qasper': 'Qasper',
}

# Define order for output
DATASET_ORDER = ['ARC', 'GSM8K', 'HumanEval', 'MathVista', 'MMLU', 'SQuAD', 'Qasper']
MODEL_ORDER = ['InternVL3-8B', 'Pixtral-12B', 'Qwen2.5-7B-VL', 'Qwen2.5-32B-VL', 'Qwen3-8B', 'Gemma3-4B', 'GPT-5.2']


def main():
    parser = argparse.ArgumentParser(
        description="Generate image_text_ratio table from flops_accurate.json"
    )
    parser.add_argument(
        "--input", "-i",
        default=str(DATA_DIR / "flops_accurate.json"),
        help="Input JSON file path (default: data/flops_accurate.json)"
    )
    parser.add_argument(
        "--output", "-o",
        default=str(ANALYSIS_DIR / "flops_ratio_table.csv"),
        help="Output CSV file path (default: output/analysis/flops_ratio_table.csv)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print detailed processing information"
    )
    args = parser.parse_args()

    # Load JSON data
    with open(args.input, 'r') as f:
        data = json.load(f)

    # Build results dictionaries
    ratio_results = {}
    text_tokens_results = {}
    image_tokens_results = {}

    for dataset_key, models in data.items():
        dataset_name = DATASET_MAP.get(dataset_key, dataset_key)
        ratio_results[dataset_name] = {}
        text_tokens_results[dataset_name] = {}
        image_tokens_results[dataset_name] = {}

        for model_key, metrics in models.items():
            model_name = MODEL_NAME_MAP.get(model_key, model_key)
            ratio = metrics.get('image_text_ratio')
            text_tokens = metrics.get('avg_text_tokens')
            image_tokens = metrics.get('avg_visual_tokens')

            if ratio is not None:
                ratio_results[dataset_name][model_name] = ratio
            if text_tokens is not None:
                text_tokens_results[dataset_name][model_name] = text_tokens
            if image_tokens is not None:
                image_tokens_results[dataset_name][model_name] = image_tokens

            if args.verbose and ratio is not None:
                print(f"  {dataset_name}, {model_name}: ratio={ratio:.4f}, text_tokens={text_tokens:.2f}, image_tokens={image_tokens}")

    def generate_table(results, decimals=2):
        """Generate CSV table from results dictionary."""
        lines = ['Dataset,' + ','.join(MODEL_ORDER)]
        for dataset in DATASET_ORDER:
            if dataset not in results:
                continue
            row = [dataset]
            for model in MODEL_ORDER:
                val = results[dataset].get(model, '')
                if val != '':
                    row.append(f"{val:.{decimals}f}")
                else:
                    row.append('')
            lines.append(','.join(row))
        return '\n'.join(lines) + '\n'

    # Generate all tables
    ratio_csv = generate_table(ratio_results, decimals=2)
    text_tokens_csv = generate_table(text_tokens_results, decimals=2)
    image_tokens_csv = generate_table(image_tokens_results, decimals=0)

    # Combine all tables
    full_content = "Image/Text FLOPS Ratio\n"
    full_content += ratio_csv
    full_content += "\nAvg Text Tokens\n"
    full_content += text_tokens_csv
    full_content += "\nAvg Image Tokens\n"
    full_content += image_tokens_csv

    # Write output
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
    with open(args.output, 'w') as f:
        f.write(full_content)

    print(f"Saved results to {args.output}")
    print()
    print(full_content)


if __name__ == "__main__":
    main()
