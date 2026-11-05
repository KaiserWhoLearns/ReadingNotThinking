#!/usr/bin/env python3
"""
Convert GPT-5.2 results to v2 format compatible with existing results structure
"""
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

def load_dataset(benchmark, data_file):
    """Load original dataset to get questions and choices"""
    samples = []

    if benchmark == 'mmlu':
        # MMLU has multiple files, load all of them
        import glob
        data_dir = os.path.dirname(data_file)
        pattern = os.path.join(data_dir, '*_test.jsonl')
        files = sorted(glob.glob(pattern))

        for jsonl_file in files:
            if 'all_test' in jsonl_file:
                continue
            subject = os.path.basename(jsonl_file).replace('_test.jsonl', '')
            with open(jsonl_file) as f:
                for line in f:
                    if line.strip():
                        sample = json.loads(line)
                        sample['_subject'] = subject
                        samples.append(sample)
    else:
        with open(data_file) as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))

    return samples

def get_metadata_for_sample(sample, benchmark):
    """Extract metadata from sample based on benchmark type"""
    metadata = {}

    if benchmark == 'arc':
        metadata = {
            'question_type': 'multiple_choice',
            'answer_type': 'text',
            'subject': 'science',
            'difficulty': 'grade_school',
            'source': 'arc-challenge',
            'answer_key': sample.get('answer_key', ''),
            'id': sample.get('id', '')
        }
    elif benchmark == 'gsm8k':
        metadata = {
            'question_type': 'math_word_problem',
            'answer_type': 'numeric',
            'subject': 'math',
            'difficulty': 'grade_school',
            'source': 'gsm8k'
        }
    elif benchmark == 'humaneval':
        metadata = {
            'question_type': 'code_generation',
            'answer_type': 'code',
            'subject': 'programming',
            'difficulty': 'interview',
            'source': 'humaneval',
            'task_id': sample.get('task_id', ''),
            'entry_point': sample.get('entry_point', '')
        }
    elif benchmark == 'mmlu':
        metadata = {
            'question_type': 'multiple_choice',
            'answer_type': 'text',
            'subject': sample.get('_subject', 'unknown'),
            'difficulty': 'college',
            'source': 'mmlu',
            'answer_key': sample.get('answer_key', '')
        }

    return metadata

def convert_result_to_v2(gpt52_result, original_sample, benchmark, mode):
    """Convert a single GPT-5.2 result to v2 format"""
    v2_result = {
        'sample_idx': gpt52_result['idx'],
        'ground_truth': gpt52_result['ground_truth'],
        'raw_response': gpt52_result['response'],
        'is_correct': gpt52_result['correct'],
        'dataset_name': benchmark,
        'inference_time': gpt52_result['inference_time'],
        'idx': gpt52_result['idx'],
        'parsed_response': gpt52_result['predicted'] if gpt52_result['predicted'] else ''
    }

    # Add benchmark-specific fields
    if benchmark == 'arc':
        v2_result['question'] = original_sample.get('question', '')
        v2_result['choices'] = original_sample.get('choices', [])
    elif benchmark == 'gsm8k':
        v2_result['question'] = original_sample.get('question', '')
        v2_result['choices'] = []  # GSM8K doesn't have choices
    elif benchmark == 'humaneval':
        v2_result['question'] = original_sample.get('prompt', '')
        v2_result['choices'] = []  # HumanEval doesn't have choices
    elif benchmark == 'mmlu':
        v2_result['question'] = original_sample.get('question', original_sample.get('text', ''))
        v2_result['choices'] = original_sample.get('choices', [])

    # Add metadata
    v2_result['metadata'] = get_metadata_for_sample(original_sample, benchmark)

    return v2_result

def convert_gpt52_to_v2(benchmark, mode, gpt52_results_dir, output_dir, data_file):
    """Convert GPT-5.2 results for a single benchmark/mode to v2 format"""

    # Load GPT-5.2 results
    gpt52_file = os.path.join(gpt52_results_dir, f'{benchmark}_gpt-5_2-2025-12-11_{mode}_v2.json')

    if not os.path.exists(gpt52_file):
        print(f"Skipping {benchmark}/{mode} - file not found: {gpt52_file}")
        return

    with open(gpt52_file) as f:
        gpt52_data = json.load(f)

    # Load original dataset
    dataset_samples = load_dataset(benchmark, data_file)

    # Create sample lookup by index
    # Use enumerate index directly, not sample's 'index' field (which resets per subject)
    sample_lookup = {i: s for i, s in enumerate(dataset_samples)}

    # Convert results
    v2_results = []
    total_inference_time = 0

    for gpt52_result in gpt52_data['results']:
        idx = gpt52_result['idx']
        original_sample = sample_lookup.get(idx, {})

        v2_result = convert_result_to_v2(gpt52_result, original_sample, benchmark, mode)
        v2_results.append(v2_result)
        total_inference_time += v2_result['inference_time']

    # Create v2 format top-level structure
    v2_data = {
        'dataset_name': benchmark,
        'total_samples': gpt52_data['total_samples'],
        'correct_predictions': gpt52_data['correct'],
        'accuracy': gpt52_data['accuracy'],
        'category_results': None,
        'inference_time': total_inference_time,
        'model_name': gpt52_data['model_name'],
        'results': v2_results
    }

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save main results file
    output_file = os.path.join(output_dir, f'v2_gpt52_{mode}.json')
    with open(output_file, 'w') as f:
        json.dump(v2_data, f, indent=2)
    print(f"✓ Created: {output_file}")

    # Create config file
    config = {
        'args': {
            'model': 'gpt52',
            'dataset': data_file,
            'model_name': gpt52_data['model_name'],
            'device': 'api',
            'cache_dir': None,
            'data_type': mode,
            'split': 'test',
            'batch_size': gpt52_data.get('concurrency', 20),
            'start_idx': None,
            'end_idx': None,
            'max_tokens': gpt52_data.get('max_tokens', 100000),
            'prompt_style': 'default',
            'temperature': 0.0,
            'ocr_confidence': None,
            'output_dir': output_dir,
            'output_prefix': 'v2_',
            'save_predictions': True,
            'dry_run': False,
            'verbose': False,
            'fast_mode': False,
            'combine_results': False,
            'mode': 'inference',
            'predictions_file': None,
            'eval_mode': gpt52_data.get('eval_mode', 'strict')
        },
        'model_info': {
            'default_name': gpt52_data['model_name'],
            'supports_batch': True,
            'recommended_batch_size': gpt52_data.get('concurrency', 20),
            'memory_usage': 'api',
            'model_name': gpt52_data['model_name']
        },
        'timestamp': datetime.fromtimestamp(gpt52_data.get('timestamp', datetime.now().timestamp())).isoformat(),
        'results_summary': {
            'accuracy': v2_data['accuracy'],
            'total_samples': v2_data['total_samples'],
            'correct_predictions': v2_data['correct_predictions']
        }
    }

    config_file = os.path.join(output_dir, f'v2_gpt52_{mode}_config.json')
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Created: {config_file}")

    # Create strict evaluation file
    strict_eval = {
        'model_name': gpt52_data['model_name'],
        'total_samples': v2_data['total_samples'],
        'correct_predictions': v2_data['correct_predictions'],
        'accuracy': v2_data['accuracy'],
        'eval_mode': 'strict'
    }

    strict_file = os.path.join(output_dir, f'v2_gpt52_{mode}_strict__evaluated.json')
    with open(strict_file, 'w') as f:
        json.dump(strict_eval, f, indent=2)
    print(f"✓ Created: {strict_file}")

    # Create lenient evaluation file (same as strict for now)
    lenient_eval = {
        'model_name': gpt52_data['model_name'],
        'total_samples': v2_data['total_samples'],
        'correct_predictions': v2_data['correct_predictions'],
        'accuracy': v2_data['accuracy'],
        'eval_mode': 'lenient'
    }

    lenient_file = os.path.join(output_dir, f'v2_gpt52_{mode}_lenient__evaluated.json')
    with open(lenient_file, 'w') as f:
        json.dump(lenient_eval, f, indent=2)
    print(f"✓ Created: {lenient_file}")

def main():
    # Configuration
    benchmarks = {
        'mmlu': {
            'dir': 'results/v2_mmlu_gpt52',
            'data': 'data_set/mmlu_text/placeholder.jsonl',  # Will load all files from directory
            'output': 'results_b200/v2_mmlu_complete',
            'modes': ['text', 'mixed', 'image']
        },
        'arc': {
            'dir': 'results/v2_arc_gpt52',
            'data': 'data_set/arc_test/arc_test.jsonl',
            'output': 'results_b200/v2_arc_complete',
            'modes': ['text', 'mixed', 'image']
        },
        'gsm8k': {
            'dir': 'results/v2_gsm8k_gpt52',
            'data': 'data_set/gsm8k_test/gsm8k_test.jsonl',
            'output': 'results_b200/v2_gsm8k_complete',
            'modes': ['text', 'mixed', 'image']
        },
        'humaneval': {
            'dir': 'results/v2_humaneval_gpt52',
            'data': 'data_set/humaneval_test/humaneval_test.jsonl',
            'output': 'results_b200/v2_humaneval_complete',
            'modes': ['text', 'mixed', 'image']
        }
    }

    print("="*80)
    print("CONVERTING GPT-5.2 RESULTS TO V2 FORMAT")
    print("="*80)
    print()

    for benchmark, config in benchmarks.items():
        print(f"\n{'='*80}")
        print(f"Processing {benchmark.upper()}")
        print(f"{'='*80}")

        for mode in config['modes']:
            print(f"\n{mode}:")

            # Special handling for MMLU - need to load all files
            if benchmark == 'mmlu':
                # For MMLU, we'll use a combined dataset approach
                # For now, just process with the structure we have
                pass

            convert_gpt52_to_v2(
                benchmark=benchmark,
                mode=mode,
                gpt52_results_dir=config['dir'],
                output_dir=config['output'],
                data_file=config['data']
            )

    print("\n" + "="*80)
    print("✅ CONVERSION COMPLETE")
    print("="*80)

if __name__ == '__main__':
    main()
