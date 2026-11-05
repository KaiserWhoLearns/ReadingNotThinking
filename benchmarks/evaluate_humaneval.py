#!/usr/bin/env python3
"""
Evaluation script for Vision-Language Models on HumanEval dataset
Supports: Pixtral, Gemma, Qwen (7B/32B), InternLM
Handles code generation problems with pass@k evaluation metric
"""
import os
import sys
import argparse
import json
import re
import logging
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from typing import Dict, Any, Optional, List
from collections import defaultdict
import numpy as np

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core import get_model, get_dataset, PredictionPipeline

# Import shared mode utilities
from eval_modes import add_mode_args, validate_mode_args


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Vision-Language Models on HumanEval dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate on HumanEval with rendered images
  python benchmarks/evaluate_humaneval.py --model qwen7b --dataset /path/to/humaneval_test --data_type image

  # Evaluate with text mode and generate 10 samples per task
  python benchmarks/evaluate_humaneval.py --model pixtral --dataset /path/to/humaneval_test/humaneval_test.jsonl --data_type text --num_samples_per_task 10

  # Batch evaluation
  python benchmarks/evaluate_humaneval.py --model qwen32b --dataset /path/to/humaneval_test \\
    --batch_size 1 --max_tokens 2048 --num_samples_per_task 10

Available models: pixtral, gemma, gemmae2b, gemmae4b, qwen, qwen2, qwen7b, qwen32b, internlm, gpt5
        """
    )

    # Required arguments
    parser.add_argument('--model', type=str, required=True,
                       choices=['pixtral', 'gemma', 'gemmae2b', 'gemmae4b', 'qwen', 'qwen2', 'qwen7b', 'qwen32b', 'internlm', 'gpt5', 'gpt-5'],
                       help='Model to evaluate')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to HumanEval dataset (directory or JSONL file)')

    # Model configuration
    parser.add_argument('--model_name', type=str, default=None,
                       help='Specific model name/path (optional, uses default if not provided)')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to use for inference')
    parser.add_argument('--cache_dir', type=str, default=None,
                       help='Cache directory for model files')

    # Dataset configuration
    parser.add_argument('--data_type', type=str, default='text',
                       choices=['image', 'text', 'mixed', 'ocr_v1', 'ocr_v2', 'ocr_v3', 'ocr'],
                       help='Type of data processing')
    parser.add_argument('--split', type=str, default='test',
                       choices=['test'],
                       help='Dataset split to use (HumanEval only has test)')

    # Processing options
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for inference')
    parser.add_argument('--start_idx', type=int, default=None,
                       help='Start index for processing subset')
    parser.add_argument('--end_idx', type=int, default=None,
                       help='End index for processing subset')

    # Generation parameters
    parser.add_argument('--max_tokens', type=int, default=2048,
                       help='Maximum new tokens to generate (code needs more tokens)')
    parser.add_argument('--temperature', type=float, default=0.2,
                       help='Sampling temperature (0.2 for code generation)')
    parser.add_argument('--num_samples_per_task', type=int, default=10,
                       help='Number of code samples to generate per task for pass@k evaluation')

    # OCR parameters
    parser.add_argument('--ocr_confidence', type=float, default=0.5,
                       help='OCR confidence threshold - only used with data_type=ocr_v1/v2/v3')

    # Output configuration
    parser.add_argument('--output_dir', type=str, default='./results',
                       help='Output directory for results')
    parser.add_argument('--output_prefix', type=str, default=None,
                       help='Prefix for output files')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save individual predictions')

    # Execution options
    parser.add_argument('--dry_run', action='store_true',
                       help='Run evaluation on only the first 5 samples for testing')
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')
    parser.add_argument('--timeout', type=int, default=10,
                       help='Timeout for code execution (seconds)')

    # Mode selection
    add_mode_args(parser)

    return parser.parse_args()


def validate_args(args):
    """Validate command line arguments"""
    errors = validate_mode_args(args)

    if not os.path.exists(args.dataset):
        errors.append(f"Dataset path does not exist: {args.dataset}")

    if args.num_samples_per_task < 1:
        errors.append(f"num_samples_per_task must be >= 1, got {args.num_samples_per_task}")

    if errors:
        for error in errors:
            print(f"Error: {error}")
        return False

    return True


# Model configurations (same as other evaluation scripts)
MODEL_CONFIGS = {
    'pixtral': {
        'default_name': 'mistralai/Pixtral-12B-2409',
        'supports_batch': True,
        'recommended_batch_size': 1,
        'memory_usage': 'high'
    },
    'gemma': {
        'default_name': 'google/gemma-3n-E4B-it',
        'supports_batch': True,
        'recommended_batch_size': 1,
        'memory_usage': 'medium'
    },
    'gemmae2b': {
        'default_name': 'google/gemma-3n-E2B-it',
        'supports_batch': True,
        'recommended_batch_size': 1,
        'memory_usage': 'low'
    },
    'gemmae4b': {
        'default_name': 'google/gemma-3n-E4B-it',
        'supports_batch': True,
        'recommended_batch_size': 1,
        'memory_usage': 'medium'
    },
    'qwen': {
        'default_name': 'Qwen/Qwen2-VL-7B-Instruct',
        'supports_batch': True,
        'recommended_batch_size': 1,
        'memory_usage': 'medium'
    },
    'qwen2': {
        'default_name': 'Qwen/Qwen2-VL-7B-Instruct',
        'supports_batch': True,
        'recommended_batch_size': 1,
        'memory_usage': 'medium'
    },
    'qwen7b': {
        'default_name': 'Qwen/Qwen2.5-VL-7B-Instruct',
        'supports_batch': True,
        'recommended_batch_size': 1,
        'memory_usage': 'medium'
    },
    'qwen32b': {
        'default_name': 'Qwen/Qwen2.5-VL-32B-Instruct',
        'supports_batch': True,
        'recommended_batch_size': 1,
        'memory_usage': 'very_high'
    },
    'internlm': {
        'default_name': 'OpenGVLab/InternVL3-8B',
        'supports_batch': True,
        'recommended_batch_size': 1,
        'memory_usage': 'medium'
    },
    'gpt5': {
        'default_name': 'gpt-5',
        'supports_batch': False,
        'recommended_batch_size': 1,
        'memory_usage': 'api'
    },
    'gpt-5': {
        'default_name': 'gpt-5',
        'supports_batch': False,
        'recommended_batch_size': 1,
        'memory_usage': 'api'
    }
}


def get_model_info(model_type, model_name=None):
    """Get model information"""
    if model_type not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model type: {model_type}")

    config = MODEL_CONFIGS[model_type].copy()
    config['model_name'] = model_name or config['default_name']

    return config


def extract_code_from_response(response: str) -> str:
    """
    Extract code from model response.
    Looks for code in <answer> tags or code blocks.

    Args:
        response: Model output text

    Returns:
        Extracted code string
    """
    if not response:
        return ""

    # First, check for <answer> tags
    answer_match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
    if answer_match:
        code = answer_match.group(1).strip()
        # Remove markdown code blocks if present
        code = re.sub(r'^```python\s*\n?', '', code)
        code = re.sub(r'\n?```\s*$', '', code)
        return code.strip()

    # Look for code blocks
    code_block_match = re.search(r'```python\s*\n(.*?)\n```', response, re.DOTALL)
    if code_block_match:
        return code_block_match.group(1).strip()

    code_block_match = re.search(r'```\s*\n(.*?)\n```', response, re.DOTALL)
    if code_block_match:
        return code_block_match.group(1).strip()

    # If no specific markers, try to extract code intelligently
    # Look for function definitions
    lines = response.split('\n')
    code_lines = []
    in_function = False

    for line in lines:
        if line.strip().startswith('def '):
            in_function = True
        if in_function:
            code_lines.append(line)
            # Simple heuristic: stop at empty line after function or next non-indented line
            if line.strip() == '' and code_lines:
                if len(code_lines) > 2:  # Has some content
                    break
            elif line and not line.startswith(' ') and not line.startswith('\t') and not line.startswith('def'):
                if len(code_lines) > 1:
                    code_lines = code_lines[:-1]  # Remove the non-indented line
                    break

    if code_lines:
        return '\n'.join(code_lines).strip()

    # Last resort: return the whole response
    return response.strip()


def check_correctness(code: str, test_code: str, entry_point: str, timeout: int = 10) -> Dict[str, Any]:
    """
    Check if generated code passes the test cases.

    Args:
        code: Generated code
        test_code: Test code from dataset
        entry_point: Function name to test
        timeout: Execution timeout in seconds

    Returns:
        Dict with 'passed' (bool), 'result' (str), 'error' (str)
    """
    if not code or not code.strip():
        return {'passed': False, 'result': 'empty', 'error': 'Empty code generated'}

    # Create complete test program
    test_program = f"""
{code}

{test_code}

# Run the tests
check({entry_point})
"""

    # Execute in temporary file with timeout
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(test_program)
            temp_file = f.name

        result = subprocess.run(
            ['python3', temp_file],
            timeout=timeout,
            capture_output=True,
            text=True
        )

        os.unlink(temp_file)

        if result.returncode == 0:
            return {'passed': True, 'result': 'success', 'error': None}
        else:
            return {
                'passed': False,
                'result': 'failed',
                'error': result.stderr or result.stdout
            }

    except subprocess.TimeoutExpired:
        try:
            os.unlink(temp_file)
        except OSError:
            pass
        return {'passed': False, 'result': 'timeout', 'error': f'Timeout after {timeout}s'}

    except Exception as e:
        try:
            os.unlink(temp_file)
        except OSError:
            pass
        return {'passed': False, 'result': 'error', 'error': str(e)}


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """
    Estimate pass@k using the formula from the HumanEval paper.

    Args:
        num_samples: Total number of samples (n)
        num_correct: Number of correct samples (c)
        k: k for pass@k

    Returns:
        Estimated pass@k score
    """
    if num_samples - num_correct < k:
        return 1.0

    return 1.0 - np.prod(1.0 - k / np.arange(num_samples - num_correct + 1, num_samples + 1))


def compute_humaneval_metrics(predictions_by_task: Dict[str, List[Dict]], dataset, args):
    """
    Compute HumanEval-specific metrics including pass@k.

    Args:
        predictions_by_task: Dict mapping task_id to list of predictions
        dataset: Dataset object
        args: Command line arguments

    Returns:
        Dict containing metrics
    """
    metrics = {
        'total_tasks': len(predictions_by_task),
        'total_samples': sum(len(preds) for preds in predictions_by_task.values()),
        'pass_at_k': {},
        'per_task_results': {},
        'errors': []
    }

    # Compute pass rates for each task
    for task_id, predictions in predictions_by_task.items():
        num_correct = sum(1 for pred in predictions if pred.get('passed', False))
        num_samples = len(predictions)

        metrics['per_task_results'][task_id] = {
            'num_samples': num_samples,
            'num_correct': num_correct,
            'pass_rate': num_correct / num_samples if num_samples > 0 else 0.0
        }

    # Compute pass@k for different k values
    k_values = [1, 10, 100]
    for k in k_values:
        if k > args.num_samples_per_task:
            continue

        pass_at_k_scores = []
        for task_id, predictions in predictions_by_task.items():
            num_correct = sum(1 for pred in predictions if pred.get('passed', False))
            num_samples = len(predictions)

            if num_samples >= k:
                pass_at_k = estimate_pass_at_k(num_samples, num_correct, k)
                pass_at_k_scores.append(pass_at_k)

        if pass_at_k_scores:
            metrics['pass_at_k'][f'pass@{k}'] = np.mean(pass_at_k_scores)

    return metrics


def print_configuration(args, model_info):
    """Print evaluation configuration"""
    print(f"\n{'='*60}")
    print("HUMANEVAL EVALUATION CONFIGURATION")
    print(f"{'='*60}")
    print(f"Model: {args.model}")
    print(f"  Model name: {model_info['model_name']}")
    print(f"  Device: {args.device}")
    print(f"  Batch size: {args.batch_size}")
    print(f"Dataset: {args.dataset}")
    print(f"  Data type: {args.data_type}")
    print(f"  Split: {args.split}")
    if args.start_idx is not None or args.end_idx is not None:
        print(f"  Range: [{args.start_idx or 0}, {args.end_idx or 'end'})")
    print(f"Generation:")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  Temperature: {args.temperature}")
    print(f"  Samples per task: {args.num_samples_per_task}")
    print(f"  Execution timeout: {args.timeout}s")

    if args.data_type in ['ocr_v1', 'ocr_v2', 'ocr_v3']:
        print(f"\nOCR Settings:")
        print(f"  Mode: {args.data_type}")
        print(f"  Confidence Threshold: {args.ocr_confidence}")

    print(f"Output: {args.output_dir}")
    print(f"{'='*60}")


def create_output_filename(args, model_info):
    """Create output filename based on configuration"""
    parts = []

    model_short = args.model
    parts.append(model_short)

    dataset_path = Path(args.dataset)
    if dataset_path.is_file():
        dataset_name = 'humaneval'
    else:
        dataset_name = 'humaneval'
    parts.append(dataset_name)

    parts.append(args.data_type)
    parts.append(f'n{args.num_samples_per_task}')

    if args.output_prefix:
        parts.insert(0, args.output_prefix)

    return '_'.join(parts)


def evaluate_from_predictions(args):
    """Evaluate from existing predictions file"""
    print("=" * 60)
    print("EVALUATE-ONLY MODE")
    print("=" * 60)
    print(f"Loading predictions from: {args.predictions_file}")

    predictions = []
    with open(args.predictions_file, 'r') as f:
        for line in f:
            if line.strip():
                predictions.append(json.loads(line))
    print(f"Loaded {len(predictions)} predictions")

    dataset = get_dataset(
        dataset_type='humaneval',
        data_path=args.dataset,
        data_type=args.data_type,
        split=args.split,
        batch_size=1,
        start_idx=args.start_idx,
        end_idx=args.end_idx
    )
    print(f"Dataset loaded: {len(dataset)} samples")

    # Evaluate using HumanEval metrics (requires code execution)
    humaneval_metrics = compute_humaneval_metrics(predictions, dataset, args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_filename = f"{args.output_prefix}_evaluated" if args.output_prefix else f"{args.model}_evaluated"
    output_path = output_dir / f"{output_filename}.json"

    with open(output_path, 'w') as f:
        json.dump({'metrics': humaneval_metrics}, f, indent=2)

    print(f"\n{'='*20} EVALUATION RESULTS {'='*20}")
    print(f"Total: {humaneval_metrics['total']}, Passed: {humaneval_metrics.get('passed', 0)}")
    if 'pass_at_1' in humaneval_metrics:
        print(f"Pass@1: {humaneval_metrics['pass_at_1']:.4f}")
    print(f"\n✓ Results saved: {output_path}")
    return 0


def run_prediction_only(args, model, dataset, model_info):
    """Run prediction only without evaluation"""
    import time
    from tqdm import tqdm
    print(f"\n{'='*20} PREDICTION-ONLY MODE {'='*20}")

    gen_kwargs = {'temperature': args.temperature} if args.temperature > 0 else {}

    predictions = []
    for idx, sample in enumerate(tqdm(dataset, desc="Predicting")):
        start_time = time.time()
        prompt = sample.prompt if hasattr(sample, 'prompt') else sample.get('prompt', '')

        response = model.generate(text=prompt, max_new_tokens=args.max_tokens, **gen_kwargs)
        inference_time = time.time() - start_time

        pred = {
            'sample_idx': idx + (args.start_idx or 0),
            'task_id': sample.task_id if hasattr(sample, 'task_id') else sample.get('task_id'),
            'prompt': prompt,
            'prediction': response,
            'raw_response': response,
            'entry_point': sample.entry_point if hasattr(sample, 'entry_point') else sample.get('entry_point'),
            'test': sample.test if hasattr(sample, 'test') else sample.get('test'),
            'inference_time': inference_time,
            'dataset_name': 'humaneval',
        }
        predictions.append(pred)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_filename = f"{args.output_prefix}_predictions" if args.output_prefix else f"{args.model}_predictions"
    output_path = output_dir / f"{output_filename}.jsonl"

    with open(output_path, 'w') as f:
        for pred in predictions:
            f.write(json.dumps(pred, default=str) + '\n')

    print(f"\n✓ Predictions saved: {output_path}")
    print(f"\nTo evaluate, run:")
    print(f"  python benchmarks/evaluate_humaneval.py --mode evaluate \\")
    print(f"    --predictions_file {output_path} --dataset {args.dataset} --model {args.model}")
    return 0


def main():
    args = parse_args()

    # Handle evaluate-only mode
    if args.mode == 'evaluate':
        if not validate_args(args):
            return 1
        return evaluate_from_predictions(args)

    if not validate_args(args):
        print("\nExiting due to validation errors")
        return 1

    model_info = get_model_info(args.model, args.model_name)

    if args.dry_run:
        original_end_idx = args.end_idx
        if args.end_idx is None or args.end_idx - (args.start_idx or 0) > 5:
            args.end_idx = (args.start_idx or 0) + 5

    print_configuration(args, model_info)

    if args.dry_run:
        print("\n" + "="*60)
        print("DRY RUN MODE: Processing only first 5 samples")
        if original_end_idx != args.end_idx:
            print(f"  Adjusted range: [{args.start_idx or 0}, {args.end_idx})")
        print("="*60)

    print(f"\n{'='*20} STARTING EVALUATION {'='*20}")

    # 1. Load model
    print(f"\n1. Loading {args.model} model...")

    model_kwargs = {}
    if args.cache_dir:
        model_kwargs['cache_dir'] = args.cache_dir

    if args.model == 'pixtral':
        model_kwargs['max_model_len'] = 8192
        model_kwargs['tensor_parallel_size'] = 1

    model = get_model(
        model_type=args.model,
        model_name=model_info['model_name'],
        device=args.device,
        **model_kwargs
    )

    print(f"✓ Model loaded successfully")

    # 2. Load dataset
    print(f"\n2. Loading HumanEval dataset...")

    dataset = get_dataset(
        dataset_type='humaneval',
        data_path=args.dataset,
        data_type=args.data_type,
        split=args.split,
        batch_size=args.batch_size,
        start_idx=args.start_idx,
        end_idx=args.end_idx
    )

    print(f"✓ Dataset loaded: {len(dataset)} samples")

    if args.verbose:
        stats = dataset.get_statistics()
        print(f"  Dataset statistics: {stats}")

    # Handle predict-only mode
    if args.mode == 'predict':
        return run_prediction_only(args, model, dataset, model_info)

    # 3. Generate code samples
    print(f"\n3. Generating {args.num_samples_per_task} code samples per task...")
    print(f"   Processing {len(dataset)} tasks with {args.num_samples_per_task} samples each")

    pipeline_kwargs = {}
    if args.data_type in ['ocr_v1', 'ocr_v2', 'ocr_v3']:
        pipeline_kwargs['ocr_mode'] = args.data_type
        pipeline_kwargs['ocr_confidence'] = args.ocr_confidence
        pipeline_kwargs['dataset_type'] = 'humaneval'

    pipeline = PredictionPipeline(model=model, **pipeline_kwargs)

    gen_kwargs = {
        'temperature': args.temperature,
        'data_type': args.data_type,
    }

    # OPTIMIZED: Generate multiple samples per task in a single pass
    # Instead of k full passes through dataset, we iterate once and generate k samples per task
    all_predictions_by_task = defaultdict(list)

    print(f"\n  Generating samples (single-pass optimization)...")

    # Iterate through each task once
    for task_idx, sample in enumerate(dataset):
        if args.verbose and task_idx % 10 == 0:
            print(f"  Processing task {task_idx + 1}/{len(dataset)}...")

        task_id = dataset.get_task_id(sample.idx)
        entry_point = dataset.get_entry_point(sample.idx)
        test_code = dataset.get_test_cases(sample.idx)

        # Generate k samples for this task
        for sample_num in range(args.num_samples_per_task):
            # Generate a single prediction for this task
            prediction = pipeline.predict_sample(
                sample,
                max_new_tokens=args.max_tokens,
                **gen_kwargs
            )

            # Extract code from response
            raw_response = prediction.raw_response
            generated_code = extract_code_from_response(raw_response)

            # Check correctness
            correctness = check_correctness(
                generated_code,
                test_code,
                entry_point,
                timeout=args.timeout
            )

            # Store result
            prediction_result = {
                'task_id': task_id,
                'sample_num': sample_num,
                'raw_response': raw_response,
                'generated_code': generated_code,
                'passed': correctness['passed'],
                'result': correctness['result'],
                'error': correctness['error'],
                'idx': sample.idx
            }

            all_predictions_by_task[task_id].append(prediction_result)

    print(f"✓ Code generation completed (generated {len(all_predictions_by_task)} × {args.num_samples_per_task} = {sum(len(v) for v in all_predictions_by_task.values())} total samples)")

    # 4. Compute metrics
    print(f"\n4. Computing HumanEval metrics...")

    humaneval_metrics = compute_humaneval_metrics(
        all_predictions_by_task,
        dataset,
        args
    )

    # 5. Save results
    print(f"\n5. Saving results...")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_filename = create_output_filename(args, model_info)
    output_path = output_dir / f"{output_filename}.json"

    results_data = {
        'model': args.model,
        'model_name': model_info['model_name'],
        'dataset': str(args.dataset),
        'data_type': args.data_type,
        'split': args.split,
        'num_samples_per_task': args.num_samples_per_task,
        'metrics': humaneval_metrics,
        'timestamp': datetime.now().isoformat()
    }

    with open(output_path, 'w') as f:
        json.dump(results_data, f, indent=2)

    # Save predictions if requested
    if args.save_predictions:
        predictions_path = output_path.with_suffix('.jsonl')
        with open(predictions_path, 'w') as f:
            for task_id, predictions in all_predictions_by_task.items():
                for pred in predictions:
                    f.write(json.dumps(pred) + '\n')
        print(f"  Predictions saved: {predictions_path}")

    # Save summary
    summary_path = output_path.parent / f'{output_path.stem}_summary.txt'
    with open(summary_path, 'w') as f:
        f.write(f"HumanEval Evaluation Summary\n")
        f.write(f"{'='*60}\n")
        f.write(f"Model: {args.model} ({model_info['model_name']})\n")
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Data type: {args.data_type}\n")
        f.write(f"Split: {args.split}\n")
        f.write(f"Samples per task: {args.num_samples_per_task}\n")
        f.write(f"\nOverall Results:\n")
        f.write(f"  Total tasks: {humaneval_metrics['total_tasks']}\n")
        f.write(f"  Total samples: {humaneval_metrics['total_samples']}\n")
        f.write(f"\nPass@k Metrics:\n")
        for k_name, score in humaneval_metrics['pass_at_k'].items():
            f.write(f"  {k_name}: {score:.4f}\n")

    print(f"✓ Results saved:")
    print(f"  Main results: {output_path}")
    print(f"  Summary: {summary_path}")

    # 6. Print summary
    print(f"\n{'='*20} EVALUATION RESULTS {'='*20}")
    print(f"Model: {args.model}")
    print(f"Dataset: {Path(args.dataset).name}")
    print(f"Data type: {args.data_type}")
    print(f"\nOverall Performance:")
    print(f"  Total tasks: {humaneval_metrics['total_tasks']}")
    print(f"  Total samples: {humaneval_metrics['total_samples']}")
    print(f"\nPass@k Metrics:")
    for k_name, score in humaneval_metrics['pass_at_k'].items():
        print(f"  {k_name}: {score:.4f} ({score*100:.2f}%)")

    # Save configuration
    config_path = output_path.parent / f"{output_path.stem}_config.json"
    with open(config_path, 'w') as f:
        config_data = {
            'args': vars(args),
            'model_info': model_info,
            'timestamp': datetime.now().isoformat()
        }
        json.dump(config_data, f, indent=2)

    print(f"\n✓ Evaluation completed successfully!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
