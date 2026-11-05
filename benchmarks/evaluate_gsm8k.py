#!/usr/bin/env python3
"""
Evaluation script for Vision-Language Models on GSM8K dataset
Supports: Pixtral, Gemma, Qwen (7B/32B), InternLM
Handles grade school math word problems with numerical answers
"""
import os
import sys
import argparse
import json
import pdb
import re
import logging
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from typing import Dict, Any, Optional, List

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core import get_model, get_dataset, PredictionPipeline

# Import shared mode utilities
from eval_modes import (
    add_mode_args, validate_mode_args,
    evaluate_from_predictions as generic_evaluate_from_predictions,
    run_prediction_only as generic_run_prediction_only,
    extract_numerical_answer, check_numerical_correctness,
    get_numerical_ground_truth, format_numerical_prompt, build_numerical_metadata
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Vision-Language Models on GSM8K dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate on GSM8K with rendered images (questions embedded in images)
  python benchmarks/evaluate_gsm8k.py --model qwen7b --dataset /path/to/gsm8k_test --data_type image

  # Evaluate with text mode
  python benchmarks/evaluate_gsm8k.py --model pixtral --dataset /path/to/gsm8k_test/gsm8k_test.jsonl --data_type text

  # Batch evaluation
  python benchmarks/evaluate_gsm8k.py --model qwen32b --dataset /path/to/gsm8k_test \\
    --batch_size 4 --max_tokens 512

  # Evaluate with OCR V2 (Model two-step)
  python benchmarks/evaluate_gsm8k.py --model qwen32b --dataset /path/to/gsm8k_test \\
    --data_type ocr_v2 --ocr_confidence 0.5

Available models: pixtral, gemma, gemmae2b, gemmae4b, qwen, qwen2, qwen7b, qwen32b, internlm, gpt5
        """
    )

    # Required arguments
    parser.add_argument('--model', type=str, required=True,
                       choices=['pixtral', 'gemma', 'gemmae2b', 'gemmae4b', 'qwen', 'qwen2', 'qwen7b', 'qwen32b', 'internlm', 'gpt5', 'gpt-5'],
                       help='Model to evaluate')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to GSM8K dataset (directory or JSONL file)')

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
                       help='Type of data processing (image/text modes or OCR modes: ocr_v1/ocr_v2/ocr_v3/ocr)')
    parser.add_argument('--split', type=str, default='test',
                       choices=['test', 'train'],
                       help='Dataset split to use')

    # Processing options
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for inference')
    parser.add_argument('--start_idx', type=int, default=None,
                       help='Start index for processing subset')
    parser.add_argument('--end_idx', type=int, default=None,
                       help='End index for processing subset')

    # Generation parameters
    parser.add_argument('--max_tokens', type=int, default=512,
                       help='Maximum new tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.1,
                       help='Sampling temperature')

    # OCR parameters (only used when data_type is ocr_v1/v2/v3)
    parser.add_argument('--ocr_confidence', type=float, default=0.5,
                       help='OCR confidence threshold (0.3-0.7, default: 0.5) - only used with data_type=ocr_v1/v2/v3')

    # Output configuration
    parser.add_argument('--output_dir', type=str, default='./results',
                       help='Output directory for results')
    parser.add_argument('--output_prefix', type=str, default=None,
                       help='Prefix for output files')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save individual predictions (can be large)')

    # Execution options
    parser.add_argument('--dry_run', action='store_true',
                       help='Run evaluation on only the first 10 samples for testing')
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')

    # GSM8K-specific options
    parser.add_argument('--relaxed_accuracy', action='store_true',
                       help='Use relaxed accuracy for numerical answers (allows small differences)')
    parser.add_argument('--extract_answer', action='store_true', default=True,
                       help='Attempt to extract answer from verbose responses')

    # Mode selection
    add_mode_args(parser)

    return parser.parse_args()


def validate_args(args):
    """Validate command line arguments"""
    errors = validate_mode_args(args)

    # Check dataset path
    if not os.path.exists(args.dataset):
        errors.append(f"Dataset path does not exist: {args.dataset}")

    # Check batch size for specific models
    if args.model == 'pixtral' and args.batch_size > 8:
        print(f"Warning: Large batch size ({args.batch_size}) with Pixtral may cause memory issues")

    if errors:
        for error in errors:
            print(f"Error: {error}")
        return False

    return True


def get_model_info(model_type, model_name=None):
    """Get model information"""
    model_configs = {
        'pixtral': {
            'default_name': 'mistralai/Pixtral-12B-2409',
            'supports_batch': True,
            'recommended_batch_size': 4,
            'memory_usage': 'high'
        },
        'gemma': {
            'default_name': 'google/gemma-3n-E4B-it',
            'supports_batch': True,
            'recommended_batch_size': 8,
            'memory_usage': 'medium'
        },
        'gemmae2b': {
            'default_name': 'google/gemma-3n-E2B-it',
            'supports_batch': True,
            'recommended_batch_size': 16,
            'memory_usage': 'low'
        },
        'gemmae4b': {
            'default_name': 'google/gemma-3n-E4B-it',
            'supports_batch': True,
            'recommended_batch_size': 8,
            'memory_usage': 'medium'
        },
        'qwen': {
            'default_name': 'Qwen/Qwen2-VL-7B-Instruct',
            'supports_batch': True,
            'recommended_batch_size': 8,
            'memory_usage': 'medium'
        },
        'qwen2': {
            'default_name': 'Qwen/Qwen2-VL-7B-Instruct',
            'supports_batch': True,
            'recommended_batch_size': 8,
            'memory_usage': 'medium'
        },
        'qwen7b': {
            'default_name': 'Qwen/Qwen2.5-VL-7B-Instruct',
            'supports_batch': True,
            'recommended_batch_size': 8,
            'memory_usage': 'medium'
        },
        'qwen32b': {
            'default_name': 'Qwen/Qwen2.5-VL-32B-Instruct',
            'supports_batch': True,
            'recommended_batch_size': 2,
            'memory_usage': 'very_high'
        },
        'internlm': {
            'default_name': 'OpenGVLab/InternVL3-8B',
            'supports_batch': True,
            'recommended_batch_size': 8,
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

    if model_type not in model_configs:
        raise ValueError(f"Unknown model type: {model_type}")

    config = model_configs[model_type].copy()
    config['model_name'] = model_name or config['default_name']

    return config


def extract_numerical_answer(text: str) -> str:
    """
    Extract numerical answer from model output for GSM8K evaluation

    Args:
        text: Model output text

    Returns:
        Extracted numerical answer as string
    """
    if not text:
        return ""

    text = text.strip()

    # First, check for answers enclosed in <answer> tags
    answer_match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL | re.IGNORECASE)
    if answer_match:
        extracted = answer_match.group(1).strip()
        # Remove any non-numeric characters except minus sign and decimal point
        extracted = re.sub(r'[^\d\-.]', '', extracted)
        return extracted

    # Check for \boxed{} format (used by Qwen32B and other models)
    boxed_match = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed_match:
        extracted = boxed_match.group(1).strip()
        # Remove any non-numeric characters except minus sign and decimal point
        extracted = re.sub(r'[^\d\-.]', '', extracted)
        return extracted

    # Look for patterns like "The answer is X" or "Answer: X"
    patterns = [
        r'[Aa]nswer[:\s]+([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'[Tt]he answer is[:\s]+([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'[Ee]quals?[:\s]+([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'[Rr]esult[:\s]+([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'=\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'\$([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',  # Dollar amounts
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            # Remove commas from numbers
            number = match.group(1).replace(',', '')
            return number

    # Fallback: extract the last number in the text
    numbers = re.findall(r'([+-]?\d+(?:,\d{3})*(?:\.\d+)?)', text)
    if numbers:
        # Remove commas and return last number
        return numbers[-1].replace(',', '')

    return text[:100]  # Return truncated text as last resort


def normalize_numerical_answer(answer: str) -> str:
    """
    Normalize numerical answer by removing commas and converting to number

    Args:
        answer: Answer string (possibly with commas)

    Returns:
        Normalized answer string
    """
    if not answer:
        return ""

    # Remove commas
    answer = str(answer).replace(',', '').strip()

    # Try to convert to int/float and back to string for normalization
    try:
        # Try int first
        num = int(float(answer))
        return str(num)
    except (ValueError, TypeError):
        try:
            # Try float
            num = float(answer)
            # Remove unnecessary decimal points
            if num == int(num):
                return str(int(num))
            return str(num)
        except (ValueError, TypeError):
            return answer


def evaluate_answer(predicted: str, ground_truth: str, relaxed: bool = False) -> bool:
    """
    Evaluate if predicted answer matches ground truth for GSM8K

    Args:
        predicted: Predicted answer
        ground_truth: Ground truth answer
        relaxed: Use relaxed matching for numerical answers

    Returns:
        Boolean indicating if answer is correct
    """
    if not predicted or not ground_truth:
        return False

    # Normalize both answers
    pred_norm = normalize_numerical_answer(predicted)
    gt_norm = normalize_numerical_answer(ground_truth)

    # Exact match after normalization
    if pred_norm == gt_norm:
        return True

    # Numerical comparison
    try:
        pred_num = float(pred_norm)
        gt_num = float(gt_norm)

        # Exact numerical match
        if pred_num == gt_num:
            return True

        # Relaxed matching
        if relaxed:
            # Allow small relative or absolute error
            rel_error = abs(pred_num - gt_num) / (abs(gt_num) + 1e-10)
            abs_error = abs(pred_num - gt_num)

            # GSM8K typically expects exact answers, but allow tiny floating point errors
            rel_threshold = 0.01  # 1% relative error
            abs_threshold = 0.1   # 0.1 absolute error

            if rel_error < rel_threshold or abs_error < abs_threshold:
                return True

    except (ValueError, TypeError):
        pass

    return False


def print_configuration(args, model_info):
    """Print evaluation configuration"""
    print(f"\n{'='*60}")
    print("GSM8K EVALUATION CONFIGURATION")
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
    print(f"  Extract answer: {args.extract_answer}")
    print(f"  Relaxed accuracy: {args.relaxed_accuracy}")

    if args.data_type in ['ocr_v1', 'ocr_v2', 'ocr_v3']:
        print(f"\nOCR Settings:")
        print(f"  Mode: {args.data_type}")
        print(f"  Confidence Threshold: {args.ocr_confidence}")

    print(f"Output: {args.output_dir}")
    print(f"{'='*60}")


def create_output_filename(args, model_info):
    """Create output filename based on configuration"""
    parts = []

    # Model short name
    model_short = args.model
    parts.append(model_short)

    # Dataset name
    dataset_path = Path(args.dataset)
    if dataset_path.is_file():
        dataset_name = dataset_path.stem
    else:
        dataset_name = dataset_path.name
    parts.append(dataset_name)

    # Data type
    parts.append(args.data_type)

    # Custom prefix if provided
    if args.output_prefix:
        parts.insert(0, args.output_prefix)

    return '_'.join(parts)


def compute_gsm8k_metrics(predictions, dataset, args):
    """
    Compute GSM8K-specific metrics
    """
    metrics = {
        'total': len(predictions),
        'correct': 0,
        'accuracy': 0.0,
        'errors': []
    }

    for pred in predictions:
        # Handle both PredictionResult objects and dictionaries
        if hasattr(pred, 'sample_idx'):
            # It's a PredictionResult object from pipeline
            idx = pred.sample_idx
            raw_prediction = pred.raw_response
            prediction_text = pred.prediction
        else:
            # It's a dictionary (legacy format)
            idx = pred.get('idx', pred.get('sample_idx', 0))
            raw_prediction = pred.get('raw_response', pred.get('prediction', ''))
            prediction_text = pred.get('prediction', '')

        sample = dataset.get_sample(idx)

        # Extract numerical answer from prediction
        if args.extract_answer:
            predicted_answer = extract_numerical_answer(raw_prediction or prediction_text)
        else:
            predicted_answer = prediction_text or raw_prediction

        # Evaluate answer
        is_correct = evaluate_answer(
            predicted_answer,
            sample.answer,
            relaxed=args.relaxed_accuracy
        )

        # Update PredictionResult objects to reflect correct evaluation
        if hasattr(pred, 'sample_idx'):
            pred.is_correct = is_correct

        # Store extracted answer and correctness (only for dict format)
        if not hasattr(pred, 'sample_idx'):
            pred['extracted_answer'] = predicted_answer
            pred['correct'] = is_correct

        if is_correct:
            metrics['correct'] += 1

        # Track errors for analysis
        if not is_correct and args.verbose:
            metrics['errors'].append({
                'idx': idx,
                'question': sample.question[:200] if hasattr(sample, 'question') else 'N/A',
                'predicted': predicted_answer,
                'ground_truth': sample.answer,
                'full_prediction': raw_prediction[:500] if raw_prediction else prediction_text[:500]
            })

    # Compute accuracy
    metrics['accuracy'] = metrics['correct'] / metrics['total'] if metrics['total'] > 0 else 0.0

    return metrics


def evaluate_from_predictions(args):
    """Evaluate from existing predictions file using shared numerical helpers"""
    dataset = get_dataset(
        dataset_type='gsm8k',
        data_path=args.dataset,
        data_type=args.data_type,
        split=args.split,
        batch_size=1,
        start_idx=args.start_idx,
        end_idx=args.end_idx
    )

    # Create correctness checker with relaxed option
    def check_correctness(predicted, ground_truth, pred_dict):
        return check_numerical_correctness(predicted, ground_truth, pred_dict, relaxed=args.relaxed_accuracy)

    return generic_evaluate_from_predictions(
        args=args,
        dataset=dataset,
        dataset_name='gsm8k',
        answer_extractor=lambda pred: pred.get('prediction') or pred.get('predicted_answer'),
        ground_truth_getter=get_numerical_ground_truth,
        correctness_checker=check_correctness,
        script_name="evaluate_gsm8k.py"
    )


def run_prediction_only(args, model, dataset, model_info):
    """Run prediction only using shared numerical helpers"""
    return generic_run_prediction_only(
        args=args,
        model=model,
        dataset=dataset,
        dataset_name='gsm8k',
        prompt_formatter=format_numerical_prompt,
        answer_extractor=extract_numerical_answer,
        metadata_builder=build_numerical_metadata,
        script_name="evaluate_gsm8k.py"
    )


def main():
    args = parse_args()

    # Handle evaluate-only mode
    if args.mode == 'evaluate':
        if not validate_args(args):
            return 1
        return evaluate_from_predictions(args)

    # Validate arguments for predict or both modes
    if not validate_args(args):
        print("\nExiting due to validation errors")
        return 1

    # Get model information
    model_info = get_model_info(args.model, args.model_name)

    # For dry run, limit to 10 samples
    if args.dry_run:
        original_end_idx = args.end_idx
        if args.end_idx is None or args.end_idx - (args.start_idx or 0) > 10:
            args.end_idx = (args.start_idx or 0) + 10

    # Print configuration
    print_configuration(args, model_info)

    if args.dry_run:
        print("\n" + "="*60)
        print("DRY RUN MODE: Processing only first 10 samples")
        if original_end_idx != args.end_idx:
            print(f"  Adjusted range: [{args.start_idx or 0}, {args.end_idx})")
        print("="*60)

    print(f"\n{'='*20} STARTING EVALUATION {'='*20}")

    # 1. Load model
    print(f"\n1. Loading {args.model} model...")

    model_kwargs = {}
    if args.cache_dir:
        model_kwargs['cache_dir'] = args.cache_dir

    # Add model-specific arguments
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
    print(f"\n2. Loading GSM8K dataset...")

    dataset = get_dataset(
        dataset_type='gsm8k',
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

    # 3. Create pipeline and evaluate
    print(f"\n3. Running evaluation...")

    # Create pipeline with OCR support if data_type is OCR mode
    pipeline_kwargs = {}
    if args.data_type in ['ocr_v1', 'ocr_v2', 'ocr_v3']:
        pipeline_kwargs['ocr_mode'] = args.data_type
        pipeline_kwargs['ocr_confidence'] = args.ocr_confidence
        pipeline_kwargs['dataset_type'] = 'gsm8k'

    pipeline = PredictionPipeline(model=model, **pipeline_kwargs)

    # Generation parameters
    gen_kwargs = {}
    if args.temperature > 0:
        gen_kwargs['temperature'] = args.temperature

    # Choose evaluation method
    # IMPORTANT: OCR modes require sequential evaluation
    if args.data_type in ['ocr_v1', 'ocr_v2', 'ocr_v3']:
        if args.batch_size > 1:
            print(f"Note: OCR mode requires sequential evaluation (batch_size forced to 1)")

        results = pipeline.evaluate_dataset(
            dataset=dataset,
            max_new_tokens=args.max_tokens,
            show_progress=True,
            **gen_kwargs
        )
    elif (args.batch_size > 1 and
          model_info.get('supports_batch', False) and
          hasattr(model, 'batch_generate')):
        print(f"Using batch evaluation (batch_size={args.batch_size})")
        results = pipeline.batch_evaluate(
            dataset=dataset,
            batch_size=args.batch_size,
            max_new_tokens=args.max_tokens,
            show_progress=True,
            **gen_kwargs
        )
    else:
        if args.batch_size > 1:
            print(f"Note: Using sequential evaluation (batch not supported by {args.model})")

        results = pipeline.evaluate_dataset(
            dataset=dataset,
            max_new_tokens=args.max_tokens,
            show_progress=True,
            **gen_kwargs
        )

    print(f"✓ Evaluation completed")

    # 4. Compute GSM8K-specific metrics
    print(f"\n4. Computing GSM8K metrics...")

    gsm8k_metrics = compute_gsm8k_metrics(
        results.predictions,
        dataset,
        args
    )

    # Add metrics to results
    results.gsm8k_metrics = gsm8k_metrics
    results.accuracy = gsm8k_metrics['accuracy']
    results.correct_predictions = gsm8k_metrics['correct']

    # 5. Save results
    print(f"\n5. Saving results...")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename
    output_filename = create_output_filename(args, model_info)
    output_path = output_dir / f"{output_filename}.json"

    # Save main results
    results_data = {
        'model': args.model,
        'model_name': model_info['model_name'],
        'dataset': str(args.dataset),
        'data_type': args.data_type,
        'split': args.split,
        'metrics': gsm8k_metrics,
        'inference_time': results.inference_time,
        'timestamp': datetime.now().isoformat()
    }

    with open(output_path, 'w') as f:
        json.dump(results_data, f, indent=2)

    # Save predictions if requested
    if args.save_predictions:
        predictions_path = output_path.with_suffix('.jsonl')
        with open(predictions_path, 'w') as f:
            for pred in results.predictions:
                f.write(json.dumps(asdict(pred)) + '\n')
        print(f"  Predictions saved: {predictions_path}")

    # Save summary
    summary_path = output_path.parent / f'{output_path.stem}_summary.txt'
    with open(summary_path, 'w') as f:
        f.write(f"GSM8K Evaluation Summary\n")
        f.write(f"{'='*60}\n")
        f.write(f"Model: {args.model} ({model_info['model_name']})\n")
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Data type: {args.data_type}\n")
        f.write(f"Split: {args.split}\n")
        f.write(f"Extract answer: {args.extract_answer}\n")
        f.write(f"Relaxed accuracy: {args.relaxed_accuracy}\n")
        f.write(f"\nOverall Results:\n")
        f.write(f"  Total samples: {gsm8k_metrics['total']}\n")
        f.write(f"  Correct: {gsm8k_metrics['correct']}\n")
        f.write(f"  Accuracy: {gsm8k_metrics['accuracy']:.4f}\n")
        f.write(f"\nInference time: {results.inference_time:.2f}s\n")
        f.write(f"Average per sample: {results.inference_time/gsm8k_metrics['total']:.2f}s\n")

        # Add error analysis if verbose
        if args.verbose and gsm8k_metrics['errors']:
            f.write(f"\nError Analysis (First 10 errors):\n")
            for i, error in enumerate(gsm8k_metrics['errors'][:10]):
                f.write(f"  {i+1}. Question: {error['question']}\n")
                f.write(f"     Predicted: {error['predicted']}\n")
                f.write(f"     Correct: {error['ground_truth']}\n\n")

    print(f"✓ Results saved:")
    print(f"  Main results: {output_path}")
    print(f"  Summary: {summary_path}")

    # 6. Print summary
    print(f"\n{'='*20} EVALUATION RESULTS {'='*20}")
    print(f"Model: {args.model}")
    print(f"Dataset: {Path(args.dataset).name}")
    print(f"Data type: {args.data_type}")
    print(f"\nOverall Performance:")
    print(f"  Total samples: {gsm8k_metrics['total']}")
    print(f"  Correct predictions: {gsm8k_metrics['correct']}")
    print(f"  Accuracy: {gsm8k_metrics['accuracy']:.4f}")

    print(f"\nInference Time:")
    print(f"  Total: {results.inference_time:.2f}s")
    print(f"  Per sample: {results.inference_time/gsm8k_metrics['total']:.2f}s")

    # Save configuration for reproducibility
    config_path = output_path.parent / f"{output_path.stem}_config.json"
    with open(config_path, 'w') as f:
        config_data = {
            'args': vars(args),
            'model_info': model_info,
            'timestamp': datetime.now().isoformat()
        }
        json.dump(config_data, f, indent=2)

    print(f"\n✓ Evaluation completed successfully!")

    if args.verbose and gsm8k_metrics['errors']:
        print(f"\n--- Error Analysis ---")
        print(f"Total errors: {len(gsm8k_metrics['errors'])}")
        print(f"Sample errors (first 3):")
        for i, error in enumerate(gsm8k_metrics['errors'][:3]):
            print(f"  {i+1}. Q: {error['question'][:100]}...")
            print(f"     Predicted: '{error['predicted']}'")
            print(f"     Correct: '{error['ground_truth']}'")
            print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
