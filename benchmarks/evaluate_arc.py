#!/usr/bin/env python3
"""
Evaluation script for Vision-Language Models on ARC-Challenge datasets
Supports: Pixtral, Gemma, Qwen (7B/32B), InternLM
"""
import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core import get_model, get_dataset, PredictionPipeline
from core.pipeline import PredictionResult, EvaluationResults
import glob

# Import shared mode utilities
from eval_modes import (
    add_mode_args, validate_mode_args, add_eval_mode_args,
    evaluate_from_predictions, run_prediction_only,
    extract_mc_answer, check_mc_correctness, get_mc_ground_truth,
    format_mc_prompt, build_mc_metadata,
    evaluate_mc_answer, extract_answer_from_tags
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Vision-Language Models on ARC-Challenge datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate Qwen 7B on image-based ARC-Challenge
  python benchmarks/evaluate_arc.py --model qwen7b --dataset /path/to/arc/images --data_type image

  # Evaluate Pixtral on specific ARC-Challenge subject
  python benchmarks/evaluate_arc.py --model pixtral --dataset /path/to/arc/formal_logic --data_type image

  # Evaluate Gemma on text-based ARC-Challenge
  python benchmarks/evaluate_arc.py --model gemma --dataset /path/to/arc/text --data_type text

  # Batch evaluation with custom settings
  python benchmarks/evaluate_arc.py --model qwen32b --dataset /path/to/arc/images \\
    --batch_size 4 --max_tokens 256 --prompt_style cot

  # Evaluate with OCR V1 (EasyOCR)
  python benchmarks/evaluate_arc.py --model qwen7b --dataset /path/to/arc/images \\
    --data_type ocr_v1 --ocr_confidence 0.5

  # Evaluate with OCR V2 (Model two-step)
  python benchmarks/evaluate_arc.py --model qwen32b --dataset /path/to/arc/images \\
    --data_type ocr_v2 --ocr_confidence 0.5

  # Evaluate with OCR V3 (End-to-end)
  python benchmarks/evaluate_arc.py --model qwen32b --dataset /path/to/arc/images \\
    --data_type ocr_v3

  # PREDICTION ONLY: Generate outputs without evaluation
  python benchmarks/evaluate_arc.py --model qwen7b --dataset /path/to/arc \\
    --data_type text --mode predict --output_prefix my_run

  # EVALUATE ONLY: Score existing predictions from a file
  python benchmarks/evaluate_arc.py --mode evaluate \\
    --predictions_file results/my_run_predictions.jsonl \\
    --dataset /path/to/arc --model qwen7b

Available models: pixtral, gemma, gemmae2b, gemmae4b, qwen, qwen2, qwen7b, qwen32b, internlm, gpt5
Available modes: predict (outputs only), evaluate (score existing), both (default)
        """
    )
    
    # Required arguments
    parser.add_argument('--model', type=str, required=True,
                       choices=['pixtral', 'gemma', 'gemmae2b', 'gemmae4b', 'qwen', 'qwen2', 'qwen7b', 'qwen32b', 'internlm', 'gpt5', 'gpt-5'],
                       help='Model to evaluate')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to ARC-Challenge dataset (directory or file)')
    
    # Model configuration
    parser.add_argument('--model_name', type=str, default=None,
                       help='Specific model name/path (optional, uses default if not provided)')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to use for inference')
    parser.add_argument('--cache_dir', type=str, default=None,
                       help='Cache directory for model files')
    
    # Dataset configuration
    parser.add_argument('--data_type', type=str, default='image',
                       choices=['image', 'text', 'mixed', 'mixed_ablate', 'mixed_ablate2', 'ocr_v1', 'ocr_v2', 'ocr_v3', 'ocr'],
                       help='Type of data processing (image/text/mixed modes or OCR modes: ocr_v1/ocr_v2/ocr_v3/ocr)')
    parser.add_argument('--split', type=str, default='test',
                       choices=['train', 'dev', 'test'],
                       help='Dataset split to use')
    
    # Processing options
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for inference')
    parser.add_argument('--start_idx', type=int, default=None,
                       help='Start index for processing subset')
    parser.add_argument('--end_idx', type=int, default=None,
                       help='End index for processing subset')
    
    # Generation parameters
    parser.add_argument('--max_tokens', type=int, default=1024,
                       help='Maximum new tokens to generate')
    parser.add_argument('--prompt_style', type=str, default='default',
                       choices=['default', 'cot', 'mixed'],
                       help='Prompting style (default, chain-of-thought, or mixed)')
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
    parser.add_argument('--fast_mode', action='store_true',
                       help='Use fast mode for Gemma models (bypasses some abstractions)')
    parser.add_argument('--combine_results', action='store_true',
                       help='Combine results from multiple partial runs and compute final metrics')

    # Mode selection: predict only, evaluate only, or both (default)
    add_mode_args(parser)

    # Evaluation mode: classical, strict, or lenient
    add_eval_mode_args(parser)

    return parser.parse_args()


def validate_args(args):
    """Validate command line arguments"""
    errors = validate_mode_args(args)

    # Check dataset path (needed for both predict and evaluate modes)
    if not os.path.exists(args.dataset):
        errors.append(f"Dataset path does not exist: {args.dataset}")
    
    # Check batch size for specific models
    if args.model == 'pixtral' and args.batch_size > 8:
        print(f"Warning: Large batch size ({args.batch_size}) with Pixtral may cause memory issues")
    
    # Check data type compatibility
    dataset_path = Path(args.dataset)
    if dataset_path.is_file():
        if args.data_type == 'image' and not dataset_path.suffix == '.jsonl':
            errors.append("Image data_type requires directory or JSONL file")
        if args.data_type == 'text' and dataset_path.suffix != '.jsonl':
            errors.append("Text data_type requires JSONL file")
    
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
        'qwen2': {
            'default_name': 'Qwen/Qwen2-VL-7B-Instruct',
            'supports_batch': False,
            'recommended_batch_size': 1,
            'memory_usage': 'medium'
        },
        'qwen7b': {
            'default_name': 'Qwen/Qwen2.5-VL-7B-Instruct',
            'supports_batch': False,
            'recommended_batch_size': 1,
            'memory_usage': 'medium'
        },
        'qwen32b': {
            'default_name': 'Qwen/Qwen2.5-VL-32B-Instruct',
            'supports_batch': False,
            'recommended_batch_size': 1,
            'memory_usage': 'very_high'
        },
        'internlm': {
            'default_name': 'OpenGVLab/InternVL3-8B',
            'supports_batch': False,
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
    
    config = model_configs.get(model_type, {})
    config['model_name'] = model_name or config.get('default_name', 'unknown')
    
    return config


def print_configuration(args, model_info):
    """Print evaluation configuration"""
    print("=" * 60)
    print("ARC-Challenge EVALUATION CONFIGURATION")
    print("=" * 60)
    
    print(f"Model: {args.model}")
    print(f"  Name: {model_info['model_name']}")
    print(f"  Device: {args.device}")
    print(f"  Batch Support: {model_info.get('supports_batch', False)}")
    print(f"  Memory Usage: {model_info.get('memory_usage', 'unknown')}")
    
    print(f"\nDataset: {args.dataset}")
    print(f"  Data Type: {args.data_type}")
    print(f"  Split: {args.split}")
    
    if args.start_idx is not None or args.end_idx is not None:
        print(f"  Range: {args.start_idx or 0} to {args.end_idx or 'end'}")
    
    print(f"\nGeneration Settings:")
    print(f"  Prompt Style: {args.prompt_style}")
    print(f"  Max Tokens: {args.max_tokens}")
    print(f"  Temperature: {args.temperature}")
    print(f"  Batch Size: {args.batch_size}")

    if args.data_type in ['ocr_v1', 'ocr_v2', 'ocr_v3']:
        print(f"\nOCR Settings:")
        print(f"  Mode: {args.data_type}")
        print(f"  Confidence Threshold: {args.ocr_confidence}")
    
    print(f"\nOutput:")
    print(f"  Directory: {args.output_dir}")
    print(f"  Save Predictions: {args.save_predictions}")
    
    print("=" * 60)


def create_output_filename(args, model_info):
    """Create output filename based on configuration"""
    if args.output_prefix:
        prefix = args.output_prefix
    else:
        # Extract dataset name
        dataset_path = Path(args.dataset)
        if dataset_path.is_file():
            dataset_name = dataset_path.stem.replace(f'_{args.split}', '')
        else:
            dataset_name = dataset_path.name
        
        # Create prefix
        model_short = args.model
        prefix = f"{model_short}_{dataset_name}_{args.data_type}"

        if args.prompt_style != 'default':
            prefix += f"_{args.prompt_style}"

        if args.start_idx is not None:
            prefix += f"_{args.start_idx}-{args.end_idx or 'end'}"
    return f"{prefix}"


def combine_partial_results(args):
    """Combine results from multiple partial runs"""
    print("=" * 60)
    print("COMBINING PARTIAL RESULTS")
    print("=" * 60)

    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        print(f"Error: Output directory does not exist: {output_dir}")
        return 1

    # Find all partial result files matching the pattern
    if args.output_prefix:
        pattern = f"{args.output_prefix}_*-*.jsonl"
    else:
        # Try to match any partial results
        pattern = "*_*-*.jsonl"

    jsonl_files = sorted(output_dir.glob(pattern))

    if not jsonl_files:
        print(f"Error: No partial result files found matching pattern: {pattern}")
        print(f"Searched in: {output_dir}")
        return 1

    print(f"\nFound {len(jsonl_files)} partial result files:")
    for f in jsonl_files:
        print(f"  - {f.name}")

    # Load all predictions from partial results
    all_predictions = []
    seen_indices = set()

    for jsonl_file in jsonl_files:
        print(f"\nLoading predictions from {jsonl_file.name}...")
        count = 0
        with open(jsonl_file, 'r') as f:
            for line in f:
                if line.strip():
                    pred_data = json.loads(line)
                    # Convert dict back to PredictionResult
                    pred = PredictionResult(**pred_data)

                    # Check for duplicates
                    if pred.sample_idx in seen_indices:
                        print(f"  Warning: Duplicate sample_idx {pred.sample_idx}, skipping")
                        continue

                    seen_indices.add(pred.sample_idx)
                    all_predictions.append(pred)
                    count += 1
        print(f"  Loaded {count} predictions")

    # Sort predictions by sample_idx
    all_predictions.sort(key=lambda x: x.sample_idx)

    print(f"\nTotal unique predictions: {len(all_predictions)}")

    # Calculate combined metrics
    correct_count = sum(1 for pred in all_predictions if pred.is_correct)
    total_samples = len(all_predictions)
    accuracy = correct_count / total_samples if total_samples > 0 else 0
    total_inference_time = sum(pred.inference_time for pred in all_predictions if pred.inference_time)

    # Get dataset name and model name from first prediction
    dataset_name = all_predictions[0].dataset_name if all_predictions else 'unknown'
    model_name = args.model

    # Calculate category results if available
    category_results = {}
    for pred in all_predictions:
        if pred.metadata and 'category' in pred.metadata:
            category = pred.metadata['category']
            if category not in category_results:
                category_results[category] = {'total': 0, 'correct': 0, 'accuracy': 0}
            category_results[category]['total'] += 1
            if pred.is_correct:
                category_results[category]['correct'] += 1

    # Calculate category accuracies
    for category in category_results:
        stats = category_results[category]
        stats['accuracy'] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0

    # Create combined results
    combined_results = EvaluationResults(
        dataset_name=dataset_name,
        total_samples=total_samples,
        correct_predictions=correct_count,
        accuracy=accuracy,
        predictions=all_predictions,
        category_results=category_results if category_results else None,
        inference_time=total_inference_time,
        model_name=model_name
    )

    # Generate output filename for combined results
    if args.output_prefix:
        output_filename = f"{args.output_prefix}_combined"
    else:
        output_filename = f"{model_name}_combined"

    output_path = output_dir / f"{output_filename}.json"

    # Save combined results
    print(f"\nSaving combined results...")
    combined_results.save(str(output_path))

    print(f"✓ Combined results saved:")
    print(f"  Main results: {output_path}")
    print(f"  JSONL predictions: {output_path.with_suffix('.jsonl')}")
    print(f"  Summary: {output_path.parent / f'{output_path.stem}_summary.txt'}")

    # Print summary
    print(f"\n{'='*20} COMBINED RESULTS {'='*20}")
    print(f"Model: {combined_results.model_name}")
    print(f"Dataset: {combined_results.dataset_name}")
    print(f"Total samples: {combined_results.total_samples}")
    print(f"Correct predictions: {combined_results.correct_predictions}")
    print(f"Accuracy: {combined_results.accuracy:.4f}")
    print(f"Total inference time: {combined_results.inference_time:.2f}s")
    if combined_results.total_samples > 0:
        print(f"Average time per sample: {combined_results.inference_time/combined_results.total_samples:.2f}s")

    # Category results if available
    if combined_results.category_results:
        print(f"\nCategory Results:")
        for category, cat_results in combined_results.category_results.items():
            print(f"  {category.upper()}: {cat_results['accuracy']:.4f} "
                 f"({cat_results['correct']}/{cat_results['total']})")

    print(f"\n✓ Results combination completed successfully!")
    return 0


def evaluate_from_predictions(args):
    """Evaluate from existing predictions file (evaluate-only mode)"""
    print("=" * 60)
    print("EVALUATE-ONLY MODE")
    print("=" * 60)
    print(f"Loading predictions from: {args.predictions_file}")
    print(f"Ground truth dataset: {args.dataset}")
    print(f"Evaluation mode: {args.eval_mode}")

    # Load predictions from JSONL file as dicts
    predictions = []
    with open(args.predictions_file, 'r') as f:
        for line in f:
            if line.strip():
                pred_data = json.loads(line)
                predictions.append(pred_data)

    print(f"Loaded {len(predictions)} predictions")

    # Load dataset for ground truth
    print("\nLoading dataset for ground truth...")
    dataset = get_dataset(
        dataset_type='arc',
        data_path=args.dataset,
        data_type=args.data_type,
        split=args.split,
        batch_size=1,
        start_idx=args.start_idx,
        end_idx=args.end_idx
    )
    print(f"Dataset loaded: {len(dataset)} samples")

    # Re-evaluate predictions against ground truth
    correct_count = 0
    total_samples = len(predictions)
    category_results = {}

    for pred in predictions:
        # Get predicted answer
        predicted = pred.get('prediction') or pred.get('predicted_answer')

        # Get ground truth - prefer answer_key from metadata (letter answer)
        metadata = pred.get('metadata', {})
        ground_truth = metadata.get('answer_key') if metadata else None

        # If no answer_key in metadata, try to get from dataset
        if ground_truth is None:
            sample_idx = pred.get('sample_idx', 0) - (args.start_idx or 0)
            if 0 <= sample_idx < len(dataset):
                sample = dataset[sample_idx]
                # Handle both dict and DataSample objects, prefer answer_key for letter answers
                if hasattr(sample, 'get'):
                    ground_truth = sample.get('answer_key')
                    if not ground_truth:
                        answer = sample.get('answer', sample.get('label', ''))
                        # Convert numeric index to letter if needed
                        if isinstance(answer, int) and 0 <= answer <= 4:
                            ground_truth = chr(65 + answer)  # 0->A, 1->B, etc.
                        else:
                            ground_truth = answer
                else:
                    ground_truth = getattr(sample, 'answer_key', None)
                    if not ground_truth:
                        answer = getattr(sample, 'answer', None) or getattr(sample, 'label', '')
                        # Convert numeric index to letter if needed
                        if isinstance(answer, int) and 0 <= answer <= 4:
                            ground_truth = chr(65 + answer)
                        else:
                            ground_truth = answer

        # Get choices from dataset sample for lenient mode
        choices = None
        if 0 <= sample_idx < len(dataset):
            sample = dataset[sample_idx]
            if hasattr(sample, 'get'):
                choices = sample.get('choices', [])
            else:
                choices = getattr(sample, 'choices', [])

        # Get raw response for evaluation modes
        raw_response = pred.get('raw_response', predicted or '')

        # Check correctness using the specified eval mode
        is_correct = evaluate_mc_answer(raw_response, ground_truth, choices, args.eval_mode)
        pred['is_correct'] = is_correct
        pred['ground_truth'] = ground_truth
        pred['eval_mode'] = args.eval_mode

        if is_correct:
            correct_count += 1

        # Track category results
        metadata = pred.get('metadata', {})
        if metadata and 'category' in metadata:
            category = metadata['category']
            if category not in category_results:
                category_results[category] = {'total': 0, 'correct': 0, 'accuracy': 0}
            category_results[category]['total'] += 1
            if is_correct:
                category_results[category]['correct'] += 1

    # Calculate category accuracies
    for category in category_results:
        stats = category_results[category]
        stats['accuracy'] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0

    accuracy = correct_count / total_samples if total_samples > 0 else 0
    total_inference_time = sum(pred.get('inference_time', 0) or 0 for pred in predictions)

    # Get dataset name from first prediction
    dataset_name = predictions[0].get('dataset_name', 'unknown') if predictions else 'unknown'

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output_prefix:
        output_filename = f"{args.output_prefix}_evaluated"
    else:
        output_filename = f"{args.model}_evaluated"

    output_path = output_dir / f"{output_filename}.json"

    # Create results dict
    results_data = {
        'model_name': args.model,
        'dataset_name': dataset_name,
        'total_samples': total_samples,
        'correct_predictions': correct_count,
        'accuracy': accuracy,
        'inference_time': total_inference_time,
        'category_results': category_results if category_results else None
    }

    # Save main results
    with open(output_path, 'w') as f:
        json.dump(results_data, f, indent=2)

    # Save predictions JSONL
    jsonl_path = output_path.with_suffix('.jsonl')
    with open(jsonl_path, 'w') as f:
        for pred in predictions:
            f.write(json.dumps(pred) + '\n')

    # Save summary
    summary_path = output_path.parent / f'{output_path.stem}_summary.txt'
    with open(summary_path, 'w') as f:
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Evaluation Mode: {args.eval_mode}\n")
        f.write(f"Total Samples: {total_samples}\n")
        f.write(f"Correct: {correct_count}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")

    # Print summary
    print(f"\n{'='*20} EVALUATION RESULTS {'='*20}")
    print(f"Model: {args.model}")
    print(f"Dataset: {dataset_name}")
    print(f"Evaluation Mode: {args.eval_mode}")
    print(f"Total samples: {total_samples}")
    print(f"Correct predictions: {correct_count}")
    print(f"Accuracy: {accuracy:.4f}")

    if category_results:
        print(f"\nCategory Results:")
        for category, cat_stats in category_results.items():
            print(f"  {category.upper()}: {cat_stats['accuracy']:.4f} "
                 f"({cat_stats['correct']}/{cat_stats['total']})")

    print(f"\n✓ Results saved:")
    print(f"  Main results: {output_path}")
    print(f"  JSONL predictions: {jsonl_path}")
    print(f"  Summary: {summary_path}")

    print(f"\n✓ Evaluation completed successfully!")
    return 0


def run_prediction_only(args, model, dataset, model_info):
    """Run prediction only without evaluation metrics"""
    print(f"\n{'='*20} PREDICTION-ONLY MODE {'='*20}")

    # Create pipeline with OCR support if needed
    pipeline_kwargs = {}
    if args.data_type in ['ocr_v1', 'ocr_v2', 'ocr_v3']:
        pipeline_kwargs['ocr_mode'] = args.data_type
        pipeline_kwargs['ocr_confidence'] = args.ocr_confidence
        pipeline_kwargs['dataset_type'] = 'arc'

    pipeline = PredictionPipeline(model=model, **pipeline_kwargs)

    # Generation parameters
    gen_kwargs = {}
    if args.temperature > 0:
        gen_kwargs['temperature'] = args.temperature

    # Run predictions (without computing accuracy)
    print("Running predictions...")

    predictions = []
    from tqdm import tqdm
    import time

    for idx, sample in enumerate(tqdm(dataset, desc="Predicting")):
        start_time = time.time()

        # Handle both dict and DataSample objects
        if hasattr(sample, 'get'):
            text = sample.get('question', sample.get('text', ''))
            image = sample.get('image')
            # Prefer answer_key (letter) over answer (index)
            ground_truth = sample.get('answer_key') or sample.get('answer', sample.get('label', ''))
            choices = sample.get('choices', [])
            metadata = sample.get('metadata', {}) or {}
            # Ensure answer_key is in metadata for later evaluation
            if 'answer_key' not in metadata and sample.get('answer_key'):
                metadata['answer_key'] = sample.get('answer_key')
        else:
            text = getattr(sample, 'question', None) or getattr(sample, 'text', '')
            image = getattr(sample, 'image', None)
            ground_truth = getattr(sample, 'answer_key', None) or getattr(sample, 'answer', None) or getattr(sample, 'label', '')
            choices = getattr(sample, 'choices', [])
            metadata = getattr(sample, 'metadata', {}) or {}
            # Ensure answer_key is in metadata for later evaluation
            if 'answer_key' not in metadata and getattr(sample, 'answer_key', None):
                metadata['answer_key'] = getattr(sample, 'answer_key')

        # Format question with choices for multiple choice
        if choices:
            choice_labels = ['A', 'B', 'C', 'D', 'E']
            formatted_choices = '\n'.join([f"{choice_labels[i]}. {c}" for i, c in enumerate(choices) if i < len(choice_labels)])
            text = f"{text}\n\n{formatted_choices}\n\nAnswer with just the letter (A, B, C, D, or E):"

        response = model.generate(
            text=text,
            image=image,
            max_new_tokens=args.max_tokens,
            **gen_kwargs
        )

        inference_time = time.time() - start_time

        # Extract answer from response (simple extraction for multiple choice)
        predicted_answer = None
        if response:
            response_upper = response.strip().upper()
            # Look for single letter answer (A, B, C, D, E)
            for letter in ['A', 'B', 'C', 'D', 'E']:
                if response_upper.startswith(letter) or f"ANSWER: {letter}" in response_upper or f"ANSWER IS {letter}" in response_upper:
                    predicted_answer = letter
                    break
            # If no letter found, try to extract first letter if response is short
            if not predicted_answer and len(response.strip()) == 1 and response.strip().upper() in 'ABCDE':
                predicted_answer = response.strip().upper()

        # Create prediction result as dict (for JSON serialization)
        pred = {
            'sample_idx': idx + (args.start_idx or 0),
            'question': text,
            'prediction': predicted_answer,
            'raw_response': response,
            'ground_truth': ground_truth,
            'is_correct': None,  # Will be computed in evaluate mode
            'inference_time': inference_time,
            'dataset_name': 'arc',
            'metadata': metadata
        }
        predictions.append(pred)

    print(f"✓ Generated {len(predictions)} predictions")

    # Save predictions only (no accuracy metrics)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output_prefix:
        output_filename = f"{args.output_prefix}_predictions"
    else:
        output_filename = f"{args.model}_predictions"

    output_path = output_dir / f"{output_filename}.jsonl"

    with open(output_path, 'w') as f:
        for pred in predictions:
            f.write(json.dumps(pred, default=str) + '\n')

    print(f"\n✓ Predictions saved: {output_path}")
    print(f"  Total predictions: {len(predictions)}")
    print(f"\nTo evaluate these predictions, run:")
    print(f"  python benchmarks/evaluate_arc.py --mode evaluate \\")
    print(f"    --predictions_file {output_path} \\")
    print(f"    --dataset {args.dataset} --model {args.model}")

    return 0


def main():
    args = parse_args()

    # Handle combine_results mode
    if args.combine_results:
        return combine_partial_results(args)

    # Handle evaluate-only mode (no model loading needed)
    if args.mode == 'evaluate':
        if not validate_args(args):
            return 1
        return evaluate_from_predictions(args)

    # Validate arguments for predict or both modes
    if not validate_args(args):
        return 1

    # Get model information
    model_info = get_model_info(args.model, args.model_name)

    # For dry run, limit to 10 samples BEFORE printing config
    if args.dry_run:
        # Override start and end indices for dry run
        original_end_idx = args.end_idx
        if args.end_idx is None or args.end_idx - (args.start_idx or 0) > 10:
            args.end_idx = (args.start_idx or 0) + 10

    # Print configuration
    print_configuration(args, model_info)

    # Print dry run banner after configuration
    if args.dry_run:
        print("\n" + "="*60)
        print("DRY RUN MODE: Processing only first 10 samples")
        if original_end_idx != args.end_idx:
            print(f"  Adjusted range: [{args.start_idx or 0}, {args.end_idx})")
        print("="*60)
    
    print(f"\n{'='*20} STARTING EVALUATION {'='*20}")
    
    try:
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
        print(f"\n2. Loading dataset...")
        
        dataset = get_dataset(
            dataset_type='arc',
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

            if hasattr(dataset, 'get_category_statistics'):
                cat_stats = dataset.get_category_statistics()
                print(f"  Categories: {list(cat_stats.keys())}")

        # Handle predict-only mode
        if args.mode == 'predict':
            return run_prediction_only(args, model, dataset, model_info)

        # 3. Create pipeline and evaluate (for 'both' mode)
        print(f"\n3. Running evaluation...")

        # Fast mode for Gemma - directly use the model without pipeline overhead
        if args.fast_mode and args.model.startswith('gemma'):
            print("Using fast mode for Gemma model")
            # Direct evaluation without pipeline wrapper - implement later if needed
            # For now, still use pipeline but it's optimized internally

        # Create pipeline with OCR support if data_type is OCR mode
        pipeline_kwargs = {}
        if args.data_type in ['ocr_v1', 'ocr_v2', 'ocr_v3']:
            pipeline_kwargs['ocr_mode'] = args.data_type
            pipeline_kwargs['ocr_confidence'] = args.ocr_confidence
            pipeline_kwargs['dataset_type'] = 'arc'  # Specify dataset type for custom OCR prompts

        pipeline = PredictionPipeline(model=model, **pipeline_kwargs)

        # Generation parameters
        gen_kwargs = {}
        if args.temperature > 0:
            gen_kwargs['temperature'] = args.temperature

        # Choose evaluation method
        if (args.batch_size > 1 and
            model_info.get('supports_batch', False) and
            hasattr(model, 'batch_generate')):
            
            print(f"Using batch evaluation (batch_size={args.batch_size})")
            results = pipeline.batch_evaluate(
                dataset=dataset,
                batch_size=args.batch_size,
                prompt_style=args.prompt_style,
                max_new_tokens=args.max_tokens,
                show_progress=True,
                **gen_kwargs
            )
        else:
            if args.batch_size > 1:
                print(f"Note: Using sequential evaluation (batch not supported by {args.model})")
            
            results = pipeline.evaluate_dataset(
                dataset=dataset,
                prompt_style=args.prompt_style,
                max_new_tokens=args.max_tokens,
                show_progress=True,
                **gen_kwargs
            )
        
        print(f"✓ Evaluation completed")
        
        # 4. Save results
        print(f"\n4. Saving results...")
        
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        output_filename = create_output_filename(args, model_info)
        output_path = output_dir / f"{output_filename}.json"
        
        # Save results
        results.save(str(output_path))
        
        print(f"✓ Results saved:")
        print(f"  Main results: {output_path}")
        print(f"  JSONL predictions: {output_path.with_suffix('.jsonl')}")
        print(f"  Summary: {output_path.parent / f'{output_path.stem}_summary.txt'}")
        
        # 5. Print summary
        print(f"\n{'='*20} EVALUATION RESULTS {'='*20}")
        print(f"Model: {results.model_name}")
        print(f"Dataset: {results.dataset_name}")
        print(f"Total samples: {results.total_samples}")
        print(f"Correct predictions: {results.correct_predictions}")
        print(f"Accuracy: {results.accuracy:.4f}")
        print(f"Total inference time: {results.inference_time:.2f}s")
        print(f"Average time per sample: {results.inference_time/results.total_samples:.2f}s")
        
        # Category results if available
        if results.category_results:
            print(f"\nCategory Results:")
            for category, cat_results in results.category_results.items():
                print(f"  {category.upper()}: {cat_results['accuracy']:.4f} "
                     f"({cat_results['correct']}/{cat_results['total']})")
        
        # Save configuration for reproducibility
        config_path = output_path.parent / f"{output_path.stem}_config.json"
        with open(config_path, 'w') as f:
            config_data = {
                'args': vars(args),
                'model_info': model_info,
                'timestamp': datetime.now().isoformat(),
                'results_summary': {
                    'accuracy': results.accuracy,
                    'total_samples': results.total_samples,
                    'correct_predictions': results.correct_predictions
                }
            }
            json.dump(config_data, f, indent=2)
        
        print(f"\nConfiguration saved: {config_path}")
        if args.dry_run:
            print(f"\n✓ Dry run completed successfully (first 10 samples)!")
        else:
            print(f"\n✓ Evaluation completed successfully!")

        return 0
        
    except KeyboardInterrupt:
        print(f"\n\n✗ Evaluation interrupted by user")
        return 1
        
    except Exception as e:
        import traceback
        print(f"\n✗ Evaluation failed: {e}")
        print("Full traceback:")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())