"""
Shared utilities for predict/evaluate mode separation across all evaluation scripts.
Each script imports these functions and passes dataset-specific extractors/evaluators.

=== EVALUATION MODES (for multiple-choice datasets: MMLU, ARC) ===

Three evaluation modes for analyzing model output format vs content:

1. CLASSICAL: Original evaluation method
   - Extracts letter (A-E) from response using pattern matching
   - Example: "The answer is B" → B ✓
   - Example: "<answer>B</answer>" → B ✓

2. STRICT: Only exact format accepted
   - Must use <answer>LETTER</answer> with single letter A-E inside
   - Example: "<answer>B</answer>" → ✓
   - Example: "<answer>4</answer>" → ✗ (content is not a letter)
   - Example: "B" → ✗ (no answer tags)

3. LENIENT: Format errors count as correct
   - Accepts choice content matching the correct answer
   - Example: "<answer>supervisor</answer>" → ✓ if "supervisor" is choice A
   - Example: "<answer>4</answer>" → ✓ if "4" is choice B content

Supported scripts:
- evaluate_arc.py: --eval_mode classical|strict|lenient
- evaluate_mmlu.py: --eval_mode classical|strict|lenient

Not applicable (different answer types):
- evaluate_gsm8k.py: Numerical answers
- evaluate_gsm8kfewcot.py: Numerical answers
- evaluate_mathvista.py: Mixed (MC + free-form, has own logic)
- evaluate_humaneval.py: Code execution (pass@k)
"""
import json
import time
import re
from pathlib import Path
from typing import Callable, Optional, Dict, Any, List
from tqdm import tqdm


# ============================================================================
# Evaluation Mode Helpers
# ============================================================================

def add_eval_mode_args(parser):
    """Add --eval_mode argument to any parser"""
    parser.add_argument('--eval_mode', type=str, default='classical',
                       choices=['classical', 'strict', 'lenient'],
                       help='Evaluation mode: classical (current), strict (exact format only), lenient (format errors as correct)')
    return parser


def extract_answer_from_tags(response: str) -> Optional[str]:
    """Extract content from <answer>...</answer> tags"""
    if not response:
        return None
    match = re.search(r'<answer>(.*?)</answer>', response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def normalize_text(text: str) -> str:
    """Normalize text for comparison"""
    if not text:
        return ""
    text = text.lower().strip()
    # Remove trailing punctuation
    text = text.rstrip('.,:;!?')
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    # Normalize scientific notation: MgBr_2, MgBr_{2} -> mgbr2
    text = re.sub(r'_\{?(\d+)\}?', r'\1', text)
    # Normalize subscripts/superscripts
    text = text.replace('₂', '2').replace('₃', '3').replace('²', '2').replace('³', '3')
    # Normalize degree symbols
    text = text.replace('°', ' degrees ').replace('°', ' degrees ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def find_matching_choice(answer_text: str, choices: List[str]) -> Optional[str]:
    """
    Check if answer_text matches any choice content.
    Returns the letter (A/B/C/D/E) if match found, None otherwise.
    """
    if not answer_text or not choices:
        return None

    answer_norm = normalize_text(answer_text)

    for i, choice in enumerate(choices):
        choice_norm = normalize_text(choice)
        # Exact match
        if choice_norm == answer_norm:
            return chr(65 + i)  # A, B, C, D, E
        # Answer starts with the choice text
        if answer_norm.startswith(choice_norm) and len(choice_norm) > 2:
            return chr(65 + i)
        # Choice starts with the answer text (for partial matches)
        if choice_norm.startswith(answer_norm) and len(answer_norm) > 2:
            return chr(65 + i)

    return None


def evaluate_mc_answer_strict(response: str, ground_truth: str, choices: List[str] = None) -> bool:
    """
    STRICT mode: Must use <answer>...</answer> tags with valid answer content.

    Valid formats:
    - <answer>A</answer> - just the letter
    - <answer>A. choice text</answer> - letter with choice text
    - <answer>choice text</answer> - just the choice text (must match exactly)
    """
    if not response or ground_truth is None or ground_truth == '':
        return False

    # Must have answer tags
    ans_content = extract_answer_from_tags(response)
    if ans_content is None:
        return False

    ans_content = ans_content.strip()
    if not ans_content:
        return False

    # Normalize ground truth
    gt_upper = str(ground_truth).upper().strip()
    if gt_upper.isdigit():
        gt_idx = int(gt_upper)
        if 0 <= gt_idx <= 4:
            gt_upper = chr(65 + gt_idx)

    # Case 1: Single letter (A, B, C, D, E)
    if len(ans_content) == 1 and ans_content.upper() in ['A', 'B', 'C', 'D', 'E']:
        return ans_content.upper() == gt_upper

    # Case 2: Letter followed by separator and text (e.g., "A. choice text" or "A) choice text")
    letter_match = re.match(r'^([A-Ea-e])[.):\s]\s*(.*)$', ans_content)
    if letter_match:
        letter = letter_match.group(1).upper()
        return letter == gt_upper

    # Case 3: Choice text only - must match the correct choice exactly
    if choices:
        gt_idx = ord(gt_upper) - ord('A')
        if 0 <= gt_idx < len(choices):
            correct_choice = choices[gt_idx].strip().lower()
            content_lower = ans_content.lower()
            # Exact match or close match (ignore punctuation at end)
            if content_lower == correct_choice or content_lower.rstrip('.,;:!?') == correct_choice.rstrip('.,;:!?'):
                return True

    return False


def evaluate_mc_answer_classical(response: str, ground_truth: str, choices: List[str] = None) -> bool:
    """
    CLASSICAL mode: Current evaluation - extract letter from response.
    """
    if not response or ground_truth is None or ground_truth == '':
        return False

    predicted = extract_mc_answer(response)
    if not predicted:
        return False

    gt_upper = str(ground_truth).upper().strip()
    # Handle numeric ground truth
    if gt_upper.isdigit():
        idx = int(gt_upper)
        if 0 <= idx <= 4:
            gt_upper = chr(65 + idx)

    return predicted.upper() == gt_upper


def evaluate_mc_answer_lenient(response: str, ground_truth: str, choices: List[str] = None) -> bool:
    """
    LENIENT mode: Format errors count as correct.
    Accept:
    - Exact letter match (from <answer> tags or elsewhere)
    - Answer content that matches the correct choice text
    - Letter with text (e.g., "A. supervisor")
    - Content in <answer> tags that matches choice
    """
    if not response or ground_truth is None or ground_truth == '':
        return False

    # Normalize ground truth
    gt_upper = str(ground_truth).upper().strip()
    if gt_upper.isdigit():
        idx = int(gt_upper)
        if 0 <= idx <= 4:
            gt_upper = chr(65 + idx)

    # First try classical extraction (includes <answer>LETTER</answer> check)
    predicted = extract_mc_answer(response)
    if predicted and predicted.upper() == gt_upper:
        return True

    # Extract content from <answer> tags
    content = extract_answer_from_tags(response)

    # If content is a letter, check if it matches ground truth
    if content and len(content) == 1 and content.upper() in 'ABCDE':
        if content.upper() == gt_upper:
            return True

    # Try content matching if choices are available
    if choices:
        # Get the correct choice content
        gt_idx = ord(gt_upper) - ord('A')
        if 0 <= gt_idx < len(choices):
            correct_choice = choices[gt_idx]

            # Use content from tags if available, otherwise use full response
            match_content = content if content else response.strip()

            # Check if content matches the correct choice exactly
            if normalize_text(match_content) == normalize_text(correct_choice):
                return True

            # Check if content starts with the choice text
            if normalize_text(match_content).startswith(normalize_text(correct_choice)):
                return True

            # Check if choice starts with the content (for truncated matches)
            if len(normalize_text(match_content)) > 1 and normalize_text(correct_choice).startswith(normalize_text(match_content)):
                return True

            # Check partial matching for longer content
            content_norm = normalize_text(match_content)
            choice_norm = normalize_text(correct_choice)
            if len(content_norm) > 3 and len(choice_norm) > 3:
                if content_norm in choice_norm or choice_norm in content_norm:
                    return True

    return False


def evaluate_mc_answer(response: str, ground_truth: str, choices: List[str] = None,
                       eval_mode: str = 'classical') -> bool:
    """
    Evaluate MC answer based on the specified mode.

    Args:
        response: Model's raw response
        ground_truth: Correct answer (letter A-E or index 0-4)
        choices: List of choice texts (needed for lenient mode)
        eval_mode: 'classical', 'strict', or 'lenient'

    Returns:
        True if answer is correct according to the specified mode
    """
    if eval_mode == 'strict':
        return evaluate_mc_answer_strict(response, ground_truth, choices)
    elif eval_mode == 'lenient':
        return evaluate_mc_answer_lenient(response, ground_truth, choices)
    else:  # classical
        return evaluate_mc_answer_classical(response, ground_truth, choices)


def add_mode_args(parser):
    """Add --mode and --predictions_file arguments to any parser"""
    parser.add_argument('--mode', type=str, default='both',
                       choices=['predict', 'evaluate', 'both'],
                       help='Execution mode: predict (generate outputs only), evaluate (score existing outputs), or both (default)')
    parser.add_argument('--predictions_file', type=str, default=None,
                       help='Path to existing predictions JSONL file (required for --mode evaluate)')
    return parser


def validate_mode_args(args) -> List[str]:
    """Validate mode-related arguments, returns list of errors"""
    import os
    errors = []
    if args.mode == 'evaluate':
        if not args.predictions_file:
            errors.append("--predictions_file is required when using --mode evaluate")
        elif not os.path.exists(args.predictions_file):
            errors.append(f"Predictions file does not exist: {args.predictions_file}")
    return errors


def evaluate_from_predictions(
    args,
    dataset,
    dataset_name: str,
    answer_extractor: Callable[[Dict], str],
    ground_truth_getter: Callable[[Any, Dict], str],
    correctness_checker: Callable[[str, str, Dict], bool],
    script_name: str = "evaluate.py"
) -> int:
    """
    Generic evaluate-from-predictions function.

    Args:
        args: Parsed arguments (must have predictions_file, output_dir, output_prefix, model)
        dataset: Loaded dataset for ground truth lookup
        dataset_name: Name of dataset (e.g., 'arc', 'mmlu', 'gsm8k')
        answer_extractor: Function(pred_dict) -> predicted_answer string
        ground_truth_getter: Function(sample, pred_dict) -> ground_truth string
        correctness_checker: Function(predicted, ground_truth, pred_dict) -> bool
        script_name: Name of the evaluation script for help message

    Returns:
        Exit code (0 for success)
    """
    print("=" * 60)
    print("EVALUATE-ONLY MODE")
    print("=" * 60)
    print(f"Loading predictions from: {args.predictions_file}")
    print(f"Ground truth dataset: {args.dataset}")

    # Load predictions
    predictions = []
    with open(args.predictions_file, 'r') as f:
        for line in f:
            if line.strip():
                predictions.append(json.loads(line))

    print(f"Loaded {len(predictions)} predictions")

    # Evaluate
    correct_count = 0
    total_samples = len(predictions)
    category_results = {}

    for pred in predictions:
        predicted = answer_extractor(pred)

        # Get ground truth
        sample_idx = pred.get('sample_idx', 0) - (getattr(args, 'start_idx', 0) or 0)
        sample = dataset[sample_idx] if 0 <= sample_idx < len(dataset) else None
        ground_truth = ground_truth_getter(sample, pred)

        # Check correctness
        is_correct = correctness_checker(predicted, ground_truth, pred) if (predicted and ground_truth) else False
        pred['is_correct'] = is_correct
        pred['ground_truth'] = ground_truth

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

    # Calculate accuracies
    for cat in category_results:
        stats = category_results[cat]
        stats['accuracy'] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0

    accuracy = correct_count / total_samples if total_samples > 0 else 0
    total_inference_time = sum(pred.get('inference_time', 0) or 0 for pred in predictions)

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_filename = f"{args.output_prefix}_evaluated" if args.output_prefix else f"{args.model}_evaluated"
    output_path = output_dir / f"{output_filename}.json"

    results_data = {
        'model_name': args.model,
        'dataset_name': dataset_name,
        'total_samples': total_samples,
        'correct_predictions': correct_count,
        'accuracy': accuracy,
        'inference_time': total_inference_time,
        'category_results': category_results if category_results else None
    }

    with open(output_path, 'w') as f:
        json.dump(results_data, f, indent=2)

    jsonl_path = output_path.with_suffix('.jsonl')
    with open(jsonl_path, 'w') as f:
        for pred in predictions:
            f.write(json.dumps(pred) + '\n')

    summary_path = output_path.parent / f'{output_path.stem}_summary.txt'
    with open(summary_path, 'w') as f:
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Total Samples: {total_samples}\n")
        f.write(f"Correct: {correct_count}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")

    # Print summary
    print(f"\n{'='*20} EVALUATION RESULTS {'='*20}")
    print(f"Model: {args.model}")
    print(f"Dataset: {dataset_name}")
    print(f"Total samples: {total_samples}")
    print(f"Correct predictions: {correct_count}")
    print(f"Accuracy: {accuracy:.4f}")

    if category_results:
        print(f"\nCategory Results:")
        for cat, stats in category_results.items():
            print(f"  {cat.upper()}: {stats['accuracy']:.4f} ({stats['correct']}/{stats['total']})")

    print(f"\n✓ Results saved:")
    print(f"  Main results: {output_path}")
    print(f"  JSONL predictions: {jsonl_path}")
    print(f"  Summary: {summary_path}")
    print(f"\n✓ Evaluation completed successfully!")
    return 0


def run_prediction_only(
    args,
    model,
    dataset,
    dataset_name: str,
    prompt_formatter: Callable[[Any], str],
    answer_extractor: Callable[[str], str],
    metadata_builder: Callable[[Any], Dict],
    script_name: str = "evaluate.py"
) -> int:
    """
    Generic predict-only function.

    Args:
        args: Parsed arguments (must have max_tokens, temperature, output_dir, output_prefix, model, dataset, start_idx)
        model: Loaded model with generate() method
        dataset: Loaded dataset to iterate
        dataset_name: Name of dataset for output
        prompt_formatter: Function(sample) -> formatted prompt string
        answer_extractor: Function(raw_response) -> extracted answer string
        metadata_builder: Function(sample) -> metadata dict (should include answer_key if applicable)
        script_name: Name of evaluation script for help message

    Returns:
        Exit code (0 for success)
    """
    print(f"\n{'='*20} PREDICTION-ONLY MODE {'='*20}")

    gen_kwargs = {}
    if hasattr(args, 'temperature') and args.temperature > 0:
        gen_kwargs['temperature'] = args.temperature

    print("Running predictions...")
    predictions = []

    for idx, sample in enumerate(tqdm(dataset, desc="Predicting")):
        start_time = time.time()

        # Get prompt and image
        text = prompt_formatter(sample)
        image = getattr(sample, 'image', None) if hasattr(sample, 'image') else sample.get('image') if hasattr(sample, 'get') else None

        # Generate
        response = model.generate(
            text=text,
            image=image,
            max_new_tokens=args.max_tokens,
            **gen_kwargs
        )

        inference_time = time.time() - start_time

        # Extract answer
        predicted_answer = answer_extractor(response) if response else None

        # Build metadata
        metadata = metadata_builder(sample)

        # Get ground truth for reference (not used for scoring in predict mode)
        if hasattr(sample, 'get'):
            ground_truth = sample.get('answer_key') or sample.get('answer', sample.get('label', ''))
        else:
            ground_truth = getattr(sample, 'answer_key', None) or getattr(sample, 'answer', None) or getattr(sample, 'label', '')

        pred = {
            'sample_idx': idx + (getattr(args, 'start_idx', 0) or 0),
            'question': text,
            'prediction': predicted_answer,
            'raw_response': response,
            'ground_truth': ground_truth,
            'is_correct': None,  # Computed in evaluate mode
            'inference_time': inference_time,
            'dataset_name': dataset_name,
            'metadata': metadata
        }
        predictions.append(pred)

    print(f"✓ Generated {len(predictions)} predictions")

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_filename = f"{args.output_prefix}_predictions" if args.output_prefix else f"{args.model}_predictions"
    output_path = output_dir / f"{output_filename}.jsonl"

    with open(output_path, 'w') as f:
        for pred in predictions:
            f.write(json.dumps(pred, default=str) + '\n')

    print(f"\n✓ Predictions saved: {output_path}")
    print(f"  Total predictions: {len(predictions)}")
    print(f"\nTo evaluate these predictions, run:")
    print(f"  python benchmarks/{script_name} --mode evaluate \\")
    print(f"    --predictions_file {output_path} \\")
    print(f"    --dataset {args.dataset} --model {args.model}")

    return 0


# ============================================================================
# Dataset-specific helper functions for answer extraction and evaluation
# ============================================================================

def extract_mc_answer(response: str) -> Optional[str]:
    """Extract multiple choice letter answer (A-E) from response"""
    if not response:
        return None

    # First check <answer> tags for letter answers
    content = extract_answer_from_tags(response)
    if content:
        # Single letter answer
        if len(content) == 1 and content.upper() in 'ABCDE':
            return content.upper()
        # Letter followed by dot/colon/space and text (e.g., "C. Planetary days...")
        if len(content) >= 1 and content[0].upper() in 'ABCDE':
            # Check if followed by delimiter
            if len(content) == 1 or content[1] in '.): ':
                return content[0].upper()

    response_upper = response.strip().upper()
    for letter in ['A', 'B', 'C', 'D', 'E']:
        if response_upper.startswith(letter) or f"ANSWER: {letter}" in response_upper or f"ANSWER IS {letter}" in response_upper:
            return letter
    if len(response.strip()) == 1 and response.strip().upper() in 'ABCDE':
        return response.strip().upper()
    return None


def check_mc_correctness(predicted: str, ground_truth: str, pred_dict: Dict) -> bool:
    """Check if MC answer is correct (case-insensitive letter comparison)"""
    return str(predicted).upper() == str(ground_truth).upper()


def get_mc_ground_truth(sample, pred_dict: Dict) -> str:
    """Get ground truth for MC questions - prefer answer_key from metadata"""
    choice_labels = ['A', 'B', 'C', 'D', 'E']

    def index_to_letter(val):
        """Convert numeric index to letter if needed"""
        if isinstance(val, int) and 0 <= val < len(choice_labels):
            return choice_labels[val]
        if isinstance(val, str) and val.isdigit():
            idx = int(val)
            if 0 <= idx < len(choice_labels):
                return choice_labels[idx]
        return val

    metadata = pred_dict.get('metadata', {})
    if metadata and metadata.get('answer_key'):
        return metadata['answer_key']

    # Try to get from sample
    if sample is not None:
        if hasattr(sample, 'get'):
            answer_key = sample.get('answer_key')
            if answer_key:
                return answer_key
            answer = sample.get('answer', sample.get('label', ''))
        else:
            answer_key = getattr(sample, 'answer_key', None)
            if answer_key:
                return answer_key
            answer = getattr(sample, 'answer', None) or getattr(sample, 'label', '')
        return index_to_letter(answer)

    # Fallback to pred_dict ground_truth
    gt = pred_dict.get('ground_truth', '')
    return index_to_letter(gt)


def format_mc_prompt(sample) -> str:
    """Format multiple choice question with choices"""
    if hasattr(sample, 'get'):
        text = sample.get('question', sample.get('text', ''))
        choices = sample.get('choices', [])
    else:
        text = getattr(sample, 'question', None) or getattr(sample, 'text', '')
        choices = getattr(sample, 'choices', [])

    if choices:
        choice_labels = ['A', 'B', 'C', 'D', 'E']
        formatted = '\n'.join([f"{choice_labels[i]}. {c}" for i, c in enumerate(choices) if i < len(choice_labels)])
        text = f"{text}\n\n{formatted}\n\nAnswer with just the letter (A, B, C, D, or E):"
    return text


def build_mc_metadata(sample) -> Dict:
    """Build metadata dict for MC questions, ensuring answer_key is included"""
    if hasattr(sample, 'get'):
        metadata = sample.get('metadata', {}) or {}
        if 'answer_key' not in metadata and sample.get('answer_key'):
            metadata['answer_key'] = sample.get('answer_key')
    else:
        metadata = getattr(sample, 'metadata', {}) or {}
        if 'answer_key' not in metadata and getattr(sample, 'answer_key', None):
            metadata['answer_key'] = getattr(sample, 'answer_key')
    return metadata


# ============================================================================
# Numerical answer helpers (for GSM8K, MathVista free-form, etc.)
# ============================================================================

import re

def extract_numerical_answer(response: str) -> Optional[str]:
    """Extract numerical answer from model response"""
    if not response:
        return None

    text = response.strip()

    # Check for <answer> tags
    answer_match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL | re.IGNORECASE)
    if answer_match:
        extracted = answer_match.group(1).strip()
        extracted = re.sub(r'[^\d\-.]', '', extracted)
        return extracted

    # Check for \boxed{} format
    boxed_match = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed_match:
        extracted = boxed_match.group(1).strip()
        extracted = re.sub(r'[^\d\-.]', '', extracted)
        return extracted

    # Look for patterns like "The answer is X"
    patterns = [
        r'[Aa]nswer[:\s]+([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'[Tt]he answer is[:\s]+([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'[Ee]quals?[:\s]+([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'=\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'\$([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).replace(',', '')

    # Fallback: last number in text
    numbers = re.findall(r'([+-]?\d+(?:,\d{3})*(?:\.\d+)?)', text)
    if numbers:
        return numbers[-1].replace(',', '')

    return None


def check_numerical_correctness(predicted: str, ground_truth: str, pred_dict: Dict, relaxed: bool = False) -> bool:
    """Check if numerical answer is correct"""
    if not predicted or not ground_truth:
        return False

    # Normalize
    pred_norm = str(predicted).replace(',', '').strip()
    gt_norm = str(ground_truth).replace(',', '').strip()

    # Exact match
    if pred_norm == gt_norm:
        return True

    # Numerical comparison
    try:
        pred_num = float(pred_norm)
        gt_num = float(gt_norm)

        if pred_num == gt_num:
            return True

        if relaxed:
            rel_error = abs(pred_num - gt_num) / (abs(gt_num) + 1e-10)
            abs_error = abs(pred_num - gt_num)
            if rel_error < 0.01 or abs_error < 0.1:
                return True
    except (ValueError, TypeError):
        pass

    return False


def get_numerical_ground_truth(sample, pred_dict: Dict) -> str:
    """Get ground truth for numerical questions"""
    metadata = pred_dict.get('metadata', {})
    if metadata and metadata.get('answer'):
        return str(metadata['answer'])
    if sample is None:
        return str(pred_dict.get('ground_truth', ''))
    if hasattr(sample, 'get'):
        return str(sample.get('answer', sample.get('label', '')))
    return str(getattr(sample, 'answer', None) or getattr(sample, 'label', ''))


def format_numerical_prompt(sample) -> str:
    """Format numerical/math question"""
    if hasattr(sample, 'get'):
        text = sample.get('question', sample.get('text', ''))
    else:
        text = getattr(sample, 'question', None) or getattr(sample, 'text', '')
    return text


def build_numerical_metadata(sample) -> Dict:
    """Build metadata for numerical questions"""
    if hasattr(sample, 'get'):
        metadata = sample.get('metadata', {}) or {}
        if 'answer' not in metadata and sample.get('answer'):
            metadata['answer'] = sample.get('answer')
    else:
        metadata = getattr(sample, 'metadata', {}) or {}
        if 'answer' not in metadata and getattr(sample, 'answer', None):
            metadata['answer'] = getattr(sample, 'answer')
    return metadata


def evaluate_numerical_answer_strict(response: str, ground_truth: str) -> bool:
    """
    STRICT mode for numerical answers (GSM8K, etc.): Must use <answer>...</answer> tags.

    Valid format:
    - <answer>NUMBER</answer> where NUMBER matches ground truth

    Invalid:
    - \\boxed{NUMBER} - wrong format
    - Just the number without tags
    - "The answer is NUMBER" without tags
    """
    if not response or ground_truth is None or ground_truth == '':
        return False

    # Must have answer tags
    ans_content = extract_answer_from_tags(response)
    if ans_content is None:
        return False

    ans_content = ans_content.strip()
    if not ans_content:
        return False

    # Extract just the number from the content
    # Remove any non-numeric characters except digits, minus, and decimal point
    extracted = re.sub(r'[^\d\-.]', '', ans_content)

    if not extracted:
        return False

    # Check numerical correctness
    return check_numerical_correctness(extracted, ground_truth, {})


def evaluate_numerical_answer_lenient(response: str, ground_truth: str) -> bool:
    """
    LENIENT mode for numerical answers: Accept answer from anywhere in response.

    Accept:
    - <answer>NUMBER</answer>
    - \\boxed{NUMBER}
    - "The answer is NUMBER"
    - Last number in response
    """
    if not response or ground_truth is None or ground_truth == '':
        return False

    # Use existing extract_numerical_answer which checks all formats
    extracted = extract_numerical_answer(response)

    if not extracted:
        return False

    # Check numerical correctness
    return check_numerical_correctness(extracted, ground_truth, {})


# ============================================================================
# Code answer helpers (for HumanEval, etc.)
# ============================================================================

def extract_code_from_tags(response: str) -> Optional[str]:
    """Extract code from <answer>...</answer> tags"""
    if not response:
        return None
    match = re.search(r'<answer>(.*?)</answer>', response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def extract_code_answer(response: str) -> Optional[str]:
    """
    Extract code answer from model response (lenient extraction).
    Tries multiple formats.
    """
    if not response:
        return None

    # First try <answer> tags
    code = extract_code_from_tags(response)
    if code:
        return code

    # Try to find code in markdown code blocks
    # Look for ```python ... ``` or ``` ... ```
    code_block_match = re.search(r'```(?:python)?\s*\n(.*?)\n```', response, re.DOTALL)
    if code_block_match:
        return code_block_match.group(1).strip()

    # Fallback: return the entire response
    return response.strip()


def evaluate_code_answer_strict(response: str, ground_truth_code: str, test_results: Dict = None) -> bool:
    """
    STRICT mode for code answers (HumanEval): Must use <answer>...</answer> tags.

    Valid format:
    - <answer>CODE</answer> where CODE passes tests

    Invalid:
    - Code in markdown blocks without tags
    - Just the code without tags

    Note: This function only checks format compliance. The actual test execution
    should be done separately and passed in test_results dict.
    """
    if not response:
        return False

    # Must have answer tags
    code = extract_code_from_tags(response)
    if code is None:
        return False

    if not code.strip():
        return False

    # If test_results provided, use that
    if test_results is not None:
        return test_results.get('passed', False)

    # Otherwise, assume correctness was checked elsewhere
    # (HumanEval uses execution-based evaluation)
    return True


def evaluate_code_answer_lenient(response: str, ground_truth_code: str, test_results: Dict = None) -> bool:
    """
    LENIENT mode for code answers: Accept code from anywhere in response.

    Accept:
    - <answer>CODE</answer>
    - ```python CODE ```
    - Raw code without tags

    Note: This function only checks format compliance. The actual test execution
    should be done separately and passed in test_results dict.
    """
    if not response:
        return False

    # Use lenient extraction
    code = extract_code_answer(response)

    if not code or not code.strip():
        return False

    # If test_results provided, use that
    if test_results is not None:
        return test_results.get('passed', False)

    # Otherwise, assume correctness was checked elsewhere
    return True
