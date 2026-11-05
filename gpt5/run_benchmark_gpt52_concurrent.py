#!/usr/bin/env python3
"""
Generic benchmark evaluation for GPT-5.2 using OpenAI API with CONCURRENT requests
Supports ARC, GSM8K, and HumanEval with text, image, and mixed modes
"""
import argparse
import json
import os
import sys
import re
import time
from tqdm import tqdm
from pathlib import Path
from typing import List, Optional, Dict, Any
from concurrent.futures import ThreadPoolExecutor

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def parse_args():
    parser = argparse.ArgumentParser(description='GPT-5.2 benchmark evaluation with concurrent API calls')
    parser.add_argument('--model_name', type=str, default='gpt-5.2-2025-12-11')
    parser.add_argument('--benchmark', type=str, required=True, choices=['arc', 'gsm8k', 'humaneval'])
    parser.add_argument('--mode', type=str, required=True, choices=['text', 'image', 'mixed'])
    parser.add_argument('--data_file', type=str, default=None)
    parser.add_argument('--image_dir', type=str, default=None)
    parser.add_argument('--max_tokens', type=int, default=100000)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--checkpoint_every', type=int, default=50)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--api_key', type=str, default=None)
    parser.add_argument('--concurrency', type=int, default=20,
                       help='Number of concurrent API requests (default: 20)')
    return parser.parse_args()


def load_dataset(data_file: str) -> List[dict]:
    """Load dataset from JSONL file"""
    samples = []
    with open(data_file) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples


def format_prompt(sample: dict, mode: str, benchmark: str, image_dir: str) -> tuple:
    """Format prompt - returns (text_prompt, image_path or None)"""
    instruction = "\n\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."

    if benchmark == 'arc':
        q = sample['question']
        choices = sample['choices']
        idx = sample['index']
        labels = ['A', 'B', 'C', 'D', 'E']
        formatted_choices = '\n'.join([f"{labels[i]}. {c}" for i, c in enumerate(choices[:5])])
        image_path = os.path.join(image_dir, f'question_{idx:04d}.png')

        if mode == 'text':
            prompt = f"{q}\n\n{formatted_choices}{instruction}"
            return prompt, None
        elif mode == 'image':
            prompt = instruction.strip()
            return prompt, image_path if os.path.exists(image_path) else None
        else:  # mixed
            prompt = f"Follow the instruction in the image.{instruction}"
            return prompt, image_path if os.path.exists(image_path) else None

    elif benchmark == 'gsm8k':
        q = sample['question']
        idx = sample['index']
        image_path = os.path.join(image_dir, f'question_{idx:04d}.png')

        if mode == 'text':
            prompt = f"{q}{instruction}"
            return prompt, None
        elif mode == 'image':
            prompt = instruction.strip()
            return prompt, image_path if os.path.exists(image_path) else None
        else:  # mixed
            prompt = f"Follow the instruction in the image.{instruction}"
            return prompt, image_path if os.path.exists(image_path) else None

    elif benchmark == 'humaneval':
        prompt_code = sample['prompt']
        idx = sample['index']
        # HumanEval images are named 'problem_XXXX.png', not 'question_XXXX.png'
        image_path = os.path.join(image_dir, f'problem_{idx:04d}.png')
        task_instruction = "\n\nComplete the function above. Enclose only the complete function implementation within <answer> and </answer>. Do not include any additional text inside the tags."

        if mode == 'text':
            prompt = f"{prompt_code}{task_instruction}"
            return prompt, None
        elif mode == 'image':
            # For image mode, just provide the answer format instruction
            prompt = "Complete the function above. Enclose only the complete function implementation within <answer> and </answer>. Do not include any additional text inside the tags."
            return prompt, image_path if os.path.exists(image_path) else None
        else:  # mixed
            prompt = f"Follow the instruction in the image. Enclose only the complete function implementation within <answer> and </answer>. Do not include any additional text inside the tags."
            return prompt, image_path if os.path.exists(image_path) else None


def extract_answer_from_tags(response: str) -> Optional[str]:
    """Extract content from <answer>...</answer> tags"""
    if not response:
        return None
    match = re.search(r'<answer>(.*?)</answer>', response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def evaluate_answer(response: str, ground_truth: str, benchmark: str, sample: dict = None) -> bool:
    """Evaluate response based on benchmark type"""
    ans_content = extract_answer_from_tags(response)
    if ans_content is None:
        return False

    ans_content = ans_content.strip()
    if not ans_content:
        return False

    if benchmark == 'arc':
        # Multiple choice evaluation
        choices = sample.get('choices', [])
        gt_upper = str(ground_truth).upper().strip()
        if gt_upper.isdigit():
            gt_idx = int(gt_upper)
            if 0 <= gt_idx <= 4:
                gt_upper = chr(65 + gt_idx)

        if len(ans_content) == 1 and ans_content.upper() in ['A', 'B', 'C', 'D', 'E']:
            return ans_content.upper() == gt_upper

        letter_match = re.match(r'^([A-Ea-e])[.):\s]\s*(.*)$', ans_content)
        if letter_match:
            return letter_match.group(1).upper() == gt_upper

        if choices:
            gt_idx = ord(gt_upper) - ord('A')
            if 0 <= gt_idx < len(choices):
                if ans_content.lower() == choices[gt_idx].strip().lower():
                    return True
        return False

    elif benchmark == 'gsm8k':
        # Numeric answer evaluation
        try:
            # Extract numbers from both predicted and ground truth
            pred_nums = re.findall(r'-?\d+\.?\d*', ans_content)
            gt_nums = re.findall(r'-?\d+\.?\d*', str(ground_truth))

            if pred_nums and gt_nums:
                pred_val = float(pred_nums[-1])  # Last number in answer
                gt_val = float(gt_nums[-1])  # Last number in ground truth
                return abs(pred_val - gt_val) < 0.001
        except:
            pass
        return False

    elif benchmark == 'humaneval':
        # For HumanEval, we just check if answer is extracted
        # Actual execution testing would need separate evaluation
        return len(ans_content) > 0

    return False


def load_api_key_from_file(filepath: str = '.openai_key') -> Optional[str]:
    """Load API key from file"""
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r') as f:
                key = f.read().strip()
                if key:
                    return key
        except Exception as e:
            print(f"Warning: Could not read API key from {filepath}: {e}")
    return None


def generate_response(client, model_name: str, text: str, image_path: Optional[str], max_tokens: int) -> str:
    """Generate response using OpenAI Responses API (GPT-5)"""
    from PIL import Image
    import base64
    from io import BytesIO

    content = []

    # Add image first if provided
    if image_path and os.path.exists(image_path):
        img = Image.open(image_path)
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        content.append({
            "type": "input_image",
            "image_url": f"data:image/png;base64,{img_base64}"
        })

    # Add text
    if text:
        content.append({"type": "input_text", "text": text})

    # Responses API format
    input_data = [{"role": "user", "content": content}]

    try:
        response = client.responses.create(
            model=model_name,
            input=input_data,
            reasoning={"effort": "medium"},
            text={"verbosity": "low"}
        )
        return response.output_text.strip() if response.output_text else ""
    except Exception as e:
        print(f"\nAPI Error: {e}")
        import traceback
        traceback.print_exc()
        return ""


def get_checkpoint_path(model_name: str, benchmark: str, mode: str, output_dir: str) -> str:
    """Get checkpoint file path"""
    os.makedirs(os.path.join(output_dir, 'checkpoints'), exist_ok=True)
    safe_name = model_name.replace('/', '_').replace('.', '_')
    return os.path.join(output_dir, 'checkpoints', f'{benchmark}_{safe_name}_{mode}_checkpoint.json')


def save_checkpoint(checkpoint_path: str, results: List[dict], processed_indices: set,
                   correct: int, total: int):
    """Save checkpoint"""
    with open(checkpoint_path, 'w') as f:
        json.dump({
            'results': results,
            'processed_indices': list(processed_indices),
            'correct': correct,
            'total': total,
            'timestamp': time.time()
        }, f, indent=2)


def load_checkpoint(checkpoint_path: str) -> tuple:
    """Load checkpoint if exists"""
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            data = json.load(f)
        return (
            data['results'],
            set(data['processed_indices']),
            data['correct'],
            data['total']
        )
    return [], set(), 0, 0


def process_batch(client, model_name: str, batch: List[tuple], args, samples: List[dict], benchmark: str) -> List[dict]:
    """Process a batch of samples concurrently using ThreadPoolExecutor"""
    results = []

    def process_single(idx_sample):
        idx, sample = idx_sample
        start_time = time.time()

        # Format prompt
        text, image_path = format_prompt(sample, args.mode, benchmark, args.image_dir)

        # Generate response
        response = generate_response(client, model_name, text, image_path, args.max_tokens)
        inference_time = time.time() - start_time

        # Extract answer and evaluate
        predicted = extract_answer_from_tags(response)

        if benchmark == 'arc':
            gt = sample.get('answer_key', str(sample.get('answer', '')))
        elif benchmark == 'gsm8k':
            gt = sample.get('answer', '')
        elif benchmark == 'humaneval':
            gt = sample.get('canonical_solution', '')
        else:
            gt = ''

        is_correct = evaluate_answer(response, gt, benchmark, sample)

        result = {
            'idx': idx,
            'correct': is_correct,
            'predicted': predicted,
            'ground_truth': gt,
            'response': response,
            'inference_time': inference_time
        }

        # Add benchmark-specific fields
        if benchmark == 'arc':
            result['question_id'] = sample.get('id', '')
            result['question_idx'] = sample.get('index', 0)
        elif benchmark == 'gsm8k':
            result['question_idx'] = sample.get('index', 0)
        elif benchmark == 'humaneval':
            result['task_id'] = sample.get('task_id', '')
            result['entry_point'] = sample.get('entry_point', '')

        return result

    # Process batch concurrently
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        results = list(executor.map(process_single, batch))

    return results


def main():
    args = parse_args()

    # Set defaults based on benchmark
    if args.data_file is None:
        args.data_file = f'data_set/{args.benchmark}_test/{args.benchmark}_test.jsonl'
    if args.image_dir is None:
        args.image_dir = f'data_set/{args.benchmark}_test/{args.benchmark}_test_images'
    if args.output_dir is None:
        args.output_dir = f'results/v2_{args.benchmark}_gpt52'

    print("="*60)
    print(f"GPT-5.2 {args.benchmark.upper()} V2 Evaluation (CONCURRENT)")
    print("="*60)
    print(f"Model: {args.model_name}")
    print(f"Benchmark: {args.benchmark.upper()}")
    print(f"Mode: {args.mode}")
    print(f"Concurrency: {args.concurrency} parallel requests")
    print(f"Data file: {args.data_file}")
    print("="*60)

    # Load dataset
    samples = load_dataset(args.data_file)
    if not samples:
        print("ERROR: No samples loaded!")
        return 1

    print(f"✓ Loaded {len(samples)} samples")

    # Load API key
    api_key = args.api_key or load_api_key_from_file('.openai_key') or os.environ.get('OPENAI_API_KEY')
    if not api_key:
        print("ERROR: OpenAI API key not found!")
        return 1

    print("✓ API key loaded")

    # Initialize OpenAI client
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    print("✓ OpenAI client initialized")

    # Checkpoint handling
    checkpoint_path = get_checkpoint_path(args.model_name, args.benchmark, args.mode, args.output_dir)
    results, processed_indices, correct, total = [], set(), 0, 0

    if args.resume:
        results, processed_indices, correct, total = load_checkpoint(checkpoint_path)
        if processed_indices:
            print(f"✓ Resuming: {len(processed_indices)} samples processed")

    # Process samples
    unprocessed = [(i, s) for i, s in enumerate(samples) if i not in processed_indices]
    print(f"\nProcessing {len(unprocessed)} samples with {args.concurrency} concurrent requests...")

    if not unprocessed:
        print("All samples already processed!")
    else:
        # Process in batches
        batch_size = args.concurrency
        pbar = tqdm(total=len(unprocessed), desc=f"Evaluating {args.mode}")

        for i in range(0, len(unprocessed), batch_size):
            batch = unprocessed[i:i + batch_size]

            # Process batch concurrently
            batch_results = process_batch(client, args.model_name, batch, args, samples, args.benchmark)

            # Update stats
            for result in batch_results:
                if result['correct']:
                    correct += 1
                total += 1
                processed_indices.add(result['idx'])
                results.append(result)

            pbar.update(len(batch))

            # Checkpoint
            if len(results) % args.checkpoint_every == 0:
                save_checkpoint(checkpoint_path, results, processed_indices, correct, total)
                acc = correct / total * 100 if total > 0 else 0
                pbar.set_postfix({'acc': f'{acc:.2f}%', 'correct': f'{correct}/{total}'})

        pbar.close()

    # Final results
    accuracy = correct / total if total > 0 else 0

    print("\n" + "="*60)
    print(f"RESULTS: {args.model_name} on {args.benchmark.upper()} {args.mode}")
    print("="*60)
    print(f"Total: {total} | Correct: {correct} | Accuracy: {accuracy*100:.4f}%")
    print("="*60)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    safe_name = args.model_name.replace('/', '_').replace('.', '_')
    output_file = os.path.join(args.output_dir, f'{args.benchmark}_{safe_name}_{args.mode}_v2.json')

    with open(output_file, 'w') as f:
        json.dump({
            'model': 'gpt52',
            'model_name': args.model_name,
            'benchmark': args.benchmark,
            'mode': args.mode,
            'eval_mode': 'strict',
            'max_tokens': args.max_tokens,
            'concurrency': args.concurrency,
            'total_samples': total,
            'correct': correct,
            'accuracy': accuracy,
            'results': results,
            'timestamp': time.time()
        }, f, indent=2)

    print(f"\n✓ Results saved to {output_file}")

    # Save JSONL
    jsonl_file = output_file.replace('.json', '.jsonl')
    with open(jsonl_file, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')

    # Remove checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print("✓ Evaluation complete!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
