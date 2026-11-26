#!/usr/bin/env python3
"""
MMLU evaluation for GPT-5.2 using OpenAI API with CONCURRENT requests
Runs v2 evaluation with text, image, and mixed modes
"""
import argparse
import json
import os
import sys
import glob
import re
import time
import asyncio
from tqdm import tqdm
from pathlib import Path
from typing import List, Optional, Dict, Any
from concurrent.futures import ThreadPoolExecutor

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def parse_args():
    parser = argparse.ArgumentParser(description='GPT-5.2 MMLU evaluation with concurrent API calls')
    parser.add_argument('--model_name', type=str, default='gpt-5.2-2025-12-11')
    parser.add_argument('--mode', type=str, required=True, choices=['text', 'image', 'mixed'])
    parser.add_argument('--data_dir', type=str, default='data_set/mmlu_text')
    parser.add_argument('--image_dir', type=str, default='data_set/mmlu_image')
    parser.add_argument('--max_tokens', type=int, default=1024)
    parser.add_argument('--output_dir', type=str, default='results/v2_mmlu_gpt52')
    parser.add_argument('--checkpoint_every', type=int, default=50)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--api_key', type=str, default=None)
    parser.add_argument('--concurrency', type=int, default=8,
                       help='Number of concurrent API requests (default: 8)')
    return parser.parse_args()


def load_mmlu_dataset(data_dir: str) -> List[dict]:
    """Load MMLU dataset from JSONL files"""
    samples = []
    pattern = os.path.join(data_dir, '*_test.jsonl')
    files = sorted(glob.glob(pattern))

    if not files:
        print(f"Warning: No test files found in {data_dir}")
        return samples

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

    return samples


def format_mmlu_prompt(sample: dict, mode: str, image_dir: str = 'data_set/mmlu_image') -> tuple:
    """Format MMLU prompt - returns (text_prompt, image_path or None)"""
    q = sample.get('question', sample.get('text', ''))
    choices = sample.get('choices', [])
    subject = sample.get('_subject', '')
    idx = sample.get('index', 0)

    image_path = os.path.join(image_dir, f'{subject}_test', f'question_{idx:04d}.png')
    instruction = "\n\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."

    if choices:
        labels = ['A', 'B', 'C', 'D', 'E']
        formatted_choices = '\n'.join([f"{labels[i]}. {c}" for i, c in enumerate(choices[:5])])
    else:
        formatted_choices = ""

    if mode == 'text':
        prompt = f"{q}\n\n{formatted_choices}{instruction}"
        return prompt, None
    elif mode == 'image':
        return "", image_path
    else:  # mixed
        # V2 spec: Follow the instruction in the image with answer tags instruction
        prompt = f"Follow the instruction in the image.{instruction}"
        return prompt, image_path if os.path.exists(image_path) else None


def extract_answer_from_tags(response: str) -> Optional[str]:
    """Extract content from <answer>...</answer> tags"""
    if not response:
        return None
    match = re.search(r'<answer>(.*?)</answer>', response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def evaluate_mc_strict(response: str, ground_truth: str, choices: List[str] = None) -> bool:
    """Strict MMLU evaluation"""
    if not response or not ground_truth:
        return False

    ans_content = extract_answer_from_tags(response)
    if ans_content is None:
        return False

    ans_content = ans_content.strip()
    if not ans_content:
        return False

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


def get_checkpoint_path(model_name: str, mode: str, output_dir: str) -> str:
    """Get checkpoint file path"""
    os.makedirs(os.path.join(output_dir, 'checkpoints'), exist_ok=True)
    safe_name = model_name.replace('/', '_').replace('.', '_')
    return os.path.join(output_dir, 'checkpoints', f'mmlu_{safe_name}_{mode}_checkpoint.json')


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


def generate_response(client, model_name: str, text: str, image_path: Optional[str], max_tokens: int, temperature: float = 0.1) -> str:
    """Generate response using OpenAI Responses API (GPT-5)"""
    from PIL import Image
    import base64
    from io import BytesIO

    content = []

    # Add image first if provided (GPT-5 Responses API format)
    if image_path:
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

    sampling = {"reasoning": {"effort": "medium"}}
    if model_name.startswith("gpt-5.2"):
        # GPT-5.2 accepts an explicit temperature only with reasoning disabled.
        sampling = {"reasoning": {"effort": "none"}, "temperature": temperature}

    try:
        response = client.responses.create(
            model=model_name,
            input=input_data,
            max_output_tokens=max_tokens,
            text={"verbosity": "low"},
            **sampling,
        )
        return response.output_text.strip() if response.output_text else ""
    except Exception as e:
        print(f"\nAPI Error: {e}")
        import traceback
        traceback.print_exc()
        return ""


def process_batch(client, model_name: str, batch: List[tuple], args, samples: List[dict]) -> List[dict]:
    """Process a batch of samples concurrently using ThreadPoolExecutor"""
    results = []

    def process_single(idx_sample):
        idx, sample = idx_sample
        start_time = time.time()

        # Format prompt
        text, image_path = format_mmlu_prompt(sample, args.mode, args.image_dir)

        # Generate response
        response = generate_response(client, model_name, text, image_path, args.max_tokens)
        inference_time = time.time() - start_time

        # Extract answer and evaluate
        predicted = extract_answer_from_tags(response)
        gt = sample.get('answer_key', sample.get('answer', ''))
        choices = sample.get('choices', [])
        is_correct = evaluate_mc_strict(response, gt, choices)

        return {
            'idx': idx,
            'subject': sample.get('_subject', ''),
            'question_idx': sample.get('index', 0),
            'correct': is_correct,
            'predicted': predicted,
            'ground_truth': gt,
            'response': response,
            'inference_time': inference_time
        }

    # Process batch concurrently
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        results = list(executor.map(process_single, batch))

    return results


def main():
    args = parse_args()

    print("="*60)
    print("GPT-5.2 MMLU V2 Evaluation (CONCURRENT)")
    print("="*60)
    print(f"Model: {args.model_name}")
    print(f"Mode: {args.mode}")
    print(f"Concurrency: {args.concurrency} parallel requests")
    print(f"Data directory: {args.data_dir}")
    print("="*60)

    # Load dataset
    samples = load_mmlu_dataset(args.data_dir)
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
    checkpoint_path = get_checkpoint_path(args.model_name, args.mode, args.output_dir)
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
            batch_results = process_batch(client, args.model_name, batch, args, samples)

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
    print(f"RESULTS: {args.model_name} on MMLU {args.mode}")
    print("="*60)
    print(f"Total: {total} | Correct: {correct} | Accuracy: {accuracy*100:.4f}%")
    print("="*60)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    safe_name = args.model_name.replace('/', '_').replace('.', '_')
    output_file = os.path.join(args.output_dir, f'mmlu_{safe_name}_{args.mode}_v2.json')

    with open(output_file, 'w') as f:
        json.dump({
            'model': 'gpt52',
            'model_name': args.model_name,
            'benchmark': 'mmlu',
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
