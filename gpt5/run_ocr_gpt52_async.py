#!/usr/bin/env python3
"""
Run OCR benchmarks for GPT-5.2 using async/await for better reliability
Supports OCR V2 (2-pass) and OCR V3 (1-pass) modes
"""
import argparse
import json
import os
import sys
import re
import time
import asyncio
import base64
from pathlib import Path
from typing import List, Optional, Dict, Any
from tqdm.asyncio import tqdm as async_tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


class GPT52VLMAsync:
    """Async wrapper for GPT-5.2 OpenAI API"""

    def __init__(self, model_name='gpt-5.2-2025-12-11', api_key=None, max_retries=3):
        from openai import AsyncOpenAI
        self.model_name = model_name
        self.client = AsyncOpenAI(api_key=api_key or os.environ.get('OPENAI_API_KEY'))
        self.max_retries = max_retries

    async def generate(self, messages, max_tokens=1024, system_prompt=None, temperature=0.1):
        """Generate response from GPT-5.2 with retry logic"""
        # Build messages list
        api_messages = []

        # Add system prompt if provided
        if system_prompt:
            api_messages.append({"role": "system", "content": system_prompt})

        # Process messages
        for msg in messages:
            if msg['role'] == 'system' and not system_prompt:
                api_messages.append(msg)
            elif msg['role'] == 'user':
                content = msg['content']
                if isinstance(content, list):
                    # Handle multimodal content
                    api_content = []
                    for item in content:
                        if item['type'] == 'image':
                            # Skip image placeholder, will be added separately
                            continue
                        elif item['type'] == 'text':
                            api_content.append({"type": "text", "text": item['text']})
                        elif item['type'] == 'image_url':
                            api_content.append(item)
                    api_messages.append({"role": "user", "content": api_content})
                else:
                    api_messages.append({"role": "user", "content": content})

        sampling = {}
        if self.model_name.startswith('gpt-5.2'):
            sampling = {'reasoning_effort': 'none', 'temperature': temperature}

        # Retry loop
        for attempt in range(self.max_retries):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model_name,
                    messages=api_messages,
                    max_completion_tokens=max_tokens,
                    **sampling,
                )
                return response.choices[0].message.content
            except Exception as e:
                if attempt == self.max_retries - 1:
                    print(f"API Error after {self.max_retries} attempts: {e}")
                    return None
                # Exponential backoff
                await asyncio.sleep(2 ** attempt)

        return None


def parse_args():
    parser = argparse.ArgumentParser(description='GPT-5.2 OCR benchmark evaluation (async)')
    parser.add_argument('--model_name', type=str, default='gpt-5.2-2025-12-11')
    parser.add_argument('--benchmark', type=str, required=True,
                       choices=['mmlu', 'arc', 'gsm8k', 'humaneval'])
    parser.add_argument('--mode', type=str, default='ocr_v2',
                       choices=['ocr_v2', 'ocr_v3'],
                       help='ocr_v2=2-pass, ocr_v3=1-pass (not required if --both_modes is set)')
    parser.add_argument('--data_file', type=str, default=None)
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--max_tokens', type=int, help='Max tokens for answering (4096 for OCR-1P, 1024 for OCR-2P)')
    parser.add_argument('--ocr_max_tokens', type=int, default=1024)
    parser.add_argument('--output_dir', type=str, default='output/ocr_2p')
    parser.add_argument('--checkpoint_every', type=int, default=100)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--api_key', type=str, default=None)
    parser.add_argument('--concurrency', type=int, default=8,
                       help='Max concurrent API requests (default: 8)')
    parser.add_argument('--both_modes', action='store_true',
                       help='Run both ocr_v2 and ocr_v3 sequentially')
    return parser.parse_args()


def load_dataset(data_file: str, benchmark: str) -> List[dict]:
    """Load dataset from JSONL file(s)"""
    samples = []

    if benchmark == 'mmlu':
        # MMLU has multiple subject files
        import glob
        data_dir = Path(data_file).parent
        for subject_file in sorted(glob.glob(str(data_dir / '*_test.jsonl'))):
            with open(subject_file) as f:
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
    else:
        # Other benchmarks have single test file
        with open(data_file) as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))

    return samples


def extract_answer_from_tags(response: str) -> Optional[str]:
    """Extract content from <answer>...</answer> tags - gets the LAST occurrence"""
    if not response:
        return None
    matches = list(re.finditer(r'<answer>(.*?)</answer>', response, re.IGNORECASE | re.DOTALL))
    if matches:
        return matches[-1].group(1).strip()
    return None


def evaluate_answer(response: str, ground_truth: str, benchmark: str, sample: dict = None) -> bool:
    """Evaluate response based on benchmark type"""
    ans_content = extract_answer_from_tags(response)
    if ans_content is None:
        return False

    ans_content = ans_content.strip()
    if not ans_content:
        return False

    if benchmark in ['arc', 'mmlu']:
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
        try:
            ans_clean = re.sub(r'[^\d.\-]', '', ans_content)
            gt_clean = re.sub(r'[^\d.\-]', '', str(ground_truth))
            nums_pred = re.findall(r'-?\d+\.?\d*', ans_clean)
            nums_gt = re.findall(r'-?\d+\.?\d*', gt_clean)
            if nums_pred and nums_gt:
                pred_val = float(nums_pred[-1])
                gt_val = float(nums_gt[-1])
                return abs(pred_val - gt_val) < 0.001
        except:
            pass
        return ans_content.strip() == str(ground_truth).strip()

    elif benchmark == 'humaneval':
        return len(ans_content) > 20 and ('def ' in ans_content or 'return' in ans_content)

    return False


async def run_ocr_v2_two_pass(vlm_model, image_path, question, choices, benchmark, ocr_max_tokens, max_tokens):
    """Run OCR V2: Two-pass (extract then answer)"""
    # Step 1: OCR extraction
    ocr_system_prompt = """You are an Optical Character Recognition (OCR) model. Your task is to extract all readable text from the provided image.

Instructions:
1. Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.
2. Preserve line breaks and spacing whenever possible.
3. For structured content (tables, forms, equations, lists), format using simple text notation:
   - Tables: use tabs or | separators between columns
   - Lists: use bullet points (-) or numbers
   - Equations: reproduce mathematical symbols faithfully
4. If a word or section is unclear, write [illegible] in its place.
5. Do not interpret, summarize, or translate the text—transcribe it exactly as shown."""

    # Load and encode image
    with open(image_path, 'rb') as img_file:
        image_data = base64.b64encode(img_file.read()).decode('utf-8')

    ocr_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_data}"
                    }
                },
                {
                    "type": "text",
                    "text": "Please extract all text from this image:"
                }
            ]
        }
    ]

    extracted_text = await vlm_model.generate(ocr_messages, max_tokens=ocr_max_tokens, system_prompt=ocr_system_prompt)

    if not extracted_text:
        return None, None

    # Step 2: Answer based on extracted text
    if benchmark in ['mmlu', 'arc']:
        answer_prompt = f"""Answer the following multiple choice question. Respond with just the letter of the correct answer (A, B, C, or D).

{extracted_text}

Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.

Answer:"""
    elif benchmark == 'gsm8k':
        answer_prompt = f"""Solve the following problem based on the extracted text.

{extracted_text}

Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."""
    elif benchmark == 'humaneval':
        answer_prompt = f"""Solve the following problem based on the extracted text.

{extracted_text}

Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."""

    answer_messages = [
        {
            "role": "user",
            "content": answer_prompt
        }
    ]

    temperature = 0.2 if benchmark == 'humaneval' else 0.1
    final_response = await vlm_model.generate(answer_messages, max_tokens=max_tokens, temperature=temperature)
    return extracted_text, final_response


async def run_ocr_v3_one_pass(vlm_model, image_path, question, choices, benchmark, max_tokens):
    """Run OCR V3: One-pass (extract and answer together)"""
    system_prompt = """You are an Optical Character Recognition (OCR) model and an expert at solving multiple choice questions. Your task involves two steps:
1. Extract all readable text from the provided image, including the question, options, and any other content.
2. Then treat the extracted content as a textual problem and solve it.

OCR Instructions:
- Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.
- Preserve line breaks and spacing whenever possible.
- For structured content (tables, forms, equations, lists), format using simple text notation.
- If a word or section is unclear, write [illegible] in its place.
- Do not interpret, summarize, or translate the text—transcribe it exactly as shown."""

    user_prompt = """Please first extract all text from this image using your OCR capability, then answer the multiple-choice question based on the extracted content. Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."""

    # Load and encode image
    with open(image_path, 'rb') as img_file:
        image_data = base64.b64encode(img_file.read()).decode('utf-8')

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_data}"
                    }
                },
                {
                    "type": "text",
                    "text": user_prompt
                }
            ]
        }
    ]

    temperature = 0.2 if benchmark == 'humaneval' else 0.1
    response = await vlm_model.generate(
        messages, max_tokens=max_tokens, system_prompt=system_prompt, temperature=temperature
    )
    return None, response


async def process_sample(sample, idx, args, vlm_model, image_dir, semaphore):
    """Process a single sample with semaphore for concurrency control"""
    async with semaphore:
        try:
            # Get image path
            if args.benchmark == 'humaneval':
                image_path = os.path.join(image_dir, f'problem_{idx:04d}.png')
            elif args.benchmark == 'mmlu':
                subject = sample.get('_subject', sample.get('subject', ''))
                if subject:
                    subject_dir = f"{subject}_test"
                    sample_idx = sample.get('index', idx)
                    image_path = os.path.join(image_dir, subject_dir, f'question_{sample_idx:04d}.png')
                else:
                    image_path = os.path.join(image_dir, f'question_{idx:04d}.png')
            else:
                image_path = os.path.join(image_dir, f'question_{idx:04d}.png')

            if not os.path.exists(image_path):
                return {
                    'sample_idx': idx,
                    'is_correct': False,
                    'raw_response': 'Image not found',
                    'error': 'Image not found'
                }

            # Get question and ground truth
            question = sample.get('question', '')
            choices = sample.get('choices', [])

            if args.benchmark == 'mmlu':
                ground_truth = sample.get('answer', sample.get('answer_key', ''))
            elif args.benchmark == 'arc':
                ground_truth = sample.get('answerKey', sample.get('answer', ''))
            elif args.benchmark == 'gsm8k':
                answer = sample.get('answer', '')
                ground_truth = re.findall(r'####\s*(-?\d+\.?\d*)', answer)
                ground_truth = ground_truth[0] if ground_truth else answer
            elif args.benchmark == 'humaneval':
                ground_truth = sample.get('canonical_solution', '')

            # Run OCR based on mode
            if args.mode == 'ocr_v2':
                extracted_text, response = await run_ocr_v2_two_pass(
                    vlm_model, image_path, question, choices, args.benchmark,
                    args.ocr_max_tokens, args.max_tokens
                )
            else:  # ocr_v3
                extracted_text, response = await run_ocr_v3_one_pass(
                    vlm_model, image_path, question, choices, args.benchmark,
                    args.max_tokens
                )

            if response is None:
                return {
                    'sample_idx': idx,
                    'is_correct': False,
                    'raw_response': 'API call failed',
                    'error': 'API call failed'
                }

            # Evaluate
            is_correct = evaluate_answer(response, ground_truth, args.benchmark, sample)
            parsed_response = extract_answer_from_tags(response)

            return {
                'sample_idx': idx,
                'question': question,
                'choices': choices,
                'ground_truth': ground_truth,
                'raw_response': response,
                'is_correct': is_correct,
                'parsed_response': parsed_response,
                'extracted_text': extracted_text,
                'metadata': sample.get('metadata', {}),
                'idx': idx
            }

        except Exception as e:
            return {
                'sample_idx': idx,
                'is_correct': False,
                'raw_response': f'Error: {str(e)}',
                'error': str(e)
            }


async def run_benchmark(args, mode_override=None):
    """Run benchmark with specified or overridden mode"""
    args = argparse.Namespace(**vars(args))
    args.mode = mode_override or args.mode
    if args.max_tokens is None:
        args.max_tokens = 4096 if args.mode == 'ocr_v3' else 1024

    # Adjust output directory based on mode
    if args.mode == 'ocr_v3':
        args.output_dir = 'output/ocr_1p'
    else:
        args.output_dir = 'output/ocr_2p'

    os.makedirs(args.output_dir, exist_ok=True)

    # Output filename
    mode_suffix = '2p' if args.mode == 'ocr_v2' else '1p'
    output_file = os.path.join(args.output_dir, f'v2_{args.benchmark}_gpt52_ocr_{mode_suffix}.json')

    # Initialize model
    print(f"\nInitializing GPT-5.2 model: {args.model_name} (mode: {args.mode})")
    vlm_model = GPT52VLMAsync(model_name=args.model_name, api_key=args.api_key)

    # Load dataset
    print(f"Loading dataset from: {args.data_file}")
    samples = load_dataset(args.data_file, args.benchmark)
    print(f"Loaded {len(samples)} samples")

    # Check for existing progress if resuming
    processed_indices = set()
    results = []
    correct_count = 0

    if args.resume and os.path.exists(output_file):
        print(f"Resuming from existing results: {output_file}")
        with open(output_file, 'r') as f:
            existing_data = json.load(f)
            results = existing_data.get('results', [])
            processed_indices = {r['sample_idx'] for r in results}
            correct_count = sum(1 for r in results if r.get('is_correct', False))
        print(f"Already processed {len(processed_indices)} samples")

    # Process samples with async concurrency control
    semaphore = asyncio.Semaphore(args.concurrency)
    start_time = time.time()

    # Create tasks only for unprocessed samples
    tasks = []
    for idx, sample in enumerate(samples):
        if idx not in processed_indices:
            task = process_sample(sample, idx, args, vlm_model, args.image_dir, semaphore)
            tasks.append(task)

    # Process with progress bar
    if tasks:
        print(f"Processing {len(tasks)} remaining samples...")
        for coro in async_tqdm.as_completed(tasks, total=len(tasks),
                                            desc=f"Processing {args.benchmark} {args.mode}"):
            result = await coro
            results.append(result)
            if result['is_correct']:
                correct_count += 1

            # Checkpoint periodically
            if len(results) % args.checkpoint_every == 0:
                save_checkpoint(output_file, args, samples, results, correct_count, start_time)

    # Calculate metrics
    total_time = time.time() - start_time
    accuracy = correct_count / len(results) if results else 0

    # Save final results
    output_data = {
        'dataset_name': args.benchmark,
        'total_samples': len(samples),
        'processed_samples': len(results),
        'correct_predictions': correct_count,
        'accuracy': accuracy,
        'category_results': None,
        'inference_time': total_time,
        'model_name': args.model_name,
        'ocr_mode': args.mode,
        'max_tokens': args.max_tokens,
        'ocr_max_tokens': args.ocr_max_tokens,
        'concurrency': args.concurrency,
        'results': sorted(results, key=lambda x: x['sample_idx'])
    }

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Results saved to: {output_file}")
    print(f"Total samples in dataset: {len(samples)}")
    print(f"Processed samples: {len(results)}")
    print(f"Correct: {correct_count}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Total time: {total_time:.2f}s")
    print(f"{'='*60}\n")

    return accuracy


def save_checkpoint(output_file, args, samples, results, correct_count, start_time):
    """Save checkpoint during processing"""
    total_time = time.time() - start_time
    accuracy = correct_count / len(results) if results else 0

    output_data = {
        'dataset_name': args.benchmark,
        'total_samples': len(samples),
        'processed_samples': len(results),
        'correct_predictions': correct_count,
        'accuracy': accuracy,
        'category_results': None,
        'inference_time': total_time,
        'model_name': args.model_name,
        'ocr_mode': args.mode,
        'results': sorted(results, key=lambda x: x['sample_idx']),
        'checkpoint': True
    }

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)


async def main_async():
    args = parse_args()

    # Setup paths
    if not args.data_file:
        base_data_dir = Path('data')
        if args.benchmark == 'mmlu':
            args.data_file = str(base_data_dir / 'mmlu_text' / 'placeholder.jsonl')
        elif args.benchmark == 'arc':
            args.data_file = str(base_data_dir / 'arc_test' / 'arc_test.jsonl')
        elif args.benchmark == 'gsm8k':
            args.data_file = str(base_data_dir / 'gsm8k_test' / 'gsm8k_test.jsonl')
        elif args.benchmark == 'humaneval':
            args.data_file = str(base_data_dir / 'humaneval_test' / 'humaneval_test.jsonl')

    print("="*60)
    print("GPT-5.2 OCR Benchmark Evaluation (Async)")
    print(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    if args.both_modes:
        # Run both modes sequentially
        print("\nRunning both OCR modes sequentially...")
        print("\n[1/2] Starting OCR V2 (2-pass)...")
        acc_v2 = await run_benchmark(args, mode_override='ocr_v2')

        print("\n[2/2] Starting OCR V3 (1-pass)...")
        acc_v3 = await run_benchmark(args, mode_override='ocr_v3')

        print("\n" + "="*60)
        print("Both modes completed!")
        print(f"OCR V2 (2-pass) accuracy: {acc_v2:.4f}")
        print(f"OCR V3 (1-pass) accuracy: {acc_v3:.4f}")
        print("="*60)
    else:
        # Run single mode
        await run_benchmark(args)


def main():
    asyncio.run(main_async())


if __name__ == '__main__':
    main()
