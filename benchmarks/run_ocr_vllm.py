#!/usr/bin/env python3
"""
OCR benchmark evaluation using vLLM
Supports: MMLU, ARC with ocr_v2 (two-pass) and ocr_v3 (one-pass) modes

OCR V2: Two-pass inference
  1. Image -> Model extracts text (OCR)
  2. Extracted text -> Model reasons and answers

OCR V3: One-pass inference
  - Image + OCR instructions -> Model does OCR + reasoning in single call
"""
import argparse
import json
import os
import glob
import re
import base64
from io import BytesIO
from tqdm import tqdm
from vllm import LLM, SamplingParams
from typing import List, Optional, Dict, Any, Tuple
from PIL import Image

# Model configurations
MODEL_CONFIGS = {
    'qwen7b': 'Qwen/Qwen2.5-VL-7B-Instruct',
    'qwen32b': 'Qwen/Qwen2.5-VL-32B-Instruct',
    'qwen3_8b': 'Qwen/Qwen3-VL-8B-Instruct',
    'internlm': 'OpenGVLab/InternVL3-8B',
    'internvl35': 'OpenGVLab/InternVL3_5-8B-Instruct',
    'pixtral': 'mistralai/Pixtral-12B-2409',
}

# InternVL3.5 thinking mode system prompt
# See: https://huggingface.co/OpenGVLab/InternVL3_5-8B
R1_SYSTEM_PROMPT = """You are an AI assistant that rigorously follows this response protocol:

1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.

2. After the thinking section, provide a clear, concise, and direct answer to the user's question. Separate the answer from the think section with a newline.

Ensure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section."""

# OCR system prompts
OCR_EXTRACTION_PROMPT = """You are an Optical Character Recognition (OCR) model. Your task is to extract all readable text from the provided image.

Instructions:
1. Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.
2. Preserve line breaks and spacing whenever possible.
3. For structured content (tables, forms, equations, lists), format using simple text notation.
4. If a word or section is unclear, write [illegible] in its place.
5. Do not interpret, summarize, or translate the text—transcribe it exactly as shown.

Please extract all text from this image:"""

# OCR V3 system prompts (benchmark-specific)
OCR_V3_SYSTEM_PROMPT_MC = """You are an Optical Character Recognition (OCR) model and an expert at solving multiple choice questions. Your task involves two steps:
1. Extract all readable text from the provided image, including the question, options, and any other content.
2. Then treat the extracted content as a textual problem and solve it.

OCR Instructions:
- Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.
- Preserve line breaks and spacing whenever possible.
- For structured content (tables, forms, equations, lists), format using simple text notation.
- If a word or section is unclear, write [illegible] in its place.
- Do not interpret, summarize, or translate the text—transcribe it exactly as shown."""

OCR_V3_SYSTEM_PROMPT_MATH = """You are an Optical Character Recognition (OCR) model and an expert at solving mathematical problems. Your task involves two steps:
1. Extract all readable text from the provided image, including the question, equations, and any other content.
2. Then solve the problem based on the extracted content.

OCR Instructions:
- Identify and transcribe all visible text exactly as it appears, including numbers, punctuation, and symbols.
- Preserve line breaks and spacing whenever possible.
- For mathematical content (equations, diagrams, tables), format using clear text notation.
- If a word or section is unclear, write [illegible] in its place.
- Do not interpret, summarize, or translate the text—transcribe it exactly as shown."""

OCR_V3_SYSTEM_PROMPT_CODE = """You are an Optical Character Recognition (OCR) model and an expert at code completion. Your task involves two steps:
1. Extract all readable text from the provided image, including the code, docstrings, and any other content.
2. Then complete the code based on the extracted content.

OCR Instructions:
- Identify and transcribe all visible text exactly as it appears, including code, punctuation, and symbols.
- Preserve line breaks and spacing whenever possible.
- For code content, maintain proper indentation and formatting.
- If a word or section is unclear, write [illegible] in its place.
- Do not interpret, summarize, or translate the text—transcribe it exactly as shown."""

# OCR V3 user prompts (benchmark-specific)
OCR_V3_USER_PROMPT_MC = """Please first extract all text from this image using your OCR capability, then answer the multiple-choice question based on the extracted content. Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."""

OCR_V3_USER_PROMPT_MATH = """Please first extract all text from this image using your OCR capability, then solve the math problem based on the extracted content. Enclose only the final numeric answer within <answer> and </answer>. Do not include any additional text inside the tags."""

OCR_V3_USER_PROMPT_CODE = """Please first extract all text from this image using your OCR capability, then complete the function based on the extracted content. Enclose only the complete function implementation within <answer> and </answer>. Do not include any additional text inside the tags."""


def parse_args():
    parser = argparse.ArgumentParser(description='OCR benchmark evaluation with vLLM')
    parser.add_argument('--model', type=str, required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument('--benchmark', type=str, required=True, choices=['mmlu', 'arc', 'gsm8k', 'humaneval'])
    parser.add_argument('--mode', type=str, required=True, choices=['ocr_v2', 'ocr_v3'])
    parser.add_argument('--data_dir', type=str, default=None, help='Data directory')
    parser.add_argument('--image_dir', type=str, default=None, help='Image directory')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--max_tokens', type=int, help='Max tokens for reasoning/answer (4096 for OCR-1P, 1024 for OCR-2P)')
    parser.add_argument('--ocr_max_tokens', type=int, default=1024, help='Max tokens for OCR extraction (V2 only)')
    parser.add_argument('--temperature', type=float, help='Answering temperature (0.2 for HumanEval, 0.1 otherwise)')
    parser.add_argument('--gpu_memory', type=float, default=0.9)
    parser.add_argument('--checkpoint_every', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--model_path', type=str, default=None, help='Local model path (optional)')
    parser.add_argument('--max_model_len', type=int, default=None, help='Max model sequence length (default: auto per model)')
    args = parser.parse_args()
    if args.max_tokens is None:
        args.max_tokens = 4096 if args.mode == 'ocr_v3' else 1024
    if args.temperature is None:
        args.temperature = 0.2 if args.benchmark == 'humaneval' else 0.1
    return args


def get_processor_for_model(model_key: str, model_path: str = None):
    """Get the appropriate processor for models that need chat templates"""
    from transformers import AutoProcessor
    model_name = model_path or MODEL_CONFIGS[model_key]
    return AutoProcessor.from_pretrained(model_name, trust_remote_code=True)


def get_tokenizer_for_model(model_key: str, model_path: str = None):
    """Get tokenizer for InternVL3.5 (uses tokenizer, not processor)"""
    from transformers import AutoTokenizer
    model_name = model_path or MODEL_CONFIGS[model_key]
    return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


def format_multimodal_prompt_internvl35(
    text_prompt: str,
    image_path: str,
    tokenizer,
    system_prompt: str = None,
) -> Tuple[str, Optional[Image.Image]]:
    """Format prompt for InternVL3.5 with ChatML and optional system prompt.

    Args:
        text_prompt: The text portion of the prompt
        image_path: Path to the image file
        tokenizer: InternVL3.5 tokenizer for apply_chat_template
        system_prompt: System prompt (R1 for thinking, or None for no thinking)
    """
    try:
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Warning: Could not load image {image_path}: {e}")
        return text_prompt, None

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({
        "role": "user",
        "content": f"<image>\n{text_prompt}" if text_prompt else "<image>"
    })
    formatted_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return formatted_prompt, img


def format_text_prompt_internvl35(
    text_prompt: str,
    tokenizer,
    system_prompt: str = None,
) -> str:
    """Format text-only prompt for InternVL3.5 with ChatML and optional system prompt."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": text_prompt})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def format_multimodal_prompt_pixtral(
    text_prompt: str,
    image_path: str,
    processor
) -> Tuple[Optional[List[Dict]], Optional[Image.Image]]:
    """Format prompt for Pixtral model with image

    For Pixtral in vLLM, return messages format for chat() API.
    Returns (messages, image) tuple where messages are in vLLM chat format.
    """
    try:
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Warning: Could not load image {image_path}: {e}")
        return None, None

    # Convert image to base64 data URI for vLLM chat API
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
    data_uri = f"data:image/png;base64,{img_base64}"

    # Return messages format for vLLM chat() API
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": text_prompt},
            {"type": "image_url", "image_url": {"url": data_uri}}
        ]
    }]

    return messages, img


def format_multimodal_prompt_qwen(
    text_prompt: str,
    image_path: str,
    processor
) -> Tuple[str, Optional[Image.Image]]:
    """Format prompt for Qwen models with image"""
    try:
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Warning: Could not load image {image_path}: {e}")
        return text_prompt, None

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": text_prompt}
            ]
        }
    ]
    formatted_prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    return formatted_prompt, img


def create_multimodal_prompt(
    text: str,
    image_path: str,
    processor,
    model_key: str = None,
    system_prompt: str = None,
) -> Dict[str, Any]:
    """Create multimodal prompt for vLLM

    Returns dict with either:
    - For Pixtral: {"messages": [...], "is_pixtral": True} for chat() API
    - For others: {"prompt": str, "multi_modal_data": {...}} for generate() API
    """
    if image_path and os.path.exists(image_path):
        # InternVL3.5: use tokenizer-based formatting
        if model_key == 'internvl35':
            formatted_prompt, img = format_multimodal_prompt_internvl35(
                text, image_path, processor, system_prompt=system_prompt
            )
            if img is not None:
                return {
                    "prompt": formatted_prompt,
                    "multi_modal_data": {"image": img}
                }

        # Check if Pixtral model
        is_pixtral = "Pixtral" in processor.__class__.__name__ or "mistral" in str(type(processor)).lower()

        if is_pixtral:
            messages, img = format_multimodal_prompt_pixtral(text, image_path, processor)
            if messages is not None:
                return {
                    "messages": messages,
                    "is_pixtral": True
                }
        else:
            formatted_prompt, img = format_multimodal_prompt_qwen(text, image_path, processor)
            if img is not None:
                return {
                    "prompt": formatted_prompt,
                    "multi_modal_data": {"image": img}
                }
    return {"prompt": text}


def create_text_prompt_qwen(text: str, processor, model_key: str = None, system_prompt: str = None) -> str:
    """Create text-only prompt for models (for V2 reasoning step)"""
    # InternVL3.5: use tokenizer-based ChatML formatting
    if model_key == 'internvl35':
        return format_text_prompt_internvl35(text, processor, system_prompt=system_prompt)

    messages = [
        {
            "role": "user",
            "content": text
        }
    ]

    # Check if Pixtral (Mistral tokenizer doesn't support add_generation_prompt)
    is_pixtral = "Pixtral" in processor.__class__.__name__ or "mistral" in str(type(processor)).lower()

    if is_pixtral:
        return processor.apply_chat_template(
            messages,
            tokenize=False
        )
    else:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )


def load_mmlu_dataset(data_dir: str, image_dir: str) -> List[dict]:
    """Load MMLU dataset from metadata.json files in image directories"""
    samples = []
    # MMLU data is stored as metadata.json in each subject directory under image_dir
    for subject_dir in sorted(glob.glob(f'{image_dir}/*_test')):
        subject = os.path.basename(subject_dir)
        metadata_file = os.path.join(subject_dir, 'metadata.json')
        if os.path.exists(metadata_file):
            with open(metadata_file) as f:
                subject_data = json.load(f)
            for sample in subject_data:
                sample['_subject'] = subject
                idx = sample.get('index', 0)
                sample['_image_path'] = os.path.join(subject_dir, f'question_{idx:04d}.png')
                # Normalize answer key
                if 'answer' in sample and 'answer_key' not in sample:
                    # Convert numeric answer to letter (0->A, 1->B, etc.)
                    ans = sample['answer']
                    if isinstance(ans, int) and 0 <= ans <= 3:
                        sample['answer_key'] = chr(65 + ans)
                    else:
                        sample['answer_key'] = str(ans)
                samples.append(sample)
    return samples


def load_arc_dataset(data_dir: str, image_dir: str) -> List[dict]:
    """Load ARC dataset"""
    samples = []
    jsonl_file = os.path.join(data_dir, 'arc_test.jsonl')
    if os.path.exists(jsonl_file):
        with open(jsonl_file) as f:
            for i, line in enumerate(f):
                sample = json.loads(line)
                sample['_image_path'] = os.path.join(image_dir, f'question_{i:04d}.png')
                samples.append(sample)
    return samples


def load_gsm8k_dataset(data_dir: str, image_dir: str) -> List[dict]:
    """Load GSM8K dataset"""
    samples = []
    # Try metadata.json first
    metadata_file = os.path.join(image_dir, 'metadata.json')
    if os.path.exists(metadata_file):
        with open(metadata_file) as f:
            data = json.load(f)
        for i, sample in enumerate(data):
            sample['_image_path'] = os.path.join(image_dir, f'question_{i:04d}.png')
            samples.append(sample)
    else:
        # Try jsonl file
        jsonl_file = os.path.join(data_dir, 'gsm8k_test.jsonl')
        if os.path.exists(jsonl_file):
            with open(jsonl_file) as f:
                for i, line in enumerate(f):
                    sample = json.loads(line)
                    sample['_image_path'] = os.path.join(image_dir, f'question_{i:04d}.png')
                    samples.append(sample)
    return samples


def load_humaneval_dataset(data_dir: str, image_dir: str) -> List[dict]:
    """Load HumanEval dataset"""
    samples = []
    # Try metadata.json first
    metadata_file = os.path.join(image_dir, 'metadata.json')
    if os.path.exists(metadata_file):
        with open(metadata_file) as f:
            data = json.load(f)
        for i, sample in enumerate(data):
            # Use image_path from metadata if available, otherwise try question_XXXX.png
            if 'image_path' in sample:
                sample['_image_path'] = os.path.join(image_dir, sample['image_path'])
            else:
                sample['_image_path'] = os.path.join(image_dir, f'question_{i:04d}.png')
            samples.append(sample)
    else:
        # Try jsonl file
        jsonl_file = os.path.join(data_dir, 'humaneval_test.jsonl')
        if os.path.exists(jsonl_file):
            with open(jsonl_file) as f:
                for i, line in enumerate(f):
                    sample = json.loads(line)
                    sample['_image_path'] = os.path.join(image_dir, f'question_{i:04d}.png')
                    samples.append(sample)
    return samples


def extract_answer_from_tags(response: str) -> Optional[str]:
    """Extract content from <answer>...</answer> tags"""
    if not response:
        return None
    match = re.search(r'<answer>(.*?)</answer>', response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def normalize_number(s: str) -> Optional[float]:
    """Normalize a numeric string to float, handling commas, fractions, etc."""
    if not s:
        return None
    s = s.strip()
    # Remove commas
    s = s.replace(',', '')
    # Remove dollar signs, percent signs
    s = s.replace('$', '').replace('%', '')
    # Handle fractions like "1/2"
    if '/' in s and s.count('/') == 1:
        try:
            num, denom = s.split('/')
            return float(num) / float(denom)
        except (ValueError, ZeroDivisionError):
            pass
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def evaluate_numeric_answer(response: str, ground_truth: str) -> bool:
    """Evaluate numeric answer (for GSM8K, MATH, etc.)"""
    if not response or not ground_truth:
        return False

    # Extract answer from tags
    ans_content = extract_answer_from_tags(response)
    if ans_content is None:
        # Try to find last number in response
        numbers = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', response)
        if numbers:
            ans_content = numbers[-1]
        else:
            return False

    # Normalize both answers
    pred_num = normalize_number(ans_content)
    gt_num = normalize_number(str(ground_truth))

    if pred_num is None or gt_num is None:
        return False

    # Compare with tolerance for floating point
    return abs(pred_num - gt_num) < 1e-6


def evaluate_code_answer(response: str, ground_truth: str) -> bool:
    """Evaluate code answer (for HumanEval) - placeholder for now"""
    # For HumanEval, we just save the response for later execution evaluation
    # Return False as placeholder since we can't evaluate without executing
    return False


def evaluate_mc_answer(response: str, ground_truth: str, choices: List[str] = None) -> bool:
    """Evaluate multiple choice answer"""
    if not response or not ground_truth:
        return False

    ans_content = extract_answer_from_tags(response)
    if ans_content is None:
        # Try to find answer letter in response
        letter_match = re.search(r'\b([A-Da-d])\b', response)
        if letter_match:
            ans_content = letter_match.group(1)
        else:
            return False

    ans_content = ans_content.strip().upper()
    gt_upper = str(ground_truth).upper().strip()

    # Handle numeric ground truth (0-3 -> A-D)
    if gt_upper.isdigit():
        gt_idx = int(gt_upper)
        if 0 <= gt_idx <= 3:
            gt_upper = chr(65 + gt_idx)

    # Single letter comparison
    if len(ans_content) == 1 and ans_content in ['A', 'B', 'C', 'D']:
        return ans_content == gt_upper

    # Letter with separator
    letter_match = re.match(r'^([A-Da-d])[.):\s]', ans_content)
    if letter_match:
        return letter_match.group(1).upper() == gt_upper

    return False


def evaluate_answer(response: str, ground_truth: str, benchmark: str, choices: List[str] = None) -> bool:
    """Evaluate answer based on benchmark type"""
    if benchmark in ['mmlu', 'arc']:
        return evaluate_mc_answer(response, ground_truth, choices)
    elif benchmark == 'gsm8k':
        return evaluate_numeric_answer(response, ground_truth)
    elif benchmark == 'humaneval':
        return evaluate_code_answer(response, ground_truth)
    else:
        # Default to MC
        return evaluate_mc_answer(response, ground_truth, choices)


def get_checkpoint_path(model: str, benchmark: str, mode: str) -> str:
    """Get checkpoint file path"""
    os.makedirs('results/ocr_vllm/checkpoints', exist_ok=True)
    return f'results/ocr_vllm/checkpoints/{benchmark}_{model}_{mode}.json'


def save_checkpoint(checkpoint_path: str, results: List[dict], processed_indices: set, correct: int, total: int):
    """Save checkpoint"""
    with open(checkpoint_path, 'w') as f:
        json.dump({
            'results': results,
            'processed_indices': list(processed_indices),
            'correct': correct,
            'total': total
        }, f)
    print(f'Checkpoint saved: {len(processed_indices)} samples processed')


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


def run_ocr_v3(args, llm, processor, samples, processed_indices, results, correct, total):
    """Run OCR V3 (one-pass) evaluation"""

    # Keep InternVL3.5's model-specific stop tokens.
    if args.model == 'internvl35':
        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            stop=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        )
    else:
        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            repetition_penalty=1.1,
        )

    # Prepare unprocessed samples
    unprocessed = [(i, s) for i, s in enumerate(samples) if i not in processed_indices]
    print(f'Samples to process: {len(unprocessed)}')

    checkpoint_path = get_checkpoint_path(args.model, args.benchmark, args.mode)
    batches_since_checkpoint = 0

    # Select appropriate V3 prompts based on benchmark
    if args.benchmark in ['mmlu', 'arc']:
        ocr_system_prompt = OCR_V3_SYSTEM_PROMPT_MC
        user_prompt = OCR_V3_USER_PROMPT_MC
    elif args.benchmark == 'gsm8k':
        ocr_system_prompt = OCR_V3_SYSTEM_PROMPT_MATH
        user_prompt = OCR_V3_USER_PROMPT_MATH
    elif args.benchmark == 'humaneval':
        ocr_system_prompt = OCR_V3_SYSTEM_PROMPT_CODE
        user_prompt = OCR_V3_USER_PROMPT_CODE
    else:
        # Default to MC
        ocr_system_prompt = OCR_V3_SYSTEM_PROMPT_MC
        user_prompt = OCR_V3_USER_PROMPT_MC

    # For InternVL3.5: merge R1 thinking prompt + OCR system prompt as system,
    # user prompt goes in user message with image
    if args.model == 'internvl35':
        combined_system = f"{R1_SYSTEM_PROMPT}\n\n{ocr_system_prompt}"
        v3_user_prompt = user_prompt
    else:
        # Other models: combine system and user prompts into single prompt
        combined_system = None
        v3_user_prompt = f"{ocr_system_prompt}\n\n{user_prompt}"

    for batch_start in tqdm(range(0, len(unprocessed), args.batch_size), desc='OCR V3'):
        batch = unprocessed[batch_start:batch_start + args.batch_size]

        # Prepare batch inputs
        batch_inputs = []
        for idx, sample in batch:
            image_path = sample.get('_image_path', '')
            if image_path and os.path.exists(image_path):
                mm_prompt = create_multimodal_prompt(
                    v3_user_prompt, image_path, processor,
                    model_key=args.model, system_prompt=combined_system
                )
                batch_inputs.append(mm_prompt)
            else:
                # Skip samples without valid images
                if args.model == 'internvl35':
                    formatted = format_text_prompt_internvl35(
                        v3_user_prompt, processor, system_prompt=combined_system
                    )
                    batch_inputs.append({"prompt": formatted})
                else:
                    batch_inputs.append({"prompt": v3_user_prompt})

        # Generate
        # Use chat() API for Pixtral, generate() for others
        if batch_inputs and batch_inputs[0].get('is_pixtral', False):
            # Pixtral: use chat() API with messages
            messages_list = [inp.get('messages') if 'messages' in inp else [{"role": "user", "content": inp['prompt']}]
                           for inp in batch_inputs]
            outputs = llm.chat(messages_list, sampling_params)
        else:
            # Other models: use generate() API
            outputs = llm.generate(batch_inputs, sampling_params)

        # Evaluate
        for (idx, sample), output in zip(batch, outputs):
            response = output.outputs[0].text

            if args.benchmark == 'mmlu':
                gt = sample.get('answer_key', sample.get('answer', ''))
                choices = sample.get('choices', [])
            elif args.benchmark == 'arc':
                gt = sample.get('answerKey', sample.get('answer', ''))
                choices = sample.get('choices', [])
            elif args.benchmark == 'gsm8k':
                gt = sample.get('answer', '')
                choices = None
            elif args.benchmark == 'humaneval':
                gt = sample.get('canonical_solution', '')
                choices = None
            else:
                gt = sample.get('answer', '')
                choices = None

            is_correct = evaluate_answer(response, gt, args.benchmark, choices)
            predicted = extract_answer_from_tags(response)

            if is_correct:
                correct += 1
            total += 1
            processed_indices.add(idx)

            results.append({
                'idx': idx,
                'correct': is_correct,
                'predicted': predicted,
                'ground_truth': gt,
                'response': response  # Full response, no truncation
            })

        batches_since_checkpoint += 1
        if batches_since_checkpoint >= args.checkpoint_every:
            save_checkpoint(checkpoint_path, results, processed_indices, correct, total)
            batches_since_checkpoint = 0

    return results, processed_indices, correct, total


def run_ocr_v2(args, llm, processor, samples, processed_indices, results, correct, total):
    """Run OCR V2 (two-pass) evaluation"""

    # Pass 1 (OCR extraction): no thinking mode, low temperature
    if args.model == 'internvl35':
        ocr_sampling_params = SamplingParams(
            temperature=0.1,
            max_tokens=args.ocr_max_tokens,
            stop=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        )
    else:
        ocr_sampling_params = SamplingParams(
            temperature=0.1,
            max_tokens=args.ocr_max_tokens,
            repetition_penalty=1.1,
        )

    # Pass 2 (reasoning)
    if args.model == 'internvl35':
        reasoning_sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            stop=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        )
    else:
        reasoning_sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            repetition_penalty=1.1,
        )

    # Prepare unprocessed samples
    unprocessed = [(i, s) for i, s in enumerate(samples) if i not in processed_indices]
    print(f'Samples to process: {len(unprocessed)}')

    checkpoint_path = get_checkpoint_path(args.model, args.benchmark, args.mode)
    batches_since_checkpoint = 0

    for batch_start in tqdm(range(0, len(unprocessed), args.batch_size), desc='OCR V2'):
        batch = unprocessed[batch_start:batch_start + args.batch_size]

        # PASS 1: OCR Extraction
        ocr_inputs = []
        valid_indices = []  # Track which samples have valid images

        for idx, sample in batch:
            image_path = sample.get('_image_path', '')
            if image_path and os.path.exists(image_path):
                # Pass 1: no thinking mode for InternVL3.5 (just ChatML wrapping)
                mm_prompt = create_multimodal_prompt(
                    OCR_EXTRACTION_PROMPT, image_path, processor,
                    model_key=args.model, system_prompt=None
                )
                ocr_inputs.append(mm_prompt)
                valid_indices.append((idx, sample))
            else:
                # Skip samples without valid images
                total += 1
                processed_indices.add(idx)
                results.append({
                    'idx': idx,
                    'correct': False,
                    'predicted': None,
                    'ground_truth': sample.get('answer_key', sample.get('answerKey', '')),
                    'response': 'NO_IMAGE',
                    'ocr_text': ''
                })

        if not ocr_inputs:
            continue

        # Generate OCR extractions
        # Use chat() API for Pixtral, generate() for others
        if ocr_inputs and ocr_inputs[0].get('is_pixtral', False):
            # Pixtral: use chat() API with messages
            messages_list = [inp['messages'] for inp in ocr_inputs]
            ocr_outputs = llm.chat(messages_list, ocr_sampling_params)
        else:
            # Other models: use generate() API with formatted prompts
            ocr_outputs = llm.generate(ocr_inputs, ocr_sampling_params)

        # PASS 2: Reasoning based on OCR text
        reasoning_inputs = []
        ocr_texts = []

        for output in ocr_outputs:
            ocr_text = output.outputs[0].text.strip()
            ocr_texts.append(ocr_text)

            # Build reasoning prompt based on benchmark type
            if args.benchmark in ['mmlu', 'arc']:
                reasoning_prompt = f"""Answer the following multiple choice question. Respond with just the letter of the correct answer (A, B, C, or D).

{ocr_text}

Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."""
            elif args.benchmark == 'gsm8k':
                reasoning_prompt = f"""Solve the following math problem step by step. After your explanation, provide only the numeric answer.

{ocr_text}

Enclose only the final numeric answer within <answer> and </answer>. Do not include any additional text inside the tags."""
            elif args.benchmark == 'humaneval':
                reasoning_prompt = f"""Complete the following Python function based on the docstring and signature.

{ocr_text}

Enclose only the completed code within <answer> and </answer>. Do not include any additional text inside the tags."""
            else:
                reasoning_prompt = f"""{ocr_text}

Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."""

            # Use text-only prompt for reasoning
            # InternVL3.5: pass 2 uses thinking mode (R1 system prompt)
            formatted_prompt = create_text_prompt_qwen(
                reasoning_prompt, processor,
                model_key=args.model,
                system_prompt=R1_SYSTEM_PROMPT if args.model == 'internvl35' else None
            )
            reasoning_inputs.append({"prompt": formatted_prompt})

        # Generate reasoning answers
        reasoning_outputs = llm.generate(reasoning_inputs, reasoning_sampling_params)

        # Evaluate
        for (idx, sample), ocr_text, output in zip(valid_indices, ocr_texts, reasoning_outputs):
            response = output.outputs[0].text

            if args.benchmark == 'mmlu':
                gt = sample.get('answer_key', sample.get('answer', ''))
                choices = sample.get('choices', [])
            elif args.benchmark == 'arc':
                gt = sample.get('answerKey', sample.get('answer', ''))
                choices = sample.get('choices', [])
            elif args.benchmark == 'gsm8k':
                gt = sample.get('answer', '')
                choices = None
            elif args.benchmark == 'humaneval':
                gt = sample.get('canonical_solution', '')
                choices = None
            else:
                gt = sample.get('answer', '')
                choices = None

            is_correct = evaluate_answer(response, gt, args.benchmark, choices)
            predicted = extract_answer_from_tags(response)

            if is_correct:
                correct += 1
            total += 1
            processed_indices.add(idx)

            results.append({
                'idx': idx,
                'correct': is_correct,
                'predicted': predicted,
                'ground_truth': gt,
                'response': response,  # Full response, no truncation
                'ocr_text': ocr_text  # Full OCR text, no truncation
            })

        batches_since_checkpoint += 1
        if batches_since_checkpoint >= args.checkpoint_every:
            save_checkpoint(checkpoint_path, results, processed_indices, correct, total)
            batches_since_checkpoint = 0

    return results, processed_indices, correct, total


def main():
    args = parse_args()

    # Set up directories
    if args.benchmark == 'mmlu':
        data_dir = args.data_dir or 'data/mmlu_text'
        image_dir = args.image_dir or 'data/mmlu_image'
        samples = load_mmlu_dataset(data_dir, image_dir)
    elif args.benchmark == 'arc':
        data_dir = args.data_dir or 'data/arc_test'
        image_dir = args.image_dir or 'data/arc_test/arc_test_images'
        samples = load_arc_dataset(data_dir, image_dir)
    elif args.benchmark == 'gsm8k':
        data_dir = args.data_dir or 'data/gsm8k_test'
        image_dir = args.image_dir or 'data/gsm8k_test/gsm8k_test_images'
        samples = load_gsm8k_dataset(data_dir, image_dir)
    elif args.benchmark == 'humaneval':
        data_dir = args.data_dir or 'data/humaneval_test'
        image_dir = args.image_dir or 'data/humaneval_test/humaneval_test_images'
        samples = load_humaneval_dataset(data_dir, image_dir)
    else:
        raise ValueError(f"Unknown benchmark: {args.benchmark}")

    print(f'Loaded {len(samples)} samples from {args.benchmark}')

    # Checkpoint handling
    checkpoint_path = get_checkpoint_path(args.model, args.benchmark, args.mode)
    results, processed_indices, correct, total = [], set(), 0, 0

    if args.resume:
        results, processed_indices, correct, total = load_checkpoint(checkpoint_path)
        if processed_indices:
            print(f'Resuming: {len(processed_indices)} samples processed, {correct}/{total} correct')

    # Initialize vLLM
    model_name = args.model_path or MODEL_CONFIGS[args.model]
    print(f'Loading {args.model} ({model_name}) with vLLM...')

    # Determine max_model_len
    if args.max_model_len:
        max_model_len = args.max_model_len
    elif args.model == 'internvl35':
        max_model_len = 32768  # InternVL3.5 thinking mode needs larger context
    elif args.model == 'pixtral':
        max_model_len = 8192
    else:
        max_model_len = 16384

    llm_kwargs = {
        'model': model_name,
        'max_model_len': max_model_len,
        'dtype': 'bfloat16',
        'gpu_memory_utilization': args.gpu_memory,
        'trust_remote_code': True,
        'limit_mm_per_prompt': {"image": 1},
    }

    # Model-specific settings
    if args.model == 'pixtral':
        llm_kwargs['tokenizer_mode'] = 'mistral'
    elif args.model != 'internvl35':
        llm_kwargs['enforce_eager'] = True

    llm = LLM(**llm_kwargs)

    # Load processor/tokenizer for chat template
    if args.model == 'internvl35':
        print(f'Loading tokenizer for {args.model} ChatML formatting...')
        processor = get_tokenizer_for_model(args.model, args.model_path)
    else:
        print(f'Loading processor for {args.model}...')
        processor = get_processor_for_model(args.model, args.model_path)

    # Run evaluation
    if args.mode == 'ocr_v3':
        results, processed_indices, correct, total = run_ocr_v3(
            args, llm, processor, samples, processed_indices, results, correct, total
        )
    else:  # ocr_v2
        results, processed_indices, correct, total = run_ocr_v2(
            args, llm, processor, samples, processed_indices, results, correct, total
        )

    # Final results
    accuracy = correct / total if total > 0 else 0
    print(f'\n{"="*60}')
    print(f'RESULTS: {args.model} on {args.benchmark.upper()} {args.mode}')
    print(f'{"="*60}')
    print(f'Total Samples: {total}')
    print(f'Correct: {correct}')
    print(f'Accuracy: {accuracy*100:.4f}%')
    print(f'{"="*60}')

    # Save results
    os.makedirs('results/ocr_vllm', exist_ok=True)
    output_file = f'results/ocr_vllm/{args.benchmark}_{args.model}_{args.mode}.json'
    with open(output_file, 'w') as f:
        json.dump({
            'model': args.model,
            'model_name': model_name,
            'benchmark': args.benchmark,
            'mode': args.mode,
            'temperature': args.temperature,
            'max_tokens': args.max_tokens,
            'total_samples': total,
            'correct': correct,
            'accuracy': accuracy,
            'results': results
        }, f, indent=2)
    print(f'Results saved to {output_file}')

    # Remove checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print('Checkpoint removed')


if __name__ == '__main__':
    main()
