#!/usr/bin/env python3
"""
Unified multimodal benchmark evaluation using vLLM
Supports: MMLU, GSM8K with text/image/mixed modes
"""
import argparse
import json
import os
import glob
import re
from tqdm import tqdm
from vllm import LLM, SamplingParams
from typing import List, Optional, Dict, Any, Tuple
import base64
from PIL import Image

# InternVL3.5 thinking mode system prompt
# See: https://huggingface.co/OpenGVLab/InternVL3_5-8B
R1_SYSTEM_PROMPT = """You are an AI assistant that rigorously follows this response protocol:

1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.

2. After the thinking section, provide a clear, concise, and direct answer to the user's question. Separate the answer from the think section with a newline.

Ensure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section."""

# Model configurations
MODEL_CONFIGS = {
    'qwen7b': 'Qwen/Qwen2.5-VL-7B-Instruct',
    'qwen32b': 'Qwen/Qwen2.5-VL-32B-Instruct',
    'qwen3_8b': 'Qwen/Qwen3-VL-8B-Instruct',
    'internlm': 'OpenGVLab/InternVL3-8B',
    'internvl35': 'OpenGVLab/InternVL3_5-8B-Instruct',
    'pixtral': 'mistralai/Pixtral-12B-2409',
    'glm4v': 'zai-org/GLM-4.6V',
}

# Model-specific image placeholder formats
# Each model requires different placeholder tokens for multimodal input
MODEL_IMAGE_PLACEHOLDERS = {
    'qwen7b': 'chat_template',      # Uses processor.apply_chat_template with structured messages
    'qwen32b': 'chat_template',     # Uses processor.apply_chat_template with structured messages
    'qwen3_8b': 'chat_template',    # Qwen3-VL uses same format as Qwen2.5-VL
    'internlm': '<image>',          # InternVL uses <image> placeholder in prompt
    'internvl35': 'chat_template',  # InternVL3.5 uses ChatML with R1 system prompt for thinking mode
    'pixtral': '[IMG]',             # Pixtral uses [IMG] placeholder token
    'glm4v': 'chat_template',       # GLM-4V uses chat template with structured messages
}

def parse_args():
    parser = argparse.ArgumentParser(description='Multimodal benchmark evaluation with vLLM')
    parser.add_argument('--model', type=str, required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument('--benchmark', type=str, required=True, choices=['mmlu', 'gsm8k', 'arc'])
    parser.add_argument('--mode', type=str, required=True, choices=['text', 'image', 'mixed'])
    parser.add_argument('--data_dir', type=str, default=None, help='Data directory (auto-detected if not set)')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_tokens', type=int, default=10000)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--gpu_memory', type=float, default=0.9)
    parser.add_argument('--max_model_len', type=int, default=4096, help='Max model sequence length')
    parser.add_argument('--image_base_dir', type=str, default=None, help='Image base dir for MMLU (default: data/mmlu_image)')
    parser.add_argument('--checkpoint_every', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    return parser.parse_args()

def load_image_base64(image_path: str) -> str:
    """Load image and convert to base64"""
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def get_processor_for_model(model_key: str):
    """Get the appropriate processor for models that need chat templates"""
    from transformers import AutoProcessor
    model_name = MODEL_CONFIGS[model_key]
    return AutoProcessor.from_pretrained(model_name, trust_remote_code=True)


def format_multimodal_prompt_for_model(
    text_prompt: str,
    image_path: str,
    model_key: str,
    processor=None
) -> Tuple[str, Optional[Image.Image]]:
    """
    Format prompt with model-specific image placeholder tokens.

    Different VLMs require different placeholder formats:
    - Qwen2.5-VL: Uses processor.apply_chat_template with structured messages
    - InternVL: Uses <image> placeholder token directly in prompt
    - Pixtral: Uses [IMG] token with Mistral instruction format

    Args:
        text_prompt: The text portion of the prompt
        image_path: Path to the image file
        model_key: Model key (qwen7b, qwen32b, internlm, pixtral)
        processor: Optional pre-loaded processor for Qwen models

    Returns:
        Tuple of (formatted_prompt, PIL.Image or None)
    """
    placeholder_type = MODEL_IMAGE_PLACEHOLDERS.get(model_key, '<image>')

    # Load the image
    try:
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Warning: Could not load image {image_path}: {e}")
        return text_prompt, None

    if placeholder_type == 'chat_template':
        # Models using processor.apply_chat_template with structured messages
        if processor is None:
            processor = get_processor_for_model(model_key)

        # Build structured message - format differs by model
        if model_key == 'pixtral':
            # Pixtral uses {"type": "image"} placeholder (no path) and separate images list
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "content": text_prompt}
                    ]
                }
            ]
            # Apply chat template without add_generation_prompt (not supported)
            formatted_prompt = processor.apply_chat_template(messages, tokenize=False)
        elif model_key == 'internvl35':
            # InternVL3.5 uses ChatML format with <image> token and R1 system prompt for thinking
            # Build ChatML with system prompt and <image> in user message
            tokenizer = processor  # For internvl35, we pass the tokenizer as 'processor'
            if tokenizer is None:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIGS[model_key], trust_remote_code=True)
            messages = [
                {"role": "system", "content": R1_SYSTEM_PROMPT},
                {"role": "user", "content": f"<image>\n{text_prompt}" if text_prompt else "<image>"}
            ]
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            return formatted_prompt, img
        elif model_key == 'qwen3_8b':
            # Qwen3-VL uses {"type": "image_url", "image_url": {"url": "..."}} format
            abs_path = os.path.abspath(image_path)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"file://{abs_path}"}},
                        {"type": "text", "text": text_prompt}
                    ]
                }
            ]
            formatted_prompt = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        elif model_key == 'glm4v':
            # GLM-4.6V uses {"type": "image", "url": "..."} format
            abs_path = os.path.abspath(image_path)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "url": f"file://{abs_path}"},
                        {"type": "text", "text": text_prompt}
                    ]
                }
            ]
            formatted_prompt = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            # Qwen2.5-VL uses {"type": "image", "image": path} format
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

    elif placeholder_type == '[IMG]':
        # Pixtral - return text and image, caller will use llm.chat() with image_url format
        return text_prompt, img

    else:
        # InternVL and other models use <image> placeholder directly
        # Format: <image>\n{text_prompt}
        # Note: InternVL uses the same chat template format as Qwen (im_start/im_end)
        # but handles the <image> token differently
        formatted_prompt = f"<image>\n{text_prompt}"
        return formatted_prompt, img


def get_tokenizer_for_model(model_key: str):
    """Get tokenizer for models that need chat template formatting"""
    from transformers import AutoTokenizer
    model_name = MODEL_CONFIGS[model_key]
    return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


def format_internvl35_text_prompt(text_prompt: str, tokenizer=None) -> str:
    """Format text-only prompt for InternVL3.5 with ChatML and R1 thinking system prompt."""
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIGS['internvl35'], trust_remote_code=True)
    messages = [
        {"role": "system", "content": R1_SYSTEM_PROMPT},
        {"role": "user", "content": text_prompt}
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

def load_dataset(benchmark: str, data_dir: str, mode: str = 'text') -> List[dict]:
    """Load benchmark dataset"""
    samples = []

    if benchmark == 'mmlu':
        # Try JSONL first
        jsonl_files = sorted(glob.glob(f'{data_dir}/*_test.jsonl'))
        jsonl_files = [f for f in jsonl_files if 'all_test' not in f]
        if jsonl_files:
            for jsonl_file in jsonl_files:
                subject = os.path.basename(jsonl_file).replace('.jsonl', '')
                with open(jsonl_file) as f:
                    for line in f:
                        sample = json.loads(line)
                        sample['_subject'] = subject
                        samples.append(sample)
        else:
            # Fall back to metadata.json per subject directory
            for subject_dir in sorted(os.listdir(data_dir)):
                metadata_path = os.path.join(data_dir, subject_dir, 'metadata.json')
                if os.path.isdir(os.path.join(data_dir, subject_dir)) and os.path.exists(metadata_path):
                    with open(metadata_path) as f:
                        for item in json.load(f):
                            item['_subject'] = subject_dir
                            samples.append(item)
    elif benchmark == 'gsm8k':
        jsonl_file = f'{data_dir}/gsm8k_test.jsonl'
        if os.path.exists(jsonl_file):
            with open(jsonl_file) as f:
                for line in f:
                    samples.append(json.loads(line))
    elif benchmark == 'arc':
        jsonl_file = f'{data_dir}/arc_test.jsonl'
        if os.path.exists(jsonl_file):
            with open(jsonl_file) as f:
                for line in f:
                    samples.append(json.loads(line))

    return samples

def format_prompt_mmlu(sample: dict, mode: str, image_base_dir: str = 'data/mmlu_image') -> tuple:
    """Format MMLU prompt - returns (text_prompt, image_path or None)"""
    q = sample.get('question', sample.get('text', ''))
    choices = sample.get('choices', [])
    subject = sample.get('_subject', '')
    idx = sample.get('index', 0)

    # Construct image path: data/mmlu_image/{subject}/question_{idx:04d}.png
    image_path = os.path.join(image_base_dir, subject, f'question_{idx:04d}.png')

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
        # Image contains the question, just add instruction
        prompt = instruction.strip()
        return prompt, image_path if os.path.exists(image_path) else None
    else:  # mixed
        prompt = f"{q}\n\n{formatted_choices}{instruction}"
        return prompt, image_path if os.path.exists(image_path) else None

def format_prompt_arc(sample: dict, mode: str, image_base_dir: str = 'data/arc_test') -> tuple:
    """Format ARC prompt - returns (text_prompt, image_path or None)"""
    q = sample.get('question', '')
    choices = sample.get('choices', [])
    idx = sample.get('index', 0)

    # Construct image path: data/arc_test/arc_test_images/question_XXXX.png
    image_path = os.path.join(image_base_dir, 'arc_test_images', f'question_{idx:04d}.png')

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
        # Image contains the question, just add instruction
        prompt = instruction.strip()
        return prompt, image_path if os.path.exists(image_path) else None
    else:  # mixed
        prompt = f"{q}\n\n{formatted_choices}{instruction}"
        return prompt, image_path if os.path.exists(image_path) else None

def format_prompt_gsm8k(sample: dict, mode: str, data_dir: str) -> tuple:
    """Format GSM8K prompt - returns (text_prompt, image_path or None)"""
    q = sample.get('question', sample.get('text', ''))
    image_path = sample.get('image_path', None)

    instruction = "\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."

    if mode == 'text':
        prompt = f"{q}{instruction}"
        return prompt, None
    elif mode == 'image':
        # Image contains the question
        prompt = instruction.strip()
        full_image_path = os.path.join(data_dir, 'gsm8k_test_images', image_path) if image_path else None
        return prompt, full_image_path
    else:  # mixed
        prompt = f"{q}{instruction}"
        full_image_path = os.path.join(data_dir, 'gsm8k_test_images', image_path) if image_path else None
        return prompt, full_image_path

def extract_answer_from_tags(response: str) -> Optional[str]:
    """Extract content from <answer>...</answer> tags"""
    if not response:
        return None
    match = re.search(r'<answer>(.*?)</answer>', response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

def evaluate_mc_strict(response: str, ground_truth: str, choices: List[str] = None) -> bool:
    """MMLU/ARC strict evaluation"""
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

    # Single letter
    if len(ans_content) == 1 and ans_content.upper() in ['A', 'B', 'C', 'D', 'E']:
        return ans_content.upper() == gt_upper

    # Letter with separator
    letter_match = re.match(r'^([A-Ea-e])[.):\s]\s*(.*)$', ans_content)
    if letter_match:
        return letter_match.group(1).upper() == gt_upper

    # Choice text match
    if choices:
        gt_idx = ord(gt_upper) - ord('A')
        if 0 <= gt_idx < len(choices):
            if ans_content.lower() == choices[gt_idx].strip().lower():
                return True

    return False

def evaluate_numerical(response: str, ground_truth: str) -> bool:
    """GSM8K numerical evaluation"""
    if not response or not ground_truth:
        return False

    # Extract from answer tags first
    ans_content = extract_answer_from_tags(response)
    if ans_content:
        predicted = re.sub(r'[^\d\-.]', '', ans_content)
    else:
        # Try \boxed{} format (used by InternVL3.5 thinking mode)
        boxed_matches = re.findall(r'\\boxed\{([^}]+)\}', response)
        if boxed_matches:
            predicted = re.sub(r'[^\d\-.]', '', boxed_matches[-1])
        else:
            # Fallback: last number in response
            numbers = re.findall(r'([+-]?\d+(?:,\d{3})*(?:\.\d+)?)', response)
            predicted = numbers[-1].replace(',', '') if numbers else None

    if not predicted:
        return False

    gt_norm = str(ground_truth).replace(',', '').strip()

    try:
        pred_num = float(predicted)
        gt_num = float(gt_norm)
        return pred_num == gt_num or abs(pred_num - gt_num) < 0.001
    except (ValueError, TypeError):
        return predicted == gt_norm

def get_checkpoint_path(model: str, benchmark: str, mode: str) -> str:
    """Get checkpoint file path"""
    os.makedirs('results/v2_benchmarks/checkpoints', exist_ok=True)
    return f'results/v2_benchmarks/checkpoints/{benchmark}_{model}_{mode}_vllm.json'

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

def create_multimodal_prompt(
    text: str,
    image_path: str,
    model_key: str,
    processor=None
) -> Dict[str, Any]:
    """
    Create multimodal prompt for vLLM with model-specific placeholder tokens.

    Args:
        text: The text prompt
        image_path: Path to the image file
        model_key: Model key (qwen7b, qwen32b, internlm, pixtral)
        processor: Optional pre-loaded processor for Qwen models

    Returns:
        Dict with 'prompt' and optionally 'multi_modal_data'
    """
    if image_path and os.path.exists(image_path):
        # Format prompt with model-specific image placeholder
        formatted_prompt, img = format_multimodal_prompt_for_model(
            text, image_path, model_key, processor
        )

        if img is not None:
            return {
                "prompt": formatted_prompt,
                "multi_modal_data": {"image": img}
            }
        else:
            # Image loading failed, return text-only
            return {"prompt": text}
    else:
        return {"prompt": text}


def create_pixtral_chat_message(text: str, image_path: str) -> List[Dict]:
    """Create chat message format for Pixtral with image_url."""
    if image_path and os.path.exists(image_path):
        # Convert to absolute path with file:// prefix
        abs_path = os.path.abspath(image_path)
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": f"file://{abs_path}"}}
                ]
            }
        ]
    else:
        return [{"role": "user", "content": text}]

def main():
    args = parse_args()

    # Auto-detect data directory
    if args.data_dir is None:
        if args.benchmark == 'arc':
            args.data_dir = 'data/arc_test'
        else:
            args.data_dir = f'data/{args.benchmark}_text'

    # Load dataset
    print(f'Loading {args.benchmark} dataset from {args.data_dir}...')
    samples = load_dataset(args.benchmark, args.data_dir)
    print(f'Loaded {len(samples)} samples')

    # Checkpoint handling
    checkpoint_path = get_checkpoint_path(args.model, args.benchmark, args.mode)
    results, processed_indices, correct, total = [], set(), 0, 0

    if args.resume:
        results, processed_indices, correct, total = load_checkpoint(checkpoint_path)
        if processed_indices:
            print(f'Resuming: {len(processed_indices)} samples processed, {correct}/{total} correct')

    # Initialize vLLM
    model_name = MODEL_CONFIGS[args.model]
    print(f'Loading {args.model} ({model_name}) with vLLM...')

    # Configure for multimodal if needed
    llm_kwargs = {
        'model': model_name,
        'max_model_len': args.max_model_len,
        'dtype': 'bfloat16',
        'gpu_memory_utilization': args.gpu_memory,
        'trust_remote_code': True,
    }

    # Enable image input for image/mixed modes
    if args.mode in ['image', 'mixed']:
        llm_kwargs['limit_mm_per_prompt'] = {"image": 1}

        # Pixtral requires mistral tokenizer mode and local media path for file:// URLs
        if args.model == 'pixtral':
            llm_kwargs['tokenizer_mode'] = 'mistral'
            llm_kwargs['allowed_local_media_path'] = os.path.abspath('data')

    llm = LLM(**llm_kwargs)

    # Set up sampling params with model-specific stop tokens
    stop_tokens = []
    if args.model in ['internlm', 'internvl35']:
        # InternVL uses these stop tokens
        stop_tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

    # InternVL3.5 thinking mode: temperature=0.6, large max_tokens for thinking
    if args.model == 'internvl35':
        sampling_params = SamplingParams(
            temperature=0.6,
            max_tokens=16384,
            stop=stop_tokens,
        )
    else:
        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            stop=stop_tokens if stop_tokens else None,
        )

    # Load processor for models using chat templates (Qwen3, GLM)
    # These models need processor even for text-only mode
    processor = None
    internvl35_tokenizer = None
    if args.model == 'internvl35':
        # InternVL3.5 uses tokenizer for ChatML formatting (not processor)
        print(f'Loading tokenizer for {args.model} ChatML + thinking mode...')
        internvl35_tokenizer = get_tokenizer_for_model(args.model)
    elif MODEL_IMAGE_PLACEHOLDERS.get(args.model) == 'chat_template':
        print(f'Loading processor for {args.model} chat template formatting...')
        processor = get_processor_for_model(args.model)

    # Prepare unprocessed samples
    unprocessed = [(i, s) for i, s in enumerate(samples) if i not in processed_indices]
    print(f'Samples to process: {len(unprocessed)}')

    if not unprocessed:
        print('All samples already processed!')
    else:
        print(f'Running {args.benchmark} {args.mode} evaluation with batch_size={args.batch_size}...')
        batches_since_checkpoint = 0

        for batch_start in tqdm(range(0, len(unprocessed), args.batch_size), desc='Evaluating'):
            batch = unprocessed[batch_start:batch_start + args.batch_size]

            # Prepare prompts based on mode
            batch_inputs = []
            use_chat_api = (args.model == 'pixtral' and args.mode in ['image', 'mixed'])

            for idx, sample in batch:
                if args.benchmark == 'mmlu':
                    mmlu_img_dir = args.image_base_dir or args.data_dir or 'data/mmlu_image'
                    text, img_path = format_prompt_mmlu(sample, args.mode, mmlu_img_dir)
                elif args.benchmark == 'arc':
                    text, img_path = format_prompt_arc(sample, args.mode, args.data_dir)
                else:
                    text, img_path = format_prompt_gsm8k(sample, args.mode, args.data_dir)

                if args.mode == 'text' or img_path is None or not os.path.exists(img_path):
                    if use_chat_api:
                        batch_inputs.append([{"role": "user", "content": text}])
                    elif args.model == 'internvl35':
                        # InternVL3.5: wrap in ChatML with R1 system prompt for thinking
                        formatted_prompt = format_internvl35_text_prompt(text, internvl35_tokenizer)
                        batch_inputs.append(formatted_prompt)
                    elif args.model in ['qwen3_8b', 'glm4v']:
                        # Qwen3-VL and GLM-4V need processor even for text-only
                        messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
                        formatted_prompt = processor.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True
                        )
                        batch_inputs.append(formatted_prompt)
                    else:
                        batch_inputs.append(text)
                else:
                    if use_chat_api:
                        # Pixtral uses llm.chat() with image_url format
                        batch_inputs.append(create_pixtral_chat_message(text, img_path))
                    else:
                        # Other models use llm.generate() with multi_modal_data
                        # For internvl35, pass tokenizer as processor for ChatML formatting
                        mm_processor = internvl35_tokenizer if args.model == 'internvl35' else processor
                        mm_prompt = create_multimodal_prompt(
                            text, img_path, args.model, mm_processor
                        )
                        batch_inputs.append(mm_prompt)

            # Generate - use chat API for Pixtral multimodal
            if use_chat_api:
                outputs = llm.chat(batch_inputs, sampling_params)
            else:
                outputs = llm.generate(batch_inputs, sampling_params)

            # Evaluate
            for (idx, sample), output in zip(batch, outputs):
                response = output.outputs[0].text

                if args.benchmark in ['mmlu', 'arc']:
                    gt = sample.get('answer_key', sample.get('answer', ''))
                    choices = sample.get('choices', [])
                    is_correct = evaluate_mc_strict(response, gt, choices)
                    predicted = extract_answer_from_tags(response)
                else:
                    gt = sample.get('answer', '')
                    is_correct = evaluate_numerical(response, gt)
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
                    'response': response
                })

            batches_since_checkpoint += 1
            if batches_since_checkpoint >= args.checkpoint_every:
                save_checkpoint(checkpoint_path, results, processed_indices, correct, total)
                batches_since_checkpoint = 0

    # Final results
    accuracy = correct / total if total > 0 else 0
    print(f'\n{"="*60}')
    print(f'RESULTS: {args.model} on {args.benchmark.upper()} {args.mode} (strict mode)')
    print(f'{"="*60}')
    print(f'Total Samples: {total}')
    print(f'Correct: {correct}')
    print(f'Accuracy: {accuracy*100:.4f}%')
    print(f'{"="*60}')

    # Save results
    os.makedirs('results/v2_benchmarks', exist_ok=True)
    output_file = f'results/v2_benchmarks/{args.benchmark}_{args.model}_{args.mode}_vllm.json'
    with open(output_file, 'w') as f:
        json.dump({
            'model': args.model,
            'model_name': model_name,
            'benchmark': args.benchmark,
            'mode': args.mode,
            'eval_mode': 'strict',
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
