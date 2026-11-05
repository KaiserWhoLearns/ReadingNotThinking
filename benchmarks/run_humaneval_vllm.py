#!/usr/bin/env python3
"""
HumanEval evaluation using vLLM with code execution
Supports: text/image/mixed modes
"""
import argparse
import json
import os
import re
import tempfile
import subprocess
from tqdm import tqdm
from vllm import LLM, SamplingParams
from typing import List, Optional, Dict, Any, Tuple
from PIL import Image

# InternVL3.5 thinking mode system prompt
R1_SYSTEM_PROMPT = """You are an AI assistant that rigorously follows this response protocol:

1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.

2. After the thinking section, provide a clear, concise, and direct answer to the user's question. Separate the answer from the think section with a newline.

Ensure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section."""

MODEL_CONFIGS = {
    'qwen7b': 'Qwen/Qwen2.5-VL-7B-Instruct',
    'qwen32b': 'Qwen/Qwen2.5-VL-32B-Instruct',
    'qwen3_8b': 'Qwen/Qwen3-VL-8B-Instruct',
    'internlm': 'OpenGVLab/InternVL3-8B',
    'internvl35': 'OpenGVLab/InternVL3_5-8B-Instruct',
    'pixtral': 'mistralai/Pixtral-12B-2409',
}

# Model-specific image placeholder formats
MODEL_IMAGE_PLACEHOLDERS = {
    'qwen7b': 'chat_template',      # Uses processor.apply_chat_template
    'qwen32b': 'chat_template',
    'qwen3_8b': 'chat_template',
    'internlm': '<image>',          # InternVL uses <image> placeholder
    'internvl35': 'chat_template',  # InternVL3.5 uses ChatML with R1 system prompt for thinking mode
    'pixtral': '[IMG]',             # Pixtral uses [IMG] placeholder token
}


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
    """
    placeholder_type = MODEL_IMAGE_PLACEHOLDERS.get(model_key, '<image>')

    try:
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Warning: Could not load image {image_path}: {e}")
        return text_prompt, None

    if placeholder_type == 'chat_template':
        if processor is None:
            processor = get_processor_for_model(model_key)

        # Build structured message - format differs by model
        if model_key == 'internvl35':
            # InternVL3.5 uses ChatML with <image> token and R1 system prompt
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
        elif model_key == 'pixtral':
            # Pixtral uses {"type": "image"} placeholder (no path)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "content": text_prompt}
                    ]
                }
            ]
            formatted_prompt = processor.apply_chat_template(messages, tokenize=False)
        else:
            # Qwen uses {"type": "image", "image": path} format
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
        formatted_prompt = f"<image>\n{text_prompt}"
        return formatted_prompt, img


def create_pixtral_chat_message(text: str, image_path: str) -> List[Dict]:
    """Create chat message format for Pixtral with image_url."""
    if image_path and os.path.exists(image_path):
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


def parse_args():
    parser = argparse.ArgumentParser(description='HumanEval evaluation with vLLM')
    parser.add_argument('--model', type=str, required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument('--mode', type=str, required=True, choices=['text', 'image', 'mixed'])
    parser.add_argument('--data_dir', type=str, default='data/humaneval_text')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--max_tokens', type=int, default=10000)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--gpu_memory', type=float, default=0.9)
    parser.add_argument('--checkpoint_every', type=int, default=5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max_model_len', type=int, default=4096, help='Max model sequence length')
    parser.add_argument('--timeout', type=int, default=5, help='Execution timeout per test')
    return parser.parse_args()

def load_dataset(data_dir: str) -> List[dict]:
    """Load HumanEval dataset"""
    samples = []
    jsonl_file = f'{data_dir}/humaneval_test.jsonl'
    if os.path.exists(jsonl_file):
        with open(jsonl_file) as f:
            for line in f:
                samples.append(json.loads(line))
    return samples

def format_prompt(sample: dict, mode: str, data_dir: str) -> tuple:
    """Format HumanEval prompt"""
    prompt_code = sample.get('prompt', '')
    idx = sample.get('index', 0)
    # Construct image path from index
    image_filename = f"problem_{idx:04d}.png"
    image_path = os.path.join(data_dir, 'humaneval_test_images', image_filename)

    instruction = "\n# Complete the function above. Enclose only the complete function implementation within <answer> and </answer> tags. Do not include any additional text inside the tags.\n"

    if mode == 'text':
        full_prompt = f"{prompt_code}{instruction}"
        return full_prompt, None
    elif mode == 'image':
        # Image contains the prompt
        full_prompt = instruction.strip()
        return full_prompt, image_path if os.path.exists(image_path) else None
    else:  # mixed
        full_prompt = f"{prompt_code}{instruction}"
        return full_prompt, image_path if os.path.exists(image_path) else None

def extract_code_from_response(response: str, prompt: str) -> tuple:
    """
    Extract code from model response.

    Returns:
        Tuple of (code, is_full_function) where is_full_function indicates
        if the code contains a complete function definition (shouldn't be
        concatenated with prompt).
    """
    code = None

    # Try answer tags first
    match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL | re.IGNORECASE)
    if match:
        code = match.group(1).strip()
        # Remove markdown code blocks if present
        code = re.sub(r'^```python\s*', '', code)
        code = re.sub(r'^```\s*', '', code)
        code = re.sub(r'\s*```$', '', code)

    # Try to extract code block
    if code is None:
        code_match = re.search(r'```python\s*(.*?)```', response, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()

    if code is None:
        code_match = re.search(r'```\s*(.*?)```', response, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()

    # Return raw response (might be just code)
    if code is None:
        code = response.strip()

    # Check if code contains a full function definition
    # If so, it should replace the prompt, not be appended
    is_full_function = bool(re.search(r'^\s*def\s+\w+\s*\(', code, re.MULTILINE))

    # If code is just body (no def), ensure proper indentation
    if not is_full_function and code:
        # Add 4-space indentation to each line if not already indented
        lines = code.split('\n')
        if lines and not lines[0].startswith('    ') and not lines[0].startswith('\t'):
            code = '\n'.join('    ' + line if line.strip() else line for line in lines)

    return code, is_full_function

def execute_code(full_code: str, test_code: str, entry_point: str, timeout: int = 5) -> bool:
    """Execute code and check if tests pass"""
    # Combine function code with tests
    exec_code = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})"

    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(exec_code)
        temp_file = f.name

    try:
        result = subprocess.run(
            ['python3', temp_file],
            capture_output=True,
            timeout=timeout,
            text=True
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)

def get_checkpoint_path(model: str, mode: str) -> str:
    os.makedirs('results/v2_benchmarks/checkpoints', exist_ok=True)
    return f'results/v2_benchmarks/checkpoints/humaneval_{model}_{mode}_vllm.json'

def save_checkpoint(checkpoint_path: str, results: List[dict], processed_indices: set, correct: int, total: int):
    with open(checkpoint_path, 'w') as f:
        json.dump({
            'results': results,
            'processed_indices': list(processed_indices),
            'correct': correct,
            'total': total
        }, f)
    print(f'Checkpoint saved: {len(processed_indices)} samples processed')

def load_checkpoint(checkpoint_path: str) -> tuple:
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

def main():
    args = parse_args()

    print(f'Loading HumanEval dataset from {args.data_dir}...')
    samples = load_dataset(args.data_dir)
    print(f'Loaded {len(samples)} samples')

    checkpoint_path = get_checkpoint_path(args.model, args.mode)
    results, processed_indices, correct, total = [], set(), 0, 0

    if args.resume:
        results, processed_indices, correct, total = load_checkpoint(checkpoint_path)
        if processed_indices:
            print(f'Resuming: {len(processed_indices)} samples processed, {correct}/{total} correct')

    model_name = MODEL_CONFIGS[args.model]
    print(f'Loading {args.model} ({model_name}) with vLLM...')

    llm_kwargs = {
        'model': model_name,
        'max_model_len': args.max_model_len,
        'dtype': 'bfloat16',
        'gpu_memory_utilization': args.gpu_memory,
        'trust_remote_code': True,
    }

    if args.mode in ['image', 'mixed']:
        llm_kwargs['limit_mm_per_prompt'] = {"image": 1}

        # Pixtral requires mistral tokenizer mode and local media path for file:// URLs
        if args.model == 'pixtral':
            llm_kwargs['tokenizer_mode'] = 'mistral'
            llm_kwargs['allowed_local_media_path'] = os.path.abspath('data')

    llm = LLM(**llm_kwargs)

    # InternVL3.5 thinking mode: temperature=0.6, large max_tokens for thinking
    if args.model == 'internvl35':
        sampling_params = SamplingParams(
            temperature=0.6,
            max_tokens=16384,
            stop=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        )
    else:
        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )

    # Load processor/tokenizer for models using chat templates
    processor = None
    internvl35_tokenizer = None
    if args.model == 'internvl35':
        print(f'Loading tokenizer for {args.model} ChatML + thinking mode...')
        from transformers import AutoTokenizer
        internvl35_tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIGS[args.model], trust_remote_code=True)
    elif args.mode in ['image', 'mixed'] and MODEL_IMAGE_PLACEHOLDERS.get(args.model) == 'chat_template':
        print(f'Loading processor for {args.model} chat template formatting...')
        processor = get_processor_for_model(args.model)

    unprocessed = [(i, s) for i, s in enumerate(samples) if i not in processed_indices]
    print(f'Samples to process: {len(unprocessed)}')

    if not unprocessed:
        print('All samples already processed!')
    else:
        print(f'Running HumanEval {args.mode} evaluation...')
        batches_since_checkpoint = 0

        for batch_start in tqdm(range(0, len(unprocessed), args.batch_size), desc='Evaluating'):
            batch = unprocessed[batch_start:batch_start + args.batch_size]

            batch_inputs = []
            use_chat_api = (args.model == 'pixtral' and args.mode in ['image', 'mixed'])

            for idx, sample in batch:
                text, img_path = format_prompt(sample, args.mode, args.data_dir)
                if args.mode == 'text' or img_path is None or not os.path.exists(img_path):
                    if use_chat_api:
                        batch_inputs.append([{"role": "user", "content": text}])
                    elif args.model == 'internvl35':
                        # InternVL3.5: wrap in ChatML with R1 system prompt
                        messages = [
                            {"role": "system", "content": R1_SYSTEM_PROMPT},
                            {"role": "user", "content": text}
                        ]
                        formatted = internvl35_tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )
                        batch_inputs.append(formatted)
                    else:
                        batch_inputs.append(text)
                else:
                    if use_chat_api:
                        # Pixtral uses llm.chat() with image_url format
                        batch_inputs.append(create_pixtral_chat_message(text, img_path))
                    else:
                        # Other models use llm.generate() with multi_modal_data
                        mm_processor = internvl35_tokenizer if args.model == 'internvl35' else processor
                        formatted_prompt, img = format_multimodal_prompt_for_model(
                            text, img_path, args.model, mm_processor
                        )
                        if img is not None:
                            batch_inputs.append({
                                "prompt": formatted_prompt,
                                "multi_modal_data": {"image": img}
                            })
                        else:
                            batch_inputs.append(text)

            # Generate - use chat API for Pixtral multimodal
            if use_chat_api:
                outputs = llm.chat(batch_inputs, sampling_params)
            else:
                outputs = llm.generate(batch_inputs, sampling_params)

            for (idx, sample), output in zip(batch, outputs):
                response = output.outputs[0].text
                prompt_code = sample.get('prompt', '')
                test_code = sample.get('test', '')
                entry_point = sample.get('entry_point', '')

                # Extract completion and build full code
                completion, is_full_function = extract_code_from_response(response, prompt_code)

                if is_full_function:
                    # Completion contains full function, extract imports from prompt
                    # and use the completion as the main code
                    import_lines = [l for l in prompt_code.split('\n') if l.startswith('from ') or l.startswith('import ')]
                    full_code = '\n'.join(import_lines) + '\n\n' + completion
                else:
                    # Completion is just the function body, append to prompt
                    full_code = prompt_code + completion

                # Execute and check
                is_correct = execute_code(full_code, test_code, entry_point, args.timeout)

                if is_correct:
                    correct += 1
                total += 1
                processed_indices.add(idx)

                results.append({
                    'idx': idx,
                    'task_id': sample.get('task_id', ''),
                    'correct': is_correct,
                    'completion': completion,
                    'response': response
                })

            batches_since_checkpoint += 1
            if batches_since_checkpoint >= args.checkpoint_every:
                save_checkpoint(checkpoint_path, results, processed_indices, correct, total)
                batches_since_checkpoint = 0

    accuracy = correct / total if total > 0 else 0
    print(f'\n{"="*60}')
    print(f'RESULTS: {args.model} on HumanEval {args.mode}')
    print(f'{"="*60}')
    print(f'Total Samples: {total}')
    print(f'Correct (pass@1): {correct}')
    print(f'Accuracy: {accuracy*100:.4f}%')
    print(f'{"="*60}')

    os.makedirs('results/v2_benchmarks', exist_ok=True)
    output_file = f'results/v2_benchmarks/humaneval_{args.model}_{args.mode}_vllm.json'
    with open(output_file, 'w') as f:
        json.dump({
            'model': args.model,
            'model_name': model_name,
            'benchmark': 'humaneval',
            'mode': args.mode,
            'temperature': args.temperature,
            'max_tokens': args.max_tokens,
            'total_samples': total,
            'correct': correct,
            'accuracy': accuracy,
            'results': results
        }, f, indent=2)
    print(f'Results saved to {output_file}')

    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

if __name__ == '__main__':
    main()
