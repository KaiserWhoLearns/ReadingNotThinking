#!/usr/bin/env python3
"""GSM8K image-only runner: the model receives the rendered image and no text prompt.

Sampling and per-model settings match benchmarks/run_benchmark_vllm.py. It differs from that
runner's `--mode image` in two ways: it drops the text instruction, and it uses the
chat API for every model, because a raw `<image>\n` prompt with no text is not a
meaningful input for InternVL3.
"""
import argparse
import json
import os
import sys

from PIL import Image
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'benchmarks'))
from run_benchmark_vllm import (MODEL_CONFIGS, R1_SYSTEM_PROMPT, evaluate_numerical,
                                extract_answer_from_tags)


def parse_args():
    parser = argparse.ArgumentParser(description='GSM8K image-only evaluation with vLLM')
    parser.add_argument('--model', type=str, required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--max_tokens', type=int, default=10000)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--gpu_memory', type=float, default=0.9)
    parser.add_argument('--max_model_len', type=int, default=4096)
    return parser.parse_args()


def build_messages(args, sample):
    image_path = os.path.realpath(os.path.join(args.data_dir, 'gsm8k_test_images', sample['image_path']))
    if args.model == 'pixtral':
        part = {"type": "image_url", "image_url": {"url": f"file://{image_path}"}}
    else:
        part = {"type": "image_pil", "image_pil": Image.open(image_path).convert('RGB')}
    messages = [{"role": "user", "content": [part]}]
    if args.model == 'internvl35':
        messages.insert(0, {"role": "system", "content": R1_SYSTEM_PROMPT})
    return messages


def main():
    args = parse_args()
    with open(os.path.join(args.data_dir, 'gsm8k_test.jsonl')) as f:
        samples = [json.loads(line) for line in f if line.strip()]

    os.makedirs(args.output_dir, exist_ok=True)
    progress_path = os.path.join(args.output_dir, f'{args.model}_progress.jsonl')
    results = []
    if os.path.exists(progress_path):
        with open(progress_path) as f:
            results = [json.loads(line) for line in f if line.strip()]
    done = {r['idx'] for r in results}
    print(f'Loaded {len(samples)} samples, {len(done)} already done', flush=True)

    llm_kwargs = {
        'model': MODEL_CONFIGS[args.model],
        'max_model_len': args.max_model_len,
        'dtype': 'bfloat16',
        'gpu_memory_utilization': args.gpu_memory,
        'trust_remote_code': True,
        'limit_mm_per_prompt': {"image": 1},
        'max_num_seqs': args.batch_size,
    }
    if args.model == 'pixtral':
        llm_kwargs['tokenizer_mode'] = 'mistral'
        llm_kwargs['allowed_local_media_path'] = os.path.realpath(args.data_dir)
    llm = LLM(**llm_kwargs)

    stop = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] if args.model in ['internlm', 'internvl35'] else None
    if args.model == 'internvl35':
        sampling_params = SamplingParams(temperature=0.6, max_tokens=16384, stop=stop)
    else:
        sampling_params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens, stop=stop)

    todo = [(i, s) for i, s in enumerate(samples) if i not in done]
    for start in range(0, len(todo), args.batch_size):
        batch = todo[start:start + args.batch_size]
        outputs = llm.chat([build_messages(args, s) for _, s in batch], sampling_params, use_tqdm=False)
        with open(progress_path, 'a') as f:
            for (idx, sample), output in zip(batch, outputs):
                response = output.outputs[0].text
                gt = sample.get('answer', '')
                record = {'idx': idx, 'correct': evaluate_numerical(response, gt),
                          'predicted': extract_answer_from_tags(response), 'ground_truth': gt,
                          'response': response, 'finish_reason': output.outputs[0].finish_reason}
                results.append(record)
                f.write(json.dumps(record) + '\n')
            f.flush()
            os.fsync(f.fileno())
        print(f'{len(results)}/{len(samples)}', flush=True)

    results.sort(key=lambda r: r['idx'])
    correct = sum(bool(r['correct']) for r in results)
    with open(os.path.join(args.output_dir, f'gsm8k_{args.model}_image_only.json'), 'w') as f:
        json.dump({'model': args.model, 'model_name': MODEL_CONFIGS[args.model], 'benchmark': 'gsm8k',
                   'mode': 'image_only', 'eval_mode': 'strict', 'temperature': sampling_params.temperature,
                   'max_tokens': sampling_params.max_tokens, 'total_samples': len(results), 'correct': correct,
                   'accuracy': correct / max(len(results), 1), 'results': results}, f, indent=2)
    print(f'accuracy {correct}/{len(results)}', flush=True)


if __name__ == '__main__':
    main()
