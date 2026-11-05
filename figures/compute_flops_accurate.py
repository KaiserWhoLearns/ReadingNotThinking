#!/usr/bin/env python3
"""
Accurate FLOPs computation using actual tokenizers and model configs.
Run on cluster with transformers installed.
"""

import json
import os
import glob
from collections import defaultdict
from transformers import AutoTokenizer, AutoConfig
import numpy as np

# Model HuggingFace IDs for loading tokenizers and configs
MODEL_HF_IDS = {
    "qwen7b": "Qwen/Qwen2-VL-7B-Instruct",
    "qwen32b": "Qwen/Qwen2-VL-72B-Instruct",
    "qwen3vl": "Qwen/Qwen3-VL-8B-Instruct",
    "pixtral": "mistralai/Pixtral-12B-2409",
    "internlm": "internlm/internlm-xcomposer2-vl-7b",
    "gemma": "google/paligemma-3b-mix-448",
    "gpt52": None,  # No HF model, use estimates
}

# Fallback configs if HF loading fails
FALLBACK_CONFIGS = {
    "qwen7b": {"L": 28, "d": 3584, "vit_L": 32, "vit_d": 1280, "V": 256},
    "qwen32b": {"L": 80, "d": 8192, "vit_L": 32, "vit_d": 1280, "V": 256},
    "qwen3vl": {"L": 28, "d": 3584, "vit_L": 32, "vit_d": 1280, "V": 256},
    "pixtral": {"L": 40, "d": 5120, "vit_L": 24, "vit_d": 1024, "V": 1024},
    "internlm": {"L": 32, "d": 4096, "vit_L": 24, "vit_d": 1024, "V": 256},
    "gemma": {"L": 26, "d": 2048, "vit_L": 27, "vit_d": 1152, "V": 256},
    "gpt52": {"L": 96, "d": 12288, "vit_L": 48, "vit_d": 1664, "V": 512},
}

# Visual tokens per image (from model docs)
VISUAL_TOKENS = {
    "qwen7b": 256,
    "qwen32b": 256,
    "qwen3vl": 256,
    "pixtral": 1024,
    "internlm": 256,
    "gemma": 256,
    "gpt52": 512,
}

IMAGE_MODE_PROMPT = "Follow the instruction in the image. Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."


def load_tokenizer(model_name):
    """Load tokenizer for model"""
    hf_id = MODEL_HF_IDS.get(model_name)
    if not hf_id:
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        print(f"  Loaded tokenizer for {model_name}: {hf_id}")
        return tokenizer
    except Exception as e:
        print(f"  Warning: Could not load tokenizer for {model_name}: {e}")
        return None


def load_model_config(model_name):
    """Load model config to get architecture parameters"""
    hf_id = MODEL_HF_IDS.get(model_name)
    if not hf_id:
        return FALLBACK_CONFIGS.get(model_name, {})

    try:
        config = AutoConfig.from_pretrained(hf_id, trust_remote_code=True)

        # Extract parameters (different models use different attribute names)
        L = getattr(config, 'num_hidden_layers', None) or getattr(config, 'n_layer', None)
        d = getattr(config, 'hidden_size', None) or getattr(config, 'd_model', None)

        if L and d:
            result = {
                "L": L,
                "d": d,
                "vit_L": FALLBACK_CONFIGS[model_name]["vit_L"],  # ViT params often not in text config
                "vit_d": FALLBACK_CONFIGS[model_name]["vit_d"],
                "V": VISUAL_TOKENS[model_name],
            }
            print(f"  Config for {model_name}: L={L}, d={d}")
            return result
    except Exception as e:
        print(f"  Warning: Could not load config for {model_name}: {e}")

    return FALLBACK_CONFIGS.get(model_name, {})


def count_tokens(text, tokenizer):
    """Count tokens using tokenizer or fallback"""
    if not text:
        return 0
    if tokenizer:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    # Fallback: ~4 chars per token
    return max(1, len(text) // 4)


def flops_prefill(N, L, d):
    """Prefill FLOPs: L · (24Nd² + 4N²d)"""
    return L * (24 * N * d**2 + 4 * N**2 * d)


def flops_decode(N_context, O, L, d):
    """Decode FLOPs with KV-cache"""
    total = 0
    for t in range(1, O + 1):
        context_len = N_context + t - 1
        total += L * (24 * d**2 + 4 * context_len * d)
    return total


def flops_vision(num_patches, vit_L, vit_d):
    """Vision encoder FLOPs"""
    return flops_prefill(num_patches, vit_L, vit_d)


def load_text_data(dataset, data_base_dir):
    """Load original text questions"""
    data_by_idx = {}

    paths = [
        f"{data_base_dir}/{dataset}_test/{dataset}_test.jsonl",
        f"{data_base_dir}/arc_test/arc_test.jsonl" if dataset == "arc" else None,
        f"{data_base_dir}/gsm8k_test/gsm8k_test.jsonl" if dataset == "gsm8k" else None,
        f"{data_base_dir}/humaneval_test/humaneval_test.jsonl" if dataset == "humaneval" else None,
    ]

    for path in paths:
        if path and os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        item = json.loads(line)
                        idx = item.get("index", len(data_by_idx))
                        data_by_idx[idx] = item
                    except (json.JSONDecodeError, KeyError):
                        pass
            if data_by_idx:
                break

    # MMLU handling
    if dataset == "mmlu" and not data_by_idx:
        mmlu_dir = f"{data_base_dir}/mmlu_image"
        if os.path.exists(mmlu_dir):
            for subject_dir in glob.glob(os.path.join(mmlu_dir, "*_test")):
                jsonl_file = os.path.join(subject_dir, os.path.basename(subject_dir) + ".jsonl")
                if os.path.exists(jsonl_file):
                    with open(jsonl_file) as f:
                        for line in f:
                            try:
                                item = json.loads(line)
                                idx = item.get("index", len(data_by_idx))
                                data_by_idx[idx] = item
                            except (json.JSONDecodeError, KeyError):
                                pass

    return data_by_idx


def format_text_input(item):
    """Format text input for text-only mode"""
    question = item.get("question", item.get("prompt", ""))
    choices = item.get("choices", [])

    if choices:
        choice_text = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
        text = f"{question}\n{choice_text}"
    else:
        text = question

    text += "\nEnclose only the final answer within <answer> and </answer>."
    return text


def load_predictions(dataset, model, results_dir):
    """Load prediction results"""
    paths = [
        f"{results_dir}/{dataset}_{model}_mixed_evaluated.json",
        f"{results_dir}/{model}-vllm-mixed-{dataset}.json",
    ]

    for path in paths:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--results_dir", default="./output")
    parser.add_argument("--output_file", default="flops_accurate.json")
    args = parser.parse_args()

    print("=" * 90)
    print("Accurate FLOPs Computation with Real Tokenizers")
    print("=" * 90)

    datasets = ["arc", "gsm8k", "humaneval", "mathvista", "mmlu"]
    models = ["qwen7b", "qwen32b", "qwen3vl", "pixtral", "internlm", "gemma", "gpt52"]

    # Load tokenizers and configs
    print("\nLoading tokenizers and model configs...")
    tokenizers = {}
    configs = {}

    for model in models:
        print(f"\n{model}:")
        tokenizers[model] = load_tokenizer(model)
        configs[model] = load_model_config(model)

    # Use qwen7b tokenizer as fallback
    fallback_tokenizer = tokenizers.get("qwen7b") or tokenizers.get("qwen3vl")

    # Prompt tokens
    prompt_tokens = count_tokens(IMAGE_MODE_PROMPT, fallback_tokenizer)
    print(f"\nImage mode prompt tokens: {prompt_tokens}")

    # Results storage
    results = defaultdict(lambda: defaultdict(dict))

    for dataset in datasets:
        print(f"\n{'='*70}")
        print(f"Processing {dataset.upper()}")
        print("=" * 70)

        # Load text data
        text_data = load_text_data(dataset, args.data_dir)
        print(f"Loaded {len(text_data)} text samples")

        for model in models:
            predictions = load_predictions(dataset, model, args.results_dir)
            if not predictions:
                continue

            preds = predictions.get("predictions", [])
            if not preds:
                continue

            cfg = configs[model]
            L, d = cfg["L"], cfg["d"]
            vit_L, vit_d = cfg["vit_L"], cfg["vit_d"]
            V = cfg["V"]

            tokenizer = tokenizers[model] or fallback_tokenizer

            text_flops_list = []
            image_flops_list = []
            mixed_flops_list = []
            text_tokens_list = []
            output_tokens_list = []

            for pred in preds:
                idx = pred.get("sample_idx", 0)
                raw_response = pred.get("raw_response", "")

                # Count output tokens
                O = count_tokens(raw_response, tokenizer)
                output_tokens_list.append(O)

                # Get text tokens
                text_item = text_data.get(idx, {})
                if text_item:
                    text_input = format_text_input(text_item)
                    T = count_tokens(text_input, tokenizer)
                else:
                    question = pred.get("question", "")
                    T = count_tokens(question, tokenizer) + 50

                text_tokens_list.append(T)

                # TEXT-ONLY
                flops_text = flops_prefill(T, L, d) + flops_decode(T, O, L, d)
                text_flops_list.append(flops_text)

                # IMAGE-ONLY
                N_image = prompt_tokens + V
                flops_vis = flops_vision(V, vit_L, vit_d)
                flops_image = flops_vis + flops_prefill(N_image, L, d) + flops_decode(N_image, O, L, d)
                image_flops_list.append(flops_image)

                # MIXED
                N_mixed = T + V
                flops_mixed = flops_vis + flops_prefill(N_mixed, L, d) + flops_decode(N_mixed, O, L, d)
                mixed_flops_list.append(flops_mixed)

            n = len(preds)
            results[dataset][model] = {
                "n_samples": n,
                "avg_text_tokens": float(np.mean(text_tokens_list)),
                "avg_visual_tokens": V,
                "avg_output_tokens": float(np.mean(output_tokens_list)),
                "avg_text_flops": float(np.mean(text_flops_list)),
                "avg_image_flops": float(np.mean(image_flops_list)),
                "avg_mixed_flops": float(np.mean(mixed_flops_list)),
                "total_text_flops": float(sum(text_flops_list)),
                "total_image_flops": float(sum(image_flops_list)),
                "total_mixed_flops": float(sum(mixed_flops_list)),
                "image_text_ratio": float(np.mean(image_flops_list) / np.mean(text_flops_list)),
            }

            r = results[dataset][model]
            print(f"\n{model}: T={r['avg_text_tokens']:.0f}, V={V}, O={r['avg_output_tokens']:.0f}")
            print(f"  Text: {r['avg_text_flops']/1e12:.4f} TFLOPs, Image: {r['avg_image_flops']/1e12:.4f} TFLOPs, Ratio: {r['image_text_ratio']:.2f}x")

    # Save results
    output_path = os.path.join(args.results_dir, args.output_file)
    with open(output_path, 'w') as f:
        json.dump(dict(results), f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Print summary
    print("\n" + "=" * 90)
    print("SUMMARY: Average FLOPs per Instance (TFLOPs)")
    print("=" * 90)
    print(f"\n{'Dataset':<12} {'Model':<10} {'T':<6} {'V':<6} {'O':<6} {'Text':<10} {'Image':<10} {'Mixed':<10} {'Ratio':<8}")
    print("-" * 90)

    for dataset in datasets:
        for model in models:
            if model in results[dataset]:
                r = results[dataset][model]
                print(f"{dataset:<12} {model:<10} {r['avg_text_tokens']:<6.0f} {r['avg_visual_tokens']:<6} {r['avg_output_tokens']:<6.0f} {r['avg_text_flops']/1e12:<10.4f} {r['avg_image_flops']/1e12:<10.4f} {r['avg_mixed_flops']/1e12:<10.4f} {r['image_text_ratio']:<8.2f}")


if __name__ == "__main__":
    main()
