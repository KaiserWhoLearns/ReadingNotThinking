#!/usr/bin/env python3
"""
Run Qwen3-VL-8B GSM8K evaluation on multiple compression configs.
Uses the OpenAI-compatible API with a vLLM server.

Start the server first:
    python3 -m vllm.entrypoints.openai.api_server \
        --model Qwen/Qwen3-VL-8B-Instruct \
        --max-model-len 16384 \
        --limit-mm-per-prompt image=1 \
        --port 8000

Then run this script:
    python3 run_compression_gsm8k.py
"""
import argparse
import base64
import json
import os
import re
import time
from tqdm import tqdm

try:
    from openai import OpenAI
except ImportError:
    print("pip install openai")
    exit(1)

MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
PROMPT = "Follow the instruction in the image. Enclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags."

CONFIGS = {
    "1280x720": "./data/gsm8k_test_images_no_instruction",
    "448x448":  "./data/gsm8k_compressed/448x448",
    "336x336":  "./data/gsm8k_compressed/336x336",
    "252x252":  "./data/gsm8k_compressed/252x252",
    "196x196":  "./data/gsm8k_compressed/196x196",
}

VISUAL_TOKENS = {
    "1280x720": 1176,
    "448x448": 256,
    "336x336": 144,
    "252x252": 81,
    "196x196": 49,
}


def extract_answer(response):
    if not response:
        return None
    m = re.search(r"<answer>(.*?)</answer>", response, re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else None


def evaluate_answer(response, ground_truth):
    ans = extract_answer(response)
    if ans is None:
        return False
    gt = str(ground_truth).strip()
    if ans.strip().lower() == gt.lower():
        return True
    try:
        a = float(ans.replace(",", "").replace("$", ""))
        g = float(gt.replace(",", "").replace("$", ""))
        if abs(a - g) < 0.01:
            return True
        if g != 0 and abs((a - g) / g) < 0.01:
            return True
    except ValueError:
        pass
    return False


def image_to_base64(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def run_config(client, config_name, data_dir, output_dir):
    """Run evaluation for one compression config."""
    metadata_path = os.path.join(data_dir, "metadata.json")
    with open(metadata_path) as f:
        samples = json.load(f)

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"Config: {config_name} (V={VISUAL_TOKENS.get(config_name, '?')} tokens)")
    print(f"Data dir: {data_dir}")
    print(f"Samples: {len(samples)}")
    print(sep)

    results = []
    correct = 0
    total = 0

    for sample in tqdm(samples, desc=config_name):
        idx = sample.get("index", 0)
        img_path = os.path.join(data_dir, f"question_{idx:04d}.png")
        if not os.path.exists(img_path):
            results.append({
                "index": idx, "ground_truth": str(sample.get("answer", "")),
                "prediction": None, "raw_response": "", "is_correct": False,
            })
            total += 1
            continue

        b64 = image_to_base64(img_path)
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": PROMPT},
        ]}]

        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=1024,
                temperature=0,
            )
            response = resp.choices[0].message.content
        except Exception as e:
            print(f"Error on sample {idx}: {e}")
            response = ""

        gt = str(sample.get("answer", ""))
        is_correct = evaluate_answer(response, gt)
        if is_correct:
            correct += 1
        total += 1

        results.append({
            "index": idx,
            "ground_truth": gt,
            "prediction": extract_answer(response),
            "raw_response": response[:500],
            "is_correct": is_correct,
        })

    accuracy = correct / total if total > 0 else 0
    print(f"\nResult: {correct}/{total} = {accuracy*100:.2f}%")

    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, f"gsm8k_qwen3vl_{config_name}.json")
    with open(out_file, "w") as f:
        json.dump({
            "config": config_name,
            "visual_tokens": VISUAL_TOKENS.get(config_name),
            "total_samples": total,
            "correct_predictions": correct,
            "accuracy": accuracy,
            "predictions": results,
        }, f, indent=2)
    print(f"Saved: {out_file}")
    return config_name, accuracy, correct, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="*", default=None,
                       help="Specific configs to run (default: all)")
    parser.add_argument("--output_dir", default="./output/compression")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    configs_to_run = {k: v for k, v in CONFIGS.items()
                      if args.configs is None or k in args.configs}

    client = OpenAI(api_key="EMPTY", base_url=f"http://localhost:{args.port}/v1", timeout=3600)

    # Wait for server to be ready
    print("Waiting for vLLM server...")
    for _ in range(60):
        try:
            client.models.list()
            print("Server ready!")
            break
        except Exception:
            time.sleep(5)
    else:
        print("Server not ready after 5 min, proceeding anyway...")

    summary = []
    for config_name, data_dir in configs_to_run.items():
        name, acc, c, t = run_config(client, config_name, data_dir, args.output_dir)
        summary.append({"config": name, "V": VISUAL_TOKENS.get(name),
                        "accuracy": acc, "correct": c, "total": t})

    sep = "=" * 70
    print(f"\n{sep}")
    print("COMPRESSION EXPERIMENT SUMMARY - GSM8K - Qwen3-VL-8B")
    print(sep)
    header = f"{'Config':<12} {'V tokens':>10} {'Correct':>10} {'Total':>8} {'Accuracy':>10}"
    print(header)
    print("-" * 70)
    for r in summary:
        line = f"{r['config']:<12} {r['V']:>10} {r['correct']:>10} {r['total']:>8} {r['accuracy']*100:>9.2f}%"
        print(line)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "gsm8k_compression_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
