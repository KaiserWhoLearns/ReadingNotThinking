#!/usr/bin/env python3
"""
Run Qwen3-VL-8B HumanEval evaluation on multiple compression configs + text baseline.
Uses the OpenAI-compatible API with a vLLM server.
Evaluates by executing generated code against test cases (pass@1).

Start the server first:
    python3 -m vllm.entrypoints.openai.api_server \
        --model Qwen/Qwen3-VL-8B-Instruct \
        --max-model-len 16384 \
        --limit-mm-per-prompt '{"image": 1}' \
        --port 8000

Then run:
    python3 run_compression_humaneval.py
    python3 run_compression_humaneval.py --configs 336x336 --run_text
"""
import argparse
import base64
import json
import os
import re
import subprocess
import tempfile
import time
from tqdm import tqdm

try:
    from openai import OpenAI
except ImportError:
    print("pip install openai")
    exit(1)

MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"

IMAGE_PROMPT = (
    "Complete the Python function shown in the image. "
    "Write ONLY the complete function implementation. "
    "Enclose your code within <answer> and </answer> tags."
)

TEXT_PROMPT = (
    "Complete the following Python function. "
    "Write ONLY the complete function implementation. "
    "Enclose your code within <answer> and </answer> tags.\n\n{prompt}"
)

IMAGE_DIR = "./data/no_instruction_other_data/humaneval_test/humaneval_test_images_no_instruction"

CONFIGS = {
    "1600x1200": IMAGE_DIR,
    "448x448":   "./data/humaneval_compressed/448x448",
    "336x336":   "./data/humaneval_compressed/336x336",
    "252x252":   "./data/humaneval_compressed/252x252",
    "196x196":   "./data/humaneval_compressed/196x196",
}

VISUAL_TOKENS = {
    "1600x1200": 2448,  # (1600*1200)/784 ≈ 2448
    "448x448":   256,
    "336x336":   144,
    "252x252":   81,
    "196x196":   49,
}


# ── Code extraction and evaluation (from evaluate_humaneval.py) ──────────

def extract_code_from_response(response: str) -> str:
    """Extract code from model response."""
    if not response:
        return ""

    # 1. <answer> tags
    m = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
    if m:
        code = m.group(1).strip()
        code = re.sub(r'^```python\s*\n?', '', code)
        code = re.sub(r'\n?```\s*$', '', code)
        return code.strip()

    # 2. Code blocks
    m = re.search(r'```python\s*\n(.*?)\n```', response, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r'```\s*\n(.*?)\n```', response, re.DOTALL)
    if m:
        return m.group(1).strip()

    # 3. Function definitions
    lines = response.split('\n')
    code_lines = []
    in_function = False
    for line in lines:
        if line.strip().startswith('def '):
            in_function = True
        if in_function:
            code_lines.append(line)
            if line.strip() == '' and len(code_lines) > 2:
                break
            elif (line and not line.startswith(' ') and not line.startswith('\t')
                  and not line.startswith('def') and len(code_lines) > 1):
                code_lines = code_lines[:-1]
                break
    if code_lines:
        return '\n'.join(code_lines).strip()

    return response.strip()


def check_correctness(code: str, test_code: str, entry_point: str, timeout: int = 10):
    """Execute generated code against test cases."""
    if not code or not code.strip():
        return {'passed': False, 'result': 'empty', 'error': 'Empty code'}

    test_program = f"""{code}

{test_code}

check({entry_point})
"""
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(test_program)
            temp_file = f.name

        result = subprocess.run(
            ['python3', temp_file],
            timeout=timeout,
            capture_output=True,
            text=True
        )
        os.unlink(temp_file)

        if result.returncode == 0:
            return {'passed': True, 'result': 'success', 'error': None}
        else:
            return {'passed': False, 'result': 'failed',
                    'error': (result.stderr or result.stdout)[:500]}
    except subprocess.TimeoutExpired:
        try:
            os.unlink(temp_file)
        except Exception:
            pass
        return {'passed': False, 'result': 'timeout', 'error': f'Timeout {timeout}s'}
    except Exception as e:
        try:
            os.unlink(temp_file)
        except Exception:
            pass
        return {'passed': False, 'result': 'error', 'error': str(e)[:500]}


def image_to_base64(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ── Image-mode evaluation ────────────────────────────────────────────────

def run_image_config(client, config_name, data_dir, metadata, output_dir):
    """Run evaluation for one image compression config."""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"Config: {config_name} (V={VISUAL_TOKENS.get(config_name, '?')} tokens)")
    print(f"Data dir: {data_dir}")
    print(f"Samples: {len(metadata)}")
    print(sep)

    results = []
    passed = 0
    total = 0

    for sample in tqdm(metadata, desc=config_name):
        idx = sample.get("index", 0)
        img_path = os.path.join(data_dir, f"problem_{idx:04d}.png")
        if not os.path.exists(img_path):
            results.append({
                "sample_idx": idx, "task_id": sample.get("task_id", ""),
                "ground_truth": sample.get("canonical_solution", ""),
                "prediction": "", "raw_response": "",
                "is_correct": False, "had_image": True,
                "dataset_name": "humaneval",
                "test_result": "missing_image",
            })
            total += 1
            continue

        b64 = image_to_base64(img_path)
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": IMAGE_PROMPT},
        ]}]

        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME, messages=messages,
                max_tokens=2048, temperature=0,
            )
            raw_response = resp.choices[0].message.content
        except Exception as e:
            print(f"Error on sample {idx}: {e}")
            raw_response = ""

        # Extract code and test it
        code = extract_code_from_response(raw_response)
        test_code = sample.get("test", "")
        entry_point = sample.get("entry_point", "")
        check = check_correctness(code, test_code, entry_point)

        if check["passed"]:
            passed += 1
        total += 1

        results.append({
            "sample_idx": idx,
            "task_id": sample.get("task_id", ""),
            "ground_truth": sample.get("canonical_solution", ""),
            "prediction": code,
            "raw_response": raw_response,  # NOT truncated
            "is_correct": check["passed"],
            "had_image": True,
            "dataset_name": "humaneval",
            "test_result": check["result"],
            "test_error": check.get("error", ""),
        })

    accuracy = passed / total if total > 0 else 0
    print(f"\nResult: {passed}/{total} = {accuracy*100:.2f}%")

    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, f"humaneval_qwen3vl_{config_name}_evaluated.json")
    with open(out_file, "w") as f:
        json.dump({
            "model_name": "qwen3vl",
            "dataset_name": "humaneval",
            "data_type": f"image_{config_name}",
            "visual_tokens": VISUAL_TOKENS.get(config_name),
            "total_samples": total,
            "correct_predictions": passed,
            "accuracy": accuracy,
            "predictions": results,
        }, f, indent=2)
    print(f"Saved: {out_file}")
    return config_name, accuracy, passed, total


# ── Text-mode evaluation ─────────────────────────────────────────────────

def run_text_config(client, metadata, output_dir):
    """Run text-mode evaluation."""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"Config: text (no image)")
    print(f"Samples: {len(metadata)}")
    print(sep)

    results = []
    passed = 0
    total = 0

    for sample in tqdm(metadata, desc="text"):
        idx = sample.get("index", 0)
        prompt_text = sample.get("prompt", "")

        messages = [{"role": "user", "content": [
            {"type": "text", "text": TEXT_PROMPT.format(prompt=prompt_text)},
        ]}]

        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME, messages=messages,
                max_tokens=2048, temperature=0,
            )
            raw_response = resp.choices[0].message.content
        except Exception as e:
            print(f"Error on sample {idx}: {e}")
            raw_response = ""

        code = extract_code_from_response(raw_response)
        test_code = sample.get("test", "")
        entry_point = sample.get("entry_point", "")
        check = check_correctness(code, test_code, entry_point)

        if check["passed"]:
            passed += 1
        total += 1

        results.append({
            "sample_idx": idx,
            "task_id": sample.get("task_id", ""),
            "ground_truth": sample.get("canonical_solution", ""),
            "prediction": code,
            "raw_response": raw_response,  # NOT truncated
            "is_correct": check["passed"],
            "had_image": False,
            "dataset_name": "humaneval",
            "test_result": check["result"],
            "test_error": check.get("error", ""),
        })

    accuracy = passed / total if total > 0 else 0
    print(f"\nText result: {passed}/{total} = {accuracy*100:.2f}%")

    out_file = os.path.join(output_dir, "humaneval_qwen3vl_text_evaluated.json")
    with open(out_file, "w") as f:
        json.dump({
            "model_name": "qwen3vl",
            "dataset_name": "humaneval",
            "data_type": "text",
            "visual_tokens": 0,
            "total_samples": total,
            "correct_predictions": passed,
            "accuracy": accuracy,
            "predictions": results,
        }, f, indent=2)
    print(f"Saved: {out_file}")
    return accuracy, passed, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="*", default=None,
                        help="Specific configs to run (default: all)")
    parser.add_argument("--output_dir", default="./output/compression")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run_text", action="store_true",
                        help="Also run text-mode evaluation")
    parser.add_argument("--metadata",
                        default=os.path.join(IMAGE_DIR, "metadata.json"))
    args = parser.parse_args()

    configs_to_run = {k: v for k, v in CONFIGS.items()
                      if args.configs is None or k in args.configs}

    # Load metadata
    with open(args.metadata) as f:
        metadata = json.load(f)
    print(f"Loaded {len(metadata)} samples from {args.metadata}")

    client = OpenAI(api_key="EMPTY", base_url=f"http://localhost:{args.port}/v1", timeout=3600)

    # Wait for server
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

    # Run image configs
    summary = []
    for config_name, data_dir in configs_to_run.items():
        if not os.path.isdir(data_dir):
            print(f"\nSKIP: {data_dir} does not exist")
            continue
        name, acc, c, t = run_image_config(client, config_name, data_dir, metadata, args.output_dir)
        summary.append({"config": name, "V": VISUAL_TOKENS.get(name),
                        "data_type": f"image_{name}",
                        "correct": c, "total": t, "accuracy": acc})

    # Run text mode
    if args.run_text:
        tacc, tc, tt = run_text_config(client, metadata, args.output_dir)
        summary.append({"config": "text", "V": 0, "data_type": "text",
                        "correct": tc, "total": tt, "accuracy": tacc})

    # Print summary
    sep = "=" * 80
    print(f"\n{sep}")
    print("HUMANEVAL COMPRESSION EXPERIMENT SUMMARY — Qwen3-VL-8B")
    print(sep)
    header = f"{'Config':<14} {'V tokens':>10} {'Passed':>10} {'Total':>8} {'pass@1':>10}"
    print(header)
    print("-" * 80)
    for r in summary:
        print(f"{r['config']:<14} {r['V']:>10} {r['correct']:>10} {r['total']:>8} {r['accuracy']*100:>9.2f}%")

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "humaneval_compression_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
