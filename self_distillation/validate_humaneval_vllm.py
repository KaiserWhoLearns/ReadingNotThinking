"""
Full HumanEval evaluation using vLLM batch inference with LoRA adapter.

Runs 2 conditions on the full HumanEval test set (164 problems):
  1. Fine-tuned (LoRA) + text input
  2. Fine-tuned (LoRA) + image input

Uses pre-rendered images from metadata.json. Outputs in standard evaluated format.
Evaluates pass@1 by executing generated code against test cases.

Usage:
    python validate_humaneval_vllm.py \
        --lora_path ./aquarat_lora_distill_lm_only \
        --data_dir ./data/humaneval_test/humaneval_test_images \
        --output_prefix ./humaneval_distill_lm_only
"""

import os
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import multiprocessing
if multiprocessing.get_start_method(allow_none=True) != "spawn":
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

import argparse
import json
import re
import time
import signal
import traceback
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from eval_output import make_record, make_evaluated


# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------

def extract_code(response: str, entry_point: str) -> str:
    """Extract code from model response."""
    if not response:
        return ""

    # Try <answer>...</answer> tags first
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', response, re.DOTALL)
    if match:
        code = match.group(1).strip()
        if code:
            return code

    # Try ```python ... ``` blocks
    match = re.search(r'```python\s*(.*?)\s*```', response, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Try ``` ... ``` blocks
    match = re.search(r'```\s*(.*?)\s*```', response, re.DOTALL)
    if match:
        return match.group(1).strip()

    # If the response contains 'def ', extract from there
    if 'def ' in response:
        lines = response.split('\n')
        code_lines = []
        in_func = False
        for line in lines:
            if line.strip().startswith('def '):
                in_func = True
            if in_func:
                code_lines.append(line)
        if code_lines:
            return '\n'.join(code_lines).strip()

    return response.strip()


def check_code(prompt: str, completion: str, test: str, entry_point: str, timeout: int = 5) -> bool:
    """Execute generated code against test cases. Returns True if all tests pass."""
    # Build the full program
    full_code = prompt + completion + "\n" + test + f"\ncheck({entry_point})\n"

    def handler(signum, frame):
        raise TimeoutError()

    old_handler = signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout)
    try:
        exec_globals = {}
        exec(full_code, exec_globals)
        signal.alarm(0)
        return True
    except Exception:
        signal.alarm(0)
        return False
    finally:
        signal.signal(signal.SIGALRM, old_handler)


# ---------------------------------------------------------------------------
# Text prompt formatting
# ---------------------------------------------------------------------------

def format_text_prompt(prompt: str) -> str:
    """Format HumanEval problem as text prompt."""
    return (
        prompt
        + "\nComplete the function above."
        " Enclose only the complete function implementation within <answer> and </answer>."
        " Do not include any additional text inside the tags."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--data_dir", type=str, default="./data/humaneval_test/humaneval_test_images",
                        help="Directory with metadata.json and pre-rendered images")
    parser.add_argument("--output_prefix", type=str, default="./humaneval_distill_lm_only")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--pure_image", action="store_true")
    args = parser.parse_args()

    # 1. Load data from metadata.json
    data_dir = Path(args.data_dir)
    print(f"Loading HumanEval data from {data_dir}...")
    with open(data_dir / "metadata.json") as f:
        metadata = json.load(f)

    n = min(args.num_samples, len(metadata)) if args.num_samples else len(metadata)
    print(f"  Total: {len(metadata)}, using: {n}")

    # 2. Load pre-rendered images
    print(f"\nLoading {n} pre-rendered images...")
    t0 = time.time()
    samples = []
    images = []
    for i in range(n):
        item = metadata[i]
        img_name = item.get("image_path", f"problem_{item['index']:04d}.png")
        img = Image.open(data_dir / img_name).convert("RGB")
        images.append(img)
        samples.append({
            "task_id": item["task_id"],
            "prompt": item["prompt"],
            "canonical_solution": item.get("canonical_solution", ""),
            "test": item.get("test", ""),
            "entry_point": item["entry_point"],
            "idx": item["index"],
        })
    print(f"  Done in {time.time() - t0:.1f}s")

    # 3. Load processor for chat template
    print(f"\nLoading processor: {args.base_model}")
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)

    # 4. Build prompts
    print("Building prompts...")
    text_inputs = []
    image_inputs = []

    for i, s in enumerate(samples):
        # Text prompt
        text_prompt = format_text_prompt(s["prompt"])
        text_messages = [{"role": "user", "content": [{"type": "text", "text": text_prompt}]}]
        text_formatted = processor.apply_chat_template(
            text_messages, tokenize=False, add_generation_prompt=True
        )
        text_inputs.append({"prompt": text_formatted})

        # Image prompt
        if args.pure_image:
            img_content = [{"type": "image", "image": images[i]}]
        else:
            img_content = [
                {"type": "image", "image": images[i]},
                {"type": "text", "text": "Write the Python function shown in the image. Enclose only the complete function implementation within <answer> and </answer>."},
            ]
        img_messages = [{"role": "user", "content": img_content}]
        img_formatted = processor.apply_chat_template(
            img_messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs.append({
            "prompt": img_formatted,
            "multi_modal_data": {"image": images[i]},
        })

    print(f"  {len(text_inputs)} text + {len(image_inputs)} image prompts ready")

    # 5. Load vLLM with LoRA support
    print(f"\nLoading vLLM: {args.base_model}")
    print(f"  LoRA adapter: {args.lora_path}")
    llm = LLM(
        model=args.base_model,
        max_model_len=8192,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory,
        trust_remote_code=True,
        enforce_eager=True,
        enable_lora=True,
        enable_tower_connector_lora=True,
        max_lora_rank=64,
        limit_mm_per_prompt={"image": 1},
    )

    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    lora_request = LoRARequest("finetuned", 1, args.lora_path)

    # 6. Run both conditions and save in evaluated format
    for condition_name, inputs, had_image, data_type in [
        ("Fine-tuned + Text", text_inputs, False, "text"),
        ("Fine-tuned + Image", image_inputs, True, "image"),
    ]:
        print(f"\n{'='*60}")
        print(f"Condition: {condition_name} (n={n})")
        print(f"{'='*60}")
        t0 = time.time()
        outputs = llm.generate(inputs, sampling_params, lora_request=lora_request)
        elapsed = time.time() - t0
        print(f"  Inference done in {elapsed:.1f}s ({elapsed/n:.2f}s/sample)")

        predictions = []
        correct_count = 0
        for i, output in enumerate(outputs):
            response = output.outputs[0].text.strip()
            fr = getattr(output.outputs[0], "finish_reason", None)
            code = extract_code(response, samples[i]["entry_point"])

            # Test the extracted code
            passed = check_code(
                samples[i]["prompt"],
                code,
                samples[i]["test"],
                samples[i]["entry_point"],
            )

            if passed:
                correct_count += 1

            predictions.append(make_record(
                sample_idx=samples[i]["idx"],
                question=samples[i]["prompt"],
                ground_truth=samples[i]["entry_point"],
                parsed_response=code,
                raw_response=response,
                is_correct=passed,
                lenient_correct=passed,
                strict_correct=passed,
                task_id=samples[i]["task_id"],
                metadata={
                    "task_id": samples[i]["task_id"],
                    "entry_point": samples[i]["entry_point"],
                    "had_image": had_image,
                },
                dataset_name="humaneval",
                finish_reason=fr,
            ))

            status = "PASS" if passed else "FAIL"
            print(f"  [{samples[i]['idx']:3d}] {samples[i]['task_id']:<25} {status}")

        accuracy = correct_count / n
        print(f"\n  Pass@1: {accuracy:.1%} ({correct_count}/{n})")
        print(f"  Time: {elapsed:.1f}s ({elapsed/n:.2f}s/sample)")

        evaluated = make_evaluated(
            benchmark="humaneval", mode=data_type,
            model_name=args.base_model,
            temperature=0.0, max_tokens=args.max_tokens,
            eval_mode="strict",
            records=predictions,
        )

        output_file = f"{args.output_prefix}_{data_type}_evaluated.json"
        with open(output_file, "w") as f:
            json.dump(evaluated, f, indent=2)
        print(f"  Saved to {output_file}")

    print("\nDone!")


if __name__ == "__main__":
    main()
