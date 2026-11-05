"""
HumanEval pass@1 evaluation for InternVL3-8B with LoRA adapter.

Mirrors validate_humaneval_vllm.py. Uses pre-rendered code images.

Usage:
    python validate_humaneval_internvl_vllm.py \
        --lora_path ./output/internvl3_gsm8k_lm_only \
        --data_dir ./data/humaneval_test/humaneval_test_images \
        --output_prefix ./results/humaneval_internvl3_gsm8ktrain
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
import signal
import time
from pathlib import Path
from PIL import Image
from vllm import SamplingParams

from internvl3_eval_common import (
    load_internvl_with_lora,
    build_text_messages,
    build_image_messages,
)
from eval_output import make_record, make_evaluated


def extract_code(response, entry_point):
    if not response:
        return ""
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", response, re.DOTALL)
    if m and m.group(1).strip():
        return m.group(1).strip()
    m = re.search(r"```python\s*(.*?)\s*```", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)\s*```", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    if "def " in response:
        lines, in_fn, out = response.split("\n"), False, []
        for line in lines:
            if line.strip().startswith("def "):
                in_fn = True
            if in_fn:
                out.append(line)
        if out:
            return "\n".join(out).strip()
    return response.strip()


def check_code(prompt, completion, test, entry_point, timeout=5):
    full = prompt + completion + "\n" + test + f"\ncheck({entry_point})\n"
    def handler(signum, frame):
        raise TimeoutError()
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout)
    try:
        exec(full, {})
        signal.alarm(0)
        return True
    except Exception:
        signal.alarm(0)
        return False
    finally:
        signal.signal(signal.SIGALRM, old)


def format_text_prompt(prompt):
    return (
        prompt
        + "\nComplete the function above."
        " Enclose only the complete function implementation within <answer> and </answer>."
        " Do not include any additional text inside the tags."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="OpenGVLab/InternVL3-8B")
    parser.add_argument("--data_dir", type=str, default="./data/humaneval_test/humaneval_test_images")
    parser.add_argument("--output_prefix", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--pure_image", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    with open(data_dir / "metadata.json") as f:
        metadata = json.load(f)
    n = min(args.num_samples, len(metadata)) if args.num_samples else len(metadata)
    print(f"HumanEval: {len(metadata)} total, using {n}")

    samples, images = [], []
    for i in range(n):
        item = metadata[i]
        img_name = item.get("image_path", f"problem_{item['index']:04d}.png")
        images.append(Image.open(data_dir / img_name).convert("RGB"))
        samples.append({
            "task_id": item["task_id"],
            "prompt": item["prompt"],
            "test": item.get("test", ""),
            "entry_point": item["entry_point"],
            "idx": item["index"],
        })

    llm, lora_request = load_internvl_with_lora(
        args.base_model, args.lora_path,
        gpu_memory=args.gpu_memory, max_model_len=4096,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    text_msgs = [build_text_messages(format_text_prompt(s["prompt"])) for s in samples]
    image_msgs = [build_image_messages(
        images[i],
        "Write the Python function shown in the image. "
        "Enclose only the complete function implementation within <answer> and </answer>.",
        pure_image=args.pure_image,
    ) for i in range(n)]

    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)

    for cond, msgs, had_image, data_type in [
        ("Fine-tuned + Text",  text_msgs,  False, "text"),
        ("Fine-tuned + Image", image_msgs, True,  "image"),
    ]:
        print(f"\n=== {cond} (n={n}) ===")
        t0 = time.time()
        kwargs = {"sampling_params": sp}
        if lora_request is not None:
            kwargs["lora_request"] = lora_request
        outputs = llm.chat(msgs, **kwargs)
        elapsed = time.time() - t0
        print(f"  Done in {elapsed:.1f}s")

        records, correct = [], 0
        for i, out in enumerate(outputs):
            response = out.outputs[0].text.strip()
            fr = getattr(out.outputs[0], "finish_reason", None)
            code = extract_code(response, samples[i]["entry_point"])
            passed = check_code(samples[i]["prompt"], code,
                                samples[i]["test"], samples[i]["entry_point"])
            if passed:
                correct += 1
            records.append(make_record(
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
        acc = correct / max(n, 1)
        print(f"  Pass@1: {acc:.1%} ({correct}/{n})")

        out_file = f"{args.output_prefix}_{data_type}_evaluated.json"
        evaluated = make_evaluated(
            benchmark="humaneval", mode=data_type,
            model_name=args.base_model,
            temperature=0.0, max_tokens=args.max_tokens,
            eval_mode="strict",
            records=records,
        )
        with open(out_file, "w") as f:
            json.dump(evaluated, f, indent=2)
        print(f"  Saved to {out_file}")

    print("\nDone.")


if __name__ == "__main__":
    main()
