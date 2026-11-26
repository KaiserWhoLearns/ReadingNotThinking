"""
GSM8K accuracy evaluation for InternVL3-8B with LoRA adapter.

Mirrors evaluate_gsm8k_lora_vllm.py. Renders question images on the fly
and pulls test set from HF.

Usage:
    python evaluate_gsm8k_lora_internvl_vllm.py \
        --lora_path ./output/internvl3_gsm8k_lm_only \
        --output_prefix ./results/gsm8k_internvl3_gsm8ktrain \
        --modes text image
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
from datasets import load_dataset
from vllm import SamplingParams

from internvl3_eval_common import (
    load_internvl_with_lora,
    build_text_messages,
    build_image_messages,
)
from eval_output import make_record, make_evaluated

# Reuse rendering and answer-extraction helpers from the Qwen GSM8K script.
from evaluate_gsm8k_lora_vllm import (
    render_question_image,
    find_font,
    IMAGE_INSTRUCTION,
    extract_numerical_answer,
    normalize_answer,
    check_correct,
)


def format_text_prompt(question):
    return (
        question
        + "\nEnclose only the final answer within <answer> and </answer>."
        " Do not include any additional text inside the tags."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="OpenGVLab/InternVL3-8B")
    parser.add_argument("--output_prefix", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--modes", type=str, nargs="+", default=["text", "image"],
                        choices=["text", "image"])
    parser.add_argument("--pure_image", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)

    print("Loading GSM8K test from HF...")
    ds = load_dataset("openai/gsm8k", "main", split="test")
    samples = []
    for i, item in enumerate(ds):
        if args.num_samples and i >= args.num_samples:
            break
        parts = item["answer"].split("####")
        gt = parts[-1].strip().replace(",", "") if len(parts) >= 2 else ""
        samples.append({
            "idx": i, "question": item["question"], "answer": gt,
            "full_solution": item["answer"],
        })
    n = len(samples)
    print(f"  Loaded {n} samples")

    images = []
    if "image" in args.modes:
        font_path = find_font()
        print("Rendering question images...")
        for s in samples:
            images.append(render_question_image(s["question"], font_path))
        print(f"  Rendered {len(images)} images")

    llm, lora_request = load_internvl_with_lora(
        args.base_model, args.lora_path,
        gpu_memory=args.gpu_memory, max_model_len=4096,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    msgs_by_mode = {}
    if "text" in args.modes:
        msgs_by_mode["text"] = [build_text_messages(format_text_prompt(s["question"]))
                                for s in samples]
    if "image" in args.modes:
        msgs_by_mode["image"] = [build_image_messages(images[i], IMAGE_INSTRUCTION,
                                                       pure_image=args.pure_image)
                                 for i in range(n)]

    for mode in args.modes:
        msgs = msgs_by_mode[mode]
        print(f"\n=== Mode: {mode} (n={n}) ===")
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
            ok = check_correct(response, samples[i]["answer"])
            if ok:
                correct += 1
            records.append(make_record(
                sample_idx=samples[i]["idx"],
                question=samples[i]["question"],
                ground_truth=samples[i]["answer"],
                parsed_response=extract_numerical_answer(response),
                raw_response=response,
                is_correct=ok,
                metadata={
                    "answer_type": "integer",
                    "difficulty": "grade_school",
                    "full_solution": samples[i].get("full_solution", ""),
                    "question_type": "free_form",
                    "source": "gsm8k",
                    "subject": "math",
                    "had_image": (mode == "image"),
                },
                dataset_name="gsm8k",
                finish_reason=fr,
            ))
        acc = correct / max(n, 1)
        print(f"  Accuracy: {acc:.1%} ({correct}/{n})")

        out_file = f"{args.output_prefix}_{mode}_evaluated.json"
        evaluated = make_evaluated(
            benchmark="gsm8k", mode=mode,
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
