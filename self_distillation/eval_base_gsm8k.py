"""
Apples-to-apples base eval: Qwen3-VL-8B (no LoRA) on GSM8K test, both
text and image modes, using the SAME CoT-eliciting prompt and the SAME
vllm pipeline as our LoRA evals. Result anchors the LoRA ΔIMG number
(currently quoted against the paper's 30.71% baseline, which used a
different minimal prompt).

Outputs:
    {prefix}_text_evaluated.json
    {prefix}_image_evaluated.json
in the same v2.3.1-superset schema as evaluate_gsm8k_lora_vllm.py.

Usage:
    python eval_base_gsm8k.py --base_model Qwen/Qwen3-VL-8B-Instruct \
        --output_prefix ./table3_extension/results/gsm8k_qwen3vl_base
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
import time
from datasets import load_dataset
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

# Reuse rendering + answer-extraction helpers from the LoRA eval script.
from evaluate_gsm8k_lora_vllm import (
    render_question_image,
    find_font,
    make_dummy_image,
    IMAGE_INSTRUCTION,
    extract_numerical_answer,
    check_correct,
)
from eval_output import make_record, make_evaluated


def format_text_prompt(question: str) -> str:
    return (
        question
        + "\nEnclose only the final answer within <answer> and </answer>."
        " Do not include any additional text inside the tags."
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--output_prefix", type=str, required=True)
    p.add_argument("--num_samples", type=int, default=None)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--gpu_memory", type=float, default=0.9)
    p.add_argument("--modes", type=str, nargs="+", default=["text", "image"],
                   choices=["text", "image", "mixed"])
    p.add_argument("--pure_image", action="store_true",
                   help="Image mode: send ONLY the rendered image, no user-side "
                        "text prompt (matches the paper's Pure Image setup).")
    args = p.parse_args()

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
    if "image" in args.modes or "mixed" in args.modes:
        font_path = find_font()
        print("Rendering question images...")
        for s in samples:
            images.append(render_question_image(s["question"], font_path))
        print(f"  Rendered {len(images)} images")

    print(f"\nLoading vLLM (base, no LoRA): {args.base_model}")
    llm = LLM(
        model=args.base_model,
        max_model_len=8192,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory,
        trust_remote_code=True,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1},
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)

    prompts = {}
    if "text" in args.modes:
        text_inputs = []
        dummy = make_dummy_image()
        for s in samples:
            messages = [{"role": "user", "content": [
                {"type": "image", "image": dummy},
                {"type": "text", "text": format_text_prompt(s["question"])},
            ]}]
            formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            text_inputs.append({"prompt": formatted, "multi_modal_data": {"image": dummy}})
        prompts["text"] = text_inputs
    if "image" in args.modes:
        image_inputs = []
        for i, s in enumerate(samples):
            if args.pure_image:
                # Paper-faithful Pure Image: image only, no accompanying text.
                content = [{"type": "image", "image": images[i]}]
            else:
                content = [
                    {"type": "image", "image": images[i]},
                    {"type": "text", "text": IMAGE_INSTRUCTION},
                ]
            messages = [{"role": "user", "content": content}]
            formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs.append({"prompt": formatted, "multi_modal_data": {"image": images[i]}})
        prompts["image"] = image_inputs

    for mode in args.modes:
        if mode not in prompts:
            continue
        print(f"\n=== Base + {mode.title()} (n={n}) ===")
        t0 = time.time()
        outputs = llm.generate(prompts[mode], sp)
        elapsed = time.time() - t0

        records = []
        correct = 0
        for i, output in enumerate(outputs):
            response = output.outputs[0].text.strip()
            fr = getattr(output.outputs[0], "finish_reason", None)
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
        print(f"  Accuracy: {acc:.1%} ({correct}/{n}) [{elapsed:.1f}s]")

        out_file = f"{args.output_prefix}_{mode}_evaluated.json"
        evaluated = make_evaluated(
            benchmark="gsm8k", mode=mode,
            model_name=args.base_model,
            temperature=0.0, max_tokens=args.max_tokens,
            eval_mode="strict",
            records=records,
            extra_top={"inference_time": elapsed},
        )
        with open(out_file, "w") as f:
            json.dump(evaluated, f, indent=2)
        print(f"  Saved to {out_file}")

    print("\nDone.")


if __name__ == "__main__":
    main()
