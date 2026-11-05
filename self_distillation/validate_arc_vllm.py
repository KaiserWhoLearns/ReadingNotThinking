"""
Full ARC-Challenge evaluation using vLLM batch inference with LoRA adapter.

Runs 2 conditions on the full ARC-Challenge test set (1,172 samples):
  1. Fine-tuned (LoRA) + text input
  2. Fine-tuned (LoRA) + image input

Uses pre-rendered images from metadata.json. Outputs in standard evaluated format.

Usage:
    python validate_arc_vllm.py \
        --lora_path ./aquarat_lora_distill_lm_only \
        --data_dir ./data/arc_test/arc_test_images \
        --output_prefix ./arc_distill_lm_only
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
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from eval_output import make_record, make_evaluated

# ---------------------------------------------------------------------------
# Text prompt formatting (matches existing eval format)
# ---------------------------------------------------------------------------

def format_text_prompt(question: str, choices: list) -> str:
    """Format ARC question as text prompt."""
    text = "Answer the following multiple choice question. Think step by step to work out the correct option, then state your final choice.\n\n"
    text += f"Question: {question}\n\n"
    text += "Choices:\n"
    for i, choice in enumerate(choices):
        text += f"{chr(65 + i)}. {choice}\n"
    text += "\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.\n\nAnswer:"
    return text


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_answer(response: str) -> str:
    """Extract answer letter from model response."""
    if not response:
        return ""
    match = re.search(r'<answer>\s*([A-Ea-e])\s*</answer>', response)
    if match:
        return match.group(1).upper()
    match = re.search(r'<answer>\s*([A-Ea-e])[.\s]', response)
    if match:
        return match.group(1).upper()
    match = re.search(r'\b([A-D])\b', response)
    if match:
        return match.group(1).upper()
    return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--data_dir", type=str, default="./data/arc_test/arc_test_images",
                        help="Directory with metadata.json and pre-rendered images")
    parser.add_argument("--output_prefix", type=str, default="./arc_distill_lm_only")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--pure_image", action="store_true")
    args = parser.parse_args()

    # 1. Load data from metadata.json
    data_dir = Path(args.data_dir)
    print(f"Loading ARC data from {data_dir}...")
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
        img_name = f"question_{item['index']:04d}.png"
        img = Image.open(data_dir / img_name).convert("RGB")
        images.append(img)
        samples.append({
            "question": item["question"],
            "choices": item["choices"],
            "answer_key": item.get("answer_key", chr(65 + item["answer"])),
            "answer_idx": item["answer"],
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
        text_prompt = format_text_prompt(s["question"], s["choices"])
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
                {"type": "text", "text": "Answer the multiple choice question shown in the image. Think step by step to work out the correct option, then enclose only the final answer letter within <answer> and </answer>."},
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
            pred_letter = extract_answer(response)
            gt_key = samples[i]["answer_key"]
            correct = pred_letter == gt_key

            if correct:
                correct_count += 1

            predictions.append(make_record(
                sample_idx=samples[i]["idx"],
                question=samples[i]["question"],
                choices=samples[i]["choices"],
                ground_truth=samples[i]["answer_key"],
                parsed_response=pred_letter,
                raw_response=response,
                is_correct=correct,
                metadata={"had_image": had_image},
                dataset_name="arc",
                finish_reason=fr,
            ))

            status = "OK" if correct else "WRONG"
            print(f"  [{samples[i]['idx']:4d}] pred={pred_letter} gt={gt_key} {status}")

        accuracy = correct_count / n
        print(f"  Accuracy: {accuracy:.1%} ({correct_count}/{n})")
        print(f"  Time: {elapsed:.1f}s ({elapsed/n:.2f}s/sample)")

        evaluated = make_evaluated(
            benchmark="arc", mode=data_type,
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
