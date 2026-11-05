"""
Full GSM8K evaluation using vLLM batch inference with LoRA adapter.

Runs 3 conditions on the full GSM8K test set (1,319 samples):
  1. Fine-tuned (LoRA) + text input
  2. Fine-tuned (LoRA) + image input
  3. Fine-tuned (LoRA) + mixed input (image + text)

Uses vLLM for fast batch inference instead of per-sample transformers.

Usage:
    python validate_gsm8k_vllm.py \
        --lora_path ./aquarat_lora_distill_lm_only \
        --output ./gsm8k_distill_lm_only_full.json \
        --max_tokens 2048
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
from PIL import Image, ImageDraw, ImageFont
from datasets import load_dataset
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

# ---------------------------------------------------------------------------
# GSM8K image rendering (matches existing 1280x720 format)
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 1280, 720
FONT_SIZE = 80
MIN_FONT_SIZE = 8
ANSWER_INSTRUCTION = (
    "\nEnclose only the final answer within <answer> and </answer>."
    " Do not include any additional text inside the tags."
)


def render_gsm8k_image(question: str, font_path: str) -> Image.Image:
    """Render GSM8K question as 1280x720 image."""
    full_text = question + ANSWER_INSTRUCTION

    img = Image.new("RGB", (WIDTH, HEIGHT), color="white")
    draw = ImageDraw.Draw(img)

    margin = 50
    max_width = WIDTH - 2 * margin
    max_height = HEIGHT - 2 * margin

    font_size = FONT_SIZE

    while font_size >= MIN_FONT_SIZE:
        font = ImageFont.truetype(font_path, font_size)

        lines = []
        current_line = ""
        for word in full_text.split():
            test_line = current_line + (" " if current_line else "") + word
            bbox = draw.textbbox((0, 0), test_line, font=font)
            if bbox[2] - bbox[0] > max_width:
                if current_line:
                    lines.append(current_line)
                    current_line = word
                else:
                    if len(word) > 30:
                        mid = len(word) // 2
                        lines.append(word[:mid] + "-")
                        current_line = word[mid:]
                    else:
                        lines.append(word)
                        current_line = ""
            else:
                current_line = test_line
        if current_line:
            lines.append(current_line)

        line_height = font_size + 12
        total_height = len(lines) * line_height

        if total_height <= max_height:
            break
        font_size -= 4

    line_height = font_size + 12
    actual_height = len(lines) * line_height
    current_y = (HEIGHT - actual_height) // 2

    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_width = bbox[2] - bbox[0]
        x = (WIDTH - line_width) // 2
        draw.text((x, current_y), line, font=font, fill="black")
        current_y += line_height

    return img


# ---------------------------------------------------------------------------
# Text prompt formatting
# ---------------------------------------------------------------------------

def format_text_prompt(question: str) -> str:
    """Format GSM8K question as text prompt."""
    return (
        question
        + "\nEnclose only the final answer within <answer> and </answer>."
        " Do not include any additional text inside the tags."
    )


# ---------------------------------------------------------------------------
# Answer extraction and matching
# ---------------------------------------------------------------------------

def extract_numeric_answer(text: str) -> str:
    """Extract numeric answer from model response."""
    if not text:
        return ""
    match = re.search(r'<answer>\s*([\-\$,\d\.]+)\s*</answer>', text)
    if match:
        return match.group(1).replace(",", "").replace("$", "").strip()
    match = re.search(r'####\s*([\-\$,\d\.]+)', text)
    if match:
        return match.group(1).replace(",", "").replace("$", "").strip()
    numbers = re.findall(r'[\-]?\d[\d,]*\.?\d*', text)
    if numbers:
        return numbers[-1].replace(",", "")
    return ""


def parse_gsm8k_answer(answer_text: str) -> str:
    """Parse ground truth answer from GSM8K (format: '...#### N')."""
    match = re.search(r'####\s*([\-\$,\d\.]+)', answer_text)
    if match:
        return match.group(1).replace(",", "").replace("$", "").strip()
    return answer_text.strip()


def answers_match(pred: str, gt: str) -> bool:
    """Compare numeric answers with tolerance."""
    try:
        p = float(pred)
        g = float(gt)
        return abs(p - g) < 1e-3
    except (ValueError, TypeError):
        return pred.strip() == gt.strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True,
                        help="Path to LoRA adapter directory")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--font_path", type=str, default="fonts/DejaVuSansMono.ttf")
    parser.add_argument("--output", type=str, default="./gsm8k_full.json")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Number of samples (default: all 1319)")
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--filter_json", type=str, default=None,
                        help="Path to results JSON — only evaluate text-correct indices")
    args = parser.parse_args()

    # 0. Load filter indices if provided
    filter_indices = None
    if args.filter_json:
        with open(args.filter_json) as f:
            filter_data = json.load(f)
        text_results = filter_data["per_sample"]["Fine-tuned + Text"]
        filter_indices = set(r["idx"] for r in text_results if r["correct"])
        print(f"Filter: {len(filter_indices)} text-correct indices from {args.filter_json}")

    # 1. Load GSM8K test data
    print("Loading GSM8K test set from HuggingFace...")
    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = min(args.num_samples, len(ds)) if args.num_samples else len(ds)
    print(f"  Total: {len(ds)}, using: {n}")

    samples = []
    for i in range(n):
        if filter_indices is not None and i not in filter_indices:
            continue
        item = ds[i]
        gt = parse_gsm8k_answer(item["answer"])
        samples.append({"question": item["question"], "ground_truth": gt, "idx": i})

    n = len(samples)
    if filter_indices is not None:
        print(f"  After filtering: {n} samples")

    # 2. Pre-render all images
    print(f"\nPre-rendering {n} images (1280x720)...")
    t0 = time.time()
    images = []
    for s in samples:
        img = render_gsm8k_image(s["question"], args.font_path)
        images.append(img)
    print(f"  Done in {time.time() - t0:.1f}s")

    # 3. Load processor for chat template
    print(f"\nLoading processor: {args.base_model}")
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)

    # 4. Build prompts
    print("Building prompts...")

    text_inputs = []
    image_inputs = []
    mixed_inputs = []

    for i, s in enumerate(samples):
        # Text prompt
        text_prompt = format_text_prompt(s["question"])
        text_messages = [{"role": "user", "content": [{"type": "text", "text": text_prompt}]}]
        text_formatted = processor.apply_chat_template(
            text_messages, tokenize=False, add_generation_prompt=True
        )
        text_inputs.append({"prompt": text_formatted})

        # Image prompt
        img_messages = [{"role": "user", "content": [
            {"type": "image", "image": images[i]},
            {"type": "text", "text": "Solve the math problem shown in the image."},
        ]}]
        img_formatted = processor.apply_chat_template(
            img_messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs.append({
            "prompt": img_formatted,
            "multi_modal_data": {"image": images[i]},
        })

        # Mixed prompt (image + full question text)
        mixed_messages = [{"role": "user", "content": [
            {"type": "image", "image": images[i]},
            {"type": "text", "text": text_prompt},
        ]}]
        mixed_formatted = processor.apply_chat_template(
            mixed_messages, tokenize=False, add_generation_prompt=True
        )
        mixed_inputs.append({
            "prompt": mixed_formatted,
            "multi_modal_data": {"image": images[i]},
        })

    print(f"  {len(text_inputs)} text + {len(image_inputs)} image + {len(mixed_inputs)} mixed prompts ready")

    # 5. Load vLLM with LoRA support
    print(f"\nLoading vLLM: {args.base_model}")
    print(f"  LoRA adapter: {args.lora_path}")
    llm = LLM(
        model=args.base_model,
        max_model_len=4096,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory,
        trust_remote_code=True,
        enforce_eager=True,
        enable_lora=True,
        enable_tower_connector_lora=True,
        max_lora_rank=64,
        limit_mm_per_prompt={"image": 1},
        mm_encoder_attn_backend="TORCH_SDPA",
        attention_backend="TRITON_ATTN",
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )

    lora_request = LoRARequest("finetuned", 1, args.lora_path)

    all_results = {}

    # 6. Condition 1: LoRA + Text
    print(f"\n{'='*60}")
    print(f"Condition: Fine-tuned + Text (n={n})")
    print(f"{'='*60}")
    t0 = time.time()
    text_outputs = llm.generate(text_inputs, sampling_params, lora_request=lora_request)
    text_time = time.time() - t0
    print(f"  Inference done in {text_time:.1f}s ({text_time/n:.2f}s/sample)")

    text_results = []
    text_correct = 0
    for i, output in enumerate(text_outputs):
        response = output.outputs[0].text.strip()
        pred = extract_numeric_answer(response)
        gt = samples[i]["ground_truth"]
        correct = answers_match(pred, gt)
        if correct:
            text_correct += 1
        text_results.append({
            "idx": samples[i]["idx"],
            "pred": pred,
            "ground_truth": gt,
            "correct": correct,
            "response": response,
        })
        status = "OK" if correct else "WRONG"
        print(f"  [{samples[i]['idx']:4d}] pred={pred:<12} gt={gt:<12} {status}")

    text_acc = text_correct / n
    print(f"  Accuracy: {text_acc:.1%} ({text_correct}/{n})")
    print(f"  Time: {text_time:.1f}s ({text_time/n:.2f}s/sample)")
    all_results["Fine-tuned + Text"] = {"accuracy": text_acc, "results": text_results, "time": text_time}

    # 7. Condition 2: LoRA + Image
    print(f"\n{'='*60}")
    print(f"Condition: Fine-tuned + Image (n={n})")
    print(f"{'='*60}")
    t0 = time.time()
    image_outputs = llm.generate(image_inputs, sampling_params, lora_request=lora_request)
    image_time = time.time() - t0
    print(f"  Inference done in {image_time:.1f}s ({image_time/n:.2f}s/sample)")

    image_results = []
    image_correct = 0
    for i, output in enumerate(image_outputs):
        response = output.outputs[0].text.strip()
        pred = extract_numeric_answer(response)
        gt = samples[i]["ground_truth"]
        correct = answers_match(pred, gt)
        if correct:
            image_correct += 1
        image_results.append({
            "idx": samples[i]["idx"],
            "pred": pred,
            "ground_truth": gt,
            "correct": correct,
            "response": response,
        })
        status = "OK" if correct else "WRONG"
        print(f"  [{samples[i]['idx']:4d}] pred={pred:<12} gt={gt:<12} {status}")

    image_acc = image_correct / n
    print(f"  Accuracy: {image_acc:.1%} ({image_correct}/{n})")
    print(f"  Time: {image_time:.1f}s ({image_time/n:.2f}s/sample)")
    all_results["Fine-tuned + Image"] = {"accuracy": image_acc, "results": image_results, "time": image_time}

    # 8. Condition 3: LoRA + Mixed (image + text)
    print(f"\n{'='*60}")
    print(f"Condition: Fine-tuned + Mixed (n={n})")
    print(f"{'='*60}")
    t0 = time.time()
    mixed_outputs = llm.generate(mixed_inputs, sampling_params, lora_request=lora_request)
    mixed_time = time.time() - t0
    print(f"  Inference done in {mixed_time:.1f}s ({mixed_time/n:.2f}s/sample)")

    mixed_results = []
    mixed_correct = 0
    for i, output in enumerate(mixed_outputs):
        response = output.outputs[0].text.strip()
        pred = extract_numeric_answer(response)
        gt = samples[i]["ground_truth"]
        correct = answers_match(pred, gt)
        if correct:
            mixed_correct += 1
        mixed_results.append({
            "idx": samples[i]["idx"],
            "pred": pred,
            "ground_truth": gt,
            "correct": correct,
            "response": response,
        })
        status = "OK" if correct else "WRONG"
        print(f"  [{samples[i]['idx']:4d}] pred={pred:<12} gt={gt:<12} {status}")

    mixed_acc = mixed_correct / n
    print(f"  Accuracy: {mixed_acc:.1%} ({mixed_correct}/{n})")
    print(f"  Time: {mixed_time:.1f}s ({mixed_time/n:.2f}s/sample)")
    all_results["Fine-tuned + Mixed"] = {"accuracy": mixed_acc, "results": mixed_results, "time": mixed_time}

    # 9. Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY (n={n})")
    print(f"{'='*60}")
    print(f"{'Condition':<30} {'Accuracy':>10} {'Correct':>10} {'Time':>10}")
    print(f"{'-'*60}")
    for name, data in all_results.items():
        c = sum(r["correct"] for r in data["results"])
        print(f"{name:<30} {data['accuracy']:>9.1%} {c:>7}/{n} {data['time']:>8.1f}s")

    print(f"\nImage vs Text gap: {image_acc - text_acc:+.1%}")
    print(f"Mixed vs Text gap: {mixed_acc - text_acc:+.1%}")
    total_time = text_time + image_time + mixed_time
    print(f"Total inference time: {total_time:.1f}s ({total_time/60:.1f}min)")

    # 10. Save
    output = {
        "num_samples": n,
        "lora_path": args.lora_path,
        "max_tokens": args.max_tokens,
        "accuracy": {k: v["accuracy"] for k, v in all_results.items()},
        "timing": {k: v["time"] for k, v in all_results.items()},
        "per_sample": {k: v["results"] for k, v in all_results.items()},
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {args.output}")
    print("Done!")


if __name__ == "__main__":
    main()
