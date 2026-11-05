"""
GSM8K evaluation using vLLM with LoRA adapter on Qwen3-VL-8B.

Runs 3 conditions:
  1. Fine-tuned (LoRA) + text input
  2. Fine-tuned (LoRA) + image input
  3. Fine-tuned (LoRA) + mixed input (image + generic instruction)

Usage:
    python evaluate_gsm8k_lora_vllm.py \
        --lora_path ./gkd_gsm8k_image_student_text_teacher \
        --output_prefix ./results/gkd_regular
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
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from eval_output import make_record, make_evaluated
from datasets import load_dataset


# ---------------------------------------------------------------------------
# Image rendering (matches prepare_gsm8k_jsonl.py)
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 1280, 720
FONT_SIZE = 80
DUMMY_IMAGE_SIZE = 28

# Must match training script exactly
IMAGE_INSTRUCTION = "Solve the math problem shown in the image."


def make_dummy_image():
    return Image.new("RGB", (DUMMY_IMAGE_SIZE, DUMMY_IMAGE_SIZE), color="white")


def find_font():
    """Find a usable font on the system."""
    candidates = [
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for f in candidates:
        if os.path.exists(f):
            return f
    raise FileNotFoundError("No suitable font found. Install dejavu or liberation fonts.")


def render_question_image(question_text, font_path):
    """Render question text onto a 1280x720 image (matches data prep pipeline)."""
    full_text = question_text + '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'

    img = Image.new("RGB", (WIDTH, HEIGHT), color="white")
    draw = ImageDraw.Draw(img)

    margin = 50
    max_width = WIDTH - 2 * margin
    max_height = HEIGHT - 2 * margin

    font_size = FONT_SIZE
    min_font_size = 24

    while font_size >= min_font_size:
        font = ImageFont.truetype(font_path, font_size)
        lines = []
        words = full_text.split()
        current_line = ""

        for word in words:
            test_line = current_line + (" " if current_line else "") + word
            bbox = draw.textbbox((0, 0), test_line, font=font)
            if bbox[2] - bbox[0] > max_width:
                if current_line:
                    lines.append(current_line)
                    current_line = word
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

    # Truncate if still too tall
    max_lines = int(max_height // line_height)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        if lines:
            lines[-1] += "..."

    actual_height = len(lines) * line_height
    start_y = (HEIGHT - actual_height) // 2

    current_y = start_y
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        x = (WIDTH - (bbox[2] - bbox[0])) // 2
        draw.text((x, current_y), line, font=font, fill="black")
        current_y += line_height

    return img


# ---------------------------------------------------------------------------
# Answer extraction (matches evaluate_gsm8k.py)
# ---------------------------------------------------------------------------

def extract_numerical_answer(text):
    if not text:
        return ""
    text = text.strip()

    # <answer> tags
    m = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL | re.IGNORECASE)
    if m:
        return re.sub(r'[^\d\-.]', '', m.group(1).strip())

    # \boxed{}
    m = re.search(r'\\boxed\{([^}]+)\}', text)
    if m:
        return re.sub(r'[^\d\-.]', '', m.group(1).strip())

    # "The answer is X" patterns
    for pat in [
        r'[Aa]nswer[:\s]+([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'[Tt]he answer is[:\s]+([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'=\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
        r'\$([+-]?\d+(?:,\d{3})*(?:\.\d+)?)',
    ]:
        m = re.search(pat, text)
        if m:
            return m.group(1).replace(',', '')

    # Last number
    numbers = re.findall(r'([+-]?\d+(?:,\d{3})*(?:\.\d+)?)', text)
    if numbers:
        return numbers[-1].replace(',', '')

    return text[:100]


def normalize_answer(answer):
    if not answer:
        return ""
    answer = str(answer).replace(',', '').strip()
    try:
        num = int(float(answer))
        return str(num)
    except (ValueError, TypeError):
        try:
            num = float(answer)
            return str(int(num)) if num == int(num) else str(num)
        except (ValueError, TypeError):
            return answer


def check_correct(predicted, ground_truth):
    pred = normalize_answer(extract_numerical_answer(predicted))
    gt = normalize_answer(ground_truth)
    if pred == gt:
        return True
    try:
        return float(pred) == float(gt)
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--output_prefix", type=str, default="./results/gsm8k_lora")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--modes", type=str, nargs='+', default=["text", "image", "mixed"],
                        choices=["text", "image", "mixed"])
    parser.add_argument("--pure_image", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)

    # 1. Load GSM8K test data
    print("Loading GSM8K test data from HuggingFace...")
    ds = load_dataset("openai/gsm8k", "main", split="test")
    samples = []
    for i, item in enumerate(ds):
        if args.num_samples and i >= args.num_samples:
            break
        # Extract numerical answer after ####
        parts = item["answer"].split("####")
        answer = parts[-1].strip().replace(',', '') if len(parts) >= 2 else ""
        samples.append({
            "idx": i,
            "question": item["question"],
            "answer": answer,
            "full_solution": item["answer"],
        })
    n = len(samples)
    print(f"  Loaded {n} samples")

    # 2. Render images if needed
    images = []
    if any(m in args.modes for m in ["image", "mixed"]):
        print("Rendering question images...")
        font_path = find_font()
        for s in samples:
            images.append(render_question_image(s["question"], font_path))
        print(f"  Rendered {len(images)} images")

    # 3. Load processor for chat template
    print(f"\nLoading processor: {args.base_model}")
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)

    # 4. Build prompts for each mode
    prompts = {}

    # Also render dummy images for text mode
    dummy_images = []
    if "text" in args.modes:
        print("Building text prompts (with dummy image, matching training format)...")
        text_inputs = []
        for s in samples:
            text_prompt = s["question"] + '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'
            dummy_img = make_dummy_image()
            dummy_images.append(dummy_img)
            # Training used: dummy 28x28 image + text prompt
            messages = [{"role": "user", "content": [
                {"type": "image", "image": dummy_img},
                {"type": "text", "text": text_prompt},
            ]}]
            formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            text_inputs.append({
                "prompt": formatted,
                "multi_modal_data": {"image": dummy_img},
            })
        prompts["text"] = text_inputs

    if "image" in args.modes:
        print("Building image prompts (with instruction text, matching training format)...")
        image_inputs = []
        for i, s in enumerate(samples):
            # Training used: rendered image + instruction text
            if args.pure_image:
                content = [{"type": "image", "image": images[i]}]
            else:
                content = [
                    {"type": "image", "image": images[i]},
                    {"type": "text", "text": IMAGE_INSTRUCTION},
                ]
            messages = [{"role": "user", "content": content}]
            formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs.append({
                "prompt": formatted,
                "multi_modal_data": {"image": images[i]},
            })
        prompts["image"] = image_inputs

    if "mixed" in args.modes:
        print("Building mixed prompts (image + full text, matching training format)...")
        mixed_inputs = []
        for i, s in enumerate(samples):
            text_prompt = s["question"] + '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'
            # Training used: rendered image + full text prompt
            messages = [{"role": "user", "content": [
                {"type": "image", "image": images[i]},
                {"type": "text", "text": text_prompt},
            ]}]
            formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            mixed_inputs.append({
                "prompt": formatted,
                "multi_modal_data": {"image": images[i]},
            })
        prompts["mixed"] = mixed_inputs

    # 5. Load vLLM with LoRA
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

    # 6. Run each mode
    for mode in args.modes:
        inputs = prompts[mode]
        print(f"\n{'='*60}")
        print(f"Mode: {mode} (n={n})")
        print(f"{'='*60}")

        t0 = time.time()
        outputs = llm.generate(inputs, sampling_params, lora_request=lora_request)
        elapsed = time.time() - t0
        print(f"  Inference: {elapsed:.1f}s ({elapsed/n:.2f}s/sample)")

        predictions = []
        correct_count = 0

        for i, output in enumerate(outputs):
            response = output.outputs[0].text.strip()
            fr = getattr(output.outputs[0], "finish_reason", None)
            is_correct = check_correct(response, samples[i]["answer"])
            if is_correct:
                correct_count += 1

            predictions.append(make_record(
                sample_idx=samples[i]["idx"],
                question=samples[i]["question"],
                ground_truth=samples[i]["answer"],
                parsed_response=extract_numerical_answer(response),
                raw_response=response,
                is_correct=is_correct,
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

        accuracy = correct_count / n
        print(f"\n  Accuracy: {accuracy:.1%} ({correct_count}/{n})")
        print(f"  Time: {elapsed:.1f}s")

        # Save results
        result = make_evaluated(
            benchmark="gsm8k", mode=mode,
            model_name=args.base_model,
            temperature=0.0, max_tokens=args.max_tokens,
            eval_mode="strict",
            records=predictions,
            extra_top={"lora_path": args.lora_path, "inference_time": elapsed},
        )

        output_file = f"{args.output_prefix}_{mode}_evaluated.json"
        with open(output_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  Saved: {output_file}")

    print("\nDone!")


if __name__ == "__main__":
    main()
