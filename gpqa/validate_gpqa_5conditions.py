"""
GPQA evaluation with 5 conditions using vLLM batch inference.

Conditions:
  1. Text:      pure text question
  2. Image:     question rendered as 1280x720 image
  3. Mixed:     image + full text question together
  4. OCR 2-pass: model extracts text from image, then reasons over extracted text
  5. OCR 1-pass: model does OCR + reasoning in single inference

Supports any vLLM-compatible model via llm.chat() API.
Optional LoRA adapter support.

Usage:
    # Baseline model
    python validate_gpqa_5conditions.py \
        --model Qwen/Qwen3-VL-8B-Instruct \
        --output ./gpqa_5cond_qwen3vl8b.json

    # With LoRA adapter
    python validate_gpqa_5conditions.py \
        --model Qwen/Qwen3-VL-8B-Instruct \
        --lora_path ./adapters/qwen3vl_gsm8k \
        --output ./gpqa_5cond_distill.json

    # Specific conditions only
    python validate_gpqa_5conditions.py \
        --model Qwen/Qwen3-VL-8B-Instruct \
        --conditions text image mixed \
        --output ./gpqa_3cond.json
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
import base64
import json
import re
import time
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from datasets import load_dataset
from vllm import LLM, SamplingParams

# ---------------------------------------------------------------------------
# Image rendering (1280x720, same as all other benchmarks)
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 1280, 720
FONT_SIZE = 48
MIN_FONT_SIZE = 14


def render_question_image(question: str, font_path: str) -> Image.Image:
    """Render GPQA question as 1280x720 image."""
    img = Image.new("RGB", (WIDTH, HEIGHT), color="white")
    draw = ImageDraw.Draw(img)

    margin = 50
    max_width = WIDTH - 2 * margin
    max_height = HEIGHT - 2 * margin

    font_size = FONT_SIZE

    while font_size >= MIN_FONT_SIZE:
        font = ImageFont.truetype(font_path, font_size)

        lines = []
        for paragraph in question.split("\n"):
            if not paragraph.strip():
                lines.append("")
                continue
            current_line = ""
            for word in paragraph.split():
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

        line_height = font_size + 8
        total_height = len(lines) * line_height

        if total_height <= max_height:
            break
        font_size -= 2

    line_height = font_size + 8
    actual_height = len(lines) * line_height
    current_y = max((HEIGHT - actual_height) // 2, margin)

    for line in lines:
        draw.text((margin, current_y), line, font=font, fill="black")
        current_y += line_height

    return img


def image_to_base64(img: Image.Image) -> str:
    """Convert PIL Image to base64 data URL."""
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

ANSWER_INSTRUCTION = (
    "\n\nChoose the correct answer (A, B, C, or D)."
    " Enclose only the letter within <answer> and </answer>."
    " Do not include any additional text inside the tags."
)


def extract_answer(text: str) -> str:
    """Extract letter answer from model response."""
    if not text:
        return ""
    match = re.search(r'<answer>\s*([A-Da-d])\s*</answer>', text)
    if match:
        return match.group(1).upper()
    # Fallback: curly braces format (used in OCR 1-pass)
    match = re.search(r'\{([A-Da-d])\}', text)
    if match:
        return match.group(1).upper()
    match = re.search(r'\b([A-D])\b', text[-50:])
    if match:
        return match.group(1).upper()
    for letter in ['D', 'C', 'B', 'A']:
        if letter in text[-20:]:
            return letter
    return ""


def normalize_answer(answer: str) -> str:
    return answer.strip().upper()


# ---------------------------------------------------------------------------
# OCR prompts (copied exactly from core/ocr/ocr_v2.py and ocr_v3.py)
# ---------------------------------------------------------------------------

# From core/ocr/ocr_v2.py:51-62
OCR_SYSTEM_PROMPT = (
    "You are an Optical Character Recognition (OCR) model. Your task is to "
    "extract all readable text from the provided image.\n\n"
    "Instructions:\n"
    "1. Identify and transcribe all visible text exactly as it appears, "
    "including numbers, punctuation, and symbols.\n"
    "2. Preserve line breaks and spacing whenever possible.\n"
    "3. For structured content (tables, forms, equations, lists), format "
    "using simple text notation:\n"
    "   - Tables: use tabs or | separators between columns\n"
    "   - Lists: use bullet points (-) or numbers\n"
    "   - Equations: reproduce mathematical symbols faithfully\n"
    "4. If a word or section is unclear, write [illegible] in its place.\n"
    "5. Do not interpret, summarize, or translate the text—transcribe it "
    "exactly as shown."
)

# From core/ocr/ocr_v3.py:76-88
OCR_V3_SYSTEM_PROMPT = (
    "You are an Optical Character Recognition (OCR) model and an expert at "
    "solving multiple choice questions. Your task involves two steps:\n"
    "1. Extract all readable text from the provided image, including the "
    "question, options, and any other content.\n"
    "2. Then treat the extracted content as a textual problem and solve it.\n\n"
    "OCR Instructions:\n"
    "- Identify and transcribe all visible text exactly as it appears, "
    "including numbers, punctuation, and symbols.\n"
    "- Preserve line breaks and spacing whenever possible.\n"
    "- For structured content (tables, forms, equations, lists), format "
    "using simple text notation.\n"
    "- If a word or section is unclear, write [illegible] in its place.\n"
    "- Do not interpret, summarize, or translate the text—transcribe it "
    "exactly as shown."
)

# From core/ocr/ocr_v3.py:92-96
OCR_V3_USER_PROMPT = (
    "Please first extract all text from this image using your OCR capability, "
    "then answer the multiple-choice question based on the extracted content. "
    "Provide your final answer choice (A, B, C, or D) in curly braces {}."
)


# ---------------------------------------------------------------------------
# Model-specific vLLM config
# ---------------------------------------------------------------------------

def get_model_config(model_id: str, use_lora: bool = False) -> dict:
    """Return vLLM constructor kwargs for a given model."""
    base = dict(
        model=model_id,
        dtype="bfloat16",
        trust_remote_code=True,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1},
    )

    model_lower = model_id.lower()

    if "pixtral" in model_lower or "mistral" in model_lower:
        base["tokenizer_mode"] = "mistral"
        base["max_model_len"] = 8192
    elif "internvl" in model_lower:
        # InternVL3 uses 9 tiles × 256 = 2304 visual tokens per image
        base["max_model_len"] = 8192
    elif "32b" in model_lower:
        base["max_model_len"] = 4096
    else:
        base["max_model_len"] = 4096

    if use_lora:
        base["enable_lora"] = True
        base["max_lora_rank"] = 64

    return base


# ---------------------------------------------------------------------------
# Condition runners
# ---------------------------------------------------------------------------

def run_condition(llm, condition_name, messages_list, sampling_params,
                  samples, lora_request=None):
    """Run a single condition and return results dict."""
    n = len(samples)
    print(f"\n{'='*60}")
    print(f"[{condition_name}] (n={n})")
    print(f"{'='*60}")

    t0 = time.time()
    outputs = llm.chat(
        messages=messages_list,
        sampling_params=sampling_params,
        lora_request=lora_request,
    )
    elapsed = time.time() - t0
    print(f"  Inference done in {elapsed:.1f}s ({elapsed/n:.2f}s/sample)")

    results = []
    correct_count = 0
    for i, output in enumerate(outputs):
        response = output.outputs[0].text.strip()
        pred = extract_answer(response)
        gt = samples[i]["ground_truth"]
        correct = pred == gt
        if correct:
            correct_count += 1
        results.append({
            "idx": samples[i]["idx"],
            "pred": pred,
            "ground_truth": gt,
            "correct": correct,
            "response": response,
        })
        status = "OK" if correct else "WRONG"
        print(f"  [{i:3d}] pred={pred} gt={gt} {status}")

    acc = correct_count / n
    print(f"  Accuracy: {acc:.1%} ({correct_count}/{n})")

    return {"accuracy": acc, "results": results, "time": elapsed}


def run_ocr_2pass(llm, model_name, image_b64s, samples, sampling_params,
                  ocr_sampling_params, lora_request=None):
    """Run OCR 2-pass: step 1 (extraction) then step 2 (reasoning)."""
    n = len(samples)
    condition_name = f"{model_name} + OCR_2pass"

    # --- Step 1: OCR extraction ---
    print(f"\n{'='*60}")
    print(f"[{condition_name}] Step 1: OCR extraction (n={n})")
    print(f"{'='*60}")

    ocr_messages_list = []
    for i in range(n):
        ocr_messages_list.append([
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_b64s[i]}},
                {"type": "text", "text": OCR_SYSTEM_PROMPT + "\n\nPlease extract all text from this image:"},
            ]}
        ])

    t0 = time.time()
    ocr_outputs = llm.chat(
        messages=ocr_messages_list,
        sampling_params=ocr_sampling_params,
        lora_request=lora_request,
    )
    step1_time = time.time() - t0
    print(f"  OCR extraction done in {step1_time:.1f}s ({step1_time/n:.2f}s/sample)")

    extracted_texts = []
    for i, output in enumerate(ocr_outputs):
        text = output.outputs[0].text.strip()
        extracted_texts.append(text)
        if not text:
            print(f"  WARNING: empty OCR extraction for sample {i}")

    # --- Step 2: Reasoning over extracted text (TEXT ONLY, no image) ---
    print(f"\n{'='*60}")
    print(f"[{condition_name}] Step 2: Reasoning (n={n})")
    print(f"{'='*60}")

    # From core/ocr/ocr_v2.py:189-195 — MCQ format
    reasoning_messages_list = []
    for i in range(n):
        reasoning_messages_list.append([
            {"role": "user", "content": [
                {"type": "text", "text": (
                    "Answer the following multiple choice question. "
                    "Respond with just the letter of the correct answer "
                    "(A, B, C, or D).\n\n"
                    f"{extracted_texts[i]}\n\n"
                    "Answer:"
                )},
            ]}
        ])

    t1 = time.time()
    reason_outputs = llm.chat(
        messages=reasoning_messages_list,
        sampling_params=sampling_params,
        lora_request=lora_request,
    )
    step2_time = time.time() - t1
    total_time = step1_time + step2_time
    print(f"  Reasoning done in {step2_time:.1f}s ({step2_time/n:.2f}s/sample)")
    print(f"  Total OCR 2-pass time: {total_time:.1f}s")

    results = []
    correct_count = 0
    for i, output in enumerate(reason_outputs):
        response = output.outputs[0].text.strip()
        pred = extract_answer(response)
        gt = samples[i]["ground_truth"]
        correct = pred == gt
        if correct:
            correct_count += 1
        results.append({
            "idx": samples[i]["idx"],
            "pred": pred,
            "ground_truth": gt,
            "correct": correct,
            "response": response,
            "extracted_text": extracted_texts[i],
        })
        status = "OK" if correct else "WRONG"
        print(f"  [{i:3d}] pred={pred} gt={gt} {status}")

    acc = correct_count / n
    print(f"  Accuracy: {acc:.1%} ({correct_count}/{n})")

    return {"accuracy": acc, "results": results, "time": total_time}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="GPQA evaluation with 5 conditions"
    )
    parser.add_argument("--model", type=str, required=True,
                        help="HuggingFace model ID")
    parser.add_argument("--lora_path", type=str, default=None,
                        help="Path to LoRA adapter (optional)")
    parser.add_argument("--font_path", type=str, default="fonts/NotoSansMath.otf")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max_tokens", type=int,
                        help="Generation limit (1024 by default, 4096 for OCR-1P)")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--dataset", type=str, default="ankner/gpqa")
    parser.add_argument("--conditions", nargs="+",
                        default=["text", "image", "mixed", "ocr_2pass", "ocr_1pass"],
                        choices=["text", "image", "mixed", "ocr_2pass", "ocr_1pass"],
                        help="Which conditions to run (default: all 5)")
    args = parser.parse_args()
    max_tokens = args.max_tokens if args.max_tokens is not None else 1024
    ocr_1pass_max_tokens = args.max_tokens if args.max_tokens is not None else 4096

    model_name = args.model.split("/")[-1]
    use_lora = args.lora_path is not None
    if use_lora:
        lora_name = os.path.basename(args.lora_path)
        display_name = f"{model_name}+{lora_name}"
    else:
        display_name = model_name

    print(f"Model: {args.model}")
    if use_lora:
        print(f"LoRA: {args.lora_path}")
    print(f"Conditions: {args.conditions}")
    print(f"Max tokens: {max_tokens} ({ocr_1pass_max_tokens} for OCR-1P)")
    print(f"Dataset: {args.dataset}")
    print(f"Output: {args.output}")

    # 1. Load dataset
    print(f"\nLoading GPQA from {args.dataset}...")
    try:
        ds = load_dataset(args.dataset, split="test")
    except ValueError:
        ds = load_dataset(args.dataset, split="train")
    n = len(ds)
    print(f"  Loaded {n} samples")

    samples = []
    for i in range(n):
        item = ds[i]
        gt = normalize_answer(item["answer"])
        samples.append({"question": item["question"], "ground_truth": gt, "idx": i})

    # 2. Pre-render images (needed for image/mixed/ocr conditions)
    need_images = any(c in args.conditions for c in
                      ["image", "mixed", "ocr_2pass", "ocr_1pass"])
    if need_images:
        print(f"\nPre-rendering {n} images (1280x720)...")
        t0 = time.time()
        image_b64s = []
        for s in samples:
            img = render_question_image(s["question"], args.font_path)
            image_b64s.append(image_to_base64(img))
        print(f"  Done in {time.time() - t0:.1f}s")
    else:
        image_b64s = []

    # 3. Build message lists for each condition
    print("Building messages...")

    text_messages = []
    image_messages = []
    mixed_messages = []
    ocr_1pass_messages = []

    for i, s in enumerate(samples):
        text_prompt = s["question"] + ANSWER_INSTRUCTION

        # Text: pure text, no image
        if "text" in args.conditions:
            text_messages.append([{"role": "user", "content": [
                {"type": "text", "text": text_prompt},
            ]}])

        # Image: rendered image only
        if "image" in args.conditions:
            image_messages.append([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_b64s[i]}},
            ]}])

        # Mixed: image + full question text
        if "mixed" in args.conditions:
            mixed_messages.append([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_b64s[i]}},
                {"type": "text", "text": text_prompt},
            ]}])

        # OCR 1-pass: image + combined OCR+reasoning system prompt
        if "ocr_1pass" in args.conditions:
            ocr_1pass_messages.append([
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": image_b64s[i]}},
                    {"type": "text", "text": OCR_V3_SYSTEM_PROMPT + "\n\n" + OCR_V3_USER_PROMPT},
                ]}
            ])

    ready = []
    if "text" in args.conditions:
        ready.append(f"{len(text_messages)} text")
    if "image" in args.conditions:
        ready.append(f"{len(image_messages)} image")
    if "mixed" in args.conditions:
        ready.append(f"{len(mixed_messages)} mixed")
    if "ocr_2pass" in args.conditions:
        ready.append(f"{n} ocr_2pass (2-step)")
    if "ocr_1pass" in args.conditions:
        ready.append(f"{len(ocr_1pass_messages)} ocr_1pass")
    print(f"  Ready: {' + '.join(ready)}")

    # 4. Load vLLM
    print(f"\nLoading vLLM: {args.model}")
    model_config = get_model_config(args.model, use_lora=use_lora)
    model_config["gpu_memory_utilization"] = args.gpu_memory
    model_config["max_num_seqs"] = args.batch_size
    if "ocr_1pass" in args.conditions:
        model_config["max_model_len"] = max(model_config["max_model_len"], 8192)
    llm = LLM(**model_config)

    sampling_params = SamplingParams(temperature=args.temperature, max_tokens=max_tokens)
    ocr_sampling_params = SamplingParams(temperature=0.1, max_tokens=max_tokens)

    lora_request = None
    if use_lora:
        from vllm.lora.request import LoRARequest
        lora_request = LoRARequest("finetuned", 1, args.lora_path)

    all_results = {}

    # 5. Run conditions
    if "text" in args.conditions:
        data = run_condition(
            llm, f"{display_name} + Text", text_messages,
            sampling_params, samples, lora_request,
        )
        all_results[f"{display_name} + Text"] = data

    if "image" in args.conditions:
        data = run_condition(
            llm, f"{display_name} + Image", image_messages,
            sampling_params, samples, lora_request,
        )
        all_results[f"{display_name} + Image"] = data

    if "mixed" in args.conditions:
        data = run_condition(
            llm, f"{display_name} + Mixed", mixed_messages,
            sampling_params, samples, lora_request,
        )
        all_results[f"{display_name} + Mixed"] = data

    if "ocr_2pass" in args.conditions:
        data = run_ocr_2pass(
            llm, display_name, image_b64s, samples,
            sampling_params, ocr_sampling_params, lora_request,
        )
        all_results[f"{display_name} + OCR_2pass"] = data

    if "ocr_1pass" in args.conditions:
        data = run_condition(
            llm, f"{display_name} + OCR_1pass", ocr_1pass_messages,
            SamplingParams(temperature=args.temperature, max_tokens=ocr_1pass_max_tokens),
            samples, lora_request,
        )
        all_results[f"{display_name} + OCR_1pass"] = data

    # 6. Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY — {display_name} (n={n})")
    print(f"{'='*60}")
    print(f"{'Condition':<45} {'Accuracy':>10} {'Correct':>10} {'Time':>10}")
    print(f"{'-'*75}")
    for name, data in all_results.items():
        c = sum(r["correct"] for r in data["results"])
        print(f"{name:<45} {data['accuracy']:>9.1%} {c:>7}/{n} {data['time']:>8.1f}s")

    total_time = sum(v["time"] for v in all_results.values())
    print(f"\nTotal time: {total_time:.1f}s ({total_time/60:.1f}min)")

    # 7. Save (full results, no truncation)
    output = {
        "model": args.model,
        "model_short": display_name,
        "dataset": args.dataset,
        "num_samples": n,
        "max_tokens": max_tokens,
        "ocr_1pass_max_tokens": ocr_1pass_max_tokens,
        "temperature": args.temperature,
        "batch_size": args.batch_size,
        "lora_path": args.lora_path,
        "conditions": args.conditions,
        "accuracy": {k: v["accuracy"] for k, v in all_results.items()},
        "timing": {k: v["time"] for k, v in all_results.items()},
        "per_sample": {k: v["results"] for k, v in all_results.items()},
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {args.output}")

    # Verify no truncation
    empty_count = 0
    for cond, data in all_results.items():
        empties = sum(1 for r in data["results"] if not r["response"])
        if empties:
            print(f"  WARNING: {empties} empty responses in {cond}")
            empty_count += empties
    if empty_count == 0:
        print("  All responses non-empty.")

    print("Done!")


if __name__ == "__main__":
    main()
