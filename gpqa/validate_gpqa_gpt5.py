"""
GPQA evaluation using GPT-5.2 via OpenAI API with concurrent calls.

Runs text and image conditions on GPQA (ankner/gpqa, 448 MCQ samples).
Uses ThreadPoolExecutor for parallel API calls (much faster than sequential).

Usage:
    export OPENAI_API_KEY=sk-...
    python validate_gpqa_gpt5.py --output gpqa_full_gpt5.json
"""

import argparse
import base64
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from datasets import load_dataset

# ---------------------------------------------------------------------------
# Image rendering (1280x720)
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
# OpenAI API call with retry (thread-safe)
# ---------------------------------------------------------------------------

def call_gpt5(client, model: str, messages: list, max_retries: int = 5,
              max_tokens: int = 16384) -> str:
    """Call OpenAI API with retry logic."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_completion_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            if content is None:
                # GPT-5 may use extended thinking; check finish_reason
                finish = response.choices[0].finish_reason
                print(f"    WARNING: content=None, finish_reason={finish}",
                      flush=True)
                return ""
            return content.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt + 1
                time.sleep(wait)
            else:
                print(f"    API error after {max_retries} attempts: {e}",
                      flush=True)
                return ""


# ---------------------------------------------------------------------------
# Concurrent evaluation
# ---------------------------------------------------------------------------

def evaluate_condition_concurrent(client, model, samples, build_messages_fn,
                                  condition_name, max_workers=20,
                                  max_tokens=2048):
    """Run a condition with concurrent API calls."""
    n = len(samples)
    print(f"\n{'='*60}", flush=True)
    print(f"[{model}] {condition_name} (n={n}, workers={max_workers})",
          flush=True)
    print(f"{'='*60}", flush=True)

    results = [None] * n
    correct_count = 0
    completed = 0
    t0 = time.time()

    def process_sample(i):
        s = samples[i]
        messages = build_messages_fn(i, s)
        response = call_gpt5(client, model, messages, max_tokens=max_tokens)
        pred = extract_answer(response)
        gt = s["ground_truth"]
        correct = pred == gt
        return i, pred, gt, correct, response

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_sample, i): i for i in range(n)}

        for future in as_completed(futures):
            i, pred, gt, correct, response = future.result()
            results[i] = {
                "idx": samples[i]["idx"],
                "pred": pred,
                "ground_truth": gt,
                "correct": correct,
                "response": response,
            }
            if correct:
                correct_count += 1
            completed += 1
            status = "OK" if correct else "WRONG"
            elapsed = time.time() - t0
            print(f"  [{completed:3d}/{n}] idx={samples[i]['idx']:3d} "
                  f"pred={pred} gt={gt} {status}  ({elapsed:.0f}s)",
                  flush=True)

    total_time = time.time() - t0
    acc = correct_count / n
    print(f"  Accuracy: {acc:.1%} ({correct_count}/{n})", flush=True)
    print(f"  Time: {total_time:.1f}s ({total_time/n:.2f}s/sample)", flush=True)

    return {
        "accuracy": acc,
        "results": results,
        "time": total_time,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt-5")
    parser.add_argument("--font_path", type=str,
                        default="fonts/NotoSansMath.otf")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="ankner/gpqa")
    parser.add_argument("--max_workers", type=int, default=20,
                        help="Number of concurrent API calls")
    parser.add_argument("--max_tokens", type=int, default=16384)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY environment variable")

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    model_name = args.model

    # 1. Load dataset
    print(f"Loading GPQA from {args.dataset}...", flush=True)
    try:
        ds = load_dataset(args.dataset, split="test")
    except ValueError:
        ds = load_dataset(args.dataset, split="train")
    n = len(ds)
    print(f"  Loaded {n} samples", flush=True)

    samples = []
    for i in range(n):
        item = ds[i]
        gt = normalize_answer(item["answer"])
        samples.append({
            "question": item["question"],
            "ground_truth": gt,
            "idx": i,
        })

    # 2. Pre-render images
    print(f"\nPre-rendering {n} images (1280x720)...", flush=True)
    t0 = time.time()
    image_b64s = []
    for s in samples:
        img = render_question_image(s["question"], args.font_path)
        image_b64s.append(image_to_base64(img))
    print(f"  Done in {time.time() - t0:.1f}s", flush=True)

    all_results = {}

    # 3. Text condition (concurrent)
    def build_text_messages(i, s):
        text_prompt = s["question"] + ANSWER_INSTRUCTION
        return [{"role": "user", "content": [
            {"type": "text", "text": text_prompt},
        ]}]

    text_data = evaluate_condition_concurrent(
        client, model_name, samples, build_text_messages,
        "Text", max_workers=args.max_workers, max_tokens=args.max_tokens,
    )
    all_results[f"{model_name} + Text"] = text_data

    # Save checkpoint after text condition
    checkpoint = {
        "model": args.model,
        "model_short": model_name,
        "dataset": args.dataset,
        "num_samples": n,
        "status": "text_done",
        "accuracy": {k: v["accuracy"] for k, v in all_results.items()},
        "timing": {k: v["time"] for k, v in all_results.items()},
        "per_sample": {k: v["results"] for k, v in all_results.items()},
    }
    with open(args.output + ".partial", "w") as f:
        json.dump(checkpoint, f, indent=2)
    print(f"\nCheckpoint saved to {args.output}.partial", flush=True)

    # 4. Image condition (concurrent)
    def build_image_messages(i, s):
        return [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_b64s[i]}},
            {"type": "text", "text": (
                "Answer the question shown in the image."
                + ANSWER_INSTRUCTION
            )},
        ]}]

    image_data = evaluate_condition_concurrent(
        client, model_name, samples, build_image_messages,
        "Image", max_workers=args.max_workers, max_tokens=args.max_tokens,
    )
    all_results[f"{model_name} + Image"] = image_data

    # 5. Summary
    text_acc = all_results[f"{model_name} + Text"]["accuracy"]
    image_acc = all_results[f"{model_name} + Image"]["accuracy"]

    print(f"\n{'='*60}", flush=True)
    print(f"SUMMARY — {model_name} (n={n})", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"{'Condition':<35} {'Accuracy':>10} {'Correct':>10} {'Time':>10}",
          flush=True)
    print(f"{'-'*65}", flush=True)
    for name, data in all_results.items():
        c = sum(r["correct"] for r in data["results"])
        print(f"{name:<35} {data['accuracy']:>9.1%} {c:>7}/{n} "
              f"{data['time']:>8.1f}s", flush=True)

    print(f"\nImage vs Text gap: {image_acc - text_acc:+.1%}", flush=True)

    # 6. Save final
    output = {
        "model": args.model,
        "model_short": model_name,
        "dataset": args.dataset,
        "num_samples": n,
        "accuracy": {k: v["accuracy"] for k, v in all_results.items()},
        "timing": {k: v["time"] for k, v in all_results.items()},
        "per_sample": {k: v["results"] for k, v in all_results.items()},
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {args.output}", flush=True)

    # Clean up partial
    partial = args.output + ".partial"
    if os.path.exists(partial):
        os.remove(partial)

    print("Done!", flush=True)


if __name__ == "__main__":
    main()
