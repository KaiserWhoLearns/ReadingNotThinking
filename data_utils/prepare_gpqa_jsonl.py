#!/usr/bin/env python3
"""
Script to convert GPQA dataset from Hugging Face to JSONL format with image generation.
Follows the format used in prepare_arc_jsonl.py and prepare_gsm8k_jsonl.py.

GPQA questions contain heavy scientific notation (Greek letters, math symbols,
LaTeX-like notation). This script sanitizes text to avoid rendering errors.
"""

import os
import json
import re
import unicodedata
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image, ImageDraw, ImageFont


# Image parameters (matching other benchmarks)
WIDTH, HEIGHT = 1280, 720
FONT_SIZE = 48
MIN_FONT_SIZE = 14


# ---------------------------------------------------------------------------
# Unicode sanitization for clean PIL rendering
# ---------------------------------------------------------------------------

# SMP Mathematical Alphanumeric Symbols → ASCII equivalents
_MATH_ALPHA_RANGES = [
    # Bold
    (0x1D400, 0x1D419, ord('A')),  # Bold A-Z
    (0x1D41A, 0x1D433, ord('a')),  # Bold a-z
    (0x1D7CE, 0x1D7D7, ord('0')),  # Bold 0-9
    # Italic
    (0x1D434, 0x1D44D, ord('A')),  # Italic A-Z
    (0x1D44E, 0x1D467, ord('a')),  # Italic a-z
    # Bold Italic
    (0x1D468, 0x1D481, ord('A')),
    (0x1D482, 0x1D49B, ord('a')),
    # Sans-Serif
    (0x1D5A0, 0x1D5B9, ord('A')),
    (0x1D5BA, 0x1D5D3, ord('a')),
    (0x1D7E2, 0x1D7EB, ord('0')),
    # Sans-Serif Bold
    (0x1D5D4, 0x1D5ED, ord('A')),
    (0x1D5EE, 0x1D607, ord('a')),
    (0x1D7EC, 0x1D7F5, ord('0')),
    # Sans-Serif Italic
    (0x1D608, 0x1D621, ord('A')),
    (0x1D622, 0x1D63B, ord('a')),
    # Monospace
    (0x1D670, 0x1D689, ord('A')),
    (0x1D68A, 0x1D6A3, ord('a')),
    (0x1D7F6, 0x1D7FF, ord('0')),
]

# Direct character replacements
_CHAR_REPLACEMENTS = {
    '\u2011': '-',      # Non-breaking hyphen
    '\u2012': '-',      # Figure dash
    '\u2013': '-',      # En dash
    '\u2014': '-',      # Em dash
    '\u2018': "'",      # Left single quote
    '\u2019': "'",      # Right single quote
    '\u201C': '"',      # Left double quote
    '\u201D': '"',      # Right double quote
    '\u2028': '\n',     # Line separator
    '\u2029': '\n',     # Paragraph separator
    '\u00A0': ' ',      # Non-breaking space
    '\u202F': ' ',      # Narrow non-breaking space
    '\u2026': '...',    # Ellipsis
}


def sanitize_text(text):
    """Replace problematic Unicode characters with safe equivalents for PIL rendering."""
    result = []
    for ch in text:
        # Check direct replacements first
        if ch in _CHAR_REPLACEMENTS:
            result.append(_CHAR_REPLACEMENTS[ch])
            continue

        cp = ord(ch)

        # Check SMP mathematical alphanumeric ranges
        replaced = False
        for start, end, base in _MATH_ALPHA_RANGES:
            if start <= cp <= end:
                result.append(chr(base + (cp - start)))
                replaced = True
                break

        if not replaced:
            result.append(ch)

    return ''.join(result)


# ---------------------------------------------------------------------------
# Question/Choices parsing
# ---------------------------------------------------------------------------

def parse_gpqa_question(raw_question):
    """Parse GPQA question text into question body and choices list.

    Returns:
        (question_body, choices_list, choice_labels)
        where choices_list is e.g. ["antisense", "polyA tail", ...] and
        choice_labels is e.g. ["A", "B", "C", "D"]
    """
    # Split on "Choices:" line
    parts = re.split(r'\nChoices:\s*\n', raw_question, maxsplit=1)
    if len(parts) == 2:
        question_body = parts[0].strip()
        choices_text = parts[1].strip()
    else:
        # Fallback: try to find (A): pattern
        match = re.search(r'\n\(A\)[:\s]', raw_question)
        if match:
            question_body = raw_question[:match.start()].strip()
            choices_text = raw_question[match.start():].strip()
        else:
            return raw_question.strip(), [], []

    # Parse individual choices: (A): ..., (B): ..., etc.
    choice_pattern = re.compile(r'\(([A-E])\)[:\s]\s*(.*?)(?=\n\([A-E]\)[:\s]|\Z)', re.DOTALL)
    matches = choice_pattern.findall(choices_text)

    labels = [m[0] for m in matches]
    choices = [m[1].strip() for m in matches]

    return question_body, choices, labels


# ---------------------------------------------------------------------------
# Image rendering
# ---------------------------------------------------------------------------

def create_question_with_choices_image(question_text, choices, choice_labels,
                                       font_path, output_path,
                                       bg_color="white", text_color="black"):
    """Create image containing question and choices with adaptive layout.
    Handles paragraph breaks in the question text."""

    instruction = '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'

    img = Image.new("RGB", (WIDTH, HEIGHT), color=bg_color)
    draw = ImageDraw.Draw(img)

    margin = 50
    max_width = WIDTH - 2 * margin
    max_height = HEIGHT - 2 * margin

    font_size = FONT_SIZE

    while font_size >= MIN_FONT_SIZE:
        font = ImageFont.truetype(font_path, font_size)

        # Process question text with paragraph awareness
        full_question = question_text + instruction
        question_lines = _wrap_text_paragraphs(draw, full_question, font, max_width)

        # Process choices
        choice_lines = []
        for i, choice in enumerate(choices):
            label = choice_labels[i] if i < len(choice_labels) else chr(ord('A') + i)
            choice_text = f"{label}. {choice}"
            bbox = draw.textbbox((0, 0), choice_text, font=font)
            if bbox[2] - bbox[0] > max_width:
                # Choice needs wrapping
                choice_words = choice.split()
                choice_line = f"{label}. "
                for word in choice_words:
                    test_choice = choice_line + word + " "
                    bbox = draw.textbbox((0, 0), test_choice, font=font)
                    if bbox[2] - bbox[0] > max_width and len(choice_line) > 3:
                        choice_lines.append(choice_line.strip())
                        choice_line = "   " + word + " "
                    else:
                        choice_line = test_choice
                if choice_line.strip():
                    choice_lines.append(choice_line.strip())
            else:
                choice_lines.append(choice_text)

        line_height = font_size + 8
        gap = 20
        question_height = len(question_lines) * line_height
        choices_height = len(choice_lines) * line_height
        total_height = question_height + gap + choices_height

        if total_height <= max_height:
            break
        font_size -= 2

    # Truncate if still too large
    if total_height > max_height:
        available = max_height - gap
        q_max = max(1, int(available * 0.6 // line_height))
        c_max = max(1, int(available * 0.4 // line_height))
        if len(question_lines) > q_max:
            question_lines = question_lines[:q_max]
            question_lines[-1] += "..."
        if len(choice_lines) > c_max:
            choice_lines = choice_lines[:c_max]

    # Recalculate positions
    actual_q_height = len(question_lines) * line_height
    actual_c_height = len(choice_lines) * line_height
    actual_total = actual_q_height + gap + actual_c_height
    start_y = max((HEIGHT - actual_total) // 2, margin)

    # Draw question (centered)
    current_y = start_y
    for line in question_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_width = bbox[2] - bbox[0]
        x = (WIDTH - line_width) // 2
        draw.text((x, current_y), line, font=font, fill=text_color)
        current_y += line_height

    current_y += gap

    # Draw choices (left-aligned)
    for choice_line in choice_lines:
        draw.text((margin, current_y), choice_line, font=font, fill=text_color)
        current_y += line_height

    img.save(output_path)


def _wrap_text_paragraphs(draw, text, font, max_width):
    """Word-wrap text preserving paragraph breaks (newlines)."""
    lines = []
    for paragraph in text.split("\n"):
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
                    # Single word too long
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
    return lines


# ---------------------------------------------------------------------------
# Dataset processing
# ---------------------------------------------------------------------------

def _process_gpqa(output_dir, save_images, font_path, bg_color, text_color,
                  dataset_name, sample_size):
    """Process GPQA dataset: create JSONL + images."""

    images_dir = os.path.join(output_dir, "gpqa_test_images") if save_images else None

    if save_images and images_dir:
        os.makedirs(images_dir, exist_ok=True)

    print(f"Loading GPQA from {dataset_name}...")
    try:
        ds = load_dataset(dataset_name, split="test")
    except ValueError:
        ds = load_dataset(dataset_name, split="train")

    print(f"Loaded {len(ds)} samples")

    if sample_size and sample_size < len(ds):
        import random
        indices = random.sample(range(len(ds)), sample_size)
        sampled_data = [ds[i] for i in sorted(indices)]
    else:
        sampled_data = list(ds)

    output_file = os.path.join(output_dir, "gpqa_test.jsonl")
    processed_items = []
    failed_images = 0

    with open(output_file, "w", encoding="utf-8") as f:
        for idx, item in enumerate(tqdm(sampled_data, desc="Processing GPQA")):
            raw_question = item["question"]
            gt_letter = item["answer"].strip().upper()

            # Sanitize for rendering
            clean_question = sanitize_text(raw_question)

            # Parse into question body + choices
            question_body, choices, choice_labels = parse_gpqa_question(clean_question)

            # Answer index
            if gt_letter in choice_labels:
                answer_idx = choice_labels.index(gt_letter)
            else:
                answer_idx = ord(gt_letter) - ord('A')

            # Build ocr_gold (full text as it appears on image)
            ocr_gold = question_body
            if choices:
                ocr_gold += "\nChoices:"
                for i, c in enumerate(choices):
                    label = choice_labels[i] if i < len(choice_labels) else chr(ord('A') + i)
                    ocr_gold += f"\n{label}. {c}"
            ocr_gold += '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'

            jsonl_item = {
                "question": question_body,
                "choices": choices,
                "answer": answer_idx,
                "answer_key": gt_letter,
                "index": idx,
                "ocr_gold": ocr_gold,
            }

            if save_images:
                try:
                    image_filename = f"question_{idx:04d}.png"
                    image_path = os.path.join(images_dir, image_filename)
                    create_question_with_choices_image(
                        question_body, choices, choice_labels,
                        font_path, image_path, bg_color, text_color,
                    )
                    jsonl_item["image_path"] = image_filename
                except Exception as e:
                    print(f"\nError generating image for item {idx}: {e}")
                    failed_images += 1
                    jsonl_item["image_path"] = None
            else:
                jsonl_item["image_path"] = None

            f.write(json.dumps(jsonl_item, ensure_ascii=False) + "\n")
            processed_items.append(jsonl_item)

    # Save metadata.json
    if save_images:
        metadata_file = os.path.join(images_dir, "metadata.json")
        metadata_items = []
        for item in processed_items:
            if item.get("image_path"):
                metadata_items.append({
                    "question": item["question"],
                    "choices": item["choices"],
                    "answer": item["answer"],
                    "answer_key": item["answer_key"],
                    "index": item["index"],
                    "ocr_gold": item["ocr_gold"],
                })
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata_items, f, indent=2, ensure_ascii=False)

        print(f"\nMetadata saved to: {metadata_file}")
        if failed_images > 0:
            print(f"Warning: {failed_images} images failed to generate")

    # Save summary
    summary = {
        "dataset": "gpqa",
        "split": "test",
        "total_questions": len(processed_items),
        "output_file": output_file,
        "images_directory": images_dir,
        "items_with_images": sum(1 for i in processed_items if i.get("image_path")) if save_images else 0,
        "failed_images": failed_images if save_images else 0,
    }
    summary_file = os.path.join(output_dir, "gpqa_test_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nDataset saved to: {output_file}")
    print(f"Total samples: {len(processed_items)}")
    if save_images:
        print(f"Images directory: {images_dir}")


def convert_gpqa_to_jsonl(output_dir, sample_size=None, save_images=True,
                          font_path=None, ablation=None, dataset_name="ankner/gpqa"):
    """Convert GPQA dataset to JSONL format with optional image generation."""

    if ablation == "typeface":
        font_configs = [
            {"path": "fonts/DejaVuSansMono.ttf", "name": "DejaVuSansMono"},
            {"path": "fonts/Priestacy.otf", "name": "Priestacy"},
        ]
        for fc in font_configs:
            abl_dir = f"data/ablation_data/typeface/{fc['name']}"
            os.makedirs(abl_dir, exist_ok=True)
            if save_images:
                os.makedirs(os.path.join(abl_dir, "gpqa_test_images"), exist_ok=True)
            _process_gpqa(abl_dir, save_images, fc["path"],
                          "white", "black", dataset_name, sample_size)
        return
    elif ablation == "color":
        output_dir = "data/ablation_data/color"
        bg_color, text_color = "black", "white"
    else:
        bg_color, text_color = "white", "black"

    os.makedirs(output_dir, exist_ok=True)

    if save_images:
        if not font_path:
            raise ValueError("font_path is required when save_images=True")
        if not os.path.exists(font_path):
            raise FileNotFoundError(f"Font file not found: {font_path}")

    _process_gpqa(output_dir, save_images, font_path,
                  bg_color, text_color, dataset_name, sample_size)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert GPQA dataset to JSONL format with image generation"
    )
    parser.add_argument("--output_dir", type=str, default="../data/gpqa",
                        help="Output directory for JSONL files and images")
    parser.add_argument("--font_path", type=str,
                        help="Path to font file (default: fonts/NotoSansMath.otf)")
    parser.add_argument("--no_images", action="store_true",
                        help="Skip image generation")
    parser.add_argument("--sample_size", type=int,
                        help="Number of samples to process (default: all)")
    parser.add_argument("--dataset", type=str, default="ankner/gpqa",
                        help="HuggingFace dataset name")
    parser.add_argument("--ablation", type=str, choices=["typeface", "color"],
                        help="Ablation mode")

    args = parser.parse_args()

    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.abspath(args.output_dir)

    if not args.no_images and not args.font_path:
        # Try NotoSansMath first (best for GPQA's scientific content)
        candidates = [
            "fonts/NotoSansMath.otf",
            os.path.join(os.path.dirname(__file__), "..", "fonts", "NotoSansMath.otf"),
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        for fp in candidates:
            if os.path.exists(fp):
                args.font_path = fp
                print(f"Using font: {fp}")
                break

        if not args.font_path:
            print("Error: --font_path is required. Use --no_images to skip.")
            return

    if not args.no_images and not os.path.exists(args.font_path):
        print(f"Error: Font file not found: {args.font_path}")
        return

    print(f"{'='*60}")
    print(f"Processing GPQA")
    print(f"{'='*60}")

    convert_gpqa_to_jsonl(
        output_dir=args.output_dir,
        sample_size=args.sample_size,
        save_images=not args.no_images,
        font_path=args.font_path if not args.no_images else None,
        ablation=args.ablation,
        dataset_name=args.dataset,
    )

    print(f"\nDone!")


if __name__ == "__main__":
    main()
