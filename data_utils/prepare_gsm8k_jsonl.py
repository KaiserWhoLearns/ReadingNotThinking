#!/usr/bin/env python3
"""
Script to convert GSM8K dataset from Hugging Face to JSONL format.
This follows the format used in prepare_mmlu_jsonl.py and prepare_mathvista_jsonl.py
"""

import os
import json
import re
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image, ImageDraw, ImageFont


# Image parameters (following MMLU format)
WIDTH, HEIGHT = 1280, 720
FONT_SIZE = 80
MIN_FONT_SIZE = 8  # Allow very small fonts to avoid truncation


def extract_answer(answer_text):
    """
    Extract the numerical answer from the GSM8K answer field.
    The answer field contains the solution steps followed by #### and the final answer.

    Args:
        answer_text: The full answer text from GSM8K

    Returns:
        The numerical answer after ####
    """
    if not answer_text:
        return None

    # Split by #### and get the last part
    parts = answer_text.split('####')
    if len(parts) < 2:
        return None

    # Get the answer part (after ####) and strip whitespace
    answer = parts[-1].strip()

    # Remove commas from numbers (e.g., "1,000" -> "1000")
    answer = answer.replace(',', '')

    return answer


def create_question_image(question_text, font_path, output_path, bg_color="white", text_color="black", no_instruction=False):
    """Create an image containing the question text with adaptive layout"""

    if not no_instruction:
        question_text += '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'

    img = Image.new("RGB", (WIDTH, HEIGHT), color=bg_color)
    draw = ImageDraw.Draw(img)

    margin = 50
    max_width = WIDTH - 2 * margin
    max_height = HEIGHT - 2 * margin

    # Dynamically adjust font size - use smaller fonts to avoid truncation
    font_size = FONT_SIZE
    min_font_size = MIN_FONT_SIZE

    while font_size >= min_font_size:
        font = ImageFont.truetype(font_path, font_size)

        # Process question text
        question_lines = []
        words = question_text.split()
        current_line = ""

        for word in words:
            test_line = current_line + (" " if current_line else "") + word
            bbox = draw.textbbox((0, 0), test_line, font=font)
            text_width = bbox[2] - bbox[0]

            if text_width > max_width:
                if current_line:
                    question_lines.append(current_line)
                    current_line = word
                else:
                    # Word is too long, split it
                    if len(word) > 30:
                        mid = len(word) // 2
                        question_lines.append(word[:mid] + "-")
                        current_line = word[mid:]
                    else:
                        question_lines.append(word)
                        current_line = ""
            else:
                current_line = test_line

        if current_line:
            question_lines.append(current_line)

        # Calculate total height
        line_height = font_size + 12
        total_height = len(question_lines) * line_height

        # Check if it fits
        if total_height <= max_height:
            break

        font_size -= 4

    # Note: With MIN_FONT_SIZE=8, text should always fit without truncation.
    # If it still doesn't fit at min font size, we log a warning but don't truncate.
    if total_height > max_height:
        import sys
        print(f"Warning: Text may be very small (font_size={min_font_size}) for question: {question_text[:50]}...", file=sys.stderr)

    # Recalculate actual height and starting position
    actual_height = len(question_lines) * line_height
    start_y = (HEIGHT - actual_height) // 2

    # Draw question
    current_y = start_y
    for line in question_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_width = bbox[2] - bbox[0]
        x = (WIDTH - line_width) // 2  # Center the text
        draw.text((x, current_y), line, font=font, fill=text_color)
        current_y += line_height

    # Save image
    img.save(output_path)


def _process_gsm8k_for_font(output_dir, split, sample_size, save_images, font_path, bg_color, text_color, no_instruction=False):
    """Helper function to process GSM8K dataset for a specific font."""
    if no_instruction:
        images_dir = os.path.join(output_dir, f"gsm8k_{split}_images_no_instruction") if save_images else None
    else:
        images_dir = os.path.join(output_dir, f"gsm8k_{split}_images") if save_images else None

    print(f"Loading GSM8K dataset (split: {split}) for font: {os.path.basename(font_path)}...")

    # Load dataset from Hugging Face
    try:
        dataset = load_dataset("openai/gsm8k", "main", split=split)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise

    print(f"Loaded {len(dataset)} samples from {split} split")

    # Add index to each item
    dataset = dataset.map(lambda example, idx: {"index": idx}, with_indices=True)

    # Sample if requested
    if sample_size and sample_size < len(dataset):
        import random
        indices = random.sample(range(len(dataset)), sample_size)
        sampled_data = [dataset[i] for i in indices]
    else:
        sampled_data = list(dataset)

    # Save to JSONL
    output_file = os.path.join(output_dir, f"gsm8k_{split}.jsonl")
    processed_items = []
    failed_images = 0

    with open(output_file, "w", encoding="utf-8") as f:
        for item in tqdm(sampled_data, desc=f"Processing {split} split with {os.path.basename(font_path)}"):
            # Extract the numerical answer from after ####
            answer = extract_answer(item["answer"])

            # Create ocr_gold - the text that will be rendered into the image
            ocr_gold_text = item["question"]
            if not no_instruction:
                ocr_gold_text += '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'

            jsonl_item = {
                "question": item["question"],
                "answer": answer,
                "full_solution": item["answer"],
                "index": item["index"],
                "ocr_gold": ocr_gold_text
            }

            # Generate image if requested
            if save_images:
                try:
                    image_filename = f"question_{item['index']:04d}.png"
                    image_path = os.path.join(images_dir, image_filename)
                    create_question_image(item["question"], font_path, image_path, bg_color, text_color, no_instruction)
                    jsonl_item["image_path"] = image_filename
                except Exception as e:
                    print(f"\nError generating image for item {item['index']}: {e}")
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
                    "answer": item["answer"],
                    "full_solution": item["full_solution"],
                    "index": item["index"],
                    "image_path": item["image_path"]
                })

        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata_items, f, ensure_ascii=False, indent=2)

        print(f"\nMetadata saved to: {metadata_file}")
        if failed_images > 0:
            print(f"Warning: {failed_images} images failed to generate")

    print(f"\nDataset saved to: {output_file}")
    print(f"Total samples: {len(processed_items)}")
    if save_images:
        print(f"Images directory: {images_dir}")


def convert_gsm8k_to_jsonl(output_dir, split='test', sample_size=None, save_images=True, font_path=None, ablation=None, no_instruction=False):
    """
    Convert GSM8K dataset to JSONL format with optional image generation.

    Args:
        output_dir: Directory to save JSONL files and images
        split: Dataset split to use ('train' or 'test')
        sample_size: Number of samples to process (None for all)
        save_images: Whether to generate images with questions
        font_path: Path to font file for image generation (required if save_images=True)
        ablation: Ablation mode ('typeface' or 'color' for ablation studies)
        no_instruction: If True, omit the instruction text from images
    """
    # Handle ablation mode
    if ablation == "typeface":
        # For typeface ablation, create separate directories for each font
        font_configs = [
            {"path": "fonts/DejaVuSansMono.ttf", "name": "DejaVuSansMono"},
            {"path": "fonts/Priestacy.otf", "name": "Priestacy"}
        ]
    elif ablation == "color":
        # For color ablation, use inverted colors and save to ablation directory
        output_dir = "data/ablation_data/color"
        bg_color = "black"
        text_color = "white"
    else:
        bg_color = "white"
        text_color = "black"

    # For typeface ablation, process each font separately
    if ablation == "typeface":
        for font_config in font_configs:
            font_output_dir = f"data/ablation_data/typeface/{font_config['name']}"
            os.makedirs(font_output_dir, exist_ok=True)

            if save_images:
                if no_instruction:
                    images_dir = os.path.join(font_output_dir, f"gsm8k_{split}_images_no_instruction")
                else:
                    images_dir = os.path.join(font_output_dir, f"gsm8k_{split}_images")
                os.makedirs(images_dir, exist_ok=True)

            # Process dataset for this specific font
            _process_gsm8k_for_font(font_output_dir, split, sample_size, save_images,
                                   font_config['path'], bg_color="white", text_color="black", no_instruction=no_instruction)
        return  # Early return after processing all fonts

    # For non-typeface ablation, continue with normal processing
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Create images directory if needed
    if save_images:
        if not font_path:
            raise ValueError("font_path is required when save_images=True")
        if not os.path.exists(font_path):
            raise FileNotFoundError(f"Font file not found: {font_path}")

        if no_instruction:
            images_dir = os.path.join(output_dir, f"gsm8k_{split}_images_no_instruction")
        else:
            images_dir = os.path.join(output_dir, f"gsm8k_{split}_images")
        os.makedirs(images_dir, exist_ok=True)

    print(f"Loading GSM8K dataset (split: {split})...")

    # Load dataset from Hugging Face
    try:
        dataset = load_dataset("openai/gsm8k", "main", split=split)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise

    print(f"Loaded {len(dataset)} samples from {split} split")

    # Add index to each item
    dataset = dataset.map(lambda example, idx: {"index": idx}, with_indices=True)

    # Sample if requested
    if sample_size and sample_size < len(dataset):
        import random
        indices = random.sample(range(len(dataset)), sample_size)
        sampled_data = [dataset[i] for i in indices]
    else:
        sampled_data = list(dataset)

    # Save to JSONL
    output_file = os.path.join(output_dir, f"gsm8k_{split}.jsonl")
    processed_items = []
    failed_images = 0

    with open(output_file, "w", encoding="utf-8") as f:
        for item in tqdm(sampled_data, desc=f"Processing {split} split"):
            # Extract the numerical answer from after ####
            answer = extract_answer(item["answer"])

            # Create ocr_gold - the text that will be rendered into the image
            # Include the question and the instruction (if not no_instruction)
            ocr_gold_text = item["question"]
            if not no_instruction:
                ocr_gold_text += '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'

            jsonl_item = {
                "question": item["question"],
                "answer": answer,  # The numerical answer after ####
                "full_solution": item["answer"],  # Keep the full solution with steps
                "index": item["index"],
                "ocr_gold": ocr_gold_text
            }

            # Generate image if requested
            if save_images:
                try:
                    image_filename = f"question_{item['index']:04d}.png"
                    image_path = os.path.join(images_dir, image_filename)
                    create_question_image(item["question"], font_path, image_path, bg_color, text_color, no_instruction)
                    jsonl_item["image_path"] = image_filename
                except Exception as e:
                    print(f"\nError generating image for item {item['index']}: {e}")
                    failed_images += 1
                    jsonl_item["image_path"] = None
            else:
                jsonl_item["image_path"] = None

            f.write(json.dumps(jsonl_item, ensure_ascii=False) + "\n")
            processed_items.append(jsonl_item)

    # Save metadata.json for image directory (similar to MMLU format)
    if save_images:
        metadata_file = os.path.join(images_dir, "metadata.json")
        metadata_items = []
        for item in processed_items:
            if item.get("image_path"):
                metadata_items.append({
                    "question": item["question"],
                    "answer": item["answer"],
                    "full_solution": item["full_solution"],
                    "index": item["index"],
                    "ocr_gold": item.get("ocr_gold"),  # Include OCR gold text for training
                    "image_path": item.get("image_path")  # Include image_path for consistency
                })

        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata_items, f, indent=2, ensure_ascii=False)

    # Save processing summary
    summary = {
        "dataset": "gsm8k",
        "split": split,
        "total_questions": len(processed_items),
        "output_file": output_file,
        "images_directory": images_dir if save_images else None,
        "items_with_images": sum(1 for item in processed_items if item.get("image_path")) if save_images else 0,
        "failed_images": failed_images if save_images else 0
    }

    summary_file = os.path.join(output_dir, f"gsm8k_{split}_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Processing completed!")
    print(f"  - Processed {len(processed_items)} items")
    print(f"  - Output JSONL: {output_file}")
    if save_images:
        print(f"  - Images saved to: {images_dir}")
        print(f"  - Items with images: {summary['items_with_images']}")
        print(f"  - Failed images: {failed_images}")
    print(f"  - Summary saved to: {summary_file}")

    return processed_items


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Convert GSM8K dataset to JSONL format with image generation")
    parser.add_argument("--output_dir", type=str, default="../data/gsm8k",
                        help="Output directory for JSONL files and images")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "test"],
                        help="Dataset split to use")
    parser.add_argument("--sample_size", type=int,
                        help="Number of samples to process (default: all)")
    parser.add_argument("--all_splits", action="store_true",
                        help="Process all available splits (train and test)")
    parser.add_argument("--font_path", type=str,
                        help="Path to font file for image generation (required unless --no_images is set)")
    parser.add_argument("--no_images", action="store_true",
                        help="Skip image generation")
    parser.add_argument("--ablation", type=str, choices=['typeface', 'color'],
                        help="Ablation mode: 'typeface' for font variation, 'color' for inverted colors")
    parser.add_argument("--no_instruction", action="store_true",
                        help="Skip adding instruction text to images")

    args = parser.parse_args()

    # Convert relative path to absolute
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.abspath(args.output_dir)

    # Check font path if images are needed
    if not args.no_images and not args.font_path:
        # Try to find a default font
        default_fonts = [
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/Helvetica.ttc",  # macOS
            "C:\\Windows\\Fonts\\arial.ttf",  # Windows
        ]

        for font in default_fonts:
            if os.path.exists(font):
                args.font_path = font
                print(f"Using default font: {font}")
                break

        if not args.font_path:
            print("Error: --font_path is required for image generation. Use --no_images to skip image generation.")
            return

    # Validate font path if images are needed
    if not args.no_images and not os.path.exists(args.font_path):
        print(f"Error: Font file not found: {args.font_path}")
        return

    # Process requested splits
    splits_to_process = ["train", "test"] if args.all_splits else [args.split]

    for split in splits_to_process:
        print(f"\n{'='*60}")
        print(f"Processing GSM8K {split} split")
        print('='*60)

        try:
            convert_gsm8k_to_jsonl(
                output_dir=args.output_dir,
                split=split,
                sample_size=args.sample_size,
                save_images=not args.no_images,
                font_path=args.font_path if not args.no_images else None,
                ablation=args.ablation,
                no_instruction=args.no_instruction
            )
        except Exception as e:
            print(f"Error processing {split} split: {e}")
            import traceback
            traceback.print_exc()
            continue


if __name__ == "__main__":
    main()
