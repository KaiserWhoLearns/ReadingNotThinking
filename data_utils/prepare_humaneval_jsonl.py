#!/usr/bin/env python3
"""
Script to convert HumanEval dataset from Hugging Face to JSONL format.
Special attention is paid to code rendering for image generation.
"""

import os
import json
import re
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image, ImageDraw, ImageFont


# Image parameters - larger for code display
WIDTH, HEIGHT = 1600, 1200
FONT_SIZE = 32  # Smaller font size for code readability
MIN_FONT_SIZE = 8  # Allow very small fonts to avoid truncation


def create_code_image(code_text, font_path, output_path, bg_color="white", text_color="black", no_instruction=False):
    """
    Create an image containing code text with monospace font and proper formatting.
    Special handling for code to preserve indentation and readability.

    Args:
        code_text: The code/prompt text to render
        font_path: Path to a monospace font (e.g., DejaVuSansMono.ttf)
        output_path: Where to save the generated image
        bg_color: Background color for the image
        text_color: Text color for the code
        no_instruction: If True, omit the instruction text
    """
    # Add instruction at the end
    if not no_instruction:
        code_text += '\n\nComplete the function above. Enclose only the complete function implementation within <answer> and </answer>. Do not include any additional text inside the tags.'

    img = Image.new("RGB", (WIDTH, HEIGHT), color=bg_color)
    draw = ImageDraw.Draw(img)

    margin = 40
    max_width = WIDTH - 2 * margin
    max_height = HEIGHT - 2 * margin

    # Use monospace font for code - use smaller fonts to avoid truncation
    font_size = FONT_SIZE
    min_font_size = MIN_FONT_SIZE

    while font_size >= min_font_size:
        try:
            # Try to load monospace font, fallback to default if not available
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            font = ImageFont.load_default()

        # Split code by newlines to preserve formatting
        code_lines = code_text.split('\n')

        # Process each line, wrapping if necessary but preserving indentation
        formatted_lines = []
        for line in code_lines:
            if not line.strip():
                formatted_lines.append('')  # Preserve empty lines
                continue

            # Detect indentation
            indent = len(line) - len(line.lstrip())
            indent_str = ' ' * indent

            # Check if line fits
            bbox = draw.textbbox((0, 0), line, font=font)
            line_width = bbox[2] - bbox[0]

            if line_width <= max_width:
                formatted_lines.append(line)
            else:
                # Line is too long, need to wrap while preserving code structure
                # For code, we'll try to break at reasonable points
                stripped = line.strip()

                # Try to fit chunks
                words = stripped.split(' ')
                current_line = indent_str

                for word in words:
                    test_line = current_line + (' ' if current_line != indent_str else '') + word
                    bbox = draw.textbbox((0, 0), test_line, font=font)
                    test_width = bbox[2] - bbox[0]

                    if test_width > max_width:
                        if current_line.strip():
                            formatted_lines.append(current_line)
                            current_line = indent_str + '    ' + word  # Continue with extra indent
                        else:
                            # Word itself is too long, truncate
                            formatted_lines.append(indent_str + word[:80] + '...')
                            current_line = indent_str
                    else:
                        current_line = test_line

                if current_line.strip():
                    formatted_lines.append(current_line)

        # Calculate total height
        line_height = font_size + 8  # Tighter spacing for code
        total_height = len(formatted_lines) * line_height

        # Check if it fits
        if total_height <= max_height:
            break

        font_size -= 2

    # Note: With MIN_FONT_SIZE=8, text should always fit without truncation.
    # If it still doesn't fit at min font size, we log a warning but don't truncate.
    if total_height > max_height:
        import sys
        print(f"Warning: Code may be very small (font_size={min_font_size}) for prompt: {code_text[:50]}...", file=sys.stderr)

    # Calculate starting position (top-aligned for code)
    start_y = margin

    # Draw code lines
    current_y = start_y
    for line in formatted_lines:
        # Left-align code for readability
        x = margin
        draw.text((x, current_y), line, font=font, fill=text_color)
        current_y += line_height

    # Save image
    img.save(output_path)


def _process_humaneval_for_font(output_dir, sample_size, save_images, font_path, bg_color, text_color, no_instruction=False):
    """Helper function to process HumanEval dataset for a specific font."""
    if no_instruction:
        images_dir = os.path.join(output_dir, 'humaneval_test_images_no_instruction') if save_images else None
    else:
        images_dir = os.path.join(output_dir, 'humaneval_test_images') if save_images else None

    print(f"Loading HumanEval dataset from Hugging Face for font: {os.path.basename(font_path)}...")

    # Load dataset from Hugging Face
    dataset = load_dataset('openai/openai_humaneval', split='test')

    if sample_size:
        dataset = dataset.select(range(min(sample_size, len(dataset))))

    print(f"Processing {len(dataset)} samples...")

    # Prepare JSONL and metadata
    jsonl_items = []
    metadata_items = []

    for idx, item in enumerate(tqdm(dataset, desc=f"Processing HumanEval with {os.path.basename(font_path)}")):
        task_id = item['task_id']
        prompt = item['prompt']
        canonical_solution = item['canonical_solution']
        test = item['test']
        entry_point = item['entry_point']

        # Create image if requested
        image_path = None
        if save_images:
            image_filename = f"problem_{idx:04d}.png"
            image_path_full = os.path.join(images_dir, image_filename)
            create_code_image(prompt, font_path, image_path_full, bg_color, text_color, no_instruction)
            image_path = image_filename

        # Create JSONL entry
        jsonl_item = {
            'task_id': task_id,
            'prompt': prompt,
            'canonical_solution': canonical_solution,
            'test': test,
            'entry_point': entry_point,
            'index': idx
        }
        jsonl_items.append(jsonl_item)

        # Create metadata entry (for image mode)
        metadata_item = {
            'task_id': task_id,
            'prompt': prompt,
            'canonical_solution': canonical_solution,
            'test': test,
            'entry_point': entry_point,
            'index': idx,
            'image_path': image_path,
            'query': f"Complete the following Python function:\n\n{entry_point}",
            'ocr_gold': prompt  # For OCR training, use the full prompt
        }
        metadata_items.append(metadata_item)

    # Save JSONL file
    jsonl_path = os.path.join(output_dir, 'humaneval_test.jsonl')
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for item in jsonl_items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"Saved JSONL: {jsonl_path}")

    # Save metadata.json (for image mode)
    if save_images:
        metadata_path = os.path.join(images_dir, 'metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata_items, f, indent=2, ensure_ascii=False)
        print(f"Saved metadata: {metadata_path}")

    print(f"\nConversion complete!")
    print(f"  Total samples: {len(jsonl_items)}")
    print(f"  JSONL file: {jsonl_path}")
    if save_images:
        print(f"  Images: {images_dir}")
        print(f"  Metadata: {metadata_path}")


def convert_humaneval_to_jsonl(output_dir, sample_size=None, save_images=True, font_path=None, ablation=None, no_instruction=False):
    """
    Convert HumanEval dataset to JSONL format with optional image generation.

    Args:
        output_dir: Directory to save JSONL files and images
        sample_size: Number of samples to process (None for all)
        save_images: Whether to generate images with code prompts
        font_path: Path to monospace font file for image generation (required if save_images=True)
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
                images_dir = os.path.join(font_output_dir, 'humaneval_test_images')
                os.makedirs(images_dir, exist_ok=True)

            # Process dataset for this specific font
            _process_humaneval_for_font(font_output_dir, sample_size, save_images,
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
            images_dir = os.path.join(output_dir, 'humaneval_test_images_no_instruction')
        else:
            images_dir = os.path.join(output_dir, 'humaneval_test_images')
        os.makedirs(images_dir, exist_ok=True)
        print(f"Images will be saved to: {images_dir}")

    # Load dataset from Hugging Face
    print("Loading HumanEval dataset from Hugging Face...")
    dataset = load_dataset('openai/openai_humaneval', split='test')

    if sample_size:
        dataset = dataset.select(range(min(sample_size, len(dataset))))

    print(f"Processing {len(dataset)} samples...")

    # Prepare JSONL and metadata
    jsonl_items = []
    metadata_items = []

    for idx, item in enumerate(tqdm(dataset, desc="Processing HumanEval")):
        task_id = item['task_id']
        prompt = item['prompt']
        canonical_solution = item['canonical_solution']
        test = item['test']
        entry_point = item['entry_point']

        # Create image if requested
        image_path = None
        if save_images:
            image_filename = f"problem_{idx:04d}.png"
            image_path_full = os.path.join(images_dir, image_filename)
            create_code_image(prompt, font_path, image_path_full, bg_color, text_color, no_instruction)
            image_path = image_filename

        # Create JSONL entry
        jsonl_item = {
            'task_id': task_id,
            'prompt': prompt,
            'canonical_solution': canonical_solution,
            'test': test,
            'entry_point': entry_point,
            'index': idx
        }
        jsonl_items.append(jsonl_item)

        # Create metadata entry (for image mode)
        metadata_item = {
            'task_id': task_id,
            'prompt': prompt,
            'canonical_solution': canonical_solution,
            'test': test,
            'entry_point': entry_point,
            'index': idx,
            'image_path': image_path,
            'query': f"Complete the following Python function:\n\n{entry_point}",
            'ocr_gold': prompt  # For OCR training, use the full prompt
        }
        metadata_items.append(metadata_item)

    # Save JSONL file
    jsonl_path = os.path.join(output_dir, 'humaneval_test.jsonl')
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for item in jsonl_items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"Saved JSONL: {jsonl_path}")

    # Save metadata.json (for image mode)
    if save_images:
        metadata_path = os.path.join(images_dir, 'metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata_items, f, indent=2, ensure_ascii=False)
        print(f"Saved metadata: {metadata_path}")

    # Create summary
    summary = {
        'dataset': 'humaneval',
        'split': 'test',
        'total_samples': len(jsonl_items),
        'source': 'openai/openai_humaneval',
        'format': 'coding_problems',
        'fields': [
            'task_id',
            'prompt',
            'canonical_solution',
            'test',
            'entry_point'
        ],
        'evaluation_metric': 'pass@k',
        'notes': 'Programming problems for code generation evaluation'
    }

    summary_path = os.path.join(output_dir, 'humaneval_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {summary_path}")

    print(f"\nConversion complete!")
    print(f"  Total samples: {len(jsonl_items)}")
    print(f"  JSONL file: {jsonl_path}")
    if save_images:
        print(f"  Images: {images_dir}")
        print(f"  Metadata: {metadata_path}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Convert HumanEval dataset to JSONL format')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for JSONL and images')
    parser.add_argument('--sample_size', type=int, default=None,
                       help='Number of samples to process (default: all)')
    parser.add_argument('--save_images', action='store_true', default=True,
                       help='Generate images with code prompts')
    parser.add_argument('--no_images', action='store_true',
                       help='Skip image generation')
    parser.add_argument('--font_path', type=str,
                       default='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
                       help='Path to monospace font file')
    parser.add_argument("--ablation", type=str, choices=['typeface', 'color'],
                        help="Ablation mode: 'typeface' for font variation, 'color' for inverted colors")
    parser.add_argument("--no_instruction", action="store_true",
                        help="Skip adding instruction text to images")

    args = parser.parse_args()

    save_images = args.save_images and not args.no_images

    convert_humaneval_to_jsonl(
        output_dir=args.output_dir,
        sample_size=args.sample_size,
        save_images=save_images,
        font_path=args.font_path if save_images else None,
        ablation=args.ablation,
        no_instruction=args.no_instruction
    )
