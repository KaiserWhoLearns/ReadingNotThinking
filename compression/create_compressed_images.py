#!/usr/bin/env python3
"""
Generate MMLU question images at various compression settings.

Reads questions from existing image directories (metadata.json) or JSONL files,
then re-renders at different canvas sizes and image formats.

Usage:
    # Generate all configs from existing mmlu_image_no_instruction directory
    python create_compressed_images.py \
        --source_dir data/mmlu_image_no_instruction \
        --font_path fonts/Arial.ttf \
        --output_base data/mmlu_compressed \
        --all_configs

    # Generate specific config for one subject
    python create_compressed_images.py \
        --source_dir data/mmlu_image_no_instruction \
        --font_path fonts/Arial.ttf \
        --output_base data/mmlu_compressed \
        --width 196 --height 196 --format png \
        --datasets anatomy_test

    # Generate from JSONL files instead
    python create_compressed_images.py \
        --mmlu_dir data/mmlu_raw \
        --font_path fonts/Arial.ttf \
        --output_base data/mmlu_compressed \
        --all_configs
"""

import os
import json
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import argparse
import glob

# Baseline image parameters (from create_mmlu_image.py)
BASELINE_WIDTH, BASELINE_HEIGHT = 1280, 720
BASELINE_FONT_SIZE = 80
BASELINE_MIN_FONT_SIZE = 24
BASELINE_MARGIN = 50

# Predefined compression configs
COMPRESSION_CONFIGS = [
    {"name": "1280x720_png",  "width": 1280, "height": 720, "format": "png", "quality": None},
    {"name": "640x360_png",   "width": 640,  "height": 360, "format": "png", "quality": None},
    {"name": "448x448_png",   "width": 448,  "height": 448, "format": "png", "quality": None},
    {"name": "336x336_png",   "width": 336,  "height": 336, "format": "png", "quality": None},
    {"name": "252x252_png",   "width": 252,  "height": 252, "format": "png", "quality": None},
    {"name": "196x196_png",   "width": 196,  "height": 196, "format": "png", "quality": None},
    # JPEG variants at baseline resolution
    {"name": "1280x720_jpeg95", "width": 1280, "height": 720, "format": "jpeg", "quality": 95},
    {"name": "1280x720_jpeg50", "width": 1280, "height": 720, "format": "jpeg", "quality": 50},
    {"name": "1280x720_jpeg20", "width": 1280, "height": 720, "format": "jpeg", "quality": 20},
    # JPEG at smaller sizes
    {"name": "448x448_jpeg50",  "width": 448,  "height": 448, "format": "jpeg", "quality": 50},
    {"name": "336x336_jpeg50",  "width": 336,  "height": 336, "format": "jpeg", "quality": 50},
    {"name": "252x252_jpeg50",  "width": 252,  "height": 252, "format": "jpeg", "quality": 50},
]


def compute_visual_tokens(width, height, patch_size=14, merge_size=2):
    """Compute Qwen2.5-VL visual tokens: V = (W/14) * (H/14) / 4"""
    patches_w = width // patch_size
    patches_h = height // patch_size
    return (patches_w * patches_h) // (merge_size ** 2)


def scale_params(width, height):
    """Scale rendering parameters proportionally to canvas size."""
    scale = min(width / BASELINE_WIDTH, height / BASELINE_HEIGHT)
    font_size = max(8, int(BASELINE_FONT_SIZE * scale))
    min_font_size = max(6, int(BASELINE_MIN_FONT_SIZE * scale))
    margin = max(5, int(BASELINE_MARGIN * scale))
    return font_size, min_font_size, margin


def create_question_image(question_text, choices, font_path, output_path,
                          width=BASELINE_WIDTH, height=BASELINE_HEIGHT,
                          img_format="png", quality=None,
                          bg_color="white", text_color="black"):
    """Create a question image at specified dimensions and format."""

    question_text += '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'

    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)

    font_size, min_font_size, margin = scale_params(width, height)
    max_width = width - 2 * margin
    max_height = height - 2 * margin

    while font_size >= min_font_size:
        font = ImageFont.truetype(font_path, font_size)

        # Process question text with line wrapping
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

        # Process choices
        choice_lines = []
        choice_labels = ['A', 'B', 'C', 'D']
        for i, choice in enumerate(choices[:4]):
            choice_text = f"{choice_labels[i]}. {choice}"
            bbox = draw.textbbox((0, 0), choice_text, font=font)
            if bbox[2] - bbox[0] > max_width:
                choice_words = choice.split()
                choice_line = f"{choice_labels[i]}. "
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

        # Calculate total height
        line_height = font_size + max(4, int(12 * min(width, height) / BASELINE_HEIGHT))
        question_height = len(question_lines) * line_height
        choices_height = len(choice_lines) * line_height
        gap = max(5, int(25 * min(width, height) / BASELINE_HEIGHT))
        total_height = question_height + gap + choices_height

        if total_height <= max_height:
            break

        font_size -= max(1, int(4 * min(width, height) / BASELINE_HEIGHT))

    # Truncate if needed
    if total_height > max_height:
        available_height = max_height - gap
        question_max_lines = int(available_height * 0.6 // line_height)
        choices_max_lines = int(available_height * 0.4 // line_height)

        if len(question_lines) > question_max_lines:
            question_lines = question_lines[:question_max_lines]
            if question_max_lines > 0:
                question_lines[-1] += "..."

        if len(choice_lines) > choices_max_lines:
            choice_lines = choice_lines[:choices_max_lines]

    # Recalculate positions
    actual_question_height = len(question_lines) * line_height
    actual_choices_height = len(choice_lines) * line_height
    actual_total_height = actual_question_height + gap + actual_choices_height
    start_y = (height - actual_total_height) // 2

    # Draw question (centered)
    current_y = start_y
    for line in question_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_width = bbox[2] - bbox[0]
        x = (width - line_width) // 2
        draw.text((x, current_y), line, font=font, fill=text_color)
        current_y += line_height

    current_y += gap

    # Draw choices (left-aligned)
    for choice_line in choice_lines:
        draw.text((margin, current_y), choice_line, font=font, fill=text_color)
        current_y += line_height

    # Save with specified format and quality
    if img_format == "jpeg":
        if img.mode == 'RGBA':
            img = img.convert('RGB')
        base, _ = os.path.splitext(output_path)
        output_path = base + ".jpg"
        img.save(output_path, format="JPEG", quality=quality or 95)
    else:
        img.save(output_path, format="PNG")

    return output_path


# --- Data loading ---

def load_from_metadata_dir(source_dir, datasets=None):
    """Load question data from existing image directories with metadata.json.

    Discovers directories like: source_dir/anatomy_test/metadata.json
    Returns: dict mapping subject_name -> list of question dicts
    """
    subjects = {}
    for entry in sorted(os.listdir(source_dir)):
        subject_path = os.path.join(source_dir, entry)
        metadata_path = os.path.join(subject_path, 'metadata.json')
        if not os.path.isdir(subject_path) or not os.path.exists(metadata_path):
            continue
        if datasets and entry not in datasets:
            continue
        with open(metadata_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        subjects[entry] = data
    return subjects


def load_from_jsonl_dir(mmlu_dir, datasets=None, types=None):
    """Load question data from JSONL files.

    Returns: dict mapping subject_name -> list of question dicts
    """
    types = types or ['test']
    subjects = {}

    for pattern in [os.path.join(mmlu_dir, "*.jsonl"),
                    os.path.join(mmlu_dir, "**", "*.jsonl")]:
        for fpath in glob.glob(pattern, recursive=True):
            fname = os.path.splitext(os.path.basename(fpath))[0]
            # Check type filter
            matched_type = None
            for t in types:
                if f'_{t}' in fname or f'-{t}' in fname:
                    matched_type = t
                    break
            if types and not matched_type:
                continue
            # Check dataset filter
            if datasets:
                if fname not in datasets and not any(d in fname for d in datasets):
                    continue
            if fname == 'all':
                continue

            data = []
            with open(fpath, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
            if data:
                subjects[fname] = data

    return subjects


# --- Processing ---

def process_subject(subject_name, questions, font_path, output_dir, config):
    """Generate images for one subject at a specific compression config."""
    width = config["width"]
    height = config["height"]
    img_format = config["format"]
    quality = config.get("quality")

    os.makedirs(output_dir, exist_ok=True)

    # Save metadata
    metadata = []
    for i, item in enumerate(questions):
        metadata.append({
            'question': item.get('question', ''),
            'choices': item.get('choices', []),
            'answer': item.get('answer', ''),
            'index': item.get('index', i),
        })

    metadata_file = os.path.join(output_dir, 'metadata.json')
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Generate images
    image_count = 0
    total_size = 0
    for i, item in enumerate(tqdm(questions, desc=f"  {subject_name}", leave=False)):
        question = item.get('question', '')
        choices = item.get('choices', [])
        if not question:
            continue

        ext = "jpg" if img_format == "jpeg" else "png"
        question_path = os.path.join(output_dir, f"question_{i:04d}.{ext}")

        try:
            saved_path = create_question_image(
                question, choices, font_path, question_path,
                width=width, height=height,
                img_format=img_format, quality=quality
            )
            image_count += 1
            total_size += os.path.getsize(saved_path)
        except Exception as e:
            print(f"  Error processing {subject_name} item {i}: {e}")

    avg_size = total_size / image_count if image_count > 0 else 0
    v_tokens = compute_visual_tokens(width, height)

    return {
        "image_count": image_count,
        "total_size_bytes": total_size,
        "avg_size_bytes": avg_size,
        "visual_tokens": v_tokens,
    }


def main():
    parser = argparse.ArgumentParser(description='Generate compressed MMLU images')

    # Source data (one of these is required)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument('--source_dir', type=str,
                              help='Directory with existing image subdirs (each has metadata.json)')
    source_group.add_argument('--mmlu_dir', type=str,
                              help='Directory containing MMLU JSONL files')

    parser.add_argument('--font_path', type=str, required=True,
                        help='Path to font file')
    parser.add_argument('--output_base', type=str, default='./data/mmlu_compressed',
                        help='Base output directory')
    parser.add_argument('--datasets', type=str, nargs='*',
                        help='Specific subjects to process (e.g., anatomy_test computer_security_test)')
    parser.add_argument('--types', type=str, nargs='*', default=['test'],
                        help='Dataset types to process (only used with --mmlu_dir)')

    # Compression config
    parser.add_argument('--width', type=int, help='Canvas width')
    parser.add_argument('--height', type=int, help='Canvas height')
    parser.add_argument('--format', type=str, choices=['png', 'jpeg'], default='png')
    parser.add_argument('--quality', type=int, default=None, help='JPEG quality (1-100)')

    parser.add_argument('--all_configs', action='store_true',
                        help='Generate all predefined compression configs')
    parser.add_argument('--configs', type=str, nargs='*',
                        help='Specific config names from COMPRESSION_CONFIGS')

    args = parser.parse_args()

    # Validate font
    if not os.path.exists(args.font_path):
        print(f"Error: Font file '{args.font_path}' does not exist!")
        return

    # Load source data
    if args.source_dir:
        if not os.path.exists(args.source_dir):
            print(f"Error: Source directory '{args.source_dir}' does not exist!")
            return
        subjects = load_from_metadata_dir(args.source_dir, datasets=args.datasets)
        print(f"Loaded {len(subjects)} subjects from {args.source_dir}")
    else:
        if not os.path.exists(args.mmlu_dir):
            print(f"Error: MMLU directory '{args.mmlu_dir}' does not exist!")
            return
        subjects = load_from_jsonl_dir(args.mmlu_dir, datasets=args.datasets, types=args.types)
        print(f"Loaded {len(subjects)} subjects from {args.mmlu_dir}")

    if not subjects:
        print("No matching datasets found.")
        return

    total_questions = sum(len(q) for q in subjects.values())
    print(f"Total questions: {total_questions}")
    print(f"Subjects: {', '.join(sorted(subjects.keys())[:5])}{'...' if len(subjects) > 5 else ''}")

    # Determine configs
    if args.all_configs:
        configs = COMPRESSION_CONFIGS
    elif args.configs:
        configs = [c for c in COMPRESSION_CONFIGS if c["name"] in args.configs]
        if not configs:
            print(f"No matching configs. Available: {[c['name'] for c in COMPRESSION_CONFIGS]}")
            return
    elif args.width and args.height:
        name = f"{args.width}x{args.height}_{args.format}"
        if args.quality:
            name += str(args.quality)
        configs = [{
            "name": name,
            "width": args.width,
            "height": args.height,
            "format": args.format,
            "quality": args.quality,
        }]
    else:
        configs = COMPRESSION_CONFIGS
        print("No specific config specified, using all predefined configs.")

    print(f"\nConfigs to generate: {[c['name'] for c in configs]}")

    # Process each config
    all_results = {}
    for config in configs:
        v_tokens = compute_visual_tokens(config['width'], config['height'])
        print(f"\n{'='*60}")
        print(f"Config: {config['name']} ({config['width']}x{config['height']} {config['format']}"
              f"{' q=' + str(config['quality']) if config.get('quality') else ''}) "
              f"→ V={v_tokens} tokens")
        print('='*60)

        config_results = {}
        for subject_name, questions in sorted(subjects.items()):
            output_dir = os.path.join(args.output_base, config['name'], subject_name)
            result = process_subject(subject_name, questions, args.font_path, output_dir, config)
            config_results[subject_name] = result
            avg_kb = result['avg_size_bytes'] / 1024
            print(f"  {subject_name}: {result['image_count']} images, avg {avg_kb:.1f}KB")

        all_results[config['name']] = config_results

    # Save summary
    os.makedirs(args.output_base, exist_ok=True)
    summary_path = os.path.join(args.output_base, 'compression_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Print summary table
    print(f"\n{'='*80}")
    print("COMPRESSION SUMMARY")
    print(f"{'='*80}")
    print(f"{'Config':<25} {'Canvas':<12} {'V tokens':<10} {'Avg KB':<10} {'Images':<8}")
    print('-'*80)

    for config in configs:
        name = config['name']
        v = compute_visual_tokens(config['width'], config['height'])
        if name in all_results:
            total_images = sum(r['image_count'] for r in all_results[name].values())
            total_avg = sum(r['avg_size_bytes'] for r in all_results[name].values())
            avg_kb = total_avg / max(1, len(all_results[name])) / 1024
            canvas = f"{config['width']}x{config['height']}"
            print(f"{name:<25} {canvas:<12} {v:<10} {avg_kb:<10.1f} {total_images:<8}")

    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
