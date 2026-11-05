import os
import json
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import argparse
import glob

# Image parameters
WIDTH, HEIGHT = 1280, 720
FONT_SIZE = 80
ANSWER_FONT_SIZE = 120
MIN_FONT_SIZE = 8  # Allow very small fonts to avoid truncation

def create_question_with_choices_image(question_text, choices, font_path, output_path, bg_color="white", text_color="black", no_instruction=False):
    """Create a complete image containing question and choices with adaptive layout"""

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
            # Check if choice needs line wrapping
            bbox = draw.textbbox((0, 0), choice_text, font=font)
            if bbox[2] - bbox[0] > max_width:
                # Choice is too long, display on multiple lines
                choice_words = choice.split()
                choice_line = f"{choice_labels[i]}. "
                for word in choice_words:
                    test_choice = choice_line + word + " "
                    bbox = draw.textbbox((0, 0), test_choice, font=font)
                    if bbox[2] - bbox[0] > max_width and len(choice_line) > 3:
                        choice_lines.append(choice_line.strip())
                        choice_line = "   " + word + " "  # Indent continuation
                    else:
                        choice_line = test_choice
                if choice_line.strip():
                    choice_lines.append(choice_line.strip())
            else:
                choice_lines.append(choice_text)
        
        # Calculate total height
        line_height = font_size + 12
        question_height = len(question_lines) * line_height
        choices_height = len(choice_lines) * line_height
        gap = 25  # Gap between question and choices
        total_height = question_height + gap + choices_height
        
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
    actual_question_height = len(question_lines) * line_height
    actual_choices_height = len(choice_lines) * line_height
    actual_total_height = actual_question_height + gap + actual_choices_height
    start_y = (HEIGHT - actual_total_height) // 2
    
    # Draw question
    current_y = start_y
    for line in question_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_width = bbox[2] - bbox[0]
        x = (WIDTH - line_width) // 2  # Center the question
        draw.text((x, current_y), line, font=font, fill=text_color)
        current_y += line_height

    current_y += gap  # Gap between question and choices

    # Draw choices
    for choice_line in choice_lines:
        draw.text((margin, current_y), choice_line, font=font, fill=text_color)
        current_y += line_height
    
    # Save image
    img.save(output_path)

def discover_mmlu_files(mmlu_dir):
    """Automatically discover all dataset files in the MMLU directory"""
    mmlu_files = []
    
    # Find all .jsonl files
    patterns = [
        os.path.join(mmlu_dir, "*.jsonl"),
        os.path.join(mmlu_dir, "**", "*.jsonl"),
    ]
    
    for pattern in patterns:
        files = glob.glob(pattern, recursive=True)
        mmlu_files.extend(files)
    
    # Remove duplicates and sort
    mmlu_files = sorted(list(set(mmlu_files)))
    
    # Categorize files by filename
    categorized_files = {}
    for file_path in mmlu_files:
        filename = os.path.basename(file_path)
        # Extract dataset name (remove extension)
        dataset_name = os.path.splitext(filename)[0]
        
        # Try to identify if it's dev or test dataset
        if 'dev' in dataset_name:
            category = 'dev'
            base_name = dataset_name.replace('_dev', '').replace('-dev', '')
        elif 'test' in dataset_name:
            category = 'test'
            base_name = dataset_name.replace('_test', '').replace('-test', '')
        elif 'train' in dataset_name:
            category = 'train'
            base_name = dataset_name.replace('_train', '').replace('-train', '')
        else:
            category = 'other'
            base_name = dataset_name
        
        if base_name not in categorized_files:
            categorized_files[base_name] = {}
        
        categorized_files[base_name][category] = file_path
    
    return categorized_files, mmlu_files

def process_mmlu_dataset(mmlu_file, font_path, output_dir, ablation=None, font_name=None, no_instruction=False):
    """Process a single MMLU dataset file"""

    # Handle ablation mode
    if ablation == "typeface":
        # For typeface ablation, save to font-specific directory
        if font_name:
            output_dir = os.path.join(f"data/ablation_data/typeface/{font_name}/mmlu", os.path.basename(output_dir))
        else:
            output_dir = os.path.join("data/ablation_data/typeface/mmlu", os.path.basename(output_dir))
        bg_color = "white"
        text_color = "black"
    elif ablation == "color":
        # For color ablation, use inverted colors and save to ablation directory
        output_dir = os.path.join("data/ablation_data/color/mmlu", os.path.basename(output_dir))
        bg_color = "black"
        text_color = "white"
    else:
        bg_color = "white"
        text_color = "black"

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Read JSONL file
    data = []
    metadata = []  # Save original data for evaluation
    
    try:
        with open(mmlu_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    data.append(item)
                    # Save metadata
                    metadata.append({
                        'question': item.get('question', ''),
                        'choices': item.get('choices', []),
                        'answer': item.get('answer', ''),
                        'index': line_num - 1
                    })
                except json.JSONDecodeError as e:
                    print(f"Warning: Could not parse line {line_num} in {os.path.basename(mmlu_file)}: {e}")
    except Exception as e:
        print(f"Error reading {mmlu_file}: {e}")
        return 0
    
    if not data:
        print(f"Warning: No valid data found in {mmlu_file}")
        return 0
    
    # Save metadata
    metadata_file = os.path.join(output_dir, 'metadata.json')
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    # Process each question
    image_count = 0
    for i, item in enumerate(tqdm(data, desc=f"Generating images - {os.path.basename(mmlu_file)}", leave=False)):
        question = item.get('question', '')
        choices = item.get('choices', [])

        if not question:
            continue

        try:
            # Create image containing question and choices
            question_path = os.path.join(output_dir, f"question_{i:04d}.png")
            create_question_with_choices_image(question, choices, font_path, question_path, bg_color, text_color, no_instruction)
            image_count += 1

        except Exception as e:
            print(f"Error processing item {i} in {os.path.basename(mmlu_file)}: {e}")

    return image_count

def process_all_mmlu_datasets(mmlu_dir, font_path, output_base_dir, selected_datasets=None, dataset_types=None, ablation=None, no_instruction=False):
    """Process all discovered MMLU datasets"""

    # Append _no_instruction suffix to output directory if flag is set
    if no_instruction and not output_base_dir.endswith('_no_instruction'):
        output_base_dir = output_base_dir + '_no_instruction'

    # Discover all MMLU files
    categorized_files, all_files = discover_mmlu_files(mmlu_dir)
    
    print(f"Found {len(all_files)} MMLU files")
    print(f"Covering {len(categorized_files)} different datasets")
    
    # Display discovered datasets
    print("\nDiscovered datasets:")
    for dataset_name, files in categorized_files.items():
        types = ', '.join(files.keys())
        print(f"  {dataset_name}: {types}")

    # Filter datasets to process
    if selected_datasets:
        filtered_files = {}
        for dataset in selected_datasets:
            if dataset in categorized_files:
                filtered_files[dataset] = categorized_files[dataset]
            else:
                print(f"Warning: Dataset '{dataset}' not found")
        categorized_files = filtered_files
    
    # Filter dataset types
    if dataset_types:
        for dataset_name in list(categorized_files.keys()):
            files = categorized_files[dataset_name]
            filtered_types = {t: f for t, f in files.items() if t in dataset_types}
            if filtered_types:
                categorized_files[dataset_name] = filtered_types
            else:
                del categorized_files[dataset_name]
    
    if not categorized_files:
        print("No matching datasets found to process")
        return
    
    print(f"\nWill process {len(categorized_files)} datasets")
    
    # Create output directory
    os.makedirs(output_base_dir, exist_ok=True)
    
    # Process each dataset
    total_images = 0
    summary = {}

    # For typeface ablation, process each font separately
    if ablation == "typeface":
        font_configs = [
            {"path": "fonts/DejaVuSansMono.ttf", "name": "DejaVuSansMono"},
            {"path": "fonts/Priestacy.otf", "name": "Priestacy"}
        ]

        for font_config in font_configs:
            print(f"\n--- Processing with font: {font_config['name']} ---")
            font_summary = {}

            for dataset_name, files in tqdm(categorized_files.items(), desc=f"Processing datasets ({font_config['name']})"):
                dataset_summary = {}

                for dataset_type, file_path in files.items():
                    # Create output directory
                    output_dir = os.path.join(output_base_dir, f"{dataset_name}_{dataset_type}")

                    # Process dataset with specific font
                    image_count = process_mmlu_dataset(file_path, font_config['path'], output_dir,
                                                      ablation=ablation, font_name=font_config['name'], no_instruction=no_instruction)

                    dataset_summary[dataset_type] = {
                        'file_path': file_path,
                        'output_dir': output_dir,
                        'image_count': image_count
                    }

                    total_images += image_count

                    print(f"  {dataset_name}_{dataset_type}: {image_count} images")

                font_summary[dataset_name] = dataset_summary

            summary[font_config['name']] = font_summary
    else:
        # Non-typeface processing
        for dataset_name, files in tqdm(categorized_files.items(), desc="Processing datasets"):
            dataset_summary = {}

            for dataset_type, file_path in files.items():
                # Create output directory
                output_dir = os.path.join(output_base_dir, f"{dataset_name}_{dataset_type}")

                # Process dataset
                image_count = process_mmlu_dataset(file_path, font_path, output_dir, ablation=ablation, no_instruction=no_instruction)

                dataset_summary[dataset_type] = {
                    'file_path': file_path,
                    'output_dir': output_dir,
                    'image_count': image_count
                }

                total_images += image_count

                print(f"  {dataset_name}_{dataset_type}: {image_count} images")

            summary[dataset_name] = dataset_summary
    
    # Save processing summary
    summary_file = os.path.join(output_base_dir, 'processing_summary.json')
    full_summary = {
        'total_datasets': len(categorized_files),
        'total_images': total_images,
        'datasets': summary
    }
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)
    
    print(f"\nProcessing completed!")
    print(f"Total generated images: {total_images}")
    print(f"Processing summary saved at: {summary_file}")
    
    return summary

def main():
    parser = argparse.ArgumentParser(description='Generate images for all MMLU datasets')
    parser.add_argument('--mmlu_dir', type=str, required=True,
                        help='Directory containing MMLU files')
    parser.add_argument('--font_path', type=str, required=True,
                        help='Path to font file')
    parser.add_argument('--output_dir', type=str, default='./mmlu_images_all',
                        help='Base output directory for all images')
    parser.add_argument('--datasets', type=str, nargs='*',
                        help='Specific datasets to process (e.g., formal_logic abstract_algebra). If not specified, process all')
    parser.add_argument('--types', type=str, nargs='*', choices=['dev', 'test', 'train', 'other'],
                        default=['dev', 'test', 'train'],
                        help='Types of datasets to process (default: dev test train)')
    parser.add_argument('--list_only', action='store_true',
                        help='Only list available datasets without processing')
    parser.add_argument("--ablation", type=str, choices=['typeface', 'color'],
                        help="Ablation mode: 'typeface' for font variation, 'color' for inverted colors")
    parser.add_argument("--no_instruction", action="store_true",
                        help="Skip adding instruction text to images")

    args = parser.parse_args()

    # Check inputs
    if not os.path.exists(args.mmlu_dir):
        print(f"Error: MMLU directory '{args.mmlu_dir}' does not exist!")
        return

    if not os.path.exists(args.font_path):
        print(f"Error: Font file '{args.font_path}' does not exist!")
        return

    # Test font
    try:
        test_font = ImageFont.truetype(args.font_path, FONT_SIZE)
    except Exception as e:
        print(f"Error: Cannot load font {args.font_path}: {e}")
        return

    # Discover datasets
    categorized_files, all_files = discover_mmlu_files(args.mmlu_dir)

    if not all_files:
        print(f"No MMLU files found in {args.mmlu_dir}")
        return

    # If only listing datasets
    if args.list_only:
        print(f"Found {len(all_files)} MMLU files")
        print(f"Covering {len(categorized_files)} different datasets:")
        for dataset_name, files in sorted(categorized_files.items()):
            types = ', '.join(sorted(files.keys()))
            print(f"  {dataset_name}: {types}")
        return

    print(f"MMLU directory: {args.mmlu_dir}")
    print(f"Font file: {args.font_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"Dataset types: {args.types}")
    if args.datasets:
        print(f"Specified datasets: {args.datasets}")

    # Process all datasets
    process_all_mmlu_datasets(
        args.mmlu_dir,
        args.font_path,
        args.output_dir,
        selected_datasets=args.datasets,
        dataset_types=args.types,
        ablation=args.ablation,
        no_instruction=args.no_instruction
    )

if __name__ == "__main__":
    main()