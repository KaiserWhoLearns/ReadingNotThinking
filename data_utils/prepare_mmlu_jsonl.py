#!/usr/bin/env python3
"""
Script to convert MMLU dataset from Hugging Face to JSONL format for image generation.
This follows the format used in MultiHopVQA/data_utils/create_image_data.py
"""

import os
import json
from tqdm import tqdm
from datasets import load_dataset, get_dataset_config_names
from datasets.builder import DatasetGenerationError

def get_available_mmlu_subsets(split='test'):
    """Get all available MMLU subsets that have the specified split."""
    all_configs = get_dataset_config_names("cais/mmlu")
    subsets = []

    print(f"Checking available MMLU subsets for split '{split}'...")
    for config in tqdm(all_configs, desc="Scanning subsets"):
        try:
            # Try loading the specified split
            _ = load_dataset("cais/mmlu", config, split=split, trust_remote_code=True)
            subsets.append(config)
        except (DatasetGenerationError, ValueError, FileNotFoundError):
            # Skip if split not available
            continue

    return subsets

def convert_mmlu_to_jsonl(output_dir, subset_filter=None, split='test', sample_size=None, no_instruction=False):
    """
    Convert MMLU dataset to JSONL format.

    Args:
        output_dir: Directory to save JSONL files
        subset_filter: List of specific subsets to process (None for all)
        split: Dataset split to use ('test', 'validation', 'dev', 'auxiliary_train')
        sample_size: Number of samples per subset (None for all)
        no_instruction: If True, omit the instruction text from ocr_gold
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Get available subsets
    available_subsets = get_available_mmlu_subsets(split=split)
    print(f"\nFound {len(available_subsets)} available MMLU subsets for split '{split}'")
    
    # Filter subsets if specified
    if subset_filter:
        subsets_to_process = [s for s in subset_filter if s in available_subsets]
        missing_subsets = [s for s in subset_filter if s not in available_subsets]
        if missing_subsets:
            print(f"Warning: The following subsets were not found: {missing_subsets}")
    else:
        subsets_to_process = available_subsets
    
    print(f"\nProcessing {len(subsets_to_process)} subsets...")
    
    # Process each subset
    total_questions = 0
    processed_subsets = []
    
    for subset in tqdm(subsets_to_process, desc="Processing subsets"):
        try:
            # Load dataset
            dataset = load_dataset("cais/mmlu", subset, split=split, trust_remote_code=True)
            
            # Add index to each item
            dataset = dataset.map(lambda example, idx: {"index": idx}, with_indices=True)
            
            # Sample if requested
            if sample_size and sample_size < len(dataset):
                import random
                indices = random.sample(range(len(dataset)), sample_size)
                sampled_data = [dataset[i] for i in indices]
            else:
                sampled_data = list(dataset)
            
            # Save to JSONL with the expected format
            # Use 'train' as the file suffix for auxiliary_train split
            file_split = 'train' if split == 'auxiliary_train' else split
            output_file = os.path.join(output_dir, f"{subset}_{file_split}.jsonl")
            with open(output_file, "w", encoding="utf-8") as f:
                for item in sampled_data:
                    # Convert to the format expected by create_mmlu_image.py
                    # Create ocr_gold - the text that will be rendered into the image
                    ocr_gold_text = item["question"]
                    if item["choices"]:
                        for i, choice in enumerate(item["choices"]):
                            choice_letter = chr(ord('A') + i)
                            ocr_gold_text += f"\n{choice_letter}. {choice}"
                    # Add the instruction that gets appended in create_mmlu_image.py
                    if not no_instruction:
                        ocr_gold_text += '\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.'

                    jsonl_item = {
                        "question": item["question"],
                        "choices": item["choices"],
                        "answer": item["answer"],  # This is the index (0-3) of correct answer
                        "index": item["index"],
                        "ocr_gold": ocr_gold_text
                    }
                    f.write(json.dumps(jsonl_item, ensure_ascii=False) + "\n")
            
            total_questions += len(sampled_data)
            processed_subsets.append({
                "subset": subset,
                "split": file_split,  # Use the file split name (train instead of auxiliary_train)
                "original_split": split,  # Keep track of the original split name
                "num_questions": len(sampled_data),
                "output_file": output_file
            })
            
        except Exception as e:
            print(f"\nError processing subset '{subset}': {e}")
            continue
    
    # Save processing summary
    summary = {
        "total_subsets": len(processed_subsets),
        "total_questions": total_questions,
        "split": split,
        "subsets": processed_subsets
    }
    
    summary_file = os.path.join(output_dir, "processing_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Processing completed!")
    print(f"  - Processed {len(processed_subsets)} subsets")
    print(f"  - Total questions: {total_questions}")
    print(f"  - Output directory: {output_dir}")
    print(f"  - Summary saved to: {summary_file}")
    
    return processed_subsets

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Convert MMLU dataset to JSONL format")
    parser.add_argument("--output_dir", type=str, default="../data/mmlu_text",
                        help="Output directory for JSONL files")
    parser.add_argument("--subsets", type=str, nargs="*",
                        help="Specific subsets to process (e.g., abstract_algebra formal_logic)")
    parser.add_argument("--split", type=str, default="test",
                        choices=["test", "validation", "dev", "auxiliary_train"],
                        help="Dataset split to use (auxiliary_train will be saved as 'train')")
    parser.add_argument("--sample_size", type=int,
                        help="Number of samples per subset (default: all)")
    parser.add_argument("--list_subsets", action="store_true",
                        help="List available subsets and exit")
    parser.add_argument("--ablation", type=str, choices=['typeface', 'color'],
                        help="Ablation mode: 'typeface' for font variation, 'color' for inverted colors")
    parser.add_argument("--font_path", type=str, default="fonts/DejaVuSansMono.ttf",
                        help="Path to font file for image generation (required when using ablation mode)")
    parser.add_argument("--no_instruction", action="store_true",
                        help="Skip adding instruction text to images")

    args = parser.parse_args()

    # Convert relative path to absolute
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.abspath(args.output_dir)

    # List subsets if requested
    if args.list_subsets:
        subsets = get_available_mmlu_subsets(split=args.split)
        print(f"\nAvailable MMLU subsets for split '{args.split}':")
        for i, subset in enumerate(subsets, 1):
            print(f"  {i:3d}. {subset}")
        print(f"\nTotal: {len(subsets)} subsets")
        return

    # If ablation mode is specified, generate images using create_mmlu_image.py workflow
    if args.ablation:
        # First, convert to JSONL
        convert_mmlu_to_jsonl(
            output_dir=args.output_dir,
            subset_filter=args.subsets,
            split=args.split,
            sample_size=args.sample_size,
            no_instruction=args.no_instruction
        )

        # Then, call create_mmlu_image.py to generate images with ablation
        import subprocess
        import sys

        # Determine the base directory for output images
        if args.ablation == "color":
            image_output_dir = "data/ablation_data/color/mmlu"
        elif args.ablation == "typeface":
            image_output_dir = "data/ablation_data/typeface/mmlu"

        print(f"\nGenerating images with {args.ablation} ablation...")
        cmd = [
            sys.executable,
            "data_utils/create_mmlu_image.py",
            "--mmlu_dir", args.output_dir,
            "--font_path", args.font_path,
            "--output_dir", image_output_dir,
            "--ablation", args.ablation
        ]

        if args.no_instruction:
            cmd.append("--no_instruction")

        if args.subsets:
            cmd.extend(["--datasets"] + args.subsets)

        # Determine dataset types based on split
        if args.split == "auxiliary_train":
            cmd.extend(["--types", "train"])
        else:
            cmd.extend(["--types", args.split])

        subprocess.run(cmd, check=True)

    else:
        # Normal mode without ablation
        convert_mmlu_to_jsonl(
            output_dir=args.output_dir,
            subset_filter=args.subsets,
            split=args.split,
            sample_size=args.sample_size,
            no_instruction=args.no_instruction
        )

if __name__ == "__main__":
    main()