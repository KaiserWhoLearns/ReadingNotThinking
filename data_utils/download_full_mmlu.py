#!/usr/bin/env python3
"""
Download full MMLU dataset from Hugging Face and convert to JSONL format.
"""

import os
import json
from tqdm import tqdm
from datasets import load_dataset, get_dataset_config_names

def download_full_mmlu(output_dir='../data/mmlu_text_full', split='test'):
    """Download the full MMLU dataset from Hugging Face."""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("Fetching available MMLU subjects...")
    
    # Get all available MMLU subjects
    all_subjects = get_dataset_config_names("cais/mmlu")
    print(f"Found {len(all_subjects)} MMLU subjects")
    
    total_questions = 0
    processed_subjects = []
    failed_subjects = []
    
    # Process each subject
    for subject in tqdm(all_subjects, desc="Downloading subjects"):
        try:
            # Load the dataset for this subject
            dataset = load_dataset("cais/mmlu", subject, split=split, trust_remote_code=True)
            
            # Add index to each item
            dataset = dataset.map(lambda example, idx: {"index": idx}, with_indices=True)
            
            # Convert to list for processing
            data = list(dataset)
            
            # Save to JSONL
            output_file = os.path.join(output_dir, f"{subject}_{split}.jsonl")
            with open(output_file, 'w', encoding='utf-8') as f:
                for item in data:
                    # Format for JSONL: keep original structure
                    jsonl_item = {
                        "question": item["question"],
                        "choices": item["choices"],
                        "answer": item["answer"],  # This is the index (0-3) of correct answer
                        "index": item["index"]
                    }
                    f.write(json.dumps(jsonl_item, ensure_ascii=False) + "\n")
            
            num_questions = len(data)
            total_questions += num_questions
            processed_subjects.append({
                "subject": subject,
                "split": split,
                "num_questions": num_questions,
                "output_file": output_file
            })
            
            print(f"✓ {subject}: {num_questions} questions")
            
        except Exception as e:
            print(f"✗ Failed to download {subject}: {e}")
            failed_subjects.append({"subject": subject, "error": str(e)})
    
    # Save processing summary
    summary = {
        "total_subjects_processed": len(processed_subjects),
        "total_subjects_failed": len(failed_subjects),
        "total_questions": total_questions,
        "split": split,
        "processed_subjects": processed_subjects,
        "failed_subjects": failed_subjects
    }
    
    summary_file = os.path.join(output_dir, "download_summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Download completed!")
    print(f"  - Successfully processed: {len(processed_subjects)} subjects")
    print(f"  - Failed: {len(failed_subjects)} subjects")
    print(f"  - Total questions: {total_questions}")
    print(f"  - Output directory: {output_dir}")
    print(f"  - Summary saved to: {summary_file}")
    
    return processed_subjects

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Download full MMLU dataset from Hugging Face")
    parser.add_argument("--output_dir", type=str, default="../data/mmlu_text_full",
                        help="Output directory for JSONL files")
    parser.add_argument("--split", type=str, default="test",
                        choices=["test", "validation", "dev", "auxiliary_train"],
                        help="Dataset split to download")
    
    args = parser.parse_args()
    
    # Convert relative path to absolute
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.abspath(args.output_dir)
    
    download_full_mmlu(args.output_dir, args.split)

if __name__ == "__main__":
    main()