"""
Full MMLU evaluation using vLLM batch inference with LoRA adapter.

Runs 2 conditions on the full MMLU test set (14,042 samples, 57 subjects):
  1. Fine-tuned (LoRA) + text input
  2. Fine-tuned (LoRA) + image input

Uses pre-rendered images from per-subject metadata.json files.
Outputs in standard evaluated format with per-subject accuracy.

Usage:
    python validate_mmlu_vllm.py \
        --lora_path ./aquarat_lora_distill_lm_only \
        --data_dir ./data/mmlu_image \
        --output_prefix ./mmlu_distill_lm_only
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
from collections import defaultdict
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from eval_output import make_record, make_evaluated

# ---------------------------------------------------------------------------
# MMLU category mapping
# ---------------------------------------------------------------------------

CATEGORIES = {
    'stem': [
        'abstract_algebra', 'anatomy', 'astronomy', 'college_biology', 'college_chemistry',
        'college_computer_science', 'college_mathematics', 'college_physics', 'computer_security',
        'conceptual_physics', 'electrical_engineering', 'elementary_mathematics', 'high_school_biology',
        'high_school_chemistry', 'high_school_computer_science', 'high_school_mathematics',
        'high_school_physics', 'high_school_statistics', 'machine_learning'
    ],
    'humanities': [
        'formal_logic', 'high_school_european_history', 'high_school_us_history',
        'high_school_world_history', 'international_law', 'jurisprudence', 'logical_fallacies',
        'moral_disputes', 'moral_scenarios', 'philosophy', 'prehistory', 'professional_law',
        'world_religions'
    ],
    'social_sciences': [
        'econometrics', 'high_school_geography', 'high_school_government_and_politics',
        'high_school_macroeconomics', 'high_school_microeconomics', 'high_school_psychology',
        'human_sexuality', 'professional_psychology', 'public_relations', 'security_studies',
        'sociology', 'us_foreign_policy'
    ],
    'other': [
        'business_ethics', 'clinical_knowledge', 'college_medicine', 'global_facts', 'human_aging',
        'management', 'marketing', 'medical_genetics', 'miscellaneous', 'nutrition',
        'professional_accounting', 'professional_medicine', 'virology'
    ]
}

SUBJECT_TO_CATEGORY = {}
for cat, subjects in CATEGORIES.items():
    for s in subjects:
        SUBJECT_TO_CATEGORY[s] = cat


# ---------------------------------------------------------------------------
# Text prompt formatting (matches existing eval format)
# ---------------------------------------------------------------------------

def format_text_prompt(question: str, choices: list) -> str:
    """Format MMLU question as text prompt."""
    text = "Answer the following multiple choice question. Think step by step to work out the correct option, then state your final choice.\n\n"
    text += f"Question: {question}\n\n"
    text += "Choices:\n"
    for i, choice in enumerate(choices):
        text += f"{chr(65 + i)}. {choice}\n"
    text += "\nEnclose only the final answer within <answer> and </answer>. Do not include any additional text inside the tags.\n\nAnswer:"
    return text


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_answer(response: str) -> str:
    """Extract answer letter from model response."""
    if not response:
        return ""
    match = re.search(r'<answer>\s*([A-Ea-e])\s*</answer>', response)
    if match:
        return match.group(1).upper()
    match = re.search(r'<answer>\s*([A-Ea-e])[.\s]', response)
    if match:
        return match.group(1).upper()
    match = re.search(r'\b([A-D])\b', response)
    if match:
        return match.group(1).upper()
    return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--data_dir", type=str, default="./data/mmlu_image",
                        help="Directory with per-subject subdirs containing metadata.json and images")
    parser.add_argument("--output_prefix", type=str, default="./mmlu_distill_lm_only")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--pure_image", action="store_true",
                        help="Image mode: send only rendered image, no user-side text "
                             "(matches paper's Pure Image protocol).")
    args = parser.parse_args()

    # 1. Load data from all subject subdirectories
    data_dir = Path(args.data_dir)
    print(f"Loading MMLU data from {data_dir}...")

    samples = []
    images = []
    global_idx = 0

    subject_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir() and (d / "metadata.json").exists()])
    print(f"  Found {len(subject_dirs)} subjects")

    for subdir in subject_dirs:
        subject_name = subdir.name  # e.g., "abstract_algebra_test"
        with open(subdir / "metadata.json") as f:
            meta = json.load(f)

        for item in meta:
            if args.num_samples and global_idx >= args.num_samples:
                break

            img_name = f"question_{item['index']:04d}.png"
            img = Image.open(subdir / img_name).convert("RGB")
            images.append(img)

            samples.append({
                "question": item["question"],
                "choices": item["choices"],
                "answer_idx": item["answer"],
                "answer_key": chr(65 + item["answer"]),
                "subject": subject_name,
                "global_idx": global_idx,
            })
            global_idx += 1

        if args.num_samples and global_idx >= args.num_samples:
            break

    n = len(samples)
    print(f"  Loaded {n} samples from {len(subject_dirs)} subjects")

    # 2. Load processor for chat template
    print(f"\nLoading processor: {args.base_model}")
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)

    # 3. Build prompts
    print("Building prompts...")
    text_inputs = []
    image_inputs = []

    for i, s in enumerate(samples):
        # Text prompt
        text_prompt = format_text_prompt(s["question"], s["choices"])
        text_messages = [{"role": "user", "content": [{"type": "text", "text": text_prompt}]}]
        text_formatted = processor.apply_chat_template(
            text_messages, tokenize=False, add_generation_prompt=True
        )
        text_inputs.append({"prompt": text_formatted})

        # Image prompt
        if args.pure_image:
            img_content = [{"type": "image", "image": images[i]}]
        else:
            img_content = [
                {"type": "image", "image": images[i]},
                {"type": "text", "text": "Answer the multiple choice question shown in the image. Think step by step to work out the correct option, then enclose only the final answer letter within <answer> and </answer>."},
            ]
        img_messages = [{"role": "user", "content": img_content}]
        img_formatted = processor.apply_chat_template(
            img_messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs.append({
            "prompt": img_formatted,
            "multi_modal_data": {"image": images[i]},
        })

    print(f"  {len(text_inputs)} text + {len(image_inputs)} image prompts ready")

    # 4. Load vLLM with LoRA support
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

    # 5. Run both conditions and save in evaluated format
    for condition_name, inputs, had_image, data_type in [
        ("Fine-tuned + Text", text_inputs, False, "text"),
        ("Fine-tuned + Image", image_inputs, True, "image"),
    ]:
        print(f"\n{'='*60}")
        print(f"Condition: {condition_name} (n={n})")
        print(f"{'='*60}")
        t0 = time.time()
        outputs = llm.generate(inputs, sampling_params, lora_request=lora_request)
        elapsed = time.time() - t0
        print(f"  Inference done in {elapsed:.1f}s ({elapsed/n:.2f}s/sample)")

        predictions = []
        correct_count = 0
        subject_stats = defaultdict(lambda: {"correct": 0, "total": 0})

        for i, output in enumerate(outputs):
            response = output.outputs[0].text.strip()
            fr = getattr(output.outputs[0], "finish_reason", None)
            pred_letter = extract_answer(response)
            gt_key = samples[i]["answer_key"]
            correct = pred_letter == gt_key
            subject = samples[i]["subject"]

            if correct:
                correct_count += 1
            subject_stats[subject]["total"] += 1
            if correct:
                subject_stats[subject]["correct"] += 1

            predictions.append(make_record(
                sample_idx=samples[i]["global_idx"],
                question=samples[i]["question"],
                choices=samples[i]["choices"],
                ground_truth=samples[i]["answer_idx"],   # int 0..3 (v2.3.1 MMLU style)
                parsed_response=pred_letter,
                raw_response=response,
                is_correct=correct,
                metadata={
                    "subject": subject,
                    "answer_key": samples[i]["answer_key"],
                    "had_image": had_image,
                },
                dataset_name=subject,
                finish_reason=fr,
            ))

        accuracy = correct_count / n
        print(f"\n  Overall Accuracy: {accuracy:.1%} ({correct_count}/{n})")
        print(f"  Time: {elapsed:.1f}s ({elapsed/n:.2f}s/sample)")

        # Per-category accuracy
        cat_stats = defaultdict(lambda: {"correct": 0, "total": 0})
        for subj, stats in subject_stats.items():
            # Strip _test suffix for category lookup
            subj_clean = subj.replace("_test", "")
            cat = SUBJECT_TO_CATEGORY.get(subj_clean, "other")
            cat_stats[cat]["correct"] += stats["correct"]
            cat_stats[cat]["total"] += stats["total"]

        print(f"\n  Per-category accuracy:")
        for cat in ["stem", "humanities", "social_sciences", "other"]:
            if cat_stats[cat]["total"] > 0:
                cat_acc = cat_stats[cat]["correct"] / cat_stats[cat]["total"]
                print(f"    {cat:<20} {cat_acc:.1%} ({cat_stats[cat]['correct']}/{cat_stats[cat]['total']})")

        # Per-subject accuracy (top/bottom 5)
        subject_accs = {}
        for subj, stats in sorted(subject_stats.items()):
            if stats["total"] > 0:
                subject_accs[subj] = stats["correct"] / stats["total"]

        sorted_subjects = sorted(subject_accs.items(), key=lambda x: x[1])
        print(f"\n  Bottom 5 subjects:")
        for subj, acc in sorted_subjects[:5]:
            s = subject_stats[subj]
            print(f"    {subj:<45} {acc:.1%} ({s['correct']}/{s['total']})")
        print(f"  Top 5 subjects:")
        for subj, acc in sorted_subjects[-5:]:
            s = subject_stats[subj]
            print(f"    {subj:<45} {acc:.1%} ({s['correct']}/{s['total']})")

        evaluated = make_evaluated(
            benchmark="mmlu", mode=data_type,
            model_name=args.base_model,
            temperature=0.0, max_tokens=args.max_tokens,
            eval_mode="strict",
            records=predictions,
            per_subject=subject_stats,
            per_category=cat_stats,
        )

        output_file = f"{args.output_prefix}_{data_type}_evaluated.json"
        with open(output_file, "w") as f:
            json.dump(evaluated, f, indent=2)
        print(f"  Saved to {output_file}")

    print("\nDone!")


if __name__ == "__main__":
    main()
