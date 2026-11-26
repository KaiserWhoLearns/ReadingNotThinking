"""
Full MMLU evaluation for InternVL3-8B with LoRA adapter.

Mirrors validate_mmlu_vllm.py structurally. Uses vLLM's `LLM.chat()` API,
which handles InternVL3's chat template + image-token expansion natively.
Auto-fallback to merged-adapter load if vLLM rejects LoRA on InternVL3.

Usage:
    python validate_mmlu_internvl_vllm.py \
        --lora_path ./output/internvl3_mmlu_lm_only \
        --data_dir ./data/mmlu_image \
        --output_prefix ./results/mmlu_internvl3_mmlutrain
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
import time
from collections import defaultdict
from pathlib import Path
from PIL import Image
from vllm import SamplingParams

from internvl3_eval_common import (
    load_internvl_with_lora,
    cleanup_merged_dir,
    build_text_messages,
    build_image_messages,
    extract_letter,
)
from eval_output import make_record, make_evaluated


def format_text_prompt(question, choices):
    labels = ["A", "B", "C", "D"]
    cs = "\n".join(f"{labels[i]}. {c}" for i, c in enumerate(choices[:4]))
    return (
        f"Answer the following multiple choice question. "
        f"Think step by step to work out the correct option, then state your final choice.\n\n"
        f"Question: {question}\n\nChoices:\n{cs}"
        f"\nEnclose only the final answer within <answer> and </answer>."
        f" Do not include any additional text inside the tags.\n\nAnswer:"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="OpenGVLab/InternVL3-8B")
    parser.add_argument("--data_dir", type=str, default="./data/mmlu_image")
    parser.add_argument("--output_prefix", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--gpu_memory", type=float, default=0.9)
    parser.add_argument("--pure_image", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    print(f"Loading MMLU data from {data_dir}...")
    samples, images = [], []
    global_idx = 0
    subject_dirs = sorted([d for d in data_dir.iterdir()
                           if d.is_dir() and (d / "metadata.json").exists()])
    print(f"  Found {len(subject_dirs)} subjects")
    for subdir in subject_dirs:
        with open(subdir / "metadata.json") as f:
            meta = json.load(f)
        for item in meta:
            if args.num_samples and global_idx >= args.num_samples:
                break
            img = Image.open(subdir / f"question_{item['index']:04d}.png").convert("RGB")
            images.append(img)
            samples.append({
                "question": item["question"],
                "choices": item["choices"],
                "answer_idx": item["answer"],
                "answer_key": chr(65 + item["answer"]),
                "subject": subdir.name,
                "global_idx": global_idx,
            })
            global_idx += 1
        if args.num_samples and global_idx >= args.num_samples:
            break
    n = len(samples)
    print(f"  Loaded {n} samples")

    llm, lora_request = load_internvl_with_lora(
        args.base_model, args.lora_path,
        gpu_memory=args.gpu_memory, max_model_len=4096,
    )
    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    text_msgs = [build_text_messages(format_text_prompt(s["question"], s["choices"]))
                 for s in samples]
    image_msgs = [build_image_messages(images[i],
                                        "Answer the multiple choice question shown in the image. Think step by step to work out the correct option, then enclose only the final answer letter within <answer> and </answer>.",
                                        pure_image=args.pure_image)
                  for i in range(n)]

    os.makedirs(os.path.dirname(args.output_prefix) or ".", exist_ok=True)

    for cond, msgs, had_image, data_type in [
        ("Fine-tuned + Text",  text_msgs,  False, "text"),
        ("Fine-tuned + Image", image_msgs, True,  "image"),
    ]:
        print(f"\n=== {cond} (n={n}) ===")
        t0 = time.time()
        chat_kwargs = {"sampling_params": sampling_params}
        if lora_request is not None:
            chat_kwargs["lora_request"] = lora_request
        outputs = llm.chat(msgs, **chat_kwargs)
        elapsed = time.time() - t0
        print(f"  Done in {elapsed:.1f}s ({elapsed/max(n,1):.2f}s/sample)")

        records, correct = [], 0
        subj_stats = defaultdict(lambda: {"correct": 0, "total": 0})
        for i, output in enumerate(outputs):
            response = output.outputs[0].text.strip()
            fr = getattr(output.outputs[0], "finish_reason", None)
            pred = extract_letter(response, max_letter="D")
            gt = samples[i]["answer_key"]
            ok = pred == gt
            if ok:
                correct += 1
            subj_stats[samples[i]["subject"]]["total"] += 1
            if ok:
                subj_stats[samples[i]["subject"]]["correct"] += 1
            records.append(make_record(
                sample_idx=samples[i]["global_idx"],
                question=samples[i]["question"],
                choices=samples[i]["choices"],
                ground_truth=samples[i]["answer_idx"],   # int 0..3 (v2.3.1 MMLU style)
                parsed_response=pred,
                raw_response=response,
                is_correct=ok,
                metadata={
                    "subject": samples[i]["subject"],
                    "answer_key": samples[i]["answer_key"],
                    "had_image": had_image,
                },
                dataset_name=samples[i]["subject"],
                finish_reason=fr,
            ))

        acc = correct / max(n, 1)
        print(f"  Accuracy: {acc:.1%} ({correct}/{n})")

        out_file = f"{args.output_prefix}_{data_type}_evaluated.json"
        evaluated = make_evaluated(
            benchmark="mmlu", mode=data_type,
            model_name=args.base_model,
            temperature=0.0, max_tokens=args.max_tokens,
            eval_mode="strict",
            records=records,
            per_subject=subj_stats,
        )
        with open(out_file, "w") as f:
            json.dump(evaluated, f, indent=2)
        print(f"  Saved to {out_file}")

    print("\nDone.")


if __name__ == "__main__":
    main()
