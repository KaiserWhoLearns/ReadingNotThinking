"""
Generate self-distillation data for GSM8K: run Qwen3-VL-8B-Instruct in TEXT
mode on all ~7.5K train questions, save ALL responses (correct AND incorrect).

Uses vLLM for fast batch inference (text-only, no images).

Output format (JSON array):
[
  {
    "question": "...",
    "original_answer": "...",
    "ground_truth": "42",
    "model_response": "...",
    "model_answer": "42",
    "is_correct": true/false
  },
  ...
]

Usage:
    python generate_gsm8k_distill_data.py
    python generate_gsm8k_distill_data.py --output ./output/gsm8k_distill.json
    python generate_gsm8k_distill_data.py --max_samples 100  # smoke test
"""

import argparse
import json
import re
import time


ANSWER_INSTRUCTION = (
    "\nEnclose only the final answer within <answer> and </answer>."
    " Do not include any additional text inside the tags."
)


def extract_numeric_answer(text: str) -> str:
    """Extract numeric answer from <answer>...</answer> tags."""
    if not text:
        return ""
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', text, re.DOTALL)
    if match:
        ans = match.group(1).strip().replace(",", "").replace("$", "")
        return ans
    return ""


def extract_gsm8k_ground_truth(answer_text: str) -> str:
    """Extract ground truth number from GSM8K answer field (after ####)."""
    parts = answer_text.split("####")
    if len(parts) >= 2:
        return parts[-1].strip().replace(",", "").replace("$", "")
    return ""


def main():
    parser = argparse.ArgumentParser(
        description="Generate GSM8K self-distillation data (ALL responses, not just correct)"
    )
    parser.add_argument("--output", type=str, default="./output/gsm8k_distill_all.json")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=2048)
    args = parser.parse_args()

    # 1. Load GSM8K train
    from datasets import load_dataset

    print("Loading GSM8K train from HuggingFace...")
    ds = load_dataset("openai/gsm8k", "main", split="train")
    print(f"  Total: {len(ds)} samples")

    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
        print(f"  Using: {len(ds)} samples")

    # 2. Format text prompts
    print("Formatting text prompts...")
    messages_batch = []
    questions = []
    original_answers = []
    ground_truths = []

    for item in ds:
        question = item["question"]
        if not question:
            continue
        text_prompt = question + ANSWER_INSTRUCTION
        messages_batch.append([{"role": "user", "content": text_prompt}])
        questions.append(question)
        original_answers.append(item["answer"])
        ground_truths.append(extract_gsm8k_ground_truth(item["answer"]))

    print(f"  {len(messages_batch)} valid prompts")

    # 3. Run vLLM batch inference (text-only)
    print(f"\nLoading vLLM model: {args.model}")
    from vllm import LLM, SamplingParams

    # Throughput-tuned for text-only teacher rollout on H100 80GB.
    # max_model_len=8192 to leave headroom for long GSM8K CoTs (~1500 tokens).
    llm = LLM(
        model=args.model,
        max_model_len=8192,
        dtype="bfloat16",
        gpu_memory_utilization=0.95,
        max_num_seqs=128,
        trust_remote_code=True,
        enforce_eager=False,
    )
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )

    print(f"Running batch inference on {len(messages_batch)} samples...")
    t0 = time.time()
    outputs = llm.chat(
        messages=messages_batch,
        sampling_params=sampling_params,
        use_tqdm=True,
    )
    elapsed = time.time() - t0
    print(f"  Inference done in {elapsed:.1f}s ({elapsed/len(messages_batch):.2f}s/sample)")

    # 4. Collect ALL responses (correct AND incorrect)
    print("\nProcessing responses (keeping ALL)...")
    correct_count = 0
    empty_count = 0
    truncated_count = 0
    distill_data = []

    for i, output in enumerate(outputs):
        response = output.outputs[0].text.strip()
        model_answer = extract_numeric_answer(response)
        gt = ground_truths[i]
        is_correct = (model_answer == gt) if model_answer and gt else False

        finish_reason = getattr(output.outputs[0], "finish_reason", None)
        truncated = (finish_reason == "length") and "</answer>" not in response
        if truncated:
            truncated_count += 1

        if is_correct:
            correct_count += 1
        if not response:
            empty_count += 1

        distill_data.append({
            "question": questions[i],
            "original_answer": original_answers[i],
            "ground_truth": gt,
            "model_response": response,
            "model_answer": model_answer,
            "is_correct": is_correct,
            "finish_reason": finish_reason,
            "truncated": truncated,
        })

    total = len(distill_data)
    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"  Total: {total}")
    print(f"  Correct: {correct_count}/{total} ({100*correct_count/total:.1f}%)")
    print(f"  Wrong:   {total - correct_count}/{total} ({100*(total - correct_count)/total:.1f}%)")
    print(f"  Empty:   {empty_count}")
    print(f"  Truncated (hit max_tokens, no </answer>): {truncated_count}/{total} "
          f"({100*truncated_count/total:.1f}%)")
    if truncated_count > 0:
        print(f"  WARNING: {truncated_count} samples were truncated mid-CoT — "
              f"raise --max_tokens (currently {args.max_tokens}) if this rate is high.")
    print(f"  Time: {elapsed:.0f}s ({elapsed/total:.2f}s/sample)")

    # 5. Save ALL responses
    with open(args.output, "w") as f:
        json.dump(distill_data, f, indent=2)
    print(f"\nSaved {total} samples to {args.output}")
    print("Done!")


if __name__ == "__main__":
    main()
