#!/usr/bin/env python3
"""
Convert QASPER and SQuAD detailed_results.json files to v2 format
for use with phase3_classify_errors.py.

These files have nested structure with paper_results/context_results
and use f1_score/exact_match instead of is_correct. This script flattens them
into the v2 predictions format.

Since these are open-ended QA (not multiple choice), we use predicted_answer
as raw_response, and use a GPT-eval score or F1 threshold to determine is_correct.
"""

import json
import os


# Map directory names to (model_canonical, mode)
SQUAD_FILE_MAP = {
    # pure_text
    "squad_pure_text_results_gpt": ("gpt52", "text"),
    "squad_pure_text_results_qwen_7b": ("qwen7b", "text"),
    "squad_pure_text_results_qwen_32b": ("qwen32b", "text"),
    "squad_results_pure_text_internvl": ("internlm", "text"),
    "squad_pure_text_results_pixtral": ("pixtral", "text"),
    # instr_img
    "squad_results_intr_img_gpt": ("gpt52", "mixed"),
    "squad_instr_img_results_qwen_7b": ("qwen7b", "mixed"),
    "squad_instr_img_results_qwen_32b": ("qwen32b", "mixed"),
    "squad_results_instr_img_internvl": ("internlm", "mixed"),
    "squad_instr_img_results_pixtral": ("pixtral", "mixed"),
    # pure_img
    "squad_results_pure_img_gpt": ("gpt52", "image"),
    "squad_results_pure_img_qwen_7B": ("qwen7b", "image"),
    "squad_results_pure_img_qwen_32B": ("qwen32b", "image"),
    "squad_results_pure_img_internvl": ("internlm", "image"),
    "squad_results_pure_img_pixtral": ("pixtral", "image"),
}


def convert_squad_file(filepath, model_name, mode, gpt_eval_filepath=None):
    """Convert a SQuAD detailed_results.json to v2 format predictions."""
    with open(filepath) as f:
        data = json.load(f)

    # Try to load gpt_eval for scores
    gpt_scores = {}
    if gpt_eval_filepath and os.path.exists(gpt_eval_filepath):
        with open(gpt_eval_filepath) as f:
            eval_data = json.load(f)
        for ctx in eval_data.get("context_results", []):
            for r in ctx.get("results", []):
                gpt_scores[r["question_id"]] = r.get("gpt_score", None)

    predictions = []
    idx = 0
    for ctx in data.get("context_results", []):
        for r in ctx.get("results", []):
            gpt_score = gpt_scores.get(r["question_id"])
            if gpt_score is not None:
                is_correct = gpt_score >= 0.5
            else:
                is_correct = r.get("f1_score", 0) >= 0.5

            gold = "; ".join(r.get("gold_answers", [])[:3])

            predictions.append({
                "idx": idx,
                "sample_idx": idx,
                "question": r["question"],
                "ground_truth": gold,
                "raw_response": r.get("predicted_answer", ""),
                "is_correct": is_correct,
                "dataset_name": "squad",
                "choices": [],
                "f1_score": r.get("f1_score", 0),
                "question_id": r.get("question_id", ""),
            })
            idx += 1

    return {
        "model_name": model_name,
        "dataset_name": "squad",
        "total_samples": len(predictions),
        "predictions": predictions,
    }


def find_detailed_results(directory):
    """Find the detailed_results.json file in a directory."""
    for f in os.listdir(directory):
        if f.endswith("detailed_results.json") and "gpt_eval" not in f and ".acc." not in f:
            return os.path.join(directory, f)
    return None


def find_gpt_eval_file(directory):
    """Find the gpt_eval detailed_results file."""
    for f in os.listdir(directory):
        if "gpt_eval" in f and f.endswith(".json"):
            return os.path.join(directory, f)
    return None


def main():
    base_output = os.path.join(os.path.dirname(__file__), "..", "output")
    squad_base = os.path.join(base_output, "SQUAD")
    v2_squad_dir = os.path.join(base_output, "v2_squad_complete")
    os.makedirs(v2_squad_dir, exist_ok=True)

    print("=== Converting SQuAD ===")
    for rel_path, (model, mode) in SQUAD_FILE_MAP.items():
        full_dir = os.path.join(squad_base, rel_path)
        if not os.path.isdir(full_dir):
            print(f"  SKIP (not found): {rel_path}")
            continue
        results_file = find_detailed_results(full_dir)
        if not results_file:
            print(f"  SKIP (no detailed_results): {rel_path}")
            continue
        gpt_eval_file = find_gpt_eval_file(full_dir)
        v2_data = convert_squad_file(results_file, model, mode, gpt_eval_file)
        n_errors = sum(1 for p in v2_data["predictions"] if not p["is_correct"])
        out_name = f"v2_squad_{model}_{mode}.json"
        out_path = os.path.join(v2_squad_dir, out_name)
        with open(out_path, "w") as f:
            json.dump(v2_data, f, indent=2)
        print(f"  {out_name}: {v2_data['total_samples']} samples, {n_errors} errors")

    print(f"\nDone! Files written to: {v2_squad_dir}/")


if __name__ == "__main__":
    main()
