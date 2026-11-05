#!/usr/bin/env python3
"""
GPT-5.2 Error Annotation Script

This script takes the labeled errors from VSLM-Errors.csv and uses GPT-5.2 to annotate them.
It then computes Cohen's kappa between GPT-5.2 and human annotations.

Usage:
    python annotate_errors_gpt5.py
"""

import csv
import os
import json
from pathlib import Path
from openai import OpenAI
from sklearn.metrics import cohen_kappa_score

# Load API key from .env file
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    with open(env_path) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                key, value = line.strip().split("=", 1)
                os.environ[key] = value

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# GPT-5.2 model ID consistent with the paper (sections/3_DataSetup_new.tex)
MODEL_ID = "gpt-5.2-2025-12-11"

# Error categories from Section 5 of the paper
ERROR_CATEGORIES = [
    "Conceptual/FactualRecall",
    "Incomplete/Partial",
    "Calculation/Mathematical",
    "Format/Output",
    "Reasoning",
    "Question Interpretation",
    "Incorrect Rationale",
    "MISC",
]

SYSTEM_PROMPT = """You are an expert error analyst classifying why a model got a question wrong.

## Categories

1. **Conceptual/FactualRecall**: The model states or relies on an INCORRECT FACT or MISCONCEPTION that you can explicitly identify. You must be able to say "The model incorrectly believes X, but the correct fact is Y." This includes questions asking about definitions of concepts. Examples: wrong definitions, incorrect historical dates, misattributed quotes, wrong scientific facts, confusing one entity/concept with another.

2. **Reasoning**: The model's LOGIC or INFERENCE is flawed. This includes: drawing wrong conclusions, faulty causal reasoning, misapplying a doctrine/rule/principle to a situation, flawed moral/legal/logical judgment, or making analytical errors. Use this when the model reasons through the problem but reaches wrong conclusions WITHOUT stating an explicit factual error. Misapplying a legal doctrine, misapplying economic principles, or incorrect logical inference = Reasoning.

3. **Calculation/Mathematical**: Errors involving NUMBERS or FORMULAS. This includes: arithmetic mistakes (2+2=5), using the wrong formula, miscalculating values, or errors in mathematical reasoning or derivation. If the question involves numerical computation and the model gets the numbers wrong, use this category.

4. **Incomplete/Partial**: The response is EMPTY, TRUNCATED, or lacks a parsable answer.

5. **Format/Output**: The model's answer CONTENT is correct but formatting is wrong (missing tags, wrong structure). NEVER use this if the answer is wrong.

6. **Question Interpretation**: The model MISREAD the question itself. RARELY USED.

7. **Incorrect Rationale**: ONLY use when: (a) the model's final answer EXACTLY MATCHES the gold answer, AND (b) the reasoning contradicts the answer. If the answer is WRONG, this category CANNOT apply.

8. **MISC**: Truly uncategorizable. RARELY USED.

## Critical Rules

1. **FIRST check if the model's answer matches the gold answer.** If the answer is WRONG (doesn't match gold), you CANNOT use "Incorrect Rationale" or "Format/Output".

2. **Most errors are either Conceptual/FactualRecall or Reasoning.** These two categories cover ~90% of errors.

3. **Conceptual/FactualRecall vs Reasoning distinction:**
   - Conceptual/FactualRecall: Model states an incorrect fact (e.g., "The Denver boot is used in Brooklyn" - factually wrong)
   - Reasoning: Model misapplies correct knowledge (e.g., knows a legal doctrine but applies it incorrectly to the case)

4. **Calculation/Mathematical**: Use for ANY error involving numbers, formulas, or mathematical reasoning - including using the wrong formula or miscounting.

5. **When the gold answer is a number (like 0, 1, 2, 3) representing a multiple choice option:**
   - Compare model's selected letter (A, B, C, D) to the gold number (0=A, 1=B, 2=C, 3=D)
   - If they don't match, the answer is WRONG

## Your Task

First, verify: Does the model's answer match the gold answer? Then classify the error type.

**Category:** <one of: Conceptual/FactualRecall, Reasoning, Calculation/Mathematical, Incomplete/Partial, Format/Output, Question Interpretation, Incorrect Rationale, MISC>"""


def classify_error(input_text: str, model_output: str, gold_answer: str) -> tuple[str, str]:
    """Use GPT-5.2 to classify an error into one of the defined categories.

    Returns:
        tuple: (normalized_label, raw_reasoning) where raw_reasoning includes the model's full response
    """
    user_prompt = f"""Classify this error:

**Input (Question):**
{input_text}

**Model's Output:**
{model_output}

**Gold/Correct Answer:**
{gold_answer}

Analyze the error and classify it."""

    try:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_completion_tokens=500,
        )
        raw_response = response.choices[0].message.content.strip()

        # Parse the label from the response
        label = parse_label_from_response(raw_response)

        return normalize_label(label), raw_response
    except Exception as e:
        print(f"Error calling GPT-5.2: {e}")
        return "MISC", f"Error: {e}"


def parse_label_from_response(response: str) -> str:
    """Parse the category label from GPT-5.2's response."""
    import re

    # Look for **Category:** pattern
    match = re.search(r'\*\*Category:\*\*\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Fallback: look for "Category:" without bold
    match = re.search(r'Category:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Last resort: return the last line which might be the category
    lines = [l.strip() for l in response.strip().split('\n') if l.strip()]
    if lines:
        return lines[-1]

    return "MISC"


def normalize_label(raw_label: str) -> str:
    """Normalize GPT-5.2's output to match the standard category names."""
    label_lower = raw_label.lower()

    if "conceptual" in label_lower or "factual" in label_lower:
        return "Conceptual/FactualRecall"
    elif "incomplete" in label_lower or "partial" in label_lower:
        return "Incomplete/Partial"
    elif "calculation" in label_lower or "mathematical" in label_lower or "arithmetic" in label_lower:
        return "Calculation/Mathematical"
    elif "format" in label_lower or "output" in label_lower:
        return "Format/Output"
    elif "reasoning" in label_lower and "incorrect" not in label_lower:
        return "Reasoning"
    elif "question" in label_lower or "interpretation" in label_lower:
        return "Question Interpretation"
    elif "incorrect rationale" in label_lower or "rationale" in label_lower:
        return "Incorrect Rationale"
    else:
        return "MISC"


def load_labeled_errors(csv_path: str) -> list[dict]:
    """Load only the rows that have human labels (excluding MISC)."""
    labeled_errors = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            human_label = row.get("Label", "").strip()
            # Only include rows with labels, excluding MISC
            if human_label and human_label.upper() != "MISC":
                labeled_errors.append({
                    "input": row.get("input", ""),
                    "model_raw_output": row.get("model_raw_output", ""),
                    "gold_answer": row.get("gold_answer", ""),
                    "human_label": human_label,
                    "source": row.get("source", ""),
                    "sample_idx": row.get("sample_idx", ""),
                })
    return labeled_errors


def normalize_human_label(label: str) -> str:
    """Normalize human labels to match GPT-5.2 labels for comparison."""
    label_lower = label.lower()

    if "conceptual" in label_lower or "factual" in label_lower:
        return "Conceptual/FactualRecall"
    elif "incomplete" in label_lower or "partial" in label_lower:
        return "Incomplete/Partial"
    elif "calculation" in label_lower or "mathematical" in label_lower:
        return "Calculation/Mathematical"
    elif "format" in label_lower or "output" in label_lower:
        return "Format/Output"
    elif "reasoning" in label_lower and "incorrect" not in label_lower:
        return "Reasoning"
    elif "question" in label_lower or "interpretation" in label_lower:
        return "Question Interpretation"
    elif "incorrect rationale" in label_lower or "rationale" in label_lower:
        return "Incorrect Rationale"
    else:
        return "MISC"


def main():
    csv_path = Path(__file__).parent / "VSLM-Errors.csv"
    output_path = Path(__file__).parent / "VSLM-Errors-GPT5-Annotated.csv"

    print(f"Loading labeled errors from {csv_path}...")
    labeled_errors = load_labeled_errors(csv_path)
    print(f"Found {len(labeled_errors)} errors with human labels")

    if len(labeled_errors) == 0:
        print("No labeled errors found. Exiting.")
        return

    # Annotate each error with GPT-5.2
    print(f"\nAnnotating errors with GPT-5.2 ({MODEL_ID})...")
    human_labels = []
    gpt5_labels = []

    for i, error in enumerate(labeled_errors):
        print(f"  Processing {i+1}/{len(labeled_errors)}...", end=" ")

        gpt5_label, gpt5_reasoning = classify_error(
            error["input"],
            error["model_raw_output"],
            error["gold_answer"]
        )
        error["gpt5_label"] = gpt5_label
        error["gpt5_reasoning"] = gpt5_reasoning

        # Normalize labels for comparison
        human_normalized = normalize_human_label(error["human_label"])
        human_labels.append(human_normalized)
        gpt5_labels.append(gpt5_label)

        match = "✓" if human_normalized == gpt5_label else "✗"
        print(f"Human: {human_normalized}, GPT-5.2: {gpt5_label} [{match}]")

    # Save annotated results
    print(f"\nSaving annotated results to {output_path}...")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["input", "model_raw_output", "gold_answer", "human_label", "gpt5_label", "gpt5_reasoning", "source", "sample_idx"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(labeled_errors)

    # Compute Cohen's kappa
    print("\n" + "=" * 60)
    print("COHEN'S KAPPA ANALYSIS")
    print("=" * 60)

    kappa = cohen_kappa_score(human_labels, gpt5_labels)
    print(f"\nCohen's Kappa: {kappa:.4f}")

    # Interpretation of kappa
    if kappa < 0:
        interpretation = "Less than chance agreement"
    elif kappa < 0.20:
        interpretation = "Slight agreement"
    elif kappa < 0.40:
        interpretation = "Fair agreement"
    elif kappa < 0.60:
        interpretation = "Moderate agreement"
    elif kappa < 0.80:
        interpretation = "Substantial agreement"
    else:
        interpretation = "Almost perfect agreement"

    print(f"Interpretation: {interpretation}")

    # Compute agreement statistics
    agreement = sum(1 for h, g in zip(human_labels, gpt5_labels) if h == g)
    total = len(human_labels)
    print(f"\nRaw Agreement: {agreement}/{total} ({100*agreement/total:.1f}%)")

    # Confusion matrix summary
    print("\nLabel Distribution:")
    print("-" * 40)
    from collections import Counter
    human_counts = Counter(human_labels)
    gpt5_counts = Counter(gpt5_labels)

    all_labels = sorted(set(human_labels) | set(gpt5_labels))
    print(f"{'Label':<25} {'Human':>8} {'GPT-5.2':>8}")
    print("-" * 40)
    for label in all_labels:
        print(f"{label:<25} {human_counts.get(label, 0):>8} {gpt5_counts.get(label, 0):>8}")

    print("\n" + "=" * 60)
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
