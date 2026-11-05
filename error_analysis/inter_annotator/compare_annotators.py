#!/usr/bin/env python3
"""
Compare annotations from Human, GPT-5.2, and Claude.
Computes pairwise Cohen's kappa and overall agreement statistics.
"""

import csv
from collections import Counter
from pathlib import Path
from sklearn.metrics import cohen_kappa_score, confusion_matrix
import numpy as np

# Import Claude's annotations
from claude_annotations import CLAUDE_ANNOTATIONS


def normalize_label(label: str) -> str:
    """Normalize labels to standard categories."""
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


def load_gpt5_annotations(csv_path: str) -> dict:
    """Load GPT-5.2 annotations from the CSV file."""
    annotations = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sample_idx = row.get("sample_idx", "").strip()
            gpt5_label = row.get("gpt5_label", "").strip()
            human_label = row.get("human_label", "").strip()
            if sample_idx and gpt5_label and human_label:
                annotations[sample_idx] = {
                    "human": normalize_label(human_label),
                    "gpt5": normalize_label(gpt5_label),
                }
    return annotations


def main():
    csv_path = Path(__file__).parent / "VSLM-Errors-GPT5-Annotated.csv"

    print("Loading GPT-5.2 annotations...")
    gpt5_annotations = load_gpt5_annotations(csv_path)

    # Build Claude's annotations dict
    claude_labels = {idx: normalize_label(label) for idx, label, _ in CLAUDE_ANNOTATIONS}

    # Find common sample_idx between all three annotators
    common_indices = set(gpt5_annotations.keys()) & set(claude_labels.keys())
    print(f"\nFound {len(common_indices)} samples with all three annotations")

    # Extract labels for comparison
    human_labels = []
    gpt5_labels = []
    claude_labels_list = []

    for idx in sorted(common_indices):
        human_labels.append(gpt5_annotations[idx]["human"])
        gpt5_labels.append(gpt5_annotations[idx]["gpt5"])
        claude_labels_list.append(claude_labels[idx])

    print("\n" + "=" * 70)
    print("INTER-ANNOTATOR AGREEMENT ANALYSIS")
    print("=" * 70)

    # Pairwise Cohen's Kappa
    print("\n--- Pairwise Cohen's Kappa ---")

    kappa_human_gpt5 = cohen_kappa_score(human_labels, gpt5_labels)
    kappa_human_claude = cohen_kappa_score(human_labels, claude_labels_list)
    kappa_gpt5_claude = cohen_kappa_score(gpt5_labels, claude_labels_list)

    def interpret_kappa(k):
        if k < 0:
            return "Less than chance"
        elif k < 0.20:
            return "Slight"
        elif k < 0.40:
            return "Fair"
        elif k < 0.60:
            return "Moderate"
        elif k < 0.80:
            return "Substantial"
        else:
            return "Almost perfect"

    print(f"\n  Human vs GPT-5.2:  κ = {kappa_human_gpt5:.4f} ({interpret_kappa(kappa_human_gpt5)} agreement)")
    print(f"  Human vs Claude:   κ = {kappa_human_claude:.4f} ({interpret_kappa(kappa_human_claude)} agreement)")
    print(f"  GPT-5.2 vs Claude: κ = {kappa_gpt5_claude:.4f} ({interpret_kappa(kappa_gpt5_claude)} agreement)")

    # Raw Agreement
    print("\n--- Raw Agreement (% matching) ---")

    def raw_agreement(a, b):
        return sum(1 for x, y in zip(a, b) if x == y) / len(a) * 100

    agree_human_gpt5 = raw_agreement(human_labels, gpt5_labels)
    agree_human_claude = raw_agreement(human_labels, claude_labels_list)
    agree_gpt5_claude = raw_agreement(gpt5_labels, claude_labels_list)

    print(f"\n  Human vs GPT-5.2:  {agree_human_gpt5:.1f}%")
    print(f"  Human vs Claude:   {agree_human_claude:.1f}%")
    print(f"  GPT-5.2 vs Claude: {agree_gpt5_claude:.1f}%")

    # Three-way agreement
    three_way = sum(1 for h, g, c in zip(human_labels, gpt5_labels, claude_labels_list) if h == g == c)
    print(f"\n  Three-way agreement: {three_way}/{len(human_labels)} ({100*three_way/len(human_labels):.1f}%)")

    # Label distributions
    print("\n--- Label Distribution by Annotator ---")
    print("-" * 70)

    human_counts = Counter(human_labels)
    gpt5_counts = Counter(gpt5_labels)
    claude_counts = Counter(claude_labels_list)

    all_labels = sorted(set(human_labels) | set(gpt5_labels) | set(claude_labels_list))

    print(f"{'Label':<28} {'Human':>8} {'GPT-5.2':>8} {'Claude':>8}")
    print("-" * 70)
    for label in all_labels:
        print(f"{label:<28} {human_counts.get(label, 0):>8} {gpt5_counts.get(label, 0):>8} {claude_counts.get(label, 0):>8}")

    # Disagreement analysis
    print("\n--- Disagreement Patterns ---")
    print("-" * 70)

    # Cases where Human and Claude agree but GPT-5.2 disagrees
    hc_agree_g_diff = sum(1 for h, g, c in zip(human_labels, gpt5_labels, claude_labels_list) if h == c and h != g)
    # Cases where Human and GPT-5.2 agree but Claude disagrees
    hg_agree_c_diff = sum(1 for h, g, c in zip(human_labels, gpt5_labels, claude_labels_list) if h == g and h != c)
    # Cases where GPT-5.2 and Claude agree but Human disagrees
    gc_agree_h_diff = sum(1 for h, g, c in zip(human_labels, gpt5_labels, claude_labels_list) if g == c and g != h)
    # All three disagree
    all_differ = sum(1 for h, g, c in zip(human_labels, gpt5_labels, claude_labels_list) if h != g and g != c and h != c)

    print(f"\n  Human & Claude agree, GPT-5.2 differs: {hc_agree_g_diff}")
    print(f"  Human & GPT-5.2 agree, Claude differs:  {hg_agree_c_diff}")
    print(f"  GPT-5.2 & Claude agree, Human differs: {gc_agree_h_diff}")
    print(f"  All three disagree:                    {all_differ}")

    # Show specific disagreements
    print("\n--- Sample Disagreements (first 10) ---")
    print("-" * 70)

    count = 0
    for idx in sorted(common_indices):
        h = gpt5_annotations[idx]["human"]
        g = gpt5_annotations[idx]["gpt5"]
        c = claude_labels[idx]
        if h != g or h != c or g != c:
            count += 1
            if count <= 10:
                print(f"\nSample {idx}:")
                print(f"  Human:   {h}")
                print(f"  GPT-5.2: {g}")
                print(f"  Claude:  {c}")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"""
Cohen's Kappa Summary:
  - Human vs GPT-5.2:  {kappa_human_gpt5:.4f} ({interpret_kappa(kappa_human_gpt5)})
  - Human vs Claude:   {kappa_human_claude:.4f} ({interpret_kappa(kappa_human_claude)})
  - GPT-5.2 vs Claude: {kappa_gpt5_claude:.4f} ({interpret_kappa(kappa_gpt5_claude)})

Raw Agreement:
  - Human vs GPT-5.2:  {agree_human_gpt5:.1f}%
  - Human vs Claude:   {agree_human_claude:.1f}%
  - GPT-5.2 vs Claude: {agree_gpt5_claude:.1f}%
  - Three-way:         {100*three_way/len(human_labels):.1f}%
""")


if __name__ == "__main__":
    main()
