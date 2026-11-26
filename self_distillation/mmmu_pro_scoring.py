"""Answer extraction for MMMU-Pro evaluation.

Kept free of vLLM/torch imports so rescore_mmmu_pro.py can re-score saved
results on machines without GPU dependencies.
"""
import ast
import re

CHOICE_LABELS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']


def sample_max_letter(options):
    """Letter range for answer extraction, from the sample's own option count.

    MMMU-Pro's vision split is mostly 10-option (52.9% of answers are E-J),
    and even "standard (4 options)" contains 227 items with 5-9 options (56
    with ground truth beyond D), so any fixed range silently zeroes samples.
    Accepts the options list or its string repr; falls back to 'J' if absent.
    Floor of 'D' so degenerate 2-3 option items don't over-restrict patterns.
    """
    if isinstance(options, str):
        try:
            options = ast.literal_eval(options)
        except (ValueError, SyntaxError):
            options = None
    if not options:
        return 'J'
    return CHOICE_LABELS[min(max(len(options) - 1, 3), len(CHOICE_LABELS) - 1)]


def extract_letter(text, max_letter='J'):
    """Extract the answer letter. Tries patterns in order of specificity:
    1. Tagged: <answer>X</answer>
    2. Markdown bold final-answer: **Final Answer: X**
    3. Common answer phrases: "Final/Correct/The answer is X"
    4. Last-line answer: a letter alone or with parens at the END of response
    5. Fallback: LAST occurrence of an in-range bareword (better than first —
       model often concludes with the letter)
    """
    if not text:
        return ""
    upper = max_letter.upper()
    LO = upper.lower()
    # 1. Tagged
    for pat in (
        rf"<answer>\s*([A-{upper}{LO}])\s*</answer>",
        rf"<answer>\s*([A-{upper}{LO}])[.\s]",
    ):
        m = re.search(pat, text)
        if m:
            return m.group(1).upper()
    # 2-3. Natural-language answer phrases (case-insensitive). Look for the
    # LAST occurrence so the conclusion overrides any in-CoT mentions.
    natural_pats = [
        rf"\*\*\s*(?:final\s+)?answer\s*[:=]?\s*\*?\*?\s*\(?([A-{upper}{LO}])\)?\b",
        rf"\bfinal\s+answer\s+is\s*[:=]?\s*\(?([A-{upper}{LO}])\)?\b",
        rf"\bthe\s+(?:correct\s+)?answer\s+is\s*[:=]?\s*\(?([A-{upper}{LO}])\)?\b",
        rf"\b(?:final|correct)\s+(?:option|choice)\s+is\s*[:=]?\s*\(?([A-{upper}{LO}])\)?\b",
        rf"\banswer\s*[:=]\s*\(?([A-{upper}{LO}])\)?\b",
    ]
    last_match = None
    for pat in natural_pats:
        for m in re.finditer(pat, text, re.IGNORECASE):
            last_match = m
    if last_match:
        return last_match.group(1).upper()
    # 4. Last-line: answer letter alone (e.g., "B" or "(B)" or "**B**" on its own)
    last_line = text.rstrip().split("\n")[-1].strip()
    m = re.fullmatch(rf"\*?\*?\s*\(?\s*([A-{upper}])\s*\)?\.?\s*\*?\*?", last_line)
    if m:
        return m.group(1).upper()
    # 5. Fallback: LAST in-range bareword in response (concludes with letter)
    matches = re.findall(rf"\b([A-{upper}])\b", text)
    if matches:
        return matches[-1].upper()
    return ""
