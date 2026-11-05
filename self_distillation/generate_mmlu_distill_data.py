"""
Generate self-distillation data for MMLU: run the teacher model in PURE TEXT
mode (default) on the dev+validation splits, save ALL responses (correct AND
incorrect). Used as supervision for LM-only self-distillation training.

Schema mirrors generate_arc_distill_data.py exactly so train_distill.py /
self_distill.py can reuse the ARC data path with --dataset mmlu.

We deliberately avoid the MMLU `test` split (used as the eval set in Table 3)
and the synthesized `auxiliary_train` split (different format/quality).
dev (~285) + validation (~1531) gives ~1.8K teacher samples — comparable to
the GSM8K train pool used in the paper (Table 3, §6.1).

Output format (JSON array):
[
  {
    "question": "...",
    "choices": ["...", ...],         # always 4 entries for MMLU
    "answer_key": "B",
    "answer_idx": 1,
    "subject": "abstract_algebra",  # MMLU-specific, kept for analysis
    "model_response": "...",
    "model_answer": "B",
    "is_correct": true/false
  },
  ...
]

Usage:
    # default: text-mode teacher with Qwen3-VL-8B on dev+validation
    python generate_mmlu_distill_data.py --output ./output/mmlu_distill_all.json

    # smoke test
    python generate_mmlu_distill_data.py --max_samples 32 --output /tmp/mmlu_smoke.json

    # InternVL3-8B teacher
    python generate_mmlu_distill_data.py --model OpenGVLab/InternVL3-8B \
        --output ./output/mmlu_distill_internvl3.json

    # image-mode teacher (rare; LM-only headline runs use text-mode teacher)
    python generate_mmlu_distill_data.py --modality image \
        --output ./output/mmlu_distill_image.json
"""

import argparse
import json
import re
import time
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Constants (match generate_arc_distill_data.py)
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 1280, 720
FONT_SIZE = 80
MIN_FONT_SIZE = 24

ANSWER_INSTRUCTION = (
    "\nEnclose only the final answer within <answer> and </answer>."
    " Do not include any additional text inside the tags."
)

CHOICE_LABELS = ['A', 'B', 'C', 'D']  # MMLU is fixed 4-choice


# ---------------------------------------------------------------------------
# Paper-eval-set dedup helpers
# ---------------------------------------------------------------------------

def _normalize_q(s: str) -> str:
    """Whitespace + case normalization for question-string matching."""
    if not s:
        return ""
    return " ".join(s.lower().split())


# Datasets the paper evaluates on (Tables 1, 2, 3). Any auxiliary_train item
# whose question text matches an example in any of these eval splits is
# dropped. Each entry: (description, loader callable returning list[str]).
def _load_paper_eval_questions(verbose: bool = True) -> set:
    """Return a set of normalized question/prompt strings from every eval
    set the paper reports. Failures on any dataset are logged but
    non-fatal — the dedup still applies for whichever loaded successfully.
    """
    from datasets import load_dataset

    qset = set()

    def _add(name: str, loader):
        try:
            count_before = len(qset)
            for q in loader():
                if q:
                    qset.add(_normalize_q(q))
            added = len(qset) - count_before
            if verbose:
                print(f"  + {name}: {added} new questions")
        except Exception as e:
            if verbose:
                print(f"  ! {name} skipped: {type(e).__name__}: {e}")

    # MMLU test (the 14,042 held-out questions used in Table 1 / 3 eval).
    _add("mmlu/test", lambda: [it["question"]
        for it in load_dataset("cais/mmlu", "all", split="test")])

    # ARC (Challenge + Easy, test + validation — paper reports ARC-Challenge
    # but Easy may also leak in via auxiliary_train).
    for cfg in ("ARC-Challenge", "ARC-Easy"):
        for sp in ("test", "validation"):
            _add(f"arc/{cfg}/{sp}", lambda c=cfg, s=sp: [it["question"]
                for it in load_dataset("allenai/ai2_arc", c, split=s)])

    # GSM8K test
    _add("gsm8k/test", lambda: [it["question"]
        for it in load_dataset("openai/gsm8k", "main", split="test")])

    # HumanEval (prompt field — function signature + docstring)
    _add("humaneval/test", lambda: [it["prompt"]
        for it in load_dataset("openai_humaneval", split="test")])

    # GPQA Diamond — try the canonical config name.
    _add("gpqa/diamond", lambda: [it.get("Question") or it.get("question")
        for it in load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")])

    # QASPER — questions field is nested; try a few schemas.
    def _qasper_qs():
        ds = load_dataset("allenai/qasper", split="test")
        out = []
        for it in ds:
            qa = it.get("qas") or {}
            qs = qa.get("question") if isinstance(qa, dict) else None
            if qs:
                out.extend(qs)
        return out
    _add("qasper/test", _qasper_qs)

    # SQuAD v2 validation (its "test" split is hidden).
    _add("squad_v2/validation", lambda: [it["question"]
        for it in load_dataset("rajpurkar/squad_v2", split="validation")])

    if verbose:
        print(f"  Paper-eval dedup set size: {len(qset)} unique normalized questions")
    return qset


# ---------------------------------------------------------------------------
# Image rendering — identical to generate_arc_distill_data.py:render_arc_image
# ---------------------------------------------------------------------------

def render_mcq_image(question: str, choices: list, font_path: str) -> Image.Image:
    full_question = question + ANSWER_INSTRUCTION

    img = Image.new("RGB", (WIDTH, HEIGHT), color="white")
    draw = ImageDraw.Draw(img)

    margin = 50
    max_width = WIDTH - 2 * margin
    max_height = HEIGHT - 2 * margin

    font_size = FONT_SIZE

    while font_size >= MIN_FONT_SIZE:
        font = ImageFont.truetype(font_path, font_size)

        question_lines = []
        current_line = ""
        for word in full_question.split():
            test_line = current_line + (" " if current_line else "") + word
            bbox = draw.textbbox((0, 0), test_line, font=font)
            if bbox[2] - bbox[0] > max_width:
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

        choice_lines = []
        for i, choice in enumerate(choices[:4]):
            choice_text = f"{CHOICE_LABELS[i]}. {choice}"
            bbox = draw.textbbox((0, 0), choice_text, font=font)
            if bbox[2] - bbox[0] > max_width:
                choice_words = choice.split()
                choice_line = f"{CHOICE_LABELS[i]}. "
                for word in choice_words:
                    test_choice = choice_line + word + " "
                    bbox = draw.textbbox((0, 0), test_choice, font=font)
                    if bbox[2] - bbox[0] > max_width and len(choice_line) > 3:
                        choice_lines.append(choice_line.strip())
                        choice_line = "   " + word + " "
                    else:
                        choice_line = test_choice
                if choice_line.strip():
                    choice_lines.append(choice_line.strip())
            else:
                choice_lines.append(choice_text)

        line_height = font_size + 12
        gap = 25
        total_height = len(question_lines) * line_height + gap + len(choice_lines) * line_height
        if total_height <= max_height:
            break
        font_size -= 4

    line_height = font_size + 12
    gap = 25
    actual_total = len(question_lines) * line_height + gap + len(choice_lines) * line_height
    start_y = (HEIGHT - actual_total) // 2

    current_y = start_y
    for line in question_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_width = bbox[2] - bbox[0]
        x = (WIDTH - line_width) // 2
        draw.text((x, current_y), line, font=font, fill="black")
        current_y += line_height

    current_y += gap
    for choice_line in choice_lines:
        draw.text((margin, current_y), choice_line, font=font, fill="black")
        current_y += line_height

    return img


# ---------------------------------------------------------------------------
# Text prompt formatting
# ---------------------------------------------------------------------------

def format_text_prompt(question: str, choices: list) -> str:
    """MCQ prompt that elicits chain-of-thought reasoning.

    Self-distillation needs the teacher to produce a real reasoning trace —
    a prompt like 'respond with just the letter' produces ~20-char outputs
    (just <answer>X</answer>) and gives the student nothing to learn except
    direct-answer pattern matching.
    """
    choices_str = "\n".join(f"{CHOICE_LABELS[i]}. {c}" for i, c in enumerate(choices[:4]))
    return (
        f"Answer the following multiple choice question. Think step by step "
        f"to work out the correct option, then state your final choice.\n\n"
        f"Question: {question}\n\n"
        f"Choices:\n{choices_str}"
        f"\n\nAfter reasoning, enclose only the final answer letter "
        f"(A, B, C, or D) within <answer> and </answer>. Do not put anything "
        f"other than the single letter inside the tags."
    )


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_answer(text: str) -> str:
    if not text:
        return ""
    match = re.search(r'<answer>\s*([A-Da-d])\s*</answer>', text)
    if match:
        return match.group(1).upper()
    match = re.search(r'<answer>\s*([A-Da-d])[.\s]', text)
    if match:
        return match.group(1).upper()
    match = re.search(r'\b([A-D])\b', text)
    if match:
        return match.group(1).upper()
    return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate MMLU self-distillation data (ALL responses)"
    )
    parser.add_argument("--output", type=str, default="./output/mmlu_distill_all.json")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--modality", type=str, default="text",
                        choices=["text", "image"],
                        help="Teacher modality. LM-only self-distill uses 'text' (default).")
    parser.add_argument("--font_path", type=str, default="./NotoSansMath.otf")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_tokens", type=int, default=2048,
                        help="Generation cap. 2048 is large enough that math/MCQ "
                             "CoTs reach the <answer> tag without truncation.")
    parser.add_argument("--splits", type=str, default="dev,validation",
                        help="Comma-separated MMLU splits used as the teacher pool. "
                             "Default 'dev,validation' = ~1816 samples. "
                             "Append 'auxiliary_train' (~99,842 synthesized samples) "
                             "to size-match GSM8K's ~7K filtered teacher pool. "
                             "NEVER include 'test' here — that is the held-out eval set.")
    parser.add_argument("--dedup_against_paper_evals", action="store_true", default=True,
                        help="Drop any teacher-pool item whose question text matches "
                             "an example in ANY of the paper's eval sets: MMLU/test, "
                             "ARC-Challenge+Easy/test+val, GSM8K/test, HumanEval, "
                             "GPQA-Diamond, QASPER, SQuAD-v2. Prevents leakage from "
                             "auxiliary_train into any eval cell. "
                             "Default ON; pass --no_dedup_against_paper_evals to disable.")
    parser.add_argument("--no_dedup_against_paper_evals",
                        dest="dedup_against_paper_evals", action="store_false")
    args = parser.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if "test" in splits:
        raise ValueError("Refusing to use the MMLU test split as a teacher pool — "
                         "that is the held-out evaluation set used in Table 3.")

    from datasets import load_dataset, concatenate_datasets

    print(f"Loading MMLU (cais/mmlu, config=all) splits {splits} from HuggingFace...")
    parts = []
    for sp in splits:
        d = load_dataset("cais/mmlu", "all", split=sp)
        print(f"  split={sp}: {len(d)} samples")
        parts.append(d)
    ds = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
    print(f"  Total before dedup: {len(ds)} samples")

    paper_eval_qset = set()
    if args.dedup_against_paper_evals:
        print("Loading paper eval questions for dedup...")
        paper_eval_qset = _load_paper_eval_questions(verbose=True)

    print(f"Preparing {args.modality}-mode inputs...")

    questions = []
    choices_list = []
    answer_keys = []
    answer_indices = []
    subjects = []
    dedup_dropped = 0
    schema_dropped = 0

    for item in ds:
        question = item["question"]
        choices = list(item["choices"])
        answer_idx = int(item["answer"])
        if not 0 <= answer_idx <= 3 or len(choices) != 4:
            schema_dropped += 1
            continue
        if paper_eval_qset and _normalize_q(question) in paper_eval_qset:
            dedup_dropped += 1
            continue
        answer_key = CHOICE_LABELS[answer_idx]
        subject = item.get("subject", "")

        questions.append(question)
        choices_list.append(choices)
        answer_keys.append(answer_key)
        answer_indices.append(answer_idx)
        subjects.append(subject)

    print(f"  Schema dropped: {schema_dropped}")
    if args.dedup_against_paper_evals:
        print(f"  Paper-eval-overlap dropped: {dedup_dropped}")
    print(f"  After dedup/schema: {len(questions)} samples")

    if args.max_samples and len(questions) > args.max_samples:
        questions = questions[:args.max_samples]
        choices_list = choices_list[:args.max_samples]
        answer_keys = answer_keys[:args.max_samples]
        answer_indices = answer_indices[:args.max_samples]
        subjects = subjects[:args.max_samples]
        print(f"  After max_samples cap: {len(questions)} samples")

    # Build chat-formatted message lists. For both text and image modes we
    # use vLLM's `llm.chat()` API so the model's chat template is applied
    # natively (Qwen3-VL is heavily chat-tuned; raw text completion via
    # `llm.generate(text)` results in immediate EOS without a turn marker).
    # This mirrors the pattern used in generate_gsm8k_distill_data.py.
    messages_batch = []
    if args.modality == "image":
        print(f"Rendering {len(questions)} images...")
        for i, (q, c) in enumerate(zip(questions, choices_list)):
            img = render_mcq_image(q, c, args.font_path)
            messages_batch.append([{"role": "user", "content": [
                {"type": "image_pil", "image_pil": img},
                {"type": "text", "text": (
                    "Answer the multiple choice question shown in the image. "
                    "Think step by step to work out the correct option, then "
                    "enclose only the final answer letter within <answer> "
                    "and </answer>."
                )},
            ]}])
            if (i + 1) % 200 == 0:
                print(f"  Rendered {i + 1}/{len(questions)}")
        print(f"  Done rendering {len(messages_batch)} images")
    else:
        for q, c in zip(questions, choices_list):
            messages_batch.append([{"role": "user", "content": [
                {"type": "text", "text": format_text_prompt(q, c)},
            ]}])

    print(f"\nLoading vLLM model: {args.model}")
    from vllm import LLM, SamplingParams

    # Throughput-tuned defaults for teacher rollout, sized to avoid truncation.
    # max_model_len must fit (longest_prompt + max_tokens). Auxiliary_train MMLU
    # items can be ~2000 tokens; max_tokens raised to 2048 so long math/MCQ
    # CoTs don't get cut off before their <answer> tag.
    if args.modality == "image":
        llm_kwargs = dict(
            model=args.model,
            max_model_len=8192,
            dtype="bfloat16",
            gpu_memory_utilization=0.9,
            max_num_seqs=64,
            trust_remote_code=True,
            enforce_eager=True,
            limit_mm_per_prompt={"image": 1},
        )
    else:
        llm_kwargs = dict(
            model=args.model,
            max_model_len=8192,
            dtype="bfloat16",
            gpu_memory_utilization=0.95,
            max_num_seqs=128,
            trust_remote_code=True,
            enforce_eager=False,
        )

    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    print(f"Running batch inference ({args.modality} mode) on {len(messages_batch)} samples...")
    t0 = time.time()
    outputs = llm.chat(messages_batch, sampling_params=sampling_params, use_tqdm=True)
    elapsed = time.time() - t0
    print(f"  Inference done in {elapsed:.1f}s ({elapsed/max(len(messages_batch),1):.2f}s/sample)")

    print("\nProcessing responses (keeping ALL)...")
    correct_count = 0
    empty_count = 0
    truncated_count = 0
    distill_data = []

    for i, output in enumerate(outputs):
        response = output.outputs[0].text.strip()
        pred = extract_answer(response)
        gt = answer_keys[i]
        is_correct = (pred == gt) if pred else False

        # Heuristic: a response that hits max_tokens AND doesn't contain a
        # closed <answer>...</answer> tag was almost certainly truncated
        # mid-CoT. Note we read finish_reason from the vLLM output object.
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
            "choices": choices_list[i],
            "answer_key": gt,
            "answer_idx": answer_indices[i],
            "subject": subjects[i],
            "model_response": response,
            "model_answer": pred,
            "is_correct": is_correct,
            "finish_reason": finish_reason,
            "truncated": truncated,
        })

    total = len(distill_data)
    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"  Model: {args.model}")
    print(f"  Modality: {args.modality}")
    print(f"  Splits: {splits}")
    print(f"  Total: {total}")
    print(f"  Correct: {correct_count}/{total} ({100*correct_count/max(total,1):.1f}%)")
    print(f"  Wrong:   {total - correct_count}/{total} ({100*(total - correct_count)/max(total,1):.1f}%)")
    print(f"  Empty:   {empty_count}")
    print(f"  Truncated (hit max_tokens, no </answer>): {truncated_count}/{total} "
          f"({100*truncated_count/max(total,1):.1f}%)")
    if truncated_count > 0:
        print(f"  WARNING: {truncated_count} samples were truncated mid-CoT — "
              f"raise --max_tokens (currently {args.max_tokens}) if this rate is high.")
    print(f"  Time: {elapsed:.0f}s ({elapsed/max(total,1):.2f}s/sample)")

    import os
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(distill_data, f, indent=2)
    print(f"\nSaved {total} samples to {args.output}")
    print("Done!")


if __name__ == "__main__":
    main()
