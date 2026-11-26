"""
Self-distillation training with Unsloth QLoRA: SFT on teacher-generated
responses, with the student seeing the question in --student_modality.

Supports GSM8K and MMLU (Qwen3-VL-8B) and ARC (Qwen2.5-VL-7B).

Usage:
    python self_distill.py --dataset gsm8k \
        --student_modality image --distill_data gsm8k_distill_all.json \
        --correct_only --output_dir ./output/gsm8k_image_correct
"""

import os
os.environ["UNSLOTH_RETURN_LOGITS"] = "1"

import json
import random
import re
import argparse

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 1280, 720
FONT_SIZE = 80
MIN_FONT_SIZE = 8
DUMMY_IMAGE_SIZE = 28

GSM8K_ANSWER_INSTRUCTION = (
    "\nEnclose only the final answer within <answer> and </answer>."
    " Do not include any additional text inside the tags."
)

ARC_IMAGE_INSTRUCTION = (
    "Answer the multiple choice question shown in the image. Think step by "
    "step to work out the correct option, then enclose only the final answer "
    "letter within <answer> and </answer>."
)

# Unsloth 4-bit model IDs
MODEL_IDS = {
    "qwen3-vl-8b": "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    "qwen2.5-vl-7b": "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
}


# ---------------------------------------------------------------------------
# Image rendering
# ---------------------------------------------------------------------------

def make_dummy_image():
    return Image.new("RGB", (DUMMY_IMAGE_SIZE, DUMMY_IMAGE_SIZE), color="white")


def render_gsm8k_image(question: str, font_path: str) -> Image.Image:
    full_text = question + GSM8K_ANSWER_INSTRUCTION
    img = Image.new("RGB", (WIDTH, HEIGHT), color="white")
    draw = ImageDraw.Draw(img)
    margin, max_w, max_h = 50, WIDTH - 100, HEIGHT - 100
    font_size = FONT_SIZE

    while font_size >= MIN_FONT_SIZE:
        font = ImageFont.truetype(font_path, font_size)
        lines = []
        current = ""
        for word in full_text.split():
            test = current + (" " if current else "") + word
            bbox = draw.textbbox((0, 0), test, font=font)
            if bbox[2] - bbox[0] > max_w:
                if current:
                    lines.append(current)
                    current = word
                else:
                    if len(word) > 30:
                        mid = len(word) // 2
                        lines.append(word[:mid] + "-")
                        current = word[mid:]
                    else:
                        lines.append(word)
                        current = ""
            else:
                current = test
        if current:
            lines.append(current)
        lh = font_size + 12
        if len(lines) * lh <= max_h:
            break
        font_size -= 4

    lh = font_size + 12
    cy = (HEIGHT - len(lines) * lh) // 2
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        x = (WIDTH - (bbox[2] - bbox[0])) // 2
        draw.text((x, cy), line, font=font, fill="black")
        cy += lh
    return img


def render_arc_image(question: str, choices: list, font_path: str) -> Image.Image:
    full_question = question + GSM8K_ANSWER_INSTRUCTION
    img = Image.new("RGB", (WIDTH, HEIGHT), color="white")
    draw = ImageDraw.Draw(img)
    margin, max_w, max_h = 50, WIDTH - 100, HEIGHT - 100
    labels = ['A', 'B', 'C', 'D', 'E']
    font_size = FONT_SIZE

    while font_size >= 24:
        font = ImageFont.truetype(font_path, font_size)
        q_lines = []
        current = ""
        for word in full_question.split():
            test = current + (" " if current else "") + word
            bbox = draw.textbbox((0, 0), test, font=font)
            if bbox[2] - bbox[0] > max_w:
                if current:
                    q_lines.append(current)
                    current = word
                else:
                    q_lines.append(word)
                    current = ""
            else:
                current = test
        if current:
            q_lines.append(current)

        c_lines = []
        for i, c in enumerate(choices[:5]):
            ct = f"{labels[i]}. {c}"
            bbox = draw.textbbox((0, 0), ct, font=font)
            if bbox[2] - bbox[0] > max_w:
                words = c.split()
                cl = f"{labels[i]}. "
                for w in words:
                    t = cl + w + " "
                    bbox = draw.textbbox((0, 0), t, font=font)
                    if bbox[2] - bbox[0] > max_w and len(cl) > 3:
                        c_lines.append(cl.strip())
                        cl = "   " + w + " "
                    else:
                        cl = t
                if cl.strip():
                    c_lines.append(cl.strip())
            else:
                c_lines.append(ct)

        lh = font_size + 12
        gap = 25
        total = len(q_lines) * lh + gap + len(c_lines) * lh
        if total <= max_h:
            break
        font_size -= 4

    lh = font_size + 12
    gap = 25
    total = len(q_lines) * lh + gap + len(c_lines) * lh
    cy = (HEIGHT - total) // 2

    for line in q_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        x = (WIDTH - (bbox[2] - bbox[0])) // 2
        draw.text((x, cy), line, font=font, fill="black")
        cy += lh
    cy += gap
    for cl in c_lines:
        draw.text((margin, cy), cl, font=font, fill="black")
        cy += lh
    return img


# ---------------------------------------------------------------------------
# Text prompt formatting
# ---------------------------------------------------------------------------

def format_gsm8k_text_prompt(question: str) -> str:
    return question + GSM8K_ANSWER_INSTRUCTION


def format_arc_text_prompt(question: str, choices: list) -> str:
    """MCQ prompt eliciting chain-of-thought, matching MMLU teacher prompt.

    Self-distill needs CoT in the teacher trace (not just the final letter)
    so the student learns to reason from images, not memorize answer tags.
    """
    labels = ['A', 'B', 'C', 'D', 'E']
    choices_str = "\n".join(f"{labels[i]}. {c}" for i, c in enumerate(choices[:5]))
    return (
        f"Answer the following multiple choice question. Think step by step "
        f"to work out the correct option, then state your final choice.\n\n"
        f"Question: {question}\n\nChoices:\n{choices_str}"
        f"\n\nAfter reasoning, enclose only the final answer letter within "
        f"<answer> and </answer>. Do not put anything other than the single "
        f"letter inside the tags."
    )


# ---------------------------------------------------------------------------
# Message builders (create chat messages for a given modality)
# ---------------------------------------------------------------------------

def make_messages(question, choices, completion, modality, dataset, font_path,
                  rendered_img=None):
    """Build VLM chat messages for one sample in the specified modality.

    Returns:
        messages: list of dicts for UnslothVisionDataCollator
        rendered_img: the rendered image (returned so caller can cache)
    """
    dummy_img = make_dummy_image()

    if dataset == "gsm8k":
        text_prompt = format_gsm8k_text_prompt(question)
        img_instruction = "Solve the math problem shown in the image."
        if rendered_img is None and modality in ("image", "mixed"):
            rendered_img = render_gsm8k_image(question, font_path)
    elif dataset in ("arc", "mmlu"):
        # MMLU is structurally identical to ARC (4-choice MCQ) and the
        # generate_mmlu_distill_data.py output schema mirrors ARC's exactly.
        text_prompt = format_arc_text_prompt(question, choices)
        img_instruction = ARC_IMAGE_INSTRUCTION
        if rendered_img is None and modality in ("image", "mixed"):
            rendered_img = render_arc_image(question, choices, font_path)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    if modality == "text":
        user_content = [
            {"type": "image", "image": dummy_img},
            {"type": "text", "text": text_prompt},
        ]
    elif modality == "image":
        user_content = [
            {"type": "image", "image": rendered_img},
            {"type": "text", "text": img_instruction},
        ]
    elif modality == "mixed":
        user_content = [
            {"type": "image", "image": rendered_img},
            {"type": "text", "text": text_prompt},
        ]
    else:
        raise ValueError(f"Unknown modality: {modality}")

    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [
            {"type": "text", "text": completion},
        ]},
    ]
    return messages, rendered_img


# ---------------------------------------------------------------------------
# Dataset building
# ---------------------------------------------------------------------------

def build_dataset(args):
    """Load distillation data and create training samples, each with
    "messages" in the student modality."""
    print(f"Loading distillation data from {args.distill_data}...")
    with open(args.distill_data) as f:
        distill_data = json.load(f)
    print(f"  Total: {len(distill_data)} samples")

    if args.correct_only:
        distill_data = [d for d in distill_data if d.get("is_correct")]
        print(f"  Filtered to correct-only: {len(distill_data)} samples")

    if args.max_samples:
        distill_data = distill_data[:min(args.max_samples, len(distill_data))]
        print(f"  Using: {len(distill_data)} samples")

    correct_count = sum(1 for d in distill_data if d.get("is_correct"))
    print(f"  Correct: {correct_count}/{len(distill_data)} "
          f"({100*correct_count/len(distill_data):.1f}%)")

    examples = []
    skipped = 0

    print(f"\nBuilding dataset (student={args.student_modality})...")

    for item in tqdm(distill_data, desc="Building dataset"):
        question = item["question"]
        choices = item.get("choices", None)
        completion = item.get("model_response", "")

        if not question or not completion:
            skipped += 1
            continue

        student_msgs, _ = make_messages(
            question, choices, completion,
            args.student_modality, args.dataset, args.font_path,
        )
        examples.append({"messages": student_msgs})

    random.seed(args.seed)
    random.shuffle(examples)

    if skipped:
        print(f"  Skipped {skipped} empty-response samples")
    print(f"  Total training examples: {len(examples)}")
    return examples


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

def make_trainer(model, tokenizer, train_dataset, args):
    """SFT on the teacher responses with Unsloth's SFTTrainer."""
    from trl import SFTTrainer, SFTConfig
    from unsloth.trainer import UnslothVisionDataCollator
    from unsloth import is_bfloat16_supported

    base_collator = UnslothVisionDataCollator(model, tokenizer)

    training_args = SFTConfig(
        output_dir=args.checkpoint_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=10,
        save_steps=500,
        save_total_limit=3,
        seed=args.seed,
        optim="adamw_8bit",
        weight_decay=0.01,
        max_seq_length=args.max_seq_len,
        report_to="none",
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=base_collator,
        train_dataset=train_dataset,
        args=training_args,
    )

    return trainer


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(args):
    train_vit = not args.lm_only
    train_lm = not args.vit_only

    print(f"\nLoading model: {args.model_id}")
    print(f"  finetune_vision_layers = {train_vit}")
    print(f"  finetune_language_layers = {train_lm}")

    from unsloth import FastVisionModel

    model, tokenizer = FastVisionModel.from_pretrained(
        args.model_id,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )

    print(f"Applying QLoRA: r={args.lora_r}, alpha={args.lora_alpha}")
    model = FastVisionModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
        finetune_vision_layers=train_vit,
        finetune_language_layers=train_lm,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
    )

    return model, tokenizer


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Self-distillation training (SFT on teacher responses)"
    )

    # Dataset & model
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "arc", "mmlu"])
    parser.add_argument("--model_id", type=str, default=None,
                        help="Unsloth model ID (default: auto based on dataset)")
    parser.add_argument("--student_modality", required=True,
                        choices=["text", "image", "mixed"])

    # Data
    parser.add_argument("--distill_data", required=True,
                        help="Path to teacher distillation data JSON")
    parser.add_argument("--correct_only", action="store_true",
                        help="Filter to correct teacher responses only")
    parser.add_argument("--max_samples", type=int, default=None)

    # Training
    parser.add_argument("--output_dir", required=True,
                        help="Where to save LoRA adapters")
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--font_path", type=str, default="./NotoSansMath.otf")
    parser.add_argument("--lm_only", action="store_true")
    parser.add_argument("--vit_only", action="store_true")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # Defaults
    if args.model_id is None:
        if args.dataset in ("gsm8k", "mmlu"):
            args.model_id = MODEL_IDS["qwen3-vl-8b"]
        else:  # arc
            args.model_id = MODEL_IDS["qwen2.5-vl-7b"]

    if args.checkpoint_dir is None:
        args.checkpoint_dir = args.output_dir + "_checkpoints"

    # Validation
    if args.lm_only and args.vit_only:
        raise ValueError("Cannot use both --lm_only and --vit_only")

    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    train_mode = "LM-only" if args.lm_only else ("ViT-only" if args.vit_only else "LM + ViT")
    filter_mode = "correct-only" if args.correct_only else "all"

    print(f"{'='*60}")
    print(f"Self-Distillation Training")
    print(f"{'='*60}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Model: {args.model_id}")
    print(f"  Student modality: {args.student_modality}")
    print(f"  LoRA: {train_mode}")
    print(f"  Filter: {filter_mode}")
    print(f"  Output: {args.output_dir}")
    print(f"{'='*60}")

    # 1. Build dataset
    train_data = build_dataset(args)

    # 2. Load model
    model, tokenizer = load_model(args)

    # 3. Create trainer
    trainer = make_trainer(model, tokenizer, train_data, args)

    # 4. Train
    print(f"\n{'='*60}")
    print(f"Starting training...")
    print(f"  Samples: {len(train_data)}")
    print(f"  Batch: {args.batch_size} x {args.grad_accum} = "
          f"{args.batch_size * args.grad_accum} effective")
    print(f"  Epochs: {args.epochs}")
    print(f"{'='*60}\n")

    trainer.train()

    # 5. Save
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nDone! LoRA saved to {args.output_dir}")


if __name__ == "__main__":
    main()
