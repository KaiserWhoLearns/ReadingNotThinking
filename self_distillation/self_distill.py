"""
Unified distillation training script supporting both pseudo-label SFT and
on-policy GKD (Generalized Knowledge Distillation) for cross-modal training.

Supports GSM8K (Qwen3-VL-8B) and ARC (Qwen2.5-VL-7B) with configurable
student/teacher modalities.

Two techniques:
  1. pseudo_label: standard SFT on teacher-generated responses (existing approach)
  2. on_policy: GKD with token-level JSD loss between student and teacher logits

For on-policy GKD, the same model serves as both teacher and student with
different input modalities. Each training step runs two forward passes:
  - Student: forward pass with student-modality input (with grad)
  - Teacher: forward pass with teacher-modality input (no grad)
  - Loss: Generalized JSD between student and teacher logits at completion positions

Reference: Agarwal et al., "On-Policy Distillation of Language Models: Learning
from Self-Generated Mistakes" (ICLR 2024, arXiv:2306.13649)

Usage:
    # Pseudo-label SFT (image student, text teacher) — existing approach
    python self_distill.py --dataset gsm8k --technique pseudo_label \
        --student_modality image --distill_data gsm8k_distill_all.json \
        --correct_only --output_dir ./output/gsm8k_pl_image_correct

    # On-policy GKD (image student, text teacher)
    python self_distill.py --dataset gsm8k --technique on_policy \
        --student_modality image --teacher_modality text \
        --distill_data gsm8k_distill_all.json \
        --correct_only --output_dir ./output/gsm8k_gkd_image_correct

    # ARC with Qwen2.5-VL-7B (text student, image teacher)
    python self_distill.py --dataset arc --technique on_policy \
        --student_modality text --teacher_modality image \
        --model_id unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit \
        --distill_data arc_distill_all.json \
        --output_dir ./output/arc_gkd_text
"""

import os
# Note: Unsloth returns EmptyLogits when labels are passed to forward().
# For GKD we need real logits, so we pop labels before forwarding
# and compute JSD loss externally. See compute_loss in _GKDTrainer.
os.environ["UNSLOTH_RETURN_LOGITS"] = "1"  # belt-and-suspenders

import json
import random
import re
import argparse

# Save original HF Trainer methods BEFORE unsloth patches them
from transformers import Trainer as _HFTrainer
_original_inner_training_loop = _HFTrainer._inner_training_loop
_original_training_step = _HFTrainer.training_step

import torch
import torch.nn.functional as F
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
    """Load distillation data and create training samples.

    For pseudo_label: each sample has "messages" in student modality.
    For on_policy: each sample has both "messages" (student) and
                   "teacher_messages" (teacher modality).
    """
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

    # Determine completion source
    if args.technique == "on_policy" and args.onpolicy_data:
        print(f"\nLoading on-policy student data from {args.onpolicy_data}...")
        with open(args.onpolicy_data) as f:
            onpolicy_data = json.load(f)
        print(f"  On-policy samples: {len(onpolicy_data)}")
        # Build index by question for matching
        onpolicy_by_q = {}
        for d in onpolicy_data:
            onpolicy_by_q[d["question"]] = d.get("student_response", "")
    else:
        onpolicy_by_q = None

    examples = []
    skipped = 0

    is_gkd = (args.technique == "on_policy")
    print(f"\nBuilding dataset (technique={args.technique}, "
          f"student={args.student_modality}"
          f"{', teacher=' + args.teacher_modality if is_gkd else ''})...")

    for item in tqdm(distill_data, desc="Building dataset"):
        question = item["question"]
        choices = item.get("choices", None)

        # Get completion text
        if onpolicy_by_q is not None and question in onpolicy_by_q:
            completion = onpolicy_by_q[question]
        else:
            completion = item.get("model_response", "")

        if not question or not completion:
            skipped += 1
            continue

        # Build student messages
        student_msgs, rendered_img = make_messages(
            question, choices, completion,
            args.student_modality, args.dataset, args.font_path,
        )

        sample = {"messages": student_msgs}

        # For GKD: also build teacher messages
        if is_gkd:
            teacher_msgs, _ = make_messages(
                question, choices, completion,
                args.teacher_modality, args.dataset, args.font_path,
                rendered_img=rendered_img,
            )
            sample["teacher_messages"] = teacher_msgs

        examples.append(sample)

    random.seed(args.seed)
    random.shuffle(examples)

    if skipped:
        print(f"  Skipped {skipped} empty-response samples")
    print(f"  Total training examples: {len(examples)}")
    return examples


# ---------------------------------------------------------------------------
# JSD Loss
# ---------------------------------------------------------------------------

def generalized_jsd_loss(student_logits, teacher_logits, student_labels,
                         teacher_labels, beta=0.5, temperature=1.0):
    """Token-level Generalized JSD between student and teacher distributions.

    Extracts completion logits (where labels != -100) from both student and
    teacher, aligns them by completion position, and computes JSD.

    Args:
        student_logits: (B, T_s, V)
        teacher_logits: (B, T_t, V)
        student_labels: (B, T_s) with -100 for non-completion positions
        teacher_labels: (B, T_t) with -100 for non-completion positions
        beta: JSD interpolation (0=forward KL, 1=reverse KL, 0.5=symmetric)
        temperature: softmax temperature

    Returns:
        Scalar loss averaged over all completion tokens.
    """
    total_jsd = 0.0
    total_tokens = 0

    batch_size = student_logits.shape[0]

    for b in range(batch_size):
        # Shift for causal LM: logits[:-1] predict labels[1:]
        s_logits = student_logits[b, :-1]  # (T_s-1, V)
        s_labels = student_labels[b, 1:]   # (T_s-1,)
        t_logits = teacher_logits[b, :-1]  # (T_t-1, V)
        t_labels = teacher_labels[b, 1:]   # (T_t-1,)

        # Extract completion positions
        s_mask = s_labels != -100
        t_mask = t_labels != -100

        s_comp = s_logits[s_mask]  # (N, V)
        t_comp = t_logits[t_mask]  # (N', V)

        # Align: should be same length (same completion text)
        n = min(s_comp.shape[0], t_comp.shape[0])
        if n == 0:
            continue
        s_comp = s_comp[:n]
        t_comp = t_comp[:n]

        # Softmax with temperature
        s_probs = F.softmax(s_comp / temperature, dim=-1)
        t_probs = F.softmax(t_comp / temperature, dim=-1)

        # Mixture distribution
        mixture = beta * t_probs + (1 - beta) * s_probs

        # JSD = beta * KL(teacher || mixture) + (1-beta) * KL(student || mixture)
        log_mixture = mixture.log()
        kl_t = F.kl_div(log_mixture, t_probs, reduction='sum', log_target=False)
        kl_s = F.kl_div(log_mixture, s_probs, reduction='sum', log_target=False)
        jsd = beta * kl_t + (1 - beta) * kl_s

        total_jsd += jsd
        total_tokens += n

    if total_tokens == 0:
        return student_logits.new_zeros(1, requires_grad=True).squeeze()

    return total_jsd / total_tokens


# ---------------------------------------------------------------------------
# Custom Collator (for GKD: produces both student and teacher batches)
# ---------------------------------------------------------------------------

class PairedModalityCollator:
    """Wraps UnslothVisionDataCollator to produce paired student+teacher batches.

    For pseudo_label mode, behaves identically to base collator.
    For on_policy mode, also collates teacher_messages and prefixes their keys.
    """

    def __init__(self, base_collator, is_gkd=False):
        self.base_collator = base_collator
        self.is_gkd = is_gkd

    def __call__(self, features):
        # Student batch (standard)
        student_features = [{"messages": f["messages"]} for f in features]
        batch = self.base_collator(student_features)

        if self.is_gkd and features[0].get("teacher_messages"):
            # Teacher batch
            teacher_features = [{"messages": f["teacher_messages"]} for f in features]
            teacher_batch = self.base_collator(teacher_features)

            # Prefix teacher keys
            for k, v in teacher_batch.items():
                batch[f"teacher_{k}"] = v

        return batch


# ---------------------------------------------------------------------------
# Custom Trainer
# ---------------------------------------------------------------------------

class CrossModalGKDTrainer:
    """Wraps SFTTrainer to support on-policy GKD with JSD loss.

    For pseudo_label: delegates entirely to SFTTrainer (standard SFT).
    For on_policy: overrides compute_loss with dual forward pass + JSD.
    """

    @staticmethod
    def create(model, tokenizer, train_dataset, args, is_gkd=False):
        if is_gkd:
            # GKD mode: Unsloth model + custom trainer with restored HF methods.
            # UNSLOTH_RETURN_LOGITS=1 ensures model.forward() returns real logits.
            # We use PairedModalityCollator wrapping UnslothVisionDataCollator
            # but bypass Unsloth's patched training loop (which breaks on
            # teacher_messages via tokenizer.pad()).
            from transformers import TrainingArguments
            from unsloth.trainer import UnslothVisionDataCollator
            from unsloth import is_bfloat16_supported

            base_collator = UnslothVisionDataCollator(model, tokenizer)
            collator = PairedModalityCollator(base_collator, is_gkd=True)

            _beta = args.beta
            _temperature = args.temperature
            _jsd_weight = args.jsd_weight

            class _GKDTrainer(_HFTrainer):
                # Restore original HF Trainer methods to avoid Unsloth's
                # _unsloth_get_batch_samples which calls tokenizer.pad()
                # on raw features (breaks on teacher_messages key).
                _inner_training_loop = _original_inner_training_loop
                training_step = _original_training_step

                def compute_loss(self, model, inputs, return_outputs=False,
                                 num_items_in_batch=None, **kwargs):
                    student_inputs = {}
                    teacher_inputs = {}
                    for k, v in inputs.items():
                        if k.startswith("teacher_"):
                            teacher_inputs[k[8:]] = v
                        else:
                            student_inputs[k] = v

                    # Pop labels BEFORE forward pass — when labels are passed,
                    # Unsloth uses fused CE loss and returns EmptyLogits instead
                    # of real tensors. Without labels, we get real logits.
                    student_labels = student_inputs.pop("labels")
                    teacher_labels = teacher_inputs.pop("labels")

                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        student_outputs = model(**student_inputs)
                        with torch.no_grad():
                            teacher_outputs = model(**teacher_inputs)

                    # JSD loss: align student and teacher distributions
                    loss_jsd = generalized_jsd_loss(
                        student_outputs.logits, teacher_outputs.logits,
                        student_labels, teacher_labels,
                        beta=_beta, temperature=_temperature,
                    )

                    # CE loss: maintain generation quality (prevents degeneration)
                    # Shift logits and labels for causal LM
                    shift_logits = student_outputs.logits[..., :-1, :].contiguous()
                    shift_labels = student_labels[..., 1:].contiguous()
                    loss_ce = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    )

                    loss = _jsd_weight * loss_jsd + (1 - _jsd_weight) * loss_ce
                    return (loss, student_outputs) if return_outputs else loss

            training_args = TrainingArguments(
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
                report_to="none",
                remove_unused_columns=False,
            )

            trainer = _GKDTrainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                data_collator=collator,
                processing_class=tokenizer,
            )
        else:
            # Pseudo-label SFT: use Unsloth's SFTTrainer (fast + memory-efficient)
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

    is_gkd = (args.technique == "on_policy")

    print(f"\nLoading model: {args.model_id}")
    print(f"  finetune_vision_layers = {train_vit}")
    print(f"  finetune_language_layers = {train_lm}")

    # Always use Unsloth for fast model loading + memory efficiency.
    # For GKD: labels are popped before forward() to get real logits (not EmptyLogits).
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
        description="Cross-modal distillation training (pseudo-label SFT or on-policy GKD)"
    )

    # Dataset & model
    parser.add_argument("--dataset", required=True, choices=["gsm8k", "arc", "mmlu"])
    parser.add_argument("--model_id", type=str, default=None,
                        help="Unsloth model ID (default: auto based on dataset)")

    # Distillation technique
    parser.add_argument("--technique", required=True,
                        choices=["pseudo_label", "on_policy"])
    parser.add_argument("--student_modality", required=True,
                        choices=["text", "image", "mixed"])
    parser.add_argument("--teacher_modality", type=str, default=None,
                        choices=["text", "image"],
                        help="Teacher modality (required for on_policy)")

    # Data
    parser.add_argument("--distill_data", required=True,
                        help="Path to teacher distillation data JSON")
    parser.add_argument("--onpolicy_data", type=str, default=None,
                        help="Path to student on-policy data (for on_policy with pre-generated data)")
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

    # GKD hyperparameters
    parser.add_argument("--beta", type=float, default=0.5,
                        help="JSD interpolation: 0=forward KL, 1=reverse KL, 0.5=symmetric")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Softmax temperature for JSD loss")
    parser.add_argument("--jsd_weight", type=float, default=0.5,
                        help="Weight for JSD loss in combined loss: loss = jsd_weight*JSD + (1-jsd_weight)*CE")

    args = parser.parse_args()

    # Defaults
    if args.model_id is None:
        if args.dataset in ("gsm8k", "mmlu"):
            args.model_id = MODEL_IDS["qwen3-vl-8b"]
        else:  # arc
            args.model_id = MODEL_IDS["qwen2.5-vl-7b"]

    if args.checkpoint_dir is None:
        args.checkpoint_dir = args.output_dir + "_checkpoints"

    if args.technique == "on_policy" and args.teacher_modality is None:
        # Headline LM-only self-distill uses text-mode teacher for math/MMLU
        # (paper §6.1) and image-mode teacher for ARC (existing convention).
        args.teacher_modality = "image" if args.dataset == "arc" else "text"
        print(f"Auto-set teacher_modality={args.teacher_modality} for {args.dataset}")

    # Validation
    if args.lm_only and args.vit_only:
        raise ValueError("Cannot use both --lm_only and --vit_only")

    if args.technique == "on_policy" and args.teacher_modality == args.student_modality:
        print(f"WARNING: teacher and student use same modality ({args.student_modality}). "
              f"GKD loss will be ~0 since both forward passes see identical input.")

    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    is_gkd = (args.technique == "on_policy")
    train_mode = "LM-only" if args.lm_only else ("ViT-only" if args.vit_only else "LM + ViT")
    filter_mode = "correct-only" if args.correct_only else "all"

    print(f"{'='*60}")
    print(f"Cross-Modal Distillation Training")
    print(f"{'='*60}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Model: {args.model_id}")
    print(f"  Technique: {args.technique}")
    print(f"  Student modality: {args.student_modality}")
    if is_gkd:
        print(f"  Teacher modality: {args.teacher_modality}")
        print(f"  Beta: {args.beta}")
        print(f"  Temperature: {args.temperature}")
        print(f"  JSD weight: {args.jsd_weight} (CE weight: {1 - args.jsd_weight})")
    print(f"  LoRA: {train_mode}")
    print(f"  Filter: {filter_mode}")
    print(f"  Output: {args.output_dir}")
    print(f"{'='*60}")

    # 1. Build dataset
    train_data = build_dataset(args)

    # 2. Load model
    model, tokenizer = load_model(args)

    # 3. Create trainer
    trainer = CrossModalGKDTrainer.create(
        model, tokenizer, train_data, args, is_gkd=is_gkd,
    )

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
