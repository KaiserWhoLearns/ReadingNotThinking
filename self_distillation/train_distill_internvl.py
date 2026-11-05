"""
LM-only self-distillation trainer for InternVL3-8B.

Mirrors the headline LM-only setting from `self_distill.py` (paper §6.1,
Table 3) for the InternVL3 architecture. Unsloth does not support InternVL3,
so this trainer uses vanilla `transformers.Trainer` + `peft` LoRA on a bf16
model loaded via `AutoModel(trust_remote_code=True)`.

Scope is intentionally narrow: pseudo-label SFT only (no GKD), text-mode
teacher CoT used as supervision while the student sees rendered images.
This matches the headline LM-only row of Table 3.

Usage:
    python train_distill_internvl.py --dataset gsm8k \
        --distill_data ./output/gsm8k_distill_all.json --correct_only \
        --output_dir ./output/internvl3_gsm8k_lm_only

    python train_distill_internvl.py --dataset mmlu \
        --distill_data ./output/mmlu_distill_internvl3.json --correct_only \
        --output_dir ./output/internvl3_mmlu_lm_only

LoRA target modules are restricted via regex to the LM tower only — the
vision encoder (`vision_model.*`) and the connector (`mlp1.*`) carry no
adapter weights. Verify post-training with `verify_lora_weights.py`.
"""

import argparse
import json
import os
import random
import re
from typing import List, Dict, Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

from transformers import (
    AutoModel,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model

# Reuse rendering / prompt helpers from self_distill.py (Qwen pipeline) so
# image and text formats match across models.
from self_distill import (
    render_gsm8k_image,
    render_arc_image,
    format_gsm8k_text_prompt,
    format_arc_text_prompt,
    make_dummy_image,
    GSM8K_ANSWER_INSTRUCTION,
    ARC_IMAGE_INSTRUCTION,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# InternVL image preprocessing constants (from OpenGVLab/InternVL3-8B repo).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_TILE_SIZE = 448
DEFAULT_MAX_TILES = 6  # InternVL3 training-script default (vs 12 for inference)
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
NUM_IMG_CONTEXT_TOKENS_PER_TILE = 256

# LoRA target regex — LM tower only; vision_model / mlp1 are NOT matched.
INTERNVL3_LM_TARGET_REGEX = (
    r".*language_model\.model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


# ---------------------------------------------------------------------------
# Image preprocessing — adapted from InternVL3 model card
# ---------------------------------------------------------------------------

def _build_transform(input_size: int = IMG_TILE_SIZE):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _find_closest_aspect_ratio(aspect_ratio, target_ratios, w, h, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = w * h
    for ratio in target_ratios:
        tar = ratio[0] / ratio[1]
        diff = abs(aspect_ratio - tar)
        if diff < best_ratio_diff:
            best_ratio_diff = diff
            best_ratio = ratio
        elif diff == best_ratio_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image: Image.Image, min_num: int = 1,
                       max_num: int = DEFAULT_MAX_TILES,
                       image_size: int = IMG_TILE_SIZE,
                       use_thumbnail: bool = True) -> List[Image.Image]:
    """InternVL3-style dynamic tiling. Returns list of PIL tiles."""
    w, h = image.size
    ar = w / h
    target_ratios = sorted(
        {(i, j) for n in range(min_num, max_num + 1)
         for i in range(1, n + 1) for j in range(1, n + 1)
         if min_num <= i * j <= max_num},
        key=lambda x: x[0] * x[1],
    )
    best = _find_closest_aspect_ratio(ar, target_ratios, w, h, image_size)
    target_w = image_size * best[0]
    target_h = image_size * best[1]
    blocks = best[0] * best[1]
    resized = image.resize((target_w, target_h))
    tiles = []
    for i in range(blocks):
        box = (
            (i % best[0]) * image_size,
            (i // best[0]) * image_size,
            ((i % best[0]) + 1) * image_size,
            ((i // best[0]) + 1) * image_size,
        )
        tiles.append(resized.crop(box))
    if use_thumbnail and blocks != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


def image_to_pixel_values(image: Image.Image,
                          max_tiles: int = DEFAULT_MAX_TILES) -> torch.Tensor:
    """Returns tensor of shape (num_tiles, 3, IMG_TILE_SIZE, IMG_TILE_SIZE)."""
    tfm = _build_transform()
    tiles = dynamic_preprocess(image, max_num=max_tiles)
    return torch.stack([tfm(t) for t in tiles])


# ---------------------------------------------------------------------------
# Conversation construction (InternVL3 chat template)
# ---------------------------------------------------------------------------

def build_image_token_block(num_tiles: int) -> str:
    return (
        IMG_START_TOKEN
        + IMG_CONTEXT_TOKEN * (NUM_IMG_CONTEXT_TOKENS_PER_TILE * num_tiles)
        + IMG_END_TOKEN
    )


def build_text_prompt(question: str, choices, dataset: str) -> str:
    if dataset == "gsm8k":
        return format_gsm8k_text_prompt(question)
    elif dataset in ("arc", "mmlu"):
        return format_arc_text_prompt(question, choices)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def build_image_instruction(dataset: str) -> str:
    if dataset == "gsm8k":
        return "Solve the math problem shown in the image."
    return ARC_IMAGE_INSTRUCTION  # arc / mmlu


def render_image_for(question: str, choices, dataset: str, font_path: str) -> Image.Image:
    if dataset == "gsm8k":
        return render_gsm8k_image(question, font_path)
    return render_arc_image(question, choices, font_path)


def make_intern_conversation(user_text: str, image_block: str,
                             assistant_text: str) -> Dict[str, str]:
    """Build the InternVL3 chat-templated strings.

    Returns a dict with 'prompt' (everything up to assistant response, used
    for label masking) and 'full' (prompt + assistant response + EOS).
    Empty user_text + non-empty image_block means image-only user turn
    (paper Pure-Image protocol).
    """
    if image_block and not user_text:
        user_full = image_block
    elif image_block:
        user_full = f"{image_block}\n{user_text}"
    else:
        user_full = user_text
    prompt = (
        f"<|im_start|>user\n{user_full}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    full = prompt + assistant_text + "<|im_end|>"
    return {"prompt": prompt, "full": full}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class InternVLDistillDataset(Dataset):
    """Each item:
        question: str
        choices: list[str] | None
        completion: str   (teacher CoT, text-mode)
        student_modality: 'image' (default) or 'text'
    """

    def __init__(self, items, dataset_name: str, font_path: str,
                 tokenizer, max_seq_len: int, max_tiles: int,
                 student_modality: str, pure_image: bool = False):
        self.items = items
        self.dataset_name = dataset_name
        self.font_path = font_path
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.max_tiles = max_tiles
        self.student_modality = student_modality
        self.pure_image = pure_image

    def __len__(self):
        return len(self.items)

    truncated_count = 0  # class-level counter; aggregated across __getitem__ calls

    def __getitem__(self, idx):
        ex = self.items[idx]
        question = ex["question"]
        choices = ex.get("choices", None)
        completion = ex["completion"]

        if self.student_modality == "image":
            img = render_image_for(question, choices, self.dataset_name, self.font_path)
            pixel_values = image_to_pixel_values(img, max_tiles=self.max_tiles)
            num_tiles = pixel_values.shape[0]
            # pure_image=True → user turn contains only the image; the rendered
            # question text is in the image itself, so no user-side text prompt.
            user_text = "" if self.pure_image else build_image_instruction(self.dataset_name)
            image_block = build_image_token_block(num_tiles)
        elif self.student_modality == "text":
            # Even text-only training needs a dummy single tile to keep the
            # forward pass shape consistent (InternVL3 always expects pixel_values).
            img = make_dummy_image()
            pixel_values = image_to_pixel_values(img, max_tiles=1)
            num_tiles = 1
            user_text = build_text_prompt(question, choices, self.dataset_name)
            image_block = build_image_token_block(num_tiles)
        else:
            raise ValueError(f"Unknown student_modality: {self.student_modality}")

        conv = make_intern_conversation(user_text, image_block, completion)
        prompt_ids = self.tokenizer(conv["prompt"], add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(conv["full"], add_special_tokens=False)["input_ids"]

        if len(full_ids) > self.max_seq_len:
            type(self).truncated_count += 1
            if type(self).truncated_count <= 5:
                # Log first 5 truncation events with details so user can decide
                # whether to raise --max_seq_len.
                print(f"  WARNING: truncating sample idx={idx} from "
                      f"{len(full_ids)} → {self.max_seq_len} tokens "
                      f"(prompt_only={len(prompt_ids)}, completion_will_be_clipped="
                      f"{max(0, len(prompt_ids) - self.max_seq_len) if len(prompt_ids) >= self.max_seq_len else max(0, len(full_ids) - self.max_seq_len - max(0, self.max_seq_len - len(prompt_ids)))})")
            full_ids = full_ids[:self.max_seq_len]
        prompt_len = min(len(prompt_ids), len(full_ids))

        labels = list(full_ids)
        # Mask everything in the prompt (image tokens, instructions, user turn).
        for i in range(prompt_len):
            labels[i] = -100
        # Mask any IMG_CONTEXT positions that fall inside the assistant span
        # (shouldn't happen, but be safe).
        img_ctx_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        for i in range(prompt_len, len(full_ids)):
            if full_ids[i] == img_ctx_id:
                labels[i] = -100

        attention_mask = [1] * len(full_ids)
        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "pixel_values": pixel_values,  # (num_tiles, 3, H, W)
            "image_flags": torch.tensor([1] * num_tiles, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

class InternVLCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(b["input_ids"].size(0) for b in batch)
        input_ids, attn, labels = [], [], []
        for b in batch:
            n = b["input_ids"].size(0)
            pad = max_len - n
            input_ids.append(F.pad(b["input_ids"], (0, pad), value=self.pad_token_id))
            attn.append(F.pad(b["attention_mask"], (0, pad), value=0))
            labels.append(F.pad(b["labels"], (0, pad), value=-100))
        pixel_values = torch.cat([b["pixel_values"] for b in batch], dim=0)
        image_flags = torch.cat([b["image_flags"] for b in batch], dim=0)
        return {
            "input_ids": torch.stack(input_ids, dim=0),
            "attention_mask": torch.stack(attn, dim=0),
            "labels": torch.stack(labels, dim=0),
            "pixel_values": pixel_values,
            "image_flags": image_flags,
        }


# ---------------------------------------------------------------------------
# Build training items
# ---------------------------------------------------------------------------

def build_items(args) -> List[Dict[str, Any]]:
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

    items = []
    for d in distill_data:
        q = d.get("question", "")
        comp = d.get("model_response", "")
        if not q or not comp:
            continue
        items.append({
            "question": q,
            "choices": d.get("choices", None),
            "completion": comp,
        })
    random.seed(args.seed)
    random.shuffle(items)
    return items


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_internvl3(model_id: str):
    print(f"Loading InternVL3 model: {model_id} (bf16, no quantization)")
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True, use_fast=False
    )
    # Make sure IMG_CONTEXT_TOKEN id is wired up on the model.
    img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    if img_ctx_id is None or img_ctx_id == tokenizer.unk_token_id:
        raise RuntimeError(f"Tokenizer is missing {IMG_CONTEXT_TOKEN}. Aborting.")
    model.img_context_token_id = img_ctx_id
    return model, tokenizer


def apply_lora(model, args):
    print(f"Applying LoRA: r={args.lora_r}, alpha={args.lora_alpha}, "
          f"target=LM-only (regex)")
    # NOTE: do NOT set task_type="CAUSAL_LM" — PEFT's PeftModelForCausalLM
    # wrapper auto-forwards `inputs_embeds=None`, which InternVLChatModel's
    # bespoke forward signature rejects. Generic PeftModel just passes our
    # collator's exact kwargs through to base_model.forward().
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=INTERNVL3_LM_TARGET_REGEX,
    )
    model = get_peft_model(model, lora_cfg)

    # Sanity check — ensure no vision-tower or connector params got adapters.
    bad = [n for n, p in model.named_parameters()
           if p.requires_grad and ("vision_model" in n or n.startswith("base_model.model.mlp1"))]
    if bad:
        raise RuntimeError(
            "LoRA target regex matched non-LM modules (refusing to train):\n  "
            + "\n  ".join(bad[:10])
        )
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {n_trainable:,} / {n_total:,} "
          f"({100 * n_trainable / n_total:.4f}%)")
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="LM-only self-distillation for InternVL3-8B (HF Trainer + PEFT)."
    )
    p.add_argument("--dataset", required=True, choices=["gsm8k", "arc", "mmlu"])
    p.add_argument("--model_id", type=str, default="OpenGVLab/InternVL3-8B")
    p.add_argument("--distill_data", required=True)
    p.add_argument("--correct_only", action="store_true")
    p.add_argument("--max_samples", type=int, default=None)

    p.add_argument("--output_dir", required=True)
    p.add_argument("--font_path", type=str, default="./NotoSansMath.otf")
    p.add_argument("--student_modality", type=str, default="image",
                   choices=["text", "image"],
                   help="LM-only headline runs use image (default).")

    # LoRA / optim
    p.add_argument("--lm_only", action="store_true",
                   help="Required for headline runs; kept as flag for "
                        "parallelism with self_distill.py CLI.")
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max_seq_len", type=int, default=2048)
    p.add_argument("--max_tiles", type=int, default=DEFAULT_MAX_TILES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--pure_image", action="store_true",
                   help="Train with no user-side text prompt (image-only user "
                        "turn). Avoids prompt-coupling that hurts pure-image eval.")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"InternVL3 LM-only Self-Distillation")
    print(f"{'='*60}")
    print(f"  Dataset:          {args.dataset}")
    print(f"  Model:            {args.model_id}")
    print(f"  Distill data:     {args.distill_data}")
    print(f"  Correct-only:     {args.correct_only}")
    print(f"  Student modality: {args.student_modality}")
    print(f"  LoRA r/alpha:     {args.lora_r}/{args.lora_alpha}")
    print(f"  Batch x grad:     {args.batch_size} x {args.grad_accum} "
          f"= {args.batch_size * args.grad_accum} effective")
    print(f"  Epochs:           {args.epochs}")
    print(f"  LR:               {args.lr}")
    print(f"  Output:           {args.output_dir}")
    print(f"{'='*60}\n")

    items = build_items(args)
    if not items:
        raise RuntimeError("No training items after filtering.")

    model, tokenizer = load_internvl3(args.model_id)
    model = apply_lora(model, args)
    # Order matters: enable_input_require_grads() must precede
    # gradient_checkpointing_enable() so the hook is registered before
    # the checkpoint wrapper sees forward calls. Otherwise
    # torch.utils.checkpoint warns "None of the inputs have requires_grad"
    # and gradients don't flow to LoRA params.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    train_ds = InternVLDistillDataset(
        items=items,
        dataset_name=args.dataset,
        font_path=args.font_path,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        max_tiles=args.max_tiles,
        student_modality=args.student_modality,
        pure_image=args.pure_image,
    )

    collator = InternVLCollator(
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,
        gradient_checkpointing=True,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        seed=args.seed,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
    )

    trainer.train()

    print(f"\nSaving LoRA adapter to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
