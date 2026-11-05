"""
LM-only self-distillation trainer for Qwen3-VL-8B (bf16 + PEFT, no Unsloth).

Parallel to train_distill_internvl.py — uses vanilla
transformers.Trainer + peft LoraConfig on a bf16 model loaded via
Qwen3VLForConditionalGeneration. This replaces the Unsloth 4-bit path
in self_distill.py for cleaner cross-model comparison with InternVL3.

Usage:
    python train_distill_qwen3vl_bf16.py --dataset mmlu \
        --distill_data ./output/mmlu_distill_qwen3vl.json --correct_only \
        --output_dir ./output/qwen3vl_mmlu_lm_only_bf16

LoRA target modules: regex over `model.language_model.layers.*` —
vision encoder (`model.visual.*`) and the language_model embeddings
carry no adapter.
"""

import argparse
import json
import os
import random
from typing import List, Dict, Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model

from self_distill import (
    render_gsm8k_image,
    render_arc_image,
    format_gsm8k_text_prompt,
    format_arc_text_prompt,
    make_dummy_image,
    ARC_IMAGE_INSTRUCTION,
)

# ---------------------------------------------------------------------------
# LoRA target — Qwen3-VL LM-only (regex form)
# ---------------------------------------------------------------------------
# Qwen3-VL module names: model.language_model.layers.\d+.self_attn.{q,k,v,o}_proj
# and ...mlp.{gate,up,down}_proj. Vision tower lives under model.visual.*
# and is excluded by this regex.
QWEN3VL_LM_TARGET_REGEX = (
    r".*model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


# ---------------------------------------------------------------------------
# Conversation construction (Qwen3-VL native chat template)
# ---------------------------------------------------------------------------

def build_user_messages(question, choices, dataset, font_path, modality, pure_image=False):
    """Return (user_messages_list, image_or_none) for Qwen3-VL chat template.

    user_messages_list is the [{"role":"user","content":[...]}] block.
    pure_image=True drops the user-side text instruction so the user turn
    contains only the rendered image (matches the eval-side Pure Image protocol).
    """
    if dataset == "gsm8k":
        text_prompt = format_gsm8k_text_prompt(question)
        img_instruction = "Solve the math problem shown in the image."
        renderer = lambda: render_gsm8k_image(question, font_path)
    elif dataset in ("arc", "mmlu"):
        text_prompt = format_arc_text_prompt(question, choices)
        img_instruction = ARC_IMAGE_INSTRUCTION
        renderer = lambda: render_arc_image(question, choices, font_path)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    if modality == "text":
        return [{"role": "user", "content": [{"type": "text", "text": text_prompt}]}], None

    img = renderer()
    if modality == "image":
        content = [{"type": "image", "image": img}]
        if not pure_image:
            content.append({"type": "text", "text": img_instruction})
        return [{"role": "user", "content": content}], img
    if modality == "mixed":
        return [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": text_prompt},
        ]}], img
    raise ValueError(f"Unknown modality: {modality}")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class Qwen3VLDistillDataset(Dataset):
    """Each item: {question, choices, completion}.

    Builds (input_ids, attention_mask, labels, pixel_values?, image_grid_thw?)
    via the Qwen3-VL processor. Labels mask everything before the assistant
    response so the model only learns to predict the completion tokens.
    """

    truncated_count = 0  # class-level counter

    def __init__(self, items, dataset_name, font_path, processor,
                 max_seq_len, student_modality, pure_image=False):
        self.items = items
        self.dataset_name = dataset_name
        self.font_path = font_path
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_seq_len = max_seq_len
        self.student_modality = student_modality
        self.pure_image = pure_image

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ex = self.items[idx]
        question = ex["question"]
        choices = ex.get("choices", None)
        completion = ex["completion"]

        user_msgs, img = build_user_messages(
            question, choices, self.dataset_name,
            self.font_path, self.student_modality,
            pure_image=self.pure_image,
        )
        full_msgs = user_msgs + [{"role": "assistant", "content": [
            {"type": "text", "text": completion}]}]

        # Build prompt (everything up to assistant response start) and full
        # conversation, both text-templated.
        prompt_text = self.processor.apply_chat_template(
            user_msgs, tokenize=False, add_generation_prompt=True,
        )
        full_text = self.processor.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False,
        )

        # Tokenize WITH images using the processor (image_grid_thw needed).
        proc_kwargs = dict(text=[full_text], padding=False, return_tensors="pt")
        if img is not None:
            proc_kwargs["images"] = [img]
        full = self.processor(**proc_kwargs)

        prompt_ids = self.processor(
            text=[prompt_text],
            images=[img] if img is not None else None,
            padding=False, return_tensors="pt",
        )["input_ids"][0]

        input_ids = full["input_ids"][0]
        attention_mask = full["attention_mask"][0]

        if input_ids.size(0) > self.max_seq_len:
            type(self).truncated_count += 1
            if type(self).truncated_count <= 5:
                print(f"  WARNING: truncating sample idx={idx} from "
                      f"{input_ids.size(0)} → {self.max_seq_len} tokens "
                      f"(prompt_only={prompt_ids.size(0)})")
            input_ids = input_ids[: self.max_seq_len]
            attention_mask = attention_mask[: self.max_seq_len]

        labels = input_ids.clone()
        prompt_len = min(prompt_ids.size(0), labels.size(0))
        labels[:prompt_len] = -100

        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if img is not None:
            out["pixel_values"] = full["pixel_values"][0] if full["pixel_values"].dim() > 4 else full["pixel_values"]
            if "image_grid_thw" in full:
                out["image_grid_thw"] = full["image_grid_thw"][0] if full["image_grid_thw"].dim() > 1 else full["image_grid_thw"]
        return out


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

class Qwen3VLCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        max_len = max(b["input_ids"].size(0) for b in batch)
        input_ids, attn, labels = [], [], []
        for b in batch:
            n = b["input_ids"].size(0)
            pad = max_len - n
            input_ids.append(F.pad(b["input_ids"], (0, pad), value=self.pad_token_id))
            attn.append(F.pad(b["attention_mask"], (0, pad), value=0))
            labels.append(F.pad(b["labels"], (0, pad), value=-100))

        out = {
            "input_ids": torch.stack(input_ids, dim=0),
            "attention_mask": torch.stack(attn, dim=0),
            "labels": torch.stack(labels, dim=0),
        }
        # Stack image tensors only if present in every sample (consistent
        # student modality batches; we never mix text-only and image-only
        # in one batch by construction).
        if "pixel_values" in batch[0]:
            out["pixel_values"] = torch.cat([b["pixel_values"] for b in batch], dim=0)
            if "image_grid_thw" in batch[0]:
                out["image_grid_thw"] = torch.stack(
                    [b["image_grid_thw"] for b in batch], dim=0,
                )
        return out


# ---------------------------------------------------------------------------
# Build training items
# ---------------------------------------------------------------------------

def build_items(args):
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
# Model loading + LoRA
# ---------------------------------------------------------------------------

def load_qwen3vl(model_id):
    print(f"Loading Qwen3-VL: {model_id} (bf16, no quantization)")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def apply_lora(model, args):
    print(f"Applying LoRA: r={args.lora_r}, alpha={args.lora_alpha}, target=LM-only")
    cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=QWEN3VL_LM_TARGET_REGEX,
    )
    model = get_peft_model(model, cfg)

    bad = [n for n, p in model.named_parameters()
           if p.requires_grad and "model.visual" in n]
    if bad:
        raise RuntimeError(
            "LoRA target regex matched vision-tower modules:\n  "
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
        description="LM-only self-distillation for Qwen3-VL-8B (bf16, no Unsloth)."
    )
    p.add_argument("--dataset", required=True, choices=["gsm8k", "arc", "mmlu"])
    p.add_argument("--model_id", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--distill_data", required=True)
    p.add_argument("--correct_only", action="store_true")
    p.add_argument("--max_samples", type=int, default=None)

    p.add_argument("--output_dir", required=True)
    p.add_argument("--font_path", type=str, default="./NotoSansMath.otf")
    p.add_argument("--student_modality", type=str, default="image",
                   choices=["text", "image", "mixed"])

    p.add_argument("--lm_only", action="store_true",
                   help="Required for headline LM-only runs (kept for parallelism with self_distill.py CLI).")
    p.add_argument("--pure_image", action="store_true",
                   help="Drop user-side text instruction; user turn contains only the rendered image. "
                        "Matches the Pure Image eval protocol used elsewhere in the paper.")
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max_seq_len", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=500)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"Qwen3-VL LM-only Self-Distillation (bf16 + PEFT)")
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

    model, processor = load_qwen3vl(args.model_id)
    model = apply_lora(model, args)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    train_ds = Qwen3VLDistillDataset(
        items=items,
        dataset_name=args.dataset,
        font_path=args.font_path,
        processor=processor,
        max_seq_len=args.max_seq_len,
        student_modality=args.student_modality,
        pure_image=args.pure_image,
    )

    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    collator = Qwen3VLCollator(pad_token_id=pad_id)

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
    processor.save_pretrained(args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
