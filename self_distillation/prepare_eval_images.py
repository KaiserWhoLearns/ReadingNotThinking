"""
Render eval images for MMLU / ARC / HumanEval into the directory layout
the validate_*_vllm.py scripts expect.

Usage:
    python prepare_eval_images.py --benchmark mmlu     --output_dir ./data/mmlu_image
    python prepare_eval_images.py --benchmark arc      --output_dir ./data/arc_test/arc_test_images
    python prepare_eval_images.py --benchmark humaneval --output_dir ./data/humaneval_test/humaneval_test_images
"""
import argparse
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

WIDTH, HEIGHT = 1280, 720
HUMANEVAL_W, HUMANEVAL_H = 1600, 1200
FONT_SIZE = 80
MIN_FONT_SIZE = 8
ANSWER_INSTRUCTION = (
    "\nEnclose only the final answer within <answer> and </answer>."
    " Do not include any additional text inside the tags."
)


def _wrap_lines(draw, text, font, max_width):
    lines, current = [], ""
    for w in text.split():
        test = current + (" " if current else "") + w
        if draw.textbbox((0, 0), test, font=font)[2] > max_width:
            if current:
                lines.append(current); current = w
            else:
                if len(w) > 30:
                    mid = len(w) // 2
                    lines.append(w[:mid] + "-"); current = w[mid:]
                else:
                    lines.append(w); current = ""
        else:
            current = test
    if current:
        lines.append(current)
    return lines


def render_mcq(question, choices, font_path, out_path,
               width=WIDTH, height=HEIGHT, choice_labels=None):
    if choice_labels is None:
        choice_labels = ['A', 'B', 'C', 'D'][:len(choices)]
    full_q = question + ANSWER_INSTRUCTION
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)
    margin, max_w, max_h = 50, width - 100, height - 100
    font_size = FONT_SIZE
    while font_size >= MIN_FONT_SIZE:
        font = ImageFont.truetype(font_path, font_size)
        q_lines = _wrap_lines(draw, full_q, font, max_w)
        c_lines = []
        for i, c in enumerate(choices):
            ct = f"{choice_labels[i]}. {c}"
            if draw.textbbox((0, 0), ct, font=font)[2] > max_w:
                cl = f"{choice_labels[i]}. "
                for word in c.split():
                    t = cl + word + " "
                    if draw.textbbox((0, 0), t, font=font)[2] > max_w and len(cl) > 3:
                        c_lines.append(cl.strip()); cl = "   " + word + " "
                    else:
                        cl = t
                if cl.strip():
                    c_lines.append(cl.strip())
            else:
                c_lines.append(ct)
        lh = font_size + 12
        gap = 25
        if len(q_lines) * lh + gap + len(c_lines) * lh <= max_h:
            break
        font_size -= 4
    lh = font_size + 12
    gap = 25
    total = len(q_lines) * lh + gap + len(c_lines) * lh
    cy = (height - total) // 2
    for line in q_lines:
        bb = draw.textbbox((0, 0), line, font=font)
        x = (width - (bb[2] - bb[0])) // 2
        draw.text((x, cy), line, font=font, fill="black"); cy += lh
    cy += gap
    for line in c_lines:
        draw.text((margin, cy), line, font=font, fill="black"); cy += lh
    img.save(out_path)


def render_text(text, font_path, out_path, width=HUMANEVAL_W, height=HUMANEVAL_H):
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)
    margin, max_w, max_h = 50, width - 100, height - 100
    font_size = FONT_SIZE
    while font_size >= MIN_FONT_SIZE:
        font = ImageFont.truetype(font_path, font_size)
        all_lines = []
        for raw_line in text.split("\n"):
            if not raw_line:
                all_lines.append("")
                continue
            wrapped = _wrap_lines(draw, raw_line, font, max_w)
            if not wrapped:
                wrapped = [""]
            all_lines.extend(wrapped)
        lh = font_size + 4
        if len(all_lines) * lh <= max_h:
            break
        font_size -= 4
    lh = font_size + 4
    cy = max(margin, (height - len(all_lines) * lh) // 2)
    for line in all_lines:
        draw.text((margin, cy), line, font=font, fill="black")
        cy += lh
    img.save(out_path)


def prepare_mmlu(out_dir, font_path, split="test"):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split=split)
    print(f"  loaded {len(ds)} samples")
    by_subj = {}
    for it in ds:
        by_subj.setdefault(it["subject"], []).append(it)
    out_root = Path(out_dir); out_root.mkdir(parents=True, exist_ok=True)
    total = 0
    for subj, items in tqdm(sorted(by_subj.items()), desc="subjects"):
        sub_dir = out_root / f"{subj}_{split}"
        sub_dir.mkdir(exist_ok=True)
        meta = []
        for idx, it in enumerate(items):
            png = sub_dir / f"question_{idx:04d}.png"
            if not png.exists():
                render_mcq(it["question"], list(it["choices"]), font_path, str(png))
            meta.append({"index": idx, "question": it["question"],
                         "choices": list(it["choices"]), "answer": int(it["answer"]),
                         "subject": subj})
            total += 1
        with open(sub_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)
    print(f"  total: {total}")


def prepare_arc(out_dir, font_path, split="test"):
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    print(f"  loaded {len(ds)} samples")
    out_root = Path(out_dir); out_root.mkdir(parents=True, exist_ok=True)
    meta = []
    labels_az = ['A', 'B', 'C', 'D', 'E']
    for i, it in enumerate(tqdm(ds, desc="arc")):
        choices = it["choices"]["text"]
        choice_labels = [c if c in labels_az else labels_az[idx]
                         for idx, c in enumerate(it["choices"]["label"])]
        gt_letter = it["answerKey"]
        # answer index = index of gt_letter in choice_labels, default 0
        try:
            ans_idx = choice_labels.index(gt_letter)
        except ValueError:
            try:
                ans_idx = labels_az.index(gt_letter)
            except ValueError:
                ans_idx = 0
        png = out_root / f"question_{i:04d}.png"
        if not png.exists():
            render_mcq(it["question"], choices, font_path, str(png),
                       choice_labels=choice_labels)
        meta.append({"index": i, "question": it["question"],
                     "choices": choices, "answer": ans_idx,
                     "answer_key": gt_letter})
    with open(out_root / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  total: {len(meta)}")


def prepare_humaneval(out_dir, font_path, split="test"):
    from datasets import load_dataset
    ds = load_dataset("openai_humaneval", split=split)
    print(f"  loaded {len(ds)} samples")
    out_root = Path(out_dir); out_root.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, it in enumerate(tqdm(ds, desc="humaneval")):
        png = out_root / f"problem_{i:04d}.png"
        if not png.exists():
            render_text(it["prompt"], font_path, str(png),
                        width=HUMANEVAL_W, height=HUMANEVAL_H)
        meta.append({"index": i, "task_id": it["task_id"], "prompt": it["prompt"],
                     "canonical_solution": it.get("canonical_solution", ""),
                     "test": it.get("test", ""), "entry_point": it["entry_point"],
                     "image_path": f"problem_{i:04d}.png"})
    with open(out_root / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  total: {len(meta)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=["mmlu", "arc", "humaneval"])
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--font_path", default="./NotoSansMath.otf")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    print(f"Preparing {args.benchmark} eval images → {args.output_dir}")
    if args.benchmark == "mmlu":
        prepare_mmlu(args.output_dir, args.font_path, args.split)
    elif args.benchmark == "arc":
        prepare_arc(args.output_dir, args.font_path, args.split)
    elif args.benchmark == "humaneval":
        prepare_humaneval(args.output_dir, args.font_path, args.split)
    print("Done.")


if __name__ == "__main__":
    main()
