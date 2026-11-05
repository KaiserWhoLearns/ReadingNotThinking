"""
Render MMLU test-split eval images in the layout expected by
validate_mmlu_vllm.py / validate_mmlu_internvl_vllm.py.

Output:
    OUT_DIR/
      <subject>_test/
        metadata.json   # [{"index":..., "question":..., "choices":[...], "answer":..}, ...]
        question_0000.png
        question_0001.png
        ...

Usage:
    python prepare_mmlu_eval_images.py --output_dir ./data/mmlu_image \
        --font_path ./NotoSansMath.otf [--max_per_subject 5] [--total_cap 64]
"""
import argparse
import json
import os
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

WIDTH, HEIGHT = 1280, 720
FONT_SIZE = 80
MIN_FONT_SIZE = 8
CHOICE_LABELS = ['A', 'B', 'C', 'D']
ANSWER_INSTRUCTION = (
    "\nEnclose only the final answer within <answer> and </answer>."
    " Do not include any additional text inside the tags."
)


def render(question, choices, font_path, out_path):
    full_q = question + ANSWER_INSTRUCTION
    img = Image.new("RGB", (WIDTH, HEIGHT), color="white")
    draw = ImageDraw.Draw(img)
    margin, max_w, max_h = 50, WIDTH - 100, HEIGHT - 100
    font_size = FONT_SIZE
    while font_size >= MIN_FONT_SIZE:
        font = ImageFont.truetype(font_path, font_size)
        q_lines, current = [], ""
        for w in full_q.split():
            test = current + (" " if current else "") + w
            bbox = draw.textbbox((0, 0), test, font=font)
            if bbox[2] - bbox[0] > max_w:
                if current:
                    q_lines.append(current); current = w
                else:
                    if len(w) > 30:
                        mid = len(w) // 2
                        q_lines.append(w[:mid] + "-"); current = w[mid:]
                    else:
                        q_lines.append(w); current = ""
            else:
                current = test
        if current:
            q_lines.append(current)
        c_lines = []
        for i, c in enumerate(choices[:4]):
            ct = f"{CHOICE_LABELS[i]}. {c}"
            bbox = draw.textbbox((0, 0), ct, font=font)
            if bbox[2] - bbox[0] > max_w:
                cl = f"{CHOICE_LABELS[i]}. "
                for word in c.split():
                    t = cl + word + " "
                    bbox = draw.textbbox((0, 0), t, font=font)
                    if bbox[2] - bbox[0] > max_w and len(cl) > 3:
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
    cy = (HEIGHT - total) // 2
    for line in q_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        x = (WIDTH - (bbox[2] - bbox[0])) // 2
        draw.text((x, cy), line, font=font, fill="black"); cy += lh
    cy += gap
    for line in c_lines:
        draw.text((margin, cy), line, font=font, fill="black"); cy += lh
    img.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--font_path", default="./NotoSansMath.otf")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_per_subject", type=int, default=None,
                    help="Cap rendered items per subject (smoke).")
    ap.add_argument("--total_cap", type=int, default=None,
                    help="Stop after this many total rendered items.")
    args = ap.parse_args()

    from datasets import load_dataset
    print(f"Loading cais/mmlu split={args.split}...")
    ds = load_dataset("cais/mmlu", "all", split=args.split)
    print(f"  {len(ds)} samples")

    by_subject = defaultdict(list)
    for it in ds:
        by_subject[it["subject"]].append(it)

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    total = 0
    for subj, items in tqdm(sorted(by_subject.items()), desc="subjects"):
        if args.max_per_subject is not None:
            items = items[:args.max_per_subject]
        if not items:
            continue
        sub_dir = out_root / f"{subj}_{args.split}"
        sub_dir.mkdir(exist_ok=True)
        meta = []
        for idx, it in enumerate(items):
            if args.total_cap is not None and total >= args.total_cap:
                break
            png = sub_dir / f"question_{idx:04d}.png"
            if not png.exists():
                render(it["question"], list(it["choices"]),
                       args.font_path, str(png))
            meta.append({
                "index": idx,
                "question": it["question"],
                "choices": list(it["choices"]),
                "answer": int(it["answer"]),
                "subject": subj,
            })
            total += 1
        with open(sub_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)
        if args.total_cap is not None and total >= args.total_cap:
            break

    print(f"Rendered {total} MMLU eval images under {out_root}")


if __name__ == "__main__":
    main()
