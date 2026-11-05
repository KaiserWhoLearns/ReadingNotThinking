#!/usr/bin/env python3
"""Handwriting OCR quality (WER/CER) vs image-mode accuracy.

Runs only the first step of OCR-2P (the transcription pass) and correlates
transcription quality against the image-mode (Pure Image) handwriting accuracy for
the same samples, to test whether the handwriting degradation is an OCR-capability
failure or a modality effect.

  image -> model transcribes -> WER/CER vs gold question text
  join on sample_idx with the image-mode run -> corr(WER, is_correct)
"""
import argparse
import json
import os
import re

from PIL import Image
from vllm import LLM, SamplingParams

OCR_PROMPT = (
    "You are an Optical Character Recognition (OCR) model. Your task is to extract "
    "all readable text from the provided image.\n\n"
    "Instructions:\n"
    "1. Identify and transcribe all visible text exactly as it appears, including "
    "numbers, punctuation, and symbols.\n"
    "2. Preserve line breaks and spacing whenever possible.\n"
    "3. Do not interpret, summarize, or translate the text - transcribe it exactly "
    "as shown.\n"
)


def norm(s):
    s = re.sub(r"\s+", " ", str(s or "").strip().lower())
    return re.sub(r"[^\w\s.]", "", s)


def edit(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    return edit(r, h) / max(len(r), 1)


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    return edit(r, h) / max(len(r), 1)


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx and dy else None


def load_gold(path):
    """Return list indexed by sample_idx with a 'question' field."""
    if path.endswith(".json"):
        d = json.load(open(path))
        return d if isinstance(d, list) else d.get("data", [])
    return [json.loads(l) for l in open(path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--gold", required=True, help="jsonl/json with question text")
    ap.add_argument("--imagemode", required=True, help="existing *_ablation_handwriting_evaluated.json")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_model_len", type=int, default=32768)
    ap.add_argument("--max_tokens", type=int, default=4096)
    args = ap.parse_args()

    gold = load_gold(args.gold)
    im = json.load(open(args.imagemode))
    im_recs = im.get("predictions") or im.get("results") or []
    im_by_idx = {int(r.get("sample_idx", r.get("idx", -1))): r for r in im_recs}

    files = sorted(f for f in os.listdir(args.images) if f.endswith(".png"))
    pairs = []
    for f in files:
        i = int(re.search(r"(\d+)", f).group(1))
        if i < len(gold) and i in im_by_idx:
            pairs.append((i, os.path.join(args.images, f), gold[i]))
        if len(pairs) >= args.n:
            break
    print("dataset=%s model=%s samples=%d (joined with image-mode run)"
          % (args.dataset, args.model, len(pairs)), flush=True)

    llm = LLM(model=args.model, max_model_len=args.max_model_len, dtype="bfloat16",
              gpu_memory_utilization=0.9, trust_remote_code=True, enforce_eager=False,
              allowed_local_media_path=os.path.abspath(args.images))
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    msgs = [[{"role": "user", "content": [
        {"type": "image_pil", "image_pil": Image.open(p).convert("RGB")},
        {"type": "text", "text": OCR_PROMPT}]}] for _, p, _ in pairs]
    print("transcribing %d handwriting images (OCR pass only)" % len(msgs), flush=True)
    outs = llm.chat(msgs, sampling_params=sp)

    recs = []
    for (idx, path, g), o in zip(pairs, outs):
        tr = o.outputs[0].text.strip()
        ref = str(g.get("question") or "")
        imr = im_by_idx[idx]
        recs.append({"sample_idx": idx, "dataset": args.dataset,
                     "gold_question": ref, "transcription": tr,
                     "wer": wer(ref, tr), "cer": cer(ref, tr),
                     "imagemode_correct": bool(imr.get("is_correct")),
                     "imagemode_response": str(imr.get("raw_response") or "")[:300]})

    n = len(recs)
    ys = [1.0 if r["imagemode_correct"] else 0.0 for r in recs]
    mw = sum(r["wer"] for r in recs) / n
    mc = sum(r["cer"] for r in recs) / n
    acc = sum(ys) / n
    r_wer = pearson([r["wer"] for r in recs], ys)
    r_cer = pearson([r["cer"] for r in recs], ys)
    # split accuracy by OCR quality
    med = sorted(r["wer"] for r in recs)[n // 2]
    lo = [r for r in recs if r["wer"] <= med]
    hi = [r for r in recs if r["wer"] > med]
    acc_lo = sum(1 for r in lo if r["imagemode_correct"]) / max(len(lo), 1)
    acc_hi = sum(1 for r in hi if r["imagemode_correct"]) / max(len(hi), 1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    s = ("handwriting OCR quality vs image-mode accuracy\n"
         "  dataset: %s   model: %s   n=%d\n"
         "  mean WER: %.4f   mean CER: %.4f\n"
         "  image-mode accuracy (existing run): %.4f\n"
         "  corr(WER, image-mode correct): %s\n"
         "  corr(CER, image-mode correct): %s\n"
         "  acc | low-WER half:  %.4f  (n=%d)\n"
         "  acc | high-WER half: %.4f  (n=%d)\n"
         % (args.dataset, args.model, n, mw, mc, acc,
            ("%.4f" % r_wer) if r_wer is not None else "n/a",
            ("%.4f" % r_cer) if r_cer is not None else "n/a",
            acc_lo, len(lo), acc_hi, len(hi)))
    open(args.out + "_summary.txt", "w").write(s)
    print(s, flush=True)


if __name__ == "__main__":
    main()
