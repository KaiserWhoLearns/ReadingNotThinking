#!/usr/bin/env python3
"""SQuAD v2 image-mode inference on vLLM: instr_img / pure_img / ocr1p / ocr2p.

Modes:
  instr_img  content as image, task instruction as text
  pure_img   instruction rendered and concatenated at the top of the document
             image; the model receives ONLY the image
  ocr1p      same image as instr_img, but instructed to extract all text first
             and then answer, in a single pass
  ocr2p      two passes: transcribe the image, then answer from that text alone

Speed: each stage issues ONE batched llm.chat() so vLLM's continuous batching
keeps the GPU busy; ocr2p transcribes each distinct image once rather than
once per question.

Missing font or missing image is a hard error, never a silent fallback -- a
degraded render silently measures unreadable images.
"""
import argparse
import json
import os
import re
import string
import sys
from collections import Counter

from PIL import Image, ImageDraw, ImageFont
from vllm import LLM, SamplingParams

SYSTEM = ("You are an AI assistant that reads a passage shown as an image and "
          "answers questions about it.\nRead the passage in the image carefully "
          "and answer the question using only what the passage says.\nIf the "
          "passage does not contain the answer, say \"I cannot find the answer "
          "in the passage.\"\nProvide a short, direct answer.")

OCR_SYSTEM = ("You are an Optical Character Recognition (OCR) model. Your task "
              "is to extract all readable text from the provided image.\n"
              "Instructions:\n"
              "1. Identify and transcribe all visible text exactly as it appears.\n"
              "2. Preserve line breaks and spacing.\n"
              "3. If unclear, write [illegible].\n"
              "4. Do not interpret, summarize, or translate.")

OCR1P_SYSTEM = ("You are an Optical Character Recognition (OCR) model and an "
                "expert at reading comprehension. Your task involves two steps:\n"
                "1. Extract all readable text from the provided image.\n"
                "2. Then treat the extracted content as a passage and answer the "
                "question from it.\nProvide a short, direct final answer.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--squad_json", required=True)
    p.add_argument("--images_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--mode", required=True,
                   choices=["instr_img", "pure_img", "ocr1p", "ocr2p"])
    p.add_argument("--font_path", default=None,
                   help="required for pure_img (instruction banner)")
    p.add_argument("--font_size", type=int, default=22)
    p.add_argument("--max_model_len", type=int, default=16384)
    p.add_argument("--max_tokens", type=int, help="Generation limit (1024 by default, 4096 for OCR-1P)")
    p.add_argument("--ocr_max_tokens", type=int, default=4096,
                   help="Transcription limit for OCR-2P passages")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    args = p.parse_args()
    if args.max_tokens is None:
        args.max_tokens = 4096 if args.mode == "ocr1p" else 1024
    return args


def norm(s):
    s = s.lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    pt, gt = norm(pred).split(), norm(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(pt), ns / len(gt)
    return 2 * pr * rc / (pr + rc)


def load_font(path, size):
    if not path or not os.path.exists(path):
        raise SystemExit(
            "FATAL: pure_img needs a real font; --font_path %r missing.\n"
            "Refusing ImageFont.load_default(): it is a bitmap face and would "
            "silently render the instruction unreadably." % path)
    return ImageFont.truetype(path, size)


def banner(text, width, font, pad=16):
    """Render the instruction as a strip to sit atop the document image."""
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if dummy.textlength(t, font=font) <= width - 2 * pad:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    lh = int(font.size * 1.5)
    img = Image.new("RGB", (width, lh * len(lines) + 2 * pad), "white")
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        d.text((pad, pad + i * lh), ln, fill="black", font=font)
    return img


def stack(top, bottom):
    w = max(top.width, bottom.width)
    out = Image.new("RGB", (w, top.height + bottom.height), "white")
    out.paste(top, (0, 0))
    out.paste(bottom, (0, top.height))
    return out


def main():
    a = parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    data = json.load(open(a.squad_json))

    items, missing = [], []
    for art in data["data"]:
        ip = os.path.join(a.images_dir, art["title"] + "_screenshot.png")
        if not os.path.exists(ip):
            missing.append(art["title"])
            continue
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                ans = qa.get("answers") or {}
                g = ans.get("text", []) if isinstance(ans, dict) else \
                    [x.get("text") for x in ans]
                g = [x for x in g if x]
                if g:
                    items.append({"qid": qa["id"], "title": art["title"],
                                  "question": qa["question"], "golds": g,
                                  "image": ip})
    if missing:
        print("FATAL: no image for %d context(s): %s" % (len(missing), missing))
        sys.exit(2)
    print("cell %s [%s]: %d questions / %d contexts"
          % (a.tag, a.mode, len(items), len({i["title"] for i in items})))

    llm = LLM(model=a.model_path, trust_remote_code=True,
              tensor_parallel_size=a.tensor_parallel_size,
              max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_memory_utilization,
              max_num_seqs=a.batch_size,
              limit_mm_per_prompt={"image": 1})
    sp = SamplingParams(temperature=a.temperature, max_tokens=a.max_tokens)
    is_iv = "internvl" in a.model_path.lower()

    def conv(system, content):
        if is_iv:
            # InternVL's template concatenates a str system prompt with list
            # content and raises; it takes a single user turn instead.
            content = list(content)
            content[-1] = dict(content[-1])
            content[-1]["text"] = system + "\n\n" + content[-1]["text"]
            return [{"role": "user", "content": content}]
        return [{"role": "system", "content": system},
                {"role": "user", "content": content}]

    imgs = {}

    def img_of(p):
        if p not in imgs:
            imgs[p] = Image.open(p).convert("RGB")
        return imgs[p]

    if a.mode == "ocr2p":
        # stage 1: transcribe each DISTINCT image once
        paths = sorted({i["image"] for i in items})
        sp_ocr = SamplingParams(temperature=0.1, max_tokens=a.ocr_max_tokens)
        convs = [conv(OCR_SYSTEM,
                      [{"type": "image_pil", "image_pil": img_of(p)},
                       {"type": "text", "text": "Please extract all text from this image:"}])
                 for p in paths]
        outs = llm.chat(convs, sampling_params=sp_ocr)
        text_of = {p: o.outputs[0].text.strip() for p, o in zip(paths, outs)}
        print("stage 1: transcribed %d images" % len(paths))
        # stage 2: answer from the transcription alone (pure-text query)
        convs = []
        for it in items:
            q = ("Answer the following question based on the passage below.\n\n"
                 "Passage:\n%s\n\nQuestion: %s\n\nProvide a short, direct answer."
                 % (text_of[it["image"]], it["question"]))
            convs.append([{"role": "user", "content": q}])
        outs = llm.chat(convs, sampling_params=sp)

    else:
        font = load_font(a.font_path, a.font_size) if a.mode == "pure_img" else None
        convs = []
        for it in items:
            im = img_of(it["image"])
            if a.mode == "instr_img":
                c = [{"type": "image_pil", "image_pil": im},
                     {"type": "text", "text":
                      "Question: %s\n\nAnswer the question using only the passage "
                      "shown in the image above." % it["question"]}]
                convs.append(conv(SYSTEM, c))
            elif a.mode == "ocr1p":
                c = [{"type": "image_pil", "image_pil": im},
                     {"type": "text", "text":
                      "Please first extract all text from this image using your OCR "
                      "capability, then answer the question based on the extracted "
                      "content.\n\nQuestion: %s" % it["question"]}]
                convs.append(conv(OCR1P_SYSTEM, c))
            else:  # pure_img: instruction rendered INTO the image, no text prompt
                head = banner(
                    "Read the passage below and answer the question using only "
                    "what it says. Give a short, direct answer.  Question: %s"
                    % it["question"], im.width, font)
                c = [{"type": "image_pil", "image_pil": stack(head, im)}]
                messages = [{"role": "user", "content": c}]
                if "qwen" in a.model_path.lower():
                    messages.insert(0, {"role": "system", "content": ""})
                convs.append(messages)
        outs = llm.chat(convs, sampling_params=sp)

    results = []
    n_trunc = 0
    for it, o in zip(items, outs):
        pred = o.outputs[0].text.strip()
        # Record finish_reason so truncation is a fact, not a guess. OCR-1P asks
        # the model to transcribe AND answer in one pass, so a budget sized for
        # a short answer silently cuts the answer off the end of a transcription
        # and the cell just looks like a weak model.
        fr = getattr(o.outputs[0], "finish_reason", None)
        if fr == "length":
            n_trunc += 1
        results.append({"question_id": it["qid"], "title": it["title"],
                        "question": it["question"], "gold_answers": it["golds"],
                        "predicted_answer": pred, "finish_reason": fr,
                        "f1_score": max(f1(pred, g) for g in it["golds"]),
                        "exact_match": int(any(norm(pred) == norm(g) for g in it["golds"]))})

    if n_trunc:
        print("WARNING: %d/%d answers hit the token cap (finish_reason=length)"
              % (n_trunc, len(results)))
    if n_trunc > 0.05 * len(results):
        raise SystemExit(
            "FATAL: %d/%d answers truncated (%.0f%%) for cell %s -- refusing to "
            "write. Raise --max_tokens." % (n_trunc, len(results),
                                            100.0 * n_trunc / len(results), a.tag))

    avg = sum(r["f1_score"] for r in results) / len(results)
    out = {"final_stats": {"cell": a.tag, "mode": a.mode, "model": a.model_path,
                           "images_dir": a.images_dir,
                           "max_tokens": a.max_tokens, "n_truncated": n_trunc,
                           "total_questions_evaluated": len(results),
                           "total_contexts_evaluated": len({r["title"] for r in results}),
                           "overall_avg_f1": avg},
           "results": results}
    dest = os.path.join(a.output_dir, "%s_detailed_results.json" % a.tag)
    json.dump(out, open(dest, "w"), ensure_ascii=False, indent=1)
    print("WROTE %s (%d q, raw F1 %.4f)" % (dest, len(results), avg))


if __name__ == "__main__":
    main()
