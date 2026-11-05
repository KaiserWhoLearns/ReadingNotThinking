#!/usr/bin/env python3
"""SQuAD v2 image-mode inference for GPT-5, mirroring squad_modes_vllm.py.

The paper's SQuAD cells came from an earlier script that is not in this repository, so
prompts may differ from the ones behind the published numbers.

Defaults to gpt-5-2025-08-07, the model the run configs record for the SQuAD and
QASPER GPT rows. Reads OPENAI_API_KEY.

Aborts on quota/auth failures rather than recording an empty answer, which
would score as wrong and look like a model failure.
"""
import argparse
import base64
import concurrent.futures as cf
import io
import json
import os
import re
import string
import sys
import time
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

SYSTEM = ("You are an AI assistant that reads a passage shown as an image and "
          "answers questions about it.\nRead the passage in the image carefully "
          "and answer the question using only what the passage says.\nIf the "
          "passage does not contain the answer, say \"I cannot find the answer "
          "in the passage.\"\nProvide a short, direct answer.")
OCR_SYSTEM = ("You are an Optical Character Recognition (OCR) model. Extract all "
              "readable text from the provided image exactly as it appears. "
              "Preserve line breaks. Do not interpret, summarize, or translate.")
OCR1P_SYSTEM = ("You are an OCR model and an expert at reading comprehension. "
                "First extract all readable text from the image, then treat it as "
                "a passage and answer the question from it. Give a short, direct "
                "final answer.")


class FatalError(RuntimeError):
    pass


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
    n = sum(common.values())
    if n == 0:
        return 0.0
    p, r = n / len(pt), n / len(gt)
    return 2 * p * r / (p + r)


def b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def banner(text, width, font, pad=16):
    d0 = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d0.textlength(t, font=font) <= width - 2 * pad:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    lh = int(font.size * 1.5)
    im = Image.new("RGB", (width, lh * len(lines) + 2 * pad), "white")
    d = ImageDraw.Draw(im)
    for i, ln in enumerate(lines):
        d.text((pad, pad + i * lh), ln, fill="black", font=font)
    return im


def stack(a, b):
    w = max(a.width, b.width)
    o = Image.new("RGB", (w, a.height + b.height), "white")
    o.paste(a, (0, 0))
    o.paste(b, (0, a.height))
    return o


def call(client, model, system, parts, max_tokens):
    """One completion, retrying empties with a larger budget.

    GPT-5 counts reasoning tokens against max_completion_tokens, so a budget
    that looks generous for the visible answer can be consumed entirely by
    reasoning and return empty content. At 512 this silently emptied 96% of the
    OCR-1P cell (raw F1 0.0030) -- a cell that looked like catastrophic model
    failure but was purely a budget problem. Escalate instead of accepting "".
    """
    budget = max_tokens
    for attempt in range(6):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": parts}],
                max_completion_tokens=budget)
            txt = (r.choices[0].message.content or "").strip()
            if txt:
                return txt
            fr = getattr(r.choices[0], "finish_reason", None)
            if budget >= 32768:
                return ""   # genuinely empty; counted and surfaced below
            budget = min(budget * 4, 32768)
            print("  empty content (finish_reason=%s); retrying at %d tokens"
                  % (fr, budget), flush=True)
            continue
        except Exception as e:
            s = str(e).lower()
            if any(k in s for k in ("insufficient_quota", "invalid_api_key",
                                    "billing", "401")):
                raise FatalError("aborting: API unusable: %s" % e)
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--squad_json", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", required=True,
                    choices=["instr_img", "pure_img", "ocr1p", "ocr2p"])
    ap.add_argument("--model", default="gpt-5-2025-08-07")
    ap.add_argument("--font_path", required=False)
    ap.add_argument("--font_size", type=int, default=22)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max_tokens", type=int, default=4096)
    a = ap.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)

    from openai import OpenAI
    client = OpenAI()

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
                g = ans.get("text", []) if isinstance(ans, dict) else []
                g = [x for x in g if x]
                if g:
                    items.append({"qid": qa["id"], "title": art["title"],
                                  "question": qa["question"], "golds": g, "image": ip})
    if missing:
        print("FATAL: missing images: %s" % missing)
        sys.exit(2)
    print("cell %s [%s]: %d questions / %d contexts"
          % (a.tag, a.mode, len(items), len({i["title"] for i in items})))

    cache = {}

    def img_of(p):
        if p not in cache:
            cache[p] = Image.open(p).convert("RGB")
        return cache[p]

    if a.mode == "ocr2p":
        paths = sorted({i["image"] for i in items})
        texts = {}
        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            fut = {ex.submit(call, client, a.model, OCR_SYSTEM,
                             [{"type": "text", "text": "Please extract all text from this image:"},
                              {"type": "image_url", "image_url": {
                                  "url": "data:image/png;base64," + b64(img_of(p))}}],
                             2048): p for p in paths}
            for f in cf.as_completed(fut):
                texts[fut[f]] = f.result()
        print("stage 1: transcribed %d images" % len(texts))

        def work(it):
            q = ("Answer the following question based on the passage below.\n\n"
                 "Passage:\n%s\n\nQuestion: %s\n\nProvide a short, direct answer."
                 % (texts[it["image"]], it["question"]))
            return call(client, a.model, SYSTEM, [{"type": "text", "text": q}], a.max_tokens)
    else:
        font = None
        if a.mode == "pure_img":
            if not a.font_path or not os.path.exists(a.font_path):
                raise SystemExit("FATAL: pure_img needs --font_path (no bitmap fallback)")
            font = ImageFont.truetype(a.font_path, a.font_size)

        def work(it):
            im = img_of(it["image"])
            if a.mode == "instr_img":
                parts = [{"type": "text", "text":
                          "Question: %s\n\nAnswer using only the passage in the image."
                          % it["question"]},
                         {"type": "image_url", "image_url": {
                             "url": "data:image/png;base64," + b64(im)}}]
                return call(client, a.model, SYSTEM, parts, a.max_tokens)
            if a.mode == "ocr1p":
                parts = [{"type": "text", "text":
                          "First extract all text from this image, then answer the "
                          "question from the extracted content.\n\nQuestion: %s"
                          % it["question"]},
                         {"type": "image_url", "image_url": {
                             "url": "data:image/png;base64," + b64(im)}}]
                return call(client, a.model, OCR1P_SYSTEM, parts, a.max_tokens)
            head = banner("Read the passage below and answer the question using only "
                          "what it says. Give a short, direct answer.  Question: %s"
                          % it["question"], im.width, font)
            parts = [{"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + b64(stack(head, im))}}]
            return call(client, a.model, SYSTEM, parts, a.max_tokens)

    preds = [None] * len(items)
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        fut = {ex.submit(work, it): i for i, it in enumerate(items)}
        for f in cf.as_completed(fut):
            preds[fut[f]] = f.result()

    # Refuse to write a cell that is mostly empty. An empty answer scores 0 and
    # is indistinguishable from a wrong answer once written to disk, so this has
    # to be caught here rather than noticed later in the table.
    n_empty = sum(1 for p in preds if not (p or "").strip())
    if n_empty > 0.05 * len(preds):
        raise FatalError(
            "%d/%d answers empty (%.0f%%) for cell %s -- refusing to write. "
            "Raise --max_tokens; GPT-5 reasoning tokens count against the budget."
            % (n_empty, len(preds), 100.0 * n_empty / len(preds), a.tag))
    if n_empty:
        print("note: %d/%d answers empty after escalation" % (n_empty, len(preds)))

    results = []
    for it, pred in zip(items, preds):
        pred = pred or ""
        results.append({"question_id": it["qid"], "title": it["title"],
                        "question": it["question"], "gold_answers": it["golds"],
                        "predicted_answer": pred,
                        "f1_score": max(f1(pred, g) for g in it["golds"]),
                        "exact_match": int(any(norm(pred) == norm(g) for g in it["golds"]))})
    avg = sum(r["f1_score"] for r in results) / len(results)
    out = {"final_stats": {"cell": a.tag, "mode": a.mode, "model": a.model,
                           "images_dir": a.images_dir,
                           "total_questions_evaluated": len(results),
                           "overall_avg_f1": avg},
           "results": results}
    p = os.path.join(a.output_dir, "%s_detailed_results.json" % a.tag)
    json.dump(out, open(p, "w"), ensure_ascii=False, indent=1)
    print("WROTE %s (%d q, raw F1 %.4f)" % (p, len(results), avg))


if __name__ == "__main__":
    try:
        main()
    except FatalError as e:
        print("ABORT: %s" % e, file=sys.stderr)
        sys.exit(3)
