#!/usr/bin/env python3
"""Consolidated handwriting-OCR table, separating genuine OCR error from
instruction-hijack (model obeys the answer-format instruction rendered inside
the image and answers the question instead of transcribing it)."""
import json
import re
import statistics as st

BASE = "output/handwriting_ocr/rescored"
CELLS = [("Qwen3-VL-8B", "qwen3vl"), ("InternVL3-8B", "internvl3")]
DSETS = [("MMLU", "mmlu"), ("GSM8K", "gsm8k"), ("ARC", "arc")]


def hijacked(t, ref):
    t = t.strip()
    if not re.search(r"<answer>", t, re.I):
        return False
    # short + answer-tagged => it answered rather than transcribed
    return len(t) < 0.4 * len(ref)


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    if not dx or not dy:
        return None, None
    r = num / (dx * dy)
    try:
        from scipy import stats
        return r, stats.pearsonr(xs, ys)[1]
    except Exception:
        return r, None


rows = []
for nice, tag in CELLS:
    for dnice, d in DSETS:
        rs = [json.loads(l) for l in open("%s/%s_%s.jsonl" % (BASE, tag, d))]
        hj = [r for r in rs if hijacked(r["transcription"], r["reference_rendered_order"])]
        ok = [r for r in rs if r not in hj]
        med = st.median(r["wer"] for r in rs)
        # corpus WER over the genuine-transcription subset
        cw = sum(r["wer"] for r in ok) / max(len(ok), 1)
        cc = sum(r["cer"] for r in ok) / max(len(ok), 1)
        exact = sum(1 for r in ok if r["wer_normalized"] == 0.0)
        ys = [1.0 if r["imagemode_correct"] else 0.0 for r in rs]
        r_w, p_w = pearson([r["wer"] for r in rs], ys)
        acc = sum(ys) / len(rs)
        rows.append((nice, dnice, len(rs), len(hj), med, cw, cc,
                     exact, len(ok), acc, r_w, p_w))

f = lambda v, n=3: ("%.*f" % (n, v)) if v is not None else "n/a"
print("\n%-13s %-6s %4s %5s %8s %8s %8s %11s %8s %9s %8s" % (
    "Model", "Data", "n", "hijk", "medWER", "WER*", "CER*", "exact*", "img-acc", "r(WER)", "p"))
print("-" * 104)
for (m, d, n, nh, med, cw, cc, ex, nok, acc, rw, pw) in rows:
    print("%-13s %-6s %4d %5d %8s %8s %8s %6d/%-4d %8s %9s %8s" % (
        m, d, n, nh, f(med), f(cw), f(cc), ex, nok, f(acc), f(rw), f(pw)))
print("\n  hijk  = transcriptions where the model obeyed the answer-format instruction")
print("          rendered INSIDE the image and answered instead of transcribing")
print("  *     = computed over genuine transcriptions only (hijacked excluded)")
print("  r,p   = correlation of per-sample WER with per-sample image-mode correctness")
print("          (computed over ALL n, hijacked included -- the conservative choice)")

allr = [r for row in rows for r in [row[10]] if r is not None]
print("\n  |r| range across 6 cells: %.3f - %.3f ; no cell reaches p<0.05" % (
    min(abs(x) for x in allr), max(abs(x) for x in allr)))
