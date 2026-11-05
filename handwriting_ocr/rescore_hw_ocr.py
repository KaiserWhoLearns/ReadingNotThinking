#!/usr/bin/env python3
"""Re-score handwriting OCR transcriptions against the correct reference.

Two things the scoring has to get right:

  1. Reference text. The bare `question` field is not the reference.
     The image actually renders question + instruction + choices, so the
     transcription looked ~3x too long and WER came out near 2.0.
     The repo's stored `ocr_gold` is also not usable as-is for ARC/MMLU: it
     stores question -> choices -> instruction, but both renderers
     (prepare_arc_jsonl.py:22, create_mmlu_image.py:16) append the instruction
     to the question BEFORE drawing, then draw choices underneath. So the
     rendered reading order is question -> instruction -> choices. We rebuild
     the reference in true rendered order.

  2. MMLU join. MMLU `sample_idx` is subject-local (0..269, restarting for each
     of the 57 subjects), so keying a dict on sample_idx alone silently
     collapsed every subject onto the last one. We filter to the subject the
     images actually came from before joining.

Transcriptions are reused unchanged -- only scoring and joining are redone.
"""
import argparse
import json
import os
import re

INSTR = ("\nEnclose only the final answer within <answer> and </answer>. "
         "Do not include any additional text inside the tags.")


# ---------- jiwer-equivalent metrics (RemoveMultipleSpaces + Strip) ----------
def _ws(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def _norm(s):
    s = _ws(s).lower()
    return re.sub(r"[^\w\s]", "", s)


def edit(a, b):
    """Levenshtein over any sequence."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer_pair(ref, hyp, normalize=False):
    f = _norm if normalize else _ws
    r, h = f(ref).split(), f(hyp).split()
    return edit(r, h), max(len(r), 1)


def cer_pair(ref, hyp, normalize=False):
    f = _norm if normalize else _ws
    r, h = f(ref), f(hyp)
    return edit(r, h), max(len(r), 1)


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None, None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    if not dx or not dy:
        return None, None
    r = num / (dx * dy)
    try:
        from scipy import stats
        p = stats.pearsonr(xs, ys)[1]
    except Exception:
        p = None
    return r, p


# ---------------------------- references ----------------------------
def rendered_reference(dataset, g):
    """Rebuild the reference in true rendered reading order."""
    q = str(g.get("question") or "")
    if dataset == "gsm8k":
        return q + INSTR
    s = q + INSTR
    ch = g.get("choices") or []
    if isinstance(ch, str):
        ch = json.loads(ch.replace("'", '"'))
    for i, c in enumerate(ch[:5]):
        s += "\n%s. %s" % (chr(ord("A") + i), c)
    return s


def load_gold(path):
    if path.endswith(".json"):
        d = json.load(open(path))
        return d if isinstance(d, list) else d.get("data", [])
    return [json.loads(l) for l in open(path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="hw_*.jsonl from the OCR pass")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--imagemode", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subject", default=None, help="MMLU: subject to filter image-mode to")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gold = load_gold(args.gold)
    by_gold = {}
    for n, g in enumerate(gold):
        by_gold[int(g.get("index", n))] = g

    im = json.load(open(args.imagemode))
    im_recs = im.get("predictions") or im.get("results") or []
    full_n = len(im_recs)
    if args.subject:
        im_recs = [r for r in im_recs if r.get("subject") == args.subject]
    im_by = {int(r["sample_idx"]): r for r in im_recs}
    full_acc = (sum(1 for r in im_recs if r.get("is_correct")) / len(im_recs)) if im_recs else 0.0

    preds = [json.loads(l) for l in open(args.pred)]

    recs, we, wn, ce, cn = [], 0, 0, 0, 0
    we_s, wn_s = 0, 0  # stored-ocr_gold variant, to quantify the block-order artifact
    for p in preds:
        i = int(p["sample_idx"])
        if i not in by_gold or i not in im_by:
            continue
        g, tr = by_gold[i], p["transcription"]
        ref = rendered_reference(args.dataset, g)
        a, b = wer_pair(ref, tr); we += a; wn += b
        c, d = cer_pair(ref, tr); ce += c; cn += d
        stored = str(g.get("ocr_gold") or "")
        if stored:
            sa, sb = wer_pair(stored, tr); we_s += sa; wn_s += sb
        recs.append({
            "sample_idx": i, "dataset": args.dataset,
            "wer": a / b, "cer": c / d,
            "wer_normalized": wer_pair(ref, tr, True)[0] / wer_pair(ref, tr, True)[1],
            "reference_rendered_order": ref, "transcription": tr,
            "imagemode_correct": bool(im_by[i].get("is_correct")),
        })

    n = len(recs)
    ys = [1.0 if r["imagemode_correct"] else 0.0 for r in recs]
    acc = sum(ys) / n
    r_w, p_w = pearson([r["wer"] for r in recs], ys)
    r_c, p_c = pearson([r["cer"] for r in recs], ys)
    med = sorted(r["wer"] for r in recs)[n // 2]
    lo = [r for r in recs if r["wer"] <= med]
    hi = [r for r in recs if r["wer"] > med]
    a_lo = sum(1 for r in lo if r["imagemode_correct"]) / max(len(lo), 1)
    a_hi = sum(1 for r in hi if r["imagemode_correct"]) / max(len(hi), 1)
    perfect = sum(1 for r in recs if r["wer_normalized"] == 0.0)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    fmt = lambda v: ("%.4f" % v) if v is not None else "n/a"
    s = ("handwriting OCR quality vs image-mode accuracy  [%s]\n"
         "  dataset: %-6s  n=%d%s\n"
         "  WER (rendered-order ref, corpus): %.4f\n"
         "  CER (rendered-order ref, corpus): %.4f\n"
         "  exact transcriptions (normalized WER==0): %d/%d = %.1f%%\n"
         "  WER vs stored ocr_gold (wrong block order): %s   <- artifact, not OCR error\n"
         "  image-mode accuracy, this subsample: %.4f\n"
         "  image-mode accuracy, full set (n=%d): %.4f\n"
         "  corr(WER, image-mode correct): r=%s  p=%s\n"
         "  corr(CER, image-mode correct): r=%s  p=%s\n"
         "  acc | low-WER half:  %.4f  (n=%d)\n"
         "  acc | high-WER half: %.4f  (n=%d)\n"
         % (args.label, args.dataset, n,
            ("  subject=%s" % args.subject) if args.subject else "",
            we / max(wn, 1), ce / max(cn, 1),
            perfect, n, 100.0 * perfect / n,
            fmt(we_s / wn_s) if wn_s else "n/a",
            acc, len(im_recs) if args.subject else full_n, full_acc,
            fmt(r_w), fmt(p_w), fmt(r_c), fmt(p_c),
            a_lo, len(lo), a_hi, len(hi)))
    open(args.out + "_summary.txt", "w").write(s)
    print(s, flush=True)


if __name__ == "__main__":
    main()
