#!/usr/bin/env python3
"""GPT-5 judge for squad_modes_*.py output: scores each answer 1.0 / 0.5 / 0.0.

Reads OPENAI_API_KEY. Aborts on billing or auth failures instead of recording zeros,
which would look like a model failure.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import sys
import time


class FatalJudgeError(RuntimeError):
    """Quota/auth failure -- never degrade into a zero score."""


PROMPT = """You are grading a reading-comprehension answer.

Question: {q}
Reference answer(s): {gold}
Model answer: {pred}

Score the model answer against the reference:
1.0 = fully correct
0.5 = partially correct
0.0 = incorrect

Reply with only the number."""


def judge_one(client, model, r):
    gold = " | ".join(r["gold_answers"])
    for attempt in range(6):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": PROMPT.format(
                    q=r["question"], gold=gold, pred=r["predicted_answer"])}],
            )
            txt = (resp.choices[0].message.content or "").strip()
            m = re.search(r"(1\.0|0\.5|0\.0|1|0)", txt)
            return float(m.group(1)) if m else 0.0
        except Exception as e:
            s = str(e).lower()
            if any(k in s for k in ("insufficient_quota", "invalid_api_key",
                                    "billing", "401")):
                raise FatalJudgeError("fatal judge error: %s" % e)
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--model", default="gpt-5")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    from openai import OpenAI
    client = OpenAI()

    for path in sorted(glob.glob(os.path.join(a.dir, "*_detailed_results.json"))):
        out = path[:-5] + ".acc.json"
        if os.path.exists(out):
            print("skip (judged): %s" % os.path.basename(out))
            continue
        d = json.load(open(path))
        rs = d["results"]
        print("judging %-40s %d answers ..." % (os.path.basename(path), len(rs)),
              flush=True)
        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(judge_one, client, a.model, r): i
                    for i, r in enumerate(rs)}
            for f in cf.as_completed(futs):
                rs[futs[f]]["gpt5_score"] = f.result()   # FatalJudgeError propagates
        acc = sum(r["gpt5_score"] for r in rs) / len(rs)
        d["final_stats"]["judged_accuracy"] = acc
        json.dump(d, open(out, "w"), ensure_ascii=False, indent=1)
        print("  -> judged accuracy %.4f   %s" % (acc, os.path.basename(out)))


if __name__ == "__main__":
    try:
        main()
    except FatalJudgeError as e:
        print("ABORT: %s" % e, file=sys.stderr)
        sys.exit(3)
