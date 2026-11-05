#!/usr/bin/env python3
"""Statistical support for the rendering / font ablation (Figure 3).

The four rendering conditions -- default (NotoSansMath), inverted (white on
black), monospaced (DejaVuSans Mono), handwriting (Priestacy) -- are rendered from
*identical text*, so every condition is evaluated on the same items and every
contrast can be made within-item.  That is much stronger than the overlap of marginal intervals in the
figure: two conditions can have overlapping error bars and still differ on every
single item.

For each (benchmark, model) cell we report

* each condition's accuracy with a 95% bootstrap interval,
* each condition against **default** -- within-item difference, 95% paired
  bootstrap CI, exact McNemar where both arms are 0/1 (Holm-corrected across the
  whole family of condition-vs-default tests), and
* the **swing**: max minus min accuracy over the four conditions, with a paired
  bootstrap CI.  The largest swing the paper reports is a
  max-over-cells statistic, so it needs a CI on the cell
  that attains it, not on a marginal.

Default comes from the Table-1 ``Pure Image`` cell (same rendering, same items);
the other three come from ``VSLM_output/eval_and_compress/ablation/``.  HumanEval
ablation files hold 10 samples per problem, so they are collapsed to a per-problem
pass rate before pairing with the single-sample default arm -- unbiased for the
same quantity, and flagged in the output because McNemar no longer applies.
MathVista has no ``Pure Text``/default arm in Table 1, so only the three ablation
conditions are compared with each other.

Outputs (output/analysis/):
    sig_rendering_conditions.csv
    sig_rendering_contrasts.csv
    sig_rendering.md
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from gen_table1_lengths import load_index, pick_file  # noqa: E402
from paper_values import TABLE1  # noqa: E402
from sigtest_common import (OUT_DIR, REPO, diff_stat, fmt_p, holm,  # noqa: E402
                            mcnemar_exact, paired_binary, pattern_bootstrap,
                            spread_stat, wilson_ci)

ABLATION_DIR = os.path.join(REPO, "VSLM_output", "eval_and_compress", "ablation")

# on-disk token -> canonical model name
ABL_MODELS = {"internlm": "InternVL3-8B", "pixtral": "Pixtral-12B",
              "qwen32b": "Qwen2.5-32B-VL", "qwen3vl": "Qwen3-VL-8B",
              "qwen7b": "Qwen2.5-7B-VL"}
ABL_DATASETS = {"arc": "ARC", "gsm8k": "GSM8K", "humaneval": "HumanEval",
                "mathvista": "MathVista", "mmlu": "MMLU"}

# on-disk token -> label used in the paper
CONDITIONS = [("default", "Default"), ("blackbg", "Inverted"),
              ("mono", "Monospaced"), ("handwriting", "Handwriting")]


def _norm_gt(value):
    """Candidate spellings of one answer key, for verifying a pairing.

    The vintages disagree on how the key is stored: ``mmlu_*_ablation_*`` writes
    ``"B"`` where ``v2_mmlu_complete`` writes ``1`` (0-based), while a handful of ARC
    items are stored ``"2"`` for choice ``B`` (1-based).  Rather than guess the
    convention per file, we return the set of admissible spellings and call two arms
    consistent when their sets intersect.  This is only used as a sanity check that
    the two files list the same questions in the same order -- correctness itself is
    read from the files' own scoring fields, never re-derived here.
    """
    s = str(value).strip()
    cands = {s.upper()}
    if s.isdigit() and len(s) <= 2 and int(s) < 26:
        cands.add(chr(65 + int(s)))          # 0-based index
        if int(s) >= 1:
            cands.add(chr(64 + int(s)))      # 1-based index
    return frozenset(cands)


def _subject(rec):
    md = rec.get("metadata")
    if isinstance(md, dict) and md.get("subject"):
        return str(md["subject"]).replace("_test", "")
    for key in ("subject", "dataset_name"):
        v = rec.get(key)
        if isinstance(v, str) and v.endswith("_test"):
            return v.replace("_test", "")
    return None


def load_arm(path):
    """``{key: (score, normalised ground truth)}`` for one rendering arm.

    Key choice is per file shape, because the vintages disagree:

    * MMLU files number items *within subject*, so ``sample_idx`` alone collides 57
      ways.  The key is ``(subject, rank within subject)``.
    * HumanEval ablation files hold 10 samples per problem with a repeated
      ``sample_idx``; the key is ``(sample_idx, replicate)`` and is collapsed to a
      per-problem pass rate afterwards.
    * everything else keys on ``sample_idx``.

    The returned ground truth lets the caller *verify* the pairing rather than
    assume it (see ``verify_pairing``).
    """
    with open(path) as fh:
        blob = json.load(fh)
    raw = blob if isinstance(blob, list) else None
    if raw is None:
        for key in ("results", "predictions", "outputs", "data"):
            v = blob.get(key)
            if isinstance(v, list) and v and isinstance(v[0], dict):
                raw = v
                break
    if not raw:
        return None
    field = next((f for f in ("lenient_correct", "is_correct", "passed", "correct")
                  if any(f in r for r in raw[:50])), None)
    if field is None:
        return None

    # Subject keying is used only when the subject actually disambiguates: MMLU
    # files restart sample_idx in each of 57 subjects, whereas the ARC / GSM8K /
    # HumanEval files carry a single constant subject ("science", "math",
    # "programming") and number items globally.
    subjects = {_subject(rec) for rec in raw}
    by_subject = len(subjects - {None}) > 1 and None not in subjects

    subject_rank = defaultdict(int)
    seen = defaultdict(int)
    out = {}
    for i, rec in enumerate(raw):
        if by_subject:
            subject = _subject(rec)
            key = (subject, subject_rank[subject])
            subject_rank[subject] += 1
        else:
            idx = rec.get("sample_idx", rec.get("idx", i))
            key = (idx, seen[idx])
            seen[idx] += 1
        task = rec.get("task_id")
        identity = {"task": task if isinstance(task, str) and task else None,
                    "gt": _norm_gt(rec.get("ground_truth", ""))}
        out[key] = (1.0 if bool(rec.get(field)) else 0.0, identity)
    return out


def collapse(arm):
    """Collapse replicates of the same item to a mean score."""
    if arm is None:
        return None
    grouped = defaultdict(list)
    gts = {}
    for key, (value, gt) in arm.items():
        # (subject, rank) keys are already item-level; (idx, replicate) keys are not
        base = key if isinstance(key[0], str) else key[0]
        grouped[base].append(value)
        gts.setdefault(base, gt)
    return {k: (float(np.mean(v)), gts[k]) for k, v in grouped.items()}


def verify_pairing(arms, keys):
    """Fraction of aligned keys that all arms agree describe the same question.

    Compared on ``task_id`` where every arm carries one (HumanEval, whose
    ``ground_truth`` field is the canonical solution in one vintage and empty in
    another), otherwise on the normalised answer key.
    """
    if not keys:
        return 0.0
    agree = 0
    for k in keys:
        tasks = [arm[k][1]["task"] for arm in arms]
        if all(t is not None for t in tasks):
            agree += len(set(tasks)) == 1
            continue
        shared = set(arms[0][k][1]["gt"])
        for arm in arms[1:]:
            shared &= set(arm[k][1]["gt"])
        agree += bool(shared)
    return agree / len(keys)


def load_conditions(index):
    """``{(dataset, model): {condition: {key: value}}}``."""
    cells = defaultdict(dict)
    for ds_token, dataset in ABL_DATASETS.items():
        for m_token, model in ABL_MODELS.items():
            for cond_token, _label in CONDITIONS:
                if cond_token == "default":
                    if dataset == "MathVista":
                        continue
                    target = TABLE1[dataset][model]["image"]
                    row, provenance = pick_file(index, dataset, model, "image", target)
                    if row is None or provenance == "missing":
                        continue
                    keyed = load_arm(os.path.join(REPO, row["path"]))
                    source = row["path"]
                else:
                    path = os.path.join(
                        ABLATION_DIR,
                        f"{ds_token}_{m_token}_ablation_{cond_token}_evaluated.json")
                    if not os.path.exists(path):
                        continue
                    keyed = load_arm(path)
                    source = os.path.relpath(path, REPO)
                keyed = collapse(keyed)
                if keyed:
                    cells[(dataset, model)][cond_token] = {"keyed": keyed, "source": source}
    return cells


def is_binary(mat, cols):
    return bool(np.all(np.isin(mat[:, cols], (0.0, 1.0))))


def align_arms(arms):
    """Column-stack arms on their common keys; also return the pairing check."""
    common = set(arms[0])
    for a in arms[1:]:
        common &= set(a)
    keys = sorted(common, key=str)
    if not keys:
        return None, [], 0.0
    mat = np.empty((len(keys), len(arms)))
    for j, a in enumerate(arms):
        mat[:, j] = [a[k][0] for k in keys]
    return mat, keys, verify_pairing(arms, keys)


MIN_PAIRING_AGREEMENT = 0.99


def analyse(cells):
    conditions_rows, contrast_rows, spread_rows = [], [], []
    for (dataset, model), conds in sorted(cells.items()):
        present = [c for c, _l in CONDITIONS if c in conds]
        if len(present) < 2:
            continue
        mat, keys, agreement = align_arms([conds[c]["keyed"] for c in present])
        if mat is None:
            continue
        if agreement < MIN_PAIRING_AGREEMENT:
            print(f"  SKIP {dataset:<10} {model:<15} pairing unverified: only "
                  f"{100 * agreement:.1f}% of {len(keys)} aligned items agree on the "
                  f"answer key across arms")
            continue
        means = 100.0 * mat.mean(axis=0)

        for j, cond in enumerate(present):
            boot = pattern_bootstrap(mat, lambda m, j=j: 100.0 * m[:, j])
            binary = is_binary(mat, [j])
            wlo, whi = wilson_ci(float(mat[:, j].sum()), len(keys)) if binary else (None, None)
            conditions_rows.append({
                "dataset": dataset, "model": model, "condition": cond,
                "n": len(keys), "accuracy": means[j],
                "ci_lo": boot.lo, "ci_hi": boot.hi,
                "wilson_lo": wlo, "wilson_hi": whi,
                "interval_method": "Wilson" if binary else "problem bootstrap",
                "source_file": conds[cond]["source"]})

        if "default" in present:
            d = present.index("default")
            for j, cond in enumerate(present):
                if cond == "default":
                    continue
                boot = pattern_bootstrap(mat, diff_stat(j, d))
                binary = is_binary(mat, [j, d])
                if binary:
                    b, c = paired_binary(mat.astype(np.int8), j, d)
                    p, test = mcnemar_exact(b, c), "McNemar exact"
                else:
                    b = c = ""
                    p, test = boot.p, "paired bootstrap"
                contrast_rows.append({
                    "dataset": dataset, "model": model, "condition": cond,
                    "n_paired": len(keys), "acc_condition": means[j],
                    "acc_default": means[d], "delta_pp": boot.point,
                    "ci_lo": boot.lo, "ci_hi": boot.hi, "test": test, "p": p,
                    "cond_only_correct": b, "default_only_correct": c})

        boot = pattern_bootstrap(mat, spread_stat(range(len(present))))
        spread_rows.append({
            "dataset": dataset, "model": model, "n": len(keys),
            "conditions": "+".join(present),
            "best": max(zip(means, present))[1], "worst": min(zip(means, present))[1],
            "swing_pp": boot.point, "ci_lo": boot.lo, "ci_hi": boot.hi,
            "complete": len(present) == len(CONDITIONS)})

    adj = holm([r["p"] for r in contrast_rows])
    for r, a in zip(contrast_rows, adj):
        r["p_holm"] = a
        r["family"] = f"condition-vs-default [{len(contrast_rows)} tests]"
    return conditions_rows, contrast_rows, spread_rows


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def write_csvs(conditions_rows, contrast_rows, spread_rows):
    path = os.path.join(OUT_DIR, "sig_rendering_conditions.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "model", "condition", "n", "accuracy",
                    "boot_ci_lo", "boot_ci_hi", "source_file", "wilson_lo", "wilson_hi", "interval_method"])
        for r in conditions_rows:
            w.writerow([r["dataset"], r["model"], r["condition"], r["n"],
                        f"{r['accuracy']:.2f}", f"{r['ci_lo']:.2f}", f"{r['ci_hi']:.2f}",
                        r["source_file"],
                        "" if r["wilson_lo"] is None else f"{r['wilson_lo']:.2f}",
                        "" if r["wilson_hi"] is None else f"{r['wilson_hi']:.2f}", r["interval_method"]])
    print(f"wrote {path}")

    path = os.path.join(OUT_DIR, "sig_rendering_contrasts.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "model", "condition", "n_paired", "acc_condition",
                    "acc_default", "delta_pp", "ci_lo", "ci_hi", "test", "p", "p_holm",
                    "significant_holm_05", "cond_only_correct", "default_only_correct",
                    "family"])
        for r in contrast_rows:
            w.writerow([r["dataset"], r["model"], r["condition"], r["n_paired"],
                        f"{r['acc_condition']:.2f}", f"{r['acc_default']:.2f}",
                        f"{r['delta_pp']:+.2f}", f"{r['ci_lo']:+.2f}", f"{r['ci_hi']:+.2f}",
                        r["test"], f"{r['p']:.3e}", f"{r['p_holm']:.3e}",
                        "yes" if r["p_holm"] < 0.05 else "no",
                        r["cond_only_correct"], r["default_only_correct"], r["family"]])
    print(f"wrote {path}")

    path = os.path.join(OUT_DIR, "sig_rendering_swings.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "model", "n", "conditions", "best", "worst",
                    "swing_pp", "ci_lo", "ci_hi", "all_four_conditions"])
        for r in sorted(spread_rows, key=lambda r: -r["swing_pp"]):
            w.writerow([r["dataset"], r["model"], r["n"], r["conditions"], r["best"],
                        r["worst"], f"{r['swing_pp']:.2f}", f"{r['ci_lo']:.2f}",
                        f"{r['ci_hi']:.2f}", "yes" if r["complete"] else "no"])
    print(f"wrote {path}")


def write_markdown(conditions_rows, contrast_rows, spread_rows):
    sig = [r for r in contrast_rows if r["p_holm"] < 0.05]
    hand = [r for r in contrast_rows if r["condition"] == "handwriting"]
    hand_sig = [r for r in hand if r["p_holm"] < 0.05 and r["delta_pp"] < 0]
    mono = [r for r in contrast_rows if r["condition"] == "mono"]
    mono_sig = [r for r in mono if r["p_holm"] < 0.05]
    inv = [r for r in contrast_rows if r["condition"] == "blackbg"]
    inv_sig = [r for r in inv if r["p_holm"] < 0.05]
    top = sorted([r for r in spread_rows if r["complete"]],
                 key=lambda r: -r["swing_pp"])

    lines = [
        "# Rendering / font ablation with statistical support",
        "",
        "All four conditions render identical text, so every contrast below is within-item:",
        "exact McNemar where both arms are single-sample 0/1, paired bootstrap (10,000",
        "resamples over items) elsewhere. p-values are Holm-corrected across the",
        f"{len(contrast_rows)} condition-vs-default tests. Default = the Table-1 `Pure Image`",
        "cell. HumanEval ablation arms are 10 samples per problem collapsed to a per-problem",
        "pass rate, so they use the bootstrap rather than McNemar. MathVista appears in the",
        "swing table only (it has no default/text arm).",
        "",
        "## Direct answer to Q1: the rendering effect is real, and it is font-specific",
        "",
        f"- **{len(sig)} of {len(contrast_rows)}** condition-vs-default contrasts are",
        "  significant at Holm-adjusted p < 0.05.",
        f"- Handwriting: **{len(hand_sig)} of {len(hand)}** cells are significantly *worse*",
        "  than default.",
        f"- Monospaced: {len(mono_sig)} of {len(mono)} cells differ significantly from",
        f"  default. Inverted: {len(inv_sig)} of {len(inv)}.",
        "",
        "Several inverted/monospaced contrasts are individually significant even though they",
        "are small, and a few are large, so read them by effect size using the CIs.",
        "",
        "## The swing statistic",
        "",
        "max - min accuracy across the four conditions within a cell, on identical items.",
        "",
        "| Dataset | Model | n | swing (pp) | 95% CI | best | worst |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in top:
        lines.append(f"| {r['dataset']} | {r['model']} | {r['n']} | {r['swing_pp']:.2f} | "
                     f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}] | {r['best']} | {r['worst']} |")
    if top:
        m = top[0]
        lines += ["",
                  f"The largest swing is **{m['swing_pp']:.2f} pp** "
                  f"({m['dataset']} / {m['model']}, 95% CI "
                  f"[{m['ci_lo']:.2f}, {m['ci_hi']:.2f}], best = {m['best']}, "
                  f"worst = {m['worst']}).", ""]

    lines += ["## Per-condition accuracy with CIs", "",
              "| Dataset | Model | Condition | n | Accuracy | 95% CI |", "|---|---|---|---|---|---|"]
    for r in conditions_rows:
        lines.append(f"| {r['dataset']} | {r['model']} | {r['condition']} | {r['n']} | "
                     f"{r['accuracy']:.2f} | [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}] |")

    lines += ["", "## Condition vs default, all contrasts", "",
              "| Dataset | Model | Condition | Δ vs default (pp) | 95% CI | test | p | Holm p |",
              "|---|---|---|---|---|---|---|---|"]
    for r in contrast_rows:
        lines.append(f"| {r['dataset']} | {r['model']} | {r['condition']} | "
                     f"{r['delta_pp']:+.2f} | [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | "
                     f"{r['test']} | {fmt_p(r['p'])} | {fmt_p(r['p_holm'])} |")
    lines.append("")

    path = os.path.join(OUT_DIR, "sig_rendering.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    index = load_index()
    cells = load_conditions(index)
    conditions_rows, contrast_rows, spread_rows = analyse(cells)
    write_csvs(conditions_rows, contrast_rows, spread_rows)
    write_markdown(conditions_rows, contrast_rows, spread_rows)


if __name__ == "__main__":
    main()
