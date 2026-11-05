#!/usr/bin/env python3
"""Significance tests for Table 3 (self-distillation), including the narrow gaps.

For every Table-3 row we test four things, all on the same items, so every
contrast is within-item:

1. **Residual gap after distillation** -- ``distilled text - distilled image``.
   After self-distillation, ARC
   sits at 91.47 vs 91.89, and the test asks whether that is a real
   residual gap, a real reversal, or noise.
2. **Baseline gap** -- ``base text - base image``, the gap being closed.
3. **Gap closure** -- ``baseline gap - residual gap``, i.e. the difference of two
   paired differences.  This is the quantity Table 3's $|\\Delta|$ column reports
   and the one the paper's headline claim rests on, so it gets its own CI: a
   4-column paired bootstrap over items (the same items appear in all four arms).
4. **Side effects** -- ``distilled - base`` in image mode (the intended gain) and
   in text mode (the forgetting check that §6 makes a claim about).

McNemar's exact test is used for the three single 2x2 contrasts; the gap closure
is not a 2x2 table, so it gets a bootstrap CI and the bootstrap p-value.  Holm
correction is applied within each of the four families separately (one test per
row, so 16 tests per family, fewer where a file is missing).

Cell -> file resolution is inherited from ``gen_table3_lengths`` so these tests
describe exactly the numbers printed in (or corrected for) Table 3; MMMU-Pro uses
the corrected post-rescoring scores.

Outputs (output/analysis/):
    sig_table3_contrasts.csv
    sig_table3_gap_ci.tex
    sig_table3.md
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from gen_table1_lengths import load_index  # noqa: E402
from gen_table3_lengths import ROWS, base_cell, index_distilled, pick_distilled  # noqa: E402
from paper_values import TABLE3  # noqa: E402
from sigtest_common import (OUT_DIR, REPO, align, diff_stat, fmt_p,  # noqa: E402
                            gap_of_gaps_stat, holm, load_keyed, mcnemar_exact,
                            paired_binary, pattern_bootstrap)

ARMS = (("base", "text"), ("base", "image"), ("dist", "text"), ("dist", "image"))


def collect_arms():
    """``{(model, train, eval, arm, mode): {'keyed': ..., 'accuracy': ...}}``."""
    index = load_index()
    entries = index_distilled()
    out = {}
    for model, train, ev in ROWS:
        targets = TABLE3[(model, train, ev)]
        for arm, mode in ARMS:
            target = targets[f"{arm}_{mode}"]
            if arm == "base":
                path, provenance = base_cell(index, model, ev, mode, target)
            else:
                hit, provenance, _alts = pick_distilled(entries, model, train, ev, mode, target)
                path = hit["path"] if hit else None
            entry = {"provenance": provenance, "paper_accuracy": target, "keyed": None}
            if path is not None:
                keyed, field = load_keyed(path)
                if keyed:
                    entry.update({"keyed": keyed, "scoring_field": field,
                                  "accuracy": 100.0 * sum(keyed.values()) / len(keyed),
                                  "path": os.path.relpath(path, REPO)})
                else:
                    entry["provenance"] = "missing"
            else:
                entry["provenance"] = "missing"
            out[(model, train, ev, arm, mode)] = entry
    return out


def paired_contrast(arms, model, train, ev, a, b, label):
    """One within-item accuracy contrast (arm ``a`` minus arm ``b``)."""
    ka, kb = arms[(model, train, ev) + a]["keyed"], arms[(model, train, ev) + b]["keyed"]
    if ka is None or kb is None:
        return None
    mat, keys = align(ka, kb)
    if mat is None:
        return None
    boot = pattern_bootstrap(mat, diff_stat(0, 1))
    bb, cc = paired_binary(mat, 0, 1)
    return {"model": model, "train_set": train, "eval_set": ev, "contrast": label,
            "n_paired": len(keys),
            "acc_a": 100.0 * float(np.mean(mat[:, 0])),
            "acc_b": 100.0 * float(np.mean(mat[:, 1])),
            "delta_pp": boot.point, "ci_lo": boot.lo, "ci_hi": boot.hi,
            "boot_p": boot.p, "a_only_correct": bb, "b_only_correct": cc,
            "p": mcnemar_exact(bb, cc), "test": "McNemar exact"}


def gap_closure(arms, model, train, ev):
    """(base text - base image) - (distilled text - distilled image), with CI."""
    keyed = [arms[(model, train, ev) + arm]["keyed"] for arm in ARMS]
    if any(k is None for k in keyed):
        return None
    mat, keys = align(*keyed)
    if mat is None:
        return None
    boot = pattern_bootstrap(mat, gap_of_gaps_stat(0, 1, 2, 3))
    means = mat.mean(axis=0) * 100.0
    return {"model": model, "train_set": train, "eval_set": ev,
            "contrast": "gap closure: (base T-I) - (dist T-I)",
            "n_paired": len(keys),
            "acc_a": means[0] - means[1], "acc_b": means[2] - means[3],
            "delta_pp": boot.point, "ci_lo": boot.lo, "ci_hi": boot.hi,
            "boot_p": boot.p, "a_only_correct": "", "b_only_correct": "",
            "p": boot.p, "test": "paired bootstrap"}


CONTRASTS = [
    ("residual gap: dist T - dist I", ("dist", "text"), ("dist", "image")),
    ("baseline gap: base T - base I", ("base", "text"), ("base", "image")),
    ("image gain: dist I - base I", ("dist", "image"), ("base", "image")),
    ("text change: dist T - base T", ("dist", "text"), ("base", "text")),
]


def all_contrasts(arms):
    rows = []
    for model, train, ev in ROWS:
        for label, a, b in CONTRASTS:
            if ev == "MMMU-Pro" and "gap:" in label:
                continue
            r = paired_contrast(arms, model, train, ev, a, b, label)
            if r:
                rows.append(r)
        r = gap_closure(arms, model, train, ev) if ev != "MMMU-Pro" else None
        if r:
            rows.append(r)
    # Holm within each contrast family (one test per Table-3 row)
    for label in [c[0] for c in CONTRASTS] + ["gap closure: (base T-I) - (dist T-I)"]:
        for control in (False, True):
            fam = [r for r in rows if r["contrast"] == label and (r["eval_set"] == "MMMU-Pro") == control]
            planned_n = 4 if control else 12
            adj = holm([r["p"] for r in fam] + [1.0] * (planned_n - len(fam)))[:len(fam)]
            for r, a in zip(fam, adj):
                r["family"] = f"{label}; {'MMMU-Pro control' if control else 'matched-content tasks'} [{len(fam)} available / {planned_n} planned tests]"
                r["p_holm"] = a
    return rows


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def write_csv(rows):
    path = os.path.join(OUT_DIR, "sig_table3_contrasts.csv")
    fields = ["model", "train_set", "eval_set", "contrast", "n_paired", "acc_a", "acc_b",
              "delta_pp", "ci_lo", "ci_hi", "test", "p", "p_holm", "significant_holm_05",
              "a_only_correct", "b_only_correct", "boot_p", "family"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r[k] for k in ("model", "train_set", "eval_set", "contrast",
                                             "n_paired", "test", "family",
                                             "a_only_correct", "b_only_correct")},
                        "acc_a": f"{r['acc_a']:.2f}", "acc_b": f"{r['acc_b']:.2f}",
                        "delta_pp": f"{r['delta_pp']:.2f}",
                        "ci_lo": f"{r['ci_lo']:.2f}", "ci_hi": f"{r['ci_hi']:.2f}",
                        "p": f"{r['p']:.3e}", "p_holm": f"{r['p_holm']:.3e}",
                        "boot_p": f"{r['boot_p']:.5f}",
                        "significant_holm_05": "yes" if r["p_holm"] < 0.05 else "no"})
    print(f"wrote {path}")


CAP = (r"\textbf{Self-distillation with uncertainty.} For every row of "
       r"\cref{tab:self_distill}: the text--image gap before and after "
       r"self-distillation, the residual gap with a 95\% paired-bootstrap interval and "
       r"an exact McNemar test, and the gap closure (baseline gap $-$ residual gap) with "
       r"its own paired-bootstrap interval over the same items. All four arms of a row "
       r"are evaluated on identical items, so every contrast is within-item. "
       r"$p$-values are Holm-corrected within each contrast type's planned family of 12 tests. "
       r"\emph{n.s.} denotes a non-significant residual gap, not evidence of equality. "
       r"MMMU-Pro has no Pure-Text condition and is excluded from modality-gap calculations; "
       r"its within-configuration changes are reported separately as forgetting controls. "
       r"``--'' = no archived file reproduces the printed accuracy.")


def write_tex(rows):
    by = {(r["model"], r["train_set"], r["eval_set"], r["contrast"]): r for r in rows}
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
             (r"\textbf{Model} & \textbf{Train} & \textbf{Eval} & \textbf{Base gap} & "
              r"\textbf{Residual gap} & \textbf{95\% CI} & \textbf{McNemar $p$} & "
              r"\textbf{Gap closure [95\% CI]} \\"),
             r"\midrule"]
    for model, train, ev in ROWS:
        res = by.get((model, train, ev, "residual gap: dist T - dist I"))
        base = by.get((model, train, ev, "baseline gap: base T - base I"))
        clos = by.get((model, train, ev, "gap closure: (base T-I) - (dist T-I)"))
        if res is None and base is None:
            continue
        ev_label = ev + r"$^{\star}$" if ev == "MMMU-Pro" else ev
        base_s = f"{base['delta_pp']:+.2f}" if base else "--"
        if res:
            mark = "" if res["p_holm"] < 0.05 else r"\,\emph{n.s.}"
            res_s = f"{res['delta_pp']:+.2f}{mark}"
            ci_s = f"[{res['ci_lo']:+.2f}, {res['ci_hi']:+.2f}]"
            p_s = fmt_p(res["p_holm"]).replace("<", r"$<$")
        else:
            res_s = ci_s = p_s = "--"
        clos_s = (f"{clos['delta_pp']:+.2f} [{clos['ci_lo']:+.2f}, {clos['ci_hi']:+.2f}]"
                  if clos else "--")
        lines.append(f"{model} & {train} & {ev_label} & {base_s} & {res_s} & "
                     f"{ci_s} & {p_s} & {clos_s} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}% end resizebox", r"\vspace{1mm}",
              rf"\caption{{{CAP}}}", r"\label{tab:self_distill_ci}", r"\end{table*}"]
    path = os.path.join(OUT_DIR, "sig_table3_gap_ci.tex")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def write_markdown(rows):
    def table(label, note):
        fam = [r for r in rows if r["contrast"] == label]
        out = ["", f"## {label}", "", note, "",
               "| Model | Train | Eval | n | A | B | Δ (pp) | 95% CI | test | p | Holm p | verdict |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in fam:
            out.append(
                f"| {r['model']} | {r['train_set']} | {r['eval_set']} | {r['n_paired']} | "
                f"{r['acc_a']:.2f} | {r['acc_b']:.2f} | {r['delta_pp']:+.2f} | "
                f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {r['test']} | "
                f"{fmt_p(r['p'])} | {fmt_p(r['p_holm'])} | "
                f"{'significant' if r['p_holm'] < 0.05 else 'n.s.'} |")
        return out

    res = [r for r in rows if r["contrast"] == "residual gap: dist T - dist I"]
    rendered = [r for r in res if r["eval_set"] != "MMMU-Pro"]
    ns = [r for r in rendered if r["p_holm"] >= 0.05]
    lines = [
        "# Self-distillation (Table 3) with uncertainty",
        "",
        "Every contrast is within-item (all four arms of a row are run on the same",
        "benchmark items). McNemar's exact test for the 2x2 contrasts, paired bootstrap",
        "(10,000 resamples over items) for the gap closure; the bootstrap p-value is",
        "floored at 1/B = 1e-4. Holm correction within each family of tests. MMMU-Pro is at",
        "the corrected post-rescoring scores; its `text` arm is the",
        "`standard` config and its `image` arm the `vision` config. **MMMU-Pro's",
        "standard-vs-vision contrast is not a modality gap** -- MMMU-Pro has no pure-text",
        "mode and ~79% of its questions are inherently visual -- so it is excluded from the",
        "counts below and reported only as the general-multimodal-ability control.",
        "",
        "## Is the residual gap real?",
        "",
        f"- On the rendered-text evals (GSM8K / ARC / MMLU), **{len(ns)} of {len(rendered)}**",
        "  rows have a residual text-image gap that is *not* distinguishable from zero after",
        "  self-distillation: the gap is closed to within",
        "  the benchmark's resolution.",
    ]
    arc = [r for r in res if r["eval_set"] == "ARC"]
    for r in arc:
        lines.append(
            f"- **ARC, {r['model']} + {r['train_set']}**: "
            f"residual gap {r['delta_pp']:+.2f} pp, 95% CI "
            f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}], McNemar p = {fmt_p(r['p'])} "
            f"(Holm {fmt_p(r['p_holm'])}) -> "
            f"{'significant' if r['p_holm'] < 0.05 else 'not distinguishable from zero'}.")

    lines += table("residual gap: dist T - dist I",
                   "Positive = the distilled model is still better on text. This is the gap "
                   "self-distillation is supposed to have removed.")
    lines += table("baseline gap: base T - base I",
                   "The gap before distillation, for reference.")
    lines += table("gap closure: (base T-I) - (dist T-I)",
                   "Positive = the gap shrank. This is Table 3's |Δ| baseline→distilled "
                   "movement, with a CI. Not a 2x2 table, so the p-value is the two-sided "
                   "bootstrap p-value.")
    lines += table("image gain: dist I - base I",
                   "The intended effect: accuracy on pixel-rendered questions.")
    lines += table("text change: dist T - base T",
                   "The forgetting check. Negative and significant = the adapter cost "
                   "text-mode accuracy.")
    lines.append("")

    path = os.path.join(OUT_DIR, "sig_table3.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    arms = collect_arms()
    rows = all_contrasts(arms)
    write_csv(rows)
    write_tex(rows)
    write_markdown(rows)


if __name__ == "__main__":
    main()
