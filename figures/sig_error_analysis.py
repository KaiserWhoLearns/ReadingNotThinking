#!/usr/bin/env python3
"""Confidence intervals and significance tests for the Figure-6 error distributions.

The claims under test are in Section 5:

    "Calculation errors increase by 1.5x under image input (16.7% vs. 11.1%), and
     format errors rise from 5.9% to 8.0%. ... conceptual/factual recall errors
     and reasoning errors remain virtually unchanged."

We report three things.

**(1) The sampling unit is a (model, dataset) pair, not an error.**  Up to 150
errors were coded per pair, allocated across the three modes in proportion to how
many errors each mode produced.  Errors within a pair are therefore not
independent draws from a population of errors -- a pair with an idiosyncratic
failure mode contributes dozens of correlated rows.  All intervals here come from
a **cluster bootstrap that resamples the 40 pairs**, which is wider (and honest)
compared with the multinomial interval an errors-are-independent assumption would
give.  We report both so the difference is visible.

**(2) Shares of errors are confounded by which datasets produced the errors.**
The image-mode error pool and the text-mode error pool are not drawn from the same
mixture of benchmarks: a mode that fails more often on GSM8K will show more
calculation errors for that reason alone.  So besides the pooled contrast that
matches the figure, we report a **dataset-matched contrast**: the image$-$text
difference computed *within* each (model, dataset) pair and then averaged over
pairs, which holds the benchmark mix fixed.  The accompanying p-value is a
**stratified permutation test** -- mode labels are shuffled within each pair, which
is exactly the null "the error-category distribution does not depend on input
mode, given the model and benchmark".

**(3) A share can move because the denominator moved.**  Every number in Figure 6
is conditional on the response being wrong, and image mode is wrong more often, so
a category can hold its share while becoming much more frequent per question (or
lose share while holding steady).  We therefore also report an **absolute rate**:
category share x (1 - accuracy) = coded errors of that category per 100 items
evaluated, using the Table-1 accuracy of the same (dataset, model, mode) cell.
This is the quantity a reader actually cares about and it is not available from the
figure as drawn.

Holm correction is applied across the eight categories within each contrast.

Outputs (output/analysis/):
    sig_error_shares.csv        per-mode share of each category, with CIs
    sig_error_contrasts.csv     image-vs-text contrasts: pooled, matched, absolute
    sig_error_ci.tex            drop-in table for the appendix
    sig_error_analysis.md       readable digest
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from paper_values import TABLE1  # noqa: E402
from sigtest_common import (B_DEFAULT, OUT_DIR, REPO, SEED, fmt_p, holm,  # noqa: E402
                            two_proportion_z, wilson_ci)

ERRORS_JSONL = os.path.join(
    REPO, "vslm_paper_data_package", "05_error_analysis",
    "error_analysis_classification", "all_classified_errors.jsonl")

MODEL_MAP = {"gpt52": "GPT-5.2", "internlm": "InternVL3-8B",
             "internvl358b": "InternVL3.5-8B", "pixtral": "Pixtral-12B",
             "qwen3": "Qwen3-VL-8B", "qwen32b": "Qwen2.5-32B-VL",
             "qwen7b": "Qwen2.5-7B-VL"}
DATASET_MAP = {"arc": "ARC", "gpqa": "GPQA", "gsm8k": "GSM8K",
               "humaneval": "HumanEval", "mmlu": "MMLU", "squad": "SQuAD"}
MODES = ["image", "mixed", "text"]

# Figure-6 category order (descending overall frequency), MISC last
CATEGORIES = [
    "Conceptual/Factual Recall Error",
    "Incomplete/Partial Response",
    "Reasoning Error",
    "Calculation/Mathematical Error",
    "Format Error",
    "Question Interpretation Error",
    "Incorrect Rationale",
    " MISC",
]
CAT_SHORT = {
    "Conceptual/Factual Recall Error": "Conceptual/Factual",
    "Incomplete/Partial Response": "Incomplete/Partial",
    "Reasoning Error": "Reasoning",
    "Calculation/Mathematical Error": "Calculation",
    "Format Error": "Format",
    "Question Interpretation Error": "Question Interp.",
    "Incorrect Rationale": "Incorrect Rationale",
    " MISC": "MISC",
}

MIN_PER_MODE = 10   # pairs with fewer coded errors than this in either mode are
                    # excluded from the dataset-matched contrast, where a share
                    # computed from <10 errors would dominate the average


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def load_errors():
    rows = []
    with open(ERRORS_JSONL) as fh:
        for line in fh:
            r = json.loads(line)
            rows.append({
                "model": MODEL_MAP.get(r["model"], r["model"]),
                "dataset": DATASET_MAP.get(r["dataset"], r["dataset"]),
                "mode": r["mode"],
                "label": r["error_label"],
            })
    return rows


def encode(rows):
    """Integer-encode rows for fast bootstrap/permutation."""
    pairs = sorted({(r["model"], r["dataset"]) for r in rows})
    pair_id = {p: i for i, p in enumerate(pairs)}
    cat_id = {c: i for i, c in enumerate(CATEGORIES)}
    mode_id = {m: i for i, m in enumerate(MODES)}
    pid = np.array([pair_id[(r["model"], r["dataset"])] for r in rows])
    mid = np.array([mode_id[r["mode"]] for r in rows])
    cid = np.array([cat_id[r["label"]] for r in rows])
    return pairs, pid, mid, cid


def counts_by_mode(mid, cid, rows_idx=None):
    """(3, 8) table of coded-error counts."""
    if rows_idx is not None:
        mid, cid = mid[rows_idx], cid[rows_idx]
    flat = np.bincount(mid * len(CATEGORIES) + cid,
                       minlength=len(MODES) * len(CATEGORIES))
    return flat.reshape(len(MODES), len(CATEGORIES)).astype(np.float64)


def shares(counts):
    total = counts.sum(axis=1, keepdims=True)
    total[total == 0] = np.nan
    return 100.0 * counts / total


# ---------------------------------------------------------------------------
# bootstrap over (model, dataset) pairs
# ---------------------------------------------------------------------------


def pair_index(pid, n_pairs):
    return [np.flatnonzero(pid == p) for p in range(n_pairs)]


def bootstrap_pairs(pid, mid, cid, n_pairs, b=B_DEFAULT, seed=SEED):
    """Resample pairs with replacement; return the (b, 3, 8) share tensor.

    One set of resamples feeds every statistic below, so the pooled shares, the
    image-text differences and the ratios are all read off the same bootstrap
    distribution and remain mutually consistent.
    """
    idx = pair_index(pid, n_pairs)
    rng = np.random.default_rng(seed)
    out = np.empty((b, len(MODES), len(CATEGORIES)))
    for i in range(b):
        pick = rng.integers(0, n_pairs, n_pairs)
        rows = np.concatenate([idx[p] for p in pick])
        out[i] = shares(counts_by_mode(mid, cid, rows))
    return out


def matched_diff(pid, mid, cid, n_pairs, keep, cat):
    """Mean over kept pairs of (image share - text share) for one category."""
    vals = []
    for p in keep:
        rows = np.flatnonzero(pid == p)
        c = counts_by_mode(mid[rows], cid[rows])
        img, txt = c[0].sum(), c[2].sum()
        if img == 0 or txt == 0:
            continue
        vals.append(100.0 * (c[0][cat] / img - c[2][cat] / txt))
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_matched(pid, mid, cid, n_pairs, keep, b=B_DEFAULT, seed=SEED + 1):
    """Cluster bootstrap of the dataset-matched difference, all categories."""
    keep = list(keep)
    per_pair = np.full((len(keep), len(CATEGORIES)), np.nan)
    for i, p in enumerate(keep):
        rows = np.flatnonzero(pid == p)
        c = counts_by_mode(mid[rows], cid[rows])
        img, txt = c[0].sum(), c[2].sum()
        per_pair[i] = 100.0 * (c[0] / img - c[2] / txt)
    rng = np.random.default_rng(seed)
    draws = np.empty((b, len(CATEGORIES)))
    for i in range(b):
        pick = rng.integers(0, len(keep), len(keep))
        draws[i] = per_pair[pick].mean(axis=0)
    return per_pair.mean(axis=0), draws


def permutation_pairs(pid, mid, cid, n_pairs, keep, b=B_DEFAULT, seed=SEED + 2):
    """Stratified permutation: shuffle image/text labels within each pair.

    Returns null distributions for both the pooled and the dataset-matched
    image-text difference, shape (b, 8) each.  Mixed-mode rows are untouched.
    """
    keep = set(keep)
    rng = np.random.default_rng(seed)
    blocks = []
    for p in range(n_pairs):
        rows = np.flatnonzero((pid == p) & ((mid == 0) | (mid == 2)))
        if len(rows) == 0:
            continue
        n_img = int(np.sum(mid[rows] == 0))
        blocks.append((p, cid[rows], n_img, p in keep))

    pooled = np.empty((b, len(CATEGORIES)))
    matched = np.empty((b, len(CATEGORIES)))
    for i in range(b):
        img_counts = np.zeros(len(CATEGORIES))
        txt_counts = np.zeros(len(CATEGORIES))
        per_pair = []
        for _p, cats, n_img, kept in blocks:
            perm = rng.permutation(len(cats))
            ci = np.bincount(cats[perm[:n_img]], minlength=len(CATEGORIES))
            ct = np.bincount(cats[perm[n_img:]], minlength=len(CATEGORIES))
            img_counts += ci
            txt_counts += ct
            if kept and ci.sum() and ct.sum():
                per_pair.append(100.0 * (ci / ci.sum() - ct / ct.sum()))
        pooled[i] = 100.0 * (img_counts / img_counts.sum() - txt_counts / txt_counts.sum())
        matched[i] = np.mean(per_pair, axis=0)
    return pooled, matched


def perm_p(null, observed):
    """Two-sided permutation p-value with the usual +1 correction."""
    b = null.shape[0]
    extreme = np.sum(np.abs(null) >= abs(observed) - 1e-12)
    return (extreme + 1) / (b + 1)


# ---------------------------------------------------------------------------
# absolute rates: coded-error share x (1 - accuracy)
# ---------------------------------------------------------------------------

MODE_TO_TABLE1 = {"image": "image", "text": "text", "mixed": "mixed"}


def absolute_rates(rows):
    """Per (model, dataset, mode) errors-per-100-items by category.

    ``share`` is estimated from the coded errors of that cell; ``1 - accuracy``
    comes from the Table-1 cell the coded errors were drawn from.  SQuAD is
    excluded (not a Table-1 benchmark).
    """
    grouped = defaultdict(Counter)
    for r in rows:
        if r["dataset"] == "SQuAD":
            continue
        grouped[(r["model"], r["dataset"], r["mode"])][r["label"]] += 1

    out = {}
    for (model, dataset, mode), counter in grouped.items():
        acc = TABLE1.get(dataset, {}).get(model, {}).get(MODE_TO_TABLE1[mode])
        if acc is None:
            continue
        total = sum(counter.values())
        err_rate = (100.0 - acc) / 100.0
        out[(model, dataset, mode)] = {
            "n_coded": total,
            "error_rate": 100.0 * err_rate,
            "rates": {c: 100.0 * err_rate * counter[c] / total for c in CATEGORIES},
        }
    return out


def rate_contrast(rates, b=B_DEFAULT, seed=SEED + 3):
    """Mean image-text difference in errors per 100 items, bootstrapped over pairs."""
    pairs = sorted({(m, d) for (m, d, _mode) in rates})
    usable = [(m, d) for (m, d) in pairs
              if (m, d, "image") in rates and (m, d, "text") in rates]
    per_pair = np.empty((len(usable), len(CATEGORIES)))
    for i, (m, d) in enumerate(usable):
        img, txt = rates[(m, d, "image")], rates[(m, d, "text")]
        per_pair[i] = [img["rates"][c] - txt["rates"][c] for c in CATEGORIES]
    rng = np.random.default_rng(seed)
    draws = np.empty((b, len(CATEGORIES)))
    for i in range(b):
        pick = rng.integers(0, len(usable), len(usable))
        draws[i] = per_pair[pick].mean(axis=0)
    return usable, per_pair.mean(axis=0), draws


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def ci(draws, axis=0):
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=axis)
    return lo, hi


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_errors()
    pairs, pid, mid, cid = encode(rows)
    n_pairs = len(pairs)
    counts = counts_by_mode(mid, cid)
    obs_shares = shares(counts)

    boot = bootstrap_pairs(pid, mid, cid, n_pairs)
    share_lo, share_hi = ci(boot)

    # pairs usable for the dataset-matched contrast
    keep = []
    for p in range(n_pairs):
        rowsp = np.flatnonzero(pid == p)
        c = counts_by_mode(mid[rowsp], cid[rowsp])
        if c[0].sum() >= MIN_PER_MODE and c[2].sum() >= MIN_PER_MODE:
            keep.append(p)

    pooled_diff = obs_shares[0] - obs_shares[2]
    pooled_diff_draws = boot[:, 0, :] - boot[:, 2, :]
    pooled_lo, pooled_hi = ci(pooled_diff_draws)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = obs_shares[0] / obs_shares[2]
        ratio_draws = boot[:, 0, :] / boot[:, 2, :]
    ratio_lo, ratio_hi = ci(ratio_draws)

    matched_obs, matched_draws = bootstrap_matched(pid, mid, cid, n_pairs, keep)
    matched_lo, matched_hi = ci(matched_draws)

    null_pooled, null_matched = permutation_pairs(pid, mid, cid, n_pairs, keep)
    p_pooled = [perm_p(null_pooled[:, k], pooled_diff[k]) for k in range(len(CATEGORIES))]
    p_matched = [perm_p(null_matched[:, k], matched_obs[k]) for k in range(len(CATEGORIES))]
    p_pooled_holm = holm(p_pooled)
    p_matched_holm = holm(p_matched)

    # error-level (errors-independent) contrast: the inference you get if the
    # coded errors are treated as a simple random sample of the errors in these
    # 40 cells, which is how they were drawn.  Reported alongside the cluster
    # bootstrap because the two answer different questions -- see the markdown.
    errlevel = [two_proportion_z(int(counts[0][k]), int(counts[0].sum()),
                                 int(counts[2][k]), int(counts[2].sum()))
                for k in range(len(CATEGORIES))]
    errlevel_p_holm = holm([e[3] for e in errlevel])

    rates = absolute_rates(rows)
    rate_pairs, rate_obs, rate_draws = rate_contrast(rates)
    rate_lo, rate_hi = ci(rate_draws)
    rate_p = [max(1.0 / rate_draws.shape[0],
                  2 * min(float(np.mean(rate_draws[:, k] <= 0)),
                          float(np.mean(rate_draws[:, k] >= 0))))
              for k in range(len(CATEGORIES))]
    rate_p_holm = holm(rate_p)

    # ---------------- shares CSV ----------------
    path = os.path.join(OUT_DIR, "sig_error_shares.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "category", "n_coded", "n_mode", "share_pct",
                    "cluster_ci_lo", "cluster_ci_hi", "wilson_ci_lo", "wilson_ci_hi"])
        for mi, mode in enumerate(MODES):
            for k, cat in enumerate(CATEGORIES):
                n_mode = int(counts[mi].sum())
                wlo, whi = wilson_ci(int(counts[mi][k]), n_mode)
                w.writerow([mode, cat.strip(), int(counts[mi][k]), n_mode,
                            f"{obs_shares[mi][k]:.2f}",
                            f"{share_lo[mi][k]:.2f}", f"{share_hi[mi][k]:.2f}",
                            f"{wlo:.2f}", f"{whi:.2f}"])
    print(f"wrote {path}")

    # ---------------- contrasts CSV ----------------
    path = os.path.join(OUT_DIR, "sig_error_contrasts.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "share_image", "share_text",
                    "errlevel_diff_pp", "errlevel_se_pp", "errlevel_z",
                    "errlevel_p", "errlevel_p_holm",
                    "pooled_diff_pp", "pooled_ci_lo", "pooled_ci_hi",
                    "pooled_perm_p", "pooled_perm_p_holm",
                    "ratio_image_over_text", "ratio_ci_lo", "ratio_ci_hi",
                    "matched_diff_pp", "matched_ci_lo", "matched_ci_hi",
                    "matched_perm_p", "matched_perm_p_holm",
                    "abs_rate_diff_per100", "abs_ci_lo", "abs_ci_hi",
                    "abs_boot_p", "abs_boot_p_holm"])
        for k, cat in enumerate(CATEGORIES):
            d, se, z, p = errlevel[k]
            w.writerow([cat.strip(), f"{obs_shares[0][k]:.2f}", f"{obs_shares[2][k]:.2f}",
                        f"{d:+.2f}", f"{se:.2f}", f"{z:+.2f}",
                        f"{p:.3e}", f"{errlevel_p_holm[k]:.3e}",
                        f"{pooled_diff[k]:+.2f}", f"{pooled_lo[k]:+.2f}", f"{pooled_hi[k]:+.2f}",
                        f"{p_pooled[k]:.4f}", f"{p_pooled_holm[k]:.4f}",
                        f"{ratio[k]:.2f}", f"{ratio_lo[k]:.2f}", f"{ratio_hi[k]:.2f}",
                        f"{matched_obs[k]:+.2f}", f"{matched_lo[k]:+.2f}", f"{matched_hi[k]:+.2f}",
                        f"{p_matched[k]:.4f}", f"{p_matched_holm[k]:.4f}",
                        f"{rate_obs[k]:+.2f}", f"{rate_lo[k]:+.2f}", f"{rate_hi[k]:+.2f}",
                        f"{rate_p[k]:.4f}", f"{rate_p_holm[k]:.4f}"])
    print(f"wrote {path}")

    # ---------------- LaTeX ----------------
    cap = (r"\textbf{Error-category shares with uncertainty} (\cref{fig:error_by_mode}). "
           r"Share of coded errors in each category under \texttt{Pure Image} and "
           r"\texttt{Pure Text}, with 95\% cluster-bootstrap intervals resampling the "
           rf"{n_pairs} (model, benchmark) pairs -- the unit at which errors were sampled. "
           r"\emph{Pooled} is the image$-$text difference as plotted; \emph{matched} "
           r"recomputes it within each pair and averages, holding the benchmark mix fixed "
           rf"({len(keep)} pairs with $\geq${MIN_PER_MODE} coded errors in both modes). "
           r"\emph{Rate} converts shares into coded errors per 100 items using the "
           r"\cref{tab:overall_across_tasks} accuracy of the same cell, so it is not "
           r"conditional on the response being wrong. $p$-values are stratified "
           r"permutation tests (mode labels shuffled within pairs), Holm-corrected across "
           r"the eight categories; $^{*}$ marks $p<0.05$ on the matched contrast. A star "
           r"and an interval covering zero are not a contradiction: the permutation test "
           r"conditions on each pair's error counts, while the interval also propagates "
           r"variation between pairs.")
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             (r"\textbf{Error category} & \textbf{\texttt{Pure Image} \%} & "
              r"\textbf{\texttt{Pure Text} \%} & \textbf{Pooled $\Delta$ [95\% CI]} & "
              r"\textbf{Matched $\Delta$ [95\% CI]} & \textbf{Rate $\Delta$ / 100 items} \\"),
             r"\midrule"]
    for k, cat in enumerate(CATEGORIES):
        star = "" if p_matched_holm[k] >= 0.05 else r"$^{*}$"
        lines.append(
            f"{CAT_SHORT[cat]} & "
            f"{obs_shares[0][k]:.1f} [{share_lo[0][k]:.1f}, {share_hi[0][k]:.1f}] & "
            f"{obs_shares[2][k]:.1f} [{share_lo[2][k]:.1f}, {share_hi[2][k]:.1f}] & "
            f"{pooled_diff[k]:+.1f} [{pooled_lo[k]:+.1f}, {pooled_hi[k]:+.1f}] & "
            f"{matched_obs[k]:+.1f}{star} [{matched_lo[k]:+.1f}, {matched_hi[k]:+.1f}] & "
            f"{rate_obs[k]:+.2f} [{rate_lo[k]:+.2f}, {rate_hi[k]:+.2f}] " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}% end resizebox", r"\vspace{1mm}",
              rf"\caption{{{cap}}}", r"\label{tab:error_ci}", r"\end{table*}"]
    path = os.path.join(OUT_DIR, "sig_error_ci.tex")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {path}")

    # ---------------- markdown ----------------
    md = [
        "# Figure 6 error distributions with uncertainty",
        "",
        f"{len(rows):,} coded errors, {n_pairs} (model, benchmark) pairs, "
        f"{int(counts[0].sum())} image / {int(counts[2].sum())} text / "
        f"{int(counts[1].sum())} mixed.",
        "",
        "**Two questions, two intervals.** (a) *Within these cells*: the coded errors are a",
        "uniform subsample of each pair's errors, so the error-level interval (Wilson, and",
        "the two-proportion z-test) is the right one for the statement \"among the errors",
        "these 40 model-benchmark cells produced, image mode's share of calculation errors",
        "is higher\". (b) *Generalising*: the paper's claim is about input mode in general,",
        "not about these 40 cells, and the sampling unit for that claim is the",
        "(model, benchmark) pair -- up to 150 errors come from a single pair, so pairs, not",
        "errors, are the independent replicates. The cluster bootstrap over the 40 pairs and",
        "the stratified permutation test answer (b). Where the two disagree, (b) is the one",
        "that tests the comparison in the paper.",
        "",
        "## The two claims Section 5 makes",
        "",
    ]
    for cat, quote in (("Calculation/Mathematical Error",
                        "Calculation errors increase by 1.5x under image input "
                        "(16.7% vs. 11.1%)"),
                       ("Format Error",
                        "format errors rise from 5.9% to 8.0%")):
        k = CATEGORIES.index(cat)
        d, se, z, p_err = errlevel[k]
        wlo_i, whi_i = wilson_ci(int(counts[0][k]), int(counts[0].sum()))
        wlo_t, whi_t = wilson_ci(int(counts[2][k]), int(counts[2].sum()))
        md += [f"**{quote}**", "",
               f"- The shares reproduce: image {obs_shares[0][k]:.1f}%, "
               f"text {obs_shares[2][k]:.1f}%.",
               f"- (a) Error-level: image {obs_shares[0][k]:.1f}% "
               f"[{wlo_i:.1f}, {whi_i:.1f}] vs text {obs_shares[2][k]:.1f}% "
               f"[{wlo_t:.1f}, {whi_t:.1f}]; difference {d:+.1f} pp "
               f"(SE {se:.2f}), z = {z:+.1f}, p = {fmt_p(p_err)} "
               f"(Holm {fmt_p(errlevel_p_holm[k])}).",
               f"- (b) Generalising, pooled: {pooled_diff[k]:+.1f} pp, cluster 95% CI "
               f"[{pooled_lo[k]:+.1f}, {pooled_hi[k]:+.1f}], permutation p = "
               f"{fmt_p(p_pooled[k])} (Holm {fmt_p(p_pooled_holm[k])}).",
               f"- (b) Generalising, ratio: {ratio[k]:.2f}x, 95% CI "
               f"[{ratio_lo[k]:.2f}, {ratio_hi[k]:.2f}].",
               f"- (b) Generalising, benchmark-mix-matched: {matched_obs[k]:+.1f} pp, 95% CI "
               f"[{matched_lo[k]:+.1f}, {matched_hi[k]:+.1f}], permutation p = "
               f"{fmt_p(p_matched[k])} (Holm {fmt_p(p_matched_holm[k])}).",
               f"- Absolute rate: {rate_obs[k]:+.2f} coded errors per 100 items, 95% CI "
               f"[{rate_lo[k]:+.2f}, {rate_hi[k]:+.2f}] "
               f"(Holm p = {fmt_p(rate_p_holm[k])}).",
               ""]

    md += ["## All eight categories, Pure Image vs Pure Text", "",
           f"Pair-level intervals; the matched columns use the {len(keep)} of {n_pairs} pairs",
           f"with at least {MIN_PER_MODE} coded errors in both modes.", "",
           "| Category | Image % [pair CI] | Text % [pair CI] | Δ error-level (Holm p) |"
           " Δ pooled [pair CI] | perm p (Holm) | Δ matched [pair CI] | perm p (Holm) |"
           " Rate Δ/100 items [95% CI] |",
           "|---|---|---|---|---|---|---|---|---|"]
    for k, cat in enumerate(CATEGORIES):
        d, _se, _z, _p = errlevel[k]
        md.append(
            f"| {CAT_SHORT[cat]} | {obs_shares[0][k]:.2f} "
            f"[{share_lo[0][k]:.2f}, {share_hi[0][k]:.2f}] | {obs_shares[2][k]:.2f} "
            f"[{share_lo[2][k]:.2f}, {share_hi[2][k]:.2f}] | "
            f"{d:+.2f} ({fmt_p(errlevel_p_holm[k])}) | {pooled_diff[k]:+.2f} "
            f"[{pooled_lo[k]:+.2f}, {pooled_hi[k]:+.2f}] | {fmt_p(p_pooled_holm[k])} | "
            f"{matched_obs[k]:+.2f} [{matched_lo[k]:+.2f}, {matched_hi[k]:+.2f}] | "
            f"{fmt_p(p_matched_holm[k])} | {rate_obs[k]:+.2f} "
            f"[{rate_lo[k]:+.2f}, {rate_hi[k]:+.2f}] |")

    md += ["", "## How much the clustering matters", "",
           "Error-level (Wilson) versus pair-level (cluster bootstrap) intervals on the same",
           "Pure Image shares. The width ratio *is* the between-pair heterogeneity:",
           "calculation errors are the most dispersed category across pairs, because they",
           "are concentrated in GSM8K, while the small categories are consistent",
           "everywhere. A claim about input modes in general has to be read off the",
           "pair-level column.", "",
           "| Category | Image share | Error-level 95% CI | Pair-level 95% CI | width ratio |",
           "|---|---|---|---|---|"]
    for k, cat in enumerate(CATEGORIES):
        wlo, whi = wilson_ci(int(counts[0][k]), int(counts[0].sum()))
        w_naive = whi - wlo
        w_clust = share_hi[0][k] - share_lo[0][k]
        md.append(f"| {CAT_SHORT[cat]} | {obs_shares[0][k]:.2f}% | "
                  f"[{wlo:.2f}, {whi:.2f}] | "
                  f"[{share_lo[0][k]:.2f}, {share_hi[0][k]:.2f}] | "
                  f"{w_clust / w_naive:.2f}× |")

    md += ["", "## Absolute rates per cell", "",
           f"Coded-error share x (1 - accuracy), averaged over the {len(rate_pairs)} "
           "(model, benchmark) pairs that have both an image and a text cell in Table 1",
           "(SQuAD excluded -- not a Table-1 benchmark). This is the reading that is not",
           "conditional on being wrong.", "",
           "| Category | Δ errors per 100 items | 95% CI | bootstrap p (Holm) |",
           "|---|---|---|---|"]
    for k, cat in enumerate(CATEGORIES):
        md.append(f"| {CAT_SHORT[cat]} | {rate_obs[k]:+.2f} | "
                  f"[{rate_lo[k]:+.2f}, {rate_hi[k]:+.2f}] | {fmt_p(rate_p_holm[k])} |")
    md.append("")

    path = os.path.join(OUT_DIR, "sig_error_analysis.md")
    with open(path, "w") as fh:
        fh.write("\n".join(md))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
