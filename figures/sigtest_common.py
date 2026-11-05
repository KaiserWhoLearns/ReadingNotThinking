#!/usr/bin/env python3
"""Statistics primitives for the uncertainty-quantification analyses.

Design decisions, and why
-------------------------

*Everything that can be paired is paired.*  Every mode of a given
(dataset, model) cell is evaluated on the same items, keyed by ``sample_idx``, so
the modality gap is a *within-item* contrast.  A paired analysis is both the
correct one (the two arms are dependent) and far more powerful than comparing two
independent binomial proportions: on MMLU an unpaired 95% CI on a single accuracy
is about $\\pm0.8$ pp, while the paired CI on the text$-$image *difference* is
typically $\\pm0.5$ pp or tighter because item difficulty cancels.

*Two p-values, never one convention.*  For paired binary outcomes we report
McNemar's exact test (the discordant pairs are the only informative ones, and the
exact binomial avoids the $\\chi^2$ approximation failing when discordances are
few).  For anything that is not a single 2x2 table -- differences of differences,
max-minus-min swings, category shares -- we report a bootstrap percentile CI and
the two-sided bootstrap p-value implied by it.

*The bootstrap is exact-by-pattern, not index-by-index.*  All our per-item
statistics are functions of column means of a 0/1 matrix (accuracy in arm A,
accuracy in arm B, ...).  Rather than resample 14,042 row indices B times, we
collapse the matrix to its distinct row patterns and resample the pattern counts
from a multinomial.  This is the same bootstrap distribution, computed in
milliseconds instead of minutes, which is what makes 10,000 resamples over all
175 Table-1 cells feasible.

*Multiplicity is corrected within declared families.*  With 140 mode contrasts in
Table 1 alone, uncorrected p-values would be indefensible.  We report the raw
p-value and the Holm--Bonferroni adjusted p-value within each family, and say
which family a test belongs to.  Holm rather than Bonferroni because it is
uniformly more powerful and needs no independence assumption.

*Absence of significance is reported as an interval, not as a claim of
equality.*  Where a narrow gap is in question (ARC in Table 3),
"n.s." alone would be uninformative; we give the CI so the reader can see the
largest effect the data still admits.
"""

from __future__ import annotations

import json
import math
import os
import ast
from functools import lru_cache
from dataclasses import dataclass

import numpy as np
from corrected_scores import score_override

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
REPO = str(DATA_DIR)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = str(ANALYSIS_DIR)

B_DEFAULT = 10000
SEED = 20260726

# --------------------------------------------------------------------------
# keyed loading: same items, same order, across arms
# --------------------------------------------------------------------------

_RECORD_KEYS = ("results", "predictions", "outputs", "data")
_SCORE_FIELDS = ("lenient_correct", "is_correct", "passed", "correct")


def _raw_records(blob):
    if isinstance(blob, list):
        return blob
    if isinstance(blob, dict):
        for key in _RECORD_KEYS:
            value = blob.get(key)
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
    return None


def _score_field(records):
    """Which per-record field to score with (see common.py)."""
    for field in _SCORE_FIELDS:
        if any(field in r for r in records[:50]):
            return field
    return None


def _subject(record):
    metadata = record.get("metadata") or {}
    if isinstance(metadata, str):
        metadata = ast.literal_eval(metadata)
    return str(metadata.get("subject", "unknown")).removesuffix("_test")


@lru_cache(maxsize=1)
def _mmlu_reference():
    """Map (subject, within-subject rank) to the common global item index."""
    path = os.path.join(REPO, "VSLM_output/v2_mmlu_complete/v2_gpt52_text_evaluated.json")
    raw = _raw_records(json.load(open(path)))
    ranks, lookup = {}, {}
    for i, record in enumerate(raw):
        subject = _subject(record)
        rank = ranks.get(subject, 0)
        ranks[subject] = rank + 1
        lookup[(subject, rank)] = i
    return lookup


def load_keyed(path):
    """``{item_key: 0/1}`` for one evaluation file, plus the field it scored with.

    ``item_key`` is ``sample_idx`` when that is unique in the file.  The rendering
    ablation's HumanEval files hold 10 samples per problem with a repeated
    ``sample_idx``, so there the key is ``(sample_idx, replicate)`` and the caller
    can aggregate to problem level via :func:`group_key`.
    """
    with open(path) as fh:
        blob = json.load(fh)
    raw = _raw_records(blob)
    if not raw:
        return None, None
    field = _score_field(raw)
    if field is None:
        return None, None

    corrected = score_override(path)
    if corrected is not None:
        assert len(corrected) == len(raw)
        field = "corrected_ocr_items"
    seen = {}
    subject_ranks = {}
    is_mmlu = "mmlu" in os.path.basename(path).lower() and len(raw) == 14042
    rows = []
    for i, r in enumerate(raw):
        idx = r.get("sample_idx", r.get("idx", i))
        # One archived MMLU run restarts sample_idx in each subject; the other
        # runs use global indices. Canonicalize both before pairing.
        if is_mmlu:
            subject = _subject(r)
            if subject not in ("unknown", "", "None"):
                rank = subject_ranks.get(subject, 0)
                subject_ranks[subject] = rank + 1
                idx = _mmlu_reference()[(subject, rank)]
            else:
                idx = int(idx)
        rep = seen.get(idx, 0)
        seen[idx] = rep + 1
        rows.append((idx, rep, int(bool(corrected[i] if corrected is not None else r.get(field)))))

    replicated = max(seen.values(), default=1) > 1
    # a file with replicates gets tuple keys throughout, so bare and tuple keys
    # can never be mixed within one file
    out = {((idx, rep) if replicated else idx): v for idx, rep, v in rows}
    return out, field


def group_key(key):
    """Problem-level key for a possibly-replicated item key."""
    return key[0] if isinstance(key, tuple) else key


def align(*keyed):
    """Column-stack several ``{key: 0/1}`` dicts on their common keys.

    Returns ``(matrix (n, k) of int8, keys)``.  Keys are sorted so the row order
    is reproducible across runs and across arms.
    """
    if any(d is None for d in keyed):
        return None, []
    common = set(keyed[0])
    for d in keyed[1:]:
        common &= set(d)
    keys = sorted(common, key=lambda k: (k if isinstance(k, tuple) else (k, -1)))
    if not keys:
        return None, []
    mat = np.empty((len(keys), len(keyed)), dtype=np.int8)
    for j, d in enumerate(keyed):
        mat[:, j] = [d[k] for k in keys]
    return mat, keys


# --------------------------------------------------------------------------
# closed-form intervals and exact tests
# --------------------------------------------------------------------------

Z975 = 1.959963984540054  # normal 97.5th percentile


def wilson_ci(k, n, z=Z975):
    """Wilson score interval for a binomial proportion, in percent.

    Wilson rather than Wald because several cells sit at 0% or 100% (OCR-1P
    collapses, GPT-5.2 on HumanEval), where Wald returns a zero-width interval.
    """
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def _log_binom_pmf(k, n):
    """log C(n, k) 0.5^n."""
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            - n * math.log(2.0))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for discordant counts ``b`` and ``c``.

    ``b`` = items the first arm got right and the second wrong, ``c`` the reverse.
    Under H0 each discordant pair is a fair coin, so p is the two-sided binomial
    tail.  Computed in log space with ``lgamma`` so it is stable for the ~4,000
    discordant pairs some MMLU cells produce; falls back to the continuity-
    corrected normal tail above 20,000 discordances, where the two agree to
    better than 1e-6.
    """
    n = b + c
    if n == 0:
        return 1.0
    if n > 20000:
        chi = (abs(b - c) - 1.0) ** 2 / n
        return math.erfc(math.sqrt(chi / 2.0))
    lo = min(b, c)
    tail = sum(math.exp(_log_binom_pmf(k, n)) for k in range(lo + 1))
    return min(1.0, 2.0 * tail)


def sign_test(diffs):
    """Exact two-sided sign test on paired differences; zeros are dropped.

    Returns ``(n_used, n_positive, p)``.  Used where the only data that survive are
    summary numbers -- one accuracy per (model, metric) cell -- so the pair, not the
    item, is the unit and no distributional assumption is available.
    """
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    pos = sum(d > 0 for d in nz)
    if n == 0:
        return 0, 0, 1.0
    lo = min(pos, n - pos)
    tail = sum(math.exp(_log_binom_pmf(k, n)) for k in range(lo + 1))
    return n, pos, min(1.0, 2.0 * tail)


def wilcoxon_signed_rank(diffs):
    """Two-sided Wilcoxon signed-rank test on paired differences.

    Exact by enumerating all $2^n$ sign assignments for $n \\leq 20$ (which covers
    every summary-level comparison we run), normal approximation above that.  Uses
    average ranks for ties, and drops zero differences.  Returns ``(n_used, W, p)``
    where ``W`` is the sum of ranks of positive differences.
    """
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    if n == 0:
        return 0, 0.0, 1.0
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1

    w_plus = sum(r for r, d in zip(ranks, nz) if d > 0)
    total = sum(ranks)
    observed = abs(w_plus - total / 2)

    if n <= 20:
        count = 0
        for mask in range(1 << n):
            s = sum(ranks[i] for i in range(n) if mask >> i & 1)
            count += abs(s - total / 2) >= observed - 1e-9
        return n, w_plus, count / (1 << n)

    mean = total / 2
    var = sum(r * r for r in ranks) / 4
    z = (abs(w_plus - mean) - 0.5) / math.sqrt(var)
    return n, w_plus, math.erfc(z / math.sqrt(2))


def two_proportion_z(k1, n1, k2, n2):
    """Unpaired two-proportion z-test, returning ``(diff_pp, se_pp, z, p)``.

    Used only where pairing is impossible: the error-analysis contrast between two
    independently drawn error pools, and the natural-vs-rendered document
    comparison where no per-item outputs survive.
    """
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se_null = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    se_obs = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    if se_null == 0:
        return 100 * (p1 - p2), 100 * se_obs, float("nan"), 1.0
    z = (p1 - p2) / se_null
    p = math.erfc(abs(z) / math.sqrt(2))
    return 100 * (p1 - p2), 100 * se_obs, z, p


def holm(pvals):
    """Holm--Bonferroni adjusted p-values, order preserved."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def stars(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    if p < 1e-4:
        return "***"
    if p < 1e-3:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------


@dataclass
class Boot:
    point: float
    lo: float
    hi: float
    p: float          # two-sided bootstrap p-value against 0
    b: int

    def ci_str(self, unit="", digits=2):
        return f"[{self.lo:.{digits}f}, {self.hi:.{digits}f}]{unit}"


def _bootstrap_pvalue(draws, point):
    """Two-sided percentile bootstrap p-value against the null value 0.

    ``2 * min(P(draw <= 0), P(draw >= 0))``, floored at ``1/B`` so we never print
    "p = 0" from a finite number of resamples.
    """
    b = len(draws)
    below = float(np.mean(draws <= 0))
    above = float(np.mean(draws >= 0))
    return max(min(1.0, 2 * min(below, above)), 1.0 / b)


def pattern_bootstrap(mat, stat, b=B_DEFAULT, seed=SEED, weights=None):
    """Bootstrap a statistic that is a function of the column means of ``mat``.

    ``mat`` is (n, k) with a small number of distinct rows (0/1 outcomes in k
    arms), so we collapse to distinct patterns and resample the pattern counts
    from a multinomial -- identical to resampling n rows with replacement, but
    O(#patterns) per draw instead of O(n).

    ``stat`` receives an array of shape (b, k) of resampled column means and must
    return shape (b,).  ``weights`` optionally gives a per-row weight (used to
    turn replicate-level rows into problem-level means).
    """
    mat = np.asarray(mat, dtype=np.float64)
    n = mat.shape[0]
    if weights is None:
        weights = np.ones(n)
    weights = np.asarray(weights, dtype=np.float64)

    keyed = np.column_stack([mat, weights])
    uniq, counts = np.unique(keyed, axis=0, return_counts=True)
    probs = counts / counts.sum()

    rng = np.random.default_rng(seed)
    draws_counts = rng.multinomial(n, probs, size=b).astype(np.float64)  # (b, U)
    w = uniq[:, -1]
    wsum = draws_counts @ w                                              # (b,)
    num = draws_counts @ (uniq[:, :-1] * w[:, None])                     # (b, k)
    means = num / wsum[:, None]

    point_means = (mat * weights[:, None]).sum(axis=0) / weights.sum()
    point = float(stat(point_means[None, :])[0])
    draws = np.asarray(stat(means), dtype=np.float64)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return Boot(point, float(lo), float(hi), _bootstrap_pvalue(draws, point), b)


def cluster_bootstrap(values, clusters, stat, b=B_DEFAULT, seed=SEED):
    """Bootstrap by resampling *clusters* with replacement.

    Used for the error-analysis figures, where the sampling unit is a
    (model, dataset) pair -- up to 150 errors were coded per pair, so errors
    within a pair are not independent draws from the population of errors.

    ``values`` is an (n, k) array, ``clusters`` an length-n integer label array,
    and ``stat`` maps an (m, k) array of rows to a scalar.
    """
    values = np.asarray(values, dtype=np.float64)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    index = {c: np.flatnonzero(clusters == c) for c in uniq}
    rng = np.random.default_rng(seed)
    draws = np.empty(b, dtype=np.float64)
    for i in range(b):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([index[c] for c in pick])
        draws[i] = stat(values[rows])
    point = float(stat(values))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return Boot(point, float(lo), float(hi), _bootstrap_pvalue(draws, point), b)


# --------------------------------------------------------------------------
# convenience statistics on paired accuracy matrices
# --------------------------------------------------------------------------


def diff_stat(i, j):
    """Column ``i`` mean minus column ``j`` mean, in percentage points."""
    return lambda m: 100.0 * (m[:, i] - m[:, j])


def gap_of_gaps_stat(bt, bi, dt, di):
    """(base text - base image) - (distilled text - distilled image), in pp."""
    return lambda m: 100.0 * ((m[:, bt] - m[:, bi]) - (m[:, dt] - m[:, di]))


def spread_stat(cols):
    """max - min over the given columns, in percentage points."""
    cols = list(cols)
    return lambda m: 100.0 * (m[:, cols].max(axis=1) - m[:, cols].min(axis=1))


def paired_binary(mat, i, j):
    """Discordance counts ``(b, c)`` between two 0/1 columns."""
    a, bcol = mat[:, i], mat[:, j]
    return int(np.sum((a == 1) & (bcol == 0))), int(np.sum((a == 0) & (bcol == 1)))


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p < 1e-4:
        return "<1e-4"
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.3f}"
