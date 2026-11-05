#!/usr/bin/env python3
"""Shared loading / normalisation helpers for the output-length analyses.

Every raw prediction file in this project is one of a handful of shapes.  This
module hides the differences behind two functions:

    load_records(path) -> list[Record]
    accuracy(records)  -> float in [0, 100]

A ``Record`` carries the model's response text and whether that response was
scored correct, which is all the length analyses need.

Response-text field
-------------------
``raw_response`` is the verbatim generation for every file vintage we ship, so
that is what we measure.  For OCR-2P the verbatim generation is the *second*
pass (the answer), the transcription living separately in ``extracted_text`` /
``ocr_text``; for OCR-1P there is only one pass, so ``raw_response`` is that
single generation.  Lengths are therefore comparable across all five modes: in
each case it is "what the model emitted when asked to answer the question".

Correctness field
-----------------
Two conventions, by file vintage:

* ``v2_<model>_<mode>_evaluated.json`` (v2.3.1 re-evaluation vintage) score with
  ``lenient_correct``; their stored ``correct_predictions`` header is stale.
* Everything else scores with ``is_correct`` (== the stored ``accuracy``).

We apply the rule mechanically: prefer ``lenient_correct`` when the records
carry it, else ``is_correct``, else ``passed`` (HumanEval execution scoring).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from statistics import mean, median, pstdev
from corrected_scores import score_override

# --------------------------------------------------------------------------
# canonical names
# --------------------------------------------------------------------------

MODELS = [
    "GPT-5.2",
    "InternVL3-8B",
    "InternVL3.5-8B",
    "Pixtral-12B",
    "Qwen2.5-7B-VL",
    "Qwen2.5-32B-VL",
    "Qwen3-VL-8B",
]

DATASETS = ["MMLU", "ARC", "GPQA", "GSM8K", "HumanEval"]

# paper column order (Table 1)
MODES = ["text", "mixed", "image", "ocr_1p", "ocr_2p"]

MODE_LABEL = {
    "text": "Pure Text",
    "mixed": "Instr.+Image",
    "image": "Pure Image",
    "ocr_1p": "OCR-1P",
    "ocr_2p": "OCR-2P",
}

# number of items per benchmark, used as a sanity check on every file
DATASET_N = {"MMLU": 14042, "ARC": 1172, "GPQA": 448, "GSM8K": 1319, "HumanEval": 164}

# filename token -> canonical model.  Longest token wins, so order matters.
MODEL_TOKENS = [
    ("internvl358b", "InternVL3.5-8B"),
    ("internvl35_8b", "InternVL3.5-8B"),
    ("internvl35", "InternVL3.5-8B"),
    ("internvl3_8b", "InternVL3-8B"),
    ("internlm", "InternVL3-8B"),
    ("qwen25vl32b", "Qwen2.5-32B-VL"),
    ("qwen32b", "Qwen2.5-32B-VL"),
    ("qwen25vl7b", "Qwen2.5-7B-VL"),
    ("qwen7b", "Qwen2.5-7B-VL"),
    ("qwen3vl8b", "Qwen3-VL-8B"),
    ("qwen3_8b", "Qwen3-VL-8B"),
    ("qwen3vl", "Qwen3-VL-8B"),
    ("pixtral12b", "Pixtral-12B"),
    ("pixtral", "Pixtral-12B"),
    ("gpt52", "GPT-5.2"),
    ("gpt5", "GPT-5.2"),
]

DATASET_TOKENS = [
    ("humaneval", "HumanEval"),
    ("mmlu", "MMLU"),
    ("gsm8k", "GSM8K"),
    ("gpqa", "GPQA"),
    ("arc", "ARC"),
]

# `ocr_v2` is the TWO-pass mode and `ocr_v3` the ONE-pass mode -- the
# counter-intuitive direction.
MODE_TOKENS = [
    ("ocr_1pass", "ocr_1p"),
    ("ocr_2pass", "ocr_2p"),
    ("ocr_1p", "ocr_1p"),
    ("ocr_2p", "ocr_2p"),
    ("ocr_v1", "ocr_1p"),
    ("ocr_v3", "ocr_1p"),
    ("ocr_v2", "ocr_2p"),
    ("mixed", "mixed"),
    ("both", "mixed"),
    ("image", "image"),
    ("vision", "image"),
    ("text", "text"),
]


def _match(name: str, table):
    for token, canonical in table:
        if token in name:
            return canonical, token
    return None, None


def parse_filename(path: str):
    """(dataset, model, mode) guessed from a path; any element may be None."""
    name = os.path.basename(path).lower()
    stem = name[:-5] if name.endswith(".json") else name
    parent = os.path.basename(os.path.dirname(path)).lower()

    model, _ = _match(stem, MODEL_TOKENS)
    dataset, _ = _match(stem, DATASET_TOKENS)
    if dataset is None:
        dataset, _ = _match(parent, DATASET_TOKENS)

    # strip the model token before looking for a mode, so `qwen3vl8b` cannot be
    # mistaken for the `vision` / `image` mode and `internvl35` cannot swallow
    # an `ocr_v3`-style token.
    mode_hay = stem
    for token, canonical in MODEL_TOKENS:
        if canonical == model and token in mode_hay:
            mode_hay = mode_hay.replace(token, "_")
            break
    mode, _ = _match(mode_hay, MODE_TOKENS)
    return dataset, model, mode


# --------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------


@dataclass
class Record:
    response: str
    correct: bool


_RECORD_KEYS = ("results", "predictions", "outputs", "data")
_RESPONSE_KEYS = ("raw_response", "response", "model_output", "generated_text", "completion")


def _raw_records(blob):
    if isinstance(blob, list):
        return blob
    if isinstance(blob, dict):
        for key in _RECORD_KEYS:
            value = blob.get(key)
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
    return None


def _correctness_field(records):
    """Which per-record field to score with; see the module docstring."""
    for field in ("lenient_correct", "is_correct", "passed", "correct"):
        if any(field in r for r in records[:50]):
            return field
    return None


def load_records(path: str):
    """Return (records, meta).  ``records`` is None when the file has no per-item data."""
    with open(path) as fh:
        blob = json.load(fh)
    raw = _raw_records(blob)
    if not raw:
        return None, {}

    field = _correctness_field(raw)
    if field is None:
        return None, {}

    corrected = score_override(path)
    if corrected is not None:
        assert len(corrected) == len(raw)
    records = []
    for i, r in enumerate(raw):
        response = None
        for key in _RESPONSE_KEYS:
            value = r.get(key)
            if isinstance(value, str):
                response = value
                break
        if response is None:
            response = ""
        value = corrected[i] if corrected is not None else r.get(field)
        records.append(Record(response=response, correct=bool(value)))

    meta = {"scoring_field": "corrected_ocr_items" if corrected is not None else field, "n": len(records)}
    if isinstance(blob, dict):
        for key in ("model_name", "benchmark", "dataset_name", "mode", "ocr_mode",
                    "accuracy", "max_tokens", "total_samples"):
            if key in blob:
                meta[key] = blob[key]
    return records, meta


def accuracy(records) -> float:
    if not records:
        return float("nan")
    return 100.0 * sum(r.correct for r in records) / len(records)


# --------------------------------------------------------------------------
# length statistics
# --------------------------------------------------------------------------

_WORD_RE = re.compile(r"\S+")


def n_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def length_stats(records):
    """Word/character length summary for a bag of records.

    Returns a dict with the overall stats plus the same stats restricted to
    correct and to incorrect responses.
    """

    def summarize(subset):
        if not subset:
            return {"n": 0, "mean_words": float("nan"), "median_words": float("nan"),
                    "sd_words": float("nan"), "mean_chars": float("nan"),
                    "median_chars": float("nan"), "empty_frac": float("nan")}
        words = [n_words(r.response) for r in subset]
        chars = [len(r.response) for r in subset]
        return {
            "n": len(subset),
            "mean_words": mean(words),
            "median_words": median(words),
            "sd_words": pstdev(words) if len(words) > 1 else 0.0,
            "mean_chars": mean(chars),
            "median_chars": median(chars),
            "empty_frac": sum(w == 0 for w in words) / len(words),
        }

    correct = [r for r in records if r.correct]
    wrong = [r for r in records if not r.correct]
    return {
        "all": summarize(records),
        "correct": summarize(correct),
        "incorrect": summarize(wrong),
        "accuracy": accuracy(records),
    }
