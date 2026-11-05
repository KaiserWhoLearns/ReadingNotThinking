"""Read the per-item OCR corrections used by the analyses.

Raw evaluation files are never changed. Run prepare_corrected_scores.py before
indexing; its sidecar records a source checksum and one corrected Boolean per item.
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from paths import ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR  # noqa: E402
ROOT = DATA_DIR
CACHE = ANALYSIS_DIR / "corrected_ocr_items.json"


@lru_cache(maxsize=1)
def _cache():
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


@lru_cache(maxsize=None)
def score_override(path):
    source = Path(os.path.abspath(path))
    key = str(source.relative_to(ROOT))
    entry = _cache().get(key)
    if entry is None:
        return None
    if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Stale corrected scores for {key}; rerun prepare_corrected_scores.py")
    return entry["correct"]
