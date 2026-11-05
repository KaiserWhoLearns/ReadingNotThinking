"""Where the analysis reads raw predictions and writes what it derives."""
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("VSLM_DATA_DIR", _ROOT / "data")).absolute()
OUTPUT_DIR = Path(os.environ.get("VSLM_OUTPUT_DIR", _ROOT / "output")).absolute()
ANALYSIS_DIR = OUTPUT_DIR / "analysis"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
for _d in (ANALYSIS_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)
