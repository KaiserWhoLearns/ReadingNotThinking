#!/usr/bin/env python3
"""Rebuild every output-length artefact from the raw prediction files.

    python figures/run_all.py

Takes ~1 minute; ~900 JSON files are read.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

for script in ("prepare_corrected_scores.py", "index_files.py", "gen_table1_lengths.py", "gen_table3_lengths.py"):
    print(f"\n=== {script} ===")
    result = subprocess.run([sys.executable, os.path.join(HERE, script)])
    if result.returncode != 0:
        sys.exit(result.returncode)
