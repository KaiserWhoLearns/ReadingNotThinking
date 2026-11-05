#!/usr/bin/env python3
"""Rebuild every uncertainty-quantification artefact.

    python figures/run_sig_all.py

Takes ~1 minute. Assumes ``output/analysis/file_index.csv`` exists; run ``index_files.py``
(or ``run_all.py``) first if it does not.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = ("prepare_corrected_scores.py", "index_files.py",
           "sig_table1_gaps.py",
           "sig_table3_selfdistill.py",
           "sig_error_analysis.py",
           "sig_rendering.py")

for script in SCRIPTS:
    print(f"\n=== {script} ===")
    result = subprocess.run([sys.executable, os.path.join(HERE, script)])
    if result.returncode != 0:
        sys.exit(result.returncode)
