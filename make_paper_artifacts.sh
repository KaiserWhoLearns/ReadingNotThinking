#!/usr/bin/env bash
# Rebuild the figures and tables of the paper from raw predictions on disk. No API calls and no GPU.
#
#   ./make_paper_artifacts.sh            # uses ./data and ./output (or VSLM_DATA_DIR / VSLM_OUTPUT_DIR)
#   PYTHON=/path/to/python ./make_paper_artifacts.sh
#
# Figures land in output/figures/, LaTeX tables in output/tables/, statistics in output/analysis/.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export PYTHONDONTWRITEBYTECODE=1

step() { echo; echo "=== $*"; "$PY" "$@"; }

# Start from the paper's table layouts; the steps below fill and annotate these copies
mkdir -p "${VSLM_OUTPUT_DIR:-output}/tables"
cp figures/tables/*.tex "${VSLM_OUTPUT_DIR:-output}/tables/"

# Output lengths, then confidence intervals and significance tests
step figures/run_all.py
step figures/run_sig_all.py

# Tables
step figures/build_full_results.py
step figures/build_appendix_tables.py
step figures/annotate_significance.py
step figures/gen_colored_tables.py
step figures/make_flops_table.py

# Figures
step figures/plot_typeface_ablation.py
step figures/plot_resolution_curves.py
step figures/plot_error_taxonomy.py
step figures/plot_error_distributions.py
step figures/plot_ocr_correlation.py
