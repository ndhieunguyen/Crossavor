#!/usr/bin/env bash
# Step 06: Compile benchmark reports, paired bootstrap statistics, and figures.
# Usage:
#   bash bash/06_compile_reports.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
N_BOOTSTRAP="${N_BOOTSTRAP:-10000}"

export PYTHONHASHSEED=0
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONPATH="${REPO_ROOT}"

cd "${REPO_ROOT}"

echo "[1/2] Compiling full benchmark summary tables and figures..."
"${PYTHON_BIN}" -u script/06_compile_report.py \
    --results_root results \
    --report_dir report \
    --n_bootstrap "${N_BOOTSTRAP}" \
    --device auto

echo "[2/2] Regenerating per-variant comparison figures..."
"${PYTHON_BIN}" -u script/07_generate_arm_figures.py --n_bootstrap 5000

echo "[DONE] Step 06 complete."
