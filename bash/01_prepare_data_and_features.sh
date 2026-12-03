#!/usr/bin/env bash
# Step 01: Verify (or rebuild) datasets and extract multimodal feature caches.
# Usage:
#   bash bash/01_prepare_data_and_features.sh
#   REBUILD_DATA=1 DEVICE=cuda:0 bash bash/01_prepare_data_and_features.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
REBUILD_DATA="${REBUILD_DATA:-0}"

export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_ROOT}"

cd "${REPO_ROOT}"

if [[ "${REBUILD_DATA}" == "1" ]]; then
    echo "[1/6] Building curated master dataset from references/..."
    "${PYTHON_BIN}" -u script/01_build_dataset.py

    echo "[2/6] Building homology-isolated train/test and 5-fold CV splits..."
    "${PYTHON_BIN}" -u script/02_split_dataset.py
else
    echo "[1-2/6] Using curated datasets/ (set REBUILD_DATA=1 to rebuild from references/)."
fi

echo "[3/6] Verifying dataset structural invariants..."
"${PYTHON_BIN}" -u script/verify_data_integrity.py

echo "[4/6] Extracting core multimodal feature caches..."
"${PYTHON_BIN}" -u script/03_extract_features.py --only core --device "${DEVICE}" --skip_existing

echo "[5/6] Extracting ESM-2 and ChemBERTa-2 Top-2 LoRA prefix caches..."
"${PYTHON_BIN}" -u script/03b_extract_lora_prefixes.py --device "${DEVICE}"

echo "[6/6] Extracting RichChem88 physicochemical and LengthGate4 caches..."
"${PYTHON_BIN}" -u script/03c_extract_rich_chem88.py

echo "[DONE] Step 01 complete."
