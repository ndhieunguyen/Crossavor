#!/usr/bin/env bash
# Step 04: Run 11-arm controlled CV ablations and exact 7-coalition Shapley attribution.
# Usage:
#   bash bash/04_run_ablations.sh
#   NUM_GPUS=2 bash bash/04_run_ablations.sh
#   ARMS=abl_only_pep,abl_only_mol RESUME=1 bash bash/04_run_ablations.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
NUM_GPUS="${NUM_GPUS:-1}"
ARMS="${ARMS:-all}"
RESUME_FLAG=""
if [[ "${RESUME:-1}" == "1" ]]; then
    RESUME_FLAG="--resume"
fi

export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_ROOT}"

cd "${REPO_ROOT}"

if [[ "${NUM_GPUS}" -ge 2 ]]; then
    echo "[1/2] Launching 11-arm controlled CV ablations across cuda:0 (0/2) and cuda:1 (1/2)..."
    "${PYTHON_BIN}" -u script/05c_run_ablations.py \
        --device cuda:0 \
        --arms "${ARMS}" \
        --shard 0/2 \
        ${RESUME_FLAG} &
    PID0=$!

    "${PYTHON_BIN}" -u script/05c_run_ablations.py \
        --device cuda:1 \
        --arms "${ARMS}" \
        --shard 1/2 \
        ${RESUME_FLAG} &
    PID1=$!

    FAIL=0
    wait "${PID0}" || FAIL=1
    wait "${PID1}" || FAIL=1
    if [[ "${FAIL}" != "0" ]]; then
        echo "[ERROR] One or more ablation worker shards failed." >&2
        exit 1
    fi
else
    echo "[1/2] Running 11-arm controlled CV ablations on ${DEVICE}..."
    "${PYTHON_BIN}" -u script/05c_run_ablations.py \
        --device "${DEVICE}" \
        --arms "${ARMS}" \
        ${RESUME_FLAG}
fi

echo "[2/2] Finalizing unified ablation summary, CV bootstrap, and 7-coalition Shapley..."
"${PYTHON_BIN}" -u script/05c_run_ablations.py --finalize_only

echo "[DONE] Step 04 complete."
