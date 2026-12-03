#!/usr/bin/env bash
# Step 03: Train Crossavor (concat) and optional fusion variants via CV-only Optuna search.
# Usage:
#   FUSION_MODES="concat" bash bash/03_train_crossavor.sh
#   FUSION_MODES="concat,bilinear,gated,cross_attn" EVAL_TEST=1 bash bash/03_train_crossavor.sh
#   PARAMS_FROM="configs/crossavor_concat.json" EVAL_TEST=1 bash bash/03_train_crossavor.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
FUSION_MODES="${FUSION_MODES:-concat}"
N_TRIALS="${N_TRIALS:-60}"
TOP_K="${TOP_K:-5}"
VERIFY_SEEDS="${VERIFY_SEEDS:-42,142,242,342,442}"
STAGE="${STAGE:-all}"
EVAL_TEST="${EVAL_TEST:-0}"
PARAMS_FROM="${PARAMS_FROM:-}"

export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${REPO_ROOT}"

cd "${REPO_ROOT}"
mkdir -p logs

IFS=',' read -r -a MODES <<< "${FUSION_MODES}"
for FMODE in "${MODES[@]}"; do
    FMODE="$(echo "${FMODE}" | xargs)"
    [[ -z "${FMODE}" ]] && continue

    if [[ "${FMODE}" == "concat" ]]; then
        EXP_DIR="${REPO_ROOT}/results/crossavor_concat"
    else
        EXP_DIR="${REPO_ROOT}/results/ablations/crossavor_${FMODE}"
    fi

    PARAMS_ARGS=()
    if [[ -n "${PARAMS_FROM}" ]]; then
        PARAMS_ARGS=(--params_from "${PARAMS_FROM}")
    fi

    echo "[START] Crossavor fusion=${FMODE} -> ${EXP_DIR} (device=${DEVICE}, trials=${N_TRIALS})"
    "${PYTHON_BIN}" -u script/05_train_crossavor.py \
        --fusion_mode "${FMODE}" \
        --stage "${STAGE}" \
        --n_trials "${N_TRIALS}" \
        --top_k "${TOP_K}" \
        --verify_seeds "${VERIFY_SEEDS}" \
        --out_dir "${EXP_DIR}" \
        --device "${DEVICE}" \
        ${PARAMS_ARGS[@]+"${PARAMS_ARGS[@]}"}

    if [[ "${EVAL_TEST}" == "1" && -f "${EXP_DIR}/cv_results.json" && ! -f "${EXP_DIR}/test_access_ledger.json" ]]; then
        echo "[TEST] Running single-touch held-out test evaluation for crossavor_${FMODE}..."
        "${PYTHON_BIN}" -u script/05b_evaluate_test_once.py \
            --exp_dir "${EXP_DIR}" \
            --device "${DEVICE}" \
            --confirm_single_touch \
            --override_gate
    fi
done

echo "[DONE] Step 03 complete."
