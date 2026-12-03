#!/usr/bin/env bash
# Step 05: Run the mechanistic interpretability suite on the locked Crossavor ensemble.
# Usage:
#   bash bash/05_run_interpretability.sh
#   NUM_GPUS=2 bash bash/05_run_interpretability.sh
#   JOB_SLOT=job1 bash bash/05_run_interpretability.sh
#   FIGURES_ONLY=1 bash bash/05_run_interpretability.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
NUM_GPUS="${NUM_GPUS:-1}"
RESULTS_ROOT="${RESULTS_ROOT:-results}"
REPORT_DIR="${REPORT_DIR:-report}"
MODEL_NAME="${MODEL_NAME:-crossavor_concat}"
JOB_SLOT="${JOB_SLOT:-all}"
SEED="${SEED:-42}"
N_EG_SAMPLES="${N_EG_SAMPLES:-16}"
N_IG_STEPS="${N_IG_STEPS:-12}"
WORKERS="${WORKERS:-4}"
FIGURES_ONLY="${FIGURES_ONLY:-0}"
RESUME_FLAG=""
PER_SAMPLE_FLAG=""

if [[ "${RESUME:-1}" == "1" ]]; then
    RESUME_FLAG="--resume"
fi
if [[ "${RENDER_PER_SAMPLE:-0}" == "1" ]]; then
    PER_SAMPLE_FLAG="--render_per_sample"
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

if [[ "${FIGURES_ONLY}" == "1" ]]; then
    echo "[FIGURES ONLY] Re-rendering interpretability figures and report from saved results..."
    "${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
        --phase figures_only \
        --split test \
        --results_root "${RESULTS_ROOT}" \
        --report_dir "${REPORT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --device cpu \
        --seed "${SEED}" \
        --workers "${WORKERS}" \
        ${PER_SAMPLE_FLAG}
    echo "[DONE] Figures re-rendered."
    exit 0
fi

if [[ "${JOB_SLOT}" == "job1" ]]; then
    echo "[JOB 1] Launching calibrate_oof (cuda:0) || gradients_chem (cuda:1)..."
    "${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
        --phase calibrate_oof \
        --results_root "${RESULTS_ROOT}" \
        --report_dir "${REPORT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --device cuda:0 \
        --seed "${SEED}" \
        ${RESUME_FLAG} &
    PID_OOF=$!

    "${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
        --phase gradients_chem \
        --split test \
        --results_root "${RESULTS_ROOT}" \
        --report_dir "${REPORT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --device cuda:1 \
        --seed "${SEED}" \
        --n_eg_samples "${N_EG_SAMPLES}" \
        --n_ig_steps "${N_IG_STEPS}" \
        ${RESUME_FLAG} &
    PID_CHEM=$!

    FAIL=0
    wait "${PID_OOF}" || FAIL=1
    wait "${PID_CHEM}" || FAIL=1
    [[ "${FAIL}" == "0" ]] || { echo "[ERROR] Job 1 failed." >&2; exit 1; }
    echo "[DONE] Job 1 complete."
    exit 0
fi

if [[ "${JOB_SLOT}" == "job2" ]]; then
    echo "[JOB 2] Launching behavioral (cuda:0) || gradients_esm_bio (cuda:1)..."
    "${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
        --phase behavioral \
        --split test \
        --results_root "${RESULTS_ROOT}" \
        --report_dir "${REPORT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --device cuda:0 \
        --seed "${SEED}" \
        ${RESUME_FLAG} &
    PID_BEH=$!

    "${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
        --phase gradients_esm_bio \
        --split test \
        --results_root "${RESULTS_ROOT}" \
        --report_dir "${REPORT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --device cuda:1 \
        --seed "${SEED}" \
        --n_eg_samples "${N_EG_SAMPLES}" \
        --n_ig_steps "${N_IG_STEPS}" \
        ${RESUME_FLAG} &
    PID_ESMBIO=$!

    FAIL=0
    wait "${PID_BEH}" || FAIL=1
    wait "${PID_ESMBIO}" || FAIL=1
    [[ "${FAIL}" == "0" ]] || { echo "[ERROR] Job 2 failed." >&2; exit 1; }
    echo "[DONE] Job 2 complete."
    exit 0
fi

if [[ "${JOB_SLOT}" == "finalize" ]]; then
    echo "[FINALIZE] Merging phases and rendering interpretability figures and report..."
    "${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
        --phase finalize \
        --split test \
        --results_root "${RESULTS_ROOT}" \
        --report_dir "${REPORT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --device cpu \
        --seed "${SEED}" \
        --workers "${WORKERS}" \
        ${PER_SAMPLE_FLAG}
    echo "[DONE] Finalize complete."
    exit 0
fi

if [[ "${JOB_SLOT}" != "all" ]]; then
    echo "[ERROR] Unknown JOB_SLOT='${JOB_SLOT}'. Expected: all, job1, job2, finalize." >&2
    exit 2
fi

echo "[1/3] Running split-isolated OOF calibration on ${DEVICE}..."
"${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
    --phase calibrate_oof \
    --results_root "${RESULTS_ROOT}" \
    --report_dir "${REPORT_DIR}" \
    --model_name "${MODEL_NAME}" \
    --device "${DEVICE}" \
    --seed "${SEED}" \
    ${RESUME_FLAG}

if [[ "${NUM_GPUS}" -ge 2 ]]; then
    echo "[2/3] Launching parallel held-out test behavioral DMS (cuda:0) and gradients (cuda:1)..."
    "${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
        --phase behavioral \
        --split test \
        --results_root "${RESULTS_ROOT}" \
        --report_dir "${REPORT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --device cuda:0 \
        --seed "${SEED}" \
        ${RESUME_FLAG} &
    PID_BEH=$!

    "${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
        --phase gradients \
        --split test \
        --results_root "${RESULTS_ROOT}" \
        --report_dir "${REPORT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --device cuda:1 \
        --seed "${SEED}" \
        --n_eg_samples "${N_EG_SAMPLES}" \
        --n_ig_steps "${N_IG_STEPS}" \
        ${RESUME_FLAG} &
    PID_GRD=$!

    FAIL=0
    wait "${PID_BEH}" || FAIL=1
    wait "${PID_GRD}" || FAIL=1
    [[ "${FAIL}" == "0" ]] || { echo "[ERROR] One or more GPU interpretability phases failed." >&2; exit 1; }
else
    echo "[2/3] Running held-out test behavioral DMS and gradients on ${DEVICE}..."
    "${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
        --phase behavioral \
        --split test \
        --results_root "${RESULTS_ROOT}" \
        --report_dir "${REPORT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --device "${DEVICE}" \
        --seed "${SEED}" \
        ${RESUME_FLAG}

    "${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
        --phase gradients \
        --split test \
        --results_root "${RESULTS_ROOT}" \
        --report_dir "${REPORT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --device "${DEVICE}" \
        --seed "${SEED}" \
        --n_eg_samples "${N_EG_SAMPLES}" \
        --n_ig_steps "${N_IG_STEPS}" \
        ${RESUME_FLAG}
fi

echo "[3/3] Finalizing interpretability report and figures..."
"${PYTHON_BIN}" -u script/07_interpret_crossavor.py \
    --phase finalize \
    --split test \
    --results_root "${RESULTS_ROOT}" \
    --report_dir "${REPORT_DIR}" \
    --model_name "${MODEL_NAME}" \
    --device cpu \
    --seed "${SEED}" \
    --workers "${WORKERS}" \
    ${PER_SAMPLE_FLAG}

echo "[DONE] Step 05 complete."
