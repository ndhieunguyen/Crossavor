#!/usr/bin/env bash
# Step 02: Train and evaluate the benchmark baselines (Pep-Taste-Predictor, Fine-tuned FART; 5-fold CV + held-out test).
# Usage:
#   bash bash/02_train_baselines.sh
#   DEVICE=cuda:0 N_TRIALS=50 bash bash/02_train_baselines.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"
N_TRIALS="${N_TRIALS:-50}"
FART_TRIALS="${FART_TRIALS:-25}"
EVAL_FART_ZEROSHOT="${EVAL_FART_ZEROSHOT:-1}"

export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_ROOT}"

cd "${REPO_ROOT}"

for MODEL in trivial_prevalence pep_taste_predictor; do
    echo "[CV] Tuning ${MODEL} (${N_TRIALS} Optuna trials)..."
    "${PYTHON_BIN}" -u script/04_run_baselines.py \
        --model "${MODEL}" \
        --n_trials "${N_TRIALS}" \
        --device "${DEVICE}"

    echo "[TEST] Evaluating locked ${MODEL} on held-out test set..."
    "${PYTHON_BIN}" -u script/04_run_baselines.py \
        --model "${MODEL}" \
        --final_test \
        --params_from "results/baselines/${MODEL}/latest_validation/best_hyperparameters.json" \
        --device "${DEVICE}"
done

echo "[CV+TEST] Fine-tuning FART (${FART_TRIALS} trials) and evaluating on held-out test set..."
"${PYTHON_BIN}" -u script/04_run_baselines.py \
    --model fart_finetuned \
    --n_trials "${FART_TRIALS}" \
    --final_test \
    --device "${DEVICE}"

if [[ "${EVAL_FART_ZEROSHOT}" == "1" ]]; then
    echo "[DIAGNOSTIC] Running zero-shot FART evaluation..."
    "${PYTHON_BIN}" -u script/04b_eval_fart_zeroshot.py \
        --device "${DEVICE}" \
        --include_test
fi

echo "[DONE] Step 02 complete."
