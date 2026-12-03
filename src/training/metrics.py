"""
src/training/metrics.py
Crossavor 5-Fold CV Multilabel Evaluation Metrics and Diagnostics

Computes macro and per-taste AUPRC, AUROC, MCC, F1, Balanced Accuracy, exact
match, Hamming loss (all thresholded metrics strictly at the fixed 0.50 cutoff),
and raw / nested OOF Platt-calibrated Brier and ECE diagnostics.
"""

from typing import Any, Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    hamming_loss,
    matthews_corrcoef,
    roc_auc_score,
)

from src.models.crossavor import TASTES


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    eces = []
    for j in range(5):
        yt = y_true[:, j].astype(np.float64)
        yp = np.clip(y_prob[:, j].astype(np.float64), 0.0, 1.0)
        n = len(yt)
        ece = 0.0
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            mask = (yp >= lo) & (yp <= hi if b == n_bins - 1 else yp < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                ece += (cnt / n) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))
        eces.append(ece)
    return float(np.mean(eces))


def _nested_oof_platt(y_true: np.ndarray, oof_probs: np.ndarray, folds: np.ndarray) -> np.ndarray:
    pc = np.clip(oof_probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    lo = np.log(pc / (1.0 - pc))
    cal = np.zeros_like(lo)
    for f in range(5):
        trn, val = folds != f, folds == f
        for j in range(5):
            if len(np.unique(y_true[trn, j])) < 2:
                cal[val, j] = pc[val, j]
                continue
            lr = LogisticRegression(C=1e4, solver="lbfgs").fit(lo[trn, j : j + 1], y_true[trn, j].astype(int))
            cal[val, j] = lr.predict_proba(lo[val, j : j + 1])[:, 1]
    return cal


def compute_5fold_metrics(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    compute_nested: bool = True,
) -> Dict[str, Any]:
    pt_auprc, pt_auroc, pt_mcc05, pt_f1_05 = {}, {}, {}, {}
    auprcs, aurocs, mcc05s, f1_05s, bal05s, fp05s = [], [], [], [], [], []
    y_int = y_true.astype(int)
    p05_mat = (oof_probs >= 0.50).astype(int)

    for j, t in enumerate(TASTES):
        yt, yp, p05 = y_int[:, j], oof_probs[:, j], p05_mat[:, j]
        ap = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else float(yt.mean())
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.5
        m05 = float(matthews_corrcoef(yt, p05)) if (len(np.unique(p05)) > 1 and len(np.unique(yt)) > 1) else 0.0
        f105 = float(f1_score(yt, p05, zero_division=0))
        ba05 = float(balanced_accuracy_score(yt, p05)) if len(np.unique(yt)) > 1 else 0.5
        fp05 = float(np.mean((yt == 0) & (p05 == 1)))

        auprcs.append(ap)
        aurocs.append(auc)
        mcc05s.append(m05)
        f1_05s.append(f105)
        bal05s.append(ba05)
        fp05s.append(fp05)
        pt_auprc[t] = round(ap, 4)
        pt_auroc[t] = round(auc, 4)
        pt_mcc05[t] = round(m05, 4)
        pt_f1_05[t] = round(f105, 4)

    fold_auprcs = []
    for f in range(5):
        idx = folds == f
        f_aps = [
            float(average_precision_score(y_int[idx, j], oof_probs[idx, j]))
            for j in range(5)
            if len(np.unique(y_int[idx, j])) > 1
        ]
        fold_auprcs.append(float(np.mean(f_aps)))

    macro_ap = float(np.mean(auprcs))
    macro_mcc05 = float(np.mean(mcc05s))
    brier_raw = float(np.mean([brier_score_loss(y_int[:, j], np.clip(oof_probs[:, j], 0.0, 1.0)) for j in range(5)]))
    ece_raw = compute_ece(y_int, oof_probs)

    out: Dict[str, Any] = {
        "macro_auprc": round(macro_ap, 4),
        "macro_auroc": round(float(np.mean(aurocs)), 4),
        "macro_mcc_thr05": round(macro_mcc05, 4),
        "macro_f1_thr05": round(float(np.mean(f1_05s)), 4),
        "bal_acc_thr05": round(float(np.mean(bal05s)), 4),
        "mean_fp_thr05": round(float(np.mean(fp05s)), 4),
        "exact_match_thr05": round(float(accuracy_score(y_int, p05_mat)), 4),
        "hamming_loss_thr05": round(float(hamming_loss(y_int, p05_mat)), 4),
        "brier_raw": round(brier_raw, 4),
        "ece_raw": round(ece_raw, 4),
        "composite_ap_mcc05": round(0.80 * macro_ap + 0.20 * macro_mcc05, 4),
        "fold_auprc_mean": round(float(np.mean(fold_auprcs)), 4),
        "fold_auprc_std": round(float(np.std(fold_auprcs)), 4),
        "per_fold_auprc": [round(x, 4) for x in fold_auprcs],
        "per_taste_auprc": pt_auprc,
        "per_taste_auroc": pt_auroc,
        "per_taste_mcc_thr05": pt_mcc05,
        "per_taste_f1_thr05": pt_f1_05,
    }

    if compute_nested:
        cal = _nested_oof_platt(y_int, oof_probs, folds)
        brier_cal = float(np.mean([brier_score_loss(y_int[:, j], cal[:, j]) for j in range(5)]))
        ece_cal = compute_ece(y_int, cal)
        out.update({
            "brier_cal": round(brier_cal, 4),
            "ece_cal": round(ece_cal, 4),
        })

    return out
