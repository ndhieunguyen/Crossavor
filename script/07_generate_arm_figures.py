#!/usr/bin/env python3
"""
script/07_generate_arm_figures.py
Crossavor: Per-Variant Multi-Metric Evaluation and Figure Generator (cnsplots)

Generates one subfolder per completed Crossavor fusion variant under
`report/figures/<arm>/` containing 300-DPI PNG diagnostic figures and summary
CSV tables comparing against Pep-Taste-Predictor and Fine-tuned FART:
  1. fig1_multi_metric_leaderboard.png
  2. fig2_per_taste_multi_metric.png
  3. fig3_curves_and_calibration.png
  4. fig4_training_and_bootstrap_audit.png
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import cnsplots as cns
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    hamming_loss,
    jaccard_score,
    label_ranking_average_precision_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.crossavor import TASTES


TASTE_COLORS: Dict[str, str] = {
    "bitter": "#51443E",
    "umami": "#A66B3D",
    "sweet": "#DB7093",
    "sour": "#96B33D",
    "salty": "#78A9C5",
}

ARM_DISPLAY: Dict[str, str] = {
    "crossavor_cross_attn": "Crossavor (Cross-Attn)",
    "crossavor_gated": "Crossavor (Gated/FiLM)",
    "crossavor_bilinear": "Crossavor (Bilinear)",
    "crossavor_concat": "Crossavor (Concat)",
}

ARM_SHORT: Dict[str, str] = {
    "crossavor_cross_attn": "Cross-Attn",
    "crossavor_gated": "Gated/FiLM",
    "crossavor_bilinear": "Bilinear",
    "crossavor_concat": "Concat",
}

MAIN_BASELINE_SPECS = [
    ("pep_taste_predictor", "Pep-Taste-Predictor", "final_*"),
    ("fart_finetuned", "FART (Fine-Tuned)", "."),
]

ALL_BASELINE_SPECS = [
    ("pep_taste_predictor", "Pep-Taste-Predictor", "final_*"),
    ("fart_finetuned", "FART (Fine-Tuned)", "."),
]

MODEL_COLORS: Dict[str, str] = {
    "arm": "#1B4965",
    "Pep-Taste-Predictor": "#A66B3D",
    "FART (Fine-Tuned)": "#DB7093",
}


def _clip_probs(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def fit_nested_oof_platt(y_train: np.ndarray, oof_probs: np.ndarray, folds: np.ndarray) -> np.ndarray:
    po = _clip_probs(oof_probs)
    lo = np.log(po / (1.0 - po))
    cal = np.zeros_like(po, dtype=np.float64)
    for f in range(5):
        trn, val = folds != f, folds == f
        for j in range(5):
            lr = LogisticRegression(C=1e4, solver="lbfgs")
            lr.fit(lo[trn, j : j + 1], y_train[trn, j])
            cal[val, j] = lr.predict_proba(lo[val, j : j + 1])[:, 1]
    return cal


def fit_train_platt_apply_test(y_train: np.ndarray, oof_probs: np.ndarray, test_probs: np.ndarray) -> np.ndarray:
    po = _clip_probs(oof_probs)
    pt = _clip_probs(test_probs)
    lo = np.log(po / (1.0 - po))
    lt = np.log(pt / (1.0 - pt))
    cal = np.zeros_like(pt, dtype=np.float64)
    for j in range(5):
        lr = LogisticRegression(C=1e4, solver="lbfgs")
        lr.fit(lo[:, j : j + 1], y_train[:, j])
        cal[:, j] = lr.predict_proba(lt[:, j : j + 1])[:, 1]
    return cal


def compute_ece(y_true_1d: np.ndarray, y_prob_1d: np.ndarray, n_bins: int = 8) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_1d)
    for i in range(n_bins):
        m = (y_prob_1d >= bins[i]) & (y_prob_1d < bins[i + 1] if i < n_bins - 1 else y_prob_1d <= bins[i + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true_1d[m].mean()) - float(y_prob_1d[m].mean()))
    return float(ece)


def compute_topk_precision(y_true_1d: np.ndarray, y_prob_1d: np.ndarray, frac: float = 0.10) -> float:
    k = max(1, int(round(len(y_true_1d) * frac)))
    idx = np.argsort(-y_prob_1d)[:k]
    return float(y_true_1d[idx].mean())


def _per_taste_threshold_stats(y_true: np.ndarray, preds: np.ndarray) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for j, t in enumerate(TASTES):
        yt = y_true[:, j].astype(int)
        yh = preds[:, j].astype(int)
        mcc = float(matthews_corrcoef(yt, yh)) if len(np.unique(yh)) > 1 else 0.0
        f1 = float(f1_score(yt, yh, zero_division=0))
        prec = float(precision_score(yt, yh, zero_division=0))
        rec = float(recall_score(yt, yh, zero_division=0))
        tn = float(np.sum((yt == 0) & (yh == 0)))
        fp = float(np.sum((yt == 0) & (yh == 1)))
        fn = float(np.sum((yt == 1) & (yh == 0)))
        tp = float(np.sum((yt == 1) & (yh == 1)))
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        bal = float(balanced_accuracy_score(yt, yh))
        n = float(len(yt))
        out[t] = {
            "mcc": mcc, "f1": f1, "precision": prec, "recall": rec,
            "specificity": spec, "bal_acc": bal,
            "tp_rate": tp / n, "fp_rate": fp / n, "fn_rate": fn / n, "tn_rate": tn / n,
        }
    return out


def compute_full_metrics(
    y_true: np.ndarray,
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    preds_05_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    pr = _clip_probs(probs_raw)
    pc = _clip_probs(probs_cal)
    preds_05 = (pr >= 0.50).astype(int) if preds_05_override is None else preds_05_override.astype(int)
    pred_cal05 = (pc >= 0.50).astype(int)
    has_pos = y_true.sum(axis=1) > 0

    pt_05 = _per_taste_threshold_stats(y_true, preds_05)

    pt: Dict[str, Dict[str, float]] = {}
    for j, t in enumerate(TASTES):
        yt = y_true[:, j].astype(int)
        yp_r, yp_c = pr[:, j], pc[:, j]
        pt[t] = {
            **pt_05[t],
            "auprc": float(average_precision_score(yt, yp_r)),
            "auroc": float(roc_auc_score(yt, yp_r)),
            "brier_raw": float(brier_score_loss(yt, yp_r)),
            "brier_cal": float(brier_score_loss(yt, yp_c)),
            "logloss_raw": float(log_loss(yt, yp_r, labels=[0, 1])),
            "logloss_cal": float(log_loss(yt, yp_c, labels=[0, 1])),
            "ece_raw": compute_ece(yt, yp_r),
            "ece_cal": compute_ece(yt, yp_c),
            "p_top10": compute_topk_precision(yt, yp_r, 0.10),
        }

    return {
        "auprc": float(np.mean([pt[t]["auprc"] for t in TASTES])),
        "auroc": float(np.mean([pt[t]["auroc"] for t in TASTES])),
        "mcc_05": float(np.mean([pt_05[t]["mcc"] for t in TASTES])),
        "macro_f1_05": float(np.mean([pt_05[t]["f1"] for t in TASTES])),
        "bal_acc_05": float(np.mean([pt_05[t]["bal_acc"] for t in TASTES])),
        "mcc": float(np.mean([pt_05[t]["mcc"] for t in TASTES])),
        "macro_f1": float(np.mean([pt_05[t]["f1"] for t in TASTES])),
        "micro_f1": float(f1_score(y_true, preds_05, average="micro", zero_division=0)),
        "bal_acc": float(np.mean([pt_05[t]["bal_acc"] for t in TASTES])),
        "precision": float(np.mean([pt_05[t]["precision"] for t in TASTES])),
        "recall": float(np.mean([pt_05[t]["recall"] for t in TASTES])),
        "specificity": float(np.mean([pt_05[t]["specificity"] for t in TASTES])),
        "p_top10": float(np.mean([pt[t]["p_top10"] for t in TASTES])),
        "lrap_cal": float(label_ranking_average_precision_score(y_true[has_pos], pc[has_pos])),
        "exact_cal": float(accuracy_score(y_true, pred_cal05)),
        "jaccard_cal": float(jaccard_score(y_true, pred_cal05, average="samples", zero_division=0)),
        "hamming_cal": float(hamming_loss(y_true, pred_cal05)),
        "brier_raw": float(np.mean([pt[t]["brier_raw"] for t in TASTES])),
        "brier_cal": float(np.mean([pt[t]["brier_cal"] for t in TASTES])),
        "logloss_raw": float(np.mean([pt[t]["logloss_raw"] for t in TASTES])),
        "logloss_cal": float(np.mean([pt[t]["logloss_cal"] for t in TASTES])),
        "ece_raw": float(np.mean([pt[t]["ece_raw"] for t in TASTES])),
        "ece_cal": float(np.mean([pt[t]["ece_cal"] for t in TASTES])),
        "per_taste": pt,
        "per_taste_05": pt_05,
    }


def _fast_ap(yt: np.ndarray, ys: np.ndarray) -> float:
    pos = float(yt.sum())
    if pos <= 0.0:
        return 0.0
    if pos >= len(yt):
        return 1.0
    order = np.argsort(-ys, kind="mergesort")
    ys_s, yt_s = ys[order], yt[order]
    distinct = np.where(np.diff(ys_s))[0]
    thr_idx = np.r_[distinct, len(yt_s) - 1]
    tps = np.cumsum(yt_s)[thr_idx]
    fps = (1 + thr_idx) - tps
    prec = tps / (tps + fps)
    rec = tps / pos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def _fast_auc(yt: np.ndarray, ys: np.ndarray) -> float:
    n_pos = float(yt.sum())
    n_neg = float(len(yt) - n_pos)
    if n_pos <= 0.0 or n_neg <= 0.0:
        return 0.5
    ranks = stats.rankdata(ys, method="average")
    return float((float(ranks[yt == 1].sum()) - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def _mcc_f1_ba_single(yj: np.ndarray, hj: np.ndarray) -> Tuple[float, float, float]:
    tp = float(np.sum((yj == 1) & (hj == 1)))
    tn = float(np.sum((yj == 0) & (hj == 0)))
    fp = float(np.sum((yj == 0) & (hj == 1)))
    fn = float(np.sum((yj == 1) & (hj == 0)))
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0.0 else 0.0
    f1_den = 2.0 * tp + fp + fn
    f1 = (2.0 * tp / f1_den) if f1_den > 0.0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0.0 else 0.0
    return mcc, f1, 0.5 * (tpr + tnr)


def eval_multi_metric_series(
    y_true: np.ndarray,
    probs: np.ndarray,
    preds_05: np.ndarray,
    index_sets: List[np.ndarray],
) -> Dict[str, np.ndarray]:
    n_b = len(index_sets)
    keys = ("auprc", "auroc", "mcc_05", "mcc", "macro_f1", "bal_acc")
    out = {k: np.empty(n_b, dtype=np.float64) for k in keys}
    yt_int = y_true.astype(np.int8)
    ht_int = preds_05.astype(np.int8)
    h05_int = (probs >= 0.50).astype(np.int8)
    for b, idx in enumerate(index_sets):
        yb, pb, htb, h05b = yt_int[idx], probs[idx], ht_int[idx], h05_int[idx]
        s_ap = s_auc = s_m05 = s_mcc = s_f1 = s_ba = 0.0
        valid = 0
        for j in range(5):
            yj = yb[:, j]
            p_cnt = int(yj.sum())
            if p_cnt == 0 or p_cnt == len(yj):
                continue
            s_ap += _fast_ap(yj, pb[:, j])
            s_auc += _fast_auc(yj, pb[:, j])
            m05, _, _ = _mcc_f1_ba_single(yj, h05b[:, j])
            mcc, f1, ba = _mcc_f1_ba_single(yj, htb[:, j])
            s_m05 += m05
            s_mcc += mcc
            s_f1 += f1
            s_ba += ba
            valid += 1
        if valid > 0:
            out["auprc"][b] = s_ap / valid
            out["auroc"][b] = s_auc / valid
            out["mcc_05"][b] = s_m05 / valid
            out["mcc"][b] = s_mcc / valid
            out["macro_f1"][b] = s_f1 / valid
            out["bal_acc"][b] = s_ba / valid
        else:
            for k in keys:
                out[k][b] = np.nan
    return out


def bca_ci_and_p(diff: np.ndarray, d_obs: float, jack: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float]:
    diff = diff[np.isfinite(diff)]
    n_b = len(diff)
    if n_b == 0 or float(np.std(diff)) < 1e-12:
        return float(d_obs), float(d_obs), (1.0 if abs(d_obs) < 1e-12 else 0.0)
    prop_less = (float(np.sum(diff < d_obs)) + 0.5 * float(np.sum(diff == d_obs)) + 0.5) / (n_b + 1.0)
    z0 = float(stats.norm.ppf(np.clip(prop_less, 0.5 / (n_b + 1.0), 1.0 - 0.5 / (n_b + 1.0))))
    jv = jack[np.isfinite(jack)]
    if len(jv) >= 3:
        jd = float(np.mean(jv)) - jv
        denom = 6.0 * (float(np.sum(jd ** 2)) ** 1.5)
        acc = float(np.clip(np.sum(jd ** 3) / denom, -0.25, 0.25)) if denom > 1e-15 else 0.0
    else:
        acc = 0.0

    def _adj_q(z_q: float) -> float:
        d = 1.0 - acc * (z0 + z_q)
        if abs(d) < 1e-6:
            d = 1e-6 if d >= 0.0 else -1e-6
        return float(stats.norm.cdf(z0 + (z0 + z_q) / d))

    q_lo = float(np.clip(_adj_q(float(stats.norm.ppf(alpha / 2.0))), 0.0, 1.0))
    q_hi = float(np.clip(_adj_q(float(stats.norm.ppf(1.0 - alpha / 2.0))), 0.0, 1.0))
    lo, hi = float(np.percentile(diff, 100.0 * q_lo)), float(np.percentile(diff, 100.0 * q_hi))

    prop_zero = (float(np.sum(diff < 0.0)) + 0.5 * float(np.sum(diff == 0.0)) + 0.5) / (n_b + 1.0)
    z_zero = float(stats.norm.ppf(np.clip(prop_zero, 0.5 / (n_b + 1.0), 1.0 - 0.5 / (n_b + 1.0))))
    u = z_zero - z0
    d_inv = 1.0 + acc * u
    if abs(d_inv) < 1e-6:
        d_inv = 1e-6 if d_inv >= 0.0 else -1e-6
    p_one = float(stats.norm.cdf((u / d_inv) - z0))
    p_two = float(min(1.0, max(2.0 / (n_b + 1.0), 2.0 * min(p_one, 1.0 - p_one))))
    return lo, hi, p_two


def _fmt_p(p: float) -> str:
    if p < 0.0001:
        return "p<0.0001"
    if p < 0.001:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


def _style_ctx():
    return cns.settings.context(
        font_family="sans-serif",
        font_sans_serif=("DejaVu Sans", "Arial", "Helvetica"),
        title_fontsize=8.2,
        title_fontweight="bold",
        legend_fontsize=6.1,
        axes_linewidth=0.65,
        savefig_dpi=300,
        savefig_transparent=False,
        savefig_pad_inches=0.06,
        panel_margin_right=14,
        panel_margin_bottom=14,
        panel_pad_left=4,
        panel_pad_top=4,
    )


def _save_png(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cns.savefig(path, fig=fig, dpi=300, transparent=False, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _plot_per_taste_quad(
    arm_disp: str,
    arm_short: str,
    arm_data: Dict[str, Any],
    entry_map: Dict[str, Dict[str, Any]],
    comp_models: List[str],
    comp_colors: List[str],
    pt_key: str,
    thr_tag: str,
    out_path: Path,
) -> None:
    pt_mcc_rows, pt_f1_rows = [], []
    for m_nm in comp_models:
        for t in TASTES:
            pt_mcc_rows.append({"Taste": t.capitalize(), "Model": m_nm, "MCC": entry_map[m_nm]["test"][pt_key][t]["mcc"]})
            pt_f1_rows.append({"Taste": t.capitalize(), "Model": m_nm, "F1": entry_map[m_nm]["test"][pt_key][t]["f1"]})
    df_pt_mcc = pd.DataFrame(pt_mcc_rows)
    df_pt_f1 = pd.DataFrame(pt_f1_rows)

    prs_rows = []
    for t in TASTES:
        d = arm_data["test"][pt_key][t]
        prs_rows.append({"Taste": t.capitalize(), "Metric": "Precision", "Value": d["precision"]})
        prs_rows.append({"Taste": t.capitalize(), "Metric": "Recall (Sens.)", "Value": d["recall"]})
        prs_rows.append({"Taste": t.capitalize(), "Metric": "Specificity", "Value": d["specificity"]})
        prs_rows.append({"Taste": t.capitalize(), "Metric": "Balanced Acc.", "Value": d["bal_acc"]})
    df_prs = pd.DataFrame(prs_rows)

    with _style_ctx():
        mp = cns.multipanel(max_width=235, unit="mm")

        ax_a = mp.panel("A", width=84, height=52, margin_right=14)
        cns.barplot(
            data=df_pt_mcc, x="Taste", y="MCC", hue="Model",
            order=[t.capitalize() for t in TASTES], hue_order=comp_models,
            palette=comp_colors, add_tip=False, ax=ax_a,
        )
        ax_a.axhline(0.0, color="#64748B", lw=0.7)
        ax_a.set_ylim(-0.05, 0.78)
        ax_a.set_xlabel("")
        ax_a.set_ylabel(f"MCC ({thr_tag})")
        ax_a.set_title(f"Per-Taste Held-Out Test MCC ({thr_tag}) — {arm_short}", pad=6)
        ax_a.grid(axis="y", linestyle="--", alpha=0.3)
        ax_a.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=5.5)

        ax_b = mp.panel("B", width=84, height=52)
        cns.barplot(
            data=df_pt_f1, x="Taste", y="F1", hue="Model",
            order=[t.capitalize() for t in TASTES], hue_order=comp_models,
            palette=comp_colors, add_tip=False, ax=ax_b,
        )
        ax_b.set_ylim(0.0, 0.94)
        ax_b.set_xlabel("")
        ax_b.set_ylabel(f"F1 Score ({thr_tag})")
        ax_b.set_title(f"Per-Taste Held-Out Test F1 ({thr_tag}) — {arm_short}", pad=6)
        ax_b.grid(axis="y", linestyle="--", alpha=0.3)
        if ax_b.get_legend() is not None:
            ax_b.get_legend().remove()

        mp.newline()

        ax_c = mp.panel("C", width=84, height=52, margin_right=14)
        cns.barplot(
            data=df_prs, x="Taste", y="Value", hue="Metric",
            order=[t.capitalize() for t in TASTES],
            hue_order=["Precision", "Recall (Sens.)", "Specificity", "Balanced Acc."],
            palette=["#1B4965", "#A66B3D", "#78A9C5", "#96B33D"],
            add_tip=False, ax=ax_c,
        )
        ax_c.set_ylim(0.0, 1.12)
        ax_c.set_xlabel("")
        ax_c.set_ylabel(f"Score ({thr_tag})")
        ax_c.set_title(f"{arm_short} Per-Taste Operating Profile ({thr_tag})", pad=6)
        ax_c.grid(axis="y", linestyle="--", alpha=0.3)
        ax_c.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=5.2, ncol=2)

        ax_d = mp.panel("D", width=84, height=52)
        x = np.arange(5)
        tp_v = np.array([arm_data["test"][pt_key][t]["tp_rate"] for t in TASTES]) * 100.0
        tn_v = np.array([arm_data["test"][pt_key][t]["tn_rate"] for t in TASTES]) * 100.0
        fp_v = np.array([arm_data["test"][pt_key][t]["fp_rate"] for t in TASTES]) * 100.0
        fn_v = np.array([arm_data["test"][pt_key][t]["fn_rate"] for t in TASTES]) * 100.0
        ax_d.bar(x, tp_v, width=0.58, color="#1B4965", label="True Positive (TP)")
        ax_d.bar(x, tn_v, bottom=tp_v, width=0.58, color="#78A9C5", label="True Negative (TN)")
        ax_d.bar(x, fp_v, bottom=tp_v + tn_v, width=0.58, color="#E09F3E", label="False Positive (FP)")
        ax_d.bar(x, fn_v, bottom=tp_v + tn_v + fp_v, width=0.58, color="#DB7093", label="False Negative (FN)")
        for i in range(5):
            acc_pct = tp_v[i] + tn_v[i]
            ax_d.text(i, 102.0, f"Acc {acc_pct:.0f}%", ha="center", va="bottom", fontsize=5.6, color="#0F172A", fontweight="bold")
        ax_d.set_xticks(x)
        ax_d.set_xticklabels([t.capitalize() for t in TASTES], fontsize=6.6)
        ax_d.set_ylim(0.0, 130.0)
        ax_d.set_ylabel("Share of Test Peptides (%)")
        ax_d.set_title(f"{arm_short} Confusion Breakdown ({thr_tag}, N = 166)", pad=6)
        ax_d.grid(axis="y", linestyle="--", alpha=0.25)
        ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", fontsize=5.1, ncol=2)

        _save_png(plt.gcf(), out_path)


def generate_arm_suite(
    arm_key: str,
    arm_data: Dict[str, Any],
    all_baselines: Dict[str, Dict[str, Any]],
    main_base_names: List[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    arm_boot: Dict[str, np.ndarray],
    arm_jack: Dict[str, np.ndarray],
    base_boot: Dict[str, Dict[str, np.ndarray]],
    base_jack: Dict[str, Dict[str, np.ndarray]],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_disp = ARM_DISPLAY.get(arm_key, arm_key)
    arm_short = ARM_SHORT.get(arm_key, arm_key)

    main_entries: List[Tuple[str, Dict[str, Any]]] = [(arm_disp, arm_data)] + [
        (nm, all_baselines[nm]) for nm in main_base_names
    ]
    all_entries: List[Tuple[str, Dict[str, Any]]] = [(arm_disp, arm_data)] + [
        (nm, all_baselines[nm]) for nm in all_baselines
    ]
    entry_map = dict(all_entries)

    metric_keys_csv = [
        "auprc", "auroc", "mcc_05", "macro_f1_05", "bal_acc_05",
        "mcc", "macro_f1", "micro_f1", "bal_acc",
        "precision", "recall", "specificity", "p_top10",
        "lrap_cal", "exact_cal", "jaccard_cal", "hamming_cal",
        "brier_raw", "brier_cal", "logloss_raw", "logloss_cal", "ece_raw", "ece_cal",
    ]

    def _dump_csv(entries_list: List[Tuple[str, Dict[str, Any]]], path: Path) -> None:
        rows = []
        for nm, obj in entries_list:
            for split_lbl, mdict in [("5-Fold CV", obj["cv"]), ("Held-Out Test", obj["test"])]:
                row = {"Model": nm, "Split": split_lbl}
                for mk in metric_keys_csv:
                    row[mk] = round(float(mdict[mk]), 4)
                rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)

    _dump_csv(main_entries, out_dir / "metrics_summary.csv")
    _dump_csv(all_entries, out_dir / "metrics_summary_all_baselines.csv")

    comp_models = [arm_disp] + main_base_names
    comp_colors = [MODEL_COLORS["arm"]] + [MODEL_COLORS[nm] for nm in main_base_names]

    hm_specs = [
        ("auprc", "AUPRC\n↑", True),
        ("auroc", "AUROC\n↑", True),
        ("mcc_05", "MCC\n↑", True),
        ("macro_f1", "Mac-F1\n↑", True),
        ("micro_f1", "Mic-F1\n↑", True),
        ("bal_acc", "BalAcc\n↑", True),
        ("exact_cal", "Exact*\n↑", True),
        ("jaccard_cal", "Jacc*\n↑", True),
        ("hamming_cal", "Hamm*\n↓", False),
        ("brier_cal", "Brier*\n↓", False),
    ]

    def _build_hm(split_key: str):
        raw = np.array([[obj[split_key][k] for k, _, _ in hm_specs] for _, obj in main_entries], dtype=np.float64)
        norm = np.zeros_like(raw)
        best_i = []
        for j, (_, _, hi) in enumerate(hm_specs):
            col = raw[:, j]
            span = max(1e-12, float(col.max() - col.min()))
            norm[:, j] = ((col - col.min()) / span) if hi else ((col.max() - col) / span)
            best_i.append(int(np.argmax(col)) if hi else int(np.argmin(col)))
        return raw, norm, best_i

    raw_te, norm_te, best_te = _build_hm("test")
    raw_cv, norm_cv, best_cv = _build_hm("cv")
    row_labels = [nm for nm, _ in main_entries]

    bar7_metrics = [
        ("mcc_05", "MCC"), ("macro_f1", "Mac-F1"),
        ("micro_f1", "Mic-F1"), ("bal_acc", "BalAcc"), ("exact_cal", "Exact*"), ("lrap_cal", "LRAP*"),
    ]
    b7_rows = []
    for m_nm in comp_models:
        for mk, mlbl in bar7_metrics:
            b7_rows.append({"Metric": mlbl, "Model": m_nm, "Score": entry_map[m_nm]["test"][mk]})
    df_b7 = pd.DataFrame(b7_rows)

    mm_specs = [
        ("auprc", "Macro-AUPRC"),
        ("auroc", "Macro-AUROC"),
        ("mcc_05", "Macro-MCC"),
        ("macro_f1", "Macro-F1"),
        ("bal_acc", "Balanced Acc."),
    ]
    mm_rows = []
    for base_nm in main_base_names:
        for mk, mlbl in mm_specs:
            d_obs = arm_data["test"][mk] - all_baselines[base_nm]["test"][mk]
            lo, hi, pv = bca_ci_and_p(
                arm_boot[mk] - base_boot[base_nm][mk],
                d_obs,
                arm_jack[mk] - base_jack[base_nm][mk],
            )
            mm_rows.append({
                "Metric": mlbl, "Baseline": f"vs. {base_nm}",
                "Delta": d_obs, "CI_Low": lo, "CI_High": hi, "p_val": pv,
            })
    df_mm = pd.DataFrame(mm_rows)

    hm_h = max(36, 11.5 * len(row_labels))
    with _style_ctx():
        mp = cns.multipanel(max_width=250, unit="mm")

        ax_a = mp.panel("A", width=102, height=hm_h, margin_right=12)
        ax_a.imshow(norm_te, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax_a.set_xticks(range(len(hm_specs)))
        ax_a.set_xticklabels([lbl for _, lbl, _ in hm_specs], fontsize=5.3)
        ax_a.set_yticks(range(len(row_labels)))
        ax_a.set_yticklabels(row_labels, fontsize=6.3)
        ax_a.axhline(0.5, color="#0F172A", lw=0.95)
        for i in range(raw_te.shape[0]):
            for j in range(raw_te.shape[1]):
                txt_col = "white" if norm_te[i, j] > 0.62 else "#0F172A"
                ax_a.text(
                    j, i, f"{raw_te[i, j]:.3f}", ha="center", va="center",
                    fontsize=5.3, fontweight="bold" if i == best_te[j] else "normal", color=txt_col,
                )
        ax_a.set_title(f"{arm_short} — 11-Metric Held-Out Test (N = 166)", pad=6)

        ax_b = mp.panel("B", width=102, height=hm_h)
        im_b = ax_b.imshow(norm_cv, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax_b.set_xticks(range(len(hm_specs)))
        ax_b.set_xticklabels([lbl for _, lbl, _ in hm_specs], fontsize=5.3)
        ax_b.set_yticks(range(len(row_labels)))
        ax_b.set_yticklabels([])
        ax_b.axhline(0.5, color="#0F172A", lw=0.95)
        for i in range(raw_cv.shape[0]):
            for j in range(raw_cv.shape[1]):
                txt_col = "white" if norm_cv[i, j] > 0.62 else "#0F172A"
                ax_b.text(
                    j, i, f"{raw_cv[i, j]:.3f}", ha="center", va="center",
                    fontsize=5.3, fontweight="bold" if i == best_cv[j] else "normal", color=txt_col,
                )
        cbar = plt.colorbar(im_b, ax=ax_b, fraction=0.032, pad=0.02)
        cbar.set_ticks([0.0, 0.5, 1.0])
        cbar.set_ticklabels(["Worst", "Mid", "Best"])
        cbar.ax.tick_params(labelsize=5.4)
        ax_b.set_title(f"{arm_short} — 11-Metric 5-Fold CV (N = 947)", pad=6)

        mp.newline()

        ax_c = mp.panel("C", width=104, height=58, margin_right=18)
        cns.barplot(
            data=df_b7, x="Metric", y="Score", hue="Model",
            order=[lbl for _, lbl in bar7_metrics], hue_order=comp_models,
            palette=comp_colors, add_tip=False, ax=ax_c,
        )
        ax_c.set_ylim(0.0, 1.04)
        ax_c.set_xlabel("")
        ax_c.set_ylabel("Held-Out Test Score")
        ax_c.set_title("Beyond AUPRC/AUROC: 7 Test Metrics (N = 166)", pad=6)
        ax_c.grid(axis="y", linestyle="--", alpha=0.3)
        ax_c.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=5.5)

        ax_d = mp.panel("D", width=94, height=58)
        ax_d.axvline(0.0, color="#DC2626", ls="--", lw=0.9, zorder=1)
        y_base = np.arange(len(mm_specs))
        b_list = [f"vs. {nm}" for nm in main_base_names]
        n_b = len(b_list)
        offs = np.linspace(-0.18, 0.18, n_b) if n_b > 1 else [0.0]
        mk_pool = ["o", "s", "^", "D", "v"]
        hi_x = float(df_mm["CI_High"].max())
        lo_x = min(-0.04, float(df_mm["CI_Low"].min()) - 0.01)
        span_x = max(0.14, hi_x - lo_x)
        txt_x = hi_x + 0.04 * span_x
        for idx_b, (base_nm, b_lbl) in enumerate(zip(main_base_names, b_list)):
            sub = df_mm[df_mm["Baseline"] == b_lbl].reset_index(drop=True)
            ys = y_base + offs[idx_b]
            col_b = MODEL_COLORS[base_nm]
            xerr_lo = np.maximum(0.0, sub["Delta"].values - sub["CI_Low"].values)
            xerr_hi = np.maximum(0.0, sub["CI_High"].values - sub["Delta"].values)
            ax_d.errorbar(
                sub["Delta"].values, ys, xerr=[xerr_lo, xerr_hi],
                fmt=mk_pool[idx_b % len(mk_pool)], markersize=3.8, lw=1.2, capsize=2.2,
                color=col_b, label=b_lbl, zorder=4,
            )
            for yi, row in zip(ys, sub.itertuples()):
                ax_d.text(
                    txt_x, yi, f"{row.Delta:+.3f} ({_fmt_p(row.p_val)})",
                    va="center", ha="left", fontsize=5.0, color=col_b,
                )
        ax_d.set_yticks(y_base)
        ax_d.set_yticklabels([lbl for _, lbl in mm_specs], fontsize=6.0)
        ax_d.set_ylim(len(mm_specs) + 0.45, -0.55)
        ax_d.set_xlim(lo_x, hi_x + 0.68 * span_x)
        ax_d.set_xlabel(f"Δ Held-Out Test ({arm_short} − Baseline)")
        ax_d.set_title("Multi-Metric Paired Gain (131 Clusters, 95% BCa CI)", pad=6)
        ax_d.grid(axis="x", linestyle="--", alpha=0.3)
        ax_d.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=5.3)

        _save_png(plt.gcf(), out_dir / "fig1_multi_metric_leaderboard.png")

    _plot_per_taste_quad(
        arm_disp, arm_short, arm_data, entry_map, comp_models, comp_colors,
        pt_key="per_taste_05", thr_tag="0.50 cutoff",
        out_path=out_dir / "fig2_per_taste_multi_metric.png",
    )

    oof_raw = arm_data["oof_raw"]
    te_raw = arm_data["test_raw"]
    te_cal = arm_data["test_cal"]

    with _style_ctx():
        mp = cns.multipanel(max_width=235, unit="mm")

        ax_a = mp.panel("A", width=84, height=54, margin_right=14)
        pr_handles = []
        for j, t in enumerate(TASTES):
            col = TASTE_COLORS[t]
            p_te, r_te, _ = precision_recall_curve(y_test[:, j], te_raw[:, j])
            ap_te = average_precision_score(y_test[:, j], te_raw[:, j])
            p_cv, r_cv, _ = precision_recall_curve(y_train[:, j], oof_raw[:, j])
            ap_cv = average_precision_score(y_train[:, j], oof_raw[:, j])
            ax_a.step(r_te, p_te, where="post", color=col, lw=1.45, ls="-")
            ax_a.step(r_cv, p_cv, where="post", color=col, lw=0.95, ls="--", alpha=0.68)
            pr_handles.append(mlines.Line2D([], [], color=col, lw=1.45, label=f"{t.capitalize()}: Te {ap_te:.2f} / CV {ap_cv:.2f}"))
        pr_handles.append(mlines.Line2D([], [], color="#334155", lw=1.1, ls="-", label="Solid = Test | Dashed = CV"))
        ax_a.set_xlim(0.0, 1.02)
        ax_a.set_ylim(0.0, 1.04)
        ax_a.set_xlabel("Recall")
        ax_a.set_ylabel("Precision")
        ax_a.set_title(f"{arm_short} Precision-Recall Curves", pad=6)
        ax_a.grid(True, linestyle="--", alpha=0.25)
        ax_a.legend(handles=pr_handles, loc="lower left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", fontsize=5.3)

        ax_b = mp.panel("B", width=84, height=54)
        ax_b.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=0.9)
        roc_handles = []
        for j, t in enumerate(TASTES):
            col = TASTE_COLORS[t]
            f_te, t_te, _ = roc_curve(y_test[:, j], te_raw[:, j])
            auc_te = roc_auc_score(y_test[:, j], te_raw[:, j])
            f_cv, t_cv, _ = roc_curve(y_train[:, j], oof_raw[:, j])
            auc_cv = roc_auc_score(y_train[:, j], oof_raw[:, j])
            ax_b.plot(f_te, t_te, color=col, lw=1.45, ls="-")
            ax_b.plot(f_cv, t_cv, color=col, lw=0.95, ls="--", alpha=0.68)
            roc_handles.append(mlines.Line2D([], [], color=col, lw=1.45, label=f"{t.capitalize()}: Te {auc_te:.2f} / CV {auc_cv:.2f}"))
        roc_handles.append(mlines.Line2D([], [], color="#334155", lw=1.1, ls="-", label="Solid = Test | Dashed = CV"))
        ax_b.set_xlim(-0.02, 1.02)
        ax_b.set_ylim(-0.02, 1.04)
        ax_b.set_xlabel("False Positive Rate")
        ax_b.set_ylabel("True Positive Rate")
        ax_b.set_title(f"{arm_short} ROC Curves", pad=6)
        ax_b.grid(True, linestyle="--", alpha=0.25)
        ax_b.legend(handles=roc_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", fontsize=5.3)

        mp.newline()

        ax_c = mp.panel("C", width=84, height=54, margin_right=14)
        ax_c.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=1.0, label="Perfect calibration")
        y_flat = y_test.reshape(-1)
        bins = np.linspace(0.0, 1.0, 9)
        cal_specs = [
            (f"{arm_short} (Platt*)", te_cal, "#1B4965", "-", arm_data["test"]["brier_cal"], arm_data["test"]["ece_cal"]),
            (f"{arm_short} (raw)", te_raw, "#1B4965", "--", arm_data["test"]["brier_raw"], arm_data["test"]["ece_raw"]),
        ]
        for base_nm in main_base_names:
            cal_specs.append((
                base_nm, all_baselines[base_nm]["test_raw"], MODEL_COLORS[base_nm], "-",
                all_baselines[base_nm]["test"]["brier_raw"], all_baselines[base_nm]["test"]["ece_raw"],
            ))
        for lbl, arr, col, ls, br, ec in cal_specs:
            pf = _clip_probs(arr).reshape(-1)
            xs, ys = [], []
            for bi in range(len(bins) - 1):
                m = (pf >= bins[bi]) & (pf < bins[bi + 1] if bi < len(bins) - 2 else pf <= bins[bi + 1])
                if m.sum() >= 5:
                    xs.append(float(pf[m].mean()))
                    ys.append(float(y_flat[m].mean()))
            ax_c.plot(xs, ys, marker="o", markersize=3.2, lw=1.35, ls=ls, color=col, label=f"{lbl} (Brier {br:.3f}, ECE {ec:.3f})")
        ax_c.set_xlim(-0.02, 1.02)
        ax_c.set_ylim(-0.02, 1.02)
        ax_c.set_xlabel("Mean Predicted Probability")
        ax_c.set_ylabel("Observed Positive Fraction")
        ax_c.set_title("Held-Out Test Probability Calibration", pad=6)
        ax_c.grid(True, linestyle="--", alpha=0.25)
        ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=5.0)

        ax_d = mp.panel("D", width=84, height=54)
        grid = np.linspace(0.10, 0.85, 31)
        m_mcc, m_f1, m_ba, m_acc = [], [], [], []
        for th in grid:
            pred = (te_cal >= th).astype(int)
            m_mcc.append(np.mean([matthews_corrcoef(y_test[:, j], pred[:, j]) if len(np.unique(pred[:, j])) > 1 else 0.0 for j in range(5)]))
            m_f1.append(np.mean([f1_score(y_test[:, j], pred[:, j], zero_division=0) for j in range(5)]))
            m_ba.append(np.mean([balanced_accuracy_score(y_test[:, j], pred[:, j]) for j in range(5)]))
            m_acc.append(1.0 - hamming_loss(y_test, pred))
        ax_d.plot(grid, m_acc, lw=1.5, color="#78A9C5", label="1 − Hamming Loss (Acc.)")
        ax_d.plot(grid, m_ba, lw=1.5, color="#96B33D", label="Balanced Accuracy")
        ax_d.plot(grid, m_f1, lw=1.5, color="#A66B3D", label="Macro-F1")
        ax_d.plot(grid, m_mcc, lw=1.6, color="#1B4965", label="Macro-MCC")
        ax_d.axvline(0.50, color="#475569", ls=":", lw=0.9, label="Default Bayes thr = 0.50")
        ax_d.set_xlim(0.08, 0.87)
        ax_d.set_ylim(0.0, 0.94)
        ax_d.set_xlabel("Decision Threshold on Calibrated Probabilities*")
        ax_d.set_ylabel("Held-Out Test Score")
        ax_d.set_title(f"{arm_short} Threshold Operating Trade-Offs (Test)", pad=6)
        ax_d.grid(True, linestyle="--", alpha=0.25)
        ax_d.legend(loc="lower center", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=5.1, ncol=2)

        _save_png(plt.gcf(), out_dir / "fig3_curves_and_calibration.png")

    trials_df = arm_data["trials"].sort_values("trial_number").copy()
    hp_imp = arm_data["hp_importances"]
    imp_df = pd.DataFrame([{"HP": k, "Importance": float(v)} for k, v in sorted(hp_imp.items(), key=lambda kv: -kv[1])[:10]])

    clf_specs = [
        ("macro_f1", "Δ Macro-F1 (@tn)"),
        ("mcc", "Δ MCC (@tn)"),
        ("mcc_05", "Δ MCC (@0.50)"),
        ("bal_acc", "Δ Bal. Acc. (@tn)"),
    ]
    boot_rows = []
    for base_nm in main_base_names:
        for mk, mlbl in clf_specs:
            d_obs = arm_data["test"][mk] - all_baselines[base_nm]["test"][mk]
            lo, hi, pv = bca_ci_and_p(
                arm_boot[mk] - base_boot[base_nm][mk],
                d_obs,
                arm_jack[mk] - base_jack[base_nm][mk],
            )
            boot_rows.append({"Comparator": f"vs. {base_nm}", "Metric": mlbl, "Delta": d_obs, "CI_Low": lo, "CI_High": hi, "p_val": pv})
    df_boot = pd.DataFrame(boot_rows)

    with _style_ctx():
        mp = cns.multipanel(max_width=235, unit="mm")

        ax_a = mp.panel("A", width=92, height=56, margin_right=14)
        metric_col = "cv_macro_auprc" if "cv_macro_auprc" in trials_df.columns else "macro_auprc"
        n_trials_tot = int(len(trials_df))
        if "hp_lora_mode" in trials_df.columns:
            lora_cols = {"none": "#1B4965", "mol_only": "#A66B3D", "pep_and_mol": "#DB7093"}
            lora_lbls = {"none": "LoRA: none", "mol_only": "LoRA: mol_only", "pep_and_mol": "LoRA: pep_and_mol"}
            for lm in ("none", "mol_only", "pep_and_mol"):
                sub = trials_df[trials_df["hp_lora_mode"] == lm]
                if len(sub):
                    ax_a.scatter(sub["trial_number"], sub[metric_col], s=10, alpha=0.65, color=lora_cols[lm], edgecolors="none", label=f"{lora_lbls[lm]} (n={len(sub)})", zorder=3)
            tpe_start = 40
        else:
            ax_a.scatter(trials_df["trial_number"], trials_df[metric_col], s=13, alpha=0.72, color="#DB7093", edgecolors="none", label=f"1-seed trials (n={n_trials_tot})", zorder=3)
            tpe_start = 15
        ax_a.plot(trials_df["trial_number"], trials_df[metric_col].cummax(), color="#0F172A", lw=1.4, label="Best 1-seed", zorder=5)
        ax_a.axvline(tpe_start, color="#64748B", ls=":", lw=0.9)
        y_hi_tr = max(float(trials_df[metric_col].max()), float(arm_data["cv"]["auprc"])) + 0.006
        y_lo_tr = max(0.500, float(trials_df[metric_col].quantile(0.05)) - 0.008)
        ax_a.text(tpe_start + 1.5, y_hi_tr - 0.0015, f"TPE starts (T#{tpe_start})", fontsize=5.5, color="#475569", va="top")
        n_seeds_lbl = arm_data.get("n_seeds", 5)
        ax_a.axhline(arm_data["cv"]["auprc"], color="#1B4965", ls="--", lw=1.0, label=f"{n_seeds_lbl}-seed CV ({arm_data['cv']['auprc']:.4f})")
        ax_a.set_xlim(float(trials_df["trial_number"].min()) - 2, float(trials_df["trial_number"].max()) + 2)
        ax_a.set_ylim(y_lo_tr, y_hi_tr)
        ax_a.set_xlabel("Optuna Trial")
        ax_a.set_ylabel("5-Fold CV Macro-AUPRC")
        ax_a.set_title(f"{arm_short} {n_trials_tot}-Trial Optuna Trajectory", pad=6)
        ax_a.grid(True, linestyle="--", alpha=0.25)
        ax_a.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=5.1, ncol=2)

        ax_b = mp.panel("B", width=68, height=56)
        if not imp_df.empty:
            y_imp = np.arange(len(imp_df))
            ax_b.hlines(y_imp, 0.0, imp_df["Importance"].values, color="#94A3B8", lw=1.4, zorder=2)
            ax_b.scatter(imp_df["Importance"].values, y_imp, color="#1B4965", s=26, zorder=4)
            ax_b.set_yticks(y_imp)
            ax_b.set_yticklabels(imp_df["HP"].tolist(), fontsize=6.0)
            ax_b.invert_yaxis()
            ax_b.set_xlim(0.0, float(imp_df["Importance"].max()) * 1.18)
            ax_b.set_xlabel("Relative fANOVA Importance")
            ax_b.set_title(f"{arm_short} Top-10 HP Importances", pad=6)
            ax_b.grid(axis="x", linestyle="--", alpha=0.25)

        mp.newline()

        ax_c = mp.panel("C", width=174, height=50)
        ax_c.axvline(0.0, color="#DC2626", ls="--", lw=0.95, zorder=1)
        y_pos = np.arange(len(main_base_names))
        off_c = {"Δ Macro-F1 (@tn)": -0.24, "Δ MCC (@tn)": -0.08, "Δ MCC (@0.50)": +0.08, "Δ Bal. Acc. (@tn)": +0.24}
        col_c = {"Δ Macro-F1 (@tn)": "#1B4965", "Δ MCC (@tn)": "#A66B3D", "Δ MCC (@0.50)": "#DB7093", "Δ Bal. Acc. (@tn)": "#96B33D"}
        mk_c = {"Δ Macro-F1 (@tn)": "o", "Δ MCC (@tn)": "s", "Δ MCC (@0.50)": "^", "Δ Bal. Acc. (@tn)": "D"}
        hi_c = float(df_boot["CI_High"].max())
        lo_c = min(-0.06, float(df_boot["CI_Low"].min()) - 0.015)
        span_c = max(0.16, hi_c - lo_c)
        txt_c = hi_c + 0.03 * span_c
        for _, mlbl in clf_specs:
            sub = df_boot[df_boot["Metric"] == mlbl].reset_index(drop=True)
            ys = y_pos + off_c[mlbl]
            xerr_lo = np.maximum(0.0, sub["Delta"].values - sub["CI_Low"].values)
            xerr_hi = np.maximum(0.0, sub["CI_High"].values - sub["Delta"].values)
            ax_c.errorbar(
                sub["Delta"].values, ys, xerr=[xerr_lo, xerr_hi],
                fmt=mk_c[mlbl], markersize=4.0, lw=1.25, capsize=2.3,
                color=col_c[mlbl], label=mlbl, zorder=4,
            )
            for yi, row in zip(ys, sub.itertuples()):
                ax_c.text(
                    txt_c, yi, f"{mlbl.replace('Δ ', '')}: {row.Delta:+.3f} ({_fmt_p(row.p_val)})",
                    va="center", ha="left", fontsize=5.2, color=col_c[mlbl],
                )
        ax_c.set_yticks(y_pos)
        ax_c.set_yticklabels([f"vs. {nm}" for nm in main_base_names], fontsize=6.5)
        ax_c.set_ylim(len(main_base_names) - 0.25, -0.55)
        ax_c.set_xlim(lo_c, hi_c + 0.62 * span_c)
        ax_c.set_xlabel(f"Held-Out Test Paired Gain ({arm_short} − Baseline, 95% BCa CI)")
        ax_c.set_title(f"{arm_short} Paired Cluster-Bootstrap Gains vs. Domain Baselines (4 Classification Metrics)", pad=6)
        ax_c.grid(axis="x", linestyle="--", alpha=0.3)
        ax_c.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=5.3, ncol=2)

        _save_png(plt.gcf(), out_dir / "fig4_training_and_bootstrap_audit.png")


def main():
    parser = argparse.ArgumentParser(description="Generate per-arm multi-metric cnsplots figure folders.")
    parser.add_argument("--results_root", type=str, default="results")
    parser.add_argument("--figures_root", type=str, default="report/figures")
    parser.add_argument("--n_bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results_root = PROJECT_ROOT / args.results_root
    figures_root = PROJECT_ROOT / args.figures_root

    train_df = pd.read_csv(PROJECT_ROOT / "datasets" / "train.csv")
    test_df = pd.read_csv(PROJECT_ROOT / "datasets" / "test.csv")
    y_train = train_df[TASTES].values.astype(int)
    folds = train_df["fold"].values.astype(int)
    train_ids = train_df["peptide_id"].values.astype(str)
    y_test = test_df[TASTES].values.astype(int)
    test_ids = test_df["peptide_id"].values.astype(str)
    test_clusters = test_df["cluster_id"].values

    bm = json.loads((results_root / "full_benchmark.json").read_text(encoding="utf-8"))

    rng = np.random.default_rng(args.seed)
    uniq_c = np.unique(test_clusters)
    c2idx = {c: np.where(test_clusters == c)[0] for c in uniq_c}
    boot_idx = [np.concatenate([c2idx[c] for c in rng.choice(uniq_c, size=len(uniq_c), replace=True)]) for _ in range(args.n_bootstrap)]
    jack_idx = [np.where(test_clusters != c)[0] for c in uniq_c]

    active_specs = MAIN_BASELINE_SPECS
    main_base_names = [disp for _, disp, _ in active_specs]

    print(f"Loading baselines (main plot: {main_base_names}; B={args.n_bootstrap:,}, {len(uniq_c)} clusters)...", flush=True)
    all_baselines: Dict[str, Dict[str, Any]] = {}
    base_boot: Dict[str, Dict[str, np.ndarray]] = {}
    base_jack: Dict[str, Dict[str, np.ndarray]] = {}
    for key, disp, glob_pat in ALL_BASELINE_SPECS:
        broot = results_root / "baselines" / key
        run_dir = broot if glob_pat == "." else sorted(broot.glob(glob_pat))[-1]
        oof_df = pd.read_csv(run_dir / "oof_predictions.csv").set_index("peptide_id").loc[train_ids].reset_index()
        te_df = pd.read_csv(run_dir / "test_predictions.csv").set_index("peptide_id").loc[test_ids].reset_index()
        oof_raw = oof_df[[f"prob_{t}" for t in TASTES]].values.astype(np.float64)
        te_raw = te_df[[f"prob_{t}" for t in TASTES]].values.astype(np.float64)
        oof_cal = fit_nested_oof_platt(y_train, oof_raw, folds)
        te_cal = fit_train_platt_apply_test(y_train, oof_raw, te_raw)
        cv_preds = (oof_raw >= 0.50).astype(int)
        te_preds = (te_raw >= 0.50).astype(int)
        all_baselines[disp] = {
            "oof_raw": oof_raw, "test_raw": te_raw, "oof_cal": oof_cal, "test_cal": te_cal,
            "cv": compute_full_metrics(y_train, oof_raw, oof_cal, cv_preds),
            "test": compute_full_metrics(y_test, te_raw, te_cal, te_preds),
        }
        if disp in main_base_names:
            base_boot[disp] = eval_multi_metric_series(y_test, te_raw, te_preds, boot_idx)
            base_jack[disp] = eval_multi_metric_series(y_test, te_raw, te_preds, jack_idx)

    arms = ["crossavor_cross_attn", "crossavor_gated", "crossavor_bilinear", "crossavor_concat"]
    for arm in arms:
        adir = results_root / arm
        if not (adir / "results.json").exists():
            adir = results_root / "ablations" / arm
        if not (adir / "results.json").exists() or not (adir / "test_probs.npy").exists():
            print(f"  [SKIP] {arm}: missing results.json or test_probs.npy", flush=True)
            continue
        res = json.loads((adir / "results.json").read_text(encoding="utf-8"))
        oof_raw = np.load(adir / "oof_probs.npy").astype(np.float64)
        te_raw = np.load(adir / "test_probs.npy").astype(np.float64)
        oof_cal = fit_nested_oof_platt(y_train, oof_raw, folds)
        te_cal = fit_train_platt_apply_test(y_train, oof_raw, te_raw)
        cv_preds = (oof_raw >= 0.50).astype(int)
        te_preds = (te_raw >= 0.50).astype(int)

        df_tr_arm = pd.read_csv(adir / "all_trials.csv")
        hp_imp = res.get("hp_importances_fanova") or res.get("hyperparameter_importances") or {}
        if not hp_imp and len(df_tr_arm) >= 10:
            target_col = "cv_score_seed42" if "cv_score_seed42" in df_tr_arm.columns else ("cv_macro_auprc" if "cv_macro_auprc" in df_tr_arm.columns else "macro_auprc")
            skip_cols = {"trial_number", "cv_score_seed42", "macro_auprc", "cv_macro_auprc", "macro_auroc", "macro_mcc_thr05", "salty_mcc_thr05", "salty_pred_prev", "novel_f14_score", "novel_f14_auprc", "novel_f14_mcc05", "runtime_sec", "worker_id", "host"}
            hp_cols = [c for c in df_tr_arm.columns if c not in skip_cols and pd.api.types.is_numeric_dtype(df_tr_arm[c]) and df_tr_arm[c].nunique() > 1]
            if hp_cols:
                from sklearn.ensemble import RandomForestRegressor
                rf = RandomForestRegressor(n_estimators=200, random_state=42)
                rf.fit(df_tr_arm[hp_cols].values, df_tr_arm[target_col].values)
                hp_imp = {c: float(v) for c, v in zip(hp_cols, rf.feature_importances_)}

        arm_data = {
            "oof_raw": oof_raw, "test_raw": te_raw, "oof_cal": oof_cal, "test_cal": te_cal,
            "cv": compute_full_metrics(y_train, oof_raw, oof_cal, cv_preds),
            "test": compute_full_metrics(y_test, te_raw, te_cal, te_preds),
            "trials": df_tr_arm,
            "hp_importances": hp_imp,
            "n_seeds": len(res.get("final_seeds", [42, 142, 242, 342, 442])),
        }
        arm_boot = eval_multi_metric_series(y_test, te_raw, te_preds, boot_idx)
        arm_jack = eval_multi_metric_series(y_test, te_raw, te_preds, jack_idx)

        arm_out = figures_root / arm
        generate_arm_suite(arm, arm_data, all_baselines, main_base_names, y_train, y_test, arm_boot, arm_jack, base_boot, base_jack, arm_out)
        print(f"  [DONE] {arm} -> {arm_out} (4 PNGs + 2 CSVs)", flush=True)

    print("\nAll per-arm figure folders regenerated cleanly.")


if __name__ == "__main__":
    main()
