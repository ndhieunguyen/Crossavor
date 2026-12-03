"""
src/reporting/performance_figures.py
Performance and Ablation Figure Suite (cnsplots)

Generates paired 5-Fold CV and Held-Out Test multi-panel figures (300-DPI
opaque-white PNG):
  1. fig1_benchmark_leaderboard:
       Crossavor vs. baselines (Macro-AUPRC, Macro-AUROC, Macro-MCC, and BCa
       paired cluster-bootstrap Delta Test AUPRC forest plot).
  2. fig2_per_taste_performance:
       Per-taste AUPRC bars and Crossavor per-taste PR and ROC curves.
  3. fig3_ablation_analysis:
       Completed ablation arms and fusion-variant comparison.
  4. fig4_generalization_and_efficiency:
       5-Fold CV vs. Held-Out Test generalization scatter, parameter efficiency,
       and per-taste delta heatmap.
  5. fig5_optuna_and_diagnostics:
       Optuna best-so-far CV trajectories, fANOVA importance, and gate weights.
"""

import json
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
    label_ranking_average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.models.crossavor import TASTES


TASTE_COLORS: Dict[str, str] = {
    "bitter": "#51443E",
    "umami": "#A66B3D",
    "sweet": "#DB7093",
    "sour": "#96B33D",
    "salty": "#78A9C5",
}

SPLIT_COLORS: Dict[str, str] = {
    "5-Fold CV": "#64748B",
    "Held-Out Test": "#1B4965",
}

MODEL_PALETTE: Dict[str, str] = {
    "Crossavor (Main)": "#1B4965",
    "Pep-Taste-Predictor": "#A66B3D",
    "FART (Fine-Tuned)": "#DB7093",
    "Prevalence": "#CBD5E1",
}

BASELINE_SHORT_NAMES: Dict[str, str] = {
    "pep_taste_predictor": "Pep-Taste-Predictor",
    "fart_finetuned": "FART (Fine-Tuned)",
    "trivial_prevalence": "Prevalence",
}

EXP_DISPLAY_NAMES: Dict[str, str] = {
    "crossavor_main": "Crossavor (Main)",
    "crossavor_concat": "Crossavor (Concat)",
    "crossavor_gated": "Crossavor (Gated/FiLM)",
    "crossavor_bilinear": "Crossavor (Bilinear)",
    "crossavor_cross_attn": "Crossavor (Cross-Attn)",
    "abl_no_pep": "w/o ESM-2",
    "abl_no_mol": "w/o ChemBERTa",
    "abl_no_bio": "w/o Bio16",
    "abl_pep_only": "ESM-2 Only",
    "abl_mol_only": "ChemBERTa Only",
    "abl_bio_only": "Bio16 Only",
}

EXP_CANONICAL_ORDER: List[str] = [
    "crossavor_main",
    "crossavor_cross_attn",
    "crossavor_gated",
    "crossavor_bilinear",
    "crossavor_concat",
    "abl_no_pep",
    "abl_no_mol",
    "abl_no_bio",
    "abl_mol_only",
    "abl_pep_only",
    "abl_bio_only",
]

CATEGORY_LABELS: Dict[str, str] = {
    "0_Main": "Main",
    "0_Fusion_Main": "Fusion Variant",
    "1_Modality": "Modality",
    "2_Regularization": "Regularization",
    "3_Backbones": "Backbones",
}


def _resolve_exp_dir(results_root: Path, key: str) -> Path:
    direct = results_root / key
    if direct.exists():
        return direct
    abl = results_root / "ablations" / key
    return abl if abl.exists() else direct


def _select_main_record(exp_records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Select crossavor_main if present, otherwise the highest 5-Fold CV composite-score fusion variant."""
    for r in exp_records:
        if r["experiment"] == "crossavor_main":
            return r
    fusion_recs = [r for r in exp_records if str(r["experiment"]).startswith("crossavor_")]
    pool = fusion_recs if fusion_recs else exp_records
    if not pool:
        return None
    return max(pool, key=lambda r: float(r["cv_metrics"].get("composite_ap_mcc05", r["cv_metrics"]["macro_auprc"])))


def _register_custom_palettes() -> None:
    """Register project palettes once per Python process."""
    custom = {
        "CrossavorSplits": [SPLIT_COLORS["5-Fold CV"], SPLIT_COLORS["Held-Out Test"]],
        "CrossavorTastes": [TASTE_COLORS[t] for t in TASTES],
        "CrossavorModels": [
            MODEL_PALETTE["Crossavor (Main)"],
            MODEL_PALETTE["Pep-Taste-Predictor"],
            MODEL_PALETTE["FART (Fine-Tuned)"],
        ],
        "CrossavorGates": ["#A66B3D", "#78A9C5"],
        "CrossavorMonoNavy": ["#1B4965"],
    }
    for pname, cols in custom.items():
        try:
            cns.register_palette(pname, cols)
        except ValueError:
            pass


def _disp_exp(exp_name: str) -> str:
    return EXP_DISPLAY_NAMES.get(exp_name, exp_name)


def _fmt_p_short(p: Optional[float]) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.0001:
        return "p<0.0001"
    if p < 0.001:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


def _ytick_label_positions(ax: plt.Axes) -> Dict[str, float]:
    """Map exact rendered y-tick text labels to their actual y-axis data coordinates."""
    return {lbl.get_text(): float(y) for y, lbl in zip(ax.get_yticks(), ax.get_yticklabels())}


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> List[Path]:
    """Export 300-DPI opaque-white PNG only (no SVG)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    cns.savefig(png_path, fig=fig, dpi=300, transparent=False, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return [png_path]


def _style_context():
    return cns.settings.context(
        font_family="sans-serif",
        font_sans_serif=("DejaVu Sans", "Arial", "Helvetica"),
        title_fontsize=8.5,
        title_fontweight="bold",
        legend_fontsize=6.6,
        axes_linewidth=0.65,
        savefig_dpi=300,
        savefig_transparent=False,
        savefig_pad_inches=0.06,
        panel_margin_right=12,
        panel_margin_bottom=14,
        panel_pad_left=4,
        panel_pad_top=4,
    )


def make_fig1_benchmark_leaderboard(
    main_rec: Dict[str, Any],
    baselines: Dict[str, Dict[str, Any]],
    out_dir: Path,
) -> List[Path]:
    models: List[Dict[str, Any]] = []
    models.append({
        "key": "crossavor_main",
        "name": "Crossavor (Main)",
        "cv_ap": main_rec["cv_metrics"]["macro_auprc"],
        "te_ap": main_rec["test_metrics"]["macro_auprc"],
        "cv_auc": main_rec["cv_metrics"]["macro_auroc"],
        "te_auc": main_rec["test_metrics"]["macro_auroc"],
        "cv_mcc": main_rec["cv_metrics"]["macro_mcc_thr05"],
        "te_mcc": main_rec["test_metrics"]["macro_mcc_05"],
    })
    for bkey, b in baselines.items():
        models.append({
            "key": bkey,
            "name": BASELINE_SHORT_NAMES.get(bkey, b["display_name"]),
            "cv_ap": b["cv_metrics"]["macro_auprc"],
            "te_ap": b["test_metrics"]["macro_auprc"],
            "cv_auc": b["cv_metrics"]["macro_auroc"],
            "te_auc": b["test_metrics"]["macro_auroc"],
            "cv_mcc": b["cv_metrics"]["macro_mcc_05"],
            "te_mcc": b["test_metrics"]["macro_mcc_05"],
        })

    models.sort(key=lambda r: -r["te_ap"])
    model_order = [m["name"] for m in models]

    ap_rows, auc_rows, mcc_rows = [], [], []
    for m in models:
        ap_rows.append({"Model": m["name"], "Split": "5-Fold CV", "Score": m["cv_ap"]})
        ap_rows.append({"Model": m["name"], "Split": "Held-Out Test", "Score": m["te_ap"]})
        auc_rows.append({"Model": m["name"], "Split": "5-Fold CV", "Score": m["cv_auc"]})
        auc_rows.append({"Model": m["name"], "Split": "Held-Out Test", "Score": m["te_auc"]})
        if m["key"] != "trivial_prevalence":
            mcc_rows.append({"Model": m["name"], "Split": "5-Fold CV", "MCC": m["cv_mcc"]})
            mcc_rows.append({"Model": m["name"], "Split": "Held-Out Test", "MCC": m["te_mcc"]})

    df_ap = pd.DataFrame(ap_rows)
    df_auc = pd.DataFrame(auc_rows)
    df_mcc = pd.DataFrame(mcc_rows)

    delta_rows = []
    pb_all = main_rec.get("paired_bootstrap", {})
    for m in models:
        if m["key"] == "crossavor_main":
            continue
        pb = pb_all.get(f"vs_{m['key']}")
        if pb is None:
            continue
        ap_d = pb["auprc"]
        delta_rows.append({
            "Comparator": f"vs. {m['name']}",
            "Delta": ap_d["delta_obs"],
            "CI_Low": ap_d["ci95"][0],
            "CI_High": ap_d["ci95"][1],
            "p_val": ap_d["p_two_sided"],
        })
    df_delta = pd.DataFrame(delta_rows)

    with _style_context():
        mp = cns.multipanel(max_width=205, unit="mm")

        ax_a = mp.panel("A", width=66, height=54, color_cycle="CrossavorSplits", margin_right=14)
        cns.dumbbellplot(
            data=df_ap, x="Score", y="Model", hue="Split",
            order=model_order, hue_order=["5-Fold CV", "Held-Out Test"],
            markersize=30, linewidth=1.6, ax=ax_a,
        )
        ax_a.invert_yaxis()
        ax_a.axvline(main_rec["test_metrics"]["macro_auprc"], color=SPLIT_COLORS["Held-Out Test"], ls=":", lw=0.85, alpha=0.65)
        ap_min = max(0.15, float(df_ap["Score"].min()) - 0.04)
        ap_max = min(0.88, float(df_ap["Score"].max()) + 0.12)
        ax_a.set_xlim(ap_min, ap_max)
        y_pos_a = _ytick_label_positions(ax_a)
        for m in models:
            y = y_pos_a[m["name"]]
            x_hi = max(m["cv_ap"], m["te_ap"])
            ax_a.text(x_hi + 0.012, y, f"{m['te_ap']:.3f}", va="center", ha="left", fontsize=6.4,
                      fontweight="bold" if m["key"] == "crossavor_main" else "normal", color="#0F172A")
        ax_a.set_title("Macro-AUPRC (5-Fold CV vs. Test)", pad=6)
        ax_a.set_xlabel("Macro-AUPRC")
        ax_a.set_ylabel("")
        ax_a.grid(axis="x", linestyle="--", alpha=0.3)
        ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.2)

        ax_b = mp.panel("B", width=66, height=54, color_cycle="CrossavorSplits")
        cns.dumbbellplot(
            data=df_auc, x="Score", y="Model", hue="Split",
            order=model_order, hue_order=["5-Fold CV", "Held-Out Test"],
            markersize=30, linewidth=1.6, ax=ax_b,
        )
        ax_b.invert_yaxis()
        ax_b.axvline(main_rec["test_metrics"]["macro_auroc"], color=SPLIT_COLORS["Held-Out Test"], ls=":", lw=0.85, alpha=0.65)
        auc_min = max(0.30, float(df_auc["Score"].min()) - 0.04)
        auc_max = min(0.96, float(df_auc["Score"].max()) + 0.11)
        ax_b.set_xlim(auc_min, auc_max)
        y_pos_b = _ytick_label_positions(ax_b)
        for m in models:
            y = y_pos_b[m["name"]]
            x_hi = max(m["cv_auc"], m["te_auc"])
            ax_b.text(x_hi + 0.012, y, f"{m['te_auc']:.3f}", va="center", ha="left", fontsize=6.4,
                      fontweight="bold" if m["key"] == "crossavor_main" else "normal", color="#0F172A")
        ax_b.set_title("Macro-AUROC (5-Fold CV vs. Test)", pad=6)
        ax_b.set_xlabel("Macro-AUROC")
        ax_b.set_ylabel("")
        ax_b.set_yticklabels([])
        ax_b.grid(axis="x", linestyle="--", alpha=0.3)
        if ax_b.get_legend() is not None:
            ax_b.get_legend().remove()

        mp.newline()

        mcc_order = [m["name"] for m in models if m["key"] != "trivial_prevalence"]
        ax_c = mp.panel("C", width=70, height=52, color_cycle="CrossavorSplits", margin_right=14)
        cns.barplot(
            data=df_mcc, x="Model", y="MCC", hue="Split",
            order=mcc_order, hue_order=["5-Fold CV", "Held-Out Test"],
            add_tip=False, ax=ax_c,
        )
        ax_c.set_ylim(0.0, max(0.50, float(df_mcc["MCC"].max()) + 0.10))
        ax_c.set_title("Macro-MCC (CV vs. Test)", pad=6)
        ax_c.set_xlabel("")
        ax_c.set_ylabel("Macro-MCC (0.50 cutoff)")
        ax_c.tick_params(axis="x", rotation=26, labelsize=6.4)
        for lbl in ax_c.get_xticklabels():
            lbl.set_ha("right")
        ax_c.grid(axis="y", linestyle="--", alpha=0.3)
        ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.2)

        ax_d = mp.panel("D", width=66, height=52, color_cycle="CrossavorSplits")
        if not df_delta.empty:
            cns.forestplot(
                data=df_delta,
                label="Comparator",
                estimate="Delta",
                lower="CI_Low",
                upper="CI_High",
                order=df_delta["Comparator"].tolist(),
                reference=0.0,
                add_pvalue=False,
                xlabel="Crossavor − Baseline (Δ Test AUPRC)",
                ax=ax_d,
            )
            lo_x = min(-0.04, float(df_delta["CI_Low"].min()) - 0.02)
            hi_x = float(df_delta["CI_High"].max())
            span = max(0.12, hi_x - lo_x)
            col_x = hi_x + 0.04 * span
            ax_d.set_xlim(lo_x, hi_x + 0.56 * span)
            y_pos_d = _ytick_label_positions(ax_d)
            for _, row in df_delta.iterrows():
                y = y_pos_d[row["Comparator"]]
                ax_d.text(
                    col_x, y,
                    f"{row['Delta']:+.3f} ({_fmt_p_short(row['p_val'])})",
                    va="center", ha="left", fontsize=6.0, color="#0F172A",
                )
            ax_d.set_title("Paired Cluster-Bootstrap Gain (95% BCa CI)", pad=6)
            ax_d.grid(axis="x", linestyle="--", alpha=0.3)
        else:
            ax_d.text(0.5, 0.5, "No paired baseline bootstrap available", ha="center", va="center", fontsize=7)
            ax_d.axis("off")

        fig = plt.gcf()
        return _save_dual(fig, out_dir, "fig1_benchmark_leaderboard")


def make_fig2_per_taste_performance(
    main_rec: Dict[str, Any],
    baselines: Dict[str, Dict[str, Any]],
    y_train: np.ndarray,
    y_test: np.ndarray,
    main_oof_probs: Optional[np.ndarray],
    main_test_probs: Optional[np.ndarray],
    out_dir: Path,
) -> List[Path]:
    bar_models: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = [
        ("Crossavor (Main)", main_rec["cv_metrics"]["per_taste_auprc"], {t: main_rec["test_metrics"]["per_taste"][t]["auprc"] for t in TASTES})
    ]
    for bkey in ("pep_taste_predictor", "fart_finetuned"):
        if bkey in baselines:
            b = baselines[bkey]
            bar_models.append((
                BASELINE_SHORT_NAMES[bkey],
                {t: b["cv_metrics"]["per_taste"][t]["auprc"] for t in TASTES},
                {t: b["test_metrics"]["per_taste"][t]["auprc"] for t in TASTES},
            ))

    hue_order = [m[0] for m in bar_models]
    taste_labels = [t.capitalize() for t in TASTES]

    cv_rows, te_rows = [], []
    for mname, cv_pt, te_pt in bar_models:
        for t in TASTES:
            cv_rows.append({"Taste": t.capitalize(), "Model": mname, "AUPRC": float(cv_pt[t])})
            te_rows.append({"Taste": t.capitalize(), "Model": mname, "AUPRC": float(te_pt[t])})
    df_cv_pt = pd.DataFrame(cv_rows)
    df_te_pt = pd.DataFrame(te_rows)

    with _style_context():
        mp = cns.multipanel(max_width=205, unit="mm")

        ax_a = mp.panel("A", width=74, height=48, color_cycle="CrossavorModels", margin_right=10)
        cns.barplot(
            data=df_cv_pt, x="Taste", y="AUPRC", hue="Model",
            order=taste_labels, hue_order=hue_order, add_tip=False, ax=ax_a,
        )
        for j in range(5):
            prev = float(y_train[:, j].mean())
            ax_a.hlines(prev, j - 0.42, j + 0.42, colors="#475569", linestyles="--", linewidth=0.9, zorder=5)
        ax_a.set_ylim(0.0, 1.02)
        ax_a.set_title("Per-Taste AUPRC — 5-Fold CV (N = 947)", pad=6)
        ax_a.set_xlabel("")
        ax_a.set_ylabel("AUPRC")
        ax_a.grid(axis="y", linestyle="--", alpha=0.3)
        if ax_a.get_legend() is not None:
            ax_a.get_legend().remove()

        ax_b = mp.panel("B", width=74, height=48, color_cycle="CrossavorModels")
        cns.barplot(
            data=df_te_pt, x="Taste", y="AUPRC", hue="Model",
            order=taste_labels, hue_order=hue_order, add_tip=False, ax=ax_b,
        )
        for j in range(5):
            prev = float(y_test[:, j].mean())
            ax_b.hlines(prev, j - 0.42, j + 0.42, colors="#475569", linestyles="--", linewidth=0.9, zorder=5)
        ax_b.set_ylim(0.0, 1.02)
        ax_b.set_title("Per-Taste AUPRC — Held-Out Test (N = 166)", pad=6)
        ax_b.set_xlabel("")
        ax_b.set_ylabel("")
        ax_b.grid(axis="y", linestyle="--", alpha=0.3)
        cns.take_legend_out(title="Model (--- = prev.)", ax=ax_b)

        mp.newline()

        ax_c = mp.panel("C", width=74, height=54, color_cycle="CrossavorTastes", margin_right=10)
        if main_test_probs is not None:
            pr_handles = []
            for j, t in enumerate(TASTES):
                col = TASTE_COLORS[t]
                prec_te, rec_te, _ = precision_recall_curve(y_test[:, j], main_test_probs[:, j])
                ap_te = average_precision_score(y_test[:, j], main_test_probs[:, j])
                ax_c.step(rec_te, prec_te, where="post", color=col, lw=1.5, ls="-")
                ap_cv_str = ""
                if main_oof_probs is not None:
                    prec_cv, rec_cv, _ = precision_recall_curve(y_train[:, j], main_oof_probs[:, j])
                    ap_cv = average_precision_score(y_train[:, j], main_oof_probs[:, j])
                    ax_c.step(rec_cv, prec_cv, where="post", color=col, lw=1.0, ls="--", alpha=0.72)
                    ap_cv_str = f" / CV {ap_cv:.2f}"
                pr_handles.append(mlines.Line2D([], [], color=col, lw=1.5, label=f"{t.capitalize()}: Te {ap_te:.2f}{ap_cv_str}"))
            pr_handles.append(mlines.Line2D([], [], color="#334155", lw=1.2, ls="-", label="Solid = Test | Dashed = CV"))
            ax_c.set_xlim(0.0, 1.02)
            ax_c.set_ylim(0.0, 1.04)
            ax_c.set_xlabel("Recall")
            ax_c.set_ylabel("Precision")
            ax_c.set_title("Crossavor Precision-Recall Curves (CV & Test)", pad=6)
            ax_c.grid(True, linestyle="--", alpha=0.25)
            ax_c.legend(handles=pr_handles, loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=5.6)

        ax_d = mp.panel("D", width=74, height=54, color_cycle="CrossavorTastes")
        if main_test_probs is not None:
            ax_d.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=0.9)
            roc_handles = []
            for j, t in enumerate(TASTES):
                col = TASTE_COLORS[t]
                fpr_te, tpr_te, _ = roc_curve(y_test[:, j], main_test_probs[:, j])
                auc_te = roc_auc_score(y_test[:, j], main_test_probs[:, j])
                ax_d.plot(fpr_te, tpr_te, color=col, lw=1.5, ls="-")
                auc_cv_str = ""
                if main_oof_probs is not None:
                    fpr_cv, tpr_cv, _ = roc_curve(y_train[:, j], main_oof_probs[:, j])
                    auc_cv = roc_auc_score(y_train[:, j], main_oof_probs[:, j])
                    ax_d.plot(fpr_cv, tpr_cv, color=col, lw=1.0, ls="--", alpha=0.72)
                    auc_cv_str = f" / CV {auc_cv:.2f}"
                roc_handles.append(mlines.Line2D([], [], color=col, lw=1.5, label=f"{t.capitalize()}: Te {auc_te:.2f}{auc_cv_str}"))
            roc_handles.append(mlines.Line2D([], [], color="#334155", lw=1.2, ls="-", label="Solid = Test | Dashed = CV"))
            ax_d.set_xlim(-0.02, 1.02)
            ax_d.set_ylim(-0.02, 1.04)
            ax_d.set_xlabel("False Positive Rate")
            ax_d.set_ylabel("True Positive Rate")
            ax_d.set_title("Crossavor ROC Curves (CV & Test)", pad=6)
            ax_d.grid(True, linestyle="--", alpha=0.25)
            ax_d.legend(handles=roc_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", fontsize=5.6)

        fig = plt.gcf()
        return _save_dual(fig, out_dir, "fig2_per_taste_performance")


def make_fig3_ablation_analysis(
    exp_records: List[Dict[str, Any]],
    out_dir: Path,
) -> List[Path]:
    rec_map = {r["experiment"]: r for r in exp_records}
    ordered_keys = [k for k in EXP_CANONICAL_ORDER if k in rec_map] + [
        r["experiment"] for r in exp_records if r["experiment"] not in EXP_CANONICAL_ORDER
    ]
    ordered_recs = [rec_map[k] for k in ordered_keys]
    arm_labels = [_disp_exp(k) for k in ordered_keys]

    main_rec = _select_main_record(exp_records)
    main_key = main_rec["experiment"] if main_rec is not None else "crossavor_main"

    dumb_rows = []
    for r in ordered_recs:
        lbl = _disp_exp(r["experiment"])
        dumb_rows.append({"Arm": lbl, "Split": "5-Fold CV", "Score": r["cv_metrics"]["macro_auprc"]})
        dumb_rows.append({"Arm": lbl, "Split": "Held-Out Test", "Score": r["test_metrics"]["macro_auprc"]})
    df_dumb = pd.DataFrame(dumb_rows)

    forest_rows = []
    for r in ordered_recs:
        if r["experiment"] == main_key:
            continue
        pb = r.get("paired_bootstrap", {}).get("vs_crossavor_main")
        if pb is None:
            continue
        ap = pb["auprc"]
        forest_rows.append({
            "Arm": _disp_exp(r["experiment"]),
            "Delta": ap["delta_obs"],
            "CI_Low": ap["ci95"][0],
            "CI_High": ap["ci95"][1],
            "p_val": ap["p_two_sided"],
        })
    df_forest = pd.DataFrame(forest_rows)

    fusion_keys = [
        ("crossavor_cross_attn", "Token\nCross-Attn"),
        ("crossavor_gated", "Gated /\nFiLM"),
        ("crossavor_bilinear", "Low-Rank\nBilinear"),
        ("crossavor_concat", "Concat\n(Base)"),
    ]
    bb_rows, bb_order = [], []
    bb_title = "Peptide–Molecule Fusion Variants — 5-Fold CV vs. Held-Out Test"
    for k, short_lbl in fusion_keys:
        if k in rec_map:
            r = rec_map[k]
            bb_order.append(short_lbl)
            bb_rows.append({"Backbones": short_lbl, "Split": "5-Fold CV", "AUPRC": r["cv_metrics"]["macro_auprc"]})
            bb_rows.append({"Backbones": short_lbl, "Split": "Held-Out Test", "AUPRC": r["test_metrics"]["macro_auprc"]})
    df_bb = pd.DataFrame(bb_rows)

    panel_h = max(62, min(105, 6.0 * len(ordered_recs)))

    has_abls = any(str(r["experiment"]).startswith("abl_") for r in exp_records)
    panel_a_title = "Ablation Macro-AUPRC (CV vs. Test)" if has_abls else "Fusion Variants Macro-AUPRC (CV vs. Test)"
    panel_b_xlabel = "Δ Test Macro-AUPRC (Ablation − Main)" if has_abls else "Δ Test Macro-AUPRC (Variant − CV Best)"
    panel_b_title = "Paired Effect vs. Main (95% BCa CI)" if has_abls else "Paired Effect vs. CV Best (95% BCa CI)"

    with _style_context():
        mp = cns.multipanel(max_width=210, unit="mm")

        ax_a = mp.panel("A", width=60, height=panel_h, color_cycle="CrossavorSplits", margin_right=10)
        cns.dumbbellplot(
            data=df_dumb, x="Score", y="Arm", hue="Split",
            order=arm_labels, hue_order=["5-Fold CV", "Held-Out Test"],
            markersize=24, linewidth=1.4, ax=ax_a,
        )
        ax_a.invert_yaxis()
        if main_rec is not None:
            ax_a.axvline(main_rec["cv_metrics"]["macro_auprc"], color=SPLIT_COLORS["5-Fold CV"], ls="--", lw=0.8, alpha=0.6)
            ax_a.axvline(main_rec["test_metrics"]["macro_auprc"], color=SPLIT_COLORS["Held-Out Test"], ls=":", lw=0.9, alpha=0.75)
        y_pos_a = _ytick_label_positions(ax_a)
        prev_cat = None
        for r in ordered_recs:
            cat = CATEGORY_LABELS.get(r.get("category", ""), r.get("category", ""))
            y = y_pos_a[_disp_exp(r["experiment"])]
            if prev_cat is not None and cat != prev_cat:
                ax_a.axhline(y - 0.5, color="#E2E8F0", lw=0.8, ls="-", zorder=0)
            prev_cat = cat
        lo_s = max(0.45, float(df_dumb["Score"].min()) - 0.015)
        hi_s = min(0.75, float(df_dumb["Score"].max()) + 0.020)
        ax_a.set_xlim(lo_s, hi_s)
        ax_a.set_title(panel_a_title, pad=6)
        ax_a.set_xlabel("Macro-AUPRC")
        ax_a.set_ylabel("")
        ax_a.grid(axis="x", linestyle="--", alpha=0.3)
        ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8)

        ax_b = mp.panel("B", width=66, height=panel_h, color_cycle="CrossavorSplits")
        if not df_forest.empty:
            cns.forestplot(
                data=df_forest,
                label="Arm",
                estimate="Delta",
                lower="CI_Low",
                upper="CI_High",
                order=df_forest["Arm"].tolist(),
                reference=0.0,
                add_pvalue=False,
                xlabel=panel_b_xlabel,
                ax=ax_b,
            )
            lo_x = float(df_forest["CI_Low"].min()) - 0.015
            hi_x = max(0.030, float(df_forest["CI_High"].max()))
            span = max(0.10, hi_x - lo_x)
            col_x = hi_x + 0.04 * span
            ax_b.set_xlim(lo_x, hi_x + 0.56 * span)
            y_pos_b = _ytick_label_positions(ax_b)
            for _, row in df_forest.iterrows():
                y = y_pos_b[row["Arm"]]
                ax_b.text(
                    col_x, y,
                    f"{row['Delta']:+.3f} ({_fmt_p_short(row['p_val'])})",
                    va="center", ha="left", fontsize=5.7, color="#0F172A",
                )
            ax_b.set_title(panel_b_title, pad=6)
            ax_b.grid(axis="x", linestyle="--", alpha=0.3)
        else:
            ax_b.text(0.5, 0.5, "No ablation deltas available", ha="center", va="center", fontsize=7)
            ax_b.axis("off")

        if len(bb_order) >= 2:
            mp.newline()
            ax_c = mp.panel("C", width=148, height=40, color_cycle="CrossavorSplits")
            cns.barplot(
                data=df_bb, x="Backbones", y="AUPRC", hue="Split",
                order=bb_order, hue_order=["5-Fold CV", "Held-Out Test"],
                add_tip=False, ax=ax_c,
            )
            y_lo = max(0.45, float(df_bb["AUPRC"].min()) - 0.04)
            y_hi = min(0.75, float(df_bb["AUPRC"].max()) + 0.045)
            ax_c.set_ylim(y_lo, y_hi)
            for p in ax_c.patches:
                h = p.get_height()
                if h > 0:
                    ax_c.text(
                        p.get_x() + p.get_width() / 2.0, h + 0.004,
                        f"{h:.3f}", ha="center", va="bottom", fontsize=6.2, color="#0F172A",
                    )
            ax_c.set_title(bb_title, pad=6)
            ax_c.set_xlabel("")
            ax_c.set_ylabel("Macro-AUPRC")
            ax_c.grid(axis="y", linestyle="--", alpha=0.3)
            cns.take_legend_out(title="Split", ax=ax_c)

        fig = plt.gcf()
        return _save_dual(fig, out_dir, "fig3_ablation_analysis")


def make_fig4_generalization_and_efficiency(
    exp_records: List[Dict[str, Any]],
    baselines: Dict[str, Dict[str, Any]],
    out_dir: Path,
) -> List[Path]:
    rec_map = {r["experiment"]: r for r in exp_records}
    main_rec = _select_main_record(exp_records)
    main_key = main_rec["experiment"] if main_rec is not None else "crossavor_main"

    gen_rows = []
    for r in exp_records:
        grp = "Crossavor (Main)" if r["experiment"] == main_key else CATEGORY_LABELS.get(r.get("category", ""), "Ablation")
        gen_rows.append({
            "Name": _disp_exp(r["experiment"]),
            "Key": r["experiment"],
            "Group": grp,
            "CV": r["cv_metrics"]["macro_auprc"],
            "Test": r["test_metrics"]["macro_auprc"],
            "ParamsK": r["n_params"] / 1e3,
        })
    for bkey, b in baselines.items():
        if bkey == "trivial_prevalence":
            continue
        gen_rows.append({
            "Name": BASELINE_SHORT_NAMES.get(bkey, b["display_name"]),
            "Key": bkey,
            "Group": "Baseline",
            "CV": b["cv_metrics"]["macro_auprc"],
            "Test": b["test_metrics"]["macro_auprc"],
            "ParamsK": np.nan,
        })
    df_gen = pd.DataFrame(gen_rows)
    grp_order = [g for g in ["Crossavor (Main)", "Fusion Variant", "Modality", "Regularization", "Backbones", "Baseline"] if g in df_gen["Group"].values]

    df_eff = df_gen[df_gen["ParamsK"].notna()].copy()

    ordered_abls = [k for k in EXP_CANONICAL_ORDER if k in rec_map and k != main_key] + [
        r["experiment"] for r in exp_records if r["experiment"] not in EXP_CANONICAL_ORDER and r["experiment"] != main_key
    ]
    hm_data, hm_labels = [], []
    if main_rec is not None:
        m_pt = main_rec["test_metrics"]["per_taste"]
        for k in ordered_abls:
            r_pt = rec_map[k]["test_metrics"]["per_taste"]
            hm_data.append([r_pt[t]["auprc"] - m_pt[t]["auprc"] for t in TASTES])
            hm_labels.append(_disp_exp(k))
    hm_arr = np.asarray(hm_data, dtype=np.float64) if hm_data else np.zeros((0, 5))

    with _style_context():
        mp = cns.multipanel(max_width=205, unit="mm")

        ax_a = mp.panel("A", width=72, height=58, margin_right=16)
        cns.scatterplot(data=df_gen, x="CV", y="Test", hue="Group", hue_order=grp_order, s=26, ax=ax_a)
        lo_g = min(float(df_gen["CV"].min()), float(df_gen["Test"].min())) - 0.015
        hi_g = max(float(df_gen["CV"].max()), float(df_gen["Test"].max())) + 0.022
        ax_a.plot([lo_g, hi_g], [lo_g, hi_g], color="#94A3B8", ls="--", lw=0.9, zorder=0)
        ax_a.set_xlim(lo_g, hi_g)
        ax_a.set_ylim(lo_g, hi_g)
        if len(df_gen) >= 3:
            rho, p_rho = stats.spearmanr(df_gen["CV"], df_gen["Test"])
            ax_a.text(0.04, 0.94, f"Spearman ρ = {rho:.2f} ({_fmt_p_short(p_rho)})",
                      transform=ax_a.transAxes, fontsize=6.3, fontweight="bold", va="top", color="#0F172A")
        annot_offsets = {
            "crossavor_cross_attn": (8, 12),
            "crossavor_gated": (-62, 10),
            "crossavor_bilinear": (-66, -4),
            "crossavor_concat": (10, -14),
            "pep_taste_predictor": (6, -9),
            "fart_finetuned": (-6, 8),
            "abl_bio_only": (-6, -11),
            "abl_pep_only": (5, -8),
        }
        short_annot = {
            "crossavor_cross_attn": "Cross-Attn",
            "crossavor_gated": "Gated/FiLM",
            "crossavor_bilinear": "Bilinear",
            "crossavor_concat": "Concat",
        }
        if main_key in short_annot:
            short_annot[main_key] = f"{short_annot[main_key]} (CV Best)"
        halo = {"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.82}
        for _, row in df_gen[df_gen["Key"].isin(annot_offsets)].iterrows():
            dx, dy = annot_offsets[row["Key"]]
            lbl_txt = short_annot.get(row["Key"], row["Name"])
            use_arrow = str(row["Key"]).startswith("crossavor_")
            ax_a.annotate(
                lbl_txt, (row["CV"], row["Test"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=5.6, fontweight="bold" if row["Key"] == main_key else "normal",
                color="#0F172A", bbox=halo,
                arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#64748B", "shrinkA": 1, "shrinkB": 2} if use_arrow else None,
            )
        ax_a.set_xlim(lo_g, hi_g + 0.015)
        ax_a.set_ylim(lo_g, hi_g + 0.015)
        ax_a.set_title("CV-to-Test Generalization (All Models)", pad=6)
        ax_a.set_xlabel("5-Fold CV Macro-AUPRC")
        ax_a.set_ylabel("Held-Out Test Macro-AUPRC")
        ax_a.grid(True, linestyle="--", alpha=0.25)
        ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.5, ncol=2)

        ax_b = mp.panel("B", width=72, height=58, color_cycle="CrossavorSplits")
        if not df_eff.empty:
            for _, row in df_eff.iterrows():
                ax_b.plot([row["ParamsK"], row["ParamsK"]], [row["CV"], row["Test"]], color="#CBD5E1", lw=1.0, zorder=1)
            ax_b.scatter(df_eff["ParamsK"], df_eff["CV"], color=SPLIT_COLORS["5-Fold CV"], s=24, label="5-Fold CV", zorder=3)
            ax_b.scatter(df_eff["ParamsK"], df_eff["Test"], color=SPLIT_COLORS["Held-Out Test"], s=28, label="Held-Out Test", zorder=4)
            eff_offsets = {
                "crossavor_cross_attn": (-24, 7),
                "crossavor_bilinear": (7, -4),
                "crossavor_gated": (-18, 7),
                "crossavor_concat": (-32, 8),
            }
            for _, row in df_eff.iterrows():
                k = row["Key"]
                if k in eff_offsets:
                    dx, dy = eff_offsets[k]
                    lbl_e = short_annot.get(k, row["Name"])
                    ax_b.annotate(
                        lbl_e, (row["ParamsK"], row["Test"]),
                        xytext=(dx, dy), textcoords="offset points",
                        fontsize=5.6, fontweight="bold" if k == main_key else "normal",
                        color="#0F172A",
                    )
            if main_rec is not None:
                pk = main_rec["n_params"] / 1e3
                ax_b.scatter([pk], [main_rec["test_metrics"]["macro_auprc"]], color="#D97706", edgecolor="#0F172A", s=58, marker="*", zorder=6, label="CV Best")
            pk_lo = float(df_eff["ParamsK"].min())
            pk_hi = float(df_eff["ParamsK"].max())
            pk_pad = max(6.0, 0.16 * (pk_hi - pk_lo))
            ax_b.set_xlim(pk_lo - pk_pad, pk_hi + pk_pad)
            ax_b.set_ylim(float(df_eff["CV"].min()) - 0.004, float(df_eff["Test"].max()) + 0.005)
            ax_b.set_title("Parameter Efficiency (CV & Test)", pad=6)
            ax_b.set_xlabel("Trainable Parameters (×1,000)")
            ax_b.set_ylabel("Macro-AUPRC")
            ax_b.grid(True, linestyle="--", alpha=0.25)
            ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8)

        has_abls_hm = any(str(r["experiment"]).startswith("abl_") for r in exp_records)
        if hm_arr.size > 0:
            mp.newline()
            hm_h = max(48, min(92, 5.2 * len(hm_labels)))
            ax_c = mp.panel("C", width=154, height=hm_h)
            vmax = max(0.06, float(np.max(np.abs(hm_arr))))
            im = ax_c.imshow(hm_arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            ax_c.set_xticks(range(5))
            ax_c.set_xticklabels([t.capitalize() for t in TASTES], fontsize=7.2, fontweight="bold")
            ax_c.set_yticks(range(len(hm_labels)))
            ax_c.set_yticklabels(hm_labels, fontsize=6.4)
            for i in range(hm_arr.shape[0]):
                for j in range(hm_arr.shape[1]):
                    v = hm_arr[i, j]
                    txt_col = "white" if abs(v) > 0.55 * vmax else "#0F172A"
                    ax_c.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=5.8, color=txt_col,
                              fontweight="bold" if abs(v) >= 0.03 else "normal")
            cbar = plt.colorbar(im, ax=ax_c, fraction=0.028, pad=0.02)
            cbar.set_label("Δ Test AUPRC (Ablation − Main)" if has_abls_hm else "Δ Test AUPRC (Variant − CV Best)", fontsize=6.8)
            cbar.ax.tick_params(labelsize=6.2)
            ax_c.set_title(
                "Per-Taste Held-Out Test Ablation Deltas (vs. Crossavor Main)"
                if has_abls_hm else
                f"Per-Taste Held-Out Test Deltas (Fusion Variants vs. {_disp_exp(main_key)})",
                pad=6,
            )

        fig = plt.gcf()
        return _save_dual(fig, out_dir, "fig4_generalization_and_efficiency")


def make_fig5_optuna_and_diagnostics(
    results_root: Path,
    exp_records: List[Dict[str, Any]],
    out_dir: Path,
) -> List[Path]:
    rec_map = {r["experiment"]: r for r in exp_records}
    main_rec = _select_main_record(exp_records)
    main_key = main_rec["experiment"] if main_rec is not None else "crossavor_main"

    traj_keys = [
        ("crossavor_cross_attn", "#1B4965"),
        ("crossavor_gated", "#A66B3D"),
        ("crossavor_bilinear", "#DB7093"),
        ("crossavor_concat", "#78A9C5"),
        ("crossavor_main", "#1B4965"),
        ("abl_no_pep", "#DB7093"),
        ("abl_no_mol", "#78A9C5"),
        ("abl_no_bio", "#94A3B8"),
    ]
    traj_rows, traj_order, traj_palette = [], [], {}
    for k, col in traj_keys:
        if k not in rec_map:
            continue
        p_csv = _resolve_exp_dir(results_root, k) / "all_trials.csv"
        if not p_csv.exists():
            continue
        df_t = pd.read_csv(p_csv).sort_values("trial_number")
        metric_col = "cv_macro_auprc" if "cv_macro_auprc" in df_t.columns else "macro_auprc"
        best_so_far = df_t[metric_col].cummax().values
        lbl = _disp_exp(k)
        traj_order.append(lbl)
        traj_palette[lbl] = col
        offset = 0 if int(df_t["trial_number"].min()) >= 1 else 1
        for tr_num, best_val in zip(df_t["trial_number"].values, best_so_far):
            traj_rows.append({"Trial": int(tr_num) + offset, "Arm": lbl, "BestCV": float(best_val)})
    df_traj = pd.DataFrame(traj_rows)

    imp_df = pd.DataFrame()
    main_res_path = _resolve_exp_dir(results_root, main_key) / "results.json"
    if main_res_path.exists():
        main_json = json.loads(main_res_path.read_text(encoding="utf-8"))
        hp_imp = main_json.get("hp_importances_fanova") or main_json.get("hyperparameter_importances") or {}
        if not hp_imp:
            p_main_csv = main_res_path.parent / "all_trials.csv"
            if p_main_csv.exists():
                df_m = pd.read_csv(p_main_csv)
                target_col = "cv_score_seed42" if "cv_score_seed42" in df_m.columns else ("cv_macro_auprc" if "cv_macro_auprc" in df_m.columns else "macro_auprc")
                skip_cols = {"trial_number", "cv_score_seed42", "macro_auprc", "cv_macro_auprc", "macro_auroc", "macro_mcc_thr05", "salty_mcc_thr05", "salty_pred_prev", "novel_f14_score", "novel_f14_auprc", "novel_f14_mcc05", "runtime_sec", "worker_id", "host"}
                hp_cols = [c for c in df_m.columns if c not in skip_cols and pd.api.types.is_numeric_dtype(df_m[c]) and df_m[c].nunique() > 1]
                if len(df_m) >= 10 and hp_cols:
                    from sklearn.ensemble import RandomForestRegressor
                    rf = RandomForestRegressor(n_estimators=200, random_state=42)
                    rf.fit(df_m[hp_cols].values, df_m[target_col].values)
                    hp_imp = {c: float(v) for c, v in zip(hp_cols, rf.feature_importances_)}
        if hp_imp:
            imp_items = sorted(hp_imp.items(), key=lambda kv: -kv[1])[:10]
            imp_df = pd.DataFrame([{"HP": k, "Importance": float(v)} for k, v in imp_items])

    with _style_context():
        mp = cns.multipanel(max_width=210, unit="mm")

        ax_a = mp.panel("A", width=78, height=56, margin_right=14)
        if not df_traj.empty:
            cns.lineplot(
                data=df_traj, x="Trial", y="BestCV", hue="Arm",
                hue_order=traj_order, palette=traj_palette, errorbar=None, ax=ax_a,
            )
            main_disp_a = _disp_exp(main_key)
            for line in ax_a.get_lines():
                if line.get_color() == traj_palette.get(main_disp_a):
                    line.set_linewidth(2.2)
                    line.set_zorder(10)
            ax_a.set_title("Optuna Best-So-Far 5-Fold CV Convergence", pad=6)
            ax_a.set_xlabel("Optuna Trial")
            ax_a.set_ylabel("Best 5-Fold CV Macro-AUPRC")
            ax_a.grid(True, linestyle="--", alpha=0.25)
            ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.5)
        else:
            ax_a.text(0.5, 0.5, "No Optuna trial logs found", ha="center", va="center", fontsize=7)
            ax_a.axis("off")

        ax_b = mp.panel("B", width=56, height=56, color_cycle="CrossavorMonoNavy")
        if not imp_df.empty:
            cns.lollipopplot(
                data=imp_df, x="Importance", y="HP",
                order=imp_df["HP"].tolist(), markersize=24, linewidth=1.4, ax=ax_b,
            )
            ax_b.invert_yaxis()
            ax_b.set_title(f"fANOVA HP Importance ({_disp_exp(main_key)})", pad=6)
            ax_b.set_xlabel("Relative Importance")
            ax_b.set_ylabel("")
            ax_b.grid(axis="x", linestyle="--", alpha=0.25)
        else:
            ax_b.text(0.5, 0.5, "Requires >=10 Optuna trials\nfor fANOVA importance", ha="center", va="center", fontsize=7)
            ax_b.axis("off")

        fold_rows: List[Dict[str, Any]] = []
        arm_order: List[str] = []
        main_disp = _disp_exp(main_key)
        for k in EXP_CANONICAL_ORDER:
            if k not in rec_map:
                continue
            pf = rec_map[k]["cv_metrics"].get("fold_auprcs") or rec_map[k]["cv_metrics"].get("per_fold_auprc")
            if not pf:
                continue
            lbl = _disp_exp(k)
            arm_order.append(lbl)
            for f_idx, val in enumerate(pf):
                fold_rows.append({"Arm": lbl, "Fold": f"Fold {f_idx}", "AUPRC": float(val)})
        if fold_rows:
            df_folds = pd.DataFrame(fold_rows)
            mp.newline()
            ax_c = mp.panel("C", width=152, height=max(32, min(58, 7.5 * len(arm_order))), color_cycle="CrossavorMonoNavy")
            y_map = {lbl: idx for idx, lbl in enumerate(arm_order)}
            for lbl in arm_order:
                sub = df_folds[df_folds["Arm"] == lbl]["AUPRC"].values
                y_i = y_map[lbl]
                mean_v = float(np.mean(sub))
                sd_v = float(np.std(sub))
                col = "#1B4965" if lbl == main_disp else "#64748B"
                ax_c.plot([float(np.min(sub)), float(np.max(sub))], [y_i, y_i], color="#CBD5E1", lw=1.4, zorder=1)
                ax_c.scatter(sub, [y_i] * len(sub), color=col, alpha=0.72, s=18, zorder=3)
                ax_c.scatter([mean_v], [y_i], color="#D97706" if lbl == main_disp else "#0F172A",
                             marker="D", s=24, zorder=5)
                ax_c.text(
                    float(np.max(df_folds["AUPRC"])) + 0.008, y_i,
                    f"{mean_v:.3f} ± {sd_v:.3f}", va="center", ha="left", fontsize=5.6,
                    fontweight="bold" if lbl == main_disp else "normal", color="#0F172A",
                )
            ax_c.set_yticks(range(len(arm_order)))
            ax_c.set_yticklabels(arm_order, fontsize=6.4)
            ax_c.invert_yaxis()
            lo_f = float(df_folds["AUPRC"].min()) - 0.015
            hi_f = float(df_folds["AUPRC"].max())
            ax_c.set_xlim(lo_f, hi_f + 0.24 * max(0.10, hi_f - lo_f))
            ax_c.set_title("5-Fold CV Stability Across Core Arms (Individual Folds & Mean ± SD)", pad=6)
            ax_c.set_xlabel("Per-Fold Macro-AUPRC")
            ax_c.set_ylabel("")
            ax_c.grid(axis="x", linestyle="--", alpha=0.25)

        fig = plt.gcf()
        return _save_dual(fig, out_dir, "fig5_optuna_and_diagnostics")


def _ece_1d(yt: np.ndarray, yp: np.ndarray, n_bins: int = 8) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(yt))
    for i in range(n_bins):
        m = (yp >= bins[i]) & (yp < bins[i + 1] if i < n_bins - 1 else yp <= bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(yt[m].mean()) - float(yp[m].mean()))
    return float(ece)


def _fit_platt_train_apply_test(y_train: np.ndarray, oof_probs: np.ndarray, test_probs: np.ndarray) -> np.ndarray:
    po = np.clip(oof_probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    pt = np.clip(test_probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    lo = np.log(po / (1.0 - po))
    lt = np.log(pt / (1.0 - pt))
    cal = np.zeros_like(pt, dtype=np.float64)
    for j in range(5):
        lr = LogisticRegression(C=1e4, solver="lbfgs")
        lr.fit(lo[:, j : j + 1], y_train[:, j])
        cal[:, j] = lr.predict_proba(lt[:, j : j + 1])[:, 1]
    return cal


def make_fig6_all_variants_extended_metrics(
    results_root: Path,
    exp_records: List[Dict[str, Any]],
    baselines: Dict[str, Dict[str, Any]],
    y_train: np.ndarray,
    y_test: np.ndarray,
    out_dir: Path,
) -> List[Path]:
    exp_map = {r["experiment"]: r for r in exp_records}
    variant_specs = [
        ("crossavor_concat", "Crossavor (Concat)"),
        ("crossavor_bilinear", "Crossavor (Bilinear)"),
        ("crossavor_cross_attn", "Crossavor (Cross-Attn)"),
        ("crossavor_gated", "Crossavor (Gated/FiLM)"),
    ]
    base_specs = [
        ("pep_taste_predictor", "Pep-Taste-Predictor"),
        ("fart_finetuned", "FART (Fine-Tuned)"),
    ]
    has_pos_te = y_test.sum(axis=1) > 0
    entries: List[Dict[str, Any]] = []

    for key, disp in variant_specs:
        if key not in exp_map:
            continue
        r = exp_map[key]
        exp_dir_k = _resolve_exp_dir(results_root, key)
        oof_p_path = exp_dir_k / "oof_probs.npy"
        te_p_path = exp_dir_k / "test_probs.npy"
        if not (oof_p_path.exists() and te_p_path.exists()):
            continue
        oof_p = np.load(oof_p_path).astype(np.float64)
        te_p = np.load(te_p_path).astype(np.float64)
        cal_te = _fit_platt_train_apply_test(y_train, oof_p, te_p)
        entries.append({
            "key": key, "name": disp, "is_crossavor": True,
            "cv_ap": r["cv_metrics"]["macro_auprc"],
            "te_ap": r["test_metrics"]["macro_auprc"],
            "te_auc": r["test_metrics"]["macro_auroc"],
            "te_mcc05": r["test_metrics"]["macro_mcc_05"],
            "te_pt_ap": {t: r["test_metrics"]["per_taste"][t]["auprc"] for t in TASTES},
            "te_probs_raw": te_p, "te_probs_cal": cal_te,
        })

    for key, disp in base_specs:
        if key not in baselines:
            continue
        b = baselines[key]
        if "oof_probs" not in b or "test_probs" not in b:
            continue
        oof_p = np.asarray(b["oof_probs"], dtype=np.float64)
        te_p = np.asarray(b["test_probs"], dtype=np.float64)
        cal_te = _fit_platt_train_apply_test(y_train, oof_p, te_p)
        entries.append({
            "key": key, "name": disp, "is_crossavor": False,
            "cv_ap": b["cv_metrics"]["macro_auprc"],
            "te_ap": b["test_metrics"]["macro_auprc"],
            "te_auc": b["test_metrics"]["macro_auroc"],
            "te_mcc05": b["test_metrics"]["macro_mcc_05"],
            "te_pt_ap": {t: b["test_metrics"]["per_taste"][t]["auprc"] for t in TASTES},
            "te_probs_raw": te_p, "te_probs_cal": cal_te,
        })

    if not entries:
        return []

    for e in entries:
        pr = np.clip(e["te_probs_raw"], 1e-6, 1.0 - 1e-6)
        pc = np.clip(e["te_probs_cal"], 1e-6, 1.0 - 1e-6)
        pred_05 = (pr >= 0.50).astype(int)
        pred_cal05 = (pc >= 0.50).astype(int)
        e["te_macro_f1"] = float(np.mean([f1_score(y_test[:, j], pred_05[:, j], zero_division=0) for j in range(5)]))
        e["te_bal_acc"] = float(np.mean([balanced_accuracy_score(y_test[:, j], pred_05[:, j]) for j in range(5)]))
        e["te_lrap_cal"] = float(label_ranking_average_precision_score(y_test[has_pos_te], pc[has_pos_te]))
        e["te_exact_cal"] = float(accuracy_score(y_test, pred_cal05))
        e["te_brier_cal"] = float(np.mean([brier_score_loss(y_test[:, j], pc[:, j]) for j in range(5)]))
        e["te_ece_raw"] = float(np.mean([_ece_1d(y_test[:, j], pr[:, j]) for j in range(5)]))
        e["te_ece_cal"] = float(np.mean([_ece_1d(y_test[:, j], pc[:, j]) for j in range(5)]))

    entries.sort(key=lambda e: -e["te_ap"])
    all_order = [e["name"] for e in entries]
    n_cv_arms = sum(1 for e in entries if e["is_crossavor"])

    dumb_rows = []
    for e in entries:
        dumb_rows.append({"Model": e["name"], "Split": "5-Fold CV", "Score": e["cv_ap"]})
        dumb_rows.append({"Model": e["name"], "Split": "Held-Out Test", "Score": e["te_ap"]})
    df_dumb = pd.DataFrame(dumb_rows)

    metric_specs = [
        ("te_ap", "AUPRC\n↑", True),
        ("te_auc", "AUROC\n↑", True),
        ("te_mcc05", "MCC\n↑", True),
        ("te_macro_f1", "Mac-F1\n↑", True),
        ("te_bal_acc", "BalAcc\n↑", True),
        ("te_lrap_cal", "LRAP*\n↑", True),
        ("te_exact_cal", "Exact*\n↑", True),
        ("te_brier_cal", "Brier*\n↓", False),
    ]
    raw_mat = np.array([[e[k] for k, _, _ in metric_specs] for e in entries], dtype=np.float64)
    norm_mat = np.zeros_like(raw_mat)
    best_idx = []
    for j, (_, _, hi_better) in enumerate(metric_specs):
        col = raw_mat[:, j]
        cmin, cmax = float(col.min()), float(col.max())
        denom = (cmax - cmin) if (cmax - cmin) > 1e-12 else 1.0
        norm_mat[:, j] = ((col - cmin) / denom) if hi_better else ((cmax - col) / denom)
        best_idx.append(int(np.argmax(col)) if hi_better else int(np.argmin(col)))

    e_by_name = {e["name"]: e for e in entries}
    pt_candidates = [
        ("Crossavor (Concat)", "#1B4965"),
        ("Crossavor (Bilinear)", "#2E6F95"),
        ("Crossavor (Cross-Attn)", "#5FA8D3"),
        ("Crossavor (Gated/FiLM)", "#89C2D9"),
        ("Pep-Taste-Predictor", "#96B33D"),
        ("FART (Fine-Tuned)", "#DB7093"),
    ]
    pt_order = [nm for nm, _ in pt_candidates if nm in e_by_name]
    pt_palette = [col for nm, col in pt_candidates if nm in e_by_name]
    pt_rows = [{"Taste": t.capitalize(), "Model": nm, "AUPRC": e_by_name[nm]["te_pt_ap"][t]} for nm in pt_order for t in TASTES]
    df_pt = pd.DataFrame(pt_rows)

    with _style_context():
        mp = cns.multipanel(max_width=245, unit="mm")

        ax_a = mp.panel("A", width=70, height=64, color_cycle="CrossavorSplits", margin_right=14)
        cns.dumbbellplot(
            data=df_dumb, x="Score", y="Model", hue="Split",
            order=all_order, hue_order=["5-Fold CV", "Held-Out Test"],
            markersize=24, linewidth=1.4, ax=ax_a,
        )
        ax_a.invert_yaxis()
        ax_a.axvline(entries[0]["te_ap"], color=SPLIT_COLORS["Held-Out Test"], ls=":", lw=0.85, alpha=0.65)
        lo_x = max(0.35, float(df_dumb["Score"].min()) - 0.025)
        hi_x = min(0.80, float(df_dumb["Score"].max()) + 0.045)
        ax_a.set_xlim(lo_x, hi_x)
        y_a = _ytick_label_positions(ax_a)
        for e in entries:
            x_hi = max(e["cv_ap"], e["te_ap"])
            ax_a.text(
                x_hi + 0.005, y_a[e["name"]], f"{e['te_ap']:.3f}",
                va="center", ha="left", fontsize=5.8,
                fontweight="bold" if e["is_crossavor"] else "normal",
                color="#0F172A",
            )
        ax_a.axhline(n_cv_arms - 0.5, color="#94A3B8", lw=0.85, ls="--", alpha=0.65)
        ax_a.set_title("Macro-AUPRC (CV vs. Held-Out Test)", pad=6)
        ax_a.set_xlabel("Macro-AUPRC")
        ax_a.set_ylabel("")
        ax_a.grid(axis="x", linestyle="--", alpha=0.3)
        ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.6)

        ax_b = mp.panel("B", width=98, height=64)
        im = ax_b.imshow(norm_mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax_b.set_xticks(range(len(metric_specs)))
        ax_b.set_xticklabels([lbl for _, lbl, _ in metric_specs], fontsize=5.5)
        ax_b.set_yticks(range(len(all_order)))
        ax_b.set_yticklabels([])
        ax_b.axhline(n_cv_arms - 0.5, color="#0F172A", lw=0.95, ls="--", alpha=0.7)
        for i in range(raw_mat.shape[0]):
            for j in range(raw_mat.shape[1]):
                v = raw_mat[i, j]
                nv = norm_mat[i, j]
                txt_col = "white" if nv > 0.62 else "#0F172A"
                ax_b.text(
                    j, i, f"{v:.3f}", ha="center", va="center",
                    fontsize=5.2, fontweight="bold" if i == best_idx[j] else "normal",
                    color=txt_col,
                )
        cbar = plt.colorbar(im, ax=ax_b, fraction=0.034, pad=0.02)
        cbar.set_ticks([0.0, 0.5, 1.0])
        cbar.set_ticklabels(["Worst", "Mid", "Best"])
        cbar.ax.tick_params(labelsize=5.4)
        ax_b.set_title("9-Metric Held-Out Test Comparison (* = Train-OOF Platt)", pad=6)

        mp.newline()

        ax_c = mp.panel("C", width=102, height=54, margin_right=14)
        cns.barplot(
            data=df_pt, x="Taste", y="AUPRC", hue="Model",
            order=[t.capitalize() for t in TASTES], hue_order=pt_order,
            palette=pt_palette, add_tip=False, ax=ax_c,
        )
        for j in range(5):
            prev = float(y_test[:, j].mean())
            ax_c.hlines(prev, j - 0.42, j + 0.42, colors="#475569", linestyles="--", linewidth=0.9, zorder=5)
        ax_c.set_ylim(0.0, 1.05)
        ax_c.set_title("Per-Taste Held-Out Test AUPRC — All 4 Fusion Variants vs. Baselines", pad=6)
        ax_c.set_xlabel("")
        ax_c.set_ylabel("Test AUPRC")
        ax_c.grid(axis="y", linestyle="--", alpha=0.3)
        ax_c.legend(
            loc="upper right", frameon=True, facecolor="white", framealpha=0.94,
            edgecolor="#CBD5E1", fontsize=5.0, ncol=2,
        )

        ax_d = mp.panel("D", width=66, height=54)
        ax_d.plot([0, 1], [0, 1], color="#94A3B8", ls=":", lw=1.0, label="Perfect calibration")
        cv_top = [e for e in entries if e["is_crossavor"]][:2]
        cal_curves: List[Tuple[str, np.ndarray, str, str, float]] = []
        if len(cv_top) >= 1:
            n0 = cv_top[0]["name"].replace("Crossavor (", "").rstrip(")")
            cal_curves.append((f"{n0} (Platt*)", cv_top[0]["te_probs_cal"], "#1B4965", "-", cv_top[0]["te_ece_cal"]))
            cal_curves.append((f"{n0} (raw)", cv_top[0]["te_probs_raw"], "#1B4965", "--", cv_top[0]["te_ece_raw"]))
        if len(cv_top) >= 2:
            n1 = cv_top[1]["name"].replace("Crossavor (", "").rstrip(")")
            cal_curves.append((f"{n1} (Platt*)", cv_top[1]["te_probs_cal"], "#5FA8D3", "-", cv_top[1]["te_ece_cal"]))
        if "Pep-Taste-Predictor" in e_by_name:
            cal_curves.append(("Pep-Taste-Pred.", e_by_name["Pep-Taste-Predictor"]["te_probs_raw"], "#A66B3D", "-", e_by_name["Pep-Taste-Predictor"]["te_ece_raw"]))
        if "FART (Fine-Tuned)" in e_by_name:
            cal_curves.append(("FART (Fine-Tuned)", e_by_name["FART (Fine-Tuned)"]["te_probs_raw"], "#DB7093", "-", e_by_name["FART (Fine-Tuned)"]["te_ece_raw"]))
        y_flat = y_test.reshape(-1)
        bins = np.linspace(0.0, 1.0, 9)
        for lbl, probs_arr, col, ls, ece_v in cal_curves:
            pf = np.clip(probs_arr.reshape(-1), 1e-6, 1.0 - 1e-6)
            xs, ys = [], []
            for bi in range(len(bins) - 1):
                m = (pf >= bins[bi]) & (pf < bins[bi + 1] if bi < len(bins) - 2 else pf <= bins[bi + 1])
                if m.sum() >= 5:
                    xs.append(float(pf[m].mean()))
                    ys.append(float(y_flat[m].mean()))
            ax_d.plot(xs, ys, marker="o", markersize=3.2, lw=1.35, ls=ls, color=col, label=f"{lbl} (ECE {ece_v:.3f})")
        ax_d.set_xlim(-0.02, 1.02)
        ax_d.set_ylim(-0.02, 1.02)
        ax_d.set_xlabel("Mean Predicted Probability")
        ax_d.set_ylabel("Observed Positive Fraction")
        ax_d.set_title("Held-Out Test Calibration Curves", pad=6)
        ax_d.grid(True, linestyle="--", alpha=0.25)
        ax_d.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=4.9)

        _ = n_cv_arms
        fig = plt.gcf()
        return _save_dual(fig, out_dir, "fig6_all_variants_extended_metrics")


def make_fig7_fusion_vs_fart_peptastepred(
    exp_records: List[Dict[str, Any]],
    baselines: Dict[str, Dict[str, Any]],
    y_test: np.ndarray,
    out_dir: Path,
) -> List[Path]:
    fusion_order = ["crossavor_concat", "crossavor_bilinear", "crossavor_cross_attn", "crossavor_gated"]
    rec_map = {r["experiment"]: r for r in exp_records}
    present_arms = [k for k in fusion_order if k in rec_map]
    if not present_arms:
        return []
    base_pairs = [
        (bkey, BASELINE_SHORT_NAMES[bkey], MODEL_PALETTE[BASELINE_SHORT_NAMES[bkey]])
        for bkey in ("pep_taste_predictor", "fart_finetuned")
        if bkey in baselines
    ]
    if not base_pairs:
        return []

    short_arm = {
        "crossavor_concat": "Concat",
        "crossavor_bilinear": "Bilinear",
        "crossavor_cross_attn": "Cross-Attn",
        "crossavor_gated": "Gated/FiLM",
    }
    arm_palette = ["#1B4965", "#2E6F95", "#5FA8D3", "#89C2D9"]
    comp_names = [f"Crossavor ({short_arm[k]})" for k in present_arms] + [bdisp for _, bdisp, _ in base_pairs]
    comp_colors = arm_palette[: len(present_arms)] + [bcol for _, _, bcol in base_pairs]

    pt_ap_rows, pt_mcc_rows = [], []
    for k in present_arms:
        nm = f"Crossavor ({short_arm[k]})"
        pt = rec_map[k]["test_metrics"]["per_taste"]
        for t in TASTES:
            pt_ap_rows.append({"Taste": t.capitalize(), "Model": nm, "Score": float(pt[t]["auprc"])})
            pt_mcc_rows.append({"Taste": t.capitalize(), "Model": nm, "Score": float(pt[t]["mcc_05"])})
    for bkey, bdisp, _ in base_pairs:
        pt = baselines[bkey]["test_metrics"]["per_taste"]
        for t in TASTES:
            pt_ap_rows.append({"Taste": t.capitalize(), "Model": bdisp, "Score": float(pt[t]["auprc"])})
            pt_mcc_rows.append({"Taste": t.capitalize(), "Model": bdisp, "Score": float(pt[t]["mcc_05"])})
    df_pt_ap = pd.DataFrame(pt_ap_rows)
    df_pt_mcc = pd.DataFrame(pt_mcc_rows)

    with _style_context():
        mp = cns.multipanel(max_width=245, unit="mm")

        for p_idx, (ltr, mkey, mlabel, ptitle) in enumerate([
            ("A", "auprc", "Δ Held-Out Test Macro-AUPRC (95% BCa CI)", "Paired Test AUPRC Gain: Each Fusion vs. Baselines"),
            ("B", "mcc_05", "Δ Held-Out Test Macro-MCC @0.50 (95% BCa CI)", "Paired Test MCC@0.50 Gain: Each Fusion vs. Baselines"),
        ]):
            ax = mp.panel(ltr, width=88, height=58, margin_right=18 if p_idx == 0 else 4)
            ax.axvline(0.0, color="#DC2626", ls="--", lw=0.95, zorder=1)
            y_base = np.arange(len(present_arms))
            offs = np.linspace(-0.16, 0.16, len(base_pairs)) if len(base_pairs) > 1 else [0.0]
            mks = ["o", "s"]

            all_lo, all_hi = [], []
            for bi, (bkey, bdisp, bcol) in enumerate(base_pairs):
                deltas, los, his, pvs = [], [], [], []
                for k in present_arms:
                    pb = rec_map[k].get("paired_bootstrap", {}).get(f"vs_{bkey}", {}).get(mkey)
                    if pb is None:
                        deltas.append(0.0); los.append(0.0); his.append(0.0); pvs.append(1.0)
                    else:
                        deltas.append(float(pb["delta_obs"]))
                        los.append(float(pb["ci95"][0]))
                        his.append(float(pb["ci95"][1]))
                        pvs.append(float(pb["p_two_sided"]))
                all_lo.extend(los)
                all_hi.extend(his)
                ys = y_base + offs[bi]
                xerr_lo = np.maximum(0.0, np.asarray(deltas) - np.asarray(los))
                xerr_hi = np.maximum(0.0, np.asarray(his) - np.asarray(deltas))
                ax.errorbar(
                    deltas, ys, xerr=[xerr_lo, xerr_hi],
                    fmt=mks[bi % len(mks)], markersize=4.2, lw=1.3, capsize=2.4,
                    color=bcol, label=f"vs. {bdisp}", zorder=4,
                )

            lo_x = min(-0.04, min(all_lo) - 0.015)
            hi_x = max(0.05, max(all_hi))
            span = max(0.12, hi_x - lo_x)
            txt_x = hi_x + 0.03 * span
            for bi, (bkey, bdisp, bcol) in enumerate(base_pairs):
                ys = y_base + offs[bi]
                for yi, k in zip(ys, present_arms):
                    pb = rec_map[k].get("paired_bootstrap", {}).get(f"vs_{bkey}", {}).get(mkey)
                    if pb is not None:
                        ax.text(
                            txt_x, yi, f"{pb['delta_obs']:+.3f} ({_fmt_p_short(pb['p_two_sided'])})",
                            va="center", ha="left", fontsize=5.2, color=bcol, fontweight="bold" if pb["p_two_sided"] < 0.05 else "normal",
                        )
            ax.set_yticks(y_base)
            ax.set_yticklabels([f"Crossavor\n({short_arm[k]})" for k in present_arms], fontsize=6.2)
            ax.set_ylim(len(present_arms) + 0.45, -0.55)
            ax.set_xlim(lo_x, hi_x + 0.64 * span)
            ax.set_xlabel(mlabel)
            ax.set_title(ptitle, pad=6)
            ax.grid(axis="x", linestyle="--", alpha=0.3)
            ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", fontsize=5.3, ncol=2)

        mp.newline()

        ax_c = mp.panel("C", width=88, height=54, margin_right=18)
        cns.barplot(
            data=df_pt_ap, x="Taste", y="Score", hue="Model",
            order=[t.capitalize() for t in TASTES], hue_order=comp_names,
            palette=comp_colors, add_tip=False, ax=ax_c,
        )
        for j in range(5):
            prev = float(y_test[:, j].mean())
            ax_c.hlines(prev, j - 0.42, j + 0.42, colors="#475569", linestyles="--", linewidth=0.9, zorder=5)
        ax_c.set_ylim(0.0, 1.06)
        ax_c.set_xlabel("")
        ax_c.set_ylabel("Held-Out Test AUPRC")
        ax_c.set_title("Per-Taste Test AUPRC (4 Fusions vs. Baselines)", pad=6)
        ax_c.grid(axis="y", linestyle="--", alpha=0.3)
        ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=5.1, ncol=2)

        ax_d = mp.panel("D", width=88, height=54)
        cns.barplot(
            data=df_pt_mcc, x="Taste", y="Score", hue="Model",
            order=[t.capitalize() for t in TASTES], hue_order=comp_names,
            palette=comp_colors, add_tip=False, ax=ax_d,
        )
        ax_d.axhline(0.0, color="#64748B", lw=0.75)
        y_hi_m = max(0.75, float(df_pt_mcc["Score"].max()) + 0.14)
        y_lo_m = min(-0.05, float(df_pt_mcc["Score"].min()) - 0.05)
        ax_d.set_ylim(y_lo_m, y_hi_m)
        ax_d.set_xlabel("")
        ax_d.set_ylabel("Held-Out Test MCC (@0.50)")
        ax_d.set_title("Per-Taste Test MCC@0.50 (4 Fusions vs. Baselines)", pad=6)
        ax_d.grid(axis="y", linestyle="--", alpha=0.3)
        if ax_d.get_legend() is not None:
            ax_d.get_legend().remove()

        fig = plt.gcf()
        return _save_dual(fig, out_dir, "fig7_fusion_vs_fart_peptastepred")


def generate_performance_figures(
    results_root: Path,
    report_dir: Path,
    exp_records: List[Dict[str, Any]],
    baselines: Dict[str, Dict[str, Any]],
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> List[Path]:
    """Generate all 7 paired (5-Fold CV + Held-Out Test) performance figures (PNG only)."""
    _register_custom_palettes()
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    main_rec = _select_main_record(exp_records)

    generated: List[Path] = []
    if main_rec is not None:
        mkey = main_rec["experiment"]
        mdir = _resolve_exp_dir(results_root, mkey)
        main_oof_p = mdir / "oof_probs.npy"
        main_test_p = mdir / "test_probs.npy"
        main_oof = np.load(main_oof_p) if main_oof_p.exists() else None
        main_test = np.load(main_test_p) if main_test_p.exists() else None

        generated.extend(make_fig1_benchmark_leaderboard(main_rec, baselines, fig_dir))
        generated.extend(make_fig2_per_taste_performance(main_rec, baselines, y_train, y_test, main_oof, main_test, fig_dir))

    if exp_records:
        generated.extend(make_fig3_ablation_analysis(exp_records, fig_dir))
        generated.extend(make_fig4_generalization_and_efficiency(exp_records, baselines, fig_dir))
        generated.extend(make_fig5_optuna_and_diagnostics(results_root, exp_records, fig_dir))
        generated.extend(make_fig6_all_variants_extended_metrics(results_root, exp_records, baselines, y_train, y_test, fig_dir))
        generated.extend(make_fig7_fusion_vs_fart_peptastepred(exp_records, baselines, y_test, fig_dir))

    return generated
