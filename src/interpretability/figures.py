"""
src/interpretability/figures.py
Interpretability Figure and Report Suite (cnsplots)

Generates 8 multi-panel 300-DPI opaque-white PNG figures and a Markdown summary:
  1. `fig1_behavioral_rules_and_ledger`      : Biochemical taste mechanisms forest
                                               (5-Fold CV vs. Held-Out Test) & Claims Ledger
  2. `fig2_natural_sar_and_stratified`       : Natural single-sub matched pairs &
                                               anagrams (CV vs. Test) + stratified
                                               Macro-AUPRC across 3 models
  3. `fig3_multistream_attributions_sanity`  : PhysChem 130-d length-conditional permutation
                                               (CV vs. Test), ChemBERTa 9-class SMARTS
                                               enrichment, cross-stream convergence vs. null,
                                               and Adebayo / IG->DMS faithfulness
  4. `fig4_dms_grammar_and_sequence_order`   : Physicochemical-ordered 20x20 DMS
                                               grammars per taste & sequence-order sensitivity
  5. `fig5_architecture_and_representation`  : Modality Shapley, shared-trunk UMAP,
                                               pairwise TasteHead Debiased CKA, &
                                               terminal chemistry counterfactuals
  6. `fig6_wetlab_hypotheses_and_exemplars`  : Exopeptidase N vs. C cleavage,
                                               pairwise Ala+Gly epistasis vs. null,
                                               & deterministic best/median DMS logos
  7. `fig7_architectural_mechanics`          : LengthGate trajectories, per-taste
                                               PhysChemSkip reliance, learned periodic
                                               frequency spectrum, & 5-taste |IG| heatmap
  8. `fig8_debittering_and_retrospective`    : Targeted debittering / taste-class
                                               switching, full vs. neural-only Δlogit
                                               agreement, retrospective rediscovery,
                                               & 25-checkpoint consensus
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import cnsplots as cns
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

from src.interpretability.core import (
    AA_LIST,
    FUNCTIONAL_GROUPS,
    FUNCTIONAL_GROUP_LABELS,
    map_peptide_atoms_to_residues_and_groups,
)
from src.models.crossavor import TASTES


SLATE_900 = "#263238"
SLATE_700 = "#455A64"
SLATE_600 = "#546E7A"
SLATE_500 = "#607D8B"
SLATE_400 = "#78909C"
SLATE_300 = "#90A4AE"
SLATE_200 = "#B0BEC5"
SLATE_100 = "#CFD8DC"
SLATE_50 = "#ECEFF1"
EDGE_COL = "#333333"
TEXT_COL = "#222222"

SLATE_SEQ_CMAP = LinearSegmentedColormap.from_list(
    "fig1_slate_seq", ["#F7F9FA", "#CFD8DC", "#90A4AE", "#607D8B", "#37474F", "#263238"]
)
NEUTRAL_DIV_CMAP = LinearSegmentedColormap.from_list(
    "fig1_neutral_div",
    ["#5E5852", "#8E8780", "#C8C2BC", "#F7F8F9", "#B0BEC5", "#546E7A", "#263238"],
)

TASTE_COLORS: Dict[str, str] = {
    "bitter": "#51443E",
    "umami": "#A66B3D",
    "sweet": "#DB7093",
    "sour": "#96B33D",
    "salty": "#78A9C5",
}

SPLIT_COLORS: Dict[str, str] = {
    "5-Fold CV": SLATE_300,
    "Held-Out Test": SLATE_900,
}

MODEL_COLORS: Dict[str, str] = {
    "crossavor": SLATE_900,
    "extratrees": SLATE_500,
    "fart_finetuned": SLATE_300,
}

MODEL_LABELS: Dict[str, str] = {
    "crossavor": "Crossavor",
    "extratrees": "Pep-Taste-Predictor",
    "fart_finetuned": "FART (Fine-Tuned)",
}

STATUS_COLORS: Dict[str, Tuple[str, str]] = {
    "supported_distinct": ("#263238", "#CFD8DC"),
    "partially_supported": ("#546E7A", "#F5F7F8"),
    "underpowered": ("#78909C", "#F7F9FA"),
    "not_supported": ("#5E5852", "#E8E4E0"),
}

STATUS_LABELS: Dict[str, str] = {
    "supported_distinct": "Supported",
    "partially_supported": "Partially Supported",
    "underpowered": "Underpowered",
    "not_supported": "Not Supported",
}

AA_CHEM_ORDER: List[str] = list("FWYILVMAGSTNQCPDEKRH")
AA_CHEM_BOUNDARIES: List[float] = [2.5, 6.5, 9.5, 14.5, 16.5]
AA_CHEM_COLORS: Dict[str, str] = {
    **{aa: "#263238" for aa in "FWY"},
    **{aa: "#455A64" for aa in "ILVM"},
    **{aa: "#78909C" for aa in "AGP"},
    **{aa: "#90A4AE" for aa in "STNQC"},
    **{aa: "#5E5852" for aa in "DE"},
    **{aa: "#607D8B" for aa in "KRH"},
}


def _register_interp_palettes() -> None:
    """Register harmonized interpretability palettes with cnsplots once per process."""
    palettes = {
        "InterpSplits": [SPLIT_COLORS["5-Fold CV"], SPLIT_COLORS["Held-Out Test"]],
        "InterpTastes": [TASTE_COLORS[t] for t in TASTES],
        "InterpModels": [
            MODEL_COLORS["crossavor"],
            MODEL_COLORS["extratrees"],
            MODEL_COLORS["fart_finetuned"],
        ],
        "InterpOrderModels": [
            MODEL_COLORS["crossavor"],
            SLATE_600,
            SLATE_300,
        ],
        "InterpModalities": [SLATE_900, SLATE_500, SLATE_100],
        "InterpTrunks": [SLATE_900, SLATE_300],
        "InterpTermCF": [SLATE_500, SLATE_900, SLATE_100],
        "InterpEnds": [SLATE_300, SLATE_900],
        "InterpNullVsObs": [SLATE_900, SLATE_200],
        "InterpMonoNavy": [SLATE_900],
    }
    for name, cols in palettes.items():
        try:
            cns.register_palette(name, cols)
        except ValueError:
            pass


def _style_context():
    """Return a cnsplots style context harmonized with src/reporting/performance_figures.py."""
    _register_interp_palettes()
    return cns.settings.context(
        font_family="sans-serif",
        font_sans_serif=("DejaVu Sans", "Arial", "Helvetica"),
        title_fontsize=8.2,
        title_fontweight="bold",
        legend_fontsize=6.5,
        axes_linewidth=0.65,
        savefig_dpi=300,
        savefig_transparent=False,
        savefig_pad_inches=0.06,
        panel_margin_right=12,
        panel_margin_bottom=14,
        panel_pad_left=4,
        panel_pad_top=4,
    )


def _save_pub_figure(fig: plt.Figure, out_stem: Path) -> List[Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    cns.savefig(png_path, fig=fig, dpi=300, transparent=False, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return [png_path]


def _ytick_label_positions(ax: plt.Axes) -> Dict[str, float]:
    return {lbl.get_text(): float(y) for y, lbl in zip(ax.get_yticks(), ax.get_yticklabels())}


def _p_to_stars(q_val: Optional[float]) -> str:
    if q_val is None or not np.isfinite(q_val):
        return ""
    if q_val < 0.001:
        return "***"
    if q_val < 0.01:
        return "**"
    if q_val < 0.05:
        return "*"
    return "ns"


def _add_bar_ci_whiskers(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    lo_col: str,
    hi_col: str,
    order: Sequence[str],
    hue_col: Optional[str] = None,
    hue_order: Optional[Sequence[str]] = None,
    annotate_vals: bool = False,
) -> None:
    """Attach exact cluster-bootstrap error bars onto rendered cns.barplot patches."""
    containers = [c for c in ax.containers if len(c.patches) > 0]
    if hue_col is None or not hue_order:
        patches = [p for c in containers for p in c.patches]
        if not patches:
            return
        patches.sort(key=lambda p: p.get_x())
        row_map = {str(r[x_col]): r for _, r in df.iterrows()}
        for x_lbl, patch in zip(order, patches):
            row = row_map.get(str(x_lbl))
            if row is None:
                continue
            val = float(row[y_col])
            lo_e = max(0.0, val - float(row[lo_col]))
            hi_e = max(0.0, float(row[hi_col]) - val)
            xc = patch.get_x() + patch.get_width() / 2.0
            ax.errorbar(xc, val, yerr=[[lo_e], [hi_e]], fmt="none", ecolor="#1E293B", elinewidth=0.95, capsize=2.2, zorder=5)
            if annotate_vals and val > 0:
                ax.text(xc, float(row[hi_col]) + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=5.8, color="#0F172A")
        return

    row_map_h = {(str(r[x_col]), str(r[hue_col])): r for _, r in df.iterrows()}
    for h_lbl, container in zip(hue_order, containers):
        for x_lbl, patch in zip(order, container.patches):
            row = row_map_h.get((str(x_lbl), str(h_lbl)))
            if row is None:
                continue
            val = float(row[y_col])
            lo_e = max(0.0, val - float(row[lo_col]))
            hi_e = max(0.0, float(row[hi_col]) - val)
            xc = patch.get_x() + patch.get_width() / 2.0
            if val > 0.0 or lo_e > 0.0 or hi_e > 0.0:
                ax.errorbar(xc, val, yerr=[[lo_e], [hi_e]], fmt="none", ecolor="#1E293B", elinewidth=0.9, capsize=2.0, zorder=5)
                if annotate_vals and val > 0:
                    ax.text(xc, float(row[hi_col]) + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=5.6, color="#0F172A")


def _draw_signed_dms_logo(
    ax: plt.Axes,
    dms_mat: np.ndarray,
    wt_seq: str,
    title: str = "",
    max_letters_per_side: int = 4,
) -> None:
    """
    Draw a publication-crisp vector signed DMS sequence logo (dms_mat: L x 20):
      - Positive Δlogit substitutions stack upward; negative Δlogit stack downward.
      - Displays top `max_letters_per_side` residues per direction to avoid clutter.
    """
    L = len(wt_seq)
    fp = FontProperties(family="DejaVu Sans", weight="bold")
    y_max_pos, y_min_neg = 0.2, -0.2

    for pos in range(L):
        vals = dms_mat[pos]
        pos_items = sorted(
            [(float(vals[a]), AA_LIST[a]) for a in range(20) if vals[a] > 0.02],
            key=lambda x: x[0],
        )[-max_letters_per_side:]
        neg_items = sorted(
            [(float(vals[a]), AA_LIST[a]) for a in range(20) if vals[a] < -0.02],
            key=lambda x: -x[0],
        )[-max_letters_per_side:]

        cur_y = 0.0
        for height, aa in pos_items:
            tp = TextPath((0, 0), aa, size=1.0, prop=fp)
            bb = tp.get_extents()
            if bb.width <= 0 or bb.height <= 0:
                continue
            trans = (
                Affine2D()
                .translate(-bb.xmin, -bb.ymin)
                .scale(0.80 / bb.width, height / bb.height)
                .translate(pos - 0.40, cur_y)
                + ax.transData
            )
            ax.add_patch(PathPatch(tp, transform=trans, facecolor=AA_CHEM_COLORS.get(aa, "#334155"), edgecolor="none", alpha=0.92))
            cur_y += height
        y_max_pos = max(y_max_pos, cur_y)

        cur_y = 0.0
        for val_neg, aa in neg_items:
            height = abs(val_neg)
            tp = TextPath((0, 0), aa, size=1.0, prop=fp)
            bb = tp.get_extents()
            if bb.width <= 0 or bb.height <= 0:
                continue
            trans = (
                Affine2D()
                .translate(-bb.xmin, -bb.ymin)
                .scale(0.80 / bb.width, height / bb.height)
                .translate(pos - 0.40, cur_y - height)
                + ax.transData
            )
            ax.add_patch(PathPatch(tp, transform=trans, facecolor=AA_CHEM_COLORS.get(aa, "#334155"), edgecolor="none", alpha=0.72))
            cur_y -= height
        y_min_neg = min(y_min_neg, cur_y)

    ax.axhline(0.0, color="#334155", linewidth=0.75)
    ax.set_xlim(-0.6, L - 0.4)
    pad = max(0.15, 0.14 * (y_max_pos - y_min_neg))
    ax.set_ylim(y_min_neg - pad, y_max_pos + pad)
    ax.set_xticks(range(L))
    ax.set_xticklabels([f"{wt_seq[i]}\n{i + 1}" for i in range(L)], fontsize=5.8, fontweight="bold")
    ax.tick_params(axis="y", labelsize=5.8)
    ax.set_ylabel("Δlogit", fontsize=6.4)
    if title:
        ax.set_title(title, fontsize=6.8, fontweight="bold", loc="left", pad=3)


def _plot_fig1_rules_and_ledger(
    oof_bundle: Optional[Dict[str, Any]],
    test_bundle: Dict[str, Any],
    ledger: Dict[str, Any],
    out_dir: Path,
) -> List[Path]:
    rule_specs = [
        ("bitter_hydrophobic_ablation", "Bitter: Hydrophobic -> A/G"),
        ("cterm_hydrophobic_bitter_gain", "Bitter: C-Term -> F/W"),
        ("umami_acidic_neutralization", "Umami: Acidic E/D -> Q/N"),
        ("sour_acidic_neutralization", "Sour: Acidic E/D -> Q/N"),
        ("salty_basic_neutralization", "Salty: Basic K/R -> Q"),
        ("charge_preserving_control", "Control: Umami E<->D"),
        ("ney_q_bitter_partial_spearman", "Bitter: Ney Q-Value (Partial rho)"),
    ]
    oof_rules = (oof_bundle or {}).get("behavioral_rules", (oof_bundle or {}).get("rules", {})).get("rules", {})
    test_rules = test_bundle.get("behavioral_rules", test_bundle.get("rules", {})).get("rules", {})

    rows: List[Dict[str, Any]] = []
    test_stars: Dict[str, Tuple[float, str]] = {}

    for rkey, lbl in rule_specs:
        for sp_label, rdict in (("5-Fold CV", oof_rules), ("Held-Out Test", test_rules)):
            rec = rdict.get(rkey)
            if rec and isinstance(rec.get("crossavor"), dict):
                cv = rec["crossavor"]
                rows.append({
                    "Mechanism": lbl,
                    "Split": sp_label,
                    "Estimate": float(cv["estimate"]),
                    "Lower": float(cv["ci"][0]),
                    "Upper": float(cv["ci"][1]),
                })
                if sp_label == "Held-Out Test":
                    st = _p_to_stars(rec.get("q_bh"))
                    if st and st != "ns":
                        test_stars[lbl] = (float(cv["ci"][1]), st)

    df_forest = pd.DataFrame(rows)
    order = [lbl for _, lbl in rule_specs if lbl in set(df_forest.get("Mechanism", []))]
    present_splits = [s for s in ("5-Fold CV", "Held-Out Test") if s in set(df_forest.get("Split", []))]

    with _style_context():
        mp = cns.multipanel(max_width=245, unit="mm")

        ax_a = mp.panel("A", width=84, height=74, color_cycle="InterpSplits", margin_right=24, margin_bottom=16)
        if not df_forest.empty:
            cns.forestplot(
                data=df_forest,
                label="Mechanism",
                estimate="Estimate",
                lower="Lower",
                upper="Upper",
                hue="Split" if len(present_splits) > 1 else None,
                order=order,
                hue_order=present_splits if len(present_splits) > 1 else None,
                reference=0.0,
                add_pvalue=False,
                xlabel="Mean Δlogit (Mutagenesis) or Partial Spearman ρ (95% Cluster CI)",
                ax=ax_a,
            )
            ymap = _ytick_label_positions(ax_a)
            if "Control: Umami E<->D" in ymap:
                yc = ymap["Control: Umami E<->D"]
                ax_a.fill_betweenx([yc - 0.36, yc + 0.36], -0.25, 0.25, color="#E2E8F0", alpha=0.55, zorder=0)
            if "Ney Q-Value vs. Bitter (ρ)" in ymap:
                yn = ymap["Ney Q-Value vs. Bitter (ρ)"]
                ax_a.axhline(yn - 0.5, color="#94A3B8", linestyle=":", linewidth=0.75, zorder=1)
            max_hi_by_lbl = df_forest.groupby("Mechanism")["Upper"].max().to_dict()
            for lbl, (hi_x, stars) in test_stars.items():
                if lbl in ymap:
                    star_x = max(float(hi_x), float(max_hi_by_lbl.get(lbl, hi_x))) + 0.04
                    ax_a.text(star_x, ymap[lbl], stars, va="center", ha="left", fontsize=7.2, fontweight="bold", color=SPLIT_COLORS["Held-Out Test"])
            lo_x = min(-0.35, float(df_forest["Lower"].min()) - 0.12)
            hi_x = max(0.35, float(df_forest["Upper"].max()) + 0.28)
            ax_a.set_xlim(lo_x, hi_x)
            ax_a.set_title("Biochemical Taste Mechanisms (5-Fold CV vs. Held-Out Test)", pad=6)
            ax_a.grid(axis="x", linestyle="--", alpha=0.3)
            ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8)
        else:
            ax_a.text(0.5, 0.5, "No biochemical mechanism summaries available", ha="center", va="center", fontsize=7)
            ax_a.axis("off")

        ax_b = mp.panel("B", width=98, height=74)
        claims_list = list(ledger.get("claims", {}).values())
        ax_b.set_xlim(0.0, 1.0)
        ax_b.set_ylim(-0.6, max(len(claims_list) - 0.4, 1.0))
        ax_b.axis("off")
        ax_b.set_title("Automated Mechanistic Claims Ledger (OOF + Test)", pad=6)
        fs_lbl = 5.6 if len(claims_list) > 12 else 6.1
        fs_bg = 5.2 if len(claims_list) > 12 else 5.6
        for idx, c in enumerate(claims_list):
            yc = len(claims_list) - 1 - idx
            display_name = c.get("label") or c["claim_id"].replace("_", " ").title()
            st = c["status"]
            fg, bg = STATUS_COLORS.get(st, ("#334155", "#F1F5F9"))
            ax_b.text(0.0, yc, display_name, va="center", ha="left", fontsize=fs_lbl, color="#0F172A", fontweight="medium")
            bbox = dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor=fg, linewidth=0.72)
            ax_b.text(0.99, yc, STATUS_LABELS.get(st, st), va="center", ha="right", fontsize=fs_bg, color=fg, fontweight="bold", bbox=bbox)

        fig = plt.gcf()
        return _save_pub_figure(fig, out_dir / "fig1_behavioral_rules_and_ledger")


def _plot_fig2_natural_sar_and_stratified(
    oof_bundle: Optional[Dict[str, Any]],
    test_bundle: Dict[str, Any],
    out_dir: Path,
) -> List[Path]:
    models_order = ["crossavor", "extratrees", "fart_finetuned"]

    with _style_context():
        mp = cns.multipanel(max_width=210, unit="mm")

        for idx_p, (panel_ltr, pkey, ptitle) in enumerate([
            ("A", "single_sub_matched_pairs", "Natural Single-Sub Matched Pairs"),
            ("B", "anagram_pairs", "Natural Anagram Pairs (Order)"),
        ]):
            ax = mp.panel(panel_ltr, width=74, height=54, color_cycle="InterpSplits", margin_right=14 if idx_p == 0 else 4, margin_bottom=40)
            oof_m = (oof_bundle or {}).get("matched_pairs", {}).get(pkey, {}).get("models", {})
            test_m = test_bundle.get("matched_pairs", {}).get(pkey, {}).get("models", {})
            present = [m for m in models_order if m in test_m or m in oof_m]
            disp_order = [MODEL_LABELS.get(m, m) for m in present]

            rows = []
            for sp_lbl, mdict in (("5-Fold CV", oof_m), ("Held-Out Test", test_m)):
                if not mdict:
                    continue
                for m in present:
                    rec = mdict.get(m)
                    if rec:
                        r = float(rec["rate"])
                        ci = rec.get("cluster_ci95", [r, r])
                        rows.append({
                            "Model": MODEL_LABELS.get(m, m), "Split": sp_lbl,
                            "Rate": r, "CI_Lo": float(ci[0]), "CI_Hi": float(ci[1]),
                        })
            df_mp = pd.DataFrame(rows)
            if not df_mp.empty:
                h_ord = [s for s in ("5-Fold CV", "Held-Out Test") if s in set(df_mp["Split"])]
                cns.barplot(
                    data=df_mp, x="Model", y="Rate",
                    hue="Split" if len(h_ord) > 1 else None,
                    order=disp_order, hue_order=h_ord if len(h_ord) > 1 else None,
                    add_tip=False, errorbar=None, ax=ax,
                )
                _add_bar_ci_whiskers(
                    ax, df_mp, "Model", "Rate", "CI_Lo", "CI_Hi",
                    order=disp_order,
                    hue_col="Split" if len(h_ord) > 1 else None,
                    hue_order=h_ord if len(h_ord) > 1 else None,
                    annotate_vals=True,
                )
                ax.axhline(0.50, color="#64748B", linestyle="--", linewidth=0.85, zorder=1)
                ax.set_ylim(0.0, 1.24)
                ax.set_xlabel("")
                ax.set_ylabel("Directional Concordance" if idx_p == 0 else "")
                ax.tick_params(axis="x", rotation=22, labelsize=6.2)
                for lbl in ax.get_xticklabels():
                    lbl.set_ha("right")
                if idx_p == 0:
                    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=5.8, ncol=2)
                elif ax.get_legend() is not None:
                    ax.get_legend().remove()
                ax.grid(axis="y", linestyle="--", alpha=0.3)
            else:
                ax.text(0.5, 0.5, "No natural pairs found", ha="center", va="center", fontsize=7)
                ax.axis("off")
            ax.set_title(ptitle, pad=6)

        mp.newline()

        ax_c = mp.panel("C", width=162, height=52, color_cycle="InterpModels")
        strata_d = test_bundle.get("stratified_auprc", test_bundle.get("stratified", {})).get("strata", {})
        strata_keys = [k for k in ("<=3 AA", "4-8 AA", ">=9 AA", "mono_taste", "multi_taste") if k in strata_d and strata_d[k].get("models")]
        avail_m = [m for m in models_order if any(m in strata_d[k]["models"] for k in strata_keys)]
        pretty_map = {"<=3 AA": "<=3 AA", "4-8 AA": "4-8 AA", ">=9 AA": ">=9 AA", "mono_taste": "Mono-Taste", "multi_taste": "Multi-Taste"}
        st_labels = [f"{pretty_map[k]}\n(n={strata_d[k]['n_samples']})" for k in strata_keys]
        st_rows = []
        for k, slbl in zip(strata_keys, st_labels):
            for m in avail_m:
                val = strata_d[k]["models"].get(m, {}).get("macro_auprc")
                if val is not None:
                    st_rows.append({"Stratum": slbl, "Model": MODEL_LABELS.get(m, m), "AUPRC": float(val)})
        df_st = pd.DataFrame(st_rows)
        if not df_st.empty:
            m_hue = [MODEL_LABELS.get(m, m) for m in avail_m]
            cns.barplot(
                data=df_st, x="Stratum", y="AUPRC", hue="Model",
                order=st_labels, hue_order=m_hue, add_tip=False, errorbar=None, ax=ax_c,
            )
            top_st = float(df_st["AUPRC"].max())
            ax_c.set_ylim(0.0, min(1.16, max(0.88, top_st + 0.18)))
            ax_c.set_xlabel("")
            ax_c.set_ylabel("Held-Out Test Macro-AUPRC")
            ax_c.tick_params(axis="x", labelsize=6.5)
            ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=5.8, ncol=4)
            ax_c.grid(axis="y", linestyle="--", alpha=0.3)
        else:
            ax_c.text(0.5, 0.5, "No stratified AUPRC records", ha="center", va="center", fontsize=7)
            ax_c.axis("off")
        ax_c.set_title("Stratified Held-Out Test Performance (Length & Label Multiplicity)", pad=6)

        fig = plt.gcf()
        return _save_pub_figure(fig, out_dir / "fig2_natural_sar_and_stratified")


def _plot_fig3_attributions_and_sanity(
    oof_bundle: Optional[Dict[str, Any]],
    test_bundle: Dict[str, Any],
    out_dir: Path,
) -> List[Path]:
    with _style_context():
        mp = cns.multipanel(max_width=250, unit="mm")

        ax_a = mp.panel("A", width=66, height=62, color_cycle="InterpSplits", margin_right=16, margin_bottom=46)
        blk_te = test_bundle.get("bio16_attribution", test_bundle.get("bio16", {})).get("block_permutation_within_length", {})
        blk_oo = (oof_bundle or {}).get("bio16_attribution", (oof_bundle or {}).get("bio16", {})).get("block_permutation_within_length", {})
        conv_title_prefix = "Split-PLR (130-d)" if len(blk_te) > 10 else ("Rich104" if len(blk_te) > 6 else "Bio16")
        if blk_te:
            gnames = sorted(blk_te.keys(), key=lambda k: -blk_te[k]["macro_ap_drop"])
            b_rows = []
            for g in gnames:
                if g in blk_oo:
                    b_rows.append({"Block": g, "Split": "5-Fold CV", "Drop": float(blk_oo[g]["macro_ap_drop"])})
                b_rows.append({"Block": g, "Split": "Held-Out Test", "Drop": float(blk_te[g]["macro_ap_drop"])})
            df_blk = pd.DataFrame(b_rows)
            if blk_oo:
                cns.dumbbellplot(
                    data=df_blk, x="Drop", y="Block", hue="Split",
                    order=gnames, hue_order=["5-Fold CV", "Held-Out Test"],
                    markersize=22, linewidth=1.35, ax=ax_a,
                )
                ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.4)
            else:
                cns.lollipopplot(
                    data=df_blk, x="Drop", y="Block", order=gnames,
                    markersize=20, linewidth=1.35, color=SPLIT_COLORS["Held-Out Test"], ax=ax_a,
                )
            ax_a.invert_yaxis()
            ax_a.axvline(0.0, color="#334155", linewidth=0.75, ls="--")
            ax_a.tick_params(axis="y", labelsize=4.9 if len(gnames) > 10 else (5.4 if len(gnames) > 6 else 6.0))
            ax_a.set_xlabel("Macro-AUPRC Drop (Within-Length Permutation)")
            ax_a.set_ylabel("")
            ax_a.grid(axis="x", linestyle="--", alpha=0.3)
        else:
            ax_a.text(0.5, 0.5, "No Split-PLR permutation data", ha="center", va="center", fontsize=7)
            ax_a.axis("off")
        ax_a.set_title(f"{conv_title_prefix} Length-Conditional Block Permutation", pad=6)

        ax_b = mp.panel("B", width=82, height=62, margin_bottom=46)
        smarts = test_bundle.get("chemberta_attribution", test_bundle.get("chemberta", {})).get("smarts_enrichment_vs_element_null", {})
        mat = np.full((len(TASTES), len(FUNCTIONAL_GROUPS)), np.nan, dtype=np.float64)
        q_mat = np.ones((len(TASTES), len(FUNCTIONAL_GROUPS)), dtype=np.float64)
        for j, t in enumerate(TASTES):
            for g_i, g_name in enumerate(FUNCTIONAL_GROUPS):
                rec = smarts.get(t, {}).get(g_name, {})
                if rec.get("enrichment") is not None:
                    mat[j, g_i] = float(rec["enrichment"])
                    q_mat[j, g_i] = float(rec.get("q_bh", 1.0))
        vmax = max(float(np.nanmax(np.abs(mat))) if np.any(np.isfinite(mat)) else 0.1, 1e-3)
        im = ax_b.imshow(np.nan_to_num(mat, nan=0.0), cmap=NEUTRAL_DIV_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
        for j in range(len(TASTES)):
            for g_i in range(len(FUNCTIONAL_GROUPS)):
                if np.isfinite(mat[j, g_i]):
                    st = _p_to_stars(q_mat[j, g_i])
                    lbl = f"{mat[j, g_i]:+.2f}\n{st}" if st != "ns" else f"{mat[j, g_i]:+.2f}"
                    txt_col = "white" if abs(mat[j, g_i]) > 0.62 * vmax else "#0F172A"
                    ax_b.text(g_i, j, lbl, ha="center", va="center", fontsize=5.3, color=txt_col)
        ax_b.set_yticks(range(len(TASTES)))
        ax_b.set_yticklabels([t.capitalize() for t in TASTES], fontsize=6.6)
        ax_b.set_xticks(range(len(FUNCTIONAL_GROUPS)))
        ax_b.set_xticklabels([FUNCTIONAL_GROUP_LABELS.get(g, g) for g in FUNCTIONAL_GROUPS], rotation=35, ha="right", fontsize=5.8)
        cbar = plt.gcf().colorbar(im, ax=ax_b, fraction=0.045, pad=0.03)
        cbar.set_label("EG − Element Null", fontsize=6.4)
        cbar.ax.tick_params(labelsize=5.8)
        ax_b.set_title("ChemBERTa 9-Class SMARTS Enrichment vs. Null", pad=6)

        mp.newline()

        ax_c = mp.panel("C", width=70, height=52, color_cycle="InterpTastes", margin_right=30)
        cs_pt = test_bundle.get("cross_stream_null", {}).get("per_taste", {})
        cs_rows = []
        null_95 = []
        for t in TASTES:
            rec = cs_pt.get(t, {})
            obs_v = float(rec.get("mean_spearman_pos") or 0.0)
            ci = rec.get("ci_pos") or [obs_v, obs_v]
            cs_rows.append({"Taste": t.capitalize(), "Rho": obs_v, "CI_Lo": float(ci[0]), "CI_Hi": float(ci[1])})
            null_95.append(float(rec.get("random_dir_null_p95") or 0.0))
        df_cs = pd.DataFrame(cs_rows)
        taste_ord = [t.capitalize() for t in TASTES]
        cns.barplot(
            data=df_cs, x="Taste", y="Rho", order=taste_ord,
            palette=[TASTE_COLORS[t] for t in TASTES], add_tip=False, errorbar=None, ax=ax_c,
        )
        _add_bar_ci_whiskers(ax_c, df_cs, "Taste", "Rho", "CI_Lo", "CI_Hi", order=taste_ord)
        ax_c.scatter(np.arange(len(TASTES)), null_95, marker="_", s=220, linewidths=2.0, color=SLATE_900, zorder=6, label="Random-Dir Null (p95)")
        ax_c.axhline(0.0, color="#334155", linewidth=0.75)
        ax_c.set_xlabel("")
        ax_c.set_ylabel("Mean Residue Spearman ρ (L >= 4)")
        ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8)
        ax_c.grid(axis="y", linestyle="--", alpha=0.3)
        ax_c.set_title("Cross-Stream Convergence vs. Random-Direction Null", pad=6)

        ax_d = mp.panel("D", width=72, height=52, color_cycle="InterpMonoNavy")
        adeb = test_bundle.get("adebayo", {})
        faith = test_bundle.get("faithfulness", {})
        d_rows = []
        for key, lbl, grp in [
            ("head_only", "Adebayo: Head Rand. (|ρ|)", "Sanity"),
            ("full_network", "Adebayo: Full Rand. (|ρ|)", "Sanity"),
        ]:
            if key in adeb:
                v = float(adeb[key]["median_abs_spearman_overall"])
                d_rows.append({"Check": lbl, "Value": v, "Lo": v, "Hi": v, "Group": grp})
        for stream, lbl in [("esm2_eg", "IG->DMS k=2 (ESM-2 EG)"), ("chemberta_eg", "IG->DMS k=2 (ChemBERTa EG)")]:
            k2 = faith.get(stream, {}).get("k=2", {}).get("top_minus_bottom_dms")
            if isinstance(k2, dict):
                d_rows.append({
                    "Check": lbl, "Value": float(k2["estimate"]),
                    "Lo": float(k2["ci"][0]), "Hi": float(k2["ci"][1]), "Group": "Faithfulness",
                })
        df_d = pd.DataFrame(d_rows)
        if not df_d.empty:
            chk_ord = df_d["Check"].tolist()
            y_pos_d = np.arange(len(chk_ord))
            grp_colors = {"Sanity": SLATE_400, "Faithfulness": SLATE_900}
            for idx_r, (_, r) in enumerate(df_d.iterrows()):
                col_r = grp_colors.get(r["Group"], SLATE_900)
                ax_d.hlines(idx_r, 0.0, r["Value"], color=col_r, lw=1.6, zorder=2)
                ax_d.scatter(r["Value"], idx_r, s=34, color=col_r, zorder=4)
                if r["Hi"] > r["Lo"]:
                    ax_d.plot([r["Lo"], r["Hi"]], [idx_r, idx_r], color=col_r, lw=2.3, alpha=0.45, zorder=3)
                ax_d.text(max(r["Value"], r["Hi"]) + 0.018, idx_r, f"{r['Value']:.3f}", va="center", ha="left", fontsize=6.0, color=TEXT_COL)
            n_san = int((df_d["Group"] == "Sanity").sum())
            if 0 < n_san < len(df_d):
                ax_d.axhline(n_san - 0.5, color=SLATE_300, linestyle=":", linewidth=0.8)
            ax_d.axvline(0.35, color=SLATE_700, linewidth=0.8, ls=":", alpha=0.85)
            ax_d.set_yticks(y_pos_d)
            ax_d.set_yticklabels(chk_ord, fontsize=5.8)
            ax_d.invert_yaxis()
            ax_d.axvline(0.0, color="#334155", linewidth=0.75, ls="--")
            ax_d.set_xlim(min(-0.05, float(df_d["Lo"].min()) - 0.05), max(0.45, float(df_d["Hi"].max()) + 0.16))
            ax_d.set_xlabel("Metric Value (|ρ| Collapse or Top−Bottom |ΔDMS|)")
            ax_d.set_ylabel("")
            ax_d.grid(axis="x", linestyle="--", alpha=0.3)
        else:
            ax_d.text(0.5, 0.5, "No sanity / faithfulness metrics", ha="center", va="center", fontsize=7)
            ax_d.axis("off")
        ax_d.set_title("Randomization Sanity & IG->DMS Faithfulness", pad=6)

        fig = plt.gcf()
        return _save_pub_figure(fig, out_dir / "fig3_multistream_attributions_sanity")


def _plot_fig4_dms_grammar_and_order(
    test_bundle: Dict[str, Any],
    dms_comp: Optional[Dict[str, Any]],
    out_dir: Path,
) -> List[Path]:
    order_idx = [AA_LIST.index(aa) for aa in AA_CHEM_ORDER]
    mat20 = dms_comp.get("mat20_cv", dms_comp.get("mat20_crossavor")) if dms_comp else None

    with _style_context():
        mp = cns.multipanel(max_width=265, unit="mm")

        for j, t in enumerate(TASTES):
            if j == 3:
                mp.newline()
            mr = 30 if j in (0, 1, 3, 4) else 4
            ax = mp.panel(chr(65 + j), width=47, height=47, margin_right=mr, margin_bottom=24 if j < 3 else 4)
            if mat20 is not None:
                m_sub = mat20[j][np.ix_(order_idx, order_idx)]
                vmax = float(np.nanpercentile(np.abs(m_sub[np.isfinite(m_sub)]), 98)) if np.any(np.isfinite(m_sub)) else 1.0
                vmax = max(vmax, 0.25)
                im = ax.imshow(np.nan_to_num(m_sub, nan=0.0), cmap=NEUTRAL_DIV_CMAP, vmin=-vmax, vmax=vmax, aspect="equal")
                for bnd in AA_CHEM_BOUNDARIES:
                    ax.axhline(bnd, color="white", lw=0.6, alpha=0.85)
                    ax.axvline(bnd, color="white", lw=0.6, alpha=0.85)
                ax.set_xticks(range(20))
                ax.set_xticklabels(AA_CHEM_ORDER, fontsize=4.6)
                ax.set_yticks(range(20))
                ax.set_yticklabels(AA_CHEM_ORDER, fontsize=4.6)
                cbar = plt.gcf().colorbar(im, ax=ax, fraction=0.046, pad=0.025)
                cbar.ax.tick_params(labelsize=4.8)
                ax.set_xlabel("Mutant AA", fontsize=6.2)
                ax.set_ylabel("Wild-Type AA", fontsize=6.2)
            else:
                ax.text(0.5, 0.5, "No DMS matrix", ha="center", va="center", fontsize=6.5)
                ax.axis("off")
            ax.set_title(f"20x20 DMS Grammar: {t.capitalize()}", color=TASTE_COLORS[t], pad=5)

        ax_f = mp.panel("F", width=56, height=47, color_cycle="InterpOrderModels")
        shuf_pt = test_bundle.get("sequence_order", {}).get("shuffles", {}).get("per_taste", {})
        sh_rows = []
        for t in TASTES:
            tl = t.capitalize()
            cv_full = shuf_pt.get(t, {}).get("crossavor_abs_delta", {})
            cv_fix = shuf_pt.get(t, {}).get("crossavor_bio16_fixed_abs_delta", {})
            et_d = shuf_pt.get(t, {}).get("extratrees_abs_delta", {})
            sh_rows.append({"Taste": tl, "Model": "Crossavor (Full)", "Val": float(cv_full.get("estimate") or 0.0)})
            sh_rows.append({"Taste": tl, "Model": "Crossavor (ESM2+Chem)", "Val": float(cv_fix.get("estimate") or 0.0)})
            sh_rows.append({"Taste": tl, "Model": "Pep-Taste-Predictor", "Val": float(et_d.get("estimate") or 0.0)})
        df_sh = pd.DataFrame(sh_rows)
        m_ord = ["Crossavor (Full)", "Crossavor (ESM2+Chem)", "Pep-Taste-Predictor"]
        cns.barplot(
            data=df_sh, x="Taste", y="Val", hue="Model",
            order=[t.capitalize() for t in TASTES], hue_order=m_ord,
            add_tip=False, errorbar=None, ax=ax_f,
        )
        _, y_hi_f = ax_f.get_ylim()
        ax_f.set_ylim(0.0, max(0.20, y_hi_f) * 1.28)
        ax_f.set_xlabel("")
        ax_f.set_ylabel("Mean |Δlogit| (10x Shuffles)")
        ax_f.tick_params(axis="x", labelsize=6.0)
        ax_f.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=4.8, ncol=2)
        ax_f.grid(axis="y", linestyle="--", alpha=0.3)
        ax_f.set_title("Sequence-Order Sensitivity (Shuffles)", pad=5)

        fig = plt.gcf()
        return _save_pub_figure(fig, out_dir / "fig4_dms_grammar_and_sequence_order")


def _plot_fig5_architecture_and_geometry(
    oof_bundle: Optional[Dict[str, Any]],
    test_bundle: Dict[str, Any],
    split_y: Optional[np.ndarray],
    coords_2d: Optional[np.ndarray],
    out_dir: Path,
) -> List[Path]:
    with _style_context():
        mp = cns.multipanel(max_width=210, unit="mm")

        ax_a = mp.panel("A", width=80, height=54, color_cycle="InterpModalities", margin_right=14, margin_bottom=28)
        shap_te = test_bundle.get("shapley", {})
        shap_oo = (oof_bundle or {}).get("shapley", {})
        shap_pt = shap_te.get("shapley_auprc_per_taste", {})
        conv_disp = str(shap_te.get("conventional_label") or "Split-PLR")
        shap_method = str(shap_te.get("shapley_method") or "retrained_ablations")
        mod_disp_map = {"ESM2": "ESM2", "ChemBERTa": "ChemBERTa", "Bio16": conv_disp}
        if shap_pt:
            s_rows = []
            for t in TASTES:
                for m_name in ("ESM2", "ChemBERTa", "Bio16"):
                    s_rows.append({"Taste": t.capitalize(), "Modality": mod_disp_map[m_name], "Phi": float(shap_pt.get(t, {}).get(m_name, 0.0))})
            df_s = pd.DataFrame(s_rows)
            cns.barplot(
                data=df_s, x="Taste", y="Phi", hue="Modality",
                order=[t.capitalize() for t in TASTES], hue_order=["ESM2", "ChemBERTa", conv_disp],
                add_tip=False, errorbar=None, ax=ax_a,
            )
            ax_a.axhline(0.0, color="#334155", linewidth=0.75)
            y_lo, y_hi = ax_a.get_ylim()
            y_bot = min(0.0, y_lo)
            y_top_data = max(0.05, y_hi)
            y_span = y_top_data - y_bot
            ax_a.set_ylim(y_bot, y_top_data + 0.52 * y_span)
            ax_a.set_xlabel("")
            ax_a.set_ylabel("Shapley AUPRC Contribution (φ)")
            ax_a.legend(
                loc="upper center", bbox_to_anchor=(0.5, 0.995),
                frameon=False, fontsize=5.6, ncol=3, handlelength=1.1, columnspacing=1.0,
            )
            ax_a.grid(axis="y", linestyle="--", alpha=0.3)
            te_m = shap_te.get("shapley_auprc_macro", {})
            oo_m = shap_oo.get("shapley_auprc_macro", {})
            c_short = "P" if conv_disp == "Split-PLR" else ("R" if conv_disp == "Rich104" else "B")
            if te_m:
                txt = f"Macro φ | Test: E={te_m.get('ESM2', 0):.3f}, C={te_m.get('ChemBERTa', 0):.3f}, {c_short}={te_m.get('Bio16', 0):.3f}"
                if oo_m:
                    txt += f"  |  CV: E={oo_m.get('ESM2', 0):.3f}, C={oo_m.get('ChemBERTa', 0):.3f}, {c_short}={oo_m.get('Bio16', 0):.3f}"
                ax_a.text(
                    0.50, 0.855, txt, transform=ax_a.transAxes, va="top", ha="center", fontsize=4.8,
                    bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
                )
        else:
            ax_a.text(0.5, 0.5, "Modality ablation suite incomplete", ha="center", va="center", fontsize=7)
            ax_a.axis("off")
        shap_tag = "On-Manifold Perm." if shap_method == "on_manifold_marginal_permutation" else "Retrained Ablations"
        ax_a.set_title(f"8-Coalition Modality Shapley ({shap_tag})", pad=6)

        ax_b = mp.panel("B", width=80, height=54, color_cycle="InterpTastes", margin_bottom=28)
        geom = test_bundle.get("geometry", {})
        if coords_2d is not None and split_y is not None and len(coords_2d) == len(split_y):
            u_rows = []
            for j, t in enumerate(TASTES):
                idxs = np.where(split_y[:, j] == 1)[0]
                for i in idxs:
                    u_rows.append({"Dim1": float(coords_2d[i, 0]), "Dim2": float(coords_2d[i, 1]), "Taste": t.capitalize()})
            df_u = pd.DataFrame(u_rows)
            if not df_u.empty:
                cns.scatterplot(
                    data=df_u, x="Dim1", y="Dim2", hue="Taste",
                    hue_order=[t.capitalize() for t in TASTES], s=14, alpha=0.72, ax=ax_b,
                )
                proj = str(geom.get("projection_method", "umap")).upper()
                head_cka = geom.get("mean_head_pairwise_cka")
                badge = f"Shared Trunk + 5 Ortho Heads\nMean Head-Head CKA = {head_cka}"
                ax_b.text(
                    0.03, 0.96, badge, transform=ax_b.transAxes, va="top", ha="left", fontsize=5.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
                )
                ax_b.set_xlabel(f"{proj} 1")
                ax_b.set_ylabel(f"{proj} 2")
                ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.5, ncol=2)
        else:
            ax_b.text(0.5, 0.5, "No 2D trunk projection saved", ha="center", va="center", fontsize=7)
            ax_b.axis("off")
        ax_b.set_title("Shared Trunk Embedding Space", pad=6)

        mp.newline()

        ax_c = mp.panel("C", width=74, height=52, color_cycle="InterpTrunks", margin_right=42)
        cka_mat_raw = geom.get("head_pairwise_cka_matrix")
        if cka_mat_raw is not None:
            cka_arr = np.asarray(cka_mat_raw, dtype=np.float64)
            im_c = ax_c.imshow(cka_arr, cmap=SLATE_SEQ_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
            t_lbls = [t.capitalize() for t in TASTES]
            ax_c.set_xticks(range(len(TASTES)))
            ax_c.set_xticklabels(t_lbls, fontsize=6.4)
            ax_c.set_yticks(range(len(TASTES)))
            ax_c.set_yticklabels(t_lbls, fontsize=6.4)
            for r_i in range(cka_arr.shape[0]):
                for c_i in range(cka_arr.shape[1]):
                    v = cka_arr[r_i, c_i]
                    ax_c.text(
                        c_i, r_i, f"{v:.2f}", ha="center", va="center", fontsize=6.0,
                        color="white" if v > 0.62 else "#0F172A",
                        fontweight="bold" if r_i == c_i else "normal",
                    )
            cbar_c = plt.colorbar(im_c, ax=ax_c, fraction=0.045, pad=0.03)
            cbar_c.set_label("Debiased Linear CKA", fontsize=5.8)
            cbar_c.ax.tick_params(labelsize=5.5)
            ax_c.set_title("Pairwise Taste-Head Subspace Similarity (CKA)", pad=6)
        else:
            ax_c.text(0.5, 0.5, "No head CKA matrix saved", ha="center", va="center", fontsize=7)
            ax_c.axis("off")
            ax_c.set_title("Pairwise Taste-Head Subspace Similarity (CKA)", pad=6)

        ax_d = mp.panel("D", width=80, height=52, color_cycle="InterpTermCF")
        tcf = test_bundle.get("terminal_chemistry", test_bundle.get("terminal_cf", {}))
        cam = tcf.get("c_amidation", {}).get("per_taste_abs_delta_logit", {})
        nac = tcf.get("n_acetylation", {}).get("per_taste_abs_delta_logit", {})
        if cam or nac:
            t_rows = []
            for t in TASTES:
                tl = t.capitalize()
                t_rows.append({"Taste": tl, "Edit": "C-Amidation (-CONH2)", "Val": float(cam.get(t, {}).get("estimate") or 0.0)})
                t_rows.append({"Taste": tl, "Edit": "N-Acetylation (-NHCOCH3)", "Val": float(nac.get(t, {}).get("estimate") or 0.0)})
            df_tcf = pd.DataFrame(t_rows)
            cns.barplot(
                data=df_tcf, x="Taste", y="Val", hue="Edit",
                order=[t.capitalize() for t in TASTES], hue_order=["C-Amidation (-CONH2)", "N-Acetylation (-NHCOCH3)"],
                add_tip=False, errorbar=None, ax=ax_d,
            )
            _, y_hi_d = ax_d.get_ylim()
            ax_d.set_ylim(0.0, max(0.10, y_hi_d) * 1.24)
            ax_d.set_xlabel("")
            ax_d.set_ylabel("Mean |Δlogit| (ChemBERTa-Only)")
            ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.6, ncol=2)
            ax_d.grid(axis="y", linestyle="--", alpha=0.3)
        else:
            ax_d.text(0.5, 0.5, "No terminal counterfactuals", ha="center", va="center", fontsize=7)
            ax_d.axis("off")
        ax_d.set_title("Terminal Chemistry Counterfactuals (ChemBERTa-Only)", pad=6)

        fig = plt.gcf()
        return _save_pub_figure(fig, out_dir / "fig5_architecture_and_representation")


def _plot_fig6_hypotheses_and_logos(
    test_bundle: Dict[str, Any],
    dms_cv_by_pid: Optional[Dict[str, np.ndarray]],
    exemplars: Optional[Dict[str, Dict[str, Any]]],
    out_dir: Path,
) -> List[Path]:
    with _style_context():
        mp = cns.multipanel(max_width=240, unit="mm")

        ax_tr = mp.panel("A", width=92, height=48, color_cycle="InterpEnds", margin_right=16, margin_bottom=44)
        tsum = test_bundle.get("exopeptidase_truncations", test_bundle.get("truncations", {})).get("summary_by_taste", {})
        tr_rows = []
        for t in TASTES:
            tr_rows.append({"Taste": t.capitalize(), "End": "First N-terminal cut", "Delta": float(tsum.get(t, {}).get("mean_first_N_cut_delta_logit") or 0.0)})
            tr_rows.append({"Taste": t.capitalize(), "End": "First C-terminal cut", "Delta": float(tsum.get(t, {}).get("mean_first_C_cut_delta_logit") or 0.0)})
        df_tr = pd.DataFrame(tr_rows)
        cns.barplot(
            data=df_tr, x="Taste", y="Delta", hue="End",
            order=[t.capitalize() for t in TASTES], hue_order=["First N-terminal cut", "First C-terminal cut"],
            add_tip=False, errorbar=None, ax=ax_tr,
        )
        ax_tr.axhline(0.0, color="#334155", linewidth=0.75)
        ax_tr.set_xlabel("")
        ax_tr.set_ylabel("Mean Δlogit (1-Residue Cut)")
        ax_tr.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8)
        ax_tr.grid(axis="y", linestyle="--", alpha=0.3)
        ax_tr.set_title("Exopeptidase Terminal Cleavage Sensitivity (N vs. C)", pad=6)

        ax_ep = mp.panel("B", width=88, height=48, color_cycle="InterpNullVsObs", margin_bottom=44)
        ep = test_bundle.get("pairwise_epistasis", test_bundle.get("epistasis", {}))
        obs_s = ep.get("obs_abs_eps_sample", [])
        nul_s = ep.get("null_abs_eps_sample", [])
        if obs_s:
            obs_lbl = f"Crossavor (med={ep.get('obs_median_abs_epsilon')})"
            e_rows = [{"AbsEps": float(v), "Source": obs_lbl} for v in obs_s]
            h_ord = [obs_lbl]
            if nul_s:
                nul_lbl = f"Label-Perm Null (med={ep.get('null_median_abs_epsilon')})"
                e_rows.extend({"AbsEps": float(v), "Source": nul_lbl} for v in nul_s)
                h_ord.append(nul_lbl)
            df_ep = pd.DataFrame(e_rows)
            cns.histplot(
                data=df_ep, x="AbsEps", hue="Source", hue_order=h_ord,
                stat="density", common_norm=False, bins=22, alpha=0.58, ax=ax_ep,
            )
            ax_ep.set_xlabel("|Epistasis ε| (|Δ_AB − Δ_A − Δ_B|)")
            ax_ep.set_ylabel("Density")
            leg = ax_ep.get_legend()
            if leg is not None:
                leg.set_title("")
                leg.set_frame_on(True)
                for txt in leg.get_texts():
                    txt.set_fontsize(5.6)
        else:
            ax_ep.text(0.5, 0.5, "No epistasis pairs evaluated", ha="center", va="center", fontsize=7)
            ax_ep.axis("off")
        ax_ep.set_title("Pairwise Ala+Gly Epistasis vs. Null", pad=6)

        if dms_cv_by_pid and exemplars:
            for tier_idx, tier in enumerate(("best", "median")):
                mp.newline()
                for j, t in enumerate(TASTES):
                    lbl = chr(67 + tier_idx * 5 + j)
                    ax_l = mp.panel(
                        lbl, width=35, height=34,
                        margin_right=9 if j < 4 else 2,
                        margin_bottom=38 if tier_idx == 0 else 4,
                    )
                    item = exemplars.get(t, {}).get(tier)
                    if item and item["peptide_id"] in dms_cv_by_pid:
                        _draw_signed_dms_logo(
                            ax_l,
                            dms_cv_by_pid[item["peptide_id"]][j],
                            item["sequence"],
                            title=f"{t.capitalize()} ({tier})\n{item['peptide_id']} p={item['prob']:.2f}",
                        )
                        if len(item["sequence"]) >= 10:
                            ax_l.tick_params(axis="x", labelsize=4.6)
                        if j > 0:
                            ax_l.set_ylabel("")
                    else:
                        ax_l.axis("off")
                        ax_l.text(0.5, 0.5, f"{t.capitalize()} ({tier})\nN/A", ha="center", va="center", fontsize=6.5)

        fig = plt.gcf()
        return _save_pub_figure(fig, out_dir / "fig6_wetlab_hypotheses_and_exemplars")


def _plot_fig7_architectural_mechanics(
    oof_bundle: Optional[Dict[str, Any]],
    test_bundle: Dict[str, Any],
    out_dir: Path,
) -> List[Path]:
    archm = (
        test_bundle.get("architecture_mechanics")
        or (oof_bundle or {}).get("architecture_mechanics")
    )
    if not archm:
        return []
    with _style_context():
        mp = cns.multipanel(max_width=248, unit="mm")

        ax_a = mp.panel("A", width=78, height=52, color_cycle="InterpModalities", margin_right=16, margin_bottom=36)
        lg = archm.get("length_gate", {})
        by_reg = lg.get("by_length_regime", {})
        bnames = lg.get("branch_names", ["Peptide (ESM-2)", "Molecule (ChemBERTa-2)", "Physicochemical (Split-PLR)"])
        short_lbls = {
            "Peptide (ESM-2)": "Peptide",
            "Molecule (ChemBERTa)": "Molecule",
            "Molecule (ChemBERTa-2)": "Molecule",
            "Conventional (PLR Rich104)": "Split-PLR",
            "Physicochemical (Split-PLR)": "Split-PLR",
        }
        if lg.get("enabled") and by_reg:
            regimes = [r for r in ("<=3 AA", "4-8 AA", ">=9 AA") if r in by_reg]
            rows = []
            for r in regimes:
                for bn in bnames:
                    est = float((by_reg[r].get(bn) or {}).get("estimate") or 1.0)
                    rows.append({"Regime": r, "Branch": short_lbls.get(bn, bn), "Gate": est})
            df_lg = pd.DataFrame(rows)
            cns.barplot(
                data=df_lg, x="Regime", y="Gate", hue="Branch",
                order=regimes, hue_order=[short_lbls.get(b, b) for b in bnames],
                add_tip=False, errorbar=None, ax=ax_a,
            )
            ax_a.axhline(1.0, color="#64748B", linestyle="--", linewidth=0.75)
            _, yhi = ax_a.get_ylim()
            ax_a.set_ylim(0.0, max(1.35, yhi * 1.24))
            ax_a.set_xlabel("Peptide Length Regime")
            ax_a.set_ylabel("Mean Modality Gate (2σ)")
            ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=5.4, ncol=3)
            ax_a.grid(axis="y", linestyle="--", alpha=0.3)
        else:
            ax_a.text(0.5, 0.5, "LengthGate disabled", ha="center", va="center", fontsize=7)
            ax_a.axis("off")
        ax_a.set_title("Length-Conditioned 3-Branch Modality Gate", pad=6)

        ax_b = mp.panel("B", width=78, height=52, color_cycle="InterpTastes", margin_bottom=36)
        ps = archm.get("plr_skip_gates", {})
        if ps.get("enabled") and ps.get("per_taste"):
            pt = ps["per_taste"]
            has_eff = all("effective_skip_to_trunk_norm_ratio" in pt[t] for t in TASTES)
            if has_eff:
                vals = [float(pt[t]["effective_skip_to_trunk_norm_ratio"]) for t in TASTES]
                sds = [float(pt[t].get("effective_skip_to_trunk_norm_ratio_sd", 0.0)) for t in TASTES]
                y_lbl = "Effective Skip / Trunk Norm Ratio"
                p_title = "Per-Taste Effective Split-PLR Skip Reliance"
                fmt_str = "{:.2f}"
            else:
                vals = [float(pt[t]["mean_gate"]) for t in TASTES]
                sds = [float(pt[t]["sd_across_ckpts"]) for t in TASTES]
                y_lbl = "Mean Skip Gate σ(α_j)"
                p_title = "Per-Taste Direct Split-PLR Skip Reliance"
                fmt_str = "{:.2f}"
            x = np.arange(len(TASTES))
            cols = [TASTE_COLORS[t] for t in TASTES]
            bars = ax_b.bar(x, vals, yerr=sds, capsize=2.5, color=cols, alpha=0.88, edgecolor="#1E293B", linewidth=0.5)
            top_bar = max((v + s for v, s in zip(vals, sds)), default=0.5)
            for bar, v, s in zip(bars, vals, sds):
                ax_b.text(bar.get_x() + bar.get_width() / 2.0, v + s + 0.025 * max(top_bar, 0.4), fmt_str.format(v), ha="center", va="bottom", fontsize=5.8, fontweight="bold")
            if not has_eff:
                ax_b.axhline(0.50, color="#64748B", linestyle="--", linewidth=0.75)
            ax_b.set_xticks(x)
            ax_b.set_xticklabels([t.capitalize() for t in TASTES], fontsize=6.4)
            ax_b.set_ylim(0.0, top_bar * 1.24 + 0.04)
            ax_b.set_ylabel(y_lbl)
            ax_b.grid(axis="y", linestyle="--", alpha=0.3)
        else:
            p_title = "Per-Taste Direct Split-PLR Skip Reliance"
            ax_b.text(0.5, 0.5, "PLRSkip disabled in selected model", ha="center", va="center", fontsize=7)
            ax_b.axis("off")
        ax_b.set_title(p_title, pad=6)

        mp.newline()

        ax_c = mp.panel("C", width=78, height=62, margin_right=24)
        pf = archm.get("plr_frequency_spectrum", {})
        by_blk = pf.get("by_chemical_block", {})
        if pf.get("enabled") and by_blk:
            items = sorted(by_blk.items(), key=lambda kv: kv[1]["mean_abs_freq"])
            lbls = [k for k, _ in items]
            fvals = [float(v["mean_abs_freq"]) for _, v in items]
            y_pos = np.arange(len(lbls))
            ax_c.barh(y_pos, fvals, color=SLATE_600, alpha=0.90, edgecolor=EDGE_COL, linewidth=0.45)
            ax_c.set_yticks(y_pos)
            ax_c.set_yticklabels(lbls, fontsize=5.3)
            ax_c.set_xlabel("Mean Learned |PLR Frequency c_ij|")
            ax_c.grid(axis="x", linestyle="--", alpha=0.3)
        else:
            ax_c.text(0.5, 0.5, "Split-PLR encoder disabled", ha="center", va="center", fontsize=7)
            ax_c.axis("off")
        ax_c.set_title(f"Split-PLR Frequency Spectrum ({len(by_blk)} Continuous Blocks)", pad=6)

        ax_d = mp.panel("D", width=78, height=62)
        big_abs = (
            test_bundle.get("bio16_attribution", {}).get("block_ig_abs", {})
            or (oof_bundle or {}).get("bio16_attribution", {}).get("block_ig_abs", {})
        )
        if big_abs:
            b_names = sorted(
                big_abs.keys(),
                key=lambda k: -float(np.mean([big_abs[k].get(t, 0.0) for t in TASTES])),
            )
            hmat = np.array([[float(big_abs[b].get(t, 0.0)) for t in TASTES] for b in b_names], dtype=np.float64)
            col_sums = np.maximum(hmat.sum(axis=0, keepdims=True), 1e-12)
            hmat_pct = 100.0 * hmat / col_sums
            vmax_d = max(float(np.max(hmat_pct)), 10.0)
            im_d = ax_d.imshow(hmat_pct, cmap=SLATE_SEQ_CMAP, vmin=0.0, vmax=vmax_d, aspect="auto")
            for ri in range(len(b_names)):
                for ci in range(len(TASTES)):
                    v = hmat_pct[ri, ci]
                    ax_d.text(
                        ci, ri, f"{v:.1f}%", ha="center", va="center", fontsize=4.8,
                        color="white" if v > 0.58 * vmax_d else "#0F172A",
                    )
            ax_d.set_yticks(range(len(b_names)))
            ax_d.set_yticklabels(b_names, fontsize=5.0)
            ax_d.set_xticks(range(len(TASTES)))
            ax_d.set_xticklabels([t.capitalize() for t in TASTES], fontsize=6.0)
            cbar_d = plt.gcf().colorbar(im_d, ax=ax_d, fraction=0.045, pad=0.03)
            cbar_d.set_label("% Taste |IG| Share", fontsize=5.6)
            cbar_d.ax.tick_params(labelsize=5.2)
        else:
            ax_d.text(0.5, 0.5, "No Split-PLR block |IG| data", ha="center", va="center", fontsize=7)
            ax_d.axis("off")
        ax_d.set_title("Per-Taste Split-PLR & Schindler |IG| Specialization", pad=6)

        fig = plt.gcf()
        return _save_pub_figure(fig, out_dir / "fig7_architectural_mechanics")


def _plot_fig8_debittering_and_retrospective(
    test_bundle: Dict[str, Any],
    out_dir: Path,
) -> List[Path]:
    wl = test_bundle.get("wetlab_panels", {})
    cohorts = wl.get("cohorts", {})
    rv = wl.get("retrospective_validation", {})

    cohort_meta = [
        ("isosteric_charge_ablation", "Isosteric Charge", SLATE_900),
        ("sequence_order_reversal", "N<->C Reversal", SLATE_700),
        ("exopeptidase_minimal_core", "Exopeptidase Core", SLATE_500),
        ("epistatic_double_mutant", "Epistatic Double", SLATE_300),
        ("debittering_and_taste_switch", "Debitter / Switch", SLATE_100),
    ]

    with _style_context():
        mp = cns.multipanel(max_width=248, unit="mm")

        ax_a = mp.panel("A", width=86, height=58, margin_right=26, margin_bottom=30)
        sw_rows = [
            r for r in cohorts.get("debittering_and_taste_switch", [])
            if r.get("wt_prob") is not None and r.get("variant_prob") is not None
        ][:10]
        if sw_rows:
            y_positions = np.arange(len(sw_rows))[::-1]
            y_labels: List[str] = []
            for y_pos, r in zip(y_positions, sw_rows):
                t_col = TASTE_COLORS.get(str(r.get("target_taste", "bitter")), SLATE_900)
                wt_p = float(r["wt_prob"])
                va_p = float(r["variant_prob"])
                has_sec = (
                    r.get("secondary_taste") in TASTES
                    and r.get("secondary_wt_prob") is not None
                    and r.get("secondary_variant_prob") is not None
                )
                y_main = y_pos + (0.14 if has_sec else 0.0)
                ax_a.plot([wt_p, va_p], [y_main, y_main], color=t_col, linewidth=1.45, alpha=0.88, zorder=2)
                ax_a.scatter([wt_p], [y_main], s=26, facecolor="white", edgecolor=t_col, linewidth=1.1, zorder=4)
                ax_a.scatter([va_p], [y_main], s=30, facecolor=t_col, edgecolor="#0F172A", linewidth=0.5, zorder=5)
                if has_sec:
                    s_col = TASTE_COLORS.get(str(r["secondary_taste"]), "#A66B3D")
                    swt = float(r["secondary_wt_prob"])
                    sva = float(r["secondary_variant_prob"])
                    y_sec = y_pos - 0.16
                    ax_a.plot([swt, sva], [y_sec, y_sec], color=s_col, linewidth=1.15, linestyle="--", alpha=0.85, zorder=2)
                    ax_a.scatter([swt], [y_sec], s=18, marker="s", facecolor="white", edgecolor=s_col, linewidth=0.95, zorder=4)
                    ax_a.scatter([sva], [y_sec], s=20, marker="s", facecolor=s_col, edgecolor="#0F172A", linewidth=0.45, zorder=5)
                cons_txt = str(r.get("ckpt_sign_agreement", ""))
                if cons_txt:
                    ax_a.text(1.03, y_pos, cons_txt, va="center", ha="left", fontsize=5.2, color="#334155")
                mut_lbl = f"{r.get('wt_sequence', '')} ({r.get('mutation', '')})"
                if len(mut_lbl) > 20:
                    mut_lbl = f"{r.get('parent_id', '')} {r.get('mutation', '')}"
                y_labels.append(mut_lbl)
            ax_a.axvline(0.50, color="#64748B", linestyle="--", linewidth=0.8, zorder=1)
            ax_a.set_yticks(y_positions)
            ax_a.set_yticklabels(y_labels, fontsize=5.6)
            ax_a.set_ylim(-0.55, len(sw_rows) - 0.15 + 0.45)
            ax_a.set_xlim(-0.02, 1.22)
            ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
            ax_a.set_xlabel("Predicted Probability (Hollow = WT, Filled = Variant)")
            ax_a.grid(axis="x", linestyle="--", alpha=0.3)
            leg_handles = [
                plt.Line2D([0], [0], color=TASTE_COLORS["bitter"], lw=1.4, marker="o", markersize=4, label="Primary Taste"),
                plt.Line2D([0], [0], color=TASTE_COLORS["umami"], lw=1.2, ls="--", marker="s", markersize=3.5, label="Secondary Taste"),
            ]
            ax_a.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.45, 1.00), frameon=False, fontsize=5.3, ncol=2)
        else:
            ax_a.text(0.5, 0.5, "No debittering / switch candidates met filter", ha="center", va="center", fontsize=6.8)
            ax_a.axis("off")
        ax_a.set_title("Targeted Debittering & Taste-Class Switching (k/25 Ckpts)", pad=6)

        ax_b = mp.panel("B", width=78, height=58, margin_bottom=30)
        neu_pts: List[Tuple[float, float, str, str, float]] = []
        for c_key, c_lbl, c_col in cohort_meta:
            for r in cohorts.get(c_key, []):
                if r.get("predicted_delta_logit") is not None and r.get("neural_only_delta_logit") is not None:
                    neu_pts.append((
                        float(r["predicted_delta_logit"]),
                        float(r["neural_only_delta_logit"]),
                        c_lbl,
                        c_col,
                        float(r.get("ckpt_sign_agreement_pct", 0.0)),
                    ))
        if len(neu_pts) >= 3:
            xs = np.array([p[0] for p in neu_pts], dtype=np.float64)
            ys = np.array([p[1] for p in neu_pts], dtype=np.float64)
            lim = max(float(np.max(np.abs(xs))), float(np.max(np.abs(ys))), 0.6) * 1.20
            ax_b.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=0.75)
            ax_b.axvline(0.0, color="#94A3B8", linestyle=":", linewidth=0.75)
            ax_b.plot([-lim, lim], [-lim, lim], color="#CBD5E1", linestyle="--", linewidth=0.8)
            plotted_lbls = set()
            for x_v, y_v, c_lbl, c_col, agr in neu_pts:
                lbl = c_lbl if c_lbl not in plotted_lbls else None
                plotted_lbls.add(c_lbl)
                ax_b.scatter(
                    [x_v], [y_v],
                    s=34 if agr >= 80.0 else 20,
                    color=c_col,
                    edgecolor="#0F172A" if agr >= 80.0 else "white",
                    linewidth=0.65,
                    alpha=0.88,
                    label=lbl,
                    zorder=4,
                )
            sign_agree = int(np.sum((xs * ys) > 0.0))
            r_val = float(np.corrcoef(xs, ys)[0, 1]) if (np.std(xs) > 1e-8 and np.std(ys) > 1e-8) else 0.0
            ax_b.text(
                0.04, 0.96,
                f"Sign agree: {sign_agree}/{len(xs)} ({100.0 * sign_agree / len(xs):.0f}%)\nPearson r = {r_val:.2f}",
                transform=ax_b.transAxes, va="top", ha="left", fontsize=5.3,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
            )
            ax_b.set_xlim(-lim, lim)
            ax_b.set_ylim(-lim, lim)
            ax_b.set_xlabel("Full Crossavor Δlogit")
            ax_b.set_ylabel("Neural-Only Δlogit (Split-PLR Fixed)")
            ax_b.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=4.8, ncol=1, handletextpad=0.3, borderpad=0.3)
            ax_b.grid(True, linestyle="--", alpha=0.28)
        else:
            ax_b.text(0.5, 0.5, "Insufficient equal-length neural deltas", ha="center", va="center", fontsize=6.8)
            ax_b.axis("off")
        ax_b.set_title("Neural (ESM-2 + ChemBERTa) vs. Full Variant Δlogit", pad=6)

        mp.newline()

        ax_c = mp.panel("C", width=86, height=56, margin_right=26)
        flip_rows: List[Dict[str, Any]] = []
        for h in rv.get("hits", []):
            for fd in h.get("flip_details", []):
                flip_rows.append({
                    "label": f"{h['wt_sequence']}->{h['variant_sequence']} ({fd['taste'][:3].capitalize()})",
                    "delta_logit": float(fd["pred_delta_logit"]),
                    "true_delta_y": int(fd["true_delta_y"]),
                    "concordant": bool(fd["concordant"]),
                    "split": str(h.get("matched_split", "train")),
                })
        flip_rows.sort(key=lambda d: (0 if d["split"] == "test" else 1, -abs(d["delta_logit"])))
        show_flips = flip_rows[:12]
        if show_flips:
            y_f = np.arange(len(show_flips))[::-1]
            vals_f = [d["delta_logit"] for d in show_flips]
            cols_f = [
                (SLATE_900 if d["split"] == "test" else SLATE_400)
                if d["concordant"] else "#B0BEC5"
                for d in show_flips
            ]
            bars_f = ax_c.barh(y_f, vals_f, color=cols_f, alpha=0.90, edgecolor=EDGE_COL, linewidth=0.45)
            for b_f, d in zip(bars_f, show_flips):
                if not d["concordant"]:
                    b_f.set_hatch("///")
            ax_c.axvline(0.0, color="#334155", linewidth=0.8)
            max_f = max(max(abs(v) for v in vals_f), 0.5)
            for yp, d in zip(y_f, show_flips):
                dir_tag = "+1" if d["true_delta_y"] > 0 else "-1"
                sp_tag = "Test" if d["split"] == "test" else "Train"
                x_txt = d["delta_logit"] + (0.04 * max_f if d["delta_logit"] >= 0 else -0.04 * max_f)
                ha_t = "left" if d["delta_logit"] >= 0 else "right"
                ax_c.text(x_txt, yp, f"({dir_tag}, {sp_tag})", va="center", ha=ha_t, fontsize=4.9, color="#334155")
            ax_c.set_yticks(y_f)
            ax_c.set_yticklabels([d["label"] for d in show_flips], fontsize=5.3)
            ax_c.set_ylim(-0.85, len(show_flips) - 0.35)
            ax_c.set_xlim(-max_f * 1.95, max_f * 1.95)
            ax_c.set_xlabel("Predicted Δlogit on Rediscovered Curated Variants")
            te_ev = int(rv.get("test_label_flip_events", 0) or 0)
            te_ok = int(rv.get("test_label_flip_concordant", 0) or 0)
            all_ev = int(rv.get("all_label_flip_events", 0) or 0)
            all_ok = int(rv.get("all_label_flip_concordant", 0) or 0)
            te_str = f"Unseen Test: {te_ok}/{te_ev} ({100.0 * te_ok / te_ev:.0f}%)" if te_ev > 0 else "Unseen Test: 0/0"
            all_str = f"All Curated: {all_ok}/{all_ev} ({100.0 * all_ok / all_ev:.0f}%)" if all_ev > 0 else "All: 0/0"
            ax_c.text(
                0.50, 0.03, f"{te_str}  |  {all_str}",
                transform=ax_c.transAxes, va="bottom", ha="center", fontsize=5.1,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
            )
            ax_c.grid(axis="x", linestyle="--", alpha=0.3)
        else:
            ax_c.text(0.5, 0.5, "No curated label-flip hits rediscovered", ha="center", va="center", fontsize=6.8)
            ax_c.axis("off")
        ax_c.set_title("Retrospective Rediscovery of Curated Taste-Label Flips", pad=6)

        ax_d = mp.panel("D", width=78, height=56)
        c_names: List[str] = []
        tot_cnts: List[int] = []
        hi_cnts: List[int] = []
        uni_cnts: List[int] = []
        for c_key, c_lbl, _c_col in cohort_meta:
            items = cohorts.get(c_key, [])
            c_names.append(c_lbl)
            tot_cnts.append(len(items))
            hi_cnts.append(sum(1 for r in items if float(r.get("ckpt_sign_agreement_pct", 0.0)) >= 80.0))
            uni_cnts.append(sum(1 for r in items if float(r.get("ckpt_sign_agreement_pct", 0.0)) >= 99.9))
        if sum(tot_cnts) > 0:
            y_c = np.arange(len(c_names))[::-1]
            ax_d.barh(y_c, tot_cnts, color=SLATE_100, edgecolor=EDGE_COL, linewidth=0.5, label="Total Novel")
            ax_d.barh(y_c, hi_cnts, color=SLATE_400, edgecolor=EDGE_COL, linewidth=0.5, label=">=80% (>=20/25)")
            ax_d.barh(y_c, uni_cnts, color=SLATE_900, edgecolor=EDGE_COL, linewidth=0.5, label="25/25 Unanimous")
            max_cnt = max(tot_cnts) if tot_cnts else 1
            for yp, tot, hi, uni in zip(y_c, tot_cnts, hi_cnts, uni_cnts):
                ax_d.text(tot + max_cnt * 0.04 + 0.08, yp, f"{uni}/{hi}/{tot}", va="center", ha="left", fontsize=5.3, color="#0F172A")
            ax_d.set_yticks(y_c)
            ax_d.set_yticklabels(c_names, fontsize=5.6)
            ax_d.set_ylim(-0.6, len(c_names) + 0.55)
            ax_d.set_xlim(0, max_cnt * 1.42 + 0.8)
            ax_d.set_xlabel("Novel SPPS Candidates (25/25 / >=80% / Total)")
            ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, 1.00), frameon=False, fontsize=4.9, ncol=3, handlelength=1.0, columnspacing=0.8)
            ax_d.grid(axis="x", linestyle="--", alpha=0.3)
        else:
            ax_d.text(0.5, 0.5, "No SPPS candidates exported", ha="center", va="center", fontsize=6.8)
            ax_d.axis("off")
        ax_d.set_title("25-Checkpoint Consensus Across 5 Novel SPPS Cohorts", pad=6)

        fig = plt.gcf()
        return _save_pub_figure(fig, out_dir / "fig8_debittering_and_retrospective")


def _render_single_peptide_card(
    pid: str,
    seq: str,
    can_smiles: str,
    taste_idx: int,
    dms_mat: np.ndarray,
    atom_eg: Optional[np.ndarray],
    out_png: Path,
) -> Path:
    """Render 3-panel card: signed DMS logo, 20xL DMS heatmap, and 2D RDKit atom saliency."""
    t_name = TASTES[taste_idx]
    with _style_context():
        fig = plt.figure(figsize=(8.4, 7.8), facecolor="white")
        gs = gridspec.GridSpec(3, 1, height_ratios=[1.0, 1.45, 1.35], hspace=0.40)

        ax_logo = fig.add_subplot(gs[0])
        _draw_signed_dms_logo(ax_logo, dms_mat, seq, title=f"{pid} ({seq}) - {t_name.capitalize()} Signed DMS Logo")

        ax_hm = fig.add_subplot(gs[1])
        ord_idx = [AA_LIST.index(aa) for aa in AA_CHEM_ORDER]
        hm = dms_mat[:, ord_idx].T
        vmax = max(float(np.max(np.abs(hm))), 0.25)
        im = ax_hm.imshow(hm, cmap=NEUTRAL_DIV_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
        for bnd in AA_CHEM_BOUNDARIES:
            ax_hm.axhline(bnd, color="white", lw=0.6, alpha=0.85)
        ax_hm.set_yticks(range(20))
        ax_hm.set_yticklabels(AA_CHEM_ORDER, fontsize=6.2)
        ax_hm.set_xticks(range(len(seq)))
        ax_hm.set_xticklabels([f"{seq[i]}{i + 1}" for i in range(len(seq))], fontsize=7.2)
        ax_hm.set_ylabel("Mutant AA", fontsize=7.5)
        ax_hm.set_title("Single-Substitution Multimodal DMS (Δlogit)", fontsize=8.2, fontweight="bold", loc="left")
        fig.colorbar(im, ax=ax_hm, fraction=0.025, pad=0.02)

        ax_mol = fig.add_subplot(gs[2])
        ax_mol.axis("off")
        if atom_eg is not None:
            try:
                from PIL import Image
                from rdkit.Chem import rdDepictor
                from rdkit.Chem.Draw import rdMolDraw2D

                ref = map_peptide_atoms_to_residues_and_groups(seq, canonical_smiles=can_smiles)
                mol = ref["mol"]
                rdDepictor.Compute2DCoords(mol)
                a_vals = np.asarray(atom_eg, dtype=np.float64)
                lim = max(float(np.max(np.abs(a_vals))), 1e-4)
                cmap = NEUTRAL_DIV_CMAP
                atom_cols = {}
                for a_i in range(mol.GetNumAtoms()):
                    norm_v = 0.5 + 0.45 * float(np.clip(a_vals[a_i] / lim, -1.0, 1.0))
                    rgba = cmap(norm_v)
                    atom_cols[a_i] = (float(rgba[0]), float(rgba[1]), float(rgba[2]))

                drawer = rdMolDraw2D.MolDraw2DCairo(900, 320)
                drawer.DrawMolecule(mol, highlightAtoms=list(atom_cols.keys()), highlightAtomColors=atom_cols)
                drawer.FinishDrawing()
                img = Image.open(io.BytesIO(drawer.GetDrawingText()))
                ax_mol.imshow(img)
                ax_mol.set_title("2D Heavy-Atom ChemBERTa-2 Canonical-SMILES Expected Gradients", fontsize=8.2, fontweight="bold", loc="left")
            except Exception as exc:
                ax_mol.text(0.5, 0.5, f"2D RDKit render unavailable: {exc}", ha="center", va="center", fontsize=7.5)
        else:
            ax_mol.text(0.5, 0.5, "Heavy-atom attribution not computed for this sample", ha="center", va="center", fontsize=7.5)

        out_png.parent.mkdir(parents=True, exist_ok=True)
        cns.savefig(out_png, fig=fig, dpi=220, transparent=False, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
        return out_png


def _write_interpretability_report(
    oof_bundle: Optional[Dict[str, Any]],
    test_bundle: Dict[str, Any],
    ledger: Dict[str, Any],
    fig_dir: Path,
    report_path: Path,
) -> Path:
    lines: List[str] = [
        "# Crossavor Mechanistic Interpretability & Audit Report",
        "",
        "## 1. Automated Mechanistic Claims Ledger (5-Fold CV + Held-Out Test)",
        "",
        "| Mechanism | Status | 5-Fold CV Estimate (q_BH) | Held-Out Test Estimate [95% CI] (q_BH) | Automated Verdict |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]

    for c in ledger.get("claims", {}).values():
        oof_str = f"{c['oof_estimate']:.4f} (q={c['oof_q_bh']:.4f})" if c.get("oof_estimate") is not None and c.get("oof_q_bh") is not None else "-"
        if c.get("test_estimate") is not None:
            ci_s = f" [{c['test_ci'][0]:.3f}, {c['test_ci'][1]:.3f}]" if c.get("test_ci") else ""
            q_s = f" (q={c['test_q_bh']:.4f})" if c.get("test_q_bh") is not None else ""
            te_str = f"{c['test_estimate']:.4f}{ci_s}{q_s}"
        else:
            te_str = "-"
        mech_label = c.get("label") or c["claim_id"].replace("_", " ").title()
        lines.append(f"| {mech_label} | **{STATUS_LABELS.get(c['status'], c['status'])}** | {oof_str} | {te_str} | {c['reason']} |")

    lines.extend([
        "",
        "## 2. Publication Figures (cnsplots, 300-DPI PNG)",
        "",
        "- **Figure 1 (`fig1_behavioral_rules_and_ledger`)**: Pre-specified biochemical taste mechanisms (5-Fold CV vs. Held-Out Test) and Automated Claims Ledger.",
        "- **Figure 2 (`fig2_natural_sar_and_stratified`)**: Fold-matched single-substitution matched pairs, anagram pairs (5-Fold CV vs. Held-Out Test), and stratified Macro-AUPRC across 3 models.",
        "- **Figure 3 (`fig3_multistream_attributions_sanity`)**: Split-PLR (130-d) length-conditional block permutation (5-Fold CV vs. Held-Out Test), ChemBERTa 9-class SMARTS enrichment vs. exact element-matched null, cross-stream convergence vs. random-direction null, Adebayo randomization, and IG->DMS faithfulness.",
        "- **Figure 4 (`fig4_dms_grammar_and_sequence_order`)**: Global physicochemical-ordered 20x20 DMS substitution grammars and fixed-composition sequence-order sensitivity (Full Crossavor and ESM-2+ChemBERTa-only).",
        "- **Figure 5 (`fig5_architecture_and_representation`)**: Exact 8-coalition modality Shapley decomposition, shared-trunk embedding (precomputed cosine UMAP), pairwise Taste-Head subspace similarity (per-checkpoint Debiased CKA), and exact terminal chemistry counterfactuals.",
        "- **Figure 6 (`fig6_wetlab_hypotheses_and_exemplars`)**: Exopeptidase N/C cleavage sensitivity, pairwise Ala+Gly epistasis vs. label-permutation null, and deterministic best-vs-median signed DMS sequence logos.",
        "- **Figure 7 (`fig7_architectural_mechanics`)**: Crossavor-native mechanisms: `LengthGate` trajectories across peptide length regimes, Per-Taste effective `PLRSkip` reliance, `Split-PLR` learned frequency spectrum, and per-taste Split-PLR & Schindler `|IG|` specialization heatmap.",
        "- **Figure 8 (`fig8_debittering_and_retrospective`)**: Targeted single-mutation debittering & taste-class switching (WT -> Variant probability shifts), neural-only vs. full Crossavor Δlogit agreement, retrospective rediscovery of curated taste-label flips, and 25-checkpoint directional consensus across all 5 strictly novel SPPS cohorts.",
        "",
        "## 3. Architectural & Sanity Summary (Held-Out Test)",
        "",
    ])

    pre = test_bundle.get("pre_attribution_assertions", test_bundle.get("pre_assertions", {}))
    if pre:
        lines.append(
            f"- **Pre-attribution invariants:** ESM-2 min cosine `{pre.get('esm_reencode_min_cosine')}`, "
            f"ChemBERTa min cosine `{pre.get('chem_reencode_min_cosine')}`, "
            f"atom-token alignment pass rate `{pre.get('atom_alignment_pass_rate')}` "
            f"(`{pre.get('n_views_checked')}` canonical SMILES), "
            f"`trunk_dims={pre.get('trunk_dims_in_checkpoints')}`, "
            f"`head_hidden_dims={pre.get('head_hidden_dims_in_checkpoints')}`."
        )
    geom = test_bundle.get("geometry", {})
    if geom:
        lines.append(
            f"- **Trunk & head geometry (Shared Trunk):** Mean pairwise Taste-Head Debiased CKA = `{geom.get('mean_head_pairwise_cka')}`."
        )
    archm = test_bundle.get("architecture_mechanics") or {}
    if archm:
        lg_sp = archm.get("length_gate", {}).get("spearman_vs_length", {})
        if lg_sp:
            sp_str = ", ".join(f"{k}: mean={v['global_mean']}, rho_len={v['spearman']}" for k, v in lg_sp.items())
            lines.append(f"- **Crossavor `LengthGate`:** {sp_str}.")
        ps = archm.get("plr_skip_gates", {})
        if ps.get("enabled") and ps.get("per_taste"):
            ps_str = ", ".join(
                f"{t}=gate:{ps['per_taste'][t]['mean_gate']:.3f}"
                + (f"/norm_ratio:{ps['per_taste'][t]['effective_skip_to_trunk_norm_ratio']:.2f}" if "effective_skip_to_trunk_norm_ratio" in ps["per_taste"][t] else "")
                for t in TASTES
            )
            lines.append(f"- **Crossavor Per-Taste `PLRSkip` Reliance:** {ps_str}.")
        pf = archm.get("plr_frequency_spectrum", {})
        if pf.get("enabled"):
            top3 = [f"{d['feature']} ({d['mean_abs_freq']:.2f})" for d in pf.get("top12_highest_freq_features", [])[:5]]
            lines.append(f"- **Crossavor `Split-PLR` Learned Frequencies:** global mean `|c|={pf.get('global_mean_abs_freq')}`, max `|c|={pf.get('global_max_abs_freq')}`; top-5 descriptors: {', '.join(top3)}.")
        ty = archm.get("tyche_attention", {})
        if ty.get("tta_10view_enabled") and ty.get("tta10_macro_auprc") is not None:
            lines.append(
                f"- **Tyche 10-View SMILES TTA:** Macro-AUPRC `{ty.get('canonical_macro_auprc')}` -> `{ty.get('tta10_macro_auprc')}` "
                f"(Δ=`{ty.get('delta_macro_auprc'):+.4f}`), Macro-MCC Δ=`{ty.get('delta_macro_mcc05'):+.4f}`."
            )
        elif ty.get("attention_recorded"):
            lines.append(f"- **Tyche 10-View Attention:** canonical weight `{ty.get('canonical_view_weight_mean')}`, normalized entropy `{ty.get('normalized_entropy_mean')}`.")
    sh_spl = test_bundle.get("bio16_attribution", {}).get("split_plr_attribution_shares", {})
    if sh_spl.get("overall"):
        ov = sh_spl["overall"]
        sh3 = sh_spl.get("short_le3", {})
        lines.append(
            f"- **Split-PLR 130-d `|IG|` Family Shares:** Continuous PLR `{ov.get('continuous_plr_78d', 0)*100:.1f}%` vs Binary Linear `{ov.get('binary_linear_52d', 0)*100:.1f}%`; "
            f"Schindler-26 share `{ov.get('schindler_short26_26d', 0)*100:.1f}%` overall (`{sh3.get('schindler_short26_26d', 0)*100:.1f}%` on short `<=3 AA` peptides)."
        )
    null_r = test_bundle.get("label_perm_null", {})
    if null_r:
        lines.append(
            f"- **Label-permutation null ({null_r.get('n_runs')} runs):** mean Test Macro-AUPRC = `{null_r.get('mean_null_test_macro_auprc', null_r.get('mean_null_macro_auprc'))}` "
            f"vs. prevalence baseline `{null_r.get('test_prevalence_macro', null_r.get('prevalence_macro_baseline'))}` "
            f"(collapsed=`{null_r.get('collapsed_to_chance', null_r.get('collapse_to_chance_verified'))}`)."
        )

    wl = test_bundle.get("wetlab_panels", {})
    if wl:
        rv = wl.get("retrospective_validation", {})
        cohorts_d = wl.get("cohorts", {})
        lines.extend([
            "",
            "## 4. Prospective Wet-Lab Validation Cohorts & Retrospective Rediscovery",
            "",
            f"> **Safety & Ethics Disclaimer:** {wl.get('disclaimer', '')}",
            "",
            f"- Total strictly novel SPPS candidates exported to `{wl.get('spps_csv', 'wetlab_spps_candidates.csv')}`: **{wl.get('n_total_candidates', 0)}** "
            f"(>=80% 25-checkpoint directional consensus: **{wl.get('n_high_consensus_ge80pct', 0)}**; unanimous 25/25: **{wl.get('n_unanimous_25of25', 0)}**)",
            f"- Cohort counts: isosteric charge ablation={len(cohorts_d.get('isosteric_charge_ablation', []))}, "
            f"N<->C reversals={len(cohorts_d.get('sequence_order_reversal', []))}, "
            f"exopeptidase minimal cores={len(cohorts_d.get('exopeptidase_minimal_core', []))}, "
            f"epistatic double mutants={len(cohorts_d.get('epistatic_double_mutant', []))}, "
            f"targeted debittering & taste-class switches={len(cohorts_d.get('debittering_and_taste_switch', []))}.",
        ])
        if rv and rv.get("n_total_hits", 0) > 0:
            lines.append(
                f"- **Retrospective experimental rediscovery (`{rv.get('retrospective_csv', 'retrospective_literature_hits.csv')}`):** "
                f"**{rv.get('n_total_hits')}** in-silico variants matched curated peptides (**{rv.get('n_test_hits')}** strictly unseen held-out test hits, "
                f"**{rv.get('n_train_hits')}** train hits); held-out test label-flip directional concordance = "
                f"`{rv.get('test_label_flip_concordant')}/{rv.get('test_label_flip_events')}` (`{rv.get('test_flip_concordance_rate')}`)."
            )

    _ = (oof_bundle, fig_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _render_card_worker(task: Tuple[str, str, str, int, np.ndarray, Optional[np.ndarray], Path]) -> str:
    pid, seq, smi, t_idx, dms_mat, a_eg, out_png = task
    return str(_render_single_peptide_card(pid, seq, smi, t_idx, dms_mat, a_eg, out_png))


def render_per_sample_gallery(
    split_data: Dict[str, Any],
    dms_npz: Optional[Dict[str, np.ndarray]],
    atom_eg_npz: Optional[Dict[str, np.ndarray]],
    out_dir: Path,
    workers: int = 4,
) -> List[str]:
    """Render per-peptide DMS + 2D RDKit heavy-atom saliency cards in parallel."""
    if dms_npz is None:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    y = split_data["y"]
    tasks: List[Tuple[str, str, str, int, np.ndarray, Optional[np.ndarray], Path]] = []
    for i, (pid, seq, smi) in enumerate(zip(split_data["peptide_ids"], split_data["sequences"], split_data["canonical_smiles"])):
        dms_key = f"dms_{pid}"
        if dms_key not in dms_npz:
            continue
        pos_tastes = [j for j in range(len(TASTES)) if y[i, j] == 1]
        t_idx = pos_tastes[0] if pos_tastes else 0
        atom_key = f"atom_{pid}"
        a_eg = atom_eg_npz[atom_key][t_idx] if (atom_eg_npz is not None and atom_key in atom_eg_npz) else None
        tasks.append((pid, seq, smi, t_idx, dms_npz[dms_key][t_idx], a_eg, out_dir / f"{pid}_{TASTES[t_idx]}.png"))
    if not tasks:
        return []
    if workers <= 1:
        return [_render_card_worker(t) for t in tasks]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_render_card_worker, tasks))


def compile_interpretability_report(
    oof_results: Optional[Dict[str, Any]],
    test_results: Dict[str, Any],
    claims_ledger: Dict[str, Any],
    generated_figs: Sequence[str],
    report_path: Path,
) -> Path:
    """Compile automated Markdown interpretability report from OOF + Test JSON bundles."""
    _ = generated_figs
    return _write_interpretability_report(oof_results, test_results, claims_ledger, report_path.parent / "figures" / "interpretability", report_path)


def generate_all_interpretability_figures(
    oof_results: Optional[Dict[str, Any]],
    test_results: Dict[str, Any],
    claims_ledger: Dict[str, Any],
    fig_dir: Path,
    dms_mat20: Optional[np.ndarray] = None,
    coords_2d: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    dms_npz: Optional[Dict[str, np.ndarray]] = None,
) -> List[str]:
    """Generate all 8 unified native-cnsplots publication figures (300-DPI PNG)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    dms_pack = dict(dms_npz) if dms_npz is not None else {}
    if dms_mat20 is not None and "mat20_cv" not in dms_pack:
        dms_pack["mat20_cv"] = dms_mat20

    dms_cv_by_pid = {k[4:]: arr for k, arr in dms_pack.items() if k.startswith("dms_")}
    exemplars = test_results.get("exemplar_logos") or (oof_results or {}).get("exemplar_logos")

    saved: List[Path] = []
    saved.extend(_plot_fig1_rules_and_ledger(oof_results, test_results, claims_ledger, fig_dir))
    saved.extend(_plot_fig2_natural_sar_and_stratified(oof_results, test_results, fig_dir))
    saved.extend(_plot_fig3_attributions_and_sanity(oof_results, test_results, fig_dir))
    saved.extend(_plot_fig4_dms_grammar_and_order(test_results, dms_pack or None, fig_dir))
    saved.extend(_plot_fig5_architecture_and_geometry(oof_results, test_results, y_test, coords_2d, fig_dir))
    saved.extend(_plot_fig6_hypotheses_and_logos(test_results, dms_cv_by_pid or None, exemplars, fig_dir))
    saved.extend(_plot_fig7_architectural_mechanics(oof_results, test_results, fig_dir))
    saved.extend(_plot_fig8_debittering_and_retrospective(test_results, fig_dir))
    return [str(p) for p in saved]
