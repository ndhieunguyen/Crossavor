"""
src/interpretability/mutagenesis.py
Multimodal In-Silico Mutagenesis, Behavioral SAR Rules & Faithfulness Audits
Provides:
  - `run_full_multimodal_dms`: Full 19-substitution DMS across all 3 streams and
    fold-matched comparators (`ExtraTrees`), producing per-peptide
    `(5, L, 20)` Δlogit tensors and rule-evaluation records.
  - `run_targeted_oof_rules_suite`: Fast targeted OOF mutant generator for full-cohort
    calibration of pre-specified peptide taste-chemistry hypotheses.
  - `run_isosteric_charge_scan`: Charge ablation (`E->Q, D->N, K->Q, R->Q`) vs.
    charge-preserving controls (`E<->D, K<->R`).
  - `run_sequence_order_controls`: 10x composition-preserving random shuffles and
    exact N<->C reversals (both natural and Bio16-fixed counterfactuals).
  - `evaluate_matched_pairs_and_anagrams`: Fold-strict natural single-substitution
    matched pairs and anagram pairs across Crossavor, ExtraTrees, and FART.
  - `evaluate_behavioral_rules`: Pre-specified biochemical SAR hypotheses with
    cluster-bootstrap CIs, Benjamini-Hochberg FDR, and TOST equivalence on the
    charge-preserving negative control.
  - `run_ig_to_dms_faithfulness`: Non-circular IG -> DMS perturbation faithfulness
    (`k = 1, 2, 3` top vs. bottom/mean attributed positions).
  - `run_checkpoint_attribution_stability`: Pairwise Bio16 gradient stability
    across seeds within folds and across folds.
  - `run_dms_comparator_and_context_analysis`: Global 20x20 substitution matrices
    across Crossavor and ExtraTrees plus per-position context IQR.
  - `select_oof_exemplar_logos`: Deterministic best-vs-median true-positive selection.
  - `evaluate_stratified_performance`: Fold-matched stratified AUPRC across peptide
    length bins (`<=3 AA`, `4-8 AA`, `>=9 AA`) and multi-taste vs. mono-taste strata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import average_precision_score

from src.interpretability.core import (
    AA_LIST,
    BULKY_HYDRO_AA,
    PROJECT_ROOT,
    ComparatorSuite,
    LiveMultimodalEncoder,
    benjamini_hochberg,
    cluster_bootstrap_mean,
    cluster_bootstrap_partial_spearman,
    compute_ney_q,
    find_anagram_pairs,
    find_single_sub_pairs,
    forward_ckpt_tensor,
    length_bin_label,
    load_cached_baseline_probs,
    scale_bio16_for_ckpt,
    score_crossavor_bundle,
    tost_equivalence_cluster,
    vertex_bootstrap_pair_mean,
    vertex_bootstrap_pair_rate,
    vertex_bootstrap_pair_weights,
)
from src.models.crossavor import TASTES


def run_full_multimodal_dms(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    encoder: LiveMultimodalEncoder,
    comparators: ComparatorSuite,
    sample_indices: Optional[Sequence[int]] = None,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """
    Score all 19 single-residue substitutions at every position across ESM-2,
    ChemBERTa Canonical SMILES, Bio16, and ExtraTrees (432-d).
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    y = split_data["y"]
    clusters = split_data["clusters"]
    folds = split_data["folds"]
    indices = list(sample_indices) if sample_indices is not None else list(range(len(seqs)))
    sub_folds = folds[indices] if folds is not None else None

    wt_cv = score_crossavor_bundle(
        loaded_ckpts,
        split_data,
        indices=np.array(indices, dtype=int),
        folds=sub_folds,
        fold_matched=fold_matched,
        overrides={"mol_tyche": None},
    )
    wt_comp = comparators.predict(split_data["bio432"][indices], folds=sub_folds, fold_matched=fold_matched)
    wt_cv_lg = wt_cv["logits"]
    wt_et_lg = wt_comp["extratrees"]["logits"]

    aa_to_idx = {aa: idx for idx, aa in enumerate(AA_LIST)}
    mut_records: List[Tuple[int, int, int, int, str]] = []
    for out_i, orig_i in enumerate(indices):
        seq = seqs[orig_i]
        for pos, wt_aa in enumerate(seq):
            wt_ai = aa_to_idx[wt_aa]
            for mut_ai, mut_aa in enumerate(AA_LIST):
                if mut_aa == wt_aa:
                    continue
                mut_records.append((out_i, pos, wt_ai, mut_ai, seq[:pos] + mut_aa + seq[pos + 1 :]))

    mut_seqs = [r[4] for r in mut_records]
    mut_folds = np.array([int(folds[indices[r[0]]]) for r in mut_records], dtype=int) if folds is not None else None

    enc_mut = encoder.encode_sequences(mut_seqs, batch_size=batch_size)
    pred_cv_lg = score_crossavor_bundle(
        loaded_ckpts, enc_mut,
        folds=mut_folds, fold_matched=fold_matched,
    )["logits"]
    pred_comp = comparators.predict(enc_mut["bio432"], folds=mut_folds, fold_matched=fold_matched)
    pred_et_lg = pred_comp["extratrees"]["logits"]

    dms_cv_by_pid: Dict[str, np.ndarray] = {pids[i]: np.zeros((len(TASTES), len(seqs[i]), 20), dtype=np.float32) for i in indices}
    dms_et_by_pid: Dict[str, np.ndarray] = {pids[i]: np.zeros((len(TASTES), len(seqs[i]), 20), dtype=np.float32) for i in indices}

    rule_rows: List[Dict[str, Any]] = []
    for k, (out_i, pos, wt_ai, mut_ai, _) in enumerate(mut_records):
        orig_i = indices[out_i]
        pid = pids[orig_i]
        seq = seqs[orig_i]
        d_cv = pred_cv_lg[k] - wt_cv_lg[out_i]
        d_et = pred_et_lg[k] - wt_et_lg[out_i]
        dms_cv_by_pid[pid][:, pos, mut_ai] = d_cv
        dms_et_by_pid[pid][:, pos, mut_ai] = d_et
        rule_rows.append({
            "orig_idx": int(orig_i),
            "peptide_id": pid,
            "cluster": str(clusters[orig_i]),
            "length": len(seq),
            "pos": int(pos),
            "is_cterm": bool(pos == len(seq) - 1),
            "is_nterm": bool(pos == 0),
            "wt_aa": AA_LIST[wt_ai],
            "mut_aa": AA_LIST[mut_ai],
            "y": y[orig_i].tolist(),
            "d_cv": d_cv.tolist(),
            "d_et": d_et.tolist(),
        })

    return {
        "split": split,
        "n_peptides": len(indices),
        "n_mutants_scored": len(mut_records),
        "sample_indices": indices,
        "peptide_ids": [pids[i] for i in indices],
        "wt_probs_cv": wt_cv["probs"],
        "wt_logits_cv": wt_cv_lg,
        "dms_cv_by_pid": dms_cv_by_pid,
        "dms_et_by_pid": dms_et_by_pid,
        "rule_rows": rule_rows,
    }


def run_targeted_oof_rules_suite(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    encoder: LiveMultimodalEncoder,
    comparators: ComparatorSuite,
    batch_size: int = 128,
) -> List[Dict[str, Any]]:
    """
    Generate the exact single-point mutants needed to evaluate the pre-specified
    biochemical taste-chemistry hypotheses on the complete OOF dataset efficiently
    while preserving strict fold matching.
    """
    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    y = split_data["y"]
    clusters = split_data["clusters"]
    folds = split_data["folds"]
    fold_matched = split_data["split"] == "oof"

    wt_cv = score_crossavor_bundle(
        loaded_ckpts, split_data,
        folds=folds, fold_matched=fold_matched,
        overrides={"mol_tyche": None},
    )["logits"]
    wt_comp = comparators.predict(split_data["bio432"], folds=folds, fold_matched=fold_matched)
    wt_et = wt_comp["extratrees"]["logits"]

    req: List[Tuple[int, int, str, str, str]] = []
    seen = set()

    def _queue(idx: int, pos: int, mut_aa: str) -> None:
        s = seqs[idx]
        wt_aa = s[pos]
        if wt_aa == mut_aa:
            return
        key = (idx, pos, mut_aa)
        if key in seen:
            return
        seen.add(key)
        req.append((idx, pos, wt_aa, mut_aa, s[:pos] + mut_aa + s[pos + 1 :]))

    for i, s in enumerate(seqs):
        L = len(s)
        for pos, aa in enumerate(s):
            if y[i, 0] == 1 and aa in BULKY_HYDRO_AA:
                _queue(i, pos, "A")
                _queue(i, pos, "G")
            if aa not in BULKY_HYDRO_AA and (pos == 0 or pos == L - 1):
                _queue(i, pos, "F")
                _queue(i, pos, "W")
            if aa == "E":
                _queue(i, pos, "Q")
                _queue(i, pos, "D")
            elif aa == "D":
                _queue(i, pos, "N")
                _queue(i, pos, "E")
            elif aa == "K":
                _queue(i, pos, "Q")
                _queue(i, pos, "R")
            elif aa == "R":
                _queue(i, pos, "Q")
                _queue(i, pos, "K")

    if not req:
        return []

    m_seqs = [r[4] for r in req]
    m_folds = np.array([int(folds[r[0]]) for r in req], dtype=int) if folds is not None else None
    enc = encoder.encode_sequences(m_seqs, batch_size=batch_size)
    p_cv = score_crossavor_bundle(
        loaded_ckpts, enc,
        folds=m_folds, fold_matched=fold_matched,
    )["logits"]
    p_comp = comparators.predict(enc["bio432"], folds=m_folds, fold_matched=fold_matched)
    p_et = p_comp["extratrees"]["logits"]

    rows: List[Dict[str, Any]] = []
    for k, (orig_i, pos, wt_aa, mut_aa, _) in enumerate(req):
        rows.append({
            "orig_idx": int(orig_i),
            "peptide_id": pids[orig_i],
            "cluster": str(clusters[orig_i]),
            "length": len(seqs[orig_i]),
            "pos": int(pos),
            "is_cterm": bool(pos == len(seqs[orig_i]) - 1),
            "is_nterm": bool(pos == 0),
            "wt_aa": wt_aa,
            "mut_aa": mut_aa,
            "y": y[orig_i].tolist(),
            "d_cv": (p_cv[k] - wt_cv[orig_i]).tolist(),
            "d_et": (p_et[k] - wt_et[orig_i]).tolist(),
        })
    return rows


def run_isosteric_charge_scan(
    rule_rows: List[Dict[str, Any]],
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare isosteric charge-ablation mutations vs. charge-preserving controls."""
    groups = [
        ("acidic_neutralize_EQ_DN", {("E", "Q"), ("D", "N")}),
        ("basic_neutralize_KQ_RQ", {("K", "Q"), ("R", "Q")}),
        ("charge_preserving_ED_KR", {("E", "D"), ("D", "E"), ("K", "R"), ("R", "K")}),
    ]
    out: Dict[str, Any] = {}
    for label, pair_set in groups:
        sub = [r for r in rule_rows if (r["wt_aa"], r["mut_aa"]) in pair_set]
        out[label] = {}
        for j, t in enumerate(TASTES):
            t_rows = [r for r in sub if r["y"][j] == 1]
            if len(t_rows) < 3:
                out[label][t] = {"n_mutants": len(t_rows), "crossavor": None, "extratrees": None}
                continue
            cl = [r["cluster"] for r in t_rows]
            out[label][t] = {
                "n_mutants": len(t_rows),
                "crossavor": cluster_bootstrap_mean([r["d_cv"][j] for r in t_rows], cl, n_boot=3000, seed=seed + j),
                "extratrees": cluster_bootstrap_mean([r["d_et"][j] for r in t_rows], cl, n_boot=2000, seed=seed + 10 + j),
            }
    return out


def evaluate_behavioral_rules(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    comparators: ComparatorSuite,
    rule_rows: List[Dict[str, Any]],
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate 7 pre-specified peptide taste-chemistry hypotheses across
    Crossavor and ExtraTrees with cluster-bootstrap CIs,
    Benjamini-Hochberg FDR, and TOST equivalence on the charge-preserving control.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    folds = split_data["folds"]

    def _eval_rule(sub: List[Dict[str, Any]], taste_idx: int, expect: int, desc: str, tost_margin: Optional[float] = None) -> Dict[str, Any]:
        if len(sub) < 5:
            return {
                "description": desc, "taste": TASTES[taste_idx], "expected_sign": expect,
                "n_mutants": len(sub), "n_clusters": 0, "underpowered": True,
                "crossavor": None, "extratrees": None, "p_two_sided": 1.0,
            }
        cl = [r["cluster"] for r in sub]
        d_cv = np.array([r["d_cv"][taste_idx] for r in sub], dtype=np.float64)
        d_et = np.array([r["d_et"][taste_idx] for r in sub], dtype=np.float64)

        b_cv = cluster_bootstrap_mean(d_cv, cl, n_boot=4000, seed=seed + taste_idx * 17)
        b_et = cluster_bootstrap_mean(d_et, cl, n_boot=2500, seed=seed + taste_idx * 19)
        diff_et = cluster_bootstrap_mean(d_cv - d_et, cl, n_boot=2500, seed=seed + 31)

        res: Dict[str, Any] = {
            "description": desc,
            "taste": TASTES[taste_idx],
            "expected_sign": expect,
            "n_mutants": len(sub),
            "n_clusters": b_cv["n_clusters"],
            "underpowered": bool(b_cv["n_clusters"] < 10),
            "crossavor": b_cv,
            "extratrees": b_et,
            "crossavor_minus_et": diff_et,
            "direction_match": bool(
                (expect < 0 and b_cv["estimate"] < 0)
                or (expect > 0 and b_cv["estimate"] > 0)
                or expect == 0
            ),
            "p_two_sided": b_cv["p_two_sided"],
        }
        if tost_margin is not None:
            res["tost"] = tost_equivalence_cluster(d_cv, cl, margin=tost_margin, n_boot=4000, seed=seed + 41)
        return res

    bitter_hyd_sub = [r for r in rule_rows if r["y"][0] == 1 and r["wt_aa"] in BULKY_HYDRO_AA and r["mut_aa"] in {"A", "G"}]
    cterm_fw_sub = [r for r in rule_rows if r["is_cterm"] and r["wt_aa"] not in BULKY_HYDRO_AA and r["mut_aa"] in {"F", "W"}]
    nterm_fw_sub = [r for r in rule_rows if r["is_nterm"] and r["wt_aa"] not in BULKY_HYDRO_AA and r["mut_aa"] in {"F", "W"}]
    umami_acid_sub = [r for r in rule_rows if r["y"][1] == 1 and (r["wt_aa"], r["mut_aa"]) in {("E", "Q"), ("D", "N")}]
    sour_acid_sub = [r for r in rule_rows if r["y"][3] == 1 and (r["wt_aa"], r["mut_aa"]) in {("E", "Q"), ("D", "N")}]
    salty_basic_sub = [r for r in rule_rows if r["y"][4] == 1 and (r["wt_aa"], r["mut_aa"]) in {("K", "Q"), ("R", "Q")}]
    charge_ctrl_sub = [r for r in rule_rows if r["y"][1] == 1 and (r["wt_aa"], r["mut_aa"]) in {("E", "D"), ("D", "E")}]

    rules: Dict[str, Any] = {
        "bitter_hydrophobic_ablation": _eval_rule(bitter_hyd_sub, 0, -1, "Bitter bulky hydrophobic ablation (I/L/M/F/W/V/Y -> A/G)"),
        "cterm_hydrophobic_bitter_gain": _eval_rule(cterm_fw_sub, 0, +1, "C-terminal bulky hydrophobic insertion (non-H -> F/W)"),
        "umami_acidic_neutralization": _eval_rule(umami_acid_sub, 1, -1, "Umami acidic neutralization (E->Q, D->N)"),
        "sour_acidic_neutralization": _eval_rule(sour_acid_sub, 3, -1, "Sour acidic neutralization (E->Q, D->N)"),
        "salty_basic_neutralization": _eval_rule(salty_basic_sub, 4, -1, "Salty basic neutralization (K->Q, R->Q)"),
        "charge_preserving_control": _eval_rule(charge_ctrl_sub, 1, 0, "Umami charge-preserving negative control (E<->D)", tost_margin=0.25),
    }

    if len(cterm_fw_sub) >= 5 and len(nterm_fw_sub) >= 5:
        ct_map: Dict[int, List[float]] = {}
        nt_map: Dict[int, List[float]] = {}
        cl_map: Dict[int, str] = {}
        for r in cterm_fw_sub:
            ct_map.setdefault(r["orig_idx"], []).append(r["d_cv"][0])
            cl_map[r["orig_idx"]] = r["cluster"]
        for r in nterm_fw_sub:
            nt_map.setdefault(r["orig_idx"], []).append(r["d_cv"][0])
        common = sorted(set(ct_map) & set(nt_map))
        if len(common) >= 5:
            diff_pos = [float(np.mean(ct_map[i]) - np.mean(nt_map[i])) for i in common]
            rules["cterm_hydrophobic_bitter_gain"]["cterm_minus_nterm_crossavor"] = cluster_bootstrap_mean(
                diff_pos, [cl_map[i] for i in common], n_boot=3000, seed=seed + 53
            )

    wt_cv_lg = score_crossavor_bundle(
        loaded_ckpts, split_data,
        folds=folds, fold_matched=fold_matched,
    )["logits"]
    wt_comp = comparators.predict(split_data["bio432"], folds=folds, fold_matched=fold_matched)
    q_ney = [compute_ney_q(s) for s in split_data["sequences"]]
    lens = [len(s) for s in split_data["sequences"]]
    cl_all = split_data["clusters"]

    ney_cv = cluster_bootstrap_partial_spearman(q_ney, wt_cv_lg[:, 0], lens, cl_all, n_boot=3000, seed=seed + 61)
    ney_et = cluster_bootstrap_partial_spearman(q_ney, wt_comp["extratrees"]["logits"][:, 0], lens, cl_all, n_boot=2000, seed=seed + 63)
    rules["ney_q_bitter_partial_spearman"] = {
        "description": "Ney Q-value vs. Bitter logit (partial Spearman | length)",
        "taste": "bitter",
        "expected_sign": +1,
        "n_mutants": len(q_ney),
        "n_clusters": ney_cv["n_clusters"],
        "underpowered": False,
        "crossavor": ney_cv,
        "extratrees": ney_et,
        "direction_match": bool(ney_cv["estimate"] > 0),
        "p_two_sided": ney_cv["p_two_sided"],
    }

    # Apply BH-FDR across the 6 superiority rules only (exclude TOST equivalence negative control)
    sup_keys = [k for k, v in rules.items() if int(v.get("expected_sign", 0)) != 0]
    for k, qv in zip(sup_keys, benjamini_hochberg([float(rules[k]["p_two_sided"]) for k in sup_keys])):
        rules[k]["q_bh"] = qv
    for k, v in rules.items():
        if int(v.get("expected_sign", 0)) == 0:
            v["q_bh"] = None

    return {"split": split, "rules": rules}


def run_sequence_order_controls(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    encoder: LiveMultimodalEncoder,
    comparators: ComparatorSuite,
    n_shuffles: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Quantify genuine sequence-order sensitivity via 10x composition-preserving
    shuffles (both full Crossavor and Split-PLR-fixed ESM-2+ChemBERTa counterfactuals)
    and exact N<->C reversals against ExtraTrees.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    clusters = split_data["clusters"]
    folds = split_data["folds"]
    rng = np.random.default_rng(seed + 202)

    wt_cv = score_crossavor_bundle(
        loaded_ckpts, split_data,
        folds=folds, fold_matched=fold_matched,
        overrides={"mol_tyche": None},
    )["logits"]
    wt_comp = comparators.predict(split_data["bio432"], folds=folds, fold_matched=fold_matched)
    wt_et = wt_comp["extratrees"]["logits"]

    shuf_idx = [i for i, s in enumerate(seqs) if len(s) >= 3 and len(set(s)) >= 2]
    shuf_seqs: List[str] = []
    shuf_parent: List[int] = []
    for i in shuf_idx:
        chars = list(seqs[i])
        for _ in range(n_shuffles):
            cand = chars[:]
            for _try in range(8):
                rng.shuffle(cand)
                if "".join(cand) != seqs[i]:
                    break
            shuf_seqs.append("".join(cand))
            shuf_parent.append(i)

    enc_sh = encoder.encode_sequences(shuf_seqs)
    sh_folds = np.array([int(folds[p]) for p in shuf_parent], dtype=int) if folds is not None else None
    sh_cv = score_crossavor_bundle(
        loaded_ckpts, enc_sh,
        folds=sh_folds, fold_matched=fold_matched,
    )["logits"]
    sh_cv_fixed = score_crossavor_bundle(
        loaded_ckpts, enc_sh,
        folds=sh_folds, fold_matched=fold_matched,
        overrides={
            "bio16": split_data["bio16"][shuf_parent],
            "len_feat": split_data["len_feat"][shuf_parent],
        },
    )["logits"]
    sh_comp = comparators.predict(enc_sh["bio432"], folds=sh_folds, fold_matched=fold_matched)

    p_arr = np.array(shuf_parent, dtype=int)
    shuf_out: Dict[str, Any] = {"n_peptides": len(shuf_idx), "n_shuffles_per_peptide": n_shuffles, "per_taste": {}}
    cl_s = clusters[shuf_idx]
    for j, t in enumerate(TASTES):
        abs_cv = [float(np.mean(np.abs(sh_cv[p_arr == i, j] - wt_cv[i, j]))) for i in shuf_idx]
        abs_fix = [float(np.mean(np.abs(sh_cv_fixed[p_arr == i, j] - wt_cv[i, j]))) for i in shuf_idx]
        abs_et = [float(np.mean(np.abs(sh_comp["extratrees"]["logits"][p_arr == i, j] - wt_et[i, j]))) for i in shuf_idx]
        shuf_out["per_taste"][t] = {
            "crossavor_abs_delta": cluster_bootstrap_mean(abs_cv, cl_s, n_boot=2000, seed=seed + j),
            "crossavor_bio16_fixed_abs_delta": cluster_bootstrap_mean(abs_fix, cl_s, n_boot=2000, seed=seed + 10 + j),
            "extratrees_abs_delta": cluster_bootstrap_mean(abs_et, cl_s, n_boot=2000, seed=seed + 20 + j),
        }

    rev_idx = [i for i, s in enumerate(seqs) if len(s) >= 2 and s[::-1] != s]
    rev_seqs = [seqs[i][::-1] for i in rev_idx]
    enc_rv = encoder.encode_sequences(rev_seqs)
    rv_folds = np.array([int(folds[i]) for i in rev_idx], dtype=int) if folds is not None else None
    rv_cv = score_crossavor_bundle(
        loaded_ckpts, enc_rv,
        folds=rv_folds, fold_matched=fold_matched,
    )["logits"]
    rv_cv_fixed = score_crossavor_bundle(
        loaded_ckpts, enc_rv,
        folds=rv_folds, fold_matched=fold_matched,
        overrides={
            "bio16": split_data["bio16"][rev_idx],
            "len_feat": split_data["len_feat"][rev_idx],
        },
    )["logits"]
    rv_et = comparators.predict(enc_rv["bio432"], folds=rv_folds, fold_matched=fold_matched)["extratrees"]["logits"]

    rev_deltas = rv_cv - wt_cv[rev_idx]
    rev_per_pep: Dict[str, Dict[str, float]] = {
        pids[orig_i]: {TASTES[j]: round(float(rev_deltas[r_pos, j]), 4) for j in range(len(TASTES))}
        for r_pos, orig_i in enumerate(rev_idx)
    }
    rev_out: Dict[str, Any] = {
        "n_non_palindromic": len(rev_idx),
        "per_taste": {},
        "per_peptide_delta_logit": rev_per_pep,
    }
    cl_r = clusters[rev_idx]
    for j, t in enumerate(TASTES):
        rev_out["per_taste"][t] = {
            "crossavor_abs_delta": cluster_bootstrap_mean(np.abs(rv_cv[:, j] - wt_cv[rev_idx, j]), cl_r, n_boot=2000, seed=seed + 40 + j),
            "crossavor_bio16_fixed_abs_delta": cluster_bootstrap_mean(np.abs(rv_cv_fixed[:, j] - wt_cv[rev_idx, j]), cl_r, n_boot=2000, seed=seed + 45 + j),
            "extratrees_abs_delta": cluster_bootstrap_mean(np.abs(rv_et[:, j] - wt_et[rev_idx, j]), cl_r, n_boot=2000, seed=seed + 50 + j),
        }

    return {"split": split, "shuffles": shuf_out, "reversals": rev_out}


def evaluate_matched_pairs_and_anagrams(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    comparators: ComparatorSuite,
    project_root: Path = PROJECT_ROOT,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate directional concordance on natural single-substitution matched pairs
    and anagram pairs across Crossavor, ExtraTrees, and FART.
    Enforces strict same-fold pairing on OOF.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    folds = split_data["folds"]
    df = split_data["df"]

    cv_pred = score_crossavor_bundle(
        loaded_ckpts, split_data,
        folds=folds, fold_matched=fold_matched,
    )
    comp_pred = comparators.predict(split_data["bio432"], folds=folds, fold_matched=fold_matched)
    models_logits: Dict[str, np.ndarray] = {
        "crossavor": cv_pred["logits"],
        "extratrees": comp_pred["extratrees"]["logits"],
    }
    fart = load_cached_baseline_probs("fart_finetuned", split, split_data["peptide_ids"], project_root=project_root)
    if fart is not None:
        models_logits["fart_finetuned"] = fart["logits"]

    raw_single = find_single_sub_pairs(df)
    raw_anagram = find_anagram_pairs(df)
    if fold_matched and folds is not None:
        raw_single = [p for p in raw_single if int(folds[p["idx_a"]]) == int(folds[p["idx_b"]])]
        raw_anagram = [p for p in raw_anagram if int(folds[p["idx_a"]]) == int(folds[p["idx_b"]])]

    def _score_pairs(pair_list: List[Dict[str, Any]], name: str) -> Dict[str, Any]:
        events: List[Tuple[int, int, int, int]] = []
        event_clusters: set = set()
        for p in pair_list:
            pair_has_diff = False
            for j in range(len(TASTES)):
                diff_y = int(p["y_b"][j]) - int(p["y_a"][j])
                if diff_y != 0:
                    events.append((p["idx_a"], p["idx_b"], j, int(np.sign(diff_y))))
                    pair_has_diff = True
            if pair_has_diff:
                event_clusters.add(p["cluster_a"])
                event_clusters.add(p["cluster_b"])
        all_pair_clusters = {c for p in pair_list for c in (p["cluster_a"], p["cluster_b"])}
        if not events:
            return {
                "name": name,
                "n_pairs": len(pair_list),
                "n_pairs_with_diff": 0,
                "n_flip_events": 0,
                "n_unique_peptides": 0,
                "n_unique_components": int(len(all_pair_clusters)),
                "models": {},
                "per_taste": {},
            }

        ev_a = [e[0] for e in events]
        ev_b = [e[1] for e in events]
        W_all, n_peptides = vertex_bootstrap_pair_weights(ev_a, ev_b, n_boot=10000, seed=seed)

        per_model: Dict[str, Any] = {}
        hits_map: Dict[str, np.ndarray] = {}
        for mname, lg in models_logits.items():
            signed = np.array([e[3] * (lg[e[1], e[2]] - lg[e[0], e[2]]) for e in events], dtype=np.float64)
            hits = (signed > 0.0).astype(np.float64)
            hits_map[mname] = hits
            rate_stat = vertex_bootstrap_pair_rate(hits, W_all, n_peptides)
            mag_stat = vertex_bootstrap_pair_mean(signed, W_all, n_peptides)
            per_model[mname] = {
                **rate_stat,
                "mean_signed_delta_logit": mag_stat["estimate"],
                "mean_signed_delta_logit_ci": mag_stat["ci"],
            }

        diffs_vs_cv: Dict[str, Any] = {}
        for mname in models_logits:
            if mname != "crossavor":
                diffs_vs_cv[f"crossavor_minus_{mname}"] = vertex_bootstrap_pair_mean(
                    hits_map["crossavor"] - hits_map[mname], W_all, n_peptides
                )

        per_taste: Dict[str, Any] = {}
        for j, t in enumerate(TASTES):
            t_ev = [k for k, e in enumerate(events) if e[2] == j]
            if not t_ev:
                per_taste[t] = {"n_events": 0, "models": {}}
                continue
            Wt, n_pep_t = vertex_bootstrap_pair_weights(
                [events[k][0] for k in t_ev], [events[k][1] for k in t_ev], n_boot=4000, seed=seed + 70 + j
            )
            per_taste[t] = {
                "n_events": len(t_ev),
                "models": {
                    mname: vertex_bootstrap_pair_rate(hits_map[mname][t_ev], Wt, n_pep_t)
                    for mname in models_logits
                },
            }

        n_pairs_with_diff = sum(
            1 for p in pair_list if any(int(p["y_b"][j]) != int(p["y_a"][j]) for j in range(len(TASTES)))
        )
        return {
            "name": name,
            "n_pairs": len(pair_list),
            "n_pairs_with_diff": int(n_pairs_with_diff),
            "n_flip_events": len(events),
            "n_unique_peptides": int(n_peptides),
            "n_unique_components": int(len(all_pair_clusters)),
            "n_event_components": int(len(event_clusters)),
            "models": per_model,
            "pairwise_concordance_diffs": diffs_vs_cv,
            "per_taste": per_taste,
        }

    return {
        "split": split,
        "single_sub_matched_pairs": _score_pairs(raw_single, "single_sub_matched_pairs"),
        "anagram_pairs": _score_pairs(raw_anagram, "anagram_pairs"),
    }


def run_ig_to_dms_faithfulness(
    split_data: Dict[str, Any],
    dms_res: Dict[str, Any],
    esm_stage: Dict[str, Any],
    chem_stage: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Non-circular IG -> DMS perturbation faithfulness: tests whether positions
    ranked highest by ESM-2 or ChemBERTa Expected Gradients exhibit significantly
    larger mean |DMS Δlogit| (averaged over all 19 substitutions) than bottom-k
    or sequence-average positions on L >= 5 positive peptides.
    """
    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    y = split_data["y"]
    clusters = split_data["clusters"]
    dms_by_pid = dms_res["dms_cv_by_pid"]

    out: Dict[str, Any] = {"split": split_data["split"]}
    for stream_name, eg_map in (("esm2_eg", esm_stage["residue_eg"]), ("chemberta_eg", chem_stage["residue_eg"])):
        out[stream_name] = {}
        for k_top in (1, 2, 3):
            diff_tb: List[float] = []
            diff_tm: List[float] = []
            rhos: List[float] = []
            cls: List[Any] = []
            for idx, (pid, seq) in enumerate(zip(pids, seqs)):
                L = len(seq)
                if L < max(5, 2 * k_top) or pid not in dms_by_pid or pid not in eg_map:
                    continue
                dms_imp = np.sum(np.abs(dms_by_pid[pid]), axis=2) / 19.0
                grad_imp = np.abs(eg_map[pid])
                for j in range(len(TASTES)):
                    if y[idx, j] != 1:
                        continue
                    order = np.argsort(-grad_imp[j])
                    top_v = float(dms_imp[j, order[:k_top]].mean())
                    bot_v = float(dms_imp[j, order[-k_top:]].mean())
                    mean_v = float(dms_imp[j].mean())
                    diff_tb.append(top_v - bot_v)
                    diff_tm.append(top_v - mean_v)
                    cls.append(clusters[idx])
                    if k_top == 1 and np.std(grad_imp[j]) > 1e-9 and np.std(dms_imp[j]) > 1e-9:
                        rv, _ = stats.spearmanr(grad_imp[j], dms_imp[j])
                        if np.isfinite(rv):
                            rhos.append(float(rv))
            if len(diff_tb) >= 5:
                out[stream_name][f"k={k_top}"] = {
                    "n_positive_events": len(diff_tb),
                    "top_minus_bottom_dms": cluster_bootstrap_mean(diff_tb, cls, n_boot=3000, seed=seed + k_top),
                    "top_minus_mean_dms": cluster_bootstrap_mean(diff_tm, cls, n_boot=3000, seed=seed + 10 + k_top),
                    "median_position_spearman": round(float(np.median(rhos)), 4) if rhos else None,
                }
            else:
                out[stream_name][f"k={k_top}"] = {"n_positive_events": len(diff_tb), "underpowered": True}
    return out


def run_checkpoint_attribution_stability(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    device: torch.device,
    n_samples: int = 40,
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure pairwise Spearman stability of Split-PLR attributions across checkpoints (free of sparse-binary zero-tie inflation)."""
    n_tot = len(split_data["sequences"])
    rng = np.random.default_rng(seed + 303)
    sub = np.sort(rng.choice(n_tot, size=min(n_samples, n_tot), replace=False))
    def _opt(key: str, dtype: torch.dtype) -> Optional[torch.Tensor]:
        arr = split_data.get(key)
        return torch.tensor(arr[sub], dtype=dtype, device=device) if arr is not None else None

    p_t = torch.tensor(split_data["pep"][sub], dtype=torch.float32, device=device)
    m_t = torch.tensor(split_data["mol"][sub], dtype=torch.float32, device=device)
    b_raw_t = torch.tensor(split_data["bio16"][sub], dtype=torch.float32, device=device)
    len_t = _opt("len_feat", torch.float32)
    ptok_t, pmsk_t = _opt("pep_tokens", torch.float32), _opt("pep_mask", torch.int8)
    mtok_t, mmsk_t = _opt("mol_tokens", torch.float16), _opt("mol_mask", torch.int8)
    ppre_t, ppmsk_t = _opt("pep_prefix", torch.float32), _opt("pep_prefix_mask", torch.int8)
    mpre_t, mpmsk_t = _opt("mol_prefix", torch.float16), _opt("mol_prefix_mask", torch.int8)
    mty_t = None

    cont_idx = loaded_ckpts[0].get("cont_idx")
    vecs_cont_xg: List[np.ndarray] = []
    vecs_full_g: List[np.ndarray] = []
    ck_folds: List[int] = []
    for ck in loaded_ckpts:
        x_s = scale_bio16_for_ckpt(b_raw_t, ck).detach().requires_grad_(True)
        logits = forward_ckpt_tensor(
            ck, pep_t=p_t, mol_t=m_t, bio_raw_t=b_raw_t, bio_scaled_t=x_s, len_t=len_t,
            pep_tok_t=ptok_t, pep_msk_t=pmsk_t, mol_tok_t=mtok_t, mol_msk_t=mmsk_t,
            pep_pre_t=ppre_t, pep_pmsk_t=ppmsk_t, mol_pre_t=mpre_t, mol_pmsk_t=mpmsk_t,
            mol_tyche_t=mty_t,
        )
        parts_xg, parts_g = [], []
        for t_idx in range(len(TASTES)):
            g = torch.autograd.grad(
                logits[:, t_idx].sum(), x_s, retain_graph=(t_idx < len(TASTES) - 1), create_graph=False
            )[0]
            xg_np = (x_s * g).detach().cpu().numpy()
            g_np = g.detach().cpu().numpy()
            parts_xg.append(xg_np[:, cont_idx] if cont_idx is not None else xg_np)
            parts_g.append(g_np)
        vecs_cont_xg.append(np.stack(parts_xg, axis=1).reshape(-1))
        vecs_full_g.append(np.stack(parts_g, axis=1).reshape(-1))
        ck_folds.append(int(ck["fold"]))

    def _pair_stats(vec_list: List[np.ndarray]) -> Tuple[List[float], List[float]]:
        w_r, a_r = [], []
        for a in range(len(vec_list)):
            for b in range(a + 1, len(vec_list)):
                rv, _ = stats.spearmanr(vec_list[a], vec_list[b])
                if not np.isfinite(rv):
                    continue
                if ck_folds[a] == ck_folds[b]:
                    w_r.append(float(rv))
                else:
                    a_r.append(float(rv))
        return w_r, a_r

    within_rhos, across_rhos = _pair_stats(vecs_cont_xg)
    within_g, across_g = _pair_stats(vecs_full_g)
    all_r = within_rhos + across_rhos
    all_g = within_g + across_g
    return {
        "split": split_data["split"],
        "n_checkpoints": len(loaded_ckpts),
        "n_peptides": len(sub),
        "within_fold_seed_median_spearman": round(float(np.median(within_rhos)), 4) if within_rhos else None,
        "across_fold_median_spearman": round(float(np.median(across_rhos)), 4) if across_rhos else None,
        "min_pairwise_spearman": round(float(min(all_r)), 4) if all_r else None,
        "full_130d_grad_within_fold_median_spearman": round(float(np.median(within_g)), 4) if within_g else None,
        "full_130d_grad_across_fold_median_spearman": round(float(np.median(across_g)), 4) if across_g else None,
        "full_130d_grad_min_pairwise_spearman": round(float(min(all_g)), 4) if all_g else None,
    }


def run_dms_comparator_and_context_analysis(
    dms_res: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Aggregate 20x20 mean Δlogit substitution matrices and per-substitution IQR
    context-dependence spreads across Crossavor and ExtraTrees.
    """
    aa_to_idx = {aa: i for i, aa in enumerate(AA_LIST)}
    buckets = {
        m: [[[[] for _ in range(20)] for _ in range(20)] for _ in range(len(TASTES))]
        for m in ("crossavor", "extratrees")
    }
    key_map = {"crossavor": "d_cv", "extratrees": "d_et"}
    for row in dms_res["rule_rows"]:
        wa = aa_to_idx[row["wt_aa"]]
        ma = aa_to_idx[row["mut_aa"]]
        for m, rkey in key_map.items():
            vec = row[rkey]
            for j in range(len(TASTES)):
                buckets[m][j][wa][ma].append(float(vec[j]))

    matrices: Dict[str, np.ndarray] = {}
    iqrs: Dict[str, np.ndarray] = {}
    for m in ("crossavor", "extratrees"):
        mat = np.full((len(TASTES), 20, 20), np.nan, dtype=np.float32)
        iqr = np.full((len(TASTES), 20, 20), np.nan, dtype=np.float32)
        for j in range(len(TASTES)):
            for wa in range(20):
                mat[j, wa, wa] = 0.0
                iqr[j, wa, wa] = 0.0
                for ma in range(20):
                    vals = buckets[m][j][wa][ma]
                    if vals:
                        mat[j, wa, ma] = float(np.mean(vals))
                        if len(vals) >= 4:
                            iqr[j, wa, ma] = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        matrices[m] = mat
        iqrs[m] = iqr

    per_taste: Dict[str, Any] = {}
    for j, t in enumerate(TASTES):
        off = (~np.eye(20, dtype=bool)) & np.isfinite(matrices["crossavor"][j]) & np.isfinite(matrices["extratrees"][j])
        rho_et, _ = stats.spearmanr(matrices["crossavor"][j][off], matrices["extratrees"][j][off])
        iqr_cv = float(np.nanmedian(iqrs["crossavor"][j][off]))
        iqr_et = float(np.nanmedian(iqrs["extratrees"][j][off]))
        per_taste[t] = {
            "spearman_20x20_vs_extratrees": round(float(rho_et) if np.isfinite(rho_et) else 0.0, 4),
            "median_context_iqr_crossavor": round(iqr_cv, 4),
            "median_context_iqr_extratrees": round(iqr_et, 4),
        }

    return {
        "split": dms_res["split"],
        "aa_order": list(AA_LIST),
        "per_taste": per_taste,
        "mat20_crossavor": matrices["crossavor"],
        "mat20_extratrees": matrices["extratrees"],
        "iqr20_crossavor": iqrs["crossavor"],
        "iqr20_extratrees": iqrs["extratrees"],
    }


def select_oof_exemplar_logos(
    split_data: Dict[str, Any],
    probs: np.ndarray,
    min_len: int = 4,
) -> Dict[str, Dict[str, Any]]:
    """Deterministic selector: highest-probability and median-probability true positive per taste."""
    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    y = split_data["y"]
    selected: Dict[str, Dict[str, Any]] = {}
    for j, t in enumerate(TASTES):
        cands = [i for i in range(len(seqs)) if y[i, j] == 1 and len(seqs[i]) >= min_len]
        if not cands:
            cands = [i for i in range(len(seqs)) if y[i, j] == 1]
        cands.sort(key=lambda idx: (float(probs[idx, j]), pids[idx]))
        if not cands:
            selected[t] = {"best": None, "median": None}
            continue
        best_i, med_i = cands[-1], cands[len(cands) // 2]
        selected[t] = {
            "best": {"index": int(best_i), "peptide_id": pids[best_i], "sequence": seqs[best_i], "prob": round(float(probs[best_i, j]), 4)},
            "median": {"index": int(med_i), "peptide_id": pids[med_i], "sequence": seqs[med_i], "prob": round(float(probs[med_i, j]), 4)},
        }
    return selected


def evaluate_stratified_performance(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    comparators: ComparatorSuite,
    project_root: Path = PROJECT_ROOT,
) -> Dict[str, Any]:
    """
    Fold-matched Macro-AUPRC stratified by peptide length (`<=3 AA`, `4-8 AA`,
    `>=9 AA`) and label multiplicity (`mono_taste`, `multi_taste`) across Crossavor,
    ExtraTrees, and FART.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    folds = split_data["folds"]
    y = split_data["y"]
    seqs = split_data["sequences"]

    cv_p = score_crossavor_bundle(
        loaded_ckpts, split_data,
        folds=folds, fold_matched=fold_matched,
    )["probs"]
    comp_p = comparators.predict(split_data["bio432"], folds=folds, fold_matched=fold_matched)
    probs_map: Dict[str, np.ndarray] = {
        "crossavor": cv_p,
        "extratrees": comp_p["extratrees"]["probs"],
    }
    fart = load_cached_baseline_probs("fart_finetuned", split, split_data["peptide_ids"], project_root=project_root)
    if fart is not None:
        probs_map["fart_finetuned"] = fart["probs"]

    len_bins = np.array([length_bin_label(len(s)) for s in seqs])
    n_labels = y.sum(axis=1)
    strata_masks: Dict[str, np.ndarray] = {
        "all": np.ones(len(seqs), dtype=bool),
        "<=3 AA": len_bins == "<=3 AA",
        "4-8 AA": len_bins == "4-8 AA",
        ">=9 AA": len_bins == ">=9 AA",
        "mono_taste": n_labels == 1,
        "multi_taste": n_labels >= 2,
    }

    out: Dict[str, Any] = {"split": split, "strata": {}}
    for sname, mask in strata_masks.items():
        n_s = int(mask.sum())
        rec: Dict[str, Any] = {"n_samples": n_s, "models": {}}
        if n_s >= 5:
            ys = y[mask]
            for mname, pm in probs_map.items():
                ps = pm[mask]
                per_t = {}
                valid_aps = []
                for j, t in enumerate(TASTES):
                    if len(np.unique(ys[:, j])) > 1:
                        ap = float(average_precision_score(ys[:, j], ps[:, j]))
                        per_t[t] = round(ap, 4)
                        valid_aps.append(ap)
                    else:
                        per_t[t] = None
                rec["models"][mname] = {
                    "macro_auprc": round(float(np.mean(valid_aps)), 4) if valid_aps else None,
                    "per_taste": per_t,
                }
        out["strata"][sname] = rec
    return out
