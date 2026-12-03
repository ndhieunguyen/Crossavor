#!/usr/bin/env python3
"""
script/07_interpret_crossavor.py
Mechanistic Interpretability and Perturbation Audit CLI for Crossavor

Phases:
  - `calibrate_oof`: Split-isolated 5-fold OOF calibration (targeted biochemical
    mutagenesis, matched pairs and anagrams, stratified AUPRC, Shapley, PhysChem
    130-d IG, architectural mechanics, and exemplar selection).
  - `behavioral`: Full 19-substitution multimodal DMS, 20x20 comparator analysis,
    isosteric charge scans, biochemical SAR hypotheses, 10x shuffles and N<->C
    reversals, matched pairs and anagrams (peptide-level vertex bootstrap),
    exopeptidase truncations, 3-run label-permutation null retrain, pairwise
    epistasis, and prospective hypothesis panels.
  - `gradients`: Combined gradient and geometry phase (`gradients_chem` +
    `gradients_esm_bio`).
  - `gradients_chem`: Pre-attribution invariance checks, ChemBERTa EG/IG,
    9-class SMARTS enrichment vs. element-matched null, and terminal capping.
  - `gradients_esm_bio`: PhysChem 130-d IG and within-length permutation, Adebayo
    sanity checks, checkpoint stability, ESM-2 EG/IG, representation geometry
    (CKA/UMAP), cross-stream perturbation consistency, and architectural mechanics.
  - `finalize`: Merges phase outputs, computes cross-stream null, IG-to-DMS
    faithfulness, claims ledger, figures (300-DPI PNG), and Markdown summary.
  - `figures_only`: Re-renders figures and Markdown summary from saved artifacts.
  - `all`: Runs `calibrate_oof` -> `behavioral` -> `gradients` -> `finalize`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.interpretability.attributions import (
    run_adebayo_sanity_checks,
    run_bio16_attribution_and_permutation,
    run_chemberta_attributions,
    run_cross_stream_random_direction_null,
    run_esm2_attributions,
    verify_pre_attribution_assertions,
)
from src.interpretability.core import (
    ComparatorSuite,
    LiveMultimodalEncoder,
    load_crossavor_ensemble,
    load_split_data,
    log_provenance_event,
    resolve_model_dir,
    save_json,
    score_crossavor_bundle,
    seed_everything,
)
from src.interpretability.figures import (
    compile_interpretability_report,
    generate_all_interpretability_figures,
    render_per_sample_gallery,
)
from src.interpretability.hypotheses import (
    build_wetlab_hypothesis_panels,
    run_exopeptidase_truncations,
    run_pairwise_epistasis_scan,
)
from src.interpretability.mechanics import (
    build_claims_ledger,
    run_cross_stream_perturbation_consistency,
    run_label_permutation_null,
    run_modality_attribution_and_shapley,
    run_representation_geometry_audit,
    run_terminal_chemistry_counterfactuals,
    run_architecture_mechanics_audit,
)
from src.interpretability.mutagenesis import (
    evaluate_behavioral_rules,
    evaluate_matched_pairs_and_anagrams,
    evaluate_stratified_performance,
    run_checkpoint_attribution_stability,
    run_dms_comparator_and_context_analysis,
    run_full_multimodal_dms,
    run_ig_to_dms_faithfulness,
    run_isosteric_charge_scan,
    run_sequence_order_controls,
    run_targeted_oof_rules_suite,
    select_oof_exemplar_logos,
)


def _resolve_device(req: str) -> torch.device:
    if req == "auto" or (req.startswith("cuda") and not torch.cuda.is_available()):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save_prefixed_npz(path: Path, mapping: Dict[str, np.ndarray], prefix: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{prefix}{k}": arr.astype(np.float32) for k, arr in mapping.items()})


def _load_npz_dict(path: Path) -> Optional[Dict[str, np.ndarray]]:
    if not path.exists():
        return None
    with np.load(path) as data:
        return {k: data[k].astype(np.float32) for k in data.files}


def _load_lightweight_split_meta(split: str) -> Dict[str, Any]:
    """Load CSV metadata only (no multi-GB token/prefix .npz caches) for fast CPU finalize/figures_only."""
    import pandas as pd
    from src.models.crossavor import TASTES

    csv_path = PROJECT_ROOT / "datasets" / ("train.csv" if split == "oof" else "test.csv")
    df = pd.read_csv(csv_path).reset_index(drop=True)
    cluster_col = "cv_cluster_id" if split == "oof" else "cluster_id"
    return {
        "split": split,
        "df": df,
        "peptide_ids": df["peptide_id"].astype(str).tolist(),
        "sequences": df["sequence"].astype(str).tolist(),
        "canonical_smiles": df["canonical_smiles"].astype(str).tolist(),
        "y": df[TASTES].values.astype(int),
        "clusters": df[cluster_col].values,
    }


def run_phase_calibrate_oof(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    results_dir = PROJECT_ROOT / args.results_root
    out_dir = results_dir / "interpretability" / "oof"
    bundle_path = out_dir / "oof_summary.json"
    if args.resume and bundle_path.exists():
        logging.info("[SKIP] Found existing OOF calibration summary: %s", bundle_path)
        return json.loads(bundle_path.read_text(encoding="utf-8"))

    t0 = time.time()
    model_name, model_dir = resolve_model_dir(results_dir, args.model_name)
    logging.info("Phase [calibrate_oof | model=%s] starting on %s (test.csv strictly unopened)...", model_name, device)
    oof_data = load_split_data("oof", project_root=PROJECT_ROOT, verify_integrity=True)
    ckpts = load_crossavor_ensemble(model_dir, device)

    comparators = ComparatorSuite(project_root=PROJECT_ROOT, seed=args.seed).fit(oof_data)
    encoder = LiveMultimodalEncoder(device=device, seed=args.seed)
    encoder.prefill_cache_from_split(oof_data)

    rule_rows = run_targeted_oof_rules_suite(oof_data, ckpts, encoder, comparators, batch_size=args.batch_size)
    rules_res = evaluate_behavioral_rules(oof_data, ckpts, comparators, rule_rows, seed=args.seed)
    iso_res = run_isosteric_charge_scan(rule_rows, seed=args.seed)
    mp_res = evaluate_matched_pairs_and_anagrams(oof_data, ckpts, comparators, project_root=PROJECT_ROOT, seed=args.seed)
    strat_res = evaluate_stratified_performance(oof_data, ckpts, comparators, project_root=PROJECT_ROOT)
    shap_res = run_modality_attribution_and_shapley(
        oof_data, results_dir, device, loaded_ckpts=ckpts, main_model_name=model_name, seed=args.seed
    )
    bio16_res = run_bio16_attribution_and_permutation(oof_data, ckpts, comparators, device, n_perm_repeats=10, seed=args.seed)
    bio16_ig = bio16_res.pop("ig_tensor")
    arch_mech = run_architecture_mechanics_audit(oof_data, ckpts, device, seed=args.seed)
    lg_arr = arch_mech.pop("len_gates_array", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "conv130_ig_oof.npy", bio16_ig)
    if lg_arr is not None:
        np.save(out_dir / "len_gates_oof.npy", lg_arr)

    oof_probs = score_crossavor_bundle(
        ckpts, oof_data,
        folds=oof_data["folds"], fold_matched=True,
    )["probs"]
    np.save(out_dir / "oof_probs_10view.npy", oof_probs.astype(np.float32))
    save_json(rule_rows, out_dir / "oof_rule_rows.json")
    exemplars = select_oof_exemplar_logos(oof_data, oof_probs, min_len=4)

    summary = {
        "split": "oof",
        "model_name": model_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_targeted_rule_mutants": len(rule_rows),
        "behavioral_rules": rules_res,
        "isosteric": iso_res,
        "matched_pairs": mp_res,
        "stratified_auprc": strat_res,
        "shapley": shap_res,
        "bio16_attribution": bio16_res,
        "architecture_mechanics": arch_mech,
        "exemplar_logos": exemplars,
    }
    save_json(summary, bundle_path)
    log_provenance_event(out_dir.parent, "calibrate_oof_complete", {"elapsed_sec": summary["elapsed_sec"]})
    logging.info("Phase [calibrate_oof] finished in %.1fs -> %s", summary["elapsed_sec"], bundle_path)
    return summary


def run_phase_behavioral(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    split = args.split
    results_dir = PROJECT_ROOT / args.results_root
    out_dir = results_dir / "interpretability" / split
    out_path = out_dir / "behavioral_summary.json"
    if args.resume and out_path.exists():
        logging.info("[SKIP] Found existing behavioral summary: %s", out_path)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.time()
    model_name, model_dir = resolve_model_dir(results_dir, args.model_name)
    logging.info("Phase [behavioral | model=%s | split=%s] starting on %s...", model_name, split, device)
    split_data = load_split_data(split, project_root=PROJECT_ROOT, verify_integrity=True)
    train_data = split_data if split == "oof" else load_split_data("oof", project_root=PROJECT_ROOT, verify_integrity=False)

    ckpts = load_crossavor_ensemble(model_dir, device)
    comparators = ComparatorSuite(project_root=PROJECT_ROOT, seed=args.seed).fit(train_data)
    encoder = LiveMultimodalEncoder(device=device, seed=args.seed)
    encoder.prefill_cache_from_split(split_data)

    dms_res = run_full_multimodal_dms(split_data, ckpts, encoder, comparators, batch_size=args.batch_size)
    dms_comp = run_dms_comparator_and_context_analysis(dms_res)

    out_dir.mkdir(parents=True, exist_ok=True)
    dms_pack: Dict[str, np.ndarray] = {
        "mat20_cv": dms_comp["mat20_crossavor"],
        "mat20_crossavor": dms_comp["mat20_crossavor"],
        "mat20_extratrees": dms_comp["mat20_extratrees"],
        "iqr20_crossavor": dms_comp["iqr20_crossavor"],
        "iqr20_extratrees": dms_comp["iqr20_extratrees"],
    }
    for pid, tensor in dms_res["dms_cv_by_pid"].items():
        dms_pack[f"dms_{pid}"] = tensor.astype(np.float32)
    np.savez_compressed(out_dir / "dms_tensors.npz", **dms_pack)

    rules_res = evaluate_behavioral_rules(split_data, ckpts, comparators, dms_res["rule_rows"], seed=args.seed)
    iso_res = run_isosteric_charge_scan(dms_res["rule_rows"], seed=args.seed)
    order_res = run_sequence_order_controls(split_data, ckpts, encoder, comparators, n_shuffles=10, seed=args.seed)
    mp_res = evaluate_matched_pairs_and_anagrams(split_data, ckpts, comparators, project_root=PROJECT_ROOT, seed=args.seed)
    strat_res = evaluate_stratified_performance(split_data, ckpts, comparators, project_root=PROJECT_ROOT)
    shap_res = run_modality_attribution_and_shapley(
        split_data, results_dir, device, loaded_ckpts=ckpts, main_model_name=model_name, seed=args.seed
    )
    full_wt_probs = score_crossavor_bundle(
        ckpts, split_data, folds=split_data["folds"], fold_matched=(split == "oof")
    )["probs"]
    np.save(out_dir / "wt_probs_10view.npy", full_wt_probs.astype(np.float32))
    save_json(dms_res["rule_rows"], out_dir / "dms_rule_rows.json")
    exemplars = select_oof_exemplar_logos(split_data, full_wt_probs, min_len=4)

    null_res = None
    if not args.skip_label_perm:
        null_res = run_label_permutation_null(
            ckpts, results_dir, device, project_root=PROJECT_ROOT, n_runs=3, base_seed=9001
        )

    trunc_res = run_exopeptidase_truncations(split_data, ckpts, encoder, max_per_taste=12, batch_size=args.batch_size)
    epist_res = run_pairwise_epistasis_scan(
        split_data, ckpts, encoder, results_dir, device, max_peptides_per_taste=8, batch_size=args.batch_size
    )
    spps_csv = out_dir / "wetlab_spps_candidates.csv"
    wetlab_res = build_wetlab_hypothesis_panels(
        split_data,
        dms_res,
        trunc_res,
        epist_res,
        out_csv_path=spps_csv,
        order_res=order_res,
        loaded_ckpts=ckpts,
        encoder=encoder,
        project_root=PROJECT_ROOT,
    )

    beh_elapsed = round(time.time() - t0, 2)
    summary = {
        "split": split,
        "model_name": model_name,
        "elapsed_sec": beh_elapsed,
        "behavioral_elapsed_sec": beh_elapsed,
        "n_peptides": dms_res["n_peptides"],
        "n_mutants_scored": dms_res["n_mutants_scored"],
        "dms_comparator": {"per_taste": dms_comp["per_taste"], "aa_order": dms_comp["aa_order"]},
        "behavioral_rules": rules_res,
        "isosteric": iso_res,
        "sequence_order": order_res,
        "matched_pairs": mp_res,
        "stratified_auprc": strat_res,
        "shapley": shap_res,
        "exemplar_logos": exemplars,
        "label_perm_null": null_res,
        "exopeptidase_truncations": trunc_res,
        "pairwise_epistasis": epist_res,
        "wetlab_panels": wetlab_res,
    }
    save_json(summary, out_path)
    log_provenance_event(out_dir.parent, f"behavioral_{split}_complete", {"elapsed_sec": summary["elapsed_sec"]})
    logging.info("Phase [behavioral | split=%s] finished in %.1fs -> %s", split, summary["elapsed_sec"], out_path)
    return summary


def run_phase_gradients(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    split = args.split
    results_dir = PROJECT_ROOT / args.results_root
    out_dir = results_dir / "interpretability" / split
    out_path = out_dir / "gradients_summary.json"
    if args.resume and out_path.exists():
        logging.info("[SKIP] Found existing gradients summary: %s", out_path)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.time()
    model_name, model_dir = resolve_model_dir(results_dir, args.model_name)
    logging.info("Phase [gradients | model=%s | split=%s] starting on %s...", model_name, split, device)
    split_data = load_split_data(split, project_root=PROJECT_ROOT, verify_integrity=True)
    train_data = split_data if split == "oof" else load_split_data("oof", project_root=PROJECT_ROOT, verify_integrity=False)

    ckpts = load_crossavor_ensemble(model_dir, device)
    comparators = ComparatorSuite(project_root=PROJECT_ROOT, seed=args.seed).fit(train_data)
    encoder = LiveMultimodalEncoder(device=device, seed=args.seed)
    encoder.prefill_cache_from_split(split_data)

    pre_res = verify_pre_attribution_assertions(split_data, ckpts, encoder, device)

    bio16_res = run_bio16_attribution_and_permutation(
        split_data, ckpts, comparators, device, n_perm_repeats=20, seed=args.seed
    )
    bio16_ig = bio16_res.pop("ig_tensor")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "conv130_ig.npy", bio16_ig)

    adebayo_res = run_adebayo_sanity_checks(
        split_data, ckpts, bio16_ig, device, n_samples_check=80, seed=args.seed, comparators=comparators
    )
    stability_res = run_checkpoint_attribution_stability(split_data, ckpts, device, n_samples=40, seed=args.seed)

    chem_res = run_chemberta_attributions(
        split_data, ckpts, encoder, device,
        n_eg_samples=args.n_eg_samples, n_ig_steps=args.n_ig_steps, seed=args.seed,
    )
    chem_res_eg = chem_res.pop("residue_eg")
    chem_res_pad_ig = chem_res.pop("residue_pad_ig", None)
    chem_atom_eg = chem_res.pop("atom_eg")
    _save_prefixed_npz(out_dir / "chem_residue_eg.npz", chem_res_eg, prefix="")
    if chem_res_pad_ig is not None:
        _save_prefixed_npz(out_dir / "chem_residue_pad_ig.npz", chem_res_pad_ig, prefix="")
    _save_prefixed_npz(out_dir / "chem_atom_eg.npz", chem_atom_eg, prefix="atom_")

    esm_res = run_esm2_attributions(
        split_data, ckpts, encoder, device,
        n_eg_samples=args.n_eg_samples, n_ig_steps=args.n_ig_steps, seed=args.seed,
    )
    esm_res_eg = esm_res.pop("residue_eg")
    esm_res_mask_ig = esm_res.pop("residue_mask_ig", None)
    _save_prefixed_npz(out_dir / "esm_residue_eg.npz", esm_res_eg, prefix="")
    if esm_res_mask_ig is not None:
        _save_prefixed_npz(out_dir / "esm_residue_mask_ig.npz", esm_res_mask_ig, prefix="")

    cs_null_res = run_cross_stream_random_direction_null(
        split_data, {"residue_eg": esm_res_eg}, {"residue_eg": chem_res_eg}, n_null_draws=500, seed=args.seed
    )

    geom_res = run_representation_geometry_audit(
        split_data, ckpts, results_dir=results_dir, device=device, seed=args.seed
    )
    coords_2d = geom_res.pop("projection_2d", None)
    if coords_2d is not None:
        np.save(out_dir / "trunk_projection_2d.npy", coords_2d)

    tcf_res = run_terminal_chemistry_counterfactuals(split_data, ckpts, encoder, n_samples=80, seed=args.seed)
    csp_res = run_cross_stream_perturbation_consistency(split_data, ckpts, encoder, n_peptides=40, seed=args.seed)
    arch_mech = run_architecture_mechanics_audit(split_data, ckpts, device, seed=args.seed)
    lg_arr = arch_mech.pop("len_gates_array", None)
    if lg_arr is not None:
        np.save(out_dir / "len_gates.npy", lg_arr)

    grad_elapsed = round(time.time() - t0, 2)
    summary = {
        "split": split,
        "model_name": model_name,
        "elapsed_sec": grad_elapsed,
        "gradients_elapsed_sec": grad_elapsed,
        "pre_attribution_assertions": pre_res,
        "bio16_attribution": bio16_res,
        "adebayo": adebayo_res,
        "checkpoint_stability": stability_res,
        "chemberta_attribution": chem_res,
        "esm2_attribution": esm_res,
        "cross_stream_null": cs_null_res,
        "geometry": geom_res,
        "architecture_mechanics": arch_mech,
        "terminal_chemistry": tcf_res,
        "cross_stream_perturbation": csp_res,
    }
    save_json(summary, out_path)
    log_provenance_event(out_dir.parent, f"gradients_{split}_complete", {"elapsed_sec": summary["elapsed_sec"]})
    logging.info("Phase [gradients | split=%s] finished in %.1fs -> %s", split, summary["elapsed_sec"], out_path)
    return summary


def run_phase_gradients_chem(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    split = args.split
    results_dir = PROJECT_ROOT / args.results_root
    out_dir = results_dir / "interpretability" / split
    out_path = out_dir / "gradients_chem_summary.json"
    if args.resume and (out_path.exists() or (out_dir / "gradients_summary.json").exists()):
        existing = out_path if out_path.exists() else (out_dir / "gradients_summary.json")
        logging.info("[SKIP] Found existing gradients_chem summary: %s", existing)
        return json.loads(existing.read_text(encoding="utf-8"))

    t0 = time.time()
    model_name, model_dir = resolve_model_dir(results_dir, args.model_name)
    logging.info("Phase [gradients_chem | model=%s | split=%s] starting on %s...", model_name, split, device)
    split_data = load_split_data(split, project_root=PROJECT_ROOT, verify_integrity=True)
    ckpts = load_crossavor_ensemble(model_dir, device)
    encoder = LiveMultimodalEncoder(device=device, seed=args.seed)
    encoder.prefill_cache_from_split(split_data)

    pre_res = verify_pre_attribution_assertions(split_data, ckpts, encoder, device)
    chem_res = run_chemberta_attributions(
        split_data, ckpts, encoder, device,
        n_eg_samples=args.n_eg_samples, n_ig_steps=args.n_ig_steps, seed=args.seed,
    )
    chem_res_eg = chem_res.pop("residue_eg")
    chem_res_pad_ig = chem_res.pop("residue_pad_ig", None)
    chem_atom_eg = chem_res.pop("atom_eg")
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_prefixed_npz(out_dir / "chem_residue_eg.npz", chem_res_eg, prefix="")
    if chem_res_pad_ig is not None:
        _save_prefixed_npz(out_dir / "chem_residue_pad_ig.npz", chem_res_pad_ig, prefix="")
    _save_prefixed_npz(out_dir / "chem_atom_eg.npz", chem_atom_eg, prefix="atom_")

    tcf_res = run_terminal_chemistry_counterfactuals(split_data, ckpts, encoder, n_samples=80, seed=args.seed)

    elapsed = round(time.time() - t0, 2)
    summary = {
        "split": split,
        "model_name": model_name,
        "gradients_chem_elapsed_sec": elapsed,
        "pre_attribution_assertions": pre_res,
        "chemberta_attribution": chem_res,
        "terminal_chemistry": tcf_res,
    }
    save_json(summary, out_path)
    log_provenance_event(out_dir.parent, f"gradients_chem_{split}_complete", {"elapsed_sec": elapsed})
    logging.info("Phase [gradients_chem | split=%s] finished in %.1fs -> %s", split, elapsed, out_path)
    return summary


def run_phase_gradients_esm_bio(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
    split = args.split
    results_dir = PROJECT_ROOT / args.results_root
    out_dir = results_dir / "interpretability" / split
    out_path = out_dir / "gradients_esm_bio_summary.json"
    if args.resume and (out_path.exists() or (out_dir / "gradients_summary.json").exists()):
        existing = out_path if out_path.exists() else (out_dir / "gradients_summary.json")
        logging.info("[SKIP] Found existing gradients_esm_bio summary: %s", existing)
        return json.loads(existing.read_text(encoding="utf-8"))

    t0 = time.time()
    model_name, model_dir = resolve_model_dir(results_dir, args.model_name)
    logging.info("Phase [gradients_esm_bio | model=%s | split=%s] starting on %s...", model_name, split, device)
    split_data = load_split_data(split, project_root=PROJECT_ROOT, verify_integrity=True)
    train_data = split_data if split == "oof" else load_split_data("oof", project_root=PROJECT_ROOT, verify_integrity=False)

    ckpts = load_crossavor_ensemble(model_dir, device)
    comparators = ComparatorSuite(project_root=PROJECT_ROOT, seed=args.seed).fit(train_data)
    encoder = LiveMultimodalEncoder(device=device, seed=args.seed)
    encoder.prefill_cache_from_split(split_data)

    bio16_res = run_bio16_attribution_and_permutation(
        split_data, ckpts, comparators, device, n_perm_repeats=20, seed=args.seed
    )
    bio16_ig = bio16_res.pop("ig_tensor")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "conv130_ig.npy", bio16_ig)

    adebayo_res = run_adebayo_sanity_checks(
        split_data, ckpts, bio16_ig, device, n_samples_check=80, seed=args.seed, comparators=comparators
    )
    stability_res = run_checkpoint_attribution_stability(split_data, ckpts, device, n_samples=40, seed=args.seed)

    esm_res = run_esm2_attributions(
        split_data, ckpts, encoder, device,
        n_eg_samples=args.n_eg_samples, n_ig_steps=args.n_ig_steps, seed=args.seed,
    )
    esm_res_eg = esm_res.pop("residue_eg")
    esm_res_mask_ig = esm_res.pop("residue_mask_ig", None)
    _save_prefixed_npz(out_dir / "esm_residue_eg.npz", esm_res_eg, prefix="")
    if esm_res_mask_ig is not None:
        _save_prefixed_npz(out_dir / "esm_residue_mask_ig.npz", esm_res_mask_ig, prefix="")

    geom_res = run_representation_geometry_audit(
        split_data, ckpts, results_dir=results_dir, device=device, seed=args.seed
    )
    coords_2d = geom_res.pop("projection_2d", None)
    if coords_2d is not None:
        np.save(out_dir / "trunk_projection_2d.npy", coords_2d)

    csp_res = run_cross_stream_perturbation_consistency(split_data, ckpts, encoder, n_peptides=40, seed=args.seed)
    arch_mech = run_architecture_mechanics_audit(split_data, ckpts, device, seed=args.seed)
    lg_arr = arch_mech.pop("len_gates_array", None)
    if lg_arr is not None:
        np.save(out_dir / "len_gates.npy", lg_arr)

    elapsed = round(time.time() - t0, 2)
    summary = {
        "split": split,
        "model_name": model_name,
        "gradients_esm_bio_elapsed_sec": elapsed,
        "bio16_attribution": bio16_res,
        "adebayo": adebayo_res,
        "checkpoint_stability": stability_res,
        "esm2_attribution": esm_res,
        "geometry": geom_res,
        "architecture_mechanics": arch_mech,
        "cross_stream_perturbation": csp_res,
    }
    save_json(summary, out_path)
    log_provenance_event(out_dir.parent, f"gradients_esm_bio_{split}_complete", {"elapsed_sec": elapsed})
    logging.info("Phase [gradients_esm_bio | split=%s] finished in %.1fs -> %s", split, elapsed, out_path)
    return summary


def run_phase_finalize(args: argparse.Namespace, figures_only: bool = False) -> Dict[str, Any]:
    split = args.split
    interp_root = PROJECT_ROOT / args.results_root / "interpretability"
    split_dir = interp_root / split
    oof_bundle = _load_json_if_exists(interp_root / "oof" / "oof_summary.json")
    beh = _load_json_if_exists(split_dir / "behavioral_summary.json") or {}
    grad = _load_json_if_exists(split_dir / "gradients_summary.json") or {}
    grad_chem = _load_json_if_exists(split_dir / "gradients_chem_summary.json") or {}
    grad_esm_bio = _load_json_if_exists(split_dir / "gradients_esm_bio_summary.json") or {}
    grad_merged = {**grad_chem, **grad_esm_bio, **grad}
    prev_full = _load_json_if_exists(split_dir / "interpretability_full_summary.json") or {}
    if figures_only and not (beh or grad_merged) and prev_full:
        merged: Dict[str, Any] = dict(prev_full)
    else:
        merged = {**beh, **grad_merged, "split": split}

    split_data = _load_lightweight_split_meta(split)
    dms_npz = _load_npz_dict(split_dir / "dms_tensors.npz")
    esm_eg = _load_npz_dict(split_dir / "esm_residue_eg.npz")
    chem_eg = _load_npz_dict(split_dir / "chem_residue_eg.npz")
    atom_eg_npz = _load_npz_dict(split_dir / "chem_atom_eg.npz")

    if "cross_stream_null" not in merged:
        if figures_only and "cross_stream_null" in prev_full:
            merged["cross_stream_null"] = prev_full["cross_stream_null"]
        elif esm_eg and chem_eg:
            merged["cross_stream_null"] = run_cross_stream_random_direction_null(
                split_data, {"residue_eg": esm_eg}, {"residue_eg": chem_eg}, n_null_draws=500, seed=args.seed
            )

    dms_by_pid = {k[4:]: arr for k, arr in dms_npz.items() if k.startswith("dms_")} if dms_npz else None
    if figures_only and "faithfulness" in prev_full:
        merged["faithfulness"] = prev_full["faithfulness"]
    elif dms_by_pid and esm_eg and chem_eg:
        merged["faithfulness"] = run_ig_to_dms_faithfulness(
            split_data,
            {"dms_cv_by_pid": dms_by_pid},
            {"residue_eg": esm_eg},
            {"residue_eg": chem_eg},
            seed=args.seed,
        )

    ledger = build_claims_ledger(oof_bundle, merged)
    merged["claims_ledger"] = ledger
    if not figures_only:
        save_json(ledger, split_dir / "claims_ledger.json")
        save_json(merged, split_dir / "interpretability_full_summary.json")

    coords_2d = np.load(split_dir / "trunk_projection_2d.npy") if (split_dir / "trunk_projection_2d.npy").exists() else None
    mat20_cv = dms_npz.get("mat20_cv") if dms_npz is not None else None

    fig_dir = PROJECT_ROOT / args.report_dir / "figures" / "interpretability"
    report_path = PROJECT_ROOT / args.report_dir / "interpretability_report.md"

    gen_figs = generate_all_interpretability_figures(
        oof_results=oof_bundle,
        test_results=merged,
        claims_ledger=ledger,
        fig_dir=fig_dir,
        dms_mat20=mat20_cv,
        coords_2d=coords_2d,
        y_test=split_data["y"],
        dms_npz=dms_npz,
    )
    compile_interpretability_report(oof_bundle, merged, ledger, gen_figs, report_path)

    gallery_cards = []
    if args.render_per_sample:
        gallery_cards = render_per_sample_gallery(
            split_data, dms_npz, atom_eg_npz, fig_dir / "per_sample", workers=int(args.workers)
        )

    manifest = {
        "split": split,
        "report_path": str(report_path),
        "figures": gen_figs,
        "n_per_sample_cards": len(gallery_cards),
    }
    save_json(manifest, split_dir / "figure_manifest.json")
    log_provenance_event(interp_root, f"finalize_{split}_complete", {"n_figures": len(gen_figs), "n_cards": len(gallery_cards)})
    logging.info("Phase [finalize | split=%s] complete -> %s (%d files)", split, report_path, len(gen_figs))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Crossavor Mechanistic Interpretability & Audit Suite")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=[
            "calibrate_oof",
            "behavioral",
            "gradients",
            "gradients_chem",
            "gradients_esm_bio",
            "finalize",
            "figures_only",
            "all",
        ],
    )
    parser.add_argument("--split", type=str, default="test", choices=["oof", "test"])
    parser.add_argument(
        "--model_name",
        type=str,
        default="auto",
        help="Locked Crossavor arm to interpret ('auto' selects #1 CV arm from cv_summary.csv)",
    )
    parser.add_argument("--results_root", type=str, default="results")
    parser.add_argument("--report_dir", type=str, default="report")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--n_eg_samples", type=int, default=16)
    parser.add_argument("--n_ig_steps", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4, help="CPU workers for optional per-sample card rendering")
    parser.add_argument("--resume", action="store_true", help="Skip phases with existing summary JSONs")
    parser.add_argument("--skip_label_perm", action="store_true", help="Skip isolated 3-run label-permutation retrain")
    parser.add_argument("--render_per_sample", action="store_true", help="Render per-peptide DMS + 2D RDKit atom saliency cards")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    seed_everything(args.seed)
    device = _resolve_device(args.device)
    if device.type == "cuda" and os.environ.get("GSUB_VRAM_GB_PER_GPU"):
        try:
            dev_idx = device.index if device.index is not None else 0
            vram_gb = float(os.environ["GSUB_VRAM_GB_PER_GPU"])
            total_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024.0 ** 3)
            frac = min(0.95, max(0.05, (vram_gb - 0.5) / max(total_gb, 1.0)))
            torch.cuda.set_per_process_memory_fraction(frac, device=dev_idx)
        except Exception:
            pass

    if args.phase == "calibrate_oof":
        run_phase_calibrate_oof(args, device)
    elif args.phase == "behavioral":
        run_phase_behavioral(args, device)
    elif args.phase == "gradients":
        run_phase_gradients(args, device)
    elif args.phase == "gradients_chem":
        run_phase_gradients_chem(args, device)
    elif args.phase == "gradients_esm_bio":
        run_phase_gradients_esm_bio(args, device)
    elif args.phase == "finalize":
        run_phase_finalize(args, figures_only=False)
    elif args.phase == "figures_only":
        run_phase_finalize(args, figures_only=True)
    elif args.phase == "all":
        run_phase_calibrate_oof(args, device)
        run_phase_behavioral(args, device)
        run_phase_gradients(args, device)
        run_phase_finalize(args, figures_only=False)


if __name__ == "__main__":
    main()
