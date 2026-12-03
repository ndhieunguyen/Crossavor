#!/usr/bin/env python3
"""
script/06_compile_report.py
Crossavor: Held-Out Test Evaluator, Paired Cluster Bootstrap, and Report Compiler

Discovers completed Crossavor runs under `<results_root>/crossavor_*/` and
`<results_root>/ablations/crossavor_*/`, runs BCa paired cluster bootstrap
(default B = 10,000 across 131 held-out test components) against
Pep-Taste-Predictor and Fine-tuned FART, and writes benchmark tables,
Markdown reports, and figures.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.integrity import verify_dataset_integrity
from src.models.crossavor import BIO16_COLS, CrossavorModel, TASTES
from src.models.crossavor_splitplr import CrossavorSplitPLRModel, build_conventional_130d_matrix
from src.reporting import generate_performance_figures


def _fast_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact sklearn-equivalent step-function Average Precision (drift < 1e-12)."""
    pos = float(y_true.sum())
    if pos <= 0.0:
        return 0.0
    if pos >= len(y_true):
        return 1.0
    order = np.argsort(-y_score, kind="mergesort")
    ys = y_score[order]
    yt = y_true[order]
    distinct = np.where(np.diff(ys))[0]
    thr_idx = np.r_[distinct, len(yt) - 1]
    tps = np.cumsum(yt)[thr_idx]
    fps = (1 + thr_idx) - tps
    prec = tps / (tps + fps)
    rec = tps / pos
    d_rec = np.diff(np.r_[0.0, rec])
    return float(np.sum(d_rec * prec))


def _fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact sklearn-equivalent tie-aware ROC-AUC (drift < 1e-12)."""
    n_pos = float(y_true.sum())
    n_neg = float(len(y_true) - n_pos)
    if n_pos <= 0.0 or n_neg <= 0.0:
        return 0.5
    ranks = stats.rankdata(y_score, method="average")
    sum_pos_ranks = float(ranks[y_true == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def _fast_mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / denom) if denom > 0.0 else 0.0


def compute_eval_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    aps, aucs, m05s = [], [], []
    per_taste = {}
    for j, t in enumerate(TASTES):
        yt = y_true[:, j].astype(int)
        yp = probs[:, j].astype(np.float64)
        ap = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else float(yt.mean())
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.5
        p05 = (yp >= 0.50).astype(int)
        m05 = float(matthews_corrcoef(yt, p05)) if (len(np.unique(p05)) > 1 and len(np.unique(yt)) > 1) else 0.0
        aps.append(ap)
        aucs.append(auc)
        m05s.append(m05)
        per_taste[t] = {
            "auprc": round(ap, 4),
            "auroc": round(auc, 4),
            "mcc_05": round(m05, 4),
            "threshold": 0.50,
        }
    return {
        "macro_auprc": round(float(np.mean(aps)), 4),
        "macro_auroc": round(float(np.mean(aucs)), 4),
        "macro_mcc_05": round(float(np.mean(m05s)), 4),
        "per_taste": per_taste,
    }


def build_cluster_bootstrap_indices(cluster_ids: np.ndarray, n_bootstrap: int, seed: int = 42) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(cluster_ids)
    c2idx = {c: np.where(cluster_ids == c)[0] for c in uniq}
    return [np.concatenate([c2idx[c] for c in rng.choice(uniq, size=len(uniq), replace=True)]) for _ in range(n_bootstrap)]


def build_cluster_jackknife_indices(cluster_ids: np.ndarray) -> List[np.ndarray]:
    uniq = np.unique(cluster_ids)
    return [np.where(cluster_ids != c)[0] for c in uniq]


def evaluate_bootstrap_series(
    y_true: np.ndarray,
    probs: np.ndarray,
    boot_indices: List[np.ndarray],
) -> Dict[str, np.ndarray]:
    n_b = len(boot_indices)
    ap_arr = np.empty(n_b, dtype=np.float64)
    auc_arr = np.empty(n_b, dtype=np.float64)
    m05_arr = np.empty(n_b, dtype=np.float64)
    p05_all = (probs >= 0.50).astype(np.int8)
    yt_int = y_true.astype(np.int8)

    for b, idx in enumerate(boot_indices):
        yb, pb, b05 = yt_int[idx], probs[idx], p05_all[idx]
        ap_s = auc_s = m05_s = 0.0
        valid = 0
        for j in range(5):
            yj = yb[:, j]
            s = int(yj.sum())
            if s == 0 or s == len(yj):
                continue
            ap_s += _fast_ap(yj, pb[:, j])
            auc_s += _fast_roc_auc(yj, pb[:, j])
            m05_s += _fast_mcc(yj, b05[:, j])
            valid += 1
        if valid > 0:
            ap_arr[b] = ap_s / valid
            auc_arr[b] = auc_s / valid
            m05_arr[b] = m05_s / valid
        else:
            ap_arr[b] = auc_arr[b] = m05_arr[b] = np.nan

    return {"auprc": ap_arr, "auroc": auc_arr, "mcc_05": m05_arr}


def _bca_ci_and_p(diff: np.ndarray, d_obs: float, jack: np.ndarray, alpha: float = 0.05) -> Tuple[List[float], float]:
    """Bias-Corrected and Accelerated (BCa) cluster-bootstrap CI and two-sided p-value."""
    n_b = len(diff)
    if n_b == 0 or float(np.std(diff)) < 1e-12:
        return [round(float(d_obs), 4), round(float(d_obs), 4)], (1.0 if abs(d_obs) < 1e-12 else 0.0)

    prop_less = (float(np.sum(diff < d_obs)) + 0.5 * float(np.sum(diff == d_obs)) + 0.5) / (n_b + 1.0)
    z0 = float(stats.norm.ppf(np.clip(prop_less, 0.5 / (n_b + 1.0), 1.0 - 0.5 / (n_b + 1.0))))

    jack_valid = jack[np.isfinite(jack)]
    if len(jack_valid) >= 3:
        j_diff = float(np.mean(jack_valid)) - jack_valid
        denom = 6.0 * (float(np.sum(j_diff ** 2)) ** 1.5)
        acc = float(np.clip(np.sum(j_diff ** 3) / denom, -0.25, 0.25)) if denom > 1e-15 else 0.0
    else:
        acc = 0.0

    def _adj_q(z_q: float) -> float:
        d = 1.0 - acc * (z0 + z_q)
        if abs(d) < 1e-6:
            d = 1e-6 if d >= 0.0 else -1e-6
        return float(stats.norm.cdf(z0 + (z0 + z_q) / d))

    q_lo = float(np.clip(_adj_q(float(stats.norm.ppf(alpha / 2.0))), 0.0, 1.0))
    q_hi = float(np.clip(_adj_q(float(stats.norm.ppf(1.0 - alpha / 2.0))), 0.0, 1.0))
    ci = [round(float(np.percentile(diff, 100.0 * q_lo)), 4), round(float(np.percentile(diff, 100.0 * q_hi)), 4)]

    prop_zero = (float(np.sum(diff < 0.0)) + 0.5 * float(np.sum(diff == 0.0)) + 0.5) / (n_b + 1.0)
    z_zero = float(stats.norm.ppf(np.clip(prop_zero, 0.5 / (n_b + 1.0), 1.0 - 0.5 / (n_b + 1.0))))
    u = z_zero - z0
    d_inv = 1.0 + acc * u
    if abs(d_inv) < 1e-6:
        d_inv = 1e-6 if d_inv >= 0.0 else -1e-6
    z_alpha = (u / d_inv) - z0
    p_one = float(stats.norm.cdf(z_alpha))
    p_two = float(min(1.0, max(2.0 / (n_b + 1.0), 2.0 * min(p_one, 1.0 - p_one))))
    return ci, round(p_two, 4)


def summarize_paired_delta(
    cand_series: Dict[str, np.ndarray],
    base_series: Dict[str, np.ndarray],
    cand_obs: Dict[str, Any],
    base_obs: Dict[str, Any],
    cand_jack: Dict[str, np.ndarray],
    base_jack: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    obs_key_map = {
        "auprc": "macro_auprc",
        "auroc": "macro_auroc",
        "mcc_05": "macro_mcc_05",
    }
    out = {}
    for k in ("auprc", "auroc", "mcc_05"):
        d_obs = float(cand_obs[obs_key_map[k]]) - float(base_obs[obs_key_map[k]])
        diff = cand_series[k] - base_series[k]
        diff = diff[np.isfinite(diff)]
        jack = cand_jack[k] - base_jack[k]
        ci_bca, p_bca = _bca_ci_and_p(diff, d_obs, jack)
        n_b = len(diff)
        p_pct = float(min(1.0, 2.0 * min((np.sum(diff <= 0.0) + 0.5) / (n_b + 1.0), (np.sum(diff >= 0.0) + 0.5) / (n_b + 1.0)))) if n_b > 0 else 1.0
        out[k] = {
            "delta_obs": round(d_obs, 4),
            "delta_mean": round(float(np.mean(diff)), 4) if n_b > 0 else 0.0,
            "ci95": ci_bca,
            "p_two_sided": p_bca,
            "ci95_percentile": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)] if n_b > 0 else [0.0, 0.0],
            "p_two_sided_percentile": round(p_pct, 4),
        }
    return out


def _resolve_rel_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    return PROJECT_ROOT / p


def _extract_array(npz_obj, preferred_keys: List[str]) -> np.ndarray:
    for k in preferred_keys:
        if k in npz_obj:
            return npz_obj[k].astype(np.float32)
    raise KeyError(f"None of {preferred_keys} found in npz keys={list(npz_obj.keys())}")


def load_test_features(features_dir: Path, feature_sources: Dict[str, Any]) -> Dict[str, Optional[np.ndarray]]:
    pep_npz = feature_sources.get("pep_npz")
    mol_npz = feature_sources.get("mol_npz")
    pep_path = _resolve_rel_path(pep_npz) if pep_npz else (features_dir / "esm2_t12_35m_unpooled_tokens.npz")
    mol_path = _resolve_rel_path(mol_npz) if mol_npz else (features_dir / "chemberta_mtr_unpooled_tokens.npz")

    esm = np.load(pep_path)
    chem = np.load(mol_path)
    pep_desc = np.load(features_dir / "pep_taste_predictor_features_432d.npz", allow_pickle=True)
    feat_names = list(pep_desc["feature_names"])
    bio16_idx = [feat_names.index(col) for col in BIO16_COLS]
    bio16_te = pep_desc["X_test"][:, bio16_idx].astype(np.float32)

    rich_path = features_dir / "rich_chem_88d.npz"
    if rich_path.exists():
        rc = np.load(rich_path, allow_pickle=True)
        rich104_te = np.hstack([bio16_te, rc["X_test"].astype(np.float32)]).astype(np.float32)
        len_te: Optional[np.ndarray] = rc["len_test"].astype(np.float32)
    else:
        rich104_te = bio16_te
        len_te = None

    out: Dict[str, Optional[np.ndarray]] = {
        "pep_test": _extract_array(esm, ["test_pooled", "X_test", "test"]),
        "mol_test": _extract_array(chem, ["test_pooled", "X_test", "test"]),
        "bio16_test": rich104_te,
        "len_test": len_te,
        "pep_tokens_test": esm["test_tokens"].astype(np.float32) if "test_tokens" in esm else None,
        "pep_mask_test": esm["test_mask"].astype(np.int8) if "test_mask" in esm else None,
        "mol_tokens_test": chem["test_tokens"].astype(np.float16) if "test_tokens" in chem else None,
        "mol_mask_test": chem["test_mask"].astype(np.int8) if "test_mask" in chem else None,
    }
    ty_path = features_dir / "chemberta_tyche_k9_unpooled_tokens.npz"
    if ty_path.exists():
        ty = np.load(ty_path)
        out["mol_tyche_test"] = ty["test_pooled"].astype(np.float32)
        out["mol_tyche_tokens_test"] = ty["test_tokens"].astype(np.float16)
        out["mol_tyche_mask_test"] = ty["test_mask"].astype(np.int8)
    ep_path = features_dir / "esm2_t12_35m_lora_prefix_l10.npz"
    if ep_path.exists():
        ep = np.load(ep_path)
        out["pep_prefix_test"] = ep["test_prefix"].astype(np.float32)
        out["pep_prefix_mask_test"] = ep["test_mask"].astype(np.int8)
    cp_path = features_dir / "chemberta_mtr_lora_prefix_l1.npz"
    if cp_path.exists():
        cp = np.load(cp_path)
        out["mol_prefix_test"] = cp["test_prefix"].astype(np.float16)
        out["mol_prefix_mask_test"] = cp["test_mask"].astype(np.int8)
    tp_path = features_dir / "chemberta_tyche_k9_lora_prefix_l1.npz"
    if tp_path.exists():
        tp = np.load(tp_path)
        out["mol_tyche_prefix_test"] = tp["test_prefix"].astype(np.float16)
        out["mol_tyche_prefix_mask_test"] = tp["test_mask"].astype(np.int8)
    return out


def predict_from_checkpoints(
    ckpt_paths: List[Path],
    test_feats: Dict[str, Optional[np.ndarray]],
    device: torch.device,
    eval_batch_size: int = 64,
    test_sequences: Optional[List[str]] = None,
) -> np.ndarray:
    pep_t = torch.tensor(test_feats["pep_test"], dtype=torch.float32, device=device)  # type: ignore[arg-type]
    mol_t = torch.tensor(test_feats["mol_test"], dtype=torch.float32, device=device)  # type: ignore[arg-type]
    mol_tyche_t = (
        torch.tensor(test_feats["mol_tyche_test"], dtype=torch.float32, device=device)
        if test_feats.get("mol_tyche_test") is not None else None
    )
    pep_tok_t = (
        torch.tensor(test_feats["pep_tokens_test"], dtype=torch.float32, device=device)
        if test_feats.get("pep_tokens_test") is not None else None
    )
    pep_msk_t = (
        torch.tensor(test_feats["pep_mask_test"], dtype=torch.int8, device=device)
        if test_feats.get("pep_mask_test") is not None else None
    )
    mol_tok_t = (
        torch.tensor(test_feats["mol_tokens_test"], dtype=torch.float16, device=device)
        if test_feats.get("mol_tokens_test") is not None else None
    )
    mol_msk_t = (
        torch.tensor(test_feats["mol_mask_test"], dtype=torch.int8, device=device)
        if test_feats.get("mol_mask_test") is not None else None
    )
    pep_pre_t = (
        torch.tensor(test_feats["pep_prefix_test"], dtype=torch.float32, device=device)
        if test_feats.get("pep_prefix_test") is not None else None
    )
    pep_pre_msk_t = (
        torch.tensor(test_feats["pep_prefix_mask_test"], dtype=torch.int8, device=device)
        if test_feats.get("pep_prefix_mask_test") is not None else None
    )
    mol_pre_t = (
        torch.tensor(test_feats["mol_prefix_test"], dtype=torch.float16, device=device)
        if test_feats.get("mol_prefix_test") is not None else None
    )
    mol_pre_msk_t = (
        torch.tensor(test_feats["mol_prefix_mask_test"], dtype=torch.int8, device=device)
        if test_feats.get("mol_prefix_mask_test") is not None else None
    )
    mol_ty_tok_np = test_feats.get("mol_tyche_tokens_test")
    mol_ty_msk_np = test_feats.get("mol_tyche_mask_test")
    mol_ty_pre_np = test_feats.get("mol_tyche_prefix_test")
    mol_ty_pmsk_np = test_feats.get("mol_tyche_prefix_mask_test")

    b16_raw = test_feats["bio16_test"]
    assert b16_raw is not None
    len_t = (
        torch.tensor(test_feats["len_test"], dtype=torch.float32, device=device)
        if test_feats.get("len_test") is not None else None
    )
    n_test = len(b16_raw)

    probs_list = []
    conv130_raw: Optional[np.ndarray] = None
    for p in ckpt_paths:
        ckpt = torch.load(p, map_location=device, weights_only=False)
        if "hp" in ckpt and "cont_idx" in ckpt:
            assert pep_pre_t is not None and pep_pre_msk_t is not None
            assert mol_pre_t is not None and mol_pre_msk_t is not None
            assert len_t is not None and test_sequences is not None
            if conv130_raw is None:
                conv130_raw, _, _ = build_conventional_130d_matrix(b16_raw, test_sequences)
            cont_idx = list(ckpt["cont_idx"])
            bin_idx = list(ckpt["bin_idx"])
            model_sp = CrossavorSplitPLRModel(
                hp=ckpt["hp"],
                cont_idx=cont_idx,
                bin_idx=bin_idx,
                pep_dim=int(pep_pre_t.shape[-1]),
                mol_dim=int(mol_pre_t.shape[-1]),
                len_dim=int(len_t.shape[-1]),
            ).to(device)
            model_sp.load_state_dict(ckpt["model_state_dict"], strict=True)
            model_sp.eval()

            X_te = conv130_raw[:, : len(cont_idx) + len(bin_idx)].copy()
            mu = np.asarray(ckpt["sc_cont_mean"], dtype=np.float32)
            sd = np.asarray(ckpt["sc_cont_scale"], dtype=np.float32)
            sd = np.where(sd == 0.0, 1.0, sd)
            X_te[:, cont_idx] = np.clip((X_te[:, cont_idx] - mu) / sd, -8.0, 8.0)
            conv_t = torch.tensor(X_te, dtype=torch.float32, device=device)

            use_tta = bool(ckpt["hp"].get("use_tyche_tta", True)) and mol_ty_pre_np is not None and mol_ty_pmsk_np is not None
            views = list(range(10)) if use_tta else [0]
            ckpt_probs = np.zeros((n_test, 5), dtype=np.float64)
            with torch.no_grad():
                for vk in views:
                    v_probs = np.zeros((n_test, 5), dtype=np.float32)
                    for start in range(0, n_test, eval_batch_size):
                        end = min(n_test, start + eval_batch_size)
                        if vk > 0 and mol_ty_pre_np is not None and mol_ty_pmsk_np is not None:
                            ms = torch.tensor(mol_ty_pre_np[start:end, vk - 1], dtype=torch.float16, device=device)
                            mm = torch.tensor(mol_ty_pmsk_np[start:end, vk - 1], dtype=torch.int8, device=device)
                        else:
                            ms = mol_pre_t[start:end]
                            mm = mol_pre_msk_t[start:end]
                        lg = model_sp(
                            pep_pre_t[start:end], pep_pre_msk_t[start:end],
                            ms, mm, conv_t[start:end], len_t[start:end],
                        )
                        v_probs[start:end] = torch.sigmoid(lg).cpu().numpy()
                    ckpt_probs += v_probs
            probs_list.append((ckpt_probs / float(len(views))).astype(np.float32))
            continue

        dims = ckpt["dims"]
        model = CrossavorModel(
            config=ckpt["config"],
            pep_dim=dims["pep_dim"],
            mol_dim=dims["mol_dim"],
            bio_dim=dims["bio_dim"],
            len_dim=dims.get("len_dim", 4),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        mean = np.asarray(ckpt["sc16_mean"], dtype=np.float32)
        scale = np.asarray(ckpt["sc16_scale"], dtype=np.float32)
        scale = np.where(scale == 0.0, 1.0, scale)
        b_in = b16_raw[:, : len(mean)]
        b16_scaled = np.clip((b_in - mean[None, :]) / scale[None, :], -8.0, 8.0).astype(np.float32)
        b16_t = torch.tensor(b16_scaled, dtype=torch.float32, device=device)

        use_10view_tta = (
            model.use_mol
            and model.tyche_mode != "canonical"
            and (model.uses_tokens or model.use_mol_lora)
            and (
                (model.use_mol_lora and mol_ty_pre_np is not None)
                or (not model.use_mol_lora and mol_ty_tok_np is not None)
            )
        )
        views = list(range(10)) if use_10view_tta else [0]
        ckpt_probs = np.zeros((n_test, 5), dtype=np.float64)

        with torch.no_grad():
            for vk in views:
                v_probs = np.zeros((n_test, 5), dtype=np.float32)
                for start in range(0, n_test, eval_batch_size):
                    end = min(n_test, start + eval_batch_size)
                    kw: Dict[str, Any] = {
                        "bio16_emb": b16_t[start:end],
                        "len_feat": len_t[start:end] if len_t is not None else None,
                    }
                    if model.use_pep:
                        if model.use_pep_lora:
                            assert pep_pre_t is not None and pep_pre_msk_t is not None
                            kw["pep_prefix"] = pep_pre_t[start:end]
                            kw["pep_mask"] = pep_pre_msk_t[start:end]
                        elif model.uses_tokens:
                            assert pep_tok_t is not None and pep_msk_t is not None
                            kw["pep_tokens"] = pep_tok_t[start:end]
                            kw["pep_mask"] = pep_msk_t[start:end]
                        else:
                            kw["pep_emb"] = pep_t[start:end]
                    if model.use_mol:
                        if model.use_mol_lora:
                            if vk > 0 and mol_ty_pre_np is not None and mol_ty_pmsk_np is not None:
                                kw["mol_prefix"] = torch.tensor(mol_ty_pre_np[start:end, vk - 1], dtype=torch.float16, device=device)
                                kw["mol_mask"] = torch.tensor(mol_ty_pmsk_np[start:end, vk - 1], dtype=torch.int8, device=device)
                            else:
                                assert mol_pre_t is not None and mol_pre_msk_t is not None
                                kw["mol_prefix"] = mol_pre_t[start:end]
                                kw["mol_mask"] = mol_pre_msk_t[start:end]
                        elif model.uses_tokens:
                            if vk > 0 and mol_ty_tok_np is not None and mol_ty_msk_np is not None:
                                kw["mol_tokens"] = torch.tensor(mol_ty_tok_np[start:end, vk - 1], dtype=torch.float16, device=device)
                                kw["mol_mask"] = torch.tensor(mol_ty_msk_np[start:end, vk - 1], dtype=torch.int8, device=device)
                            else:
                                assert mol_tok_t is not None and mol_msk_t is not None
                                kw["mol_tokens"] = mol_tok_t[start:end]
                                kw["mol_mask"] = mol_msk_t[start:end]
                        else:
                            kw["mol_emb"] = mol_t[start:end]
                            if model.tyche_mode != "canonical" and mol_tyche_t is not None:
                                kw["mol_tyche_emb"] = mol_tyche_t[start:end]
                    logits = model(**kw)
                    v_probs[start:end] = torch.sigmoid(logits).cpu().numpy()
                ckpt_probs += v_probs
        probs_list.append((ckpt_probs / float(len(views))).astype(np.float32))

    return np.mean(probs_list, axis=0).astype(np.float32)


def load_baselines(baselines_dir: Path, train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    y_train = train_df[TASTES].values.astype(int)
    y_test = test_df[TASTES].values.astype(int)
    train_ids = train_df["peptide_id"].values.astype(str)
    test_ids = test_df["peptide_id"].values.astype(str)

    baseline_specs = [
        ("pep_taste_predictor", "Pep-Taste-Predictor (Optuna ExtraTrees)", "final_*"),
        ("fart_finetuned", "FART architecture fine-tuned with a sigmoid head", "."),
        ("trivial_prevalence", "Prevalence Baseline", "final_*"),
    ]

    loaded: Dict[str, Dict[str, Any]] = {}
    for key, display_name, subdir_glob in baseline_specs:
        broot = baselines_dir / key
        if not broot.exists():
            continue
        run_dir = broot if subdir_glob == "." else (sorted(broot.glob(subdir_glob))[-1] if list(broot.glob(subdir_glob)) else None)
        if run_dir is None:
            continue
        oof_p, test_p = run_dir / "oof_predictions.csv", run_dir / "test_predictions.csv"
        if not (oof_p.exists() and test_p.exists()):
            continue

        oof_df = pd.read_csv(oof_p).set_index("peptide_id").loc[train_ids].reset_index()
        te_df = pd.read_csv(test_p).set_index("peptide_id").loc[test_ids].reset_index()
        oof_probs = oof_df[[f"prob_{t}" for t in TASTES]].values.astype(np.float32)
        test_probs = te_df[[f"prob_{t}" for t in TASTES]].values.astype(np.float32)

        cv_m = compute_eval_metrics(y_train, oof_probs)
        te_m = compute_eval_metrics(y_test, test_probs)

        loaded[key] = {
            "key": key,
            "display_name": display_name,
            "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
            "cv_metrics": cv_m,
            "test_metrics": te_m,
            "oof_probs": oof_probs,
            "test_probs": test_probs,
        }
    return loaded


def _fmt_p(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def write_comparison_report(
    report_path: Path,
    baselines: Dict[str, Dict[str, Any]],
    exp_records: List[Dict[str, Any]],
    n_bootstrap: int,
    n_train: int,
    n_test: int,
    n_clusters: int,
) -> None:
    main_rec = _select_main_record(exp_records)
    main_name = main_rec["experiment"] if main_rec is not None else "crossavor_main"
    n_other = sum(1 for r in exp_records if r["experiment"] != main_name)
    lines: List[str] = [
        "# Crossavor Model Performance Comparison",
        "",
        f"> **Evaluation Protocol:** Standard 5-Fold Homology-Grouped CV (N = {n_train}) and Held-Out Test Set (N = {n_test}, {n_clusters} independent homology clusters). The primary model (`{main_name}`) was selected strictly on 5-fold CV before test access; {n_other} additional Crossavor variants/ablations were scored identically with zero post-hoc model or threshold edits. Significance assessed via Bias-Corrected and Accelerated (BCa) paired cluster bootstrap (B = {n_bootstrap:,}, nominal two-sided p-values).",
        "",
        "## 1. Main Benchmark Leaderboard (Crossavor Fusion Variants vs. Baselines)",
        "",
        "<table>",
        "  <thead>",
        "    <tr>",
        '      <th rowspan="2">Model</th>',
        '      <th rowspan="2">Category</th>',
        f'      <th colspan="3">5-Fold CV Performance (N = {n_train})</th>',
        f'      <th colspan="3">Testing Performance (Held-Out Test, N = {n_test})</th>',
        "    </tr>",
        "    <tr>",
        "      <th>AUPRC</th><th>AUROC</th><th>MCC (0.50)</th>",
        "      <th>AUPRC</th><th>AUROC</th><th>MCC (0.50)</th>",
        "    </tr>",
        "  </thead>",
        "  <tbody>",
    ]

    fusion_recs = sorted(
        [r for r in exp_records if str(r["experiment"]).startswith("crossavor_")],
        key=lambda r: -float(r["cv_metrics"].get("composite_ap_mcc05", r["cv_metrics"]["macro_auprc"])),
    )
    for r in fusion_recs:
        cv, te = r["cv_metrics"], r["test_metrics"]
        is_main = r["experiment"] == main_name
        label = f"<b>{r['experiment']} (CV Best)</b>" if is_main else r["experiment"]
        b_o, b_c = ("<b>", "</b>") if is_main else ("", "")
        lines.append(
            f"    <tr><td>{label}</td><td>Multimodal Proposed</td>"
            f"<td>{b_o}{cv['macro_auprc']:.4f}{b_c}</td><td>{b_o}{cv['macro_auroc']:.4f}{b_c}</td>"
            f"<td>{b_o}{cv['macro_mcc_thr05']:.4f}{b_c}</td>"
            f"<td>{b_o}{te['macro_auprc']:.4f}{b_c}</td><td>{b_o}{te['macro_auroc']:.4f}{b_c}</td>"
            f"<td>{b_o}{te['macro_mcc_05']:.4f}{b_c}</td></tr>"
        )

    baseline_display_order = [
        "pep_taste_predictor",
        "fart_finetuned",
        "trivial_prevalence",
    ]
    for bkey in baseline_display_order:
        if bkey not in baselines:
            continue
        b = baselines[bkey]
        cv, te = b["cv_metrics"], b["test_metrics"]
        lines.append(
            f"    <tr><td>{b['display_name']}</td><td>Baseline</td>"
            f"<td>{cv['macro_auprc']:.4f}</td><td>{cv['macro_auroc']:.4f}</td>"
            f"<td>{cv['macro_mcc_05']:.4f}</td>"
            f"<td>{te['macro_auprc']:.4f}</td><td>{te['macro_auroc']:.4f}</td>"
            f"<td>{te['macro_mcc_05']:.4f}</td></tr>"
        )

    lines.extend(["  </tbody>", "</table>", ""])

    if main_rec is not None:
        lines.extend([
            "## 2. Per-Taste Held-Out Test Performance (AUPRC)",
            "",
            "| Model | Bitter | Umami | Sweet | Sour | Salty | Macro-AUPRC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in fusion_recs:
            pt_r = r["test_metrics"]["per_taste"]
            b_o, b_c = ("**", "**") if r["experiment"] == main_name else ("", "")
            lines.append(
                f"| {b_o}{r['experiment']}{b_c} | {b_o}{pt_r['bitter']['auprc']:.4f}{b_c} | {b_o}{pt_r['umami']['auprc']:.4f}{b_c} | "
                f"{b_o}{pt_r['sweet']['auprc']:.4f}{b_c} | {b_o}{pt_r['sour']['auprc']:.4f}{b_c} | {b_o}{pt_r['salty']['auprc']:.4f}{b_c} | "
                f"{b_o}{r['test_metrics']['macro_auprc']:.4f}{b_c} |"
            )
        for bkey in baseline_display_order:
            if bkey not in baselines:
                continue
            b = baselines[bkey]
            pt = b["test_metrics"]["per_taste"]
            lines.append(
                f"| {b['display_name']} | {pt['bitter']['auprc']:.4f} | {pt['umami']['auprc']:.4f} | "
                f"{pt['sweet']['auprc']:.4f} | {pt['sour']['auprc']:.4f} | {pt['salty']['auprc']:.4f} | "
                f"{b['test_metrics']['macro_auprc']:.4f} |"
            )

        lines.extend([
            "",
            f"## 3. BCa Paired Cluster Bootstrap Statistical Tests - CV Champion (`{main_name}`) vs. Baselines (B = {n_bootstrap:,}, {n_clusters} Clusters)",
            "",
            "| Comparison | Δ Test AUPRC [95% BCa CI] | p-value | Δ Test AUROC [95% BCa CI] | p-value | Δ Test MCC [95% BCa CI] | p-value |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for bkey in baseline_display_order:
            if bkey not in baselines:
                continue
            comp = main_rec.get("paired_bootstrap", {}).get(f"vs_{bkey}")
            if comp is None:
                continue
            label = f"`{main_name}` vs. {baselines[bkey]['display_name']}"
            ap, auc, m05 = comp["auprc"], comp["auroc"], comp["mcc_05"]
            lines.append(
                f"| {label} | {ap['delta_obs']:+.4f} [{ap['ci95'][0]:+.4f}, {ap['ci95'][1]:+.4f}] | {_fmt_p(ap['p_two_sided'])} | "
                f"{auc['delta_obs']:+.4f} [{auc['ci95'][0]:+.4f}, {auc['ci95'][1]:+.4f}] | {_fmt_p(auc['p_two_sided'])} | "
                f"{m05['delta_obs']:+.4f} [{m05['ci95'][0]:+.4f}, {m05['ci95'][1]:+.4f}] | {_fmt_p(m05['p_two_sided'])} |"
            )

        lines.extend([
            "",
            f"## 4. Every Fusion Mechanism vs. Pep-Taste-Predictor & FART (BCa Cluster Bootstrap, B = {n_bootstrap:,})",
            "",
            "| Fusion Arm | Baseline | Δ Test AUPRC [95% BCa CI] | p-value | Δ Test AUROC [95% BCa CI] | p-value | Δ Test MCC [95% BCa CI] | p-value |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in fusion_recs:
            for bkey, bshort in (("pep_taste_predictor", "Pep-Taste-Predictor"), ("fart_finetuned", "FART (Fine-Tuned)")):
                comp = r.get("paired_bootstrap", {}).get(f"vs_{bkey}")
                if comp is None:
                    continue
                ap, auc, m05 = comp["auprc"], comp["auroc"], comp["mcc_05"]
                lines.append(
                    f"| `{r['experiment']}` | {bshort} | "
                    f"{ap['delta_obs']:+.4f} [{ap['ci95'][0]:+.4f}, {ap['ci95'][1]:+.4f}] | {_fmt_p(ap['p_two_sided'])} | "
                    f"{auc['delta_obs']:+.4f} [{auc['ci95'][0]:+.4f}, {auc['ci95'][1]:+.4f}] | {_fmt_p(auc['p_two_sided'])} | "
                    f"{m05['delta_obs']:+.4f} [{m05['ci95'][0]:+.4f}, {m05['ci95'][1]:+.4f}] | {_fmt_p(m05['p_two_sided'])} |"
                )
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_ablation_report(report_path: Path, exp_records: List[Dict[str, Any]], n_bootstrap: int) -> None:
    cat_titles = {
        "0_Main": "Main Reference Model",
        "0_Fusion_Main": "Main Crossavor Fusion Variants (Peptide <-> Molecule)",
        "1_Modality": "Category 1: Modality & Branch Ablations",
        "2_Regularization": "Category 2: Head Orthogonality Regularization",
        "3_Backbones": "Category 3: Pretrained Backbone Swaps",
    }

    trial_counts = sorted({int(r.get("n_trials", 0)) for r in exp_records if r.get("n_trials", 0) > 0})
    trial_label = f"{trial_counts[0]}-trial" if len(trial_counts) == 1 else (
        f"{'/'.join(map(str, trial_counts))}-trial" if trial_counts else "unified"
    )
    main_rec = _select_main_record(exp_records)
    main_name = main_rec["experiment"] if main_rec is not None else "crossavor_main"

    lines: List[str] = [
        "# Crossavor Fusion Variants & Diagnostics Report",
        "",
        f"> Every experiment uses the **exact same unified {trial_label} Optuna grid** (all widths, dropouts, Tyche view pooling, and top-2-layer LoRA Optuna-tuned). Paired observed deltas (Δ = Variant − `{main_name}`) are tested via Bias-Corrected and Accelerated (BCa) paired cluster bootstrap (B = {n_bootstrap:,}, nominal two-sided p-values).",
        "",
    ]

    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for rec in exp_records:
        by_cat.setdefault(rec["category"], []).append(rec)

    for cat in sorted(by_cat.keys()):
        lines.extend([
            f"## {cat_titles.get(cat, cat)}",
            "",
            "| Experiment | Fusion | Tyche | LoRA | Trunk / Head | Trainable Params | 5F-CV AUPRC | Test AUPRC | Test AUROC | Test MCC | Δ Test AUPRC vs. Best CV (p) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in sorted(by_cat[cat], key=lambda x: -x["test_metrics"]["macro_auprc"]):
            cv, te = r["cv_metrics"], r["test_metrics"]
            vs_main = r.get("paired_bootstrap", {}).get("vs_crossavor_main")
            d_str = f"{vs_main['auprc']['delta_obs']:+.4f} (p={_fmt_p(vs_main['auprc']['p_two_sided'])})" if vs_main is not None else "Reference"
            dims_s = f"{r.get('trunk_dim', '?')} -> {r.get('head_hidden_dim', '?')}"
            lora_s = f"{r.get('lora_mode', 'none')}(r={r.get('lora_rank', 0)})"
            lines.append(
                f"| `{r['experiment']}` | `{r.get('fusion_mode', 'concat')}` | `{r.get('tyche_mode', 'canonical')}` | `{lora_s}` | `{dims_s}` | {r['n_params']:,} | {cv['macro_auprc']:.4f} | "
                f"{te['macro_auprc']:.4f} | {te['macro_auroc']:.4f} | {te['macro_mcc_05']:.4f} | {d_str} |"
            )
        lines.append("")

    if main_rec is not None:
        lines.extend([
            f"## Architecture & Diagnostics (`{main_name}`)",
            "",
            f"- Selected CV Champion: **`fusion_mode={main_rec.get('fusion_mode')}`**, **`tyche_mode={main_rec.get('tyche_mode')}`**, "
            f"**`lora_mode={main_rec.get('lora_mode')}(r={main_rec.get('lora_rank')})`**, **`trunk_dim={main_rec.get('trunk_dim')}`**, "
            f"**`head_hidden_dim={main_rec.get('head_hidden_dim')}`**, **`trainable_params={main_rec.get('n_params', 0):,}`**",
            "",
        ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def _select_main_record(exp_records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for r in exp_records:
        if r["experiment"] == "crossavor_main":
            return r
    fusion_recs = [r for r in exp_records if str(r["experiment"]).startswith("crossavor_")]
    pool = fusion_recs if fusion_recs else exp_records
    return (
        max(pool, key=lambda r: float(r["cv_metrics"].get("composite_ap_mcc05", r["cv_metrics"]["macro_auprc"])))
        if pool else None
    )


def _discover_experiment_dirs(results_root: Path) -> List[Path]:
    exp_dirs: List[Path] = sorted([p.parent for p in results_root.glob("crossavor_*/results.json")])
    abl_dir = results_root / "ablations"
    if abl_dir.exists():
        exp_dirs.extend(sorted([p.parent for p in abl_dir.glob("crossavor_*/results.json")]))
    return exp_dirs


def main():
    parser = argparse.ArgumentParser(description="Crossavor: Held-Out Test Evaluator & Report Compiler")
    parser.add_argument("--results_root", type=str, default="results",
                        help="Root directory containing crossavor_main/ and ablations/*/ (default: results)")
    parser.add_argument("--report_dir", type=str, default="report", help="Output directory for Markdown reports")
    parser.add_argument("--n_bootstrap", type=int, default=10000, help="Paired cluster bootstrap resamples (default: 10000)")
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, or cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_figures", action="store_true", help="Skip cnsplots figure generation")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))

    results_root = _resolve_rel_path(args.results_root)
    report_dir = _resolve_rel_path(args.report_dir)
    features_dir = PROJECT_ROOT / "features"
    baselines_dir = PROJECT_ROOT / "results/baselines"

    print("Step 0: Verifying Crossavor dataset integrity (train + test)...", flush=True)
    verify_dataset_integrity(PROJECT_ROOT, require_test=True)

    train_df = pd.read_csv(PROJECT_ROOT / "datasets/train.csv")
    test_df = pd.read_csv(PROJECT_ROOT / "datasets/test.csv")
    y_test = test_df[TASTES].values.astype(int)
    cluster_ids = test_df["cluster_id"].values
    n_clusters = int(len(np.unique(cluster_ids)))

    print(f"Step 1: Loading baselines from {baselines_dir.relative_to(PROJECT_ROOT)}...", flush=True)
    baselines = load_baselines(baselines_dir, train_df, test_df)
    print(f"  Loaded {len(baselines)} baselines: {list(baselines.keys())}", flush=True)

    boot_indices = build_cluster_bootstrap_indices(cluster_ids, n_bootstrap=args.n_bootstrap, seed=args.seed)
    jack_indices = build_cluster_jackknife_indices(cluster_ids)
    base_boot: Dict[str, Dict[str, np.ndarray]] = {}
    base_jack: Dict[str, Dict[str, np.ndarray]] = {}
    for bkey in baselines:
        base_boot[bkey] = evaluate_bootstrap_series(y_test, baselines[bkey]["test_probs"], boot_indices)
        base_jack[bkey] = evaluate_bootstrap_series(y_test, baselines[bkey]["test_probs"], jack_indices)

    exp_dirs = _discover_experiment_dirs(results_root)
    if not exp_dirs:
        raise FileNotFoundError(f"No completed experiments found under {results_root}/crossavor_main or {results_root}/ablations/*")
    print(f"Step 2: Evaluating {len(exp_dirs)} completed experiments from {results_root}...", flush=True)

    feat_cache: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
    exp_records: List[Dict[str, Any]] = []
    exp_boot: Dict[str, Dict[str, np.ndarray]] = {}
    exp_jack: Dict[str, Dict[str, np.ndarray]] = {}
    exp_dir_map: Dict[str, Path] = {}

    for ed in exp_dirs:
        with open(ed / "results.json") as f:
            res = json.load(f)
        exp_name = res["experiment"]
        ckpt_paths = sorted((ed / "checkpoints").glob("*.pt"))
        precomp_probs_path = ed / "test_probs.npy"
        if not ckpt_paths and not precomp_probs_path.exists():
            print(f"  [WARN] Skipping {exp_name}: no checkpoints or test_probs.npy found.", flush=True)
            continue

        if precomp_probs_path.exists():
            test_probs = np.load(precomp_probs_path).astype(np.float64)
        else:
            fsrc = res.get("feature_sources", {"pep_source": "esm2", "mol_source": "chemberta", "pep_npz": None, "mol_npz": None})
            fkey = json.dumps(fsrc, sort_keys=True)
            if fkey not in feat_cache:
                feat_cache[fkey] = load_test_features(features_dir, fsrc)
            test_feats = feat_cache[fkey]
            test_probs = predict_from_checkpoints(
                ckpt_paths,
                test_feats,
                device=device,
                test_sequences=test_df["sequence"].astype(str).tolist(),
            )
            np.save(precomp_probs_path, test_probs)

        test_m = compute_eval_metrics(y_test, test_probs)
        boot_s = evaluate_bootstrap_series(y_test, test_probs, boot_indices)
        jack_s = evaluate_bootstrap_series(y_test, test_probs, jack_indices)
        exp_boot[exp_name] = boot_s
        exp_jack[exp_name] = jack_s
        exp_dir_map[exp_name] = ed

        obs_key_map = {"auprc": "macro_auprc", "auroc": "macro_auroc", "mcc_05": "macro_mcc_05"}
        ci95 = {
            k: _bca_ci_and_p(boot_s[k][np.isfinite(boot_s[k])], float(test_m[obs_key_map[k]]), jack_s[k])[0]
            for k in ("auprc", "auroc", "mcc_05")
        }

        best_hp = res.get("best_hyperparameters", {})
        trunk_dim = int(best_hp.get("trunk_dim", 0))
        head_hidden_dim = int(best_hp.get("head_hidden_dim", 0))

        rec = {
            "experiment": exp_name,
            "category": res.get("category", ""),
            "description": res.get("description", ""),
            "fusion_mode": str(best_hp.get("fusion_mode", "concat")),
            "tyche_mode": str(best_hp.get("tyche_mode", "canonical")),
            "lora_mode": str(best_hp.get("lora_mode", "none")),
            "lora_rank": int(best_hp.get("lora_rank", 0)),
            "trunk_dim": trunk_dim,
            "head_hidden_dim": head_hidden_dim,
            "n_params": int(res.get("n_params", 0)),
            "n_trials": int(res.get("n_trials", res.get("n_trials_completed", 0))),
            "n_checkpoints": len(ckpt_paths),
            "cv_metrics": res["cv_5fold"],
            "test_metrics": test_m,
            "test_ci95": ci95,
            "decision_threshold": 0.50,
            "paired_bootstrap": {},
        }
        exp_records.append(rec)
        print(
            f"  [{exp_name:24s}] fusion={rec['fusion_mode']:10s} tyche={rec['tyche_mode']:9s} "
            f"lora={rec['lora_mode']}(r={rec['lora_rank']}) dims={trunk_dim:3d}->{head_hidden_dim:3d} | "
            f"5F-CV AUPRC={res['cv_5fold']['macro_auprc']:.4f} | "
            f"Test AUPRC={test_m['macro_auprc']:.4f} | AUROC={test_m['macro_auroc']:.4f} | "
            f"MCC={test_m['macro_mcc_05']:.4f}",
            flush=True,
        )

    main_rec = _select_main_record(exp_records)
    main_key = main_rec["experiment"] if main_rec is not None else "crossavor_main"
    main_boot = exp_boot.get(main_key)
    main_jack = exp_jack.get(main_key)
    for rec in exp_records:
        ename = rec["experiment"]
        bs, js = exp_boot[ename], exp_jack[ename]
        for bkey in base_boot:
            rec["paired_bootstrap"][f"vs_{bkey}"] = summarize_paired_delta(
                bs, base_boot[bkey], rec["test_metrics"], baselines[bkey]["test_metrics"], js, base_jack[bkey]
            )
        if main_boot is not None and main_jack is not None and main_rec is not None and ename != main_key:
            rec["paired_bootstrap"]["vs_crossavor_main"] = summarize_paired_delta(
                bs, main_boot, rec["test_metrics"], main_rec["test_metrics"], js, main_jack
            )
        with open(exp_dir_map[ename] / "compiled_test_results.json", "w") as f:
            json.dump(rec, f, indent=2)

    rows = []
    for r in exp_records:
        cv, te = r["cv_metrics"], r["test_metrics"]
        pb_pep = r["paired_bootstrap"].get("vs_pep_taste_predictor", {})
        pb_fart = r["paired_bootstrap"].get("vs_fart_finetuned", {})
        pb_main = r["paired_bootstrap"].get("vs_crossavor_main", {})
        rows.append({
            "experiment": r["experiment"],
            "category": r["category"],
            "fusion_mode": r.get("fusion_mode", "concat"),
            "tyche_mode": r.get("tyche_mode", "canonical"),
            "lora_mode": r.get("lora_mode", "none"),
            "lora_rank": r.get("lora_rank", 0),
            "trunk_dim": r["trunk_dim"],
            "head_hidden_dim": r["head_hidden_dim"],
            "n_params": r["n_params"],
            "n_trials": r["n_trials"],
            "cv_composite_ap_mcc05": cv.get("composite_ap_mcc05"),
            "cv_macro_auprc": cv["macro_auprc"],
            "cv_macro_auroc": cv["macro_auroc"],
            "cv_macro_mcc_05": cv["macro_mcc_thr05"],
            "test_macro_auprc": te["macro_auprc"],
            "test_macro_auroc": te["macro_auroc"],
            "test_macro_mcc_05": te["macro_mcc_05"],
            "test_bitter_auprc": te["per_taste"]["bitter"]["auprc"],
            "test_umami_auprc": te["per_taste"]["umami"]["auprc"],
            "test_sweet_auprc": te["per_taste"]["sweet"]["auprc"],
            "test_sour_auprc": te["per_taste"]["sour"]["auprc"],
            "test_salty_auprc": te["per_taste"]["salty"]["auprc"],
            "test_bitter_mcc_05": te["per_taste"]["bitter"]["mcc_05"],
            "test_umami_mcc_05": te["per_taste"]["umami"]["mcc_05"],
            "test_sweet_mcc_05": te["per_taste"]["sweet"]["mcc_05"],
            "test_sour_mcc_05": te["per_taste"]["sour"]["mcc_05"],
            "test_salty_mcc_05": te["per_taste"]["salty"]["mcc_05"],
            "delta_auprc_vs_pep": pb_pep.get("auprc", {}).get("delta_obs"),
            "p_auprc_vs_pep": pb_pep.get("auprc", {}).get("p_two_sided"),
            "delta_mcc05_vs_pep": pb_pep.get("mcc_05", {}).get("delta_obs"),
            "p_mcc05_vs_pep": pb_pep.get("mcc_05", {}).get("p_two_sided"),
            "delta_auprc_vs_fart": pb_fart.get("auprc", {}).get("delta_obs"),
            "p_auprc_vs_fart": pb_fart.get("auprc", {}).get("p_two_sided"),
            "delta_mcc05_vs_fart": pb_fart.get("mcc_05", {}).get("delta_obs"),
            "p_mcc05_vs_fart": pb_fart.get("mcc_05", {}).get("p_two_sided"),
            "delta_auprc_vs_main": pb_main.get("auprc", {}).get("delta_obs"),
            "p_auprc_vs_main": pb_main.get("auprc", {}).get("p_two_sided"),
        })
    df_out = pd.DataFrame(rows).sort_values(["category", "test_macro_auprc"], ascending=[True, False])
    df_out.to_csv(results_root / "full_benchmark.csv", index=False)
    with open(results_root / "full_benchmark.json", "w") as f:
        json.dump(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "n_bootstrap": args.n_bootstrap,
                "n_train": len(train_df),
                "n_test": len(test_df),
                "n_test_clusters": n_clusters,
                "baselines": {k: {kk: vv for kk, vv in v.items() if kk not in ("oof_probs", "test_probs")} for k, v in baselines.items()},
                "experiments": exp_records,
            },
            f,
            indent=2,
        )

    write_comparison_report(
        report_dir / "model_performance_comparison.md",
        baselines=baselines,
        exp_records=exp_records,
        n_bootstrap=args.n_bootstrap,
        n_train=len(train_df),
        n_test=len(test_df),
        n_clusters=n_clusters,
    )
    write_ablation_report(
        report_dir / "fusion_variants_report.md",
        exp_records=exp_records,
        n_bootstrap=args.n_bootstrap,
    )

    if not args.skip_figures:
        y_train = train_df[TASTES].values.astype(int)
        fig_paths = generate_performance_figures(
            results_root=results_root,
            report_dir=report_dir,
            exp_records=exp_records,
            baselines=baselines,
            y_train=y_train,
            y_test=y_test,
        )
        print(f"  Generated {len(fig_paths)} publication figure files (PNG only) in {report_dir / 'figures'}.", flush=True)

    print(f"\n[DONE] Compiled {len(exp_records)} experiments & {len(baselines)} baselines in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
