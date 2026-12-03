"""
src/training/engine.py
Crossavor Feature Cache Loader, 5-Fold CV Trainer, and Optuna Runner

Loads training-split cached features (Rich104, LengthGate4, ESM-2/ChemBERTa
tokens and LoRA prefixes) with fold-internal standardization and evaluates
the 5-fold CV composite objective (`0.80 * macro_auprc + 0.20 * macro_mcc_thr05`).
"""

import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.models.crossavor import (
    BIO16_COLS,
    CalibratedMultiTasteLoss,
    CrossavorModel,
    RICH104_COLS,
)
from src.training.experiments import sample_crossavor_hparams
from src.training.metrics import compute_5fold_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_rel_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if (p.is_absolute() or p.exists()) else (PROJECT_ROOT / p)


def _extract_array(npz_obj, preferred_keys: List[str], dtype=np.float32) -> np.ndarray:
    for k in preferred_keys:
        if k in npz_obj:
            return npz_obj[k].astype(dtype, copy=False)
    raise KeyError(f"None of {preferred_keys} found in npz keys={list(npz_obj.keys())}")


def load_crossavor_features(
    features_dir: Path,
    load_test: bool = False,
    need_tokens: bool = True,
    need_tyche: bool = True,
    need_tyche_tokens: bool = False,
    need_lora_prefixes: bool = True,
    need_tyche_prefixes: bool = True,
    pep_npz: Optional[str] = None,
    mol_npz: Optional[str] = None,
) -> Tuple[Dict[str, Optional[np.ndarray]], Dict[str, int]]:
    pep_path = _resolve_rel_path(pep_npz) if pep_npz else (features_dir / "esm2_t12_35m_unpooled_tokens.npz")
    mol_path = _resolve_rel_path(mol_npz) if mol_npz else (features_dir / "chemberta_mtr_unpooled_tokens.npz")

    esm = np.load(pep_path)
    chem = np.load(mol_path)
    pep_desc = np.load(features_dir / "pep_taste_predictor_features_432d.npz", allow_pickle=True)
    feat_names = list(pep_desc["feature_names"])
    bio16_idx = [feat_names.index(col) for col in BIO16_COLS]
    bio16_tr = pep_desc["X_train"][:, bio16_idx].astype(np.float32)

    rich_path = features_dir / "rich_chem_88d.npz"
    assert rich_path.exists(), f"Missing {rich_path}. Run script/03c_extract_rich_chem88.py first!"
    rc = np.load(rich_path, allow_pickle=True)
    rich88_tr = rc["X_train"].astype(np.float32)
    rich104_tr = np.hstack([bio16_tr, rich88_tr]).astype(np.float32)
    len_tr = rc["len_train"].astype(np.float32)

    pep_tr = _extract_array(esm, ["train_pooled", "X_train", "train"], np.float32)
    mol_tr = _extract_array(chem, ["train_pooled", "X_train", "train"], np.float32)

    feat: Dict[str, Optional[np.ndarray]] = {
        "pep_train": pep_tr,
        "mol_train": mol_tr,
        "bio16_train": rich104_tr,
        "len_train": len_tr,
    }

    if need_tokens:
        feat["pep_tokens_train"] = esm["train_tokens"].astype(np.float32, copy=False)
        feat["pep_mask_train"] = esm["train_mask"].astype(np.int8, copy=False)
        feat["mol_tokens_train"] = chem["train_tokens"].astype(np.float16, copy=False)
        feat["mol_mask_train"] = chem["train_mask"].astype(np.int8, copy=False)

    if load_test:
        feat["pep_test"] = _extract_array(esm, ["test_pooled", "X_test", "test"], np.float32)
        feat["mol_test"] = _extract_array(chem, ["test_pooled", "X_test", "test"], np.float32)
        bio16_te = pep_desc["X_test"][:, bio16_idx].astype(np.float32)
        rich88_te = rc["X_test"].astype(np.float32)
        feat["bio16_test"] = np.hstack([bio16_te, rich88_te]).astype(np.float32)
        feat["len_test"] = rc["len_test"].astype(np.float32)
        if need_tokens:
            feat["pep_tokens_test"] = esm["test_tokens"].astype(np.float32, copy=False)
            feat["pep_mask_test"] = esm["test_mask"].astype(np.int8, copy=False)
            feat["mol_tokens_test"] = chem["test_tokens"].astype(np.float16, copy=False)
            feat["mol_mask_test"] = chem["test_mask"].astype(np.int8, copy=False)

    if need_tyche:
        ty_path = features_dir / "chemberta_tyche_k9_unpooled_tokens.npz"
        if ty_path.exists():
            ty = np.load(ty_path)
            feat["mol_tyche_train"] = ty["train_pooled"].astype(np.float32, copy=False)
            if need_tyche_tokens:
                feat["mol_tyche_tokens_train"] = ty["train_tokens"].astype(np.float16, copy=False)
                feat["mol_tyche_mask_train"] = ty["train_mask"].astype(np.int8, copy=False)
            if load_test:
                feat["mol_tyche_test"] = ty["test_pooled"].astype(np.float32, copy=False)
                if need_tyche_tokens:
                    feat["mol_tyche_tokens_test"] = ty["test_tokens"].astype(np.float16, copy=False)
                    feat["mol_tyche_mask_test"] = ty["test_mask"].astype(np.int8, copy=False)

    if need_lora_prefixes:
        ep_path = features_dir / "esm2_t12_35m_lora_prefix_l10.npz"
        cp_path = features_dir / "chemberta_mtr_lora_prefix_l1.npz"
        if ep_path.exists():
            ep = np.load(ep_path)
            feat["pep_prefix_train"] = ep["train_prefix"].astype(np.float32, copy=False)
            feat["pep_prefix_mask_train"] = ep["train_mask"].astype(np.int8, copy=False)
            if load_test:
                feat["pep_prefix_test"] = ep["test_prefix"].astype(np.float32, copy=False)
                feat["pep_prefix_mask_test"] = ep["test_mask"].astype(np.int8, copy=False)
        if cp_path.exists():
            cp = np.load(cp_path)
            feat["mol_prefix_train"] = cp["train_prefix"].astype(np.float16, copy=False)
            feat["mol_prefix_mask_train"] = cp["train_mask"].astype(np.int8, copy=False)
            if load_test:
                feat["mol_prefix_test"] = cp["test_prefix"].astype(np.float16, copy=False)
                feat["mol_prefix_mask_test"] = cp["test_mask"].astype(np.int8, copy=False)
        if need_tyche and need_tyche_prefixes:
            tp_path = features_dir / "chemberta_tyche_k9_lora_prefix_l1.npz"
            if tp_path.exists():
                tp = np.load(tp_path)
                feat["mol_tyche_prefix_train"] = tp["train_prefix"].astype(np.float16, copy=False)
                feat["mol_tyche_prefix_mask_train"] = tp["train_mask"].astype(np.int8, copy=False)
                if load_test:
                    feat["mol_tyche_prefix_test"] = tp["test_prefix"].astype(np.float16, copy=False)
                    feat["mol_tyche_prefix_mask_test"] = tp["test_mask"].astype(np.int8, copy=False)

    dims = {
        "pep_dim": int(pep_tr.shape[1]),
        "mol_dim": int(mol_tr.shape[1]),
        "bio_dim": int(rich104_tr.shape[1]),
        "len_dim": int(len_tr.shape[1]),
    }
    return feat, dims


def prepare_fold_tensors(
    features: Dict[str, Optional[np.ndarray]],
    y_train: np.ndarray,
    folds: np.ndarray,
    device: torch.device,
) -> List[Dict[str, Any]]:
    shared: Dict[str, Optional[torch.Tensor]] = {
        "pep": torch.tensor(features["pep_train"], dtype=torch.float32, device=device),
        "mol": torch.tensor(features["mol_train"], dtype=torch.float32, device=device),
        "len_feat": torch.tensor(features["len_train"], dtype=torch.float32, device=device),
        "y": torch.tensor(y_train, dtype=torch.float32, device=device),
        "mol_tyche": (
            torch.tensor(features["mol_tyche_train"], dtype=torch.float32, device=device)
            if features.get("mol_tyche_train") is not None else None
        ),
        "pep_tokens": (
            torch.tensor(features["pep_tokens_train"], dtype=torch.float32, device=device)
            if features.get("pep_tokens_train") is not None else None
        ),
        "pep_mask": (
            torch.tensor(features["pep_mask_train"], dtype=torch.int8, device=device)
            if features.get("pep_mask_train") is not None else None
        ),
        "mol_tokens": (
            torch.tensor(features["mol_tokens_train"], dtype=torch.float16, device=device)
            if features.get("mol_tokens_train") is not None else None
        ),
        "mol_mask": (
            torch.tensor(features["mol_mask_train"], dtype=torch.int8, device=device)
            if features.get("mol_mask_train") is not None else None
        ),
        "pep_prefix": (
            torch.tensor(features["pep_prefix_train"], dtype=torch.float32, device=device)
            if features.get("pep_prefix_train") is not None else None
        ),
        "pep_prefix_mask": (
            torch.tensor(features["pep_prefix_mask_train"], dtype=torch.int8, device=device)
            if features.get("pep_prefix_mask_train") is not None else None
        ),
        "mol_prefix": (
            torch.tensor(features["mol_prefix_train"], dtype=torch.float16, device=device)
            if features.get("mol_prefix_train") is not None else None
        ),
        "mol_prefix_mask": (
            torch.tensor(features["mol_prefix_mask_train"], dtype=torch.int8, device=device)
            if features.get("mol_prefix_mask_train") is not None else None
        ),
        "mol_tyche_tokens_cpu": (
            torch.from_numpy(features["mol_tyche_tokens_train"])
            if features.get("mol_tyche_tokens_train") is not None else None
        ),
        "mol_tyche_mask_cpu": (
            torch.from_numpy(features["mol_tyche_mask_train"])
            if features.get("mol_tyche_mask_train") is not None else None
        ),
        "mol_tyche_prefix_cpu": (
            torch.from_numpy(features["mol_tyche_prefix_train"])
            if features.get("mol_tyche_prefix_train") is not None else None
        ),
        "mol_tyche_prefix_mask_cpu": (
            torch.from_numpy(features["mol_tyche_prefix_mask_train"])
            if features.get("mol_tyche_prefix_mask_train") is not None else None
        ),
    }

    fold_cache = []
    for f in range(5):
        val_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]

        sc = StandardScaler()
        b_tr = np.clip(sc.fit_transform(features["bio16_train"][tr_idx]), -8.0, 8.0).astype(np.float32)  # type: ignore[index]
        b_val = np.clip(sc.transform(features["bio16_train"][val_idx]), -8.0, 8.0).astype(np.float32)    # type: ignore[index]

        fold_cache.append({
            "fold": f,
            "tr_idx": tr_idx,
            "val_idx": val_idx,
            "tr_idx_t": torch.tensor(tr_idx, dtype=torch.long, device=device),
            "val_idx_t": torch.tensor(val_idx, dtype=torch.long, device=device),
            "bio16_tr": torch.tensor(b_tr, dtype=torch.float32, device=device),
            "bio16_val": torch.tensor(b_val, dtype=torch.float32, device=device),
            "y_tr": torch.tensor(y_train[tr_idx], dtype=torch.float32, device=device),
            "shared": shared,
            "sc16_mean": sc.mean_.astype(np.float32),
            "sc16_scale": sc.scale_.astype(np.float32),
        })
    return fold_cache


def build_optimizer(model: CrossavorModel, hp: Dict[str, Any], device: torch.device) -> torch.optim.Optimizer:
    lr = float(hp["lr"])
    wd = float(hp["weight_decay"])
    lora_lr = lr * float(hp.get("lora_lr_mult", 1.0))

    head_params = model.non_lora_trainable_parameters()
    lora_params = model.lora_parameters()
    param_groups = [{"params": head_params, "lr": lr, "weight_decay": wd}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lora_lr, "weight_decay": wd})

    use_fused = device.type == "cuda"
    return torch.optim.AdamW(param_groups, fused=use_fused)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    base_lr: float,
    warmup_frac: float = 0.10,
    eta_min: float = 1e-6,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, int(total_steps))
    min_lr_ratio = min(1.0, float(eta_min) / max(float(base_lr), 1e-12))
    if warmup_frac > 0.0 and total_steps > 1:
        warmup_steps = min(max(1, int(round(float(warmup_frac) * total_steps))), total_steps - 1)
    else:
        warmup_steps = 0

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _sample_stochastic_mol_seq(
    global_idx_cpu: np.ndarray,
    canon_seq: torch.Tensor,
    canon_mask: torch.Tensor,
    tyche_seq_cpu: Optional[torch.Tensor],
    tyche_mask_cpu: Optional[torch.Tensor],
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if tyche_seq_cpu is None or tyche_mask_cpu is None:
        idx_t = torch.tensor(global_idx_cpu, dtype=torch.long, device=device)
        return canon_seq[idx_t], canon_mask[idx_t]

    B = len(global_idx_cpu)
    views = rng.integers(0, 10, size=B)
    L_out = int(tyche_seq_cpu.size(2))
    D = int(tyche_seq_cpu.size(3))
    out_seq = torch.zeros((B, L_out, D), dtype=torch.float16, device=device)
    out_mask = torch.zeros((B, L_out), dtype=torch.int8, device=device)

    canon_pos = np.where(views == 0)[0]
    tyche_pos = np.where(views > 0)[0]
    if len(canon_pos) > 0:
        c_global = torch.tensor(global_idx_cpu[canon_pos], dtype=torch.long, device=device)
        c_pos_t = torch.tensor(canon_pos, dtype=torch.long, device=device)
        L_c = int(canon_seq.size(1))
        out_seq[c_pos_t, :L_c, :] = canon_seq[c_global].to(torch.float16)
        out_mask[c_pos_t, :L_c] = canon_mask[c_global]
    if len(tyche_pos) > 0:
        t_global = torch.tensor(global_idx_cpu[tyche_pos], dtype=torch.long)
        t_view = torch.tensor(views[tyche_pos] - 1, dtype=torch.long)
        t_pos_t = torch.tensor(tyche_pos, dtype=torch.long, device=device)
        out_seq[t_pos_t] = tyche_seq_cpu[t_global, t_view].to(device, non_blocking=True)
        out_mask[t_pos_t] = tyche_mask_cpu[t_global, t_view].to(device, non_blocking=True)

    return out_seq, out_mask


def _forward_batch(
    model: CrossavorModel,
    shared: Dict[str, Optional[torch.Tensor]],
    global_idx_np: np.ndarray,
    bio16_batch: torch.Tensor,
    device: torch.device,
    use_stochastic_tyche: bool = False,
    view_k: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    idx_t = torch.tensor(global_idx_np, dtype=torch.long, device=device)
    kwargs: Dict[str, Any] = {
        "bio16_emb": bio16_batch,
        "len_feat": shared["len_feat"][idx_t] if shared.get("len_feat") is not None else None,
    }

    if model.use_pep:
        if model.use_pep_lora:
            assert shared["pep_prefix"] is not None and shared["pep_prefix_mask"] is not None
            kwargs["pep_prefix"] = shared["pep_prefix"][idx_t]
            kwargs["pep_mask"] = shared["pep_prefix_mask"][idx_t]
        elif model.uses_tokens:
            assert shared["pep_tokens"] is not None and shared["pep_mask"] is not None
            kwargs["pep_tokens"] = shared["pep_tokens"][idx_t]
            kwargs["pep_mask"] = shared["pep_mask"][idx_t]
        else:
            assert shared["pep"] is not None
            kwargs["pep_emb"] = shared["pep"][idx_t]

    if model.use_mol:
        if model.use_mol_lora:
            assert shared["mol_prefix"] is not None and shared["mol_prefix_mask"] is not None
            if use_stochastic_tyche and rng is not None:
                m_seq, m_msk = _sample_stochastic_mol_seq(
                    global_idx_np, shared["mol_prefix"], shared["mol_prefix_mask"],
                    shared["mol_tyche_prefix_cpu"], shared["mol_tyche_prefix_mask_cpu"], rng, device,
                )
            elif view_k is not None and view_k > 0 and shared["mol_tyche_prefix_cpu"] is not None:
                g_cpu = torch.tensor(global_idx_np, dtype=torch.long)
                m_seq = shared["mol_tyche_prefix_cpu"][g_cpu, view_k - 1].to(device, non_blocking=True)
                m_msk = shared["mol_tyche_prefix_mask_cpu"][g_cpu, view_k - 1].to(device, non_blocking=True)  # type: ignore[index]
            else:
                m_seq = shared["mol_prefix"][idx_t]
                m_msk = shared["mol_prefix_mask"][idx_t]
            kwargs["mol_prefix"] = m_seq
            kwargs["mol_mask"] = m_msk
        elif model.uses_tokens:
            assert shared["mol_tokens"] is not None and shared["mol_mask"] is not None
            if use_stochastic_tyche and rng is not None:
                m_seq, m_msk = _sample_stochastic_mol_seq(
                    global_idx_np, shared["mol_tokens"], shared["mol_mask"],
                    shared["mol_tyche_tokens_cpu"], shared["mol_tyche_mask_cpu"], rng, device,
                )
            elif view_k is not None and view_k > 0 and shared["mol_tyche_tokens_cpu"] is not None:
                g_cpu = torch.tensor(global_idx_np, dtype=torch.long)
                m_seq = shared["mol_tyche_tokens_cpu"][g_cpu, view_k - 1].to(device, non_blocking=True)
                m_msk = shared["mol_tyche_mask_cpu"][g_cpu, view_k - 1].to(device, non_blocking=True)  # type: ignore[index]
            else:
                m_seq = shared["mol_tokens"][idx_t]
                m_msk = shared["mol_mask"][idx_t]
            kwargs["mol_tokens"] = m_seq
            kwargs["mol_mask"] = m_msk
        else:
            assert shared["mol"] is not None
            kwargs["mol_emb"] = shared["mol"][idx_t]
            if model.tyche_mode != "canonical" and shared["mol_tyche"] is not None:
                kwargs["mol_tyche_emb"] = shared["mol_tyche"][idx_t]

    return model(**kwargs)


def _predict_eval(
    model: CrossavorModel,
    shared: Dict[str, Optional[torch.Tensor]],
    global_idx_np: np.ndarray,
    bio16_val: torch.Tensor,
    device: torch.device,
    eval_batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    n = len(global_idx_np)
    use_10view_tta = (
        model.use_mol
        and model.tyche_mode != "canonical"
        and (model.uses_tokens or model.use_mol_lora)
        and (
            (model.use_mol_lora and shared["mol_tyche_prefix_cpu"] is not None)
            or (not model.use_mol_lora and shared["mol_tyche_tokens_cpu"] is not None)
        )
    )
    views = list(range(10)) if use_10view_tta else [0]
    probs_accum = np.zeros((n, 5), dtype=np.float64)

    with torch.no_grad():
        for vk in views:
            preds_v = np.zeros((n, 5), dtype=np.float32)
            for start in range(0, n, eval_batch_size):
                end = min(n, start + eval_batch_size)
                logits = _forward_batch(
                    model=model,
                    shared=shared,
                    global_idx_np=global_idx_np[start:end],
                    bio16_batch=bio16_val[start:end],
                    device=device,
                    use_stochastic_tyche=False,
                    view_k=vk,
                )
                preds_v[start:end] = torch.sigmoid(logits).cpu().numpy()
            probs_accum += preds_v

    return (probs_accum / float(len(views))).astype(np.float32)


def _resolve_la_tau_vec(hp: Dict[str, Any]) -> Optional[List[float]]:
    base = float(hp.get("la_tau", 0.7))
    if any(k in hp for k in ("la_tau_sweet", "la_tau_sour", "la_tau_salty", "la_tau_bitter", "la_tau_umami")):
        return [
            float(hp.get("la_tau_bitter", base)),
            float(hp.get("la_tau_umami", base)),
            float(hp.get("la_tau_sweet", base)),
            float(hp.get("la_tau_sour", base)),
            float(hp.get("la_tau_salty", base)),
        ]
    return None


def train_one_fold(
    fold_data: Dict[str, Any],
    hp: Dict[str, Any],
    dims: Dict[str, int],
    device: torch.device,
    seed: int = 42,
    return_artifacts: bool = False,
) -> Tuple[Optional[Dict[str, Any]], np.ndarray]:
    seed_everything(seed)
    tr_idx = fold_data["tr_idx"]
    val_idx = fold_data["val_idx"]
    y_tr = fold_data["y_tr"]
    bio16_tr = fold_data["bio16_tr"]
    bio16_val = fold_data["bio16_val"]
    shared = fold_data["shared"]

    N_tr = int(len(tr_idx))
    batch_size = int(hp["batch_size"])
    epochs = int(hp["epochs"])

    model = CrossavorModel(
        config=hp,
        pep_dim=dims["pep_dim"],
        mol_dim=dims["mol_dim"],
        bio_dim=dims["bio_dim"],
        len_dim=dims.get("len_dim", 4),
    ).to(device)
    optimizer = build_optimizer(model, hp, device=device)

    total_steps = epochs * max(1, math.ceil(N_tr / batch_size))
    scheduler = build_warmup_cosine_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        base_lr=float(hp["lr"]),
        warmup_frac=float(hp.get("warmup_frac", 0.10)),
        eta_min=1e-6,
    )

    if all(k in hp for k in ("w_sweet", "w_sour", "w_salty")):
        taste_weights = [1.0, 1.0, float(hp["w_sweet"]), float(hp["w_sour"]), float(hp["w_salty"])]
    else:
        mw = float(hp.get("minority_weight", 1.4))
        taste_weights = [1.0, 1.0, mw, mw, mw]

    criterion = CalibratedMultiTasteLoss(
        loss_type=str(hp["loss_type"]),
        pos_counts=y_tr.sum(dim=0),
        n_samples=N_tr,
        pw_power=float(hp.get("pw_power", 0.0)),
        la_tau=float(hp.get("la_tau", 0.7)),
        la_tau_vec=_resolve_la_tau_vec(hp),
        gamma_neg=float(hp.get("gamma_neg", 1.6)),
        clip_margin=float(hp.get("clip_margin", 0.05)),
        taste_weights=taste_weights,
        rank_lambda=float(hp.get("rank_lambda", 0.0)),
        rank_beta=float(hp.get("rank_beta", 1.5)),
        neg_smooth=float(hp.get("neg_smooth", 0.0)),
        soft_mcc_lambda=float(hp.get("soft_mcc_lambda", 0.0)),
    ).to(device)

    ortho_lambda = float(hp.get("ortho_lambda", 0.02))
    swa_frac = float(hp.get("swa_frac", 0.25))
    use_swa = swa_frac > 0.0 and epochs >= 2
    swa_start = min(max(0, int(math.floor(epochs * (1.0 - swa_frac)))), epochs - 1) if use_swa else epochs
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    swa_accum: Optional[List[torch.Tensor]] = None
    swa_count = 0

    use_stochastic_tyche = (
        model.use_mol
        and model.tyche_mode != "canonical"
        and (model.uses_tokens or model.use_mol_lora)
    )
    rng = np.random.default_rng(seed + 100000)

    model.train()
    for ep in range(epochs):
        perm = rng.permutation(N_tr)
        for start in range(0, N_tr, batch_size):
            local_idx = perm[start:start + batch_size]
            global_idx = tr_idx[local_idx]
            local_t = torch.tensor(local_idx, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            logits = _forward_batch(
                model=model,
                shared=shared,
                global_idx_np=global_idx,
                bio16_batch=bio16_tr[local_t],
                device=device,
                use_stochastic_tyche=use_stochastic_tyche,
                rng=rng,
            )
            loss = criterion(logits, y_tr[local_t])
            if ortho_lambda > 0.0:
                loss = loss + ortho_lambda * model.get_ortho_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0, foreach=True)
            optimizer.step()
            scheduler.step()

        if use_swa and ep >= swa_start:
            with torch.no_grad():
                if swa_accum is None:
                    swa_accum = [p.detach().clone() for p in trainable_params]
                else:
                    for acc, p in zip(swa_accum, trainable_params):
                        acc.add_(p.detach())
                swa_count += 1

    if swa_accum is not None and swa_count > 0:
        with torch.no_grad():
            inv_n = 1.0 / float(swa_count)
            for p, acc in zip(trainable_params, swa_accum):
                p.copy_(acc * inv_n)

    v_probs = _predict_eval(model, shared, val_idx, bio16_val, device=device)

    if not return_artifacts:
        del model, optimizer, scheduler, criterion, swa_accum, trainable_params
        return None, v_probs

    artifacts = {
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "n_params_total": sum(p.numel() for p in model.parameters()),
    }
    del model, optimizer, scheduler, criterion, swa_accum, trainable_params
    return artifacts, v_probs


def evaluate_5fold_cv(
    fold_cache: List[Dict[str, Any]],
    y_train: np.ndarray,
    folds: np.ndarray,
    hp: Dict[str, Any],
    dims: Dict[str, int],
    device: torch.device,
    seeds: List[int],
    return_ckpts: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    oof_accum = np.zeros_like(y_train, dtype=np.float64)
    ckpts = [] if return_ckpts else None

    for s_idx, s in enumerate(seeds):
        oof_s = np.zeros_like(y_train, dtype=np.float32)
        for f_data in fold_cache:
            f = f_data["fold"]
            fold_seed = s * 10000 + f
            art, v_probs = train_one_fold(
                fold_data=f_data, hp=hp, dims=dims, device=device, seed=fold_seed, return_artifacts=return_ckpts
            )
            oof_s[f_data["val_idx"]] = v_probs
            if return_ckpts and ckpts is not None and art is not None:
                ckpts.append({
                    "fold": f,
                    "seed_idx": s_idx,
                    "seed": fold_seed,
                    "config": hp,
                    "dims": dims,
                    "bio16_cols": BIO16_COLS,
                    "rich104_cols": RICH104_COLS,
                    "model_state_dict": art["model_state_dict"],
                    "n_params": art["n_params"],
                    "n_params_total": art["n_params_total"],
                    "sc16_mean": f_data["sc16_mean"].tolist(),
                    "sc16_scale": f_data["sc16_scale"].tolist(),
                })
        oof_accum += oof_s

    oof_probs = (oof_accum / len(seeds)).astype(np.float32)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not np.all(np.isfinite(oof_probs)):
        raise FloatingPointError(f"Non-finite OOF predictions encountered with hp={hp}")
    metrics = compute_5fold_metrics(oof_probs, y_train, folds, compute_nested=True)
    return oof_probs, metrics, ckpts


def resolve_experiment_dir(results_root: Path, exp_name: str) -> Path:
    if exp_name.startswith("crossavor_"):
        return results_root / exp_name
    return results_root / "ablations" / exp_name


def _refresh_cv_summary_atomic(results_root: Path) -> None:
    candidates = sorted(results_root.glob("crossavor_*/results.json"))
    abl_root = results_root / "ablations"
    if abl_root.exists():
        candidates.extend(sorted(abl_root.glob("*/results.json")))

    rows = []
    for res_path in candidates:
        try:
            r = json.loads(res_path.read_text(encoding="utf-8"))
            cv = r["cv_5fold"]
            bh = r.get("best_hyperparameters", {})
            rows.append({
                "experiment": r["experiment"],
                "category": r.get("category", ""),
                "fusion_mode": bh.get("fusion_mode", "concat"),
                "tyche_mode": bh.get("tyche_mode", "canonical"),
                "lora_mode": bh.get("lora_mode", "none"),
                "lora_rank": bh.get("lora_rank", 0),
                "use_plr": bh.get("use_plr", True),
                "use_length_gate": bh.get("use_length_gate", True),
                "use_plr_skip": bh.get("use_plr_skip", False),
                "use_ple": bh.get("use_ple", False),
                "trunk_dim": bh.get("trunk_dim", 0),
                "head_hidden_dim": bh.get("head_hidden_dim", 0),
                "n_params": r.get("n_params", 0),
                "n_trials": r.get("n_trials", 0),
                "cv_composite_ap_mcc05": cv.get("composite_ap_mcc05", 0.0),
                "cv_macro_auprc": cv["macro_auprc"],
                "cv_fold_auprc_mean": cv["fold_auprc_mean"],
                "cv_fold_auprc_std": cv["fold_auprc_std"],
                "cv_macro_auroc": cv["macro_auroc"],
                "cv_macro_mcc_thr05": cv["macro_mcc_thr05"],
                "cv_bitter_auprc": cv["per_taste_auprc"]["bitter"],
                "cv_umami_auprc": cv["per_taste_auprc"]["umami"],
                "cv_sweet_auprc": cv["per_taste_auprc"]["sweet"],
                "cv_sour_auprc": cv["per_taste_auprc"]["sour"],
                "cv_salty_auprc": cv["per_taste_auprc"]["salty"],
                "runtime_seconds": r.get("runtime_seconds", 0.0),
            })
        except Exception:
            continue
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values(["category", "cv_composite_ap_mcc05"], ascending=[True, False])
    fd, tmp_path = tempfile.mkstemp(prefix=".cv_summary_", suffix=".csv", dir=str(results_root))
    try:
        os.close(fd)
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, results_root / "cv_summary.csv")
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def run_experiment(
    exp_name: str,
    overrides: Dict[str, Any],
    description: str,
    category: str,
    feature_sources: Dict[str, Any],
    fold_cache: List[Dict[str, Any]],
    y_train: np.ndarray,
    folds: np.ndarray,
    dims: Dict[str, int],
    n_trials: int,
    top_k_verify: int,
    final_seeds: List[int],
    device: torch.device,
    results_root: Path,
    base_seed: int = 42,
    dry_run: bool = False,
) -> Dict[str, Any]:
    t_start = time.time()
    exp_dir = resolve_experiment_dir(results_root, exp_name)
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    rel_out = exp_dir.relative_to(PROJECT_ROOT) if exp_dir.is_relative_to(PROJECT_ROOT) else exp_dir
    print(
        f"\n{'='*92}\n"
        f"[CROSSAVOR | {exp_name}] ({category})\n"
        f"  {description}\n"
        f"  Output: {rel_out}\n"
        f"  Objective: 0.80 * Macro-AUPRC + 0.20 * Macro-MCC(@0.50) | Zero Trees | Multimodal\n"
        f"  Trials: {n_trials} (seed={base_seed}) | Top-K Verify: K={top_k_verify} x {len(final_seeds)} seeds | Dims: {dims}\n"
        f"{'='*92}",
        flush=True,
    )

    trials_csv = exp_dir / "all_trials.csv"
    trials_json = exp_dir / "all_trials.json"
    trial_records: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        t0 = time.time()
        hp = sample_crossavor_hparams(trial, overrides)
        if dry_run:
            hp["epochs"] = 3
        _, m, _ = evaluate_5fold_cv(
            fold_cache=fold_cache, y_train=y_train, folds=folds, hp=hp, dims=dims,
            device=device, seeds=[base_seed], return_ckpts=False,
        )
        score = float(m["composite_ap_mcc05"])
        dt = round(time.time() - t0, 2)
        rec: Dict[str, Any] = {
            "trial_number": trial.number,
            "experiment": exp_name,
            "cv_composite_ap_mcc05": score,
            "cv_macro_auprc": m["macro_auprc"],
            "cv_macro_auroc": m["macro_auroc"],
            "cv_macro_mcc_thr05": m["macro_mcc_thr05"],
            "cv_fold_auprc_std": m["fold_auprc_std"],
            "cv_bitter_auprc": m["per_taste_auprc"]["bitter"],
            "cv_umami_auprc": m["per_taste_auprc"]["umami"],
            "cv_sweet_auprc": m["per_taste_auprc"]["sweet"],
            "cv_sour_auprc": m["per_taste_auprc"]["sour"],
            "cv_salty_auprc": m["per_taste_auprc"]["salty"],
            "cv_bitter_mcc05": m["per_taste_mcc_thr05"]["bitter"],
            "cv_umami_mcc05": m["per_taste_mcc_thr05"]["umami"],
            "cv_sweet_mcc05": m["per_taste_mcc_thr05"]["sweet"],
            "cv_sour_mcc05": m["per_taste_mcc_thr05"]["sour"],
            "cv_salty_mcc05": m["per_taste_mcc_thr05"]["salty"],
            "runtime_s": dt,
            "hparams_json": json.dumps(hp, sort_keys=True),
        }
        for k, v in hp.items():
            rec[f"hp_{k}"] = v
        trial_records.append(rec)

        if trial.number == 0 or (trial.number + 1) % 5 == 0 or (trial.number + 1) == n_trials or dry_run:
            pd.DataFrame(trial_records).to_csv(trials_csv, index=False)
            best_so_far = max(r["cv_composite_ap_mcc05"] for r in trial_records)
            best_ap = max(r["cv_macro_auprc"] for r in trial_records)
            print(
                f"  [{exp_name} | Trial {trial.number + 1:3d}/{n_trials}] "
                f"score={score:.4f} (best={best_so_far:.4f}) | AP={m['macro_auprc']:.4f} (bestAP={best_ap:.4f}) "
                f"MCC05={m['macro_mcc_thr05']:.4f} [Sa05={m['per_taste_mcc_thr05']['salty']:.3f}] | "
                f"tyche={hp['tyche_mode']} lora={hp['lora_mode']} | ({dt:.1f}s)",
                flush=True,
            )
        return score

    sampler = optuna.samplers.TPESampler(
        seed=base_seed,
        n_startup_trials=min(40, max(5, n_trials // 5)),
        multivariate=True,
        group=True,
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    hp_importances: Dict[str, float] = {}
    if len(study.trials) >= 10:
        try:
            hp_importances = {k: round(float(v), 4) for k, v in optuna.importance.get_param_importances(study).items()}
        except Exception:
            hp_importances = {}

    df_trials = pd.DataFrame(trial_records).sort_values("cv_composite_ap_mcc05", ascending=False)
    df_trials.to_csv(trials_csv, index=False)

    seen, top_cands = set(), []
    for _, row in df_trials.iterrows():
        hj = row["hparams_json"]
        if hj not in seen:
            seen.add(hj)
            top_cands.append({
                "trial_number": int(row["trial_number"]),
                "single_seed_cv_score": float(row["cv_composite_ap_mcc05"]),
                "single_seed_cv_auprc": float(row["cv_macro_auprc"]),
                "hparams": json.loads(hj),
            })
        if len(top_cands) >= top_k_verify:
            break

    print(f"\n  [{exp_name}] Verifying Top-{len(top_cands)} candidates x {len(final_seeds)} seeds x 5 folds...", flush=True)
    verified, best_ver, best_oof, best_ckpts = [], None, None, None
    for rank_i, cand in enumerate(top_cands, start=1):
        oof_c, m_c, ckpts_c = evaluate_5fold_cv(
            fold_cache=fold_cache, y_train=y_train, folds=folds, hp=cand["hparams"], dims=dims,
            device=device, seeds=final_seeds, return_ckpts=True,
        )
        verified.append({
            "optuna_rank": rank_i,
            "trial_number": cand["trial_number"],
            "single_seed_cv_score": cand["single_seed_cv_score"],
            "single_seed_cv_auprc": cand["single_seed_cv_auprc"],
            "multiseed_cv_score": m_c["composite_ap_mcc05"],
            "multiseed_cv_auprc": m_c["macro_auprc"],
            "multiseed_cv_auroc": m_c["macro_auroc"],
            "multiseed_cv_mcc_thr05": m_c["macro_mcc_thr05"],
            "hparams": cand["hparams"],
        })
        print(
            f"    Cand #{rank_i} (Trial {cand['trial_number']:3d}): "
            f"Score={m_c['composite_ap_mcc05']:.4f} | AUPRC={m_c['macro_auprc']:.4f} | AUROC={m_c['macro_auroc']:.4f} | "
            f"MCC={m_c['macro_mcc_thr05']:.4f} {m_c['per_taste_mcc_thr05']}",
            flush=True,
        )
        if best_ver is None or m_c["composite_ap_mcc05"] > best_ver["cv_5fold"]["composite_ap_mcc05"]:
            best_ver = {
                "optuna_rank": rank_i,
                "trial_number": cand["trial_number"],
                "single_seed_cv_score": cand["single_seed_cv_score"],
                "single_seed_cv_auprc": cand["single_seed_cv_auprc"],
                "cv_5fold": m_c,
                "best_hyperparameters": cand["hparams"],
            }
            best_oof = oof_c
            best_ckpts = ckpts_c

    assert best_ver is not None and best_oof is not None and best_ckpts is not None

    for old_ckpt in ckpt_dir.glob("*.pt"):
        old_ckpt.unlink()
    for ck in best_ckpts:
        ck["feature_sources"] = feature_sources
        torch.save(ck, ckpt_dir / f"fold_{ck['fold']}_seed_{ck['seed_idx']}.pt")

    np.save(exp_dir / "oof_probs.npy", best_oof)
    with open(trials_json, "w", encoding="utf-8") as f:
        json.dump(trial_records, f, indent=2)

    runtime_s = round(time.time() - t_start, 2)
    cv_m = best_ver["cv_5fold"]
    summary = {
        "experiment": exp_name,
        "category": category,
        "description": description,
        "overrides": overrides,
        "feature_sources": feature_sources,
        "dims": dims,
        "bio16_cols": BIO16_COLS,
        "rich104_cols": RICH104_COLS,
        "n_params": int(best_ckpts[0]["n_params"]),
        "n_params_total": int(best_ckpts[0]["n_params_total"]),
        "n_trials": n_trials,
        "top_k_verified": top_k_verify,
        "final_seeds": final_seeds,
        "n_checkpoints": len(best_ckpts),
        "selected_trial_number": best_ver["trial_number"],
        "selected_optuna_rank": best_ver["optuna_rank"],
        "single_seed_cv_score": best_ver["single_seed_cv_score"],
        "single_seed_cv_auprc": best_ver["single_seed_cv_auprc"],
        "cv_5fold": cv_m,
        "best_hyperparameters": best_ver["best_hyperparameters"],
        "hyperparameter_importances": hp_importances,
        "hp_importances_fanova": hp_importances,
        "top_k_verification_table": verified,
        "runtime_seconds": runtime_s,
    }
    with open(exp_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _refresh_cv_summary_atomic(results_root)
    cv = summary["cv_5fold"]
    bh = best_ver["best_hyperparameters"]
    print(
        f"\n[LOCKED {exp_name}] Trial #{summary['selected_trial_number']} (rank #{summary['selected_optuna_rank']}, "
        f"fusion={bh.get('fusion_mode')}, tyche={bh.get('tyche_mode')}, lora={bh.get('lora_mode')}(r={bh.get('lora_rank')}), "
        f"PLR={bh.get('use_plr')}, LG={bh.get('use_length_gate')}, PLRSkip={bh.get('use_plr_skip')}, PLE={bh.get('use_ple')}) | "
        f"Params={summary['n_params']:,} | Score={cv['composite_ap_mcc05']:.4f} | AUPRC={cv['macro_auprc']:.4f} | "
        f"AUROC={cv['macro_auroc']:.4f} | MCC={cv['macro_mcc_thr05']:.4f} ({runtime_s:.1f}s)",
        flush=True,
    )
    return summary
