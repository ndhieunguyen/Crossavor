#!/usr/bin/env python3
"""
script/05_train_crossavor.py
Crossavor: CV-Only Optuna Hyperparameter Search and 5-Seed Verification

Loads only `datasets/train.csv` and training-split feature caches (N = 947) without
accessing the held-out test set.

Stages:
  - `optuna`: Resumable TPE search (default 60 trials, 16 continuous hyperparameters)
    using shared `JournalStorage`, warm-started with 4 anchor configurations on
    5-fold homology-grouped CV.
  - `verify`: Locks `top_k_manifest.json` (default top-5 distinct trials) and
    evaluates each candidate across 5 seeds (42, 142, 242, 342, 442).
  - `finalize`: Selects the best candidate by 5-seed CV score, saves its 25
    checkpoints and OOF predictions, and records the CV Go Gate status.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import fcntl
import json
import math
import os
import shutil
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.crossavor import FUSION_MODES, TASTES
from src.models.crossavor_splitplr import (
    CONV130_COLS,
    CrossavorSplitPLRModel,
    WeightedCalibratedMultiTasteLoss,
    build_conventional_130d_matrix,
)
from src.training.engine import (
    _resolve_la_tau_vec,
    _sample_stochastic_mol_seq,
    build_warmup_cosine_scheduler,
    load_crossavor_features,
    seed_everything,
)
from src.training.metrics import compute_5fold_metrics

optuna.logging.set_verbosity(optuna.logging.WARNING)

DEFAULT_BASE_HP: Dict[str, Any] = {
    "fusion_mode": "concat",
    "attn_heads": 4,
    "tyche_mode": "attention",
    "lora_mode": "pep_and_mol",
    "lora_rank": 4,
    "proj_dim": 192,
    "bio_embed_dim": 64,
    "trunk_dim": 384,
    "head_hidden_dim": 256,
    "input_norm": "layernorm",
    "use_plr": True,
    "use_plr_skip": True,
    "use_length_gate": True,
    "plr_n_freq": 8,
    "batch_size": 16,
    "loss_type": "la_bce",
    "pw_power": 0.0,
    "la_tau": 0.8359,
    "la_tau_sweet": 0.6592,
    "la_tau_salty": 0.2200,
    "w_sweet": 1.2500,
    "w_sour": 1.4000,
    "w_salty": 1.1013,
    "rank_lambda": 0.2200,
    "rank_beta": 1.5,
    "neg_smooth": 0.0010,
    "ortho_lambda": 0.0850,
    "swa_frac": 0.40,
    "warmup_frac": 0.10,
    "lr": 4.2447e-5,
    "weight_decay": 4.2852e-4,
    "lora_lr_mult": 0.3347,
    "gate_lr_mult": 10.0,
    "epochs": 46,
    "dropout": 0.1590,
    "bio_dropout": 0.1665,
    "trunk_dropout": 0.4478,
    "head_dropout": 0.2500,
    "plr_sigma": 0.3485,
    "cluster_alpha": 0.0,
}


@contextlib.contextmanager
def file_lock(lock_path: Path) -> Iterator[None]:
    """Exclusive POSIX fcntl.lockf lock (cluster-verified across local XFS and NFS)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.lockf(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(fh.fileno(), fcntl.LOCK_UN)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, arr)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def try_claim_file(claim_path: Path, payload: Dict[str, Any], stale_sec: float) -> bool:
    """Atomically claim a work item via O_CREAT|O_EXCL; reclaim if stale."""
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, indent=2).encode("utf-8")
    for _ in range(2):
        try:
            fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.write(fd, body)
            finally:
                os.close(fd)
            return True
        except FileExistsError:
            try:
                age = time.time() - claim_path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > stale_sec:
                try:
                    stale_tmp = claim_path.with_name(f"{claim_path.name}.stale.{os.getpid()}.{uuid.uuid4().hex[:6]}")
                    os.replace(claim_path, stale_tmp)
                    stale_tmp.unlink(missing_ok=True)
                except OSError:
                    return False
                continue
            return False
    return False


def verify_train_integrity(datasets_dir: Path) -> None:
    tr_path = datasets_dir / "train.csv"
    if not tr_path.exists():
        raise RuntimeError(f"Missing training dataset: {tr_path}")
    tr_df = pd.read_csv(tr_path)
    if int(tr_df.groupby("cv_cluster_id")["fold"].nunique().max()) != 1:
        raise RuntimeError("cv_cluster_id spans multiple folds!")


def _forward_batch(
    model: CrossavorSplitPLRModel,
    shared: Dict[str, Any],
    g_idx: np.ndarray,
    conv_b: torch.Tensor,
    device: torch.device,
    use_stoch_tyche: bool = False,
    view_k: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    idx_t = torch.tensor(g_idx, dtype=torch.long, device=device)
    if use_stoch_tyche and rng is not None:
        m_seq, m_msk = _sample_stochastic_mol_seq(
            g_idx, shared["mol_prefix"], shared["mol_prefix_mask"],
            shared["mol_tyche_prefix_cpu"], shared["mol_tyche_prefix_mask_cpu"], rng, device,
        )
    elif view_k is not None and view_k > 0 and shared["mol_tyche_prefix_cpu"] is not None:
        g_cpu = torch.tensor(g_idx, dtype=torch.long)
        m_seq = shared["mol_tyche_prefix_cpu"][g_cpu, view_k - 1].to(device, non_blocking=True)
        m_msk = shared["mol_tyche_prefix_mask_cpu"][g_cpu, view_k - 1].to(device, non_blocking=True)
    else:
        m_seq = shared["mol_prefix"][idx_t]
        m_msk = shared["mol_prefix_mask"][idx_t]

    return model(
        pep_prefix=shared["pep_prefix"][idx_t],
        pep_mask=shared["pep_prefix_mask"][idx_t],
        mol_prefix=m_seq,
        mol_mask=m_msk,
        conv_emb=conv_b,
        len_feat=shared["len_feat"][idx_t],
    )


def _eval_fold(
    model: CrossavorSplitPLRModel,
    shared: Dict[str, Any],
    g_idx: np.ndarray,
    conv_val: torch.Tensor,
    device: torch.device,
    bs: int = 64,
) -> np.ndarray:
    model.eval()
    views = list(range(10)) if shared.get("mol_tyche_prefix_cpu") is not None else [0]
    acc = np.zeros((len(g_idx), 5), dtype=np.float64)
    with torch.no_grad():
        for vk in views:
            pv = np.zeros((len(g_idx), 5), dtype=np.float32)
            for st in range(0, len(g_idx), bs):
                en = min(len(g_idx), st + bs)
                lg = _forward_batch(model, shared, g_idx[st:en], conv_val[st:en], device, view_k=vk)
                pv[st:en] = torch.sigmoid(lg).cpu().numpy()
            acc += pv
    return (acc / float(len(views))).astype(np.float32)


def evaluate_crossavor_cv(
    hp: Dict[str, Any],
    shared: Dict[str, Any],
    fold_cache: List[Dict[str, Any]],
    cont_idx: List[int],
    bin_idx: List[int],
    y_train: np.ndarray,
    folds: np.ndarray,
    cv_clusters: np.ndarray,
    device: torch.device,
    seeds: Sequence[int],
    save_ckpts: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    cluster_alpha = float(hp.get("cluster_alpha", 0.0))
    gate_lr_mult = float(hp.get("gate_lr_mult", 10.0))
    pep_dim = int(shared["pep_prefix"].shape[-1])
    mol_dim = int(shared["mol_prefix"].shape[-1])

    fold_weights: List[Optional[torch.Tensor]] = []
    for f_data in fold_cache:
        if cluster_alpha > 0.0:
            tr_cl = cv_clusters[f_data["tr_idx"]]
            uniq, cnts = np.unique(tr_cl, return_counts=True)
            cnt_map = dict(zip(uniq.tolist(), cnts.tolist()))
            w = np.array([float(cnt_map[c]) ** (-cluster_alpha) for c in tr_cl], dtype=np.float32)
            w = w / float(w.mean())
            fold_weights.append(torch.tensor(w, dtype=torch.float32, device=device))
        else:
            fold_weights.append(None)

    oof_accum = np.zeros((len(y_train), 5), dtype=np.float64)
    ckpts: Optional[List[Dict[str, Any]]] = [] if save_ckpts else None

    for s_idx, base_seed in enumerate(seeds):
        oof_s = np.zeros((len(y_train), 5), dtype=np.float32)
        for f, f_data in enumerate(fold_cache):
            fold_seed = int(base_seed) * 10000 + f
            seed_everything(fold_seed)
            tr_idx = f_data["tr_idx"]
            val_idx = f_data["val_idx"]
            conv_tr = f_data["conv_tr"]
            conv_val = f_data["conv_val"]
            y_tr_t = f_data["y_tr"]
            w_tr_t = fold_weights[f]

            model = CrossavorSplitPLRModel(
                hp=hp, cont_idx=cont_idx, bin_idx=bin_idx, pep_dim=pep_dim, mol_dim=mol_dim, len_dim=4
            ).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

            lr = float(hp["lr"])
            wd = float(hp["weight_decay"])
            lora_lr = lr * float(hp.get("lora_lr_mult", 0.335))
            pgs = [
                {"params": model.other_trainable_parameters(), "lr": lr, "weight_decay": wd},
                {"params": model.gate_parameters(), "lr": lr * gate_lr_mult, "weight_decay": 0.0},
                {"params": model.lora_parameters(), "lr": lora_lr, "weight_decay": wd},
            ]
            optimizer = torch.optim.AdamW(pgs, fused=(device.type == "cuda"))

            bs = int(hp.get("batch_size", 16))
            epochs = int(hp["epochs"])
            total_steps = epochs * max(1, math.ceil(len(tr_idx) / bs))
            scheduler = build_warmup_cosine_scheduler(
                optimizer, total_steps=total_steps, base_lr=lr, warmup_frac=float(hp.get("warmup_frac", 0.10))
            )

            tw = [1.0, 1.0, float(hp["w_sweet"]), float(hp["w_sour"]), float(hp["w_salty"])]
            criterion = WeightedCalibratedMultiTasteLoss(
                loss_type="la_bce",
                pos_counts=y_tr_t.sum(dim=0),
                n_samples=len(tr_idx),
                pw_power=0.0,
                la_tau=float(hp.get("la_tau", 0.836)),
                la_tau_vec=_resolve_la_tau_vec(hp),
                taste_weights=tw,
                rank_lambda=float(hp.get("rank_lambda", 0.202)),
                rank_beta=float(hp.get("rank_beta", 1.5)),
                neg_smooth=float(hp.get("neg_smooth", 0.00087)),
                soft_mcc_lambda=0.0,
            ).to(device)

            ortho_l = float(hp.get("ortho_lambda", 0.0758))
            swa_frac = float(hp.get("swa_frac", 0.40))
            use_swa = swa_frac > 0.0 and epochs >= 2
            swa_start = min(max(0, int(math.floor(epochs * (1.0 - swa_frac)))), epochs - 1) if use_swa else epochs
            t_params = [p for p in model.parameters() if p.requires_grad]
            swa_acc: Optional[List[torch.Tensor]] = None
            swa_cnt = 0
            rng = np.random.default_rng(fold_seed + 100000)

            model.train()
            for ep in range(epochs):
                perm = rng.permutation(len(tr_idx))
                for st in range(0, len(tr_idx), bs):
                    loc = perm[st : st + bs]
                    g_idx = tr_idx[loc]
                    loc_t = torch.tensor(loc, dtype=torch.long, device=device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = _forward_batch(model, shared, g_idx, conv_tr[loc_t], device, use_stoch_tyche=True, rng=rng)
                    sw_b = w_tr_t[loc_t] if w_tr_t is not None else None
                    loss = criterion(logits, y_tr_t[loc_t], sample_w=sw_b)
                    if ortho_l > 0.0:
                        loss = loss + ortho_l * model.get_ortho_loss()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(t_params, max_norm=1.0, foreach=True)
                    optimizer.step()
                    scheduler.step()

                if use_swa and ep >= swa_start:
                    with torch.no_grad():
                        if swa_acc is None:
                            swa_acc = [p.detach().clone() for p in t_params]
                        else:
                            for a, p in zip(swa_acc, t_params):
                                a.add_(p.detach())
                        swa_cnt += 1

            if swa_acc is not None and swa_cnt > 0:
                with torch.no_grad():
                    for a, p in zip(swa_acc, t_params):
                        p.copy_(a / float(swa_cnt))

            oof_s[val_idx] = _eval_fold(model, shared, val_idx, conv_val, device)
            if save_ckpts and ckpts is not None:
                ckpts.append({
                    "fold": f,
                    "seed_idx": s_idx,
                    "seed": fold_seed,
                    "hp": copy.deepcopy(hp),
                    "cont_idx": cont_idx,
                    "bin_idx": bin_idx,
                    "conv_cols": CONV130_COLS,
                    "n_params": int(n_params),
                    "sc_cont_mean": f_data["sc_cont_mean"].tolist(),
                    "sc_cont_scale": f_data["sc_cont_scale"].tolist(),
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                })

        oof_accum += oof_s

    oof_probs = (oof_accum / float(len(seeds))).astype(np.float32)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not np.all(np.isfinite(oof_probs)):
        raise FloatingPointError("Non-finite OOF predictions encountered!")
    m5 = compute_5fold_metrics(oof_probs, y_train, folds, compute_nested=True)
    return oof_probs, m5, ckpts


def compute_novel_f14_metrics(oof: np.ndarray, y_train: np.ndarray, folds: np.ndarray) -> Dict[str, Any]:
    """Compute generalization metrics strictly on Novel Folds 1-4 (excluding Casein Fold 0)."""
    m14 = folds != 0
    per_ap = {
        TASTES[j]: round(float(average_precision_score(y_train[m14, j], oof[m14, j])), 4)
        for j in range(5)
    }
    per_mcc = {
        TASTES[j]: round(float(matthews_corrcoef(y_train[m14, j], (oof[m14, j] >= 0.50).astype(int))), 4)
        for j in range(5)
    }
    macro_ap = float(np.mean(list(per_ap.values())))
    macro_mcc = float(np.mean(list(per_mcc.values())))
    comp = 0.80 * macro_ap + 0.20 * macro_mcc
    return {
        "n_samples": int(m14.sum()),
        "composite_ap_mcc05": round(comp, 4),
        "macro_auprc": round(macro_ap, 4),
        "macro_mcc_thr05": round(macro_mcc, 4),
        "per_taste_auprc": per_ap,
        "per_taste_mcc_thr05": per_mcc,
    }


def suggest_hp(trial: optuna.Trial, base_hp: Dict[str, Any]) -> Dict[str, Any]:
    """Sample the 16-dimensional continuous hyperparameter search space."""
    hp = copy.deepcopy(base_hp)
    hp["lr"] = trial.suggest_float("lr", 2.5e-5, 7.0e-5, log=True)
    hp["weight_decay"] = trial.suggest_float("weight_decay", 1.0e-4, 2.0e-3, log=True)
    hp["lora_lr_mult"] = trial.suggest_float("lora_lr_mult", 0.15, 0.50)
    hp["gate_lr_mult"] = trial.suggest_float("gate_lr_mult", 4.0, 15.0)
    hp["epochs"] = trial.suggest_int("epochs", 36, 54)
    hp["dropout"] = trial.suggest_float("dropout", 0.10, 0.22)
    hp["bio_dropout"] = trial.suggest_float("bio_dropout", 0.08, 0.22)
    hp["trunk_dropout"] = trial.suggest_float("trunk_dropout", 0.35, 0.55)
    hp["plr_sigma"] = trial.suggest_float("plr_sigma", 0.20, 0.50)
    hp["ortho_lambda"] = trial.suggest_float("ortho_lambda", 0.03, 0.15)
    hp["la_tau"] = trial.suggest_float("la_tau", 0.70, 1.00)
    hp["la_tau_sweet"] = trial.suggest_float("la_tau_sweet", 0.50, 0.80)
    hp["la_tau_salty"] = trial.suggest_float("la_tau_salty", 0.18, 0.48)
    hp["w_sweet"] = trial.suggest_float("w_sweet", 1.05, 1.45)
    hp["w_salty"] = trial.suggest_float("w_salty", 0.95, 1.35)
    hp["cluster_alpha"] = trial.suggest_float("cluster_alpha", 0.0, 0.30)
    return hp


def build_warm_start_anchors(base_hp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Four non-redundant anchor points strictly inside the 16-D search bounds."""
    anchor = {
        "lr": float(base_hp["lr"]),
        "weight_decay": float(base_hp["weight_decay"]),
        "lora_lr_mult": float(base_hp["lora_lr_mult"]),
        "gate_lr_mult": 10.0,
        "epochs": int(base_hp["epochs"]),
        "dropout": float(base_hp["dropout"]),
        "bio_dropout": float(base_hp["bio_dropout"]),
        "trunk_dropout": float(base_hp["trunk_dropout"]),
        "plr_sigma": float(base_hp["plr_sigma"]),
        "ortho_lambda": float(base_hp["ortho_lambda"]),
        "la_tau": float(base_hp["la_tau"]),
        "la_tau_sweet": float(base_hp["la_tau_sweet"]),
        "la_tau_salty": 0.22,
        "w_sweet": float(base_hp["w_sweet"]),
        "w_salty": float(base_hp["w_salty"]),
        "cluster_alpha": 0.0,
    }
    return [
        dict(anchor),
        {**anchor, "la_tau_salty": 0.32, "cluster_alpha": 0.25},
        {**anchor, "la_tau_salty": 0.30, "cluster_alpha": 0.15, "ortho_lambda": 0.095},
        {**anchor, "la_tau": 0.88, "la_tau_salty": 0.36, "w_salty": 1.20, "cluster_alpha": 0.30},
    ]


def open_shared_study(
    out_dir: Path,
    study_name: str,
    worker_id: int,
    n_workers: int,
    base_hp: Dict[str, Any],
) -> optuna.Study:
    """Create or open the NFS-safe Optuna JournalStorage study with one-time anchor seeding."""
    journal_path = out_dir / "optuna_journal.log"
    lock_obj = JournalFileOpenLock(str(journal_path), grace_period=60)
    storage = JournalStorage(JournalFileBackend(str(journal_path), lock_obj=lock_obj))
    sampler = optuna.samplers.TPESampler(
        seed=42 + int(worker_id) * 101,
        n_startup_trials=12,
        multivariate=True,
        constant_liar=(int(n_workers) > 1),
    )
    with file_lock(out_dir / ".study_init.lock"):
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction="maximize",
            sampler=sampler,
            load_if_exists=True,
        )
        sentinel = out_dir / ".anchors_enqueued"
        if not sentinel.exists() and len(study.get_trials(deepcopy=False)) == 0:
            for cfg in build_warm_start_anchors(base_hp):
                study.enqueue_trial(cfg)
            atomic_write_text(sentinel, f"enqueued_by=W{worker_id} host={socket.gethostname()}\n")
    return study


def _count_study_states(study: optuna.Study, stale_trial_sec: float) -> Tuple[int, int]:
    now = datetime.datetime.now()
    trials = study.get_trials(deepcopy=False)
    n_complete = 0
    n_fresh_running = 0
    for t in trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            n_complete += 1
        elif t.state == optuna.trial.TrialState.RUNNING:
            if t.datetime_start is None:
                n_fresh_running += 1
            else:
                age = (now - t.datetime_start).total_seconds()
                if age < stale_trial_sec:
                    n_fresh_running += 1
    return n_complete, n_fresh_running


def write_all_trials_csv(study: optuna.Study, out_dir: Path) -> List[optuna.trial.FrozenTrial]:
    complete_trials = [
        t for t in study.get_trials(deepcopy=False)
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
    ]
    complete_trials.sort(key=lambda t: (-float(t.value), int(t.number)))
    if not complete_trials:
        return []
    rows = []
    for t in complete_trials:
        row: Dict[str, Any] = {"trial_number": int(t.number), "cv_score_seed42": float(t.value)}
        row.update(t.user_attrs)
        row.update(t.params)
        rows.append(row)
    df = pd.DataFrame(rows)
    atomic_write_text(out_dir / "all_trials.csv", df.to_csv(index=False))
    return complete_trials


def run_stage_optuna(
    study: optuna.Study,
    out_dir: Path,
    base_hp: Dict[str, Any],
    shared: Dict[str, Any],
    fold_cache: List[Dict[str, Any]],
    cont_idx: List[int],
    bin_idx: List[int],
    y_train: np.ndarray,
    folds: np.ndarray,
    cv_clusters: np.ndarray,
    device: torch.device,
    n_trials: int,
    worker_id: int,
    stale_trial_min: float,
    max_wait_min: float,
) -> bool:
    """Dynamically claim and execute Optuna trials until global n_complete >= n_trials."""
    fusion_mode = str(base_hp.get("fusion_mode", "concat"))
    tag = f"[{fusion_mode}|W{worker_id}|{device}]"
    stale_sec = float(stale_trial_min) * 60.0
    max_wait_sec = float(max_wait_min) * 60.0
    wait_start: Optional[float] = None
    ran_here = 0

    while True:
        claimed_trial: Optional[optuna.Trial] = None
        claimed_hp: Optional[Dict[str, Any]] = None

        with file_lock(out_dir / ".trial_claim.lock"):
            n_complete, n_running = _count_study_states(study, stale_sec)
            if n_complete >= n_trials:
                print(
                    f"{tag} [Optuna] Target reached ({n_complete}/{n_trials} complete; "
                    f"ran {ran_here} trials on this worker).",
                    flush=True,
                )
                write_all_trials_csv(study, out_dir)
                return True
            if n_complete + n_running < n_trials:
                claimed_trial = study.ask()
                claimed_hp = suggest_hp(claimed_trial, base_hp)
                wait_start = None

        if claimed_trial is None or claimed_hp is None:
            if wait_start is None:
                wait_start = time.time()
                print(
                    f"{tag} [Optuna] Waiting briefly for peer workers to complete final trials "
                    f"({n_complete} complete, {n_running} running, target={n_trials})...",
                    flush=True,
                )
            elif (time.time() - wait_start) > max_wait_sec:
                print(
                    f"{tag} [Optuna] Peer wait limit ({max_wait_min:.1f}m) reached with "
                    f"{n_complete}/{n_trials} complete; exiting cleanly to avoid idle GPU time.",
                    flush=True,
                )
                write_all_trials_csv(study, out_dir)
                return False
            time.sleep(5.0)
            continue

        t0 = time.time()
        try:
            oof, m5, _ = evaluate_crossavor_cv(
                hp=claimed_hp,
                shared=shared,
                fold_cache=fold_cache,
                cont_idx=cont_idx,
                bin_idx=bin_idx,
                y_train=y_train,
                folds=folds,
                cv_clusters=cv_clusters,
                device=device,
                seeds=[42],
                save_ckpts=False,
            )
            score = float(m5["composite_ap_mcc05"])
            f14 = compute_novel_f14_metrics(oof, y_train, folds)
            claimed_trial.set_user_attr("macro_auprc", float(m5["macro_auprc"]))
            claimed_trial.set_user_attr("macro_auroc", float(m5["macro_auroc"]))
            claimed_trial.set_user_attr("macro_mcc_thr05", float(m5["macro_mcc_thr05"]))
            claimed_trial.set_user_attr("salty_mcc_thr05", float(m5["per_taste_mcc_thr05"]["salty"]))
            claimed_trial.set_user_attr("salty_pred_prev", float((oof[:, 4] >= 0.50).mean()))
            claimed_trial.set_user_attr("novel_f14_score", float(f14["composite_ap_mcc05"]))
            claimed_trial.set_user_attr("novel_f14_auprc", float(f14["macro_auprc"]))
            claimed_trial.set_user_attr("novel_f14_mcc05", float(f14["macro_mcc_thr05"]))
            claimed_trial.set_user_attr("runtime_sec", round(time.time() - t0, 1))
            claimed_trial.set_user_attr("worker_id", int(worker_id))
            claimed_trial.set_user_attr("host", socket.gethostname())
            study.tell(claimed_trial, score)
            ran_here += 1
            print(
                f"{tag} [Trial {claimed_trial.number:03d}] Score={score:.4f} (F14={f14['composite_ap_mcc05']:.4f}) "
                f"AP={m5['macro_auprc']:.4f} AUC={m5['macro_auroc']:.4f} MCC05={m5['macro_mcc_thr05']:.4f} "
                f"SA={m5['per_taste_mcc_thr05']['salty']:.4f} (prev={(oof[:,4]>=0.5).mean():.3f}) "
                f"cl_a={claimed_hp['cluster_alpha']:.2f} tau={claimed_hp['la_tau']:.2f} "
                f"tau_sa={claimed_hp['la_tau_salty']:.2f} ({time.time()-t0:.0f}s)",
                flush=True,
            )
        except FloatingPointError as exc:
            print(f"{tag} [Trial {claimed_trial.number:03d}] FAIL (non-finite): {exc}", flush=True)
            study.tell(claimed_trial, state=optuna.trial.TrialState.FAIL)
        except BaseException:
            study.tell(claimed_trial, state=optuna.trial.TrialState.FAIL)
            raise


def ensure_top_k_manifest(
    study: optuna.Study,
    out_dir: Path,
    top_k: int,
    verify_seeds: List[int],
    n_trials_target: int,
    fusion_mode: str = "concat",
) -> Optional[Dict[str, Any]]:
    """Atomically lock the deterministic Top-K candidate manifest once Optuna finishes."""
    manifest_path = out_dir / "top_k_manifest.json"
    with file_lock(out_dir / ".manifest.lock"):
        if manifest_path.exists():
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        complete_trials = write_all_trials_csv(study, out_dir)
        if len(complete_trials) < n_trials_target:
            return None
        seen_sigs = set()
        candidates = []
        for t in complete_trials:
            sig = json.dumps(
                {k: round(float(v), 8) if isinstance(v, float) else v for k, v in sorted(t.params.items())},
                sort_keys=True,
            )
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            candidates.append({
                "optuna_rank": len(candidates) + 1,
                "trial_number": int(t.number),
                "seed42_cv_score": float(t.value),
                "params": dict(t.params),
            })
            if len(candidates) >= max(1, int(top_k)):
                break
        manifest = {
            "fusion_mode": str(fusion_mode),
            "experiment": f"crossavor_{fusion_mode}",
            "n_trials_completed": int(len(complete_trials)),
            "top_k": int(len(candidates)),
            "verify_seeds": [int(s) for s in verify_seeds],
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "candidates": candidates,
        }
        atomic_write_text(manifest_path, json.dumps(manifest, indent=2))
        return manifest


def run_stage_verify(
    manifest: Dict[str, Any],
    out_dir: Path,
    base_hp: Dict[str, Any],
    shared: Dict[str, Any],
    fold_cache: List[Dict[str, Any]],
    cont_idx: List[int],
    bin_idx: List[int],
    y_train: np.ndarray,
    folds: np.ndarray,
    cv_clusters: np.ndarray,
    tr_ids: np.ndarray,
    lens_tr: np.ndarray,
    device: torch.device,
    worker_id: int,
    stale_claim_min: float,
) -> None:
    """Dynamically claim and verify Top-K candidates across verify_seeds with zero race conditions."""
    fusion_mode = str(base_hp.get("fusion_mode", manifest.get("fusion_mode", "concat")))
    tag = f"[{fusion_mode}|W{worker_id}|{device}]"
    cand_dir = out_dir / "verify_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    verify_seeds = [int(s) for s in manifest["verify_seeds"]]
    stale_sec = float(stale_claim_min) * 60.0

    pep_dirs = sorted((PROJECT_ROOT / "results/baselines/pep_taste_predictor").glob("final_*"))
    fart_oof_path = PROJECT_ROOT / "results/baselines/fart_finetuned/oof_predictions.csv"
    has_baselines = bool(pep_dirs) and (pep_dirs[-1] / "oof_predictions.csv").exists() and fart_oof_path.exists()
    if has_baselines:
        p_pep = pd.read_csv(pep_dirs[-1] / "oof_predictions.csv").set_index("peptide_id").loc[tr_ids][[f"prob_{t}" for t in TASTES]].values
        p_fart = pd.read_csv(fart_oof_path).set_index("peptide_id").loc[tr_ids][[f"prob_{t}" for t in TASTES]].values
        pep_mcc = {TASTES[j]: float(matthews_corrcoef(y_train[:, j], (p_pep[:, j] >= 0.5).astype(int))) for j in range(5)}
        fart_mcc = {TASTES[j]: float(matthews_corrcoef(y_train[:, j], (p_fart[:, j] >= 0.5).astype(int))) for j in range(5)}
    else:
        pep_mcc = None
        fart_mcc = None
        print(f"{tag} [Verify] Baseline OOF predictions not found; skipping diagnostic cv_wins_vs_both comparison.", flush=True)

    for cand in manifest["candidates"]:
        rank = int(cand["optuna_rank"])
        tnum = int(cand["trial_number"])
        stem = f"rank{rank}_trial{tnum}"
        done_path = cand_dir / f"{stem}.done.json"
        claim_path = cand_dir / f"{stem}.claim"
        if done_path.exists():
            continue

        claim_payload = {
            "optuna_rank": rank,
            "trial_number": tnum,
            "worker_id": int(worker_id),
            "device": str(device),
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "claimed_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        if not try_claim_file(claim_path, claim_payload, stale_sec=stale_sec):
            continue

        try:
            if done_path.exists():
                continue
            hp = copy.deepcopy(base_hp)
            hp.update(cand["params"])
            t0 = time.time()
            print(
                f"{tag} [Verify #{rank} | Trial {tnum:03d}] Starting {len(verify_seeds)}-seed CV "
                f"(s42={cand['seed42_cv_score']:.4f})...",
                flush=True,
            )
            oof_ms, m5_ms, ckpts = evaluate_crossavor_cv(
                hp=hp,
                shared=shared,
                fold_cache=fold_cache,
                cont_idx=cont_idx,
                bin_idx=bin_idx,
                y_train=y_train,
                folds=folds,
                cv_clusters=cv_clusters,
                device=device,
                seeds=verify_seeds,
                save_ckpts=True,
            )
            assert ckpts is not None
            pm = m5_ms["per_taste_mcc_thr05"]
            f14_ms = compute_novel_f14_metrics(oof_ms, y_train, folds)
            wins_both = (
                sum(pm[t] > max(pep_mcc[t], fart_mcc[t]) for t in TASTES)
                if (pep_mcc is not None and fart_mcc is not None) else -1
            )
            s3 = lens_tr <= 3
            s3_mcc = float(np.mean([matthews_corrcoef(y_train[s3, j], (oof_ms[s3, j] >= 0.5).astype(int)) for j in range(5)]))
            s3_ap = float(np.mean([average_precision_score(y_train[s3, j], oof_ms[s3, j]) for j in range(5)]))

            cand_ckpt_dir = cand_dir / f"{stem}_ckpts"
            cand_ckpt_dir.mkdir(parents=True, exist_ok=True)
            for ck in ckpts:
                atomic_torch_save(ck, cand_ckpt_dir / f"seed{ck['seed_idx']}_fold{ck['fold']}.pt")

            oof_path = cand_dir / f"{stem}_oof.npy"
            atomic_save_npy(oof_path, oof_ms)

            rec = {
                "fusion_mode": fusion_mode,
                "optuna_rank": rank,
                "trial_number": tnum,
                "seed42_cv_score": float(cand["seed42_cv_score"]),
                "multiseed_cv_score": float(m5_ms["composite_ap_mcc05"]),
                "multiseed_macro_auprc": float(m5_ms["macro_auprc"]),
                "multiseed_macro_auroc": float(m5_ms["macro_auroc"]),
                "multiseed_macro_mcc_thr05": float(m5_ms["macro_mcc_thr05"]),
                "novel_folds14": f14_ms,
                "per_taste_auprc": m5_ms["per_taste_auprc"],
                "per_taste_mcc_thr05": pm,
                "salty_pred_prev_thr05": round(float((oof_ms[:, 4] >= 0.5).mean()), 4),
                "short_le3_auprc": round(s3_ap, 4),
                "short_le3_mcc05": round(s3_mcc, 4),
                "cv_wins_vs_both": int(wins_both),
                "n_params": int(ckpts[0]["n_params"]),
                "n_checkpoints": int(len(ckpts)),
                "runtime_sec": round(time.time() - t0, 1),
                "worker_id": int(worker_id),
                "host": socket.gethostname(),
                "params": cand["params"],
                "hp": hp,
                "cv_5fold": m5_ms,
                "oof_relpath": f"verify_candidates/{stem}_oof.npy",
                "ckpt_relpath": f"verify_candidates/{stem}_ckpts",
            }
            atomic_write_text(done_path, json.dumps(rec, indent=2))
            print(
                f"{tag} [Verify #{rank} | Trial {tnum:03d}] DONE {len(verify_seeds)}-Seed Score="
                f"{rec['multiseed_cv_score']:.4f} (s42={rec['seed42_cv_score']:.4f}, F14={f14_ms['composite_ap_mcc05']:.4f}) "
                f"AP={rec['multiseed_macro_auprc']:.4f} MCC05={rec['multiseed_macro_mcc_thr05']:.4f} "
                f"<=3M={s3_mcc:.3f} SA={pm['salty']:.4f} Wins={wins_both}/5 ({rec['runtime_sec']:.0f}s)",
                flush=True,
            )
        finally:
            claim_path.unlink(missing_ok=True)


def run_stage_finalize(out_dir: Path, worker_id: int = 0) -> bool:
    """Idempotently select the Top-K multi-seed champion once all candidates are verified."""
    tag = f"[W{worker_id}|Finalize]"
    manifest_path = out_dir / "top_k_manifest.json"
    if not manifest_path.exists():
        print(f"{tag} top_k_manifest.json not found yet; Optuna stage still running.", flush=True)
        return False

    with file_lock(out_dir / ".finalize.lock"):
        manifest_text = manifest_path.read_text(encoding="utf-8")
        manifest = json.loads(manifest_text)
        finalized_marker = out_dir / ".finalized_manifest.json"
        if (
            finalized_marker.exists()
            and (out_dir / "results.json").exists()
            and finalized_marker.read_text(encoding="utf-8").strip() == manifest_text.strip()
        ):
            print(f"{tag} Champion already finalized by peer worker; exiting cleanly.", flush=True)
            return True
        cand_dir = out_dir / "verify_candidates"
        done_records: List[Dict[str, Any]] = []
        missing: List[str] = []
        for cand in manifest["candidates"]:
            stem = f"rank{int(cand['optuna_rank'])}_trial{int(cand['trial_number'])}"
            dp = cand_dir / f"{stem}.done.json"
            if dp.exists():
                done_records.append(json.loads(dp.read_text(encoding="utf-8")))
            else:
                missing.append(stem)

        if missing:
            print(
                f"{tag} Waiting on peer workers ({len(done_records)}/{len(manifest['candidates'])} "
                f"candidates verified; pending: {', '.join(missing)}). Exiting cleanly.",
                flush=True,
            )
            return False

        done_records.sort(key=lambda r: int(r["optuna_rank"]))
        compact_records = [
            {k: v for k, v in r.items() if k not in ("hp", "cv_5fold", "oof_relpath", "ckpt_relpath")}
            for r in done_records
        ]
        atomic_write_text(out_dir / "top_k_verification.json", json.dumps(compact_records, indent=2))

        best_rec = max(done_records, key=lambda r: (float(r["multiseed_cv_score"]), -int(r["optuna_rank"])))
        src_oof = out_dir / best_rec["oof_relpath"]
        src_ckpt_dir = out_dir / best_rec["ckpt_relpath"]
        dst_ckpt_dir = out_dir / "checkpoints"
        dst_ckpt_dir.mkdir(parents=True, exist_ok=True)

        for old_pt in dst_ckpt_dir.glob("*.pt"):
            old_pt.unlink()
        ckpt_files = sorted(src_ckpt_dir.glob("*.pt"))
        if len(ckpt_files) != int(best_rec["n_checkpoints"]):
            raise RuntimeError(
                f"Expected {best_rec['n_checkpoints']} checkpoints in {src_ckpt_dir}, found {len(ckpt_files)}"
            )
        for src_pt in ckpt_files:
            atomic_copy_file(src_pt, dst_ckpt_dir / src_pt.name)
        atomic_copy_file(src_oof, out_dir / "oof_probs.npy")

        fusion_mode = str(manifest.get("fusion_mode", best_rec.get("fusion_mode", "concat")))
        exp_name = str(manifest.get("experiment", f"crossavor_{fusion_mode}"))
        go_gate_passed = bool(
            float(best_rec["multiseed_cv_score"]) >= 0.5548
            and float(best_rec["per_taste_mcc_thr05"]["salty"]) > 0.3861
        )
        summary = {
            "experiment": exp_name,
            "fusion_mode": fusion_mode,
            "model": "CrossavorSplitPLRModel",
            "category": "0_Fusion_Main",
            "n_params": int(best_rec["n_params"]),
            "n_trials_completed": int(manifest["n_trials_completed"]),
            "top_k_verified": int(len(done_records)),
            "final_seeds": [int(s) for s in manifest["verify_seeds"]],
            "n_checkpoints": int(len(ckpt_files)),
            "selected_trial_number": int(best_rec["trial_number"]),
            "selected_optuna_rank": int(best_rec["optuna_rank"]),
            "best_hyperparameters": best_rec["hp"],
            "cv_5fold": best_rec["cv_5fold"],
            "novel_folds14": best_rec.get("novel_folds14"),
            "short_le3_auprc": float(best_rec["short_le3_auprc"]),
            "short_le3_mcc05": float(best_rec["short_le3_mcc05"]),
            "cv_wins_vs_both": int(best_rec["cv_wins_vs_both"]),
            "go_gate": {
                "required_cv_score": 0.5548,
                "observed_cv_score": float(best_rec["multiseed_cv_score"]),
                "required_salty_mcc_gt": 0.3861,
                "observed_salty_mcc": float(best_rec["per_taste_mcc_thr05"]["salty"]),
                "passed": go_gate_passed,
            },
        }
        summary_txt = json.dumps(summary, indent=2)
        atomic_write_text(out_dir / "cv_results.json", summary_txt)
        atomic_write_text(out_dir / "results.json", summary_txt)
        atomic_write_text(finalized_marker, manifest_text.strip() + "\n")

        f14_s = best_rec.get("novel_folds14", {})
        f14_str = (
            f" | F14={f14_s.get('composite_ap_mcc05', 0.0):.4f} "
            f"(AP={f14_s.get('macro_auprc', 0.0):.4f}, MCC05={f14_s.get('macro_mcc_thr05', 0.0):.4f})"
            if f14_s else ""
        )
        gate_str = "PASS — READY FOR SINGLE-TOUCH TEST EVALUATION" if go_gate_passed else "FAIL — DO NOT EVALUATE TEST SET"
        print(
            f"\n[CHAMPION LOCKED | {exp_name}] Trial {best_rec['trial_number']} (Optuna #{best_rec['optuna_rank']}) | "
            f"{len(manifest['verify_seeds'])}-Seed CV Score = {best_rec['multiseed_cv_score']:.4f} | "
            f"AP = {best_rec['multiseed_macro_auprc']:.4f} | "
            f"MCC@0.50 = {best_rec['multiseed_macro_mcc_thr05']:.4f} | "
            f"Salty = {best_rec['per_taste_mcc_thr05']['salty']:.4f} | "
            f"Wins = {best_rec['cv_wins_vs_both']}/5{f14_str}",
            flush=True,
        )
        print(f"[CV GO GATE | {exp_name}] {gate_str}", flush=True)
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Crossavor strictly CV-only Optuna search + multi-seed verification.")
    parser.add_argument(
        "--fusion_mode", type=str, default="concat", choices=list(FUSION_MODES),
        help="Peptide<->Molecule fusion mode: concat, gated, bilinear, or cross_attn (default: concat)",
    )
    parser.add_argument(
        "--stage", type=str, default="all", choices=["all", "optuna", "verify", "finalize"],
        help="Pipeline stage to execute (default: all)",
    )
    parser.add_argument("--n_trials", type=int, default=60, help="Global Optuna trial target across all workers (default: 60)")
    parser.add_argument("--top_k", type=int, default=5, help="Top distinct trials to verify across multi-seed CV")
    parser.add_argument("--verify_seeds", type=str, default="42,142,242,342,442", help="5 independent seeds for verification")
    parser.add_argument("--worker_id", type=int, default=0, help="Unique worker ID (0..n_workers-1) for sampler seed & logs")
    parser.add_argument("--n_workers", type=int, default=1, help="Total parallel GPU workers sharing JournalStorage")
    parser.add_argument("--stale_trial_min", type=float, default=25.0, help="Minutes before an orphaned RUNNING trial is ignored")
    parser.add_argument("--stale_claim_min", type=float, default=60.0, help="Minutes before an orphaned verify claim is reclaimed")
    parser.add_argument("--max_wait_min", type=float, default=15.0, help="Max minutes to wait for final in-flight peer trials")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (default: results/crossavor_concat or results/ablations/crossavor_<fusion_mode>)")
    parser.add_argument("--study_name", type=str, default=None, help="Optuna study name (default: crossavor_<fusion_mode>_cv)")
    parser.add_argument(
        "--params_from", type=str, default=None,
        help="Optional JSON file (cv_results.json, results.json, or plain HP dict) to retrain the exact 5-seed ensemble directly without running Optuna search.",
    )
    args = parser.parse_args()

    fusion_mode = str(args.fusion_mode)
    default_out = (
        PROJECT_ROOT / "results/crossavor_concat"
        if fusion_mode == "concat"
        else PROJECT_ROOT / f"results/ablations/crossavor_{fusion_mode}"
    )
    out_dir = Path(args.out_dir) if args.out_dir else default_out
    study_name = str(args.study_name) if args.study_name else f"crossavor_{fusion_mode}_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_seeds = [int(s) for s in args.verify_seeds.split(",") if s.strip()]

    if args.stage == "finalize":
        ok = run_stage_finalize(out_dir=out_dir, worker_id=args.worker_id)
        sys.exit(0 if ok else 1)

    verify_train_integrity(PROJECT_ROOT / "datasets")
    train_df = pd.read_csv(PROJECT_ROOT / "datasets/train.csv")
    y_train = train_df[TASTES].values.astype(int)
    folds = train_df["fold"].values.astype(int)
    cv_clusters = train_df["cv_cluster_id"].values.astype(int)
    tr_ids = train_df["peptide_id"].values.astype(str)
    sequences_tr = train_df["sequence"].astype(str).tolist()
    lens_tr = np.array([len(s) for s in sequences_tr], dtype=int)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    base_hp = copy.deepcopy(DEFAULT_BASE_HP)
    base_hp["fusion_mode"] = fusion_mode

    print(
        f"[{fusion_mode}|W{args.worker_id}|{device}] Loading train-only features (load_test=False, "
        f"stage={args.stage}, n_workers={args.n_workers}, target_trials={args.n_trials}, out={out_dir.name})...",
        flush=True,
    )
    feat, _ = load_crossavor_features(
        PROJECT_ROOT / "features",
        load_test=False,
        need_tokens=False,
        need_tyche=True,
        need_tyche_tokens=False,
        need_lora_prefixes=True,
        need_tyche_prefixes=True,
    )
    shared = {
        "len_feat": torch.tensor(feat["len_train"], dtype=torch.float32, device=device),
        "pep_prefix": torch.tensor(feat["pep_prefix_train"], dtype=torch.float32, device=device),
        "pep_prefix_mask": torch.tensor(feat["pep_prefix_mask_train"], dtype=torch.int8, device=device),
        "mol_prefix": torch.tensor(feat["mol_prefix_train"], dtype=torch.float16, device=device),
        "mol_prefix_mask": torch.tensor(feat["mol_prefix_mask_train"], dtype=torch.int8, device=device),
        "mol_tyche_prefix_cpu": torch.from_numpy(feat["mol_tyche_prefix_train"]),
        "mol_tyche_prefix_mask_cpu": torch.from_numpy(feat["mol_tyche_prefix_mask_train"]),
    }

    X_conv, cont_idx, bin_idx = build_conventional_130d_matrix(feat["bio16_train"], sequences_tr)
    fold_cache: List[Dict[str, Any]] = []
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        val_idx = np.where(folds == f)[0]
        b_tr = X_conv[tr_idx].copy()
        b_val = X_conv[val_idx].copy()
        sc = StandardScaler()
        b_tr[:, cont_idx] = np.clip(sc.fit_transform(b_tr[:, cont_idx]), -8.0, 8.0)
        b_val[:, cont_idx] = np.clip(sc.transform(b_val[:, cont_idx]), -8.0, 8.0)
        fold_cache.append({
            "fold": f,
            "tr_idx": tr_idx,
            "val_idx": val_idx,
            "conv_tr": torch.tensor(b_tr.astype(np.float32), dtype=torch.float32, device=device),
            "conv_val": torch.tensor(b_val.astype(np.float32), dtype=torch.float32, device=device),
            "y_tr": torch.tensor(y_train[tr_idx], dtype=torch.float32, device=device),
            "sc_cont_mean": sc.mean_.astype(np.float32),
            "sc_cont_scale": sc.scale_.astype(np.float32),
        })

    if args.params_from:
        p_path = Path(args.params_from)
        if not p_path.exists():
            p_path = PROJECT_ROOT / args.params_from
        raw_hp = json.loads(p_path.read_text(encoding="utf-8"))
        locked_hp = raw_hp.get("best_hyperparameters", raw_hp.get("params", raw_hp))
        fixed_hp = copy.deepcopy(base_hp)
        fixed_hp.update(locked_hp)
        fixed_hp["fusion_mode"] = fusion_mode
        manifest = {
            "fusion_mode": fusion_mode,
            "experiment": f"crossavor_{fusion_mode}",
            "n_trials_completed": int(raw_hp.get("n_trials_completed", 0)) if isinstance(raw_hp, dict) else 0,
            "top_k": 1,
            "verify_seeds": [int(s) for s in verify_seeds],
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "candidates": [{
                "optuna_rank": 1,
                "trial_number": int(raw_hp.get("selected_trial_number", 0)) if isinstance(raw_hp, dict) else 0,
                "seed42_cv_score": float(raw_hp.get("cv_5fold", {}).get("composite_ap_mcc05", 0.0)) if isinstance(raw_hp, dict) else 0.0,
                "params": dict(fixed_hp),
            }],
        }
        atomic_write_text(out_dir / "top_k_manifest.json", json.dumps(manifest, indent=2))
        run_stage_verify(
            manifest=manifest,
            out_dir=out_dir,
            base_hp=base_hp,
            shared=shared,
            fold_cache=fold_cache,
            cont_idx=cont_idx,
            bin_idx=bin_idx,
            y_train=y_train,
            folds=folds,
            cv_clusters=cv_clusters,
            tr_ids=tr_ids,
            lens_tr=lens_tr,
            device=device,
            worker_id=int(args.worker_id),
            stale_claim_min=float(args.stale_claim_min),
        )
        run_stage_finalize(out_dir=out_dir, worker_id=int(args.worker_id))
        return

    study = open_shared_study(
        out_dir=out_dir,
        study_name=study_name,
        worker_id=args.worker_id,
        n_workers=args.n_workers,
        base_hp=base_hp,
    )

    if args.stage in ("all", "optuna"):
        optuna_done = run_stage_optuna(
            study=study,
            out_dir=out_dir,
            base_hp=base_hp,
            shared=shared,
            fold_cache=fold_cache,
            cont_idx=cont_idx,
            bin_idx=bin_idx,
            y_train=y_train,
            folds=folds,
            cv_clusters=cv_clusters,
            device=device,
            n_trials=int(args.n_trials),
            worker_id=int(args.worker_id),
            stale_trial_min=float(args.stale_trial_min),
            max_wait_min=float(args.max_wait_min),
        )
        if args.stage == "optuna" or not optuna_done:
            return

    if args.stage in ("all", "verify"):
        manifest = ensure_top_k_manifest(
            study=study,
            out_dir=out_dir,
            top_k=int(args.top_k),
            verify_seeds=verify_seeds,
            n_trials_target=int(args.n_trials),
            fusion_mode=fusion_mode,
        )
        if manifest is None:
            print(
                f"[W{args.worker_id}|{device}] [Verify] Optuna trials not yet at target ({args.n_trials}); exiting cleanly.",
                flush=True,
            )
            return
        run_stage_verify(
            manifest=manifest,
            out_dir=out_dir,
            base_hp=base_hp,
            shared=shared,
            fold_cache=fold_cache,
            cont_idx=cont_idx,
            bin_idx=bin_idx,
            y_train=y_train,
            folds=folds,
            cv_clusters=cv_clusters,
            tr_ids=tr_ids,
            lens_tr=lens_tr,
            device=device,
            worker_id=int(args.worker_id),
            stale_claim_min=float(args.stale_claim_min),
        )

    if args.stage == "all":
        run_stage_finalize(out_dir=out_dir, worker_id=int(args.worker_id))


if __name__ == "__main__":
    main()
