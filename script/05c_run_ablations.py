#!/usr/bin/env python3
"""
script/05c_run_ablations.py
Crossavor: Controlled CV Ablations and 7-Coalition Shapley Attribution

Runs strictly on `datasets/train.csv` (N = 947, 5-fold homology-grouped CV; never
opens `datasets/test.csv`), reusing the locked hyperparameters, 5 seeds (42, 142,
242, 342, 442), optimizer groups, SWA schedule, and fold-internal scaling of
`crossavor_concat`.

11 controlled ablation arms:
  Group A - Modality lattice (6 arms + full trimodal model):
    1. abl_only_pep            (ESM-2 only)
    2. abl_only_mol            (ChemBERTa-2 only)
    3. abl_only_physchem       (PhysChem 130-d only)
    4. abl_pep_mol             (ESM-2 + ChemBERTa-2)
    5. abl_pep_physchem        (ESM-2 + PhysChem)
    6. abl_mol_physchem        (ChemBERTa-2 + PhysChem)
  Group B - Feature engineering (2 arms):
    7. abl_no_tyche_tta        (Canonical SMILES only; no 10-view Tyche TTA)
    8. abl_no_schindler        (Rich104 only; without 26 short-peptide Schindler motifs)
  Group C - Architecture (3 arms):
    9. abl_no_split_plr        (Unified scaled MLP instead of the periodic/binary PhysChem encoder)
   10. abl_no_length_gate      (Disable LengthGate and PhysChemSkip gates)
   11. abl_receptor_split_heads(Separate GPCR [Bi/Um/Sw] and ion-channel [So/Sa] trunks)

Also computes retrained 7-coalition Shapley modality attributions (ESM-2,
ChemBERTa-2, PhysChem) and paired 477-cluster CV bootstrap deltas against the
full model (plus Optuna-tuned fusion variants in Group D).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.crossavor import TASTES
from src.models.crossavor_splitplr import (
    CrossavorSplitPLRModel,
    WeightedCalibratedMultiTasteLoss,
    build_conventional_104d_matrix,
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


def _verify_train_integrity(datasets_dir: Path) -> None:
    tr_path = datasets_dir / "train.csv"
    if not tr_path.exists():
        raise RuntimeError(f"Missing training dataset: {tr_path}")
    tr_df = pd.read_csv(tr_path)
    if int(tr_df.groupby("cv_cluster_id")["fold"].nunique().max()) != 1:
        raise RuntimeError("cv_cluster_id spans multiple folds!")


ABLATION_SPECS: List[Dict[str, Any]] = [
    {
        "name": "abl_only_pep",
        "group": "A_Modality_Lattice",
        "label": "ESM-2 only (Unimodal)",
        "overrides": {"use_pep": True, "use_mol": False, "use_physchem": False, "use_plr_skip": False},
    },
    {
        "name": "abl_only_mol",
        "group": "A_Modality_Lattice",
        "label": "ChemBERTa-2 only (Unimodal)",
        "overrides": {"use_pep": False, "use_mol": True, "use_physchem": False, "use_plr_skip": False},
    },
    {
        "name": "abl_only_physchem",
        "group": "A_Modality_Lattice",
        "label": "PhysChem 130-d only (Unimodal)",
        "overrides": {"use_pep": False, "use_mol": False, "use_physchem": True},
    },
    {
        "name": "abl_pep_mol",
        "group": "A_Modality_Lattice",
        "label": "ESM-2 + ChemBERTa-2 (Bimodal; -PhysChem)",
        "overrides": {"use_pep": True, "use_mol": True, "use_physchem": False, "use_plr_skip": False},
    },
    {
        "name": "abl_pep_physchem",
        "group": "A_Modality_Lattice",
        "label": "ESM-2 + PhysChem (Bimodal; -ChemBERTa-2)",
        "overrides": {"use_pep": True, "use_mol": False, "use_physchem": True},
    },
    {
        "name": "abl_mol_physchem",
        "group": "A_Modality_Lattice",
        "label": "ChemBERTa-2 + PhysChem (Bimodal; -ESM-2)",
        "overrides": {"use_pep": False, "use_mol": True, "use_physchem": True},
    },
    {
        "name": "abl_no_tyche_tta",
        "group": "B_Features",
        "label": "No 10-View Tyche TTA (Canonical SMILES only)",
        "overrides": {"use_tyche_tta": False},
    },
    {
        "name": "abl_no_schindler",
        "group": "B_Features",
        "label": "No 26-d Schindler Short-Peptide Motifs (Rich104)",
        "overrides": {"use_schindler": False},
    },
    {
        "name": "abl_no_split_plr",
        "group": "C_Architecture",
        "label": "Unified Scaled MLP (No PhysChem)",
        "overrides": {"use_split_plr": False},
    },
    {
        "name": "abl_no_length_gate",
        "group": "C_Architecture",
        "label": "No Length-Conditioned & PLR-Skip Gating",
        "overrides": {"use_length_gate": False, "use_plr_skip": False},
    },
    {
        "name": "abl_receptor_split_heads",
        "group": "C_Architecture",
        "label": "Receptor-Split Trunks (GPCR vs. Ion-Channel)",
        "overrides": {"use_receptor_split": True},
    },
]


def _build_fold_cache(
    X_conv: np.ndarray,
    cont_idx: List[int],
    scale_all: bool,
    y_train: np.ndarray,
    folds: np.ndarray,
    device: torch.device,
) -> List[Dict[str, Any]]:
    cache: List[Dict[str, Any]] = []
    scale_cols = list(range(X_conv.shape[1])) if scale_all else list(cont_idx)
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        val_idx = np.where(folds == f)[0]
        X_tr = X_conv[tr_idx].copy()
        X_va = X_conv[val_idx].copy()
        sc = StandardScaler().fit(X_tr[:, scale_cols])
        X_tr[:, scale_cols] = np.clip(sc.transform(X_tr[:, scale_cols]), -8.0, 8.0)
        X_va[:, scale_cols] = np.clip(sc.transform(X_va[:, scale_cols]), -8.0, 8.0)
        cache.append({
            "tr_idx": tr_idx,
            "val_idx": val_idx,
            "conv_tr": torch.tensor(X_tr, dtype=torch.float32, device=device),
            "conv_val": torch.tensor(X_va, dtype=torch.float32, device=device),
            "y_tr": torch.tensor(y_train[tr_idx], dtype=torch.float32, device=device),
            "sc_mean": sc.mean_.astype(np.float32),
            "sc_scale": sc.scale_.astype(np.float32),
        })
    return cache


def _forward_batch(
    model: CrossavorSplitPLRModel,
    shared: Dict[str, Any],
    g_idx: np.ndarray,
    conv_b: Optional[torch.Tensor],
    device: torch.device,
    use_stoch_tyche: bool = False,
    view_k: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    idx_t = torch.tensor(g_idx, dtype=torch.long, device=device)
    pep_p = shared["pep_prefix"][idx_t] if model.use_pep else None
    pep_m = shared["pep_prefix_mask"][idx_t] if model.use_pep else None

    mol_p = mol_m = None
    if model.use_mol:
        if use_stoch_tyche and rng is not None and shared.get("mol_tyche_prefix_cpu") is not None:
            mol_p, mol_m = _sample_stochastic_mol_seq(
                g_idx, shared["mol_prefix"], shared["mol_prefix_mask"],
                shared["mol_tyche_prefix_cpu"], shared["mol_tyche_prefix_mask_cpu"], rng, device,
            )
        elif view_k is not None and view_k > 0 and shared.get("mol_tyche_prefix_cpu") is not None:
            g_cpu = torch.tensor(g_idx, dtype=torch.long)
            mol_p = shared["mol_tyche_prefix_cpu"][g_cpu, view_k - 1].to(device, non_blocking=True)
            mol_m = shared["mol_tyche_prefix_mask_cpu"][g_cpu, view_k - 1].to(device, non_blocking=True)
        else:
            mol_p = shared["mol_prefix"][idx_t]
            mol_m = shared["mol_prefix_mask"][idx_t]

    return model(
        pep_prefix=pep_p,
        pep_mask=pep_m,
        mol_prefix=mol_p,
        mol_mask=mol_m,
        conv_emb=conv_b if model.use_physchem else None,
        len_feat=shared["len_feat"][idx_t],
    )


def _eval_fold(
    model: CrossavorSplitPLRModel,
    shared: Dict[str, Any],
    g_idx: np.ndarray,
    conv_val: torch.Tensor,
    device: torch.device,
    use_tyche_tta: bool,
    bs: int = 64,
) -> np.ndarray:
    model.eval()
    views = (
        list(range(10))
        if (model.use_mol and use_tyche_tta and shared.get("mol_tyche_prefix_cpu") is not None)
        else [0]
    )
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


def run_single_ablation(
    spec: Dict[str, Any],
    base_hp: Dict[str, Any],
    shared: Dict[str, Any],
    X_conv130: np.ndarray,
    cont130: List[int],
    bin130: List[int],
    X_conv104: np.ndarray,
    cont104: List[int],
    bin104: List[int],
    y_train: np.ndarray,
    folds: np.ndarray,
    cv_clusters: np.ndarray,
    device: torch.device,
    seeds: Sequence[int],
    out_dir: Path,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    hp = copy.deepcopy(base_hp)
    hp.update(spec["overrides"])
    if smoke_test:
        hp["epochs"] = 2

    use_schindler = bool(hp.get("use_schindler", True))
    use_tyche_tta = bool(hp.get("use_tyche_tta", True))
    use_split_plr = bool(hp.get("use_split_plr", True))
    cluster_alpha = float(hp.get("cluster_alpha", 0.0))
    gate_lr_mult = float(hp.get("gate_lr_mult", 10.0))

    X_conv, cont_idx, bin_idx = (
        (X_conv130, cont130, bin130) if use_schindler else (X_conv104, cont104, bin104)
    )
    fold_cache = _build_fold_cache(
        X_conv, cont_idx, scale_all=(not use_split_plr), y_train=y_train, folds=folds, device=device
    )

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
    n_params = 0
    fold_list = [0] if smoke_test else list(range(5))
    seed_list = [int(seeds[0])] if smoke_test else [int(s) for s in seeds]

    for base_seed in seed_list:
        oof_s = np.zeros((len(y_train), 5), dtype=np.float32)
        for f in fold_list:
            f_data = fold_cache[f]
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
            lora_lr = lr * float(hp.get("lora_lr_mult", 0.38))
            pgs = []
            other_p = model.other_trainable_parameters()
            gate_p = model.gate_parameters()
            lora_p = model.lora_parameters()
            if other_p:
                pgs.append({"params": other_p, "lr": lr, "weight_decay": wd})
            if gate_p:
                pgs.append({"params": gate_p, "lr": lr * gate_lr_mult, "weight_decay": 0.0})
            if lora_p:
                pgs.append({"params": lora_p, "lr": lora_lr, "weight_decay": wd})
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
                la_tau=float(hp.get("la_tau", 0.0)),
                la_tau_vec=_resolve_la_tau_vec(hp),
                taste_weights=tw,
                rank_lambda=float(hp.get("rank_lambda", 0.0)),
                rank_beta=float(hp.get("rank_beta", 1.5)),
                neg_smooth=float(hp.get("neg_smooth", 0.001)),
                soft_mcc_lambda=0.0,
            ).to(device)

            ortho_l = float(hp.get("ortho_lambda", 0.0))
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
                    logits = _forward_batch(
                        model, shared, g_idx, conv_tr[loc_t], device,
                        use_stoch_tyche=(use_tyche_tta and model.use_mol), rng=rng,
                    )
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
                            for acc_t, p in zip(swa_acc, t_params):
                                acc_t.add_(p.detach())
                        swa_cnt += 1

            if swa_acc is not None and swa_cnt > 0:
                with torch.no_grad():
                    for acc_t, p in zip(swa_acc, t_params):
                        p.copy_(acc_t / float(swa_cnt))

            oof_s[val_idx] = _eval_fold(model, shared, val_idx, conv_val, device, use_tyche_tta=use_tyche_tta)
        oof_accum += oof_s

    oof_probs = (oof_accum / float(len(seed_list))).astype(np.float32)
    elapsed = round(time.time() - t0, 1)

    if smoke_test:
        print(f"  [SMOKE OK] {spec['name']:26s} | params={n_params:9,d} | {elapsed:.1f}s", flush=True)
        return {"experiment": spec["name"], "smoke_ok": True, "n_params": n_params}

    m_all = compute_5fold_metrics(oof_probs, y_train, folds)
    f14 = folds > 0
    f14_aps = {t: round(float(average_precision_score(y_train[f14, j], oof_probs[f14, j])), 4) for j, t in enumerate(TASTES)}
    f14_aucs = {t: round(float(roc_auc_score(y_train[f14, j], oof_probs[f14, j])), 4) for j, t in enumerate(TASTES)}
    f14_mccs = {t: round(float(matthews_corrcoef(y_train[f14, j], (oof_probs[f14, j] >= 0.5).astype(int))), 4) for j, t in enumerate(TASTES)}

    rec = {
        "experiment": spec["name"],
        "group": spec["group"],
        "label": spec["label"],
        "base_champion": "crossavor_concat",
        "overrides": spec["overrides"],
        "n_params": int(n_params),
        "seeds": list(seed_list),
        "runtime_sec": elapsed,
        "cv_5fold": m_all,
        "novel_folds14": {
            "n_samples": int(f14.sum()),
            "macro_auprc": round(float(np.mean(list(f14_aps.values()))), 4),
            "macro_auroc": round(float(np.mean(list(f14_aucs.values()))), 4),
            "macro_mcc_thr05": round(float(np.mean(list(f14_mccs.values()))), 4),
            "per_taste_auprc": f14_aps,
            "per_taste_mcc_thr05": f14_mccs,
        },
    }

    arm_dir = out_dir / spec["name"]
    arm_dir.mkdir(parents=True, exist_ok=True)
    np.save(arm_dir / "oof_probs.npy", oof_probs)
    (arm_dir / "cv_results.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"  [DONE] {spec['name']:26s} | params={n_params:9,d} | "
        f"CV5 AP={m_all['macro_auprc']:.4f} AUC={m_all['macro_auroc']:.4f} MCC@0.5={m_all['macro_mcc_thr05']:.4f} | "
        f"F14 AP={rec['novel_folds14']['macro_auprc']:.4f} | {elapsed:.1f}s",
        flush=True,
    )
    return rec


def _compute_retrained_shapley(
    coalition_probs: Dict[Tuple[int, int, int], np.ndarray],
    y_train: np.ndarray,
    lengths: np.ndarray,
) -> Dict[str, Any]:
    """
    Exact 3-player Shapley decomposition over {ESM-2 (P), ChemBERTa-2 (M), PhysChem (C)}
    using the 7 retrained coalitions + empty-set prevalence baseline (0,0,0).
    """
    def score_subset(probs: Optional[np.ndarray], mask: np.ndarray) -> Dict[str, Any]:
        y_s = y_train[mask]
        if probs is None:
            aps = [float(y_s[:, j].mean()) for j in range(5)]
            mccs = [0.0] * 5
        else:
            p_s = probs[mask]
            aps = [float(average_precision_score(y_s[:, j], p_s[:, j])) if len(np.unique(y_s[:, j])) > 1 else float(y_s[:, j].mean()) for j in range(5)]
            mccs = [float(matthews_corrcoef(y_s[:, j], (p_s[:, j] >= 0.5).astype(int))) if (len(np.unique(y_s[:, j])) > 1 and len(np.unique((p_s[:, j] >= 0.5).astype(int))) > 1) else 0.0 for j in range(5)]
        return {
            "macro_auprc": float(np.mean(aps)),
            "macro_mcc05": float(np.mean(mccs)),
            "per_taste_auprc": {TASTES[j]: aps[j] for j in range(5)},
            "per_taste_mcc05": {TASTES[j]: mccs[j] for j in range(5)},
        }

    # Exact 3-player Shapley weights: |S|! (3 - |S| - 1)! / 3! -> |S|=0: 1/3, |S|=1: 1/6, |S|=2: 1/3
    w_map = {0: 1.0 / 3.0, 1: 1.0 / 6.0, 2: 1.0 / 3.0}
    players = [(0, "ESM-2"), (1, "ChemBERTa-2"), (2, "PhysChem")]

    def shapley_for_val_fn(v_fn) -> Dict[str, float]:
        phi = {}
        for idx_p, pname in players:
            total = 0.0
            for bits in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]:
                if bits[idx_p] == 1:
                    continue
                s_size = sum(bits)
                with_p = list(bits)
                with_p[idx_p] = 1
                total += w_map[s_size] * (v_fn(tuple(with_p)) - v_fn(bits))
            phi[pname] = round(float(total), 5)
        return phi

    masks = {
        "all_cv_947": np.ones(len(y_train), dtype=bool),
        "short_le3": lengths <= 3,
        "medium_4_8": (lengths >= 4) & (lengths <= 8),
        "long_ge9": lengths >= 9,
    }
    out: Dict[str, Any] = {"coalitions": {}, "shapley_auprc": {}, "shapley_mcc05": {}, "per_taste_shapley_auprc": {}}
    all_mask = masks["all_cv_947"]
    v_all = {k: score_subset(coalition_probs.get(k), all_mask) for k in [(0, 0, 0)] + list(coalition_probs.keys())}
    out["coalitions"] = {str(k): {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in val.items()} for k, val in v_all.items()}

    for mname, mvec in masks.items():
        v_m = {k: score_subset(coalition_probs.get(k), mvec) for k in [(0, 0, 0)] + list(coalition_probs.keys())}
        out["shapley_auprc"][mname] = shapley_for_val_fn(lambda b: v_m[b]["macro_auprc"])
        out["shapley_mcc05"][mname] = shapley_for_val_fn(lambda b: v_m[b]["macro_mcc05"])

    for t in TASTES:
        out["per_taste_shapley_auprc"][t] = shapley_for_val_fn(lambda b: v_all[b]["per_taste_auprc"][t])
    return out


def finalize_ablations(results_root: Path, report_dir: Path, n_boot: int = 5000) -> None:
    abl_dir = results_root / "ablations"
    tr_df = pd.read_csv(PROJECT_ROOT / "datasets/train.csv")
    y_tr = tr_df[TASTES].values.astype(int)
    folds = tr_df["fold"].values.astype(int)
    cv_cl = tr_df["cv_cluster_id"].values
    lengths = tr_df["sequence"].str.len().values

    main_dir = results_root / "crossavor_concat"
    main_res = json.loads((main_dir / "cv_results.json").read_text(encoding="utf-8"))
    main_oof = np.load(main_dir / "oof_probs.npy").astype(np.float64)
    m_main = main_res["cv_5fold"]

    rng = np.random.default_rng(42)
    uniq_c = np.unique(cv_cl)
    c2idx = [np.where(cv_cl == c)[0] for c in uniq_c]
    boot_idx = [np.concatenate([c2idx[i] for i in rng.integers(0, len(uniq_c), size=len(uniq_c))]) for _ in range(n_boot)]

    def eval_pair(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        aps = np.empty(n_boot, dtype=np.float64)
        mcs = np.empty(n_boot, dtype=np.float64)
        p05 = (probs >= 0.50).astype(np.int8)
        for bi, idx in enumerate(boot_idx):
            yt = y_tr[idx]
            yp = probs[idx]
            pp = p05[idx]
            aps[bi] = np.mean([average_precision_score(yt[:, j], yp[:, j]) if len(np.unique(yt[:, j])) > 1 else yt[:, j].mean() for j in range(5)])
            mcs[bi] = np.mean([matthews_corrcoef(yt[:, j], pp[:, j]) if (len(np.unique(yt[:, j])) > 1 and len(np.unique(pp[:, j])) > 1) else 0.0 for j in range(5)])
        return aps, mcs

    main_ap_b, main_mc_b = eval_pair(main_oof)

    fusion_ablation_specs = [
        {"name": "crossavor_bilinear", "group": "D_Fusion_Mechanism", "label": "Low-Rank Bilinear Fusion (Optuna-tuned)"},
        {"name": "crossavor_gated", "group": "D_Fusion_Mechanism", "label": "Bidirectional Gated/FiLM Fusion (Optuna-tuned)"},
        {"name": "crossavor_cross_attn", "group": "D_Fusion_Mechanism", "label": "Token Cross-Attention Fusion (Optuna-tuned)"},
    ]

    rows = []
    completed_oofs: Dict[str, np.ndarray] = {"full": main_oof}
    for spec in list(ABLATION_SPECS) + fusion_ablation_specs:
        rpath = abl_dir / spec["name"] / "cv_results.json"
        if not rpath.exists():
            continue
        rec = json.loads(rpath.read_text(encoding="utf-8"))
        oof = np.load(abl_dir / spec["name"] / "oof_probs.npy").astype(np.float64)
        completed_oofs[spec["name"]] = oof
        if spec["name"].startswith("abl_"):
            recomputed = compute_5fold_metrics(oof, y_tr, folds)
            if rec.get("cv_5fold") != recomputed:
                rec["cv_5fold"] = recomputed
                rpath.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        ap_b, mc_b = eval_pair(oof)
        d_ap = ap_b - main_ap_b
        d_mc = mc_b - main_mc_b
        p_ap = float(2.0 * min(np.mean(d_ap <= 0), np.mean(d_ap >= 0)))
        p_mc = float(2.0 * min(np.mean(d_mc <= 0), np.mean(d_mc >= 0)))
        c5 = rec["cv_5fold"]
        n14 = rec["novel_folds14"]
        rows.append({
            "group": spec["group"],
            "experiment": spec["name"],
            "label": spec["label"],
            "n_params": rec["n_params"],
            "cv_macro_auprc": c5["macro_auprc"],
            "delta_cv_auprc": round(c5["macro_auprc"] - m_main["macro_auprc"], 4),
            "p_delta_auprc": round(p_ap, 4),
            "cv_macro_auroc": c5["macro_auroc"],
            "cv_macro_mcc05": c5["macro_mcc_thr05"],
            "delta_cv_mcc05": round(c5["macro_mcc_thr05"] - m_main["macro_mcc_thr05"], 4),
            "p_delta_mcc05": round(p_mc, 4),
            "novel_f14_auprc": n14["macro_auprc"],
            "novel_f14_mcc05": n14["macro_mcc_thr05"],
            "salty_cv_auprc": c5["per_taste_auprc"]["salty"],
            "salty_cv_mcc05": c5["per_taste_mcc_thr05"]["salty"],
        })

    df_sum = pd.DataFrame(rows)
    abl_dir.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(abl_dir / "ablation_summary.csv", index=False)

    coal_map = {
        (1, 0, 0): "abl_only_pep",
        (0, 1, 0): "abl_only_mol",
        (0, 0, 1): "abl_only_physchem",
        (1, 1, 0): "abl_pep_mol",
        (1, 0, 1): "abl_pep_physchem",
        (0, 1, 1): "abl_mol_physchem",
        (1, 1, 1): "full",
    }
    shap_res = None
    if all(v in completed_oofs for v in coal_map.values()):
        shap_res = _compute_retrained_shapley(
            {k: completed_oofs[v] for k, v in coal_map.items()}, y_tr, lengths
        )
        (abl_dir / "retrained_shapley_7coalition.json").write_text(json.dumps(shap_res, indent=2), encoding="utf-8")

    (abl_dir / "ablation_summary.json").write_text(
        json.dumps({"reference": {"experiment": "crossavor_concat", "cv_5fold": m_main}, "ablations": rows, "retrained_shapley": shap_res}, indent=2),
        encoding="utf-8",
    )

    md = [
        "# Crossavor (Concat) Controlled Ablation & 7-Coalition Modality Lattice Report",
        "",
        f"> **Reference Model:** Locked CV-selected champion `crossavor_concat` (`{main_res['n_params']:,}` params) — 5-Fold CV Macro-AUPRC **`{m_main['macro_auprc']:.4f}`**, Macro-AUROC **`{m_main['macro_auroc']:.4f}`**, Macro-MCC@0.50 **`{m_main['macro_mcc_thr05']:.4f}`** (Novel Folds 1–4 AUPRC `{main_res['novel_folds14']['macro_auprc']:.4f}`).",
        f"> **Protocol:** Every arm trained identically across 5 seeds × 5 folds on `datasets/train.csv` (*N* = 947; zero test access). Paired *p*-values computed via 477-CV-cluster bootstrap (*B* = {n_boot:,}).",
        "",
        "| Group | Ablation Arm | Params | CV AUPRC | Δ AUPRC (*p*) | CV AUROC | CV MCC@0.50 | Δ MCC@0.50 (*p*) | F1–4 AUPRC | Salty AP | Salty MCC |",
        "| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Reference | **`crossavor_concat` (Full Trimodal)** | {main_res['n_params']:,} | **{m_main['macro_auprc']:.4f}** | Ref | **{m_main['macro_auroc']:.4f}** | **{m_main['macro_mcc_thr05']:.4f}** | Ref | **{main_res['novel_folds14']['macro_auprc']:.4f}** | {m_main['per_taste_auprc']['salty']:.4f} | {m_main['per_taste_mcc_thr05']['salty']:.4f} |",
    ]
    for r in rows:
        md.append(
            f"| {r['group']} | `{r['experiment']}` ({r['label']}) | {r['n_params']:,} | "
            f"{r['cv_macro_auprc']:.4f} | {r['delta_cv_auprc']:+.4f} (p={r['p_delta_auprc']:.4f}) | "
            f"{r['cv_macro_auroc']:.4f} | {r['cv_macro_mcc05']:.4f} | "
            f"{r['delta_cv_mcc05']:+.4f} (p={r['p_delta_mcc05']:.4f}) | "
            f"{r['novel_f14_auprc']:.4f} | {r['salty_cv_auprc']:.4f} | {r['salty_cv_mcc05']:.4f} |"
        )
    if shap_res is not None:
        md.extend([
            "",
            "## Exact Retrained 7-Coalition Shapley Modality Attributions (CV Macro-AUPRC)",
            "",
            "| Scope | φ(ESM-2) | φ(ChemBERTa-2) | φ(PhysChem 130-d) |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for scope, vals in shap_res["shapley_auprc"].items():
            md.append(f"| `{scope}` | {vals['ESM-2']:+.4f} | {vals['ChemBERTa-2']:+.4f} | {vals['PhysChem']:+.4f} |")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "ablation_analysis_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[FINALIZED] Wrote {abl_dir / 'ablation_summary.csv'} and {report_dir / 'ablation_analysis_report.md'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 11-arm CV ablation runner on locked Crossavor (Concat).")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--arms", type=str, default="all", help="'all' or comma-separated arm names")
    parser.add_argument("--shard", type=str, default="", help="Optional 'k/m' round-robin shard (e.g., 0/2, 1/2)")
    parser.add_argument("--resume", action="store_true", help="Skip arms that already have cv_results.json")
    parser.add_argument("--finalize_only", action="store_true", help="Compile summary tables and Shapley only")
    parser.add_argument("--smoke_test", action="store_true", help="Fast 2-epoch 1-fold 1-seed check across selected arms")
    args = parser.parse_args()

    results_root = PROJECT_ROOT / "results"
    report_dir = PROJECT_ROOT / "report"
    out_dir = results_root / "ablations"

    if args.finalize_only:
        finalize_ablations(results_root, report_dir)
        return

    _verify_train_integrity(PROJECT_ROOT / "datasets")

    main_res = json.loads((results_root / "crossavor_concat/cv_results.json").read_text(encoding="utf-8"))
    base_hp = dict(main_res["best_hyperparameters"])
    seeds = list(main_res.get("final_seeds", [42, 142, 242, 342, 442]))

    if args.arms == "all":
        selected = list(ABLATION_SPECS)
    else:
        wanted = {s.strip() for s in args.arms.split(",") if s.strip()}
        selected = [s for s in ABLATION_SPECS if s["name"] in wanted]
        if not selected:
            raise SystemExit(f"No matching ablation arms found for --arms={args.arms}")

    if args.shard:
        k_s, m_s = args.shard.split("/")
        k_i, m_i = int(k_s), int(m_s)
        selected = [s for idx, s in enumerate(selected) if idx % m_i == k_i]

    print(f"Running {len(selected)} ablation arm(s) on {args.device} (smoke={args.smoke_test}, resume={args.resume})...", flush=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and os.environ.get("GSUB_VRAM_GB_PER_GPU"):
        try:
            dev_idx = device.index if device.index is not None else 0
            vram_gb = float(os.environ["GSUB_VRAM_GB_PER_GPU"])
            total_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024.0 ** 3)
            frac = min(0.95, max(0.05, (vram_gb - 0.5) / max(total_gb, 1.0)))
            torch.cuda.set_per_process_memory_fraction(frac, device=dev_idx)
        except Exception:
            pass

    tr_df = pd.read_csv(PROJECT_ROOT / "datasets/train.csv")
    y_train = tr_df[TASTES].values.astype(int)
    folds = tr_df["fold"].values.astype(int)
    cv_clusters = tr_df["cv_cluster_id"].values
    seqs_tr = tr_df["sequence"].astype(str).tolist()

    feat, _ = load_crossavor_features(
        PROJECT_ROOT / "features", load_test=False, need_tokens=False, need_tyche=True,
        need_tyche_tokens=False, need_lora_prefixes=True, need_tyche_prefixes=True,
    )
    X_conv130, cont130, bin130 = build_conventional_130d_matrix(feat["bio16_train"], seqs_tr)
    X_conv104, cont104, bin104 = build_conventional_104d_matrix(feat["bio16_train"])

    shared = {
        "pep_prefix": torch.tensor(feat["pep_prefix_train"], dtype=torch.float32, device=device),
        "pep_prefix_mask": torch.tensor(feat["pep_prefix_mask_train"], dtype=torch.int8, device=device),
        "mol_prefix": torch.tensor(feat["mol_prefix_train"], dtype=torch.float16, device=device),
        "mol_prefix_mask": torch.tensor(feat["mol_prefix_mask_train"], dtype=torch.int8, device=device),
        "mol_tyche_prefix_cpu": torch.from_numpy(feat["mol_tyche_prefix_train"]),
        "mol_tyche_prefix_mask_cpu": torch.from_numpy(feat["mol_tyche_prefix_mask_train"]),
        "len_feat": torch.tensor(feat["len_train"], dtype=torch.float32, device=device),
    }

    for spec in selected:
        if args.resume and not args.smoke_test and (out_dir / spec["name"] / "cv_results.json").exists():
            print(f"  [SKIP] {spec['name']} (already completed)", flush=True)
            continue
        run_single_ablation(
            spec=spec, base_hp=base_hp, shared=shared,
            X_conv130=X_conv130, cont130=cont130, bin130=bin130,
            X_conv104=X_conv104, cont104=cont104, bin104=bin104,
            y_train=y_train, folds=folds, cv_clusters=cv_clusters,
            device=device, seeds=seeds, out_dir=out_dir, smoke_test=args.smoke_test,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not args.smoke_test and not args.shard:
        finalize_ablations(results_root, report_dir)


if __name__ == "__main__":
    main()
