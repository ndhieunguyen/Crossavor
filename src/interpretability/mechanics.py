"""
src/interpretability/mechanics.py
Architectural Mechanics, Causal Interventions, Null Retrain & Claims Ledger
Provides:
  1. `run_modality_attribution_and_shapley`:
       Confirmatory 8-coalition modality Shapley decomposition from retrained
       ablation arms (`abl_only_pep`, `abl_only_mol`, `abl_only_physchem`,
       `abl_pep_mol`, `abl_pep_physchem`, `abl_mol_physchem`, `crossavor_concat`
       + empty baseline) or exact on-manifold marginal permutation.
  2. `run_label_permutation_null`:
       Isolated 3-run label-permutation retrain null writing strictly under
       `<results_root>/interpretability/label_perm_null/` (never modifying
       trained checkpoints).
  3. `run_representation_geometry_audit`:
       Per-checkpoint homology-grouped 5-fold linear probes & cosine k-NN purity,
       per-checkpoint 5x5 orthogonal TasteHead Debiased HSIC Linear CKA, and
       permutation-invariant ensemble pairwise cosine UMAP coordinates.
  4. `run_terminal_chemistry_counterfactuals`:
       Exact PDB-atom C-terminal amidation (`-COOH -> -CONH2`) and N-terminal
       acetylation (`-NH2 -> -NHCOCH3`) counterfactuals (both ChemBERTa-only and
       ChemBERTa + RDKit-20 updated).
  5. `run_cross_stream_perturbation_consistency`:
       Directional agreement of single-stream input perturbations across
       ESM-2, ChemBERTa-2, and Split-PLR 130-d on locked Crossavor checkpoints.
  6. `run_architecture_mechanics_audit`:
       LengthGate trajectory, per-taste PLRSkip reliance & effective skip-to-trunk
       norm ratio, Split-PLR learned frequency spectrum, and 10-view Tyche TTA audit.
  7. `build_claims_ledger`:
       Automated 5-status Claims Ledger synthesizing OOF and Held-Out Test
       evidence without hardcoded numbers.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import MDS
from sklearn.metrics import average_precision_score, matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.features.rich_chem import extract_rich_chem_88
from src.interpretability.core import (
    AA_LIST,
    PROJECT_ROOT,
    LiveMultimodalEncoder,
    cluster_bootstrap_mean,
    forward_ckpt_tensor,
    get_conv_cols_and_groups,
    length_bin_label,
    load_crossavor_ensemble,
    load_split_data,
    resolve_model_dir,
    safe_logit,
    scale_bio16_for_ckpt,
    score_crossavor_bundle,
)
from src.models.crossavor import CrossavorModel, PeriodicNumericalEncoder, TASTES
from src.models.crossavor_splitplr import (
    CONV130_COLS,
    CrossavorSplitPLRModel,
    SplitPLREncoder,
    WeightedCalibratedMultiTasteLoss,
)
from src.training.engine import _resolve_la_tau_vec, build_warmup_cosine_scheduler


COALITION_ARM_MAP: Dict[Tuple[str, ...], Optional[Tuple[str, ...]]] = {
    (): None,
    ("ESM2",): ("abl_only_pep", "abl_pep_only"),
    ("ChemBERTa",): ("abl_only_mol", "abl_mol_only"),
    ("Bio16",): ("abl_only_physchem", "abl_bio_only"),
    ("ChemBERTa", "ESM2"): ("abl_pep_mol", "abl_no_bio"),
    ("Bio16", "ESM2"): ("abl_pep_physchem", "abl_no_mol"),
    ("Bio16", "ChemBERTa"): ("abl_mol_physchem", "abl_no_pep"),
    ("Bio16", "ChemBERTa", "ESM2"): ("crossavor_main",),
}


def _load_or_score_arm_probs(
    arm_candidates: Sequence[str],
    split_data: Dict[str, Any],
    results_dir: Path,
    device: torch.device,
    main_model_name: str = "auto",
) -> Optional[np.ndarray]:
    arm_dir: Optional[Path] = None
    for arm_name in arm_candidates:
        if arm_name == "crossavor_main":
            try:
                _, arm_dir = resolve_model_dir(results_dir, main_model_name)
                break
            except FileNotFoundError:
                continue
        cand = results_dir / "ablations" / arm_name
        if cand.exists():
            arm_dir = cand
            break
    if arm_dir is None or not arm_dir.exists():
        return None
    split = split_data["split"]
    prob_path = arm_dir / ("oof_probs.npy" if split == "oof" else "test_probs.npy")
    if prob_path.exists():
        arr = np.load(prob_path).astype(np.float32)
        if len(arr) == len(split_data["y"]):
            return arr
    csv_path = arm_dir / ("oof_predictions.csv" if split == "oof" else "test_predictions.csv")
    if csv_path.exists():
        df_p = pd.read_csv(csv_path)
        pcols = [f"prob_{t}" for t in TASTES]
        if "peptide_id" in df_p.columns and all(c in df_p.columns for c in pcols):
            df_p = df_p.set_index("peptide_id").loc[split_data["peptide_ids"]].reset_index()
            return df_p[pcols].values.astype(np.float32)
    ckpt_dir = arm_dir / "checkpoints"
    if ckpt_dir.exists() and list(ckpt_dir.glob("*.pt")):
        ckpts = load_crossavor_ensemble(arm_dir, device=device)
        return score_crossavor_bundle(
            ckpts,
            split_data,
            folds=split_data["folds"],
            fold_matched=(split == "oof"),
        )["probs"]
    return None


def _score_marginal_coalition_probs(
    loaded_ckpts: Sequence[Dict[str, Any]],
    split_data: Dict[str, Any],
    present_players: Tuple[str, ...],
    n_repeats: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """
    On-manifold marginal coalition scoring on locked Crossavor ensemble:
    keeps modalities in `present_players` intact and randomly permutes absent modalities
    across peptides (preserving exact marginal distributions with zero OOD zero-masking).
    Note: `len_feat` is kept fixed whenever ESM-2 or ChemBERTa is present (length is
    already observable from sequence/SMILES) and permuted only in the empty coalition.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    folds = split_data["folds"]
    n = len(split_data["y"])
    present_set = set(present_players)
    if present_set == {"ESM2", "ChemBERTa", "Bio16"}:
        return score_crossavor_bundle(loaded_ckpts, split_data, folds=folds, fold_matched=fold_matched)["probs"]

    coal_idx = sorted(COALITION_ARM_MAP.keys()).index(tuple(sorted(present_players)))
    rng = np.random.default_rng(seed + 1009 * (coal_idx + 1))
    accum = np.zeros((n, len(TASTES)), dtype=np.float64)
    for _ in range(n_repeats):
        ov: Dict[str, Optional[np.ndarray]] = {}
        if "ESM2" not in present_set:
            p_perm = rng.permutation(n)
            for k in ("pep", "pep_tokens", "pep_mask", "pep_prefix", "pep_prefix_mask"):
                if split_data.get(k) is not None:
                    ov[k] = split_data[k][p_perm]
        if "ChemBERTa" not in present_set:
            m_perm = rng.permutation(n)
            for k in (
                "mol", "mol_tokens", "mol_mask", "mol_prefix", "mol_prefix_mask",
                "mol_tyche", "mol_tyche_tokens", "mol_tyche_mask",
                "mol_tyche_prefix", "mol_tyche_prefix_mask",
            ):
                if split_data.get(k) is not None:
                    ov[k] = split_data[k][m_perm]
        if "Bio16" not in present_set:
            b_perm = rng.permutation(n)
            ov["bio16"] = split_data["bio16"][b_perm]
            if not present_set and split_data.get("len_feat") is not None:
                ov["len_feat"] = split_data["len_feat"][b_perm]
        accum += score_crossavor_bundle(
            loaded_ckpts, split_data, folds=folds, fold_matched=fold_matched, overrides=ov
        )["probs"]
    return (accum / float(n_repeats)).astype(np.float32)


def run_modality_attribution_and_shapley(
    split_data: Dict[str, Any],
    results_dir: Path,
    device: torch.device,
    loaded_ckpts: Optional[Sequence[Dict[str, Any]]] = None,
    main_model_name: str = "auto",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Exact 3-player Shapley decomposition over {ESM2, ChemBERTa, Split-PLR 130-d}.
    Uses retrained 8-coalition ablation arms when present; otherwise computes
    exact on-manifold marginal-permutation 8-coalition Shapley directly on the
    locked Crossavor ensemble (zero OOD zero-masking).
    """
    split = split_data["split"]
    y = split_data["y"]
    players = ["ESM2", "ChemBERTa", "Bio16"]
    n_players = len(players)

    coal_ap: Dict[Tuple[str, ...], np.ndarray] = {}
    coal_probs: Dict[Tuple[str, ...], np.ndarray] = {}
    missing_arms: List[str] = []

    for coal, arm_cands in COALITION_ARM_MAP.items():
        if arm_cands is None:
            prev = y.mean(axis=0).astype(np.float64)
            coal_ap[coal] = prev
            coal_probs[coal] = np.tile(prev[None, :], (len(y), 1)).astype(np.float32)
            continue
        probs = _load_or_score_arm_probs(arm_cands, split_data, results_dir, device, main_model_name=main_model_name)
        if probs is None:
            missing_arms.append(arm_cands[0])
            continue
        coal_probs[coal] = probs
        coal_ap[coal] = np.array([
            float(average_precision_score(y[:, j], probs[:, j])) if len(np.unique(y[:, j])) > 1 else float(y[:, j].mean())
            for j in range(len(TASTES))
        ], dtype=np.float64)

    shapley_method = "retrained_ablations"
    if missing_arms:
        if loaded_ckpts is None:
            try:
                _, mdir = resolve_model_dir(results_dir, main_model_name)
                loaded_ckpts = load_crossavor_ensemble(mdir, device=device)
            except FileNotFoundError:
                return {
                    "split": split,
                    "status": "incomplete_ablation_suite",
                    "missing_arms": sorted(missing_arms),
                }
        shapley_method = "on_manifold_marginal_permutation"
        coal_ap = {}
        coal_probs = {}
        for coal in COALITION_ARM_MAP.keys():
            if not coal:
                prev = y.mean(axis=0).astype(np.float64)
                coal_ap[coal] = prev
                empty_p = _score_marginal_coalition_probs(loaded_ckpts, split_data, (), n_repeats=8, seed=seed)
                coal_probs[coal] = np.tile(empty_p.mean(axis=0, keepdims=True), (len(y), 1)).astype(np.float32)
                continue
            probs = _score_marginal_coalition_probs(loaded_ckpts, split_data, coal, n_repeats=8, seed=seed)
            coal_probs[coal] = probs
            coal_ap[coal] = np.array([
                float(average_precision_score(y[:, j], probs[:, j])) if len(np.unique(y[:, j])) > 1 else float(y[:, j].mean())
                for j in range(len(TASTES))
            ], dtype=np.float64)
    else:
        # Align empty coalition logit baseline with retrained full-model mean logit (avoid raw-prevalence offset)
        full_mean_p = coal_probs[("Bio16", "ChemBERTa", "ESM2")].mean(axis=0, keepdims=True)
        coal_probs[()] = np.tile(full_mean_p, (len(y), 1)).astype(np.float32)

    shapley_per_taste: Dict[str, Dict[str, float]] = {t: {} for t in TASTES}
    shapley_macro: Dict[str, float] = {}
    per_peptide_abs_logit: Dict[str, Dict[str, float]] = {t: {} for t in TASTES}
    coal_logits = {c: safe_logit(p) for c, p in coal_probs.items()}

    for player in players:
        phi_ap = np.zeros(len(TASTES), dtype=np.float64)
        phi_lg = np.zeros((len(y), len(TASTES)), dtype=np.float64)
        others = [q for q in players if q != player]
        for mask in range(1 << len(others)):
            sub = tuple(sorted(others[b] for b in range(len(others)) if (mask >> b) & 1))
            sub_p = tuple(sorted(list(sub) + [player]))
            s_sz = len(sub)
            weight = math.factorial(s_sz) * math.factorial(n_players - s_sz - 1) / math.factorial(n_players)
            phi_ap += weight * (coal_ap[sub_p] - coal_ap[sub])
            phi_lg += weight * (coal_logits[sub_p] - coal_logits[sub])
        for j, t in enumerate(TASTES):
            shapley_per_taste[t][player] = round(float(phi_ap[j]), 5)
            per_peptide_abs_logit[t][player] = round(float(np.mean(np.abs(phi_lg[:, j]))), 5)
        shapley_macro[player] = round(float(phi_ap.mean()), 5)

    # Pairwise super-additivity / synergy index: v({a,b}) - v({a}) - v({b}) + v({})
    synergy_macro: Dict[str, float] = {}
    for idx_a in range(len(players)):
        for idx_b in range(idx_a + 1, len(players)):
            pa, pb = players[idx_a], players[idx_b]
            pair_key = tuple(sorted([pa, pb]))
            val = float(
                coal_ap[pair_key].mean()
                - coal_ap[(pa,)].mean()
                - coal_ap[(pb,)].mean()
                + coal_ap[()].mean()
            )
            synergy_macro[f"{pa}+{pb}"] = round(val, 5)

    full_macro = float(coal_ap[("Bio16", "ChemBERTa", "ESM2")].mean())
    empty_macro = float(coal_ap[()].mean())
    eff_err = abs(sum(shapley_macro.values()) - (full_macro - empty_macro))
    d_bio = int(split_data["bio16"].shape[1])
    conv_lbl = "Split-PLR" if d_bio >= 130 else ("Rich104" if d_bio >= 104 else "Bio16")

    return {
        "split": split,
        "status": "complete",
        "shapley_method": shapley_method,
        "conventional_label": conv_lbl,
        "coalition_auprc": {
            ("+".join(c) if c else "Empty(Prevalence)"): {
                **{TASTES[j]: round(float(vals[j]), 5) for j in range(len(TASTES))},
                "macro": round(float(vals.mean()), 5),
            }
            for c, vals in coal_ap.items()
        },
        "shapley_auprc_per_taste": shapley_per_taste,
        "shapley_auprc_macro": shapley_macro,
        "pairwise_synergy_macro": synergy_macro,
        "per_peptide_mean_abs_logit_shapley": per_peptide_abs_logit,
        "efficiency_axiom_abs_err": round(float(eff_err), 8),
    }


def run_label_permutation_null(
    loaded_ckpts: Sequence[Dict[str, Any]],
    results_dir: Path,
    device: torch.device,
    project_root: Path = PROJECT_ROOT,
    n_runs: int = 3,
    base_seed: int = 9001,
) -> Dict[str, Any]:
    """
    Retrain `n_runs` Crossavor instances with identical locked hyperparameters
    on row-permuted `y_train`, saving checkpoints strictly into
    `<results_dir>/interpretability/label_perm_null/`.
    """
    out_dir = results_dir / "interpretability" / "label_perm_null"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_data = load_split_data("oof", project_root=project_root, verify_integrity=False)
    te_data = load_split_data("test", project_root=project_root, verify_integrity=False)

    y_tr = tr_data["y"].astype(np.float32)
    y_te = te_data["y"].astype(int)

    cfg = dict(loaded_ckpts[0]["config"])
    dims = dict(loaded_ckpts[0]["dims"])
    bio_dim = int(dims["bio_dim"])
    len_dim = int(dims.get("len_dim", 4))
    is_split_plr = bool(loaded_ckpts[0].get("is_split_plr", False))
    if is_split_plr:
        cont_idx = list(loaded_ckpts[0]["cont_idx"])
        bin_idx = list(loaded_ckpts[0]["bin_idx"])
        sc = StandardScaler().fit(tr_data["bio16"][:, cont_idx])
        b_tr_s = tr_data["bio16"][:, :bio_dim].copy().astype(np.float32)
        b_te_s = te_data["bio16"][:, :bio_dim].copy().astype(np.float32)
        b_tr_s[:, cont_idx] = np.clip(sc.transform(b_tr_s[:, cont_idx]), -8.0, 8.0)
        b_te_s[:, cont_idx] = np.clip(sc.transform(b_te_s[:, cont_idx]), -8.0, 8.0)
    else:
        cont_idx, bin_idx = list(range(bio_dim)), []
        sc = StandardScaler().fit(tr_data["bio16"][:, :bio_dim])
        b_tr_s = np.clip(sc.transform(tr_data["bio16"][:, :bio_dim]), -8.0, 8.0).astype(np.float32)
        b_te_s = np.clip(sc.transform(te_data["bio16"][:, :bio_dim]), -8.0, 8.0).astype(np.float32)

    epochs = int(cfg.get("epochs", 45))
    batch_size = int(cfg.get("batch_size", 16))
    lr = float(cfg.get("lr", 1e-4))
    wd = float(cfg.get("weight_decay", 1e-3))
    ortho_lambda = float(cfg.get("ortho_lambda", 0.0))
    use_swa = bool(cfg.get("use_swa", True))
    swa_start = max(1, int(epochs * 0.72))

    def _build_fwd_kw(model: Any, data: Dict[str, Any], b_s: np.ndarray, idx: np.ndarray) -> Dict[str, Any]:
        if isinstance(model, CrossavorSplitPLRModel):
            return {
                "pep_prefix": torch.tensor(data["pep_prefix"][idx], dtype=torch.float32, device=device),
                "pep_mask": torch.tensor(data["pep_prefix_mask"][idx], dtype=torch.int8, device=device),
                "mol_prefix": torch.tensor(data["mol_prefix"][idx], dtype=torch.float16, device=device),
                "mol_mask": torch.tensor(data["mol_prefix_mask"][idx], dtype=torch.int8, device=device),
                "conv_emb": torch.tensor(b_s[idx], dtype=torch.float32, device=device),
                "len_feat": torch.tensor(data["len_feat"][idx], dtype=torch.float32, device=device),
            }
        kw: Dict[str, Any] = {
            "bio16_emb": torch.tensor(b_s[idx], dtype=torch.float32, device=device),
            "len_feat": torch.tensor(data["len_feat"][idx], dtype=torch.float32, device=device) if data.get("len_feat") is not None else None,
        }
        if model.use_pep:
            if model.use_pep_lora:
                kw["pep_prefix"] = torch.tensor(data["pep_prefix"][idx], dtype=torch.float32, device=device)
                kw["pep_mask"] = torch.tensor(data["pep_prefix_mask"][idx], dtype=torch.int8, device=device)
            elif model.uses_tokens:
                kw["pep_tokens"] = torch.tensor(data["pep_tokens"][idx], dtype=torch.float32, device=device)
                kw["pep_mask"] = torch.tensor(data["pep_mask"][idx], dtype=torch.int8, device=device)
            else:
                kw["pep_emb"] = torch.tensor(data["pep"][idx], dtype=torch.float32, device=device)
        if model.use_mol:
            if model.use_mol_lora:
                kw["mol_prefix"] = torch.tensor(data["mol_prefix"][idx], dtype=torch.float16, device=device)
                kw["mol_mask"] = torch.tensor(data["mol_prefix_mask"][idx], dtype=torch.int8, device=device)
            elif model.uses_tokens:
                kw["mol_tokens"] = torch.tensor(data["mol_tokens"][idx], dtype=torch.float16, device=device)
                kw["mol_mask"] = torch.tensor(data["mol_mask"][idx], dtype=torch.int8, device=device)
            else:
                kw["mol_emb"] = torch.tensor(data["mol"][idx], dtype=torch.float32, device=device)
                if model.tyche_mode != "canonical" and data.get("mol_tyche") is not None:
                    kw["mol_tyche_emb"] = torch.tensor(data["mol_tyche"][idx], dtype=torch.float32, device=device)
        return kw

    runs: List[Dict[str, Any]] = []
    ckpt_files: List[str] = []

    for run_idx in range(n_runs):
        r_seed = base_seed + run_idx * 41
        rng = np.random.default_rng(r_seed)
        torch.manual_seed(r_seed)
        np.random.seed(r_seed)

        y_perm = y_tr[rng.permutation(len(y_tr))]
        if is_split_plr:
            model = CrossavorSplitPLRModel(
                hp=cfg, cont_idx=cont_idx, bin_idx=bin_idx,
                pep_dim=int(dims["pep_dim"]), mol_dim=int(dims["mol_dim"]), len_dim=len_dim,
            ).to(device)
            lora_lr = lr * float(cfg.get("lora_lr_mult", 0.35))
            gate_lr = lr * float(cfg.get("gate_lr_mult", 3.0))
            param_groups: List[Dict[str, Any]] = []
            other_ps = model.other_trainable_parameters()
            gate_ps = model.gate_parameters()
            lora_ps = model.lora_parameters()
            if other_ps:
                param_groups.append({"params": other_ps, "lr": lr, "weight_decay": wd})
            if gate_ps:
                param_groups.append({"params": gate_ps, "lr": gate_lr, "weight_decay": 0.0})
            if lora_ps:
                param_groups.append({"params": lora_ps, "lr": lora_lr, "weight_decay": wd})
            opt = torch.optim.AdamW(param_groups)
            taste_w = [
                1.0, 1.0,
                float(cfg.get("w_sweet", 1.0)),
                float(cfg.get("w_sour", 1.0)),
                float(cfg.get("w_salty", 1.0)),
            ]
            pos_counts_t = torch.tensor(y_perm.sum(axis=0), dtype=torch.float32)
            loss_fn: Any = WeightedCalibratedMultiTasteLoss(
                loss_type=str(cfg.get("loss_type", "la_bce")),
                pos_counts=pos_counts_t,
                n_samples=int(len(y_perm)),
                la_tau=float(cfg.get("la_tau", 0.7)),
                la_tau_vec=_resolve_la_tau_vec(cfg),
                taste_weights=taste_w,
                neg_smooth=float(cfg.get("neg_smooth", 0.0)),
                rank_lambda=float(cfg.get("rank_lambda", 0.0)),
                rank_beta=float(cfg.get("rank_beta", 1.5)),
                soft_mcc_lambda=float(cfg.get("soft_mcc_lambda", 0.0)),
            ).to(device)
        else:
            model = CrossavorModel(
                config=cfg,
                pep_dim=int(dims["pep_dim"]),
                mol_dim=int(dims["mol_dim"]),
                bio_dim=bio_dim,
                len_dim=len_dim,
            ).to(device)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
            loss_fn = nn.BCEWithLogitsLoss()

        n_tr = len(y_perm)
        steps_per_ep = max(1, math.ceil(n_tr / batch_size))
        sched = build_warmup_cosine_scheduler(
            opt, total_steps=epochs * steps_per_ep, base_lr=lr, warmup_frac=0.10
        )
        swa_state: Optional[Dict[str, torch.Tensor]] = None
        swa_n = 0

        model.train()
        for ep in range(epochs):
            perm_idx = rng.permutation(n_tr)
            for s in range(0, n_tr, batch_size):
                idx = perm_idx[s : s + batch_size]
                opt.zero_grad(set_to_none=True)
                logits = model(**_build_fwd_kw(model, tr_data, b_tr_s, idx))
                loss = loss_fn(logits, torch.tensor(y_perm[idx], device=device))
                if ortho_lambda > 0.0 and hasattr(model, "get_ortho_loss"):
                    loss = loss + ortho_lambda * model.get_ortho_loss()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            if use_swa and (ep + 1) >= swa_start:
                if swa_state is None:
                    swa_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        swa_state[k].add_(v.detach().float())
                swa_n += 1

        if swa_state is not None and swa_n > 0:
            avg_sd = {k: (v / float(swa_n)).to(dtype=model.state_dict()[k].dtype) for k, v in swa_state.items()}
            model.load_state_dict(avg_sd)

        model.eval()
        te_idx_all = np.arange(len(y_te))
        te_lg_parts = []
        with torch.no_grad():
            for s in range(0, len(y_te), 64):
                te_lg_parts.append(model(**_build_fwd_kw(model, te_data, b_te_s, te_idx_all[s : s + 64])).cpu().numpy())
        te_lg = np.vstack(te_lg_parts)
        te_pr = 1.0 / (1.0 + np.exp(-np.clip(te_lg, -40.0, 40.0)))
        per_t = {
            TASTES[j]: round(float(average_precision_score(y_te[:, j], te_pr[:, j])), 4)
            for j in range(len(TASTES))
        }
        macro_ap = round(float(np.mean(list(per_t.values()))), 4)

        ck_path = out_dir / f"seed{run_idx}_fold0.pt"
        if is_split_plr:
            torch.save({
                "model_state_dict": model.state_dict(),
                "hp": cfg,
                "config": cfg,
                "dims": dims,
                "cont_idx": cont_idx,
                "bin_idx": bin_idx,
                "fold": 0,
                "seed_idx": run_idx,
                "seed": r_seed,
                "sc_cont_mean": sc.mean_.astype(np.float32),
                "sc_cont_scale": sc.scale_.astype(np.float32),
            }, ck_path)
        else:
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": cfg,
                "dims": dims,
                "fold": 0,
                "seed_idx": run_idx,
                "seed": r_seed,
                "sc16_mean": sc.mean_.astype(np.float32),
                "sc16_scale": sc.scale_.astype(np.float32),
            }, ck_path)
        ckpt_files.append(ck_path.name)
        runs.append({"run": run_idx, "seed": r_seed, "test_macro_auprc": macro_ap, "per_taste_auprc": per_t})

    prev_macro = round(float(y_te.mean(axis=0).mean()), 4)
    mean_null = round(float(np.mean([r["test_macro_auprc"] for r in runs])), 4)
    return {
        "n_runs": n_runs,
        "null_dir": str(out_dir.relative_to(project_root)) if out_dir.is_relative_to(project_root) else str(out_dir),
        "test_prevalence_macro": prev_macro,
        "mean_null_test_macro_auprc": mean_null,
        "collapsed_to_chance": bool(mean_null < prev_macro + 0.12),
        "runs": runs,
        "checkpoint_files": ckpt_files,
    }


def _debiased_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Song et al. / Kornblith et al. unbiased HSIC Linear CKA estimator."""
    n = x.shape[0]
    if n < 4:
        return float("nan")
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    k = xc @ xc.T
    l = yc @ yc.T
    np.fill_diagonal(k, 0.0)
    np.fill_diagonal(l, 0.0)

    def _hsic1(a: np.ndarray, b: np.ndarray) -> float:
        t1 = float(np.sum(a * b))
        t2 = float(a.sum() * b.sum()) / ((n - 1) * (n - 2))
        t3 = 2.0 * float(np.sum(a.sum(axis=1) * b.sum(axis=1))) / (n - 2)
        return (t1 + t2 - t3) / (n * (n - 3))

    h_xy = _hsic1(k, l)
    h_xx = _hsic1(k, k)
    h_yy = _hsic1(l, l)
    if h_xx <= 1e-12 or h_yy <= 1e-12:
        return 0.0
    return float(np.clip(h_xy / math.sqrt(h_xx * h_yy), -1.0, 1.0))


def _linear_probe_auprc(
    h: np.ndarray,
    y: np.ndarray,
    clusters: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for j, t in enumerate(TASTES):
        yj = y[:, j]
        if int(yj.sum()) < 5 or int((1 - yj).sum()) < 5:
            out[t] = None
            continue
        oof = np.zeros(len(yj), dtype=np.float64)
        if clusters is not None and len(np.unique(clusters)) >= 5:
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + j).split(h, yj, groups=clusters)
        else:
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + j).split(h, yj)
        for tr, va in splitter:
            if len(np.unique(yj[tr])) < 2:
                oof[va] = float(yj[tr].mean())
                continue
            sc = StandardScaler().fit(h[tr])
            clf = LogisticRegression(C=0.2, max_iter=1000, random_state=seed)
            clf.fit(sc.transform(h[tr]), yj[tr])
            oof[va] = clf.predict_proba(sc.transform(h[va]))[:, 1]
        out[t] = round(float(average_precision_score(yj, oof)), 4)
    return out


def _knn_cosine_auprc(
    h: np.ndarray,
    y: np.ndarray,
    clusters: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for j, t in enumerate(TASTES):
        yj = y[:, j]
        if int(yj.sum()) < 5 or int((1 - yj).sum()) < 5:
            out[t] = None
            continue
        oof_p = np.zeros(len(yj), dtype=np.float64)
        if clusters is not None and len(np.unique(clusters)) >= 5:
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + j).split(h, yj, groups=clusters)
        else:
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + j).split(h, yj)
        for tr, va in splitter:
            if len(np.unique(yj[tr])) < 2:
                oof_p[va] = float(yj[tr].mean())
                continue
            sc = StandardScaler().fit(h[tr])
            knn = KNeighborsClassifier(n_neighbors=min(9, len(tr) - 1), metric="cosine")
            knn.fit(sc.transform(h[tr]), yj[tr])
            oof_p[va] = knn.predict_proba(sc.transform(h[va]))[:, 1]
        out[t] = round(float(average_precision_score(yj, oof_p)), 4)
    return out


@torch.no_grad()
def _extract_per_ckpt_trunk_and_heads(
    loaded_ckpts: Sequence[Dict[str, Any]],
    split_data: Dict[str, Any],
    batch_size: int = 128,
) -> Tuple[List[np.ndarray], List[List[np.ndarray]]]:
    """Extract per-checkpoint (z_shared, h_heads) without averaging unaligned hidden neurons across checkpoints."""
    if loaded_ckpts[0]["model"].shared_heads is None or loaded_ckpts[0]["model"].trunk is None:
        return [], []
    n = len(split_data["y"])
    device = loaded_ckpts[0]["sc16_mean_t"].device

    def _opt(key: str, s: int, e: int, dtype: torch.dtype) -> Optional[torch.Tensor]:
        arr = split_data.get(key)
        return torch.tensor(arr[s:e], dtype=dtype, device=device) if arr is not None else None

    z_all: List[np.ndarray] = []
    h_all: List[List[np.ndarray]] = []
    for ck in loaded_ckpts:
        z_parts: List[np.ndarray] = []
        h_parts: List[List[np.ndarray]] = [[] for _ in range(len(TASTES))]
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            _ = forward_ckpt_tensor(
                ck,
                pep_t=torch.tensor(split_data["pep"][s:e], dtype=torch.float32, device=device),
                mol_t=torch.tensor(split_data["mol"][s:e], dtype=torch.float32, device=device),
                bio_raw_t=torch.tensor(split_data["bio16"][s:e], dtype=torch.float32, device=device),
                len_t=_opt("len_feat", s, e, torch.float32),
                pep_tok_t=_opt("pep_tokens", s, e, torch.float32),
                pep_msk_t=_opt("pep_mask", s, e, torch.int8),
                mol_tok_t=_opt("mol_tokens", s, e, torch.float16),
                mol_msk_t=_opt("mol_mask", s, e, torch.int8),
                pep_pre_t=_opt("pep_prefix", s, e, torch.float32),
                pep_pmsk_t=_opt("pep_prefix_mask", s, e, torch.int8),
                mol_pre_t=_opt("mol_prefix", s, e, torch.float16),
                mol_pmsk_t=_opt("mol_prefix_mask", s, e, torch.int8),
                mol_tyche_t=_opt("mol_tyche", s, e, torch.float32),
            )
            z_cur = getattr(ck["model"], "last_shared_z", None)
            hids = ck["model"].shared_heads.last_hiddens
            if z_cur is not None and hids is not None:
                z_parts.append(z_cur.detach().cpu().numpy())
                for j in range(len(TASTES)):
                    h_parts[j].append(hids[j].detach().cpu().numpy())
        if z_parts:
            z_all.append(np.vstack(z_parts))
            h_all.append([np.vstack(h_parts[j]) for j in range(len(TASTES))])

    return z_all, h_all


def run_representation_geometry_audit(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    results_dir: Optional[Path] = None,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Permutation-invariant representation geometry audit for Crossavor:
      - Per-checkpoint 5-fold homology-grouped linear probe AUPRC (mean across ckpts)
      - Per-checkpoint 5x5 pairwise orthogonal TasteHead Debiased Linear CKA (mean +/- SD)
      - Permutation-invariant mean pairwise cosine distance matrix -> 2D UMAP/MDS embedding
      - Per-checkpoint 5-fold homology-grouped cosine k-NN purity (mean across ckpts)
    """
    _ = (results_dir, device)
    y = split_data["y"]
    clusters = split_data["clusters"]
    folds = split_data["folds"]
    fold_matched = split_data["split"] == "oof"

    z_all, h_all = _extract_per_ckpt_trunk_and_heads(loaded_ckpts, split_data)
    if not z_all:
        return {"split": split_data["split"], "status": "no_trunk_representations"}

    # For OOF, evaluate each checkpoint strictly on its own held-out validation fold; for test, all samples
    cka_mats: List[np.ndarray] = []
    probes_sh_list: List[Dict[str, Optional[float]]] = []
    probes_hd_list: List[Dict[str, Optional[float]]] = []
    knn_list: List[Dict[str, Optional[float]]] = []

    n = len(y)
    dist_sum = np.zeros((n, n), dtype=np.float64)
    dist_cnt = np.zeros((n, n), dtype=np.float64)

    for ci, ck in enumerate(loaded_ckpts):
        if ci >= len(z_all):
            break
        if fold_matched and folds is not None:
            idx = np.where(folds == int(ck["fold"]))[0]
        else:
            idx = np.arange(n)
        if len(idx) < 10:
            continue
        z_c = z_all[ci][idx]
        h_c = [h_all[ci][j][idx] for j in range(len(TASTES))]
        y_c = y[idx]
        cl_c = clusters[idx]

        cm = np.ones((len(TASTES), len(TASTES)), dtype=np.float64)
        for i in range(len(TASTES)):
            for j in range(i + 1, len(TASTES)):
                val = _debiased_linear_cka(h_c[i], h_c[j])
                cm[i, j] = cm[j, i] = val
        cka_mats.append(cm)

        probes_sh_list.append(_linear_probe_auprc(z_c, y_c, clusters=cl_c, seed=seed + ci))
        probes_hd_list.append({
            TASTES[j]: _linear_probe_auprc(h_c[j], y_c, clusters=cl_c, seed=seed + 100 + ci * 7 + j).get(TASTES[j])
            for j in range(len(TASTES))
        })
        knn_list.append(_knn_cosine_auprc(z_c, y_c, clusters=cl_c, seed=seed + 200 + ci))

        z_full = StandardScaler().fit_transform(z_all[ci])
        z_norm = z_full / (np.linalg.norm(z_full, axis=1, keepdims=True) + 1e-12)
        d_mat = np.clip(1.0 - (z_norm @ z_norm.T), 0.0, 2.0)
        np.fill_diagonal(d_mat, 0.0)
        dist_sum += d_mat
        dist_cnt += 1.0

    def _agg_dict_mean(dlist: List[Dict[str, Optional[float]]]) -> Dict[str, Optional[float]]:
        res: Dict[str, Optional[float]] = {}
        for t in TASTES:
            vals = [float(d[t]) for d in dlist if d.get(t) is not None and np.isfinite(d[t])]
            res[t] = round(float(np.mean(vals)), 4) if vals else None
        return res

    probes_shared = _agg_dict_mean(probes_sh_list)
    probes_own_head = _agg_dict_mean(probes_hd_list)
    knn_ap = _agg_dict_mean(knn_list)

    cka_stack = np.stack(cka_mats, axis=0)
    cka_mat = np.nanmean(cka_stack, axis=0)
    cka_sd = np.nanstd(cka_stack, axis=0)
    triu_i, triu_j = np.triu_indices(len(TASTES), k=1)
    per_ckpt_off = [float(np.nanmean(cm[triu_i, triu_j])) for cm in cka_mats]
    mean_head_cka = round(float(np.mean(per_ckpt_off)), 4) if per_ckpt_off else None
    sd_head_cka = round(float(np.std(per_ckpt_off)), 4) if per_ckpt_off else None

    mean_cos_dist = (dist_sum / np.maximum(dist_cnt, 1.0)).astype(np.float32)
    mean_cos_dist = 0.5 * (mean_cos_dist + mean_cos_dist.T)
    np.fill_diagonal(mean_cos_dist, 0.0)

    try:
        import umap
        coords = umap.UMAP(
            n_neighbors=min(15, max(5, n - 1)), min_dist=0.15, metric="precomputed", random_state=seed
        ).fit_transform(mean_cos_dist).astype(np.float32)
        proj_method = "umap_precomputed_cosine"
    except Exception:
        try:
            coords = MDS(n_components=2, dissimilarity="precomputed", random_state=seed, normalized_stress="auto").fit_transform(mean_cos_dist).astype(np.float32)
            proj_method = "mds_precomputed_cosine"
        except Exception:
            coords = PCA(n_components=2, random_state=seed).fit_transform(StandardScaler().fit_transform(z_all[0])).astype(np.float32)
            proj_method = "pca"

    return {
        "split": split_data["split"],
        "status": "complete",
        "architecture_mode": "shared_trunk_per_ckpt_invariant",
        "n_checkpoints_evaluated": len(cka_mats),
        "shared_trunk_probes_auprc": probes_shared,
        "own_head_probes_auprc": probes_own_head,
        "head_pairwise_cka_matrix": np.round(cka_mat, 4).tolist(),
        "head_pairwise_cka_sd_matrix": np.round(cka_sd, 4).tolist(),
        "mean_head_pairwise_cka": mean_head_cka,
        "sd_head_pairwise_cka": sd_head_cka,
        "projection_method": proj_method,
        "joint_trunk_knn_auprc": knn_ap,
        "projection_2d": coords,
    }


def _apply_terminal_mod(seq: str, mod_type: str) -> Optional[str]:
    """
    Apply chemically exact terminal capping via RDKit PDB residue metadata:
      - `c_amidation`: mutates exact C-terminal `OXT` atom (O -> N), dMW = -0.9840 Da
      - `n_acetylation`: attaches `-C(=O)CH3` to exact N-terminal `N` atom (works on Proline too), dMW = +42.0106 Da
    Produces a single connected fragment (`"." not in smi`) without modifying Asp/Glu/Lys side chains.
    """
    mol = Chem.MolFromSequence(str(seq).strip().upper())
    if mol is None:
        return None
    res_nums = sorted({
        a.GetPDBResidueInfo().GetResidueNumber()
        for a in mol.GetAtoms() if a.GetPDBResidueInfo() is not None
    })
    if not res_nums:
        return None
    first_r, last_r = res_nums[0], res_nums[-1]
    rw = Chem.RWMol(mol)
    if mod_type == "c_amidation":
        target = None
        for a in rw.GetAtoms():
            ri = a.GetPDBResidueInfo()
            if ri is not None and ri.GetResidueNumber() == last_r and ri.GetName().strip() == "OXT":
                target = a.GetIdx()
                break
        if target is None:
            return None
        rw.GetAtomWithIdx(target).SetAtomicNum(7)
    elif mod_type == "n_acetylation":
        target = None
        for a in rw.GetAtoms():
            ri = a.GetPDBResidueInfo()
            if ri is not None and ri.GetResidueNumber() == first_r and ri.GetName().strip() == "N":
                target = a.GetIdx()
                break
        if target is None:
            return None
        c_carb = rw.AddAtom(Chem.Atom(6))
        o_carb = rw.AddAtom(Chem.Atom(8))
        c_meth = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(target, c_carb, Chem.BondType.SINGLE)
        rw.AddBond(c_carb, o_carb, Chem.BondType.DOUBLE)
        rw.AddBond(c_carb, c_meth, Chem.BondType.SINGLE)
    else:
        return None
    try:
        out_mol = rw.GetMol()
        Chem.SanitizeMol(out_mol)
        smi = str(Chem.MolToSmiles(out_mol, canonical=True, isomericSmiles=True))
        if "." in smi:
            return None
        return smi
    except Exception:
        return None


def run_terminal_chemistry_counterfactuals(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    encoder: LiveMultimodalEncoder,
    n_samples: int = 80,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Apply chemically exact C-terminal amidation (-COOH -> -CONH2) and N-terminal
    acetylation (-NH2 -> -NHCOCH3), reporting BOTH:
      1. ChemBERTa-only counterfactual (`per_taste_delta_logit`): isolates molecular
         graph sensitivity with ESM-2 & Split-PLR fixed.
      2. ChemBERTa + RDKit-20 updated (`per_taste_delta_logit_with_rdkit`): updates
         both ChemBERTa SMILES embeddings AND the 20 RDKit/SMARTS descriptors in Split-PLR.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    folds = split_data["folds"]
    clusters = split_data["clusters"]
    seqs = split_data["sequences"]

    rng = np.random.default_rng(seed + 404)
    n_sub = min(n_samples, len(seqs))
    sub = np.sort(rng.choice(len(seqs), size=n_sub, replace=False))
    sub_folds = folds[sub] if folds is not None else None

    wt_lg = score_crossavor_bundle(
        loaded_ckpts, split_data, indices=sub, folds=sub_folds, fold_matched=fold_matched,
        overrides={"mol_tyche": None},
    )["logits"]

    out: Dict[str, Any] = {"split": split, "n_sampled": int(n_sub)}
    for mod_name in ("c_amidation", "n_acetylation"):
        pos_ok, mod_smis, seq_ok = [], [], []
        for pos_i, orig_i in enumerate(sub):
            sq = seqs[int(orig_i)]
            ms = _apply_terminal_mod(sq, mod_name)
            if ms is not None:
                pos_ok.append(pos_i)
                mod_smis.append(ms)
                seq_ok.append(sq)
        if len(mod_smis) < 5:
            out[mod_name] = {"n_valid": len(mod_smis), "status": "insufficient_valid_transforms"}
            continue
        mol_m, mol_tok_m, mol_msk_m, mol_pre_m = encoder.encode_chemberta_full_batch(mod_smis)
        orig_sel = sub[pos_ok]
        ov_base = {
            "mol": mol_m,
            "mol_tokens": mol_tok_m,
            "mol_mask": mol_msk_m,
            "mol_prefix": mol_pre_m,
            "mol_prefix_mask": mol_msk_m,
            "mol_tyche": None,
        }
        cf_lg = score_crossavor_bundle(
            loaded_ckpts, split_data, indices=orig_sel,
            folds=folds[orig_sel] if folds is not None else None, fold_matched=fold_matched,
            overrides=ov_base,
        )["logits"]
        delta = cf_lg - wt_lg[pos_ok]
        cl_sel = clusters[orig_sel]

        bio_mod = split_data["bio16"][orig_sel].copy()
        if bio_mod.shape[1] >= 104:
            rich88_mod, _ = extract_rich_chem_88(seq_ok, mod_smis)
            bio_mod[:, 84:104] = rich88_mod[:, 68:88]
        cf_lg_rd = score_crossavor_bundle(
            loaded_ckpts, split_data, indices=orig_sel,
            folds=folds[orig_sel] if folds is not None else None, fold_matched=fold_matched,
            overrides={**ov_base, "bio16": bio_mod},
        )["logits"]
        delta_rd = cf_lg_rd - wt_lg[pos_ok]

        out[mod_name] = {
            "n_valid": len(mod_smis),
            "per_taste_delta_logit": {
                TASTES[j]: cluster_bootstrap_mean(delta[:, j], cl_sel, n_boot=2500, seed=seed + j)
                for j in range(len(TASTES))
            },
            "per_taste_abs_delta_logit": {
                TASTES[j]: cluster_bootstrap_mean(np.abs(delta[:, j]), cl_sel, n_boot=2500, seed=seed + 20 + j)
                for j in range(len(TASTES))
            },
            "per_taste_delta_logit_with_rdkit": {
                TASTES[j]: cluster_bootstrap_mean(delta_rd[:, j], cl_sel, n_boot=2500, seed=seed + 40 + j)
                for j in range(len(TASTES))
            },
        }
    return out


def run_cross_stream_perturbation_consistency(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    encoder: LiveMultimodalEncoder,
    n_peptides: int = 40,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Hold two input streams fixed while mutating the third (Ala/Gly scan on a
    stratified subset) to quantify pairwise directional agreement among the
    ESM-2, ChemBERTa, and Bio16 branches inside the locked Crossavor model.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    folds = split_data["folds"]
    seqs = split_data["sequences"]
    rng = np.random.default_rng(seed + 606)

    cands = [i for i, s in enumerate(seqs) if len(s) >= 3]
    if not cands:
        return {"split": split, "status": "insufficient_peptides"}
    pick = sorted(rng.choice(cands, size=min(n_peptides, len(cands)), replace=False).tolist())

    pick_arr = np.array(pick, dtype=int)
    wt_lg = score_crossavor_bundle(
        loaded_ckpts, split_data, indices=pick_arr,
        folds=folds[pick_arr] if folds is not None else None, fold_matched=fold_matched,
        overrides={"mol_tyche": None},
    )["logits"]

    mut_seqs, parent_pos, parent_orig = [], [], []
    for p_pos, orig_i in enumerate(pick):
        s = seqs[orig_i]
        for pos in range(len(s)):
            mut_aa = "G" if s[pos] == "A" else "A"
            mut_seqs.append(s[:pos] + mut_aa + s[pos + 1 :])
            parent_pos.append(p_pos)
            parent_orig.append(orig_i)

    enc = encoder.encode_sequences(mut_seqs)
    m_folds = np.array([int(folds[i]) for i in parent_orig], dtype=int) if folds is not None else None
    p_orig_arr = np.array(parent_orig, dtype=int)
    wt_rep = wt_lg[parent_pos]

    d_esm = score_crossavor_bundle(
        loaded_ckpts, split_data, indices=p_orig_arr, folds=m_folds, fold_matched=fold_matched,
        overrides={
            "pep": enc["pep"],
            "pep_tokens": enc["pep_tokens"],
            "pep_mask": enc["pep_mask"],
            "pep_prefix": enc["pep_prefix"],
            "pep_prefix_mask": enc["pep_prefix_mask"],
            "mol_tyche": None,
        },
    )["logits"] - wt_rep
    d_chem = score_crossavor_bundle(
        loaded_ckpts, split_data, indices=p_orig_arr, folds=m_folds, fold_matched=fold_matched,
        overrides={
            "mol": enc["mol"],
            "mol_tokens": enc["mol_tokens"],
            "mol_mask": enc["mol_mask"],
            "mol_prefix": enc["mol_prefix"],
            "mol_prefix_mask": enc["mol_prefix_mask"],
            "mol_tyche": None,
        },
    )["logits"] - wt_rep
    d_bio = score_crossavor_bundle(
        loaded_ckpts, split_data, indices=p_orig_arr, folds=m_folds, fold_matched=fold_matched,
        overrides={
            "bio16": enc["bio16"],
            "len_feat": enc["len_feat"],
            "mol_tyche": None,
        },
    )["logits"] - wt_rep

    pairs = [("esm_vs_chem", d_esm, d_chem), ("esm_vs_bio16", d_esm, d_bio), ("chem_vs_bio16", d_chem, d_bio)]
    summary: Dict[str, Any] = {"split": split, "n_peptides": len(pick), "n_perturbations": len(mut_seqs), "pairs": {}}
    for pname, da, db in pairs:
        summary["pairs"][pname] = {}
        for j, t in enumerate(TASTES):
            rv, pv = stats.spearmanr(da[:, j], db[:, j])
            sign_agree = float(np.mean(np.sign(da[:, j]) == np.sign(db[:, j])))
            summary["pairs"][pname][t] = {
                "spearman": round(float(rv) if np.isfinite(rv) else 0.0, 4),
                "p_value": round(float(pv) if np.isfinite(pv) else 1.0, 6),
                "sign_agreement": round(sign_agree, 4),
            }
    return summary


@torch.no_grad()
def run_architecture_mechanics_audit(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Crossavor-native architectural interpretability mechanisms (computed per checkpoint
    before ensemble aggregation to prevent unaligned-neuron cancellation):
      1. LengthGate Trajectory Audit: learned [Peptide, Molecule, Split-PLR] branch
         gates across peptide length regimes (<=3 AA, 4-8 AA, >=9 AA) + length Spearman.
      2. Per-Taste PLRSkip Direct-Skip Gate Profile: learned sigmoid(alpha_j),
         continuous (0:42) vs binary (42:64) skip means, per-checkpoint centered
         Pearson taste similarity, and effective skip-to-trunk input norm ratio.
      3. Split-PLR Learned Frequency Spectrum: per-checkpoint max/mean learned periodic
         frequency |c_ij| across all 78 continuous descriptors & biochemical blocks.
      4. Tyche 10-View TTA Audit: canonical vs. 10-view AUPRC/MCC delta and
         inter-view prediction variance stratified by peptide length regime.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    folds = split_data["folds"]
    clusters = split_data["clusters"]
    y = split_data["y"]
    seqs = split_data["sequences"]
    lengths = np.array([len(s) for s in seqs], dtype=int)
    n = len(seqs)

    def _opt(key: str, s: int, e: int, dtype: torch.dtype) -> Optional[torch.Tensor]:
        arr = split_data.get(key)
        return torch.tensor(arr[s:e], dtype=dtype, device=device) if arr is not None else None

    gate_per_ckpt: List[np.ndarray] = []
    tyche_per_ckpt: List[np.ndarray] = []
    eff_skip_ratios_per_ckpt: List[np.ndarray] = []
    batch_size = 128

    for ck in loaded_ckpts:
        model = ck["model"]
        g_parts: List[np.ndarray] = []
        t_parts: List[np.ndarray] = []
        skip_num = np.zeros(len(TASTES), dtype=np.float64)
        skip_den = np.zeros(len(TASTES), dtype=np.float64)
        has_eff_skip = (
            getattr(model, "plr_skip_gates", None) is not None
            and getattr(model, "shared_heads", None) is not None
            and getattr(model, "proj_bio", None) is not None
        )
        with torch.no_grad():
            for s in range(0, n, batch_size):
                e = min(n, s + batch_size)
                bio_raw_b = torch.tensor(split_data["bio16"][s:e], dtype=torch.float32, device=device)
                _ = forward_ckpt_tensor(
                    ck,
                    pep_t=torch.tensor(split_data["pep"][s:e], dtype=torch.float32, device=device),
                    mol_t=torch.tensor(split_data["mol"][s:e], dtype=torch.float32, device=device),
                    bio_raw_t=bio_raw_b,
                    len_t=_opt("len_feat", s, e, torch.float32),
                    pep_tok_t=_opt("pep_tokens", s, e, torch.float32),
                    pep_msk_t=_opt("pep_mask", s, e, torch.int8),
                    mol_tok_t=_opt("mol_tokens", s, e, torch.float16),
                    mol_msk_t=_opt("mol_mask", s, e, torch.int8),
                    pep_pre_t=_opt("pep_prefix", s, e, torch.float32),
                    pep_pmsk_t=_opt("pep_prefix_mask", s, e, torch.int8),
                    mol_pre_t=_opt("mol_prefix", s, e, torch.float16),
                    mol_pmsk_t=_opt("mol_prefix_mask", s, e, torch.int8),
                    mol_tyche_t=_opt("mol_tyche", s, e, torch.float32),
                )
                lg_t = getattr(model, "last_len_gates", None)
                if lg_t is not None:
                    g_parts.append(lg_t.detach().cpu().numpy())
                tp = getattr(model, "tyche_pooler", None)
                if tp is not None and getattr(tp, "last_weights", None) is not None:
                    t_parts.append(tp.last_weights.detach().cpu().numpy())
                if has_eff_skip and getattr(model, "last_shared_z", None) is not None:
                    z_sh = model.last_shared_z.detach()
                    b_s = scale_bio16_for_ckpt(bio_raw_b, ck)
                    b0 = model.proj_bio(b_s).detach()
                    d_tr = int(z_sh.shape[-1])
                    gates = torch.sigmoid(model.plr_skip_gates.detach())
                    for j, head in enumerate(model.shared_heads.heads):
                        w0 = head.net[0].weight.detach()
                        if w0.shape[1] == d_tr + b0.shape[-1]:
                            trunk_proj = z_sh @ w0[:, :d_tr].T
                            skip_proj = (b0 * gates[j].unsqueeze(0)) @ w0[:, d_tr:].T
                            skip_num[j] += float(torch.linalg.norm(skip_proj, dim=-1).sum().item())
                            skip_den[j] += float(torch.linalg.norm(trunk_proj, dim=-1).sum().item())
        if g_parts:
            gate_per_ckpt.append(np.vstack(g_parts))
        if t_parts:
            tyche_per_ckpt.append(np.vstack(t_parts))
        if has_eff_skip and np.all(skip_den > 0.0):
            eff_skip_ratios_per_ckpt.append(skip_num / np.maximum(skip_den, 1e-12))

    def _agg_ckpt_arrays(arr_list: List[np.ndarray]) -> Optional[np.ndarray]:
        if not arr_list:
            return None
        if fold_matched and folds is not None:
            out_a = np.zeros_like(arr_list[0])
            for f_id in sorted(np.unique(folds).tolist()):
                idx = np.where(folds == f_id)[0]
                ck_idxs = [ci for ci, ck in enumerate(loaded_ckpts) if ck["fold"] == f_id and ci < len(arr_list)]
                if ck_idxs:
                    out_a[idx] = np.mean([arr_list[ci][idx] for ci in ck_idxs], axis=0)
            return out_a.astype(np.float32)
        return np.mean(arr_list, axis=0).astype(np.float32)

    len_gates_arr = _agg_ckpt_arrays(gate_per_ckpt)
    tyche_w_arr = _agg_ckpt_arrays(tyche_per_ckpt)

    branch_names = ["Peptide (ESM-2)", "Molecule (ChemBERTa-2)", "Physicochemical (Split-PLR)"]
    len_gate_report: Dict[str, Any] = {"enabled": bool(len_gates_arr is not None)}
    if len_gates_arr is not None:
        len_bins = np.array([length_bin_label(int(L)) for L in lengths])
        by_regime: Dict[str, Dict[str, Any]] = {}
        for rname in ("<=3 AA", "4-8 AA", ">=9 AA"):
            mask = len_bins == rname
            if int(mask.sum()) < 2:
                continue
            by_regime[rname] = {"n_peptides": int(mask.sum())}
            for b_i, b_name in enumerate(branch_names):
                by_regime[rname][b_name] = cluster_bootstrap_mean(
                    len_gates_arr[mask, b_i], clusters[mask], n_boot=2000, seed=seed + b_i
                )
        spearman_vs_len: Dict[str, Dict[str, float]] = {}
        for b_i, b_name in enumerate(branch_names):
            rv, pv = stats.spearmanr(lengths, len_gates_arr[:, b_i])
            spearman_vs_len[b_name] = {
                "spearman": round(float(rv) if np.isfinite(rv) else 0.0, 4),
                "p_value": round(float(pv) if np.isfinite(pv) else 1.0, 6),
                "global_mean": round(float(len_gates_arr[:, b_i].mean()), 4),
                "global_sd": round(float(len_gates_arr[:, b_i].std()), 4),
            }
        len_gate_report.update({
            "branch_names": branch_names,
            "by_length_regime": by_regime,
            "spearman_vs_length": spearman_vs_len,
        })

    skip_mats = []
    plr_cont_dim = 42
    for ck in loaded_ckpts:
        g_param = getattr(ck["model"], "plr_skip_gates", None)
        if g_param is not None:
            skip_mats.append(torch.sigmoid(g_param.detach()).cpu().numpy())
            pb = getattr(ck["model"], "proj_bio", None)
            if isinstance(pb, SplitPLREncoder):
                plr_cont_dim = int(getattr(pb.plr, "out_dim", pb.plr.out_proj[1].out_features))

    plr_skip_report: Dict[str, Any] = {"enabled": bool(len(skip_mats) > 0)}
    if skip_mats:
        skip_stack = np.stack(skip_mats, axis=0)
        eff_ratio_stack = np.stack(eff_skip_ratios_per_ckpt, axis=0) if eff_skip_ratios_per_ckpt else None
        per_taste_skip: Dict[str, Dict[str, float]] = {}
        for j, t in enumerate(TASTES):
            per_ck_mean = skip_stack[:, j, :].mean(axis=-1)
            per_ck_sd = skip_stack[:, j, :].std(axis=-1)
            per_ck_med = np.median(skip_stack[:, j, :], axis=-1)
            per_ck_max = skip_stack[:, j, :].max(axis=-1)
            per_ck_gt05 = (skip_stack[:, j, :] > 0.5).mean(axis=-1)
            entry_j: Dict[str, float] = {
                "mean_gate": round(float(per_ck_mean.mean()), 4),
                "sd_across_dims": round(float(per_ck_sd.mean()), 4),
                "sd_across_ckpts": round(float(per_ck_mean.std()), 4),
                "median_gate": round(float(per_ck_med.mean()), 4),
                "frac_above_05": round(float(per_ck_gt05.mean()), 4),
                "max_gate": round(float(per_ck_max.mean()), 4),
            }
            if skip_stack.shape[-1] > plr_cont_dim:
                entry_j["mean_gate_continuous_plr"] = round(float(skip_stack[:, j, :plr_cont_dim].mean()), 4)
                entry_j["mean_gate_binary_linear"] = round(float(skip_stack[:, j, plr_cont_dim:].mean()), 4)
            if eff_ratio_stack is not None:
                entry_j["effective_skip_to_trunk_norm_ratio"] = round(float(eff_ratio_stack[:, j].mean()), 4)
                entry_j["effective_skip_to_trunk_norm_ratio_sd"] = round(float(eff_ratio_stack[:, j].std()), 4)
            per_taste_skip[t] = entry_j

        corr_mats = []
        for s_m in skip_mats:
            c_m = np.corrcoef(s_m)
            c_m = np.nan_to_num(c_m, nan=0.0)
            np.fill_diagonal(c_m, 1.0)
            corr_mats.append(c_m)
        mean_corr = np.mean(corr_mats, axis=0)
        plr_skip_report.update({
            "n_ckpts": len(skip_mats),
            "bio_embed_dim": int(skip_stack.shape[-1]),
            "per_taste": per_taste_skip,
            "pairwise_taste_pearson": np.round(mean_corr, 4).tolist(),
            "pairwise_taste_cosine": np.round(mean_corr, 4).tolist(),
        })

    freq_mats = []
    freq_col_names: Optional[List[str]] = None
    for ck in loaded_ckpts:
        pb = getattr(ck["model"], "proj_bio", None)
        if isinstance(pb, SplitPLREncoder):
            freq_mats.append(np.abs(pb.plr.freqs.detach().cpu().numpy()))
            if freq_col_names is None:
                c_idx = ck.get("cont_idx", list(range(pb.plr.freqs.shape[0])))
                freq_col_names = [CONV130_COLS[i] for i in c_idx]
        elif isinstance(pb, PeriodicNumericalEncoder):
            freq_mats.append(np.abs(pb.freqs.detach().cpu().numpy()))

    plr_freq_report: Dict[str, Any] = {"enabled": bool(len(freq_mats) > 0)}
    if freq_mats:
        f_stack = np.stack(freq_mats, axis=0)
        feat_freq_mean = f_stack.mean(axis=2).mean(axis=0)
        feat_freq_max = f_stack.max(axis=2).mean(axis=0)
        if freq_col_names is not None:
            conv_cols = freq_col_names
            _, conv_groups = get_conv_cols_and_groups(len(CONV130_COLS))
        else:
            conv_cols, conv_groups = get_conv_cols_and_groups(int(f_stack.shape[1]))
        by_block: Dict[str, Dict[str, float]] = {}
        for gname, cols in conv_groups.items():
            idxs = [conv_cols.index(c) for c in cols if c in conv_cols]
            if idxs:
                by_block[gname] = {
                    "n_features": len(idxs),
                    "mean_abs_freq": round(float(feat_freq_mean[idxs].mean()), 4),
                    "max_abs_freq": round(float(feat_freq_max[idxs].max()), 4),
                }
        top12_idx = np.argsort(-feat_freq_mean)[:12]
        plr_freq_report.update({
            "n_features": int(f_stack.shape[1]),
            "n_frequencies": int(f_stack.shape[2]),
            "global_mean_abs_freq": round(float(feat_freq_mean.mean()), 4),
            "global_max_abs_freq": round(float(feat_freq_max.mean()), 4),
            "by_chemical_block": by_block,
            "top12_highest_freq_features": [
                {
                    "feature": conv_cols[int(k)],
                    "mean_abs_freq": round(float(feat_freq_mean[int(k)]), 4),
                    "max_abs_freq": round(float(feat_freq_max[int(k)]), 4),
                }
                for k in top12_idx
            ],
        })

    m0 = loaded_ckpts[0]["model"]
    tta_enabled = bool(
        m0.use_mol
        and split_data.get("mol_tyche_prefix") is not None
        and (
            (isinstance(m0, CrossavorSplitPLRModel) and bool(loaded_ckpts[0]["config"].get("use_tyche_tta", True)))
            or (not isinstance(m0, CrossavorSplitPLRModel) and m0.tyche_mode != "canonical")
        )
    )
    tyche_report: Dict[str, Any] = {
        "tyche_mode": str(loaded_ckpts[0].get("tyche_mode", "canonical")),
        "tta_10view_enabled": tta_enabled,
        "attention_recorded": bool(tyche_w_arr is not None),
    }
    if tta_enabled:
        p_can = score_crossavor_bundle(
            loaded_ckpts, split_data, folds=folds, fold_matched=fold_matched,
            overrides={"mol_tyche": None},
        )["probs"]
        p_tta = score_crossavor_bundle(
            loaded_ckpts, split_data, folds=folds, fold_matched=fold_matched,
        )["probs"]
        ap_can = float(np.mean([average_precision_score(y[:, j], p_can[:, j]) for j in range(5) if len(np.unique(y[:, j])) > 1]))
        ap_tta = float(np.mean([average_precision_score(y[:, j], p_tta[:, j]) for j in range(5) if len(np.unique(y[:, j])) > 1]))
        mc_can = float(np.mean([
            matthews_corrcoef(y[:, j], (p_can[:, j] >= 0.5).astype(int))
            if (len(np.unique(y[:, j])) > 1 and len(np.unique((p_can[:, j] >= 0.5).astype(int))) > 1) else 0.0
            for j in range(5)
        ]))
        mc_tta = float(np.mean([
            matthews_corrcoef(y[:, j], (p_tta[:, j] >= 0.5).astype(int))
            if (len(np.unique(y[:, j])) > 1 and len(np.unique((p_tta[:, j] >= 0.5).astype(int))) > 1) else 0.0
            for j in range(5)
        ]))
        abs_shift = np.abs(p_tta - p_can).mean(axis=1)
        len_bins = np.array([length_bin_label(int(L)) for L in lengths])
        by_len_shift = {
            rname: round(float(abs_shift[len_bins == rname].mean()), 5)
            for rname in ("<=3 AA", "4-8 AA", ">=9 AA")
            if int((len_bins == rname).sum()) >= 2
        }
        tyche_report.update({
            "n_views": 10,
            "canonical_macro_auprc": round(ap_can, 4),
            "tta10_macro_auprc": round(ap_tta, 4),
            "delta_macro_auprc": round(ap_tta - ap_can, 4),
            "canonical_macro_mcc05": round(mc_can, 4),
            "tta10_macro_mcc05": round(mc_tta, 4),
            "delta_macro_mcc05": round(mc_tta - mc_can, 4),
            "mean_abs_prob_shift_by_length": by_len_shift,
        })
    elif tyche_w_arr is not None:
        w_clip = np.clip(tyche_w_arr, 1e-8, 1.0)
        ent = -np.sum(w_clip * np.log(w_clip), axis=1) / math.log(w_clip.shape[1])
        tyche_report.update({
            "n_views": int(tyche_w_arr.shape[1]),
            "mean_view_weights": [round(float(x), 4) for x in tyche_w_arr.mean(axis=0)],
            "canonical_view_weight_mean": round(float(tyche_w_arr[:, 0].mean()), 4),
            "normalized_entropy_mean": round(float(ent.mean()), 4),
            "normalized_entropy_sd": round(float(ent.std()), 4),
        })

    return {
        "split": split,
        "length_gate": len_gate_report,
        "plr_skip_gates": plr_skip_report,
        "plr_frequency_spectrum": plr_freq_report,
        "tyche_attention": tyche_report,
        "len_gates_array": len_gates_arr,
    }


def _classify_rule_status(
    oof_rule: Optional[Dict[str, Any]],
    test_rule: Optional[Dict[str, Any]],
    is_tost: bool = False,
) -> Dict[str, str]:
    if test_rule is None or test_rule.get("crossavor") is None:
        return {"status": "underpowered", "reason": "Insufficient test mutants or homology clusters."}
    if is_tost:
        t_te = test_rule.get("tost", {})
        t_oo = (oof_rule or {}).get("tost", {})
        if t_te.get("equivalent") and (not t_oo or t_oo.get("equivalent")):
            return {"status": "supported_distinct", "reason": "TOST 90% CI wholly inside equivalence margin on OOF & Test."}
        if t_te.get("equivalent") or t_oo.get("equivalent"):
            return {"status": "partially_supported", "reason": "TOST equivalence met on one split only."}
        return {"status": "not_supported", "reason": "TOST 90% CI exceeded equivalence margin."}

    if test_rule.get("underpowered"):
        return {"status": "underpowered", "reason": f"Test cluster count ({test_rule.get('n_clusters', 0)}) below power floor."}
    te_dir = bool(test_rule.get("direction_match", False))
    te_q = float(test_rule.get("q_bh", 1.0))
    oo_dir = bool((oof_rule or {}).get("direction_match", True)) if oof_rule else True
    oo_q = float((oof_rule or {}).get("q_bh", 1.0)) if oof_rule else 0.0

    if not te_dir:
        return {"status": "not_supported", "reason": "Held-out test effect direction opposed pre-specified hypothesis."}
    if te_q < 0.05 and (oof_rule is None or (oo_dir and oo_q < 0.05)):
        return {"status": "supported_distinct", "reason": "BH-FDR q<0.05 on OOF & Test."}
    if te_dir and (float(test_rule["crossavor"]["p_two_sided"]) < 0.10 or (oof_rule is not None and oo_dir and oo_q < 0.05)):
        return {"status": "partially_supported", "reason": "Correct direction on Test with OOF replication or marginal Test p."}
    return {"status": "not_supported", "reason": "Failed BH-FDR significance on held-out test."}


def build_claims_ledger(
    oof_results: Optional[Dict[str, Any]],
    test_results: Dict[str, Any],
) -> Dict[str, Any]:
    """Synthesize an automated 5-status Claims Ledger directly from OOF and Test JSONs."""
    oof_rules = (oof_results or {}).get("behavioral_rules", (oof_results or {}).get("rules", {})).get("rules", {})
    test_rules = test_results.get("behavioral_rules", test_results.get("rules", {})).get("rules", {})
    claims: Dict[str, Dict[str, Any]] = {}

    rule_specs = [
        ("bitter_hydrophobic_ablation", "Bitter Hydrophobic Core Ablation", False),
        ("cterm_hydrophobic_bitter_gain", "C-Terminal Hydrophobic Bitter Gain", False),
        ("umami_acidic_neutralization", "Umami Acidic Neutralization", False),
        ("sour_acidic_neutralization", "Sour Acidic Neutralization", False),
        ("salty_basic_neutralization", "Salty Basic Neutralization", False),
        ("charge_preserving_control", "Charge-Preserving Negative Control", True),
        ("ney_q_bitter_partial_spearman", "Ney Q-Value Bitter Correspondence", False),
    ]
    for rkey, label, is_tost in rule_specs:
        tr, oor = test_rules.get(rkey), oof_rules.get(rkey)
        verdict = _classify_rule_status(oor, tr, is_tost=is_tost)
        claims[rkey] = {
            "claim_id": rkey,
            "label": label,
            "source_key": rkey,
            "status": verdict["status"],
            "reason": verdict["reason"],
            "oof_estimate": (oor or {}).get("crossavor", {}).get("estimate") if isinstance((oor or {}).get("crossavor"), dict) else None,
            "oof_q_bh": (oor or {}).get("q_bh"),
            "test_estimate": (tr or {}).get("crossavor", {}).get("estimate") if isinstance((tr or {}).get("crossavor"), dict) else None,
            "test_ci": (tr or {}).get("crossavor", {}).get("ci") if isinstance((tr or {}).get("crossavor"), dict) else None,
            "test_q_bh": (tr or {}).get("q_bh"),
        }

    shuf = test_results.get("sequence_order", {}).get("shuffles", {}).get("per_taste", {})
    if shuf:
        mean_fix = float(np.mean([val["crossavor_bio16_fixed_abs_delta"]["estimate"] for val in shuf.values()]))
        claims["sequence_order_sensitivity"] = {
            "claim_id": "sequence_order_sensitivity",
            "label": "Sequence-Order Sensitivity",
            "status": "supported_distinct" if mean_fix > 0.05 else "not_supported",
            "reason": f"ESM-2+ChemBERTa-only shuffle mean |Δlogit|={mean_fix:.4f} (threshold 0.05).",
            "test_estimate": round(mean_fix, 4),
        }

    mp = test_results.get("matched_pairs", {}).get("single_sub_matched_pairs", {})
    cv_mp = mp.get("models", {}).get("crossavor")
    if cv_mp:
        ci95 = cv_mp.get("vertex_ci95", cv_mp["cluster_ci95"])
        lo_ci = ci95[0]
        claims["natural_matched_pair_sar"] = {
            "claim_id": "natural_matched_pair_sar",
            "label": "Natural Single-Sub Matched Pairs",
            "status": "supported_distinct" if lo_ci > 0.50 else ("partially_supported" if cv_mp["rate"] > 0.50 else "not_supported"),
            "reason": f"Test concordance={cv_mp['rate']:.3f} ({cv_mp['hits']}/{cv_mp['n_events']}), vertex-bootstrap 95% CI={ci95}.",
            "test_estimate": cv_mp["rate"],
            "test_ci": ci95,
        }

    cs = test_results.get("cross_stream_null", {}).get("per_taste", {})
    n_pass = sum(1 for val in cs.values() if val.get("exceeds_null_p95"))
    n_eval = sum(1 for val in cs.values() if val.get("mean_spearman_pos") is not None)
    claims["cross_stream_convergence"] = {
        "claim_id": "cross_stream_convergence",
        "label": "Cross-Stream Residue Convergence",
        "status": "supported_distinct" if (n_eval > 0 and n_pass >= max(2, n_eval // 2)) else ("partially_supported" if n_pass >= 1 else "not_supported"),
        "reason": f"{n_pass}/{n_eval} tastes exceed method-matched random-direction null p95 on L>=4 peptides.",
    }

    adeb_ok = bool(test_results.get("adebayo", {}).get("full_network", {}).get("passed", False))
    comp_ok = bool(test_results.get("bio16_attribution", test_results.get("bio16", {})).get("completeness_passed", False))
    k2_stat = test_results.get("faithfulness", {}).get("esm2_eg", {}).get("k=2", {}).get("top_minus_bottom_dms")
    faith_ok = bool(k2_stat is not None and k2_stat["ci"][0] > 0.0)
    claims["attribution_faithfulness_and_sanity"] = {
        "claim_id": "attribution_faithfulness_and_sanity",
        "label": "Attribution Faithfulness & Sanity",
        "status": "supported_distinct" if (adeb_ok and comp_ok and faith_ok) else ("partially_supported" if (adeb_ok and comp_ok) else "not_supported"),
        "reason": f"Split-PLR IG completeness={comp_ok}, Adebayo full randomization={adeb_ok}, ESM-2 k=2 IG->DMS faithfulness={faith_ok}.",
    }

    shap = test_results.get("shapley", {})
    geom = test_results.get("geometry", {})
    phi_m = shap.get("shapley_auprc_macro", {})
    n_pos_mod = sum(1 for val in phi_m.values() if val > 0.0) if phi_m else 0
    claims["multimodal_synergy_and_trunks"] = {
        "claim_id": "multimodal_synergy_and_trunks",
        "label": "Multimodal Synergy & Trunk Geometry",
        "status": "supported_distinct" if n_pos_mod == 3 else ("partially_supported" if n_pos_mod >= 2 else "not_supported"),
        "reason": f"{n_pos_mod}/3 modalities have positive macro Shapley AUPRC; Shared Trunk mean head-head CKA={geom.get('mean_head_pairwise_cka')}.",
    }

    arch_m = test_results.get("architecture_mechanics") or {}
    lg_sp = arch_m.get("length_gate", {}).get("spearman_vs_length", {})
    if lg_sp:
        sig_branches = [bn for bn, st in lg_sp.items() if float(st.get("p_value", 1.0)) < 0.05 and abs(float(st.get("spearman", 0.0))) >= 0.15]
        claims["length_adaptive_modality_routing"] = {
            "claim_id": "length_adaptive_modality_routing",
            "label": "Length-Adaptive Modality Routing",
            "status": "supported_distinct" if len(sig_branches) >= 2 else ("partially_supported" if len(sig_branches) == 1 else "not_supported"),
            "reason": f"{len(sig_branches)}/3 branches show significant length-dependent gating (|ρ|>=0.15, p<0.05): {', '.join(sig_branches) or 'none'}.",
        }

    sh_spl = test_results.get("bio16_attribution", {}).get("split_plr_attribution_shares", {})
    if sh_spl.get("short_le3") and sh_spl.get("overall"):
        sch_short = float(sh_spl["short_le3"].get("schindler_short26_26d", 0.0))
        sch_long = float(sh_spl.get("longer_ge4", {}).get("schindler_short26_26d", 0.0))
        claims["schindler_short_peptide_motifs"] = {
            "claim_id": "schindler_short_peptide_motifs",
            "label": "Schindler Short-Peptide Motif Attribution",
            "status": "supported_distinct" if sch_short > 0.10 else ("partially_supported" if sch_short > 0.05 else "not_supported"),
            "reason": f"Schindler 26-d |IG| share: {sch_short*100:.1f}% on short (<=3 AA) vs {sch_long*100:.1f}% on >=4 AA peptides.",
            "test_estimate": round(sch_short, 4),
        }

    term = test_results.get("terminal_chemistry") or test_results.get("terminal_counterfactuals") or {}
    cam_so = term.get("c_amidation", {}).get("per_taste_delta_logit", {}).get("sour")
    cam_um = term.get("c_amidation", {}).get("per_taste_delta_logit", {}).get("umami")
    if cam_so and cam_um:
        so_neg = cam_so["ci"][1] < 0.0
        um_neg = cam_um["ci"][1] < 0.0
        claims["terminal_capping_counterfactuals"] = {
            "claim_id": "terminal_capping_counterfactuals",
            "label": "Terminal-Capping Chemistry Counterfactuals",
            "status": "supported_distinct" if (so_neg or um_neg) else ("partially_supported" if (cam_so["estimate"] < 0 or cam_um["estimate"] < 0) else "not_supported"),
            "reason": f"C-amidation Δlogit: Sour={cam_so['estimate']:+.3f} {cam_so['ci']}, Umami={cam_um['estimate']:+.3f} {cam_um['ci']}.",
        }

    rv = test_results.get("wetlab_panels", {}).get("retrospective_validation", {})
    te_ev = int(rv.get("test_label_flip_events", 0) or 0)
    te_ok = int(rv.get("test_label_flip_concordant", 0) or 0)
    all_ev = int(rv.get("all_label_flip_events", 0) or 0)
    all_ok = int(rv.get("all_label_flip_concordant", 0) or 0)
    if all_ev > 0:
        te_rate = (te_ok / te_ev) if te_ev > 0 else None
        all_rate = all_ok / all_ev
        if te_ev >= 5 and te_rate is not None and te_rate >= 0.75:
            rv_status = "supported_distinct"
        elif te_ev > 0 and te_rate is not None and te_rate >= 0.60:
            rv_status = "partially_supported"
        elif te_ev == 0 and all_ev >= 5 and all_rate >= 0.75:
            rv_status = "partially_supported"
        elif te_ev < 5 and all_ev < 5:
            rv_status = "underpowered"
        else:
            rv_status = "not_supported"
        te_desc = f"{te_ok}/{te_ev} ({100.0 * te_rate:.1f}%)" if te_rate is not None else "0/0"
        claims["retrospective_rediscovery"] = {
            "claim_id": "retrospective_rediscovery",
            "label": "Retrospective Curated Variant Rediscovery",
            "status": rv_status,
            "reason": (
                f"Unseen held-out test label-flip concordance: {te_desc}; "
                f"all curated rediscoveries: {all_ok}/{all_ev} ({100.0 * all_rate:.1f}%)."
            ),
            "test_estimate": round(te_rate, 4) if te_rate is not None else round(all_rate, 4),
        }

    counts: Dict[str, int] = {}
    for entry in claims.values():
        st = entry["status"]
        counts[st] = counts.get(st, 0) + 1

    return {"status_counts": counts, "claims": claims}
