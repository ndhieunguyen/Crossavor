"""
src/interpretability/core.py
Shared Infrastructure for Crossavor Interpretability & Mechanistic Audits
Provides:
  1. Strict split-isolated dataset & feature loading (`oof` vs. `test`)
  2. Read-only Crossavor 25-checkpoint ensemble loading & fold-matched scoring
  3. Live frozen ESM-2 35M + ChemBERTa-77M-MTR encoders with exact pooled & LoRA-prefix parity
  4. 432-d / Split-PLR 130-d physicochemical extractors & canonical RDKit SMILES helpers
  5. Fold-matched 5-fold comparator suite (Pep-Taste-Predictor ExtraTrees, cached FART)
  6. RDKit heavy-atom token alignment, 9-class SMARTS functional groups & residue mapping
  7. Cluster-aware statistical primitives (cluster bootstrap, BH-FDR, TOST, partial Spearman)
"""

from __future__ import annotations

import json
import logging
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from rdkit import Chem, RDLogger
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from src.data.integrity import verify_dataset_integrity
from src.features.rich_chem import (
    RICH_CHEM_88_COLS,
    extract_length_gate_features,
    extract_rich_chem_88,
)
from src.models.crossavor import BIO16_COLS, CrossavorModel, RICH104_COLS, TASTES
from src.models.crossavor_splitplr import (
    CONV130_COLS,
    CrossavorSplitPLRModel,
    MISSING_AAC11,
    build_conventional_130d_matrix,
    extract_shortpep_schindler_features,
)

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

ESM2_MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
CHEMBERTA_MODEL_NAME = "DeepChem/ChemBERTa-77M-MTR"

AA_LIST: List[str] = list("ACDEFGHIKLMNPQRSTVWY")
ALL_DIPEPTIDES: List[str] = [a + b for a in AA_LIST for b in AA_LIST]

KD_SCALE: Dict[str, float] = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

NEY_DELTA_F: Dict[str, float] = {
    "G": 0.0, "S": 40.0, "T": 440.0, "H": 500.0, "D": 540.0,
    "E": 550.0, "A": 730.0, "R": 730.0, "C": 1000.0, "M": 1300.0,
    "K": 1500.0, "V": 1690.0, "L": 2420.0, "P": 2620.0, "F": 2650.0,
    "Y": 2870.0, "I": 2970.0, "W": 3000.0, "N": 0.0, "Q": 0.0,
}

HYDRO_AA = set("AILMFWVPY")
BULKY_HYDRO_AA = set("ILMFWVY")
AROMATIC_AA = set("FWY")
ACIDIC_AA = set("DE")
BASIC_AA = set("KRH")
POLAR_AA = set("STNQ")

PEP_432_FEATURE_NAMES: List[str] = (
    ["length", "mw", "pI", "aromaticity", "instability", "gravy", "charge"]
    + [f"AA_{aa}" for aa in AA_LIST]
    + [f"DPC_{dp}" for dp in ALL_DIPEPTIDES]
    + ["GRP_hydrophobic", "GRP_polar", "GRP_charged", "GRP_aromatic", "GRP_tiny"]
)

BIO16_GROUPS: Dict[str, List[str]] = {
    "Hydrophobic/Aromatic": ["gravy", "aromaticity"],
    "Electrostatic/Acid-Base": ["charge", "pI"],
    "Size/Stability": ["length", "mw", "instability"],
    "Acidic AA (D,E)": ["AA_D", "AA_E"],
    "Basic AA (K,R,H)": ["AA_K", "AA_R", "AA_H"],
    "Aromatic/Hydrophobic AA (F,W,Y,L)": ["AA_F", "AA_W", "AA_Y", "AA_L"],
}

RICH104_GROUPS: Dict[str, List[str]] = {
    "Bio16 Hydrophobic/Arom": ["gravy", "aromaticity"],
    "Bio16 Electrostatic/pI": ["charge", "pI"],
    "Bio16 Size/Stability": ["length", "mw", "instability"],
    "Bio16 Acidic AA (D,E)": ["AA_D", "AA_E"],
    "Bio16 Basic AA (K,R,H)": ["AA_K", "AA_R", "AA_H"],
    "Bio16 Arom/Hydroph AA": ["AA_F", "AA_W", "AA_Y", "AA_L"],
    "N-Terminal Chemistry": [f"nterm_{a}" for a in AA_LIST] + ["nt_acid", "nt_basic", "nt_arom", "nt_hydro"],
    "C-Terminal Chemistry": [f"cterm_{a}" for a in AA_LIST] + ["ct_acid", "ct_basic", "ct_arom", "ct_hydro"],
    "Salivary pH & Zwitterion": [
        "q60", "q68", "q74", "pos68", "neg68", "qdens68", "pos_dens", "neg_dens",
        "acid_frac", "basic_frac", "net_ab_frac", "charged_frac", "glu_frac", "asp_frac",
        "hydro_to_charge", "has_zwit_pair", "log_len", "is_short", "is_med", "is_long",
    ],
    "RDKit 2D & Taste SMARTS": [
        "MolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "FCSP3", "Rings", "AromRings",
        "LabuteASA", "BertzCT", "HeavyAtoms", "HallKier", "Chi0v", "Kappa1", "MolMR",
        "n_carboxyl", "n_amine", "n_guanid", "n_amide",
    ],
}

CONV130_GROUPS: Dict[str, List[str]] = {
    "Bio16 Hydrophobic/Arom": ["gravy", "aromaticity"],
    "Bio16 Electrostatic/pI": ["charge", "pI"],
    "Bio16 Size/Stability": ["length", "mw", "instability"],
    "Bio16 Acidic AA (D,E)": ["AA_D", "AA_E"],
    "Bio16 Basic AA (K,R,H)": ["AA_K", "AA_R", "AA_H"],
    "Bio16 Arom/Hydroph AA": ["AA_F", "AA_W", "AA_Y", "AA_L"],
    "N-Terminal Chemistry": [f"nterm_{a}" for a in AA_LIST] + ["nt_acid", "nt_basic", "nt_arom", "nt_hydro"],
    "C-Terminal Chemistry": [f"cterm_{a}" for a in AA_LIST] + ["ct_acid", "ct_basic", "ct_arom", "ct_hydro"],
    "Salivary pH & Zwitterion": [
        "q60", "q68", "q74", "pos68", "neg68", "qdens68", "pos_dens", "neg_dens",
        "acid_frac", "basic_frac", "net_ab_frac", "charged_frac", "glu_frac", "asp_frac",
        "hydro_to_charge", "has_zwit_pair", "log_len",
    ],
    "Length Regime Flags": ["is_short", "is_med", "is_long"],
    "RDKit 2D & Taste SMARTS": [
        "MolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "FCSP3", "Rings", "AromRings",
        "LabuteASA", "BertzCT", "HeavyAtoms", "HallKier", "Chi0v", "Kappa1", "MolMR",
        "n_carboxyl", "n_amine", "n_guanid", "n_amide",
    ],
    "Additional AA Comp (11)": [f"AA_{a}" for a in MISSING_AAC11],
    "Schindler Charge-Pair Motifs": [
        "arg_dipep_frac", "lys_dipep_frac", "gly_basic_adj_frac", "gly_acidic_adj_frac",
        "opp_charge_adj_frac", "same_charge_adj_frac", "acidic_pair_frac", "basic_pair_frac",
        "charge_alt_index",
    ],
    "Mid-Chain & Hydroph. Run": [
        "max_hydro_run", "mid_acid_frac", "mid_basic_frac", "mid_arom_frac",
        "mid_hydro_frac", "mid_small_polar_frac",
    ],
}


def get_conv_cols_and_groups(bio_dim: int) -> Tuple[List[str], Dict[str, List[str]]]:
    """Return exact conventional feature names & biochemical blocks matching checkpoint bio_dim (130, 104, or 16)."""
    if int(bio_dim) >= len(CONV130_COLS):
        return list(CONV130_COLS), dict(CONV130_GROUPS)
    if int(bio_dim) >= len(RICH104_COLS):
        return list(RICH104_COLS), dict(RICH104_GROUPS)
    return list(BIO16_COLS), dict(BIO16_GROUPS)


def derive_len_feat_from_bio_np(bio_arr: np.ndarray) -> np.ndarray:
    """Derive exact 4-d LengthGate vector from raw Bio16/Rich104 column 4 ('length')."""
    lens = np.asarray(bio_arr[:, 4], dtype=np.float32)
    return np.column_stack([
        np.log1p(np.maximum(lens, 0.0)),
        (lens <= 3.0).astype(np.float32),
        ((lens >= 4.0) & (lens <= 8.0)).astype(np.float32),
        (lens >= 9.0).astype(np.float32),
    ]).astype(np.float32)


def derive_len_feat_from_bio_t(bio_t: torch.Tensor) -> torch.Tensor:
    """Torch counterpart deriving exact 4-d LengthGate vector from raw Bio16/Rich104 column 4 ('length')."""
    lens = bio_t[:, 4].float().clamp(min=0.0)
    return torch.stack([
        torch.log1p(lens),
        (lens <= 3.0).float(),
        ((lens >= 4.0) & (lens <= 8.0)).float(),
        (lens >= 9.0).float(),
    ], dim=-1)


def extract_rich104_for_seqs(
    sequences: Sequence[str],
    canonical_smiles: Sequence[str],
    bio432_arr: Optional[np.ndarray] = None,
    include_schindler: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (conv130_or_rich104, len_feat, bio432) deterministically for arbitrary sequences & canonical SMILES."""
    if bio432_arr is None:
        bio432_arr = np.vstack([extract_pep_432d(s) for s in sequences]).astype(np.float32)
    bio16_arr = extract_bio16_from_432d(bio432_arr)
    tmp_df = pd.DataFrame({
        "sequence": list(sequences),
        "canonical_smiles": list(canonical_smiles),
        "length": [len(str(s).strip()) for s in sequences],
    })
    rich88_arr, _ = extract_rich_chem_88(tmp_df)
    rich104_arr = np.hstack([bio16_arr, rich88_arr]).astype(np.float32)
    if include_schindler:
        extra26 = extract_shortpep_schindler_features(sequences)
        conv_arr = np.hstack([rich104_arr, extra26]).astype(np.float32)
    else:
        conv_arr = rich104_arr
    len_arr = extract_length_gate_features(tmp_df)
    return conv_arr, len_arr, bio432_arr.astype(np.float32)

FUNCTIONAL_GROUPS: List[str] = [
    "sidechain_carboxylate",
    "cterm_carboxylate",
    "nterm_amine",
    "sidechain_basic_N",
    "aromatic_ring",
    "sulfur_sidechain",
    "aliphatic_hydrophobic",
    "polar_uncharged",
    "amide_backbone",
]

FUNCTIONAL_GROUP_LABELS: Dict[str, str] = {
    "sidechain_carboxylate": "Sidechain -COO-",
    "cterm_carboxylate": "C-term -COO-",
    "nterm_amine": "N-term -NH2",
    "sidechain_basic_N": "Basic N (R/K/H)",
    "aromatic_ring": "Aromatic (F/Y/W)",
    "sulfur_sidechain": "Sulfur (C/M)",
    "aliphatic_hydrophobic": "Aliphatic Hydroph.",
    "polar_uncharged": "Polar Uncharged",
    "amide_backbone": "Amide Backbone",
}

HEAVY_ATOM_TOKENS = {
    "B", "C", "N", "O", "F", "P", "S", "I",
    "b", "c", "n", "o", "p", "s",
    "Cl", "Br", "Si", "Se", "Na", "K",
}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(list(obj))
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(payload: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return path


def log_provenance_event(out_dir: Path, event: str, details: Optional[Dict[str, Any]] = None) -> None:
    """Append a lightweight timestamped JSONL entry recording an interpretability stage."""
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "details": details or {},
    }
    log_path = out_dir / "provenance_log.jsonl"
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=_json_default) + "\n")


def safe_logit(probs: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p)).astype(np.float32)


def compute_ney_q(seq: str) -> float:
    """Compute Ney's average side-chain hydrophobicity Q-value (cal/mol)."""
    s = str(seq).strip().upper()
    if not s:
        return 0.0
    return float(np.mean([NEY_DELTA_F.get(aa, 0.0) for aa in s]))


def length_bin_label(length: int) -> str:
    if length <= 3:
        return "<=3 AA"
    if length <= 8:
        return "4-8 AA"
    return ">=9 AA"


def extract_pep_432d(seq: str) -> np.ndarray:
    """Extract 432-d physicochemical + AAC + DPC + group descriptors for one sequence."""
    s = str(seq).strip().upper()
    length = len(s)
    feats: List[float] = [float(length)]
    if length >= 2:
        try:
            ana = ProteinAnalysis(s)
            mw = float(ana.molecular_weight())
            pi = float(ana.isoelectric_point())
            arom = float(ana.aromaticity())
            instab = float(ana.instability_index())
            gravy = float(ana.gravy())
            charge = float(ana.charge_at_pH(7.0))
        except Exception:
            mw, pi, arom, instab, gravy, charge = 0.0, 7.0, 0.0, 0.0, 0.0, 0.0
    else:
        mw, pi, instab = 111.0, 7.0, 0.0
        arom = 1.0 if s in "FWY" else 0.0
        gravy = float(KD_SCALE.get(s, 0.0))
        charge = 1.0 if s in "KRH" else (-1.0 if s in "DE" else 0.0)
    feats.extend([mw, pi, arom, instab, gravy, charge])
    for aa in AA_LIST:
        feats.append(s.count(aa) / max(length, 1))
    denom = max(length - 1, 1)
    for dp in ALL_DIPEPTIDES:
        feats.append(s.count(dp) / denom)
    for grp in ("AILMFWV", "STNQ", "DEKRH", "FWY", "AGSC"):
        feats.append(sum(s.count(a) for a in grp) / max(length, 1))
    return np.asarray(feats, dtype=np.float64)


_BIO16_IDX: List[int] = [PEP_432_FEATURE_NAMES.index(col) for col in BIO16_COLS]


def extract_bio16_from_432d(x432: np.ndarray) -> np.ndarray:
    arr = np.asarray(x432, dtype=np.float32)
    if arr.ndim == 1:
        return arr[_BIO16_IDX].astype(np.float32)
    return arr[:, _BIO16_IDX].astype(np.float32)


def sequence_to_canonical_smiles(seq: str) -> str:
    """Convert an L-amino-acid peptide sequence to RDKit canonical isomeric SMILES."""
    s = str(seq).strip().upper()
    mol = Chem.MolFromSequence(s)
    if mol is None:
        raise ValueError(f"RDKit failed to construct molecule for sequence: {s!r}")
    return str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))


def _extract_npz_array(npz_obj: Any, keys: Sequence[str]) -> np.ndarray:
    for key in keys:
        if key in npz_obj:
            return npz_obj[key].astype(np.float32)
    raise KeyError(f"None of {list(keys)} found in NPZ keys={list(npz_obj.keys())}")


def load_split_data(
    split: str = "test",
    project_root: Path = PROJECT_ROOT,
    verify_integrity: bool = True,
) -> Dict[str, Any]:
    """
    Load strictly split-isolated dataset rows and cached canonical embeddings.

    When `split == 'oof'`, `datasets/test.csv` is never opened.
    """
    if split not in ("oof", "test"):
        raise ValueError(f"Unsupported split: {split!r} (expected 'oof' or 'test')")

    if verify_integrity:
        verify_dataset_integrity(project_root=project_root, quiet=True, require_test=(split == "test"))

    datasets_dir = project_root / "datasets"
    features_dir = project_root / "features"
    csv_path = datasets_dir / ("train.csv" if split == "oof" else "test.csv")
    df = pd.read_csv(csv_path).reset_index(drop=True)

    prefix = "train" if split == "oof" else "test"
    cluster_col = "cv_cluster_id" if split == "oof" else "cluster_id"
    folds = df["fold"].values.astype(int) if "fold" in df.columns else None

    expected_ids = df["peptide_id"].astype(str).values

    with np.load(features_dir / "esm2_t12_35m_unpooled_tokens.npz", allow_pickle=True) as esm_npz:
        if f"{prefix}_ids" in esm_npz:
            assert np.array_equal(esm_npz[f"{prefix}_ids"].astype(str), expected_ids), "ESM-2 peptide_id alignment mismatch"
        pep_pooled = _extract_npz_array(esm_npz, [f"{prefix}_pooled", f"X_{prefix}", prefix])
        pep_tokens = esm_npz[f"{prefix}_tokens"].astype(np.float32) if f"{prefix}_tokens" in esm_npz else None
        pep_mask = esm_npz[f"{prefix}_mask"].astype(np.int8) if f"{prefix}_mask" in esm_npz else None

    with np.load(features_dir / "chemberta_mtr_unpooled_tokens.npz", allow_pickle=True) as chem_npz:
        if f"{prefix}_ids" in chem_npz:
            assert np.array_equal(chem_npz[f"{prefix}_ids"].astype(str), expected_ids), "ChemBERTa peptide_id alignment mismatch"
        mol_pooled = _extract_npz_array(chem_npz, [f"{prefix}_pooled", f"X_{prefix}", prefix])
        mol_tokens = chem_npz[f"{prefix}_tokens"].astype(np.float16) if f"{prefix}_tokens" in chem_npz else None
        mol_mask = chem_npz[f"{prefix}_mask"].astype(np.int8) if f"{prefix}_mask" in chem_npz else None

    with np.load(features_dir / "pep_taste_predictor_features_432d.npz", allow_pickle=True) as bio432_npz:
        if f"{prefix}_ids" in bio432_npz:
            assert np.array_equal(bio432_npz[f"{prefix}_ids"].astype(str), expected_ids), "Bio432 peptide_id alignment mismatch"
        bio432 = bio432_npz[f"X_{prefix}"].astype(np.float32)
        feat_names = list(bio432_npz["feature_names"])

    bio16_idx = [feat_names.index(col) for col in BIO16_COLS]
    bio16_only = bio432[:, bio16_idx].astype(np.float32)

    rich_path = features_dir / "rich_chem_88d.npz"
    if rich_path.exists():
        with np.load(rich_path, allow_pickle=True) as rc:
            if f"{prefix}_ids" in rc:
                assert np.array_equal(rc[f"{prefix}_ids"].astype(str), expected_ids), "RichChem88 peptide_id alignment mismatch"
            rich88 = rc[f"X_{prefix}"].astype(np.float32)
            len_feat = rc[f"len_{prefix}"].astype(np.float32)
        rich104 = np.hstack([bio16_only, rich88]).astype(np.float32)
        conv130, cont_idx_130, bin_idx_130 = build_conventional_130d_matrix(
            rich104, df["sequence"].astype(str).tolist()
        )
    else:
        rich104 = bio16_only
        conv130 = bio16_only
        cont_idx_130, bin_idx_130 = list(range(bio16_only.shape[1])), []
        len_feat = derive_len_feat_from_bio_np(bio16_only)

    out: Dict[str, Any] = {
        "split": split,
        "df": df,
        "peptide_ids": df["peptide_id"].astype(str).tolist(),
        "sequences": df["sequence"].astype(str).tolist(),
        "canonical_smiles": df["canonical_smiles"].astype(str).tolist(),
        "y": df[TASTES].values.astype(int),
        "clusters": df[cluster_col].values,
        "folds": folds,
        "pep": pep_pooled,
        "mol": mol_pooled,
        "bio16": conv130,
        "conv130": conv130,
        "rich104": rich104,
        "cont_idx": cont_idx_130,
        "bin_idx": bin_idx_130,
        "bio16_only": bio16_only,
        "len_feat": len_feat,
        "bio432": bio432,
        "pep_tokens": pep_tokens,
        "pep_mask": pep_mask,
        "mol_tokens": mol_tokens,
        "mol_mask": mol_mask,
        "pep_prefix": None,
        "pep_prefix_mask": None,
        "mol_prefix": None,
        "mol_prefix_mask": None,
        "mol_tyche": None,
        "mol_tyche_tokens": None,
        "mol_tyche_mask": None,
        "mol_tyche_prefix": None,
        "mol_tyche_prefix_mask": None,
    }

    ty_path = features_dir / "chemberta_tyche_k9_unpooled_tokens.npz"
    if ty_path.exists():
        with np.load(ty_path, allow_pickle=True) as ty:
            if f"{prefix}_pooled" in ty:
                out["mol_tyche"] = ty[f"{prefix}_pooled"].astype(np.float32)
            if f"{prefix}_tokens" in ty:
                out["mol_tyche_tokens"] = ty[f"{prefix}_tokens"].astype(np.float16)
            if f"{prefix}_mask" in ty:
                out["mol_tyche_mask"] = ty[f"{prefix}_mask"].astype(np.int8)

    ep_path = features_dir / "esm2_t12_35m_lora_prefix_l10.npz"
    if ep_path.exists():
        with np.load(ep_path, allow_pickle=True) as ep:
            if f"{prefix}_ids" in ep:
                assert np.array_equal(ep[f"{prefix}_ids"].astype(str), expected_ids), "ESM-2 LoRA prefix peptide_id mismatch"
            out["pep_prefix"] = ep[f"{prefix}_prefix"].astype(np.float32)
            out["pep_prefix_mask"] = ep[f"{prefix}_mask"].astype(np.int8)

    cp_path = features_dir / "chemberta_mtr_lora_prefix_l1.npz"
    if cp_path.exists():
        with np.load(cp_path, allow_pickle=True) as cp:
            if f"{prefix}_ids" in cp:
                assert np.array_equal(cp[f"{prefix}_ids"].astype(str), expected_ids), "ChemBERTa LoRA prefix peptide_id mismatch"
            out["mol_prefix"] = cp[f"{prefix}_prefix"].astype(np.float16)
            out["mol_prefix_mask"] = cp[f"{prefix}_mask"].astype(np.int8)

    tp_path = features_dir / "chemberta_tyche_k9_lora_prefix_l1.npz"
    if tp_path.exists():
        with np.load(tp_path, allow_pickle=True) as tp:
            if f"{prefix}_prefix" in tp:
                out["mol_tyche_prefix"] = tp[f"{prefix}_prefix"].astype(np.float16)
            if f"{prefix}_mask" in tp:
                out["mol_tyche_prefix_mask"] = tp[f"{prefix}_mask"].astype(np.int8)

    return out


def resolve_model_dir(results_dir: Path, model_name: str = "auto") -> Tuple[str, Path]:
    """
    Resolve which locked Crossavor experiment directory to interpret.
    When `model_name == 'auto'`, selects the top-ranked 5-fold CV arm from
    `cv_summary.csv`, checking both `results/` and `results/ablations/`.
    """
    if model_name and model_name.lower() != "auto":
        cand = results_dir / model_name
        if not cand.exists():
            cand = results_dir / "ablations" / model_name
        if not cand.exists():
            raise FileNotFoundError(f"Requested model directory not found under {results_dir}: {model_name}")
        return model_name, cand

    cv_csv = results_dir / "cv_summary.csv"
    if cv_csv.exists():
        df_cv = pd.read_csv(cv_csv)
        main_df = df_cv[df_cv["experiment"].astype(str).str.startswith("crossavor_")].copy()
        if len(main_df) > 0:
            sort_col = "cv_composite_ap_mcc05" if "cv_composite_ap_mcc05" in main_df.columns else "cv_macro_auprc"
            best_name = str(main_df.sort_values(sort_col, ascending=False).iloc[0]["experiment"])
            for cand in (results_dir / best_name, results_dir / "ablations" / best_name):
                if (cand / "checkpoints").exists():
                    return best_name, cand

    for fallback in ("crossavor_concat", "crossavor_main", "crossavor_bilinear", "crossavor_cross_attn", "crossavor_gated"):
        for cand in (results_dir / fallback, results_dir / "ablations" / fallback):
            if (cand / "checkpoints").exists():
                return fallback, cand

    raise FileNotFoundError(f"No locked Crossavor checkpoints found under {results_dir}")


def load_crossavor_ensemble(
    exp_dir: Path,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """
    Load all trained Crossavor checkpoints (`seed*_fold*.pt` or `fold_*_seed_*.pt`)
    in strict eval mode with frozen parameters (supports both Split-PLR 130-d and
    legacy Rich104 checkpoints).
    """
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_paths = sorted(ckpt_dir.glob("*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

    loaded: List[Dict[str, Any]] = []
    for c_i, path in enumerate(ckpt_paths):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        if "sc_cont_mean" in ckpt and "cont_idx" in ckpt:
            hp = dict(ckpt["hp"])
            cont_idx = [int(i) for i in ckpt["cont_idx"]]
            bin_idx = [int(i) for i in ckpt["bin_idx"]]
            bio_dim = len(cont_idx) + len(bin_idx)
            model: Any = CrossavorSplitPLRModel(
                hp=hp,
                cont_idx=cont_idx,
                bin_idx=bin_idx,
                pep_dim=480,
                mol_dim=384,
                len_dim=4,
            ).to(device)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)

            mean_cont = np.asarray(ckpt["sc_cont_mean"], dtype=np.float32)
            scale_cont = np.asarray(ckpt["sc_cont_scale"], dtype=np.float32)
            scale_cont = np.where(scale_cont == 0.0, 1.0, scale_cont)

            mean_full = np.zeros(bio_dim, dtype=np.float32)
            scale_full = np.ones(bio_dim, dtype=np.float32)
            cont_mask = np.zeros(bio_dim, dtype=bool)
            mean_full[cont_idx] = mean_cont
            scale_full[cont_idx] = scale_cont
            cont_mask[cont_idx] = True

            loaded.append({
                "path": path,
                "is_split_plr": True,
                "fold": int(ckpt["fold"]),
                "seed_idx": int(ckpt.get("seed_idx", c_i)),
                "seed": int(ckpt.get("seed", 0)),
                "config": hp,
                "dims": {"pep_dim": 480, "mol_dim": 384, "bio_dim": bio_dim, "len_dim": 4},
                "cont_idx": cont_idx,
                "bin_idx": bin_idx,
                "model": model,
                "bio_dim": bio_dim,
                "use_pep_lora": bool(model.use_pep_lora),
                "use_mol_lora": bool(model.use_mol_lora),
                "uses_tokens": bool(model.uses_tokens),
                "tyche_mode": str(model.tyche_mode),
                "sc16_mean": mean_full,
                "sc16_scale": scale_full,
                "sc16_mean_t": torch.tensor(mean_full, dtype=torch.float32, device=device),
                "sc16_scale_t": torch.tensor(scale_full, dtype=torch.float32, device=device),
                "cont_mask_t": torch.tensor(cont_mask, dtype=torch.bool, device=device),
            })
        else:
            dims = ckpt["dims"]
            model = CrossavorModel(
                config=ckpt["config"],
                pep_dim=int(dims["pep_dim"]),
                mol_dim=int(dims["mol_dim"]),
                bio_dim=int(dims["bio_dim"]),
                len_dim=int(dims.get("len_dim", 4)),
            ).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)

            mean = np.asarray(ckpt["sc16_mean"], dtype=np.float32)
            scale = np.asarray(ckpt["sc16_scale"], dtype=np.float32)
            scale = np.where(scale == 0.0, 1.0, scale)

            loaded.append({
                "path": path,
                "is_split_plr": False,
                "fold": int(ckpt["fold"]),
                "seed_idx": int(ckpt["seed_idx"]),
                "seed": int(ckpt.get("seed", 0)),
                "config": dict(ckpt["config"]),
                "dims": dict(dims),
                "model": model,
                "bio_dim": int(len(mean)),
                "use_pep_lora": bool(model.use_pep_lora),
                "use_mol_lora": bool(model.use_mol_lora),
                "uses_tokens": bool(model.uses_tokens),
                "tyche_mode": str(model.tyche_mode),
                "sc16_mean": mean,
                "sc16_scale": scale,
                "sc16_mean_t": torch.tensor(mean, dtype=torch.float32, device=device),
                "sc16_scale_t": torch.tensor(scale, dtype=torch.float32, device=device),
                "cont_mask_t": None,
            })

    loaded.sort(key=lambda rec: (rec["fold"], rec["seed"], rec["seed_idx"]))
    return loaded


def scale_bio16_for_ckpt(
    bio16_raw: torch.Tensor,
    ckpt_rec: Dict[str, Any],
) -> torch.Tensor:
    """Apply exact differentiable per-fold standardization (continuous-only for Split-PLR, clip [-8, 8])."""
    d = int(ckpt_rec["sc16_mean_t"].shape[0])
    x = bio16_raw[:, :d]
    scaled = torch.clamp(
        (x - ckpt_rec["sc16_mean_t"].unsqueeze(0)) / ckpt_rec["sc16_scale_t"].unsqueeze(0),
        -8.0,
        8.0,
    )
    cmask = ckpt_rec.get("cont_mask_t")
    if cmask is not None:
        return torch.where(cmask.unsqueeze(0), scaled, x)
    return scaled


def forward_ckpt_tensor(
    ck: Dict[str, Any],
    pep_t: Optional[torch.Tensor] = None,
    mol_t: Optional[torch.Tensor] = None,
    bio_raw_t: Optional[torch.Tensor] = None,
    bio_scaled_t: Optional[torch.Tensor] = None,
    len_t: Optional[torch.Tensor] = None,
    pep_tok_t: Optional[torch.Tensor] = None,
    pep_msk_t: Optional[torch.Tensor] = None,
    mol_tok_t: Optional[torch.Tensor] = None,
    mol_msk_t: Optional[torch.Tensor] = None,
    pep_pre_t: Optional[torch.Tensor] = None,
    pep_pmsk_t: Optional[torch.Tensor] = None,
    mol_pre_t: Optional[torch.Tensor] = None,
    mol_pmsk_t: Optional[torch.Tensor] = None,
    mol_tyche_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Unified differentiable forward pass for any Crossavor checkpoint across:
      - Split-PLR 130-d (`CrossavorSplitPLRModel`) and legacy `CrossavorModel`
      - all 4 fusion variants (`concat`, `gated`, `bilinear`, `cross_attn`)
      - Top-2 LoRA, 10-view Tyche TTA, LengthGate, and per-taste PLRSkip
    """
    model = ck["model"]
    if bio_scaled_t is not None:
        b_s = bio_scaled_t
    elif bio_raw_t is not None:
        b_s = scale_bio16_for_ckpt(bio_raw_t, ck)
    else:
        b_s = None

    if len_t is None and bio_raw_t is not None:
        len_t = derive_len_feat_from_bio_t(bio_raw_t)

    if isinstance(model, CrossavorSplitPLRModel):
        assert len_t is not None
        return model(
            pep_prefix=pep_pre_t,
            pep_mask=pep_pmsk_t,
            mol_prefix=mol_pre_t,
            mol_mask=mol_pmsk_t,
            conv_emb=b_s,
            len_feat=len_t,
        )

    kw: Dict[str, Any] = {"bio16_emb": b_s, "len_feat": len_t}

    if model.use_pep:
        if model.use_pep_lora:
            assert pep_pre_t is not None and pep_pmsk_t is not None, "pep_prefix & mask required for pep LoRA checkpoint"
            kw["pep_prefix"] = pep_pre_t
            kw["pep_mask"] = pep_pmsk_t
        elif model.uses_tokens:
            assert pep_tok_t is not None and pep_msk_t is not None, "pep_tokens & mask required for cross_attn checkpoint"
            kw["pep_tokens"] = pep_tok_t
            kw["pep_mask"] = pep_msk_t
        else:
            kw["pep_emb"] = pep_t

    if model.use_mol:
        if model.use_mol_lora:
            assert mol_pre_t is not None and mol_pmsk_t is not None, "mol_prefix & mask required for mol LoRA checkpoint"
            kw["mol_prefix"] = mol_pre_t
            kw["mol_mask"] = mol_pmsk_t
        elif model.uses_tokens:
            assert mol_tok_t is not None and mol_msk_t is not None, "mol_tokens & mask required for cross_attn checkpoint"
            kw["mol_tokens"] = mol_tok_t
            kw["mol_mask"] = mol_msk_t
        else:
            kw["mol_emb"] = mol_t
            if model.tyche_mode != "canonical" and mol_tyche_t is not None:
                kw["mol_tyche_emb"] = mol_tyche_t

    return model(**kw)


def _slice_opt_tensor(
    arr: Optional[np.ndarray],
    start: int,
    end: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if arr is None:
        return None
    return torch.tensor(arr[start:end], dtype=dtype, device=device)


def score_crossavor(
    loaded_ckpts: Sequence[Dict[str, Any]],
    pep: np.ndarray,
    mol: np.ndarray,
    bio16: np.ndarray,
    folds: Optional[np.ndarray] = None,
    fold_matched: bool = False,
    batch_size: int = 256,
    return_per_ckpt: bool = False,
    len_feat: Optional[np.ndarray] = None,
    pep_tokens: Optional[np.ndarray] = None,
    pep_mask: Optional[np.ndarray] = None,
    mol_tokens: Optional[np.ndarray] = None,
    mol_mask: Optional[np.ndarray] = None,
    pep_prefix: Optional[np.ndarray] = None,
    pep_prefix_mask: Optional[np.ndarray] = None,
    mol_prefix: Optional[np.ndarray] = None,
    mol_prefix_mask: Optional[np.ndarray] = None,
    mol_tyche: Optional[np.ndarray] = None,
    mol_tyche_tokens: Optional[np.ndarray] = None,
    mol_tyche_mask: Optional[np.ndarray] = None,
    mol_tyche_prefix: Optional[np.ndarray] = None,
    mol_tyche_prefix_mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Score Crossavor checkpoints on a batch of multimodal representations
    (supporting Rich104, LengthGate, cross_attn tokens, 10-view Tyche TTA, and Top-2 LoRA).
    """
    n_samples = len(bio16)
    device = loaded_ckpts[0]["sc16_mean_t"].device
    if len_feat is None:
        len_feat = derive_len_feat_from_bio_np(bio16)

    if fold_matched:
        if folds is None:
            raise ValueError("folds must be provided when fold_matched=True")
        folds_arr = np.asarray(folds, dtype=int)
        probs = np.zeros((n_samples, len(TASTES)), dtype=np.float32)
        logits = np.zeros((n_samples, len(TASTES)), dtype=np.float32)
        by_fold: Dict[int, List[Dict[str, Any]]] = {}
        for ck in loaded_ckpts:
            by_fold.setdefault(ck["fold"], []).append(ck)
        n_seeds_max = max((len(v) for v in by_fold.values()), default=0)
        per_seed_logits = np.full((n_seeds_max, n_samples, len(TASTES)), np.nan, dtype=np.float32) if return_per_ckpt else None
        per_seed_probs = np.full((n_seeds_max, n_samples, len(TASTES)), np.nan, dtype=np.float32) if return_per_ckpt else None

        for fold_id, fold_ckpts in by_fold.items():
            idx = np.where(folds_arr == fold_id)[0]
            if len(idx) == 0:
                continue
            sub = score_crossavor(
                fold_ckpts,
                pep[idx],
                mol[idx],
                bio16[idx],
                fold_matched=False,
                batch_size=batch_size,
                return_per_ckpt=return_per_ckpt,
                len_feat=len_feat[idx],
                pep_tokens=pep_tokens[idx] if pep_tokens is not None else None,
                pep_mask=pep_mask[idx] if pep_mask is not None else None,
                mol_tokens=mol_tokens[idx] if mol_tokens is not None else None,
                mol_mask=mol_mask[idx] if mol_mask is not None else None,
                pep_prefix=pep_prefix[idx] if pep_prefix is not None else None,
                pep_prefix_mask=pep_prefix_mask[idx] if pep_prefix_mask is not None else None,
                mol_prefix=mol_prefix[idx] if mol_prefix is not None else None,
                mol_prefix_mask=mol_prefix_mask[idx] if mol_prefix_mask is not None else None,
                mol_tyche=mol_tyche[idx] if mol_tyche is not None else None,
                mol_tyche_tokens=mol_tyche_tokens[idx] if mol_tyche_tokens is not None else None,
                mol_tyche_mask=mol_tyche_mask[idx] if mol_tyche_mask is not None else None,
                mol_tyche_prefix=mol_tyche_prefix[idx] if mol_tyche_prefix is not None else None,
                mol_tyche_prefix_mask=mol_tyche_prefix_mask[idx] if mol_tyche_prefix_mask is not None else None,
            )
            probs[idx] = sub["probs"]
            logits[idx] = sub["logits"]
            if return_per_ckpt and per_seed_logits is not None and per_seed_probs is not None:
                k_f = sub["per_ckpt_logits"].shape[0]
                per_seed_logits[:k_f, idx, :] = sub["per_ckpt_logits"]
                per_seed_probs[:k_f, idx, :] = sub["per_ckpt_probs"]
        out_fm: Dict[str, np.ndarray] = {"probs": probs, "logits": logits}
        if return_per_ckpt and per_seed_logits is not None and per_seed_probs is not None:
            out_fm["per_ckpt_logits"] = per_seed_logits
            out_fm["per_ckpt_probs"] = per_seed_probs
        return out_fm

    n_ck = len(loaded_ckpts)
    per_ckpt_logits = np.zeros((n_ck, n_samples, len(TASTES)), dtype=np.float32)
    per_ckpt_probs = np.zeros((n_ck, n_samples, len(TASTES)), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            end = min(n_samples, start + batch_size)
            pep_t = torch.tensor(pep[start:end], dtype=torch.float32, device=device)
            mol_t = torch.tensor(mol[start:end], dtype=torch.float32, device=device)
            b16_t = torch.tensor(bio16[start:end], dtype=torch.float32, device=device)
            len_t = torch.tensor(len_feat[start:end], dtype=torch.float32, device=device)
            ptok_t = _slice_opt_tensor(pep_tokens, start, end, torch.float32, device)
            pmsk_t = _slice_opt_tensor(pep_mask, start, end, torch.int8, device)
            mtok_t = _slice_opt_tensor(mol_tokens, start, end, torch.float16, device)
            mmsk_t = _slice_opt_tensor(mol_mask, start, end, torch.int8, device)
            ppre_t = _slice_opt_tensor(pep_prefix, start, end, torch.float32, device)
            ppmsk_t = _slice_opt_tensor(pep_prefix_mask, start, end, torch.int8, device)
            mpre_t = _slice_opt_tensor(mol_prefix, start, end, torch.float16, device)
            mpmsk_t = _slice_opt_tensor(mol_prefix_mask, start, end, torch.int8, device)
            mty_t = _slice_opt_tensor(mol_tyche, start, end, torch.float32, device)

            for c_idx, ck in enumerate(loaded_ckpts):
                m_obj = ck["model"]
                is_split_model = isinstance(m_obj, CrossavorSplitPLRModel)
                uses_prefix_mol = bool(is_split_model or m_obj.use_mol_lora)
                tta_enabled = bool(ck["config"].get("use_tyche_tta", True)) if is_split_model else (m_obj.tyche_mode != "canonical")
                use_10view_tta = (
                    m_obj.use_mol
                    and tta_enabled
                    and (m_obj.uses_tokens or uses_prefix_mol)
                    and (
                        (uses_prefix_mol and mol_tyche_prefix is not None and mol_tyche_prefix_mask is not None)
                        or (not uses_prefix_mol and mol_tyche_tokens is not None and mol_tyche_mask is not None)
                    )
                )
                if use_10view_tta:
                    n_extra = (
                        int(mol_tyche_prefix.shape[1]) if (uses_prefix_mol and mol_tyche_prefix is not None)
                        else int(mol_tyche_tokens.shape[1])  # type: ignore[union-attr]
                    )
                    n_views = 1 + n_extra
                    acc_p = np.zeros((end - start, len(TASTES)), dtype=np.float64)
                    acc_l = np.zeros((end - start, len(TASTES)), dtype=np.float64)
                    for vk in range(n_views):
                        cur_mpre, cur_mpmsk = mpre_t, mpmsk_t
                        cur_mtok, cur_mmsk = mtok_t, mmsk_t
                        if vk > 0:
                            if uses_prefix_mol:
                                cur_mpre = torch.tensor(mol_tyche_prefix[start:end, vk - 1], dtype=torch.float16, device=device)  # type: ignore[index]
                                cur_mpmsk = torch.tensor(mol_tyche_prefix_mask[start:end, vk - 1], dtype=torch.int8, device=device)  # type: ignore[index]
                            else:
                                cur_mtok = torch.tensor(mol_tyche_tokens[start:end, vk - 1], dtype=torch.float16, device=device)  # type: ignore[index]
                                cur_mmsk = torch.tensor(mol_tyche_mask[start:end, vk - 1], dtype=torch.int8, device=device)  # type: ignore[index]
                        out_v = forward_ckpt_tensor(
                            ck,
                            pep_t=pep_t,
                            mol_t=mol_t,
                            bio_raw_t=b16_t,
                            len_t=len_t,
                            pep_tok_t=ptok_t,
                            pep_msk_t=pmsk_t,
                            mol_tok_t=cur_mtok,
                            mol_msk_t=cur_mmsk,
                            pep_pre_t=ppre_t,
                            pep_pmsk_t=ppmsk_t,
                            mol_pre_t=cur_mpre,
                            mol_pmsk_t=cur_mpmsk,
                            mol_tyche_t=mty_t,
                        )
                        acc_l += out_v.cpu().numpy()
                        acc_p += torch.sigmoid(out_v).cpu().numpy()
                    per_ckpt_logits[c_idx, start:end] = (acc_l / float(n_views)).astype(np.float32)
                    per_ckpt_probs[c_idx, start:end] = (acc_p / float(n_views)).astype(np.float32)
                else:
                    out_l = forward_ckpt_tensor(
                        ck,
                        pep_t=pep_t,
                        mol_t=mol_t,
                        bio_raw_t=b16_t,
                        len_t=len_t,
                        pep_tok_t=ptok_t,
                        pep_msk_t=pmsk_t,
                        mol_tok_t=mtok_t,
                        mol_msk_t=mmsk_t,
                        pep_pre_t=ppre_t,
                        pep_pmsk_t=ppmsk_t,
                        mol_pre_t=mpre_t,
                        mol_pmsk_t=mpmsk_t,
                        mol_tyche_t=mty_t,
                    )
                    per_ckpt_logits[c_idx, start:end] = out_l.cpu().numpy()
                    per_ckpt_probs[c_idx, start:end] = torch.sigmoid(out_l).cpu().numpy()

    res: Dict[str, np.ndarray] = {
        "probs": per_ckpt_probs.mean(axis=0).astype(np.float32),
        "logits": per_ckpt_logits.mean(axis=0).astype(np.float32),
    }
    if return_per_ckpt:
        res["per_ckpt_logits"] = per_ckpt_logits
        res["per_ckpt_probs"] = per_ckpt_probs
    return res


def score_crossavor_bundle(
    loaded_ckpts: Sequence[Dict[str, Any]],
    bundle: Dict[str, Any],
    indices: Optional[np.ndarray] = None,
    folds: Optional[np.ndarray] = None,
    fold_matched: bool = False,
    batch_size: int = 256,
    return_per_ckpt: bool = False,
    overrides: Optional[Dict[str, Optional[np.ndarray]]] = None,
) -> Dict[str, np.ndarray]:
    """Convenience wrapper scoring a `split_data` or `encoder.encode_sequences(...)` bundle with all Crossavor tensors."""
    keys = (
        "pep", "mol", "bio16", "len_feat",
        "pep_tokens", "pep_mask", "mol_tokens", "mol_mask",
        "pep_prefix", "pep_prefix_mask", "mol_prefix", "mol_prefix_mask",
        "mol_tyche", "mol_tyche_tokens", "mol_tyche_mask",
        "mol_tyche_prefix", "mol_tyche_prefix_mask",
    )
    eff_overrides = dict(overrides) if overrides is not None else {}
    # If caller explicitly disables `mol_tyche` (canonical-only WT vs mutant comparison),
    # disable 10-view Tyche token/prefix TTA as well unless explicitly provided.
    if "mol_tyche" in eff_overrides and eff_overrides["mol_tyche"] is None:
        for tk in ("mol_tyche_tokens", "mol_tyche_mask", "mol_tyche_prefix", "mol_tyche_prefix_mask"):
            eff_overrides.setdefault(tk, None)

    vals: Dict[str, Optional[np.ndarray]] = {}
    for k in keys:
        if k in eff_overrides:
            vals[k] = eff_overrides[k]
        else:
            arr = bundle.get(k)
            if arr is not None and indices is not None:
                arr = arr[indices]
            vals[k] = arr
    if folds is None and fold_matched:
        f_all = bundle.get("folds")
        folds = f_all[indices] if (f_all is not None and indices is not None) else f_all
    return score_crossavor(
        loaded_ckpts,
        pep=vals["pep"],        # type: ignore[arg-type]
        mol=vals["mol"],        # type: ignore[arg-type]
        bio16=vals["bio16"],    # type: ignore[arg-type]
        folds=folds,
        fold_matched=fold_matched,
        batch_size=batch_size,
        return_per_ckpt=return_per_ckpt,
        len_feat=vals["len_feat"],
        pep_tokens=vals["pep_tokens"],
        pep_mask=vals["pep_mask"],
        mol_tokens=vals["mol_tokens"],
        mol_mask=vals["mol_mask"],
        pep_prefix=vals["pep_prefix"],
        pep_prefix_mask=vals["pep_prefix_mask"],
        mol_prefix=vals["mol_prefix"],
        mol_prefix_mask=vals["mol_prefix_mask"],
        mol_tyche=vals["mol_tyche"],
        mol_tyche_tokens=vals["mol_tyche_tokens"],
        mol_tyche_mask=vals["mol_tyche_mask"],
        mol_tyche_prefix=vals["mol_tyche_prefix"],
        mol_tyche_prefix_mask=vals["mol_tyche_prefix_mask"],
    )


class LiveMultimodalEncoder:
    """
    Frozen ESM-2 35M + ChemBERTa-77M-MTR (canonical SMILES) + Split-PLR 130-d/LenGate4
    encoder producing pooled vectors, unpooled tokens, AND exact frozen-prefix hidden
    states (`hidden_states[10]` for ESM-2, `hidden_states[1]` for ChemBERTa) so live
    mutagenesis, truncations, and counterfactuals match trained LoRA/cross-attn checkpoints.
    Note: live mutant encoding uses canonical SMILES (matched against canonical WT scoring).
    """

    ESM_MAX_LEN = 18
    CHEM_MAX_LEN = 256

    def __init__(self, device: torch.device, seed: int = 42):
        self.device = device
        self.seed = seed
        self._esm_tok: Any = None
        self._esm_mod: Any = None
        self._cb_tok: Any = None
        self._cb_mod: Any = None
        self._seq_cache: Dict[str, Dict[str, Any]] = {}

    def ensure_esm(self) -> Tuple[Any, Any]:
        if self._esm_mod is None:
            logging.info("Loading frozen ESM-2 encoder (%s) on %s...", ESM2_MODEL_NAME, self.device)
            try:
                self._esm_tok = AutoTokenizer.from_pretrained(ESM2_MODEL_NAME, local_files_only=True)
                self._esm_mod = AutoModel.from_pretrained(ESM2_MODEL_NAME, local_files_only=True).to(self.device).eval()
            except Exception:
                self._esm_tok = AutoTokenizer.from_pretrained(ESM2_MODEL_NAME)
                self._esm_mod = AutoModel.from_pretrained(ESM2_MODEL_NAME).to(self.device).eval()
            for p in self._esm_mod.parameters():
                p.requires_grad_(False)
        return self._esm_tok, self._esm_mod

    def ensure_chemberta(self) -> Tuple[Any, Any]:
        if self._cb_mod is None:
            logging.info("Loading frozen ChemBERTa encoder (%s) on %s...", CHEMBERTA_MODEL_NAME, self.device)
            try:
                self._cb_tok = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL_NAME, local_files_only=True)
                self._cb_mod = AutoModel.from_pretrained(CHEMBERTA_MODEL_NAME, local_files_only=True).to(self.device).eval()
            except Exception:
                self._cb_tok = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL_NAME)
                self._cb_mod = AutoModel.from_pretrained(CHEMBERTA_MODEL_NAME).to(self.device).eval()
            for p in self._cb_mod.parameters():
                p.requires_grad_(False)
        return self._cb_tok, self._cb_mod

    def prefill_cache_from_split(self, split_data: Dict[str, Any]) -> None:
        """Seed the sequence cache with pre-extracted split features (including tokens & LoRA prefixes)."""
        for i, seq in enumerate(split_data["sequences"]):
            can = split_data["canonical_smiles"][i]
            entry: Dict[str, Any] = {
                "pep": split_data["pep"][i].copy(),
                "mol": split_data["mol"][i].copy(),
                "bio16": split_data["bio16"][i].copy(),
                "len_feat": split_data["len_feat"][i].copy(),
                "bio432": split_data["bio432"][i].copy(),
                "smiles": can,
            }
            for k in ("pep_tokens", "pep_mask", "mol_tokens", "mol_mask", "pep_prefix", "pep_prefix_mask", "mol_prefix", "mol_prefix_mask"):
                arr = split_data.get(k)
                if arr is not None:
                    entry[k] = arr[i].copy()
            self._seq_cache[str(seq).strip().upper()] = entry

    def encode_esm_full_batch(
        self,
        sequences: Sequence[str],
        batch_size: int = 128,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass ESM-2 encoding returning (pooled, tokens_18, mask_18, prefix_l10_18)."""
        tok, mod = self.ensure_esm()
        n = len(sequences)
        if n == 0:
            return (
                np.zeros((0, 480), dtype=np.float32),
                np.zeros((0, self.ESM_MAX_LEN, 480), dtype=np.float32),
                np.zeros((0, self.ESM_MAX_LEN), dtype=np.int8),
                np.zeros((0, self.ESM_MAX_LEN, 480), dtype=np.float32),
            )
        pooled_out = np.zeros((n, 480), dtype=np.float32)
        tok_out = np.zeros((n, self.ESM_MAX_LEN, 480), dtype=np.float32)
        msk_out = np.zeros((n, self.ESM_MAX_LEN), dtype=np.int8)
        pre_out = np.zeros((n, self.ESM_MAX_LEN, 480), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                batch = [str(s).strip().upper() for s in sequences[start : start + batch_size]]
                enc = tok(batch, padding=True, truncation=True, max_length=self.ESM_MAX_LEN, return_tensors="pt")
                ids = enc["input_ids"].to(self.device)
                mask = enc["attention_mask"].to(self.device)
                out = mod(input_ids=ids, attention_mask=mask, output_hidden_states=True, return_dict=True)
                hidden = out.last_hidden_state.masked_fill((mask == 0).unsqueeze(-1), 0.0)
                pre10 = out.hidden_states[10].masked_fill((mask == 0).unsqueeze(-1), 0.0)
                mask_f = mask.unsqueeze(-1).float()
                pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-8)
                b, seq_l = ids.shape
                pooled_out[start : start + b] = pooled.cpu().numpy().astype(np.float32)
                tok_out[start : start + b, :seq_l, :] = hidden.cpu().numpy().astype(np.float32)
                pre_out[start : start + b, :seq_l, :] = pre10.cpu().numpy().astype(np.float32)
                msk_out[start : start + b, :seq_l] = mask.cpu().numpy().astype(np.int8)
        return pooled_out, tok_out, msk_out, pre_out

    def encode_esm_batch(self, sequences: Sequence[str], batch_size: int = 128) -> np.ndarray:
        pooled, _, _, _ = self.encode_esm_full_batch(sequences, batch_size=batch_size)
        return pooled

    def encode_chemberta_full_batch(
        self,
        smiles_list: Sequence[str],
        batch_size: int = 128,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass ChemBERTa encoding returning (pooled, tokens_256, mask_256, prefix_l1_256)."""
        tok, mod = self.ensure_chemberta()
        n = len(smiles_list)
        if n == 0:
            return (
                np.zeros((0, 384), dtype=np.float32),
                np.zeros((0, self.CHEM_MAX_LEN, 384), dtype=np.float16),
                np.zeros((0, self.CHEM_MAX_LEN), dtype=np.int8),
                np.zeros((0, self.CHEM_MAX_LEN, 384), dtype=np.float16),
            )
        pooled_out = np.zeros((n, 384), dtype=np.float32)
        tok_out = np.zeros((n, self.CHEM_MAX_LEN, 384), dtype=np.float16)
        msk_out = np.zeros((n, self.CHEM_MAX_LEN), dtype=np.int8)
        pre_out = np.zeros((n, self.CHEM_MAX_LEN, 384), dtype=np.float16)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                batch = [str(s) for s in smiles_list[start : start + batch_size]]
                enc = tok(batch, padding=True, truncation=True, max_length=self.CHEM_MAX_LEN, return_tensors="pt")
                ids = enc["input_ids"].to(self.device)
                mask = enc["attention_mask"].to(self.device)
                out = mod(input_ids=ids, attention_mask=mask, output_hidden_states=True, return_dict=True)
                hidden = out.last_hidden_state.masked_fill((mask == 0).unsqueeze(-1), 0.0)
                pre1 = out.hidden_states[1].masked_fill((mask == 0).unsqueeze(-1), 0.0)
                mask_f = mask.unsqueeze(-1).float()
                pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-8)
                b, seq_l = ids.shape
                pooled_out[start : start + b] = pooled.cpu().numpy().astype(np.float32)
                tok_out[start : start + b, :seq_l, :] = hidden.cpu().numpy().astype(np.float16)
                pre_out[start : start + b, :seq_l, :] = pre1.cpu().numpy().astype(np.float16)
                msk_out[start : start + b, :seq_l] = mask.cpu().numpy().astype(np.int8)
        return pooled_out, tok_out, msk_out, pre_out

    def encode_chemberta_batch(self, smiles_list: Sequence[str], batch_size: int = 128) -> np.ndarray:
        pooled, _, _, _ = self.encode_chemberta_full_batch(smiles_list, batch_size=batch_size)
        return pooled

    def encode_sequences(
        self,
        sequences: Sequence[str],
        batch_size: int = 128,
    ) -> Dict[str, Any]:
        """Encode unique missing sequences across all Crossavor modalities (pooled + tokens + LoRA prefixes + Split-PLR 130-d + LenGate4)."""
        norm_seqs = [str(s).strip().upper() for s in sequences]
        missing = list(dict.fromkeys(
            s for s in norm_seqs
            if (s not in self._seq_cache) or ("pep_prefix" not in self._seq_cache[s])
        ))

        if missing:
            pep_embs, pep_toks, pep_msks, pep_pres = self.encode_esm_full_batch(missing, batch_size=batch_size)
            can_smiles = [sequence_to_canonical_smiles(s) for s in missing]
            mol_embs, mol_toks, mol_msks, mol_pres = self.encode_chemberta_full_batch(can_smiles, batch_size=batch_size)
            conv130_arr, len_arr, bio432_arr = extract_rich104_for_seqs(missing, can_smiles, include_schindler=True)

            for i, seq in enumerate(missing):
                self._seq_cache[seq] = {
                    "pep": pep_embs[i],
                    "mol": mol_embs[i],
                    "bio16": conv130_arr[i],
                    "len_feat": len_arr[i],
                    "bio432": bio432_arr[i],
                    "smiles": can_smiles[i],
                    "pep_tokens": pep_toks[i],
                    "pep_mask": pep_msks[i],
                    "mol_tokens": mol_toks[i],
                    "mol_mask": mol_msks[i],
                    "pep_prefix": pep_pres[i],
                    "pep_prefix_mask": pep_msks[i],
                    "mol_prefix": mol_pres[i],
                    "mol_prefix_mask": mol_msks[i],
                }

        bio_stack = np.stack([self._seq_cache[s]["bio16"] for s in norm_seqs], axis=0).astype(np.float32)
        return {
            "pep": np.stack([self._seq_cache[s]["pep"] for s in norm_seqs], axis=0).astype(np.float32),
            "mol": np.stack([self._seq_cache[s]["mol"] for s in norm_seqs], axis=0).astype(np.float32),
            "bio16": bio_stack,
            "conv130": bio_stack,
            "len_feat": np.stack([self._seq_cache[s]["len_feat"] for s in norm_seqs], axis=0).astype(np.float32),
            "bio432": np.stack([self._seq_cache[s]["bio432"] for s in norm_seqs], axis=0).astype(np.float32),
            "smiles": [self._seq_cache[s]["smiles"] for s in norm_seqs],
            "pep_tokens": np.stack([self._seq_cache[s]["pep_tokens"] for s in norm_seqs], axis=0).astype(np.float32),
            "pep_mask": np.stack([self._seq_cache[s]["pep_mask"] for s in norm_seqs], axis=0).astype(np.int8),
            "mol_tokens": np.stack([self._seq_cache[s]["mol_tokens"] for s in norm_seqs], axis=0).astype(np.float16),
            "mol_mask": np.stack([self._seq_cache[s]["mol_mask"] for s in norm_seqs], axis=0).astype(np.int8),
            "pep_prefix": np.stack([self._seq_cache[s]["pep_prefix"] for s in norm_seqs], axis=0).astype(np.float32),
            "pep_prefix_mask": np.stack([self._seq_cache[s]["pep_prefix_mask"] for s in norm_seqs], axis=0).astype(np.int8),
            "mol_prefix": np.stack([self._seq_cache[s]["mol_prefix"] for s in norm_seqs], axis=0).astype(np.float16),
            "mol_prefix_mask": np.stack([self._seq_cache[s]["mol_prefix_mask"] for s in norm_seqs], axis=0).astype(np.int8),
        }


def _discover_latest_baseline_dir(baselines_dir: Path, key: str) -> Optional[Path]:
    root = baselines_dir / key
    if not root.exists():
        return None
    if (root / "oof_predictions.csv").exists():
        return root
    runs = sorted(root.glob("final_*"))
    return runs[-1] if runs else None


class ComparatorSuite:
    """
    Fold-matched 5-fold ensembles for the Pep-Taste-Predictor comparator:
      - `extratrees`: Pep-Taste-Predictor ExtraTrees on 432-d descriptors
    Fits strictly on `datasets/train.csv` folds (zero test leakage) so mutants
    can be scored identically to Crossavor on both OOF (fold-matched) and Test (5-fold mean).
    """

    def __init__(self, project_root: Path = PROJECT_ROOT, seed: int = 42):
        self.project_root = project_root
        self.seed = seed
        self.et_models: Dict[int, Tuple[StandardScaler, MultiOutputClassifier]] = {}
        self._train_conv130: Optional[np.ndarray] = None
        self._train_cont_idx: Optional[List[int]] = None
        self._train_y: Optional[np.ndarray] = None
        self._train_folds: Optional[np.ndarray] = None
        self._fitted = False

    def fit(self, train_data: Optional[Dict[str, Any]] = None) -> "ComparatorSuite":
        if self._fitted:
            return self
        if train_data is None:
            train_data = load_split_data("oof", project_root=self.project_root, verify_integrity=False)

        self._train_conv130 = train_data["bio16"].astype(np.float32).copy()
        self._train_cont_idx = list(train_data.get("cont_idx", [])) or None
        self._train_y = train_data["y"].astype(int).copy()
        self._train_folds = train_data["folds"].astype(int).copy() if train_data.get("folds") is not None else None

        x432 = train_data["bio432"].astype(np.float64)
        y = train_data["y"]
        folds = train_data["folds"]
        assert folds is not None

        et_params: Dict[str, Any] = {
            "n_estimators": 250,
            "max_depth": None,
            "min_samples_split": 3,
            "min_samples_leaf": 4,
            "max_features": 0.6,
            "class_weight": None,
            "n_jobs": 4,
            "random_state": self.seed,
        }
        et_run = _discover_latest_baseline_dir(self.project_root / "results" / "baselines", "pep_taste_predictor")
        if et_run is not None:
            for fname in ("best_hyperparameters.json", "best_params.json"):
                hp_path = et_run / fname
                if hp_path.exists():
                    try:
                        raw = json.loads(hp_path.read_text(encoding="utf-8"))
                        bp = raw.get("best_params", raw) if isinstance(raw, dict) else {}
                        for key in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "class_weight"):
                            if key in bp:
                                et_params[key] = bp[key]
                        break
                    except Exception:
                        pass

        for fold_id in sorted(np.unique(folds).tolist()):
            tr_mask = folds != fold_id
            sc_et = StandardScaler().fit(x432[tr_mask])
            et_base = ExtraTreesClassifier(**{**et_params, "random_state": self.seed + int(fold_id)})
            et_clf = MultiOutputClassifier(et_base, n_jobs=1)
            et_clf.fit(sc_et.transform(x432[tr_mask]), y[tr_mask])
            self.et_models[int(fold_id)] = (sc_et, et_clf)

        self._fitted = True
        return self

    def get_fold_conv_baselines(
        self,
        cont_idx: Optional[Sequence[int]] = None,
        bio_dim: Optional[int] = None,
    ) -> Dict[int, np.ndarray]:
        """Return per-fold on-manifold IG baseline x0 (0.0 on standardized cont_idx, fold-train prevalence on bin_idx)."""
        if self._train_conv130 is None or self._train_folds is None:
            self.fit()
        assert self._train_conv130 is not None and self._train_folds is not None
        x_conv = self._train_conv130
        d = int(bio_dim) if bio_dim is not None else int(x_conv.shape[1])
        x_conv = x_conv[:, :d]
        c_set = set(int(i) for i in cont_idx) if cont_idx is not None else set(range(d))
        baselines: Dict[int, np.ndarray] = {}
        for fold_id in sorted(np.unique(self._train_folds).tolist()):
            tr = self._train_folds != fold_id
            x0 = np.zeros(d, dtype=np.float32)
            for k in range(d):
                if k not in c_set:
                    x0[k] = float(np.mean(x_conv[tr, k]))
            baselines[int(fold_id)] = x0
        return baselines

    def get_lr_bio16_coefficients(
        self,
        train_data: Optional[Dict[str, Any]] = None,
        bio_dim: Optional[int] = None,
        cont_idx: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Fit companion 5-fold LogisticRegression on Split-PLR-scaled conventional features (shape 5 x D)."""
        if train_data is not None:
            x_conv = train_data["bio16"].astype(np.float64)
            y = train_data["y"]
            folds = train_data["folds"]
            c_idx = list(cont_idx) if cont_idx is not None else list(train_data.get("cont_idx", []))
        else:
            if self._train_conv130 is None:
                self.fit()
            assert self._train_conv130 is not None and self._train_y is not None and self._train_folds is not None
            x_conv = self._train_conv130.astype(np.float64)
            y = self._train_y
            folds = self._train_folds
            c_idx = list(cont_idx) if cont_idx is not None else (list(self._train_cont_idx) if self._train_cont_idx else [])
        if bio_dim is not None and x_conv.shape[1] > int(bio_dim):
            x_conv = x_conv[:, : int(bio_dim)]
        d = int(x_conv.shape[1])
        c_idx = [i for i in c_idx if i < d]
        assert folds is not None
        fold_coefs: List[np.ndarray] = []
        for fold_id in sorted(np.unique(folds).tolist()):
            tr = folds != fold_id
            xs = x_conv[tr].copy()
            if c_idx and len(c_idx) < d:
                sc = StandardScaler().fit(xs[:, c_idx])
                xs[:, c_idx] = np.clip(sc.transform(xs[:, c_idx]), -8.0, 8.0)
            else:
                sc = StandardScaler().fit(xs)
                xs = np.clip(sc.transform(xs), -8.0, 8.0)
            row = []
            for j in range(len(TASTES)):
                clf = LogisticRegression(C=0.1, max_iter=1000, random_state=self.seed + int(fold_id))
                clf.fit(xs, y[tr, j])
                row.append(clf.coef_[0])
            fold_coefs.append(np.stack(row, axis=0))
        return np.mean(fold_coefs, axis=0).astype(np.float32)

    @staticmethod
    def _predict_multioutput_probs(clf: MultiOutputClassifier, x: np.ndarray) -> np.ndarray:
        raw = clf.predict_proba(x)
        cols = []
        for arr in raw:
            if arr.shape[1] == 2:
                cols.append(arr[:, 1])
            else:
                cols.append(np.zeros(len(x), dtype=np.float32))
        return np.column_stack(cols).astype(np.float32)

    def predict(
        self,
        bio432: np.ndarray,
        folds: Optional[np.ndarray] = None,
        fold_matched: bool = False,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        if not self._fitted:
            self.fit()
        x432 = np.asarray(bio432, dtype=np.float64)
        n_samples = len(x432)

        if fold_matched:
            if folds is None:
                raise ValueError("folds must be provided when fold_matched=True")
            folds_arr = np.asarray(folds, dtype=int)
            et_p = np.zeros((n_samples, len(TASTES)), dtype=np.float32)
            for fold_id, (sc_et, et_clf) in self.et_models.items():
                idx = np.where(folds_arr == fold_id)[0]
                if len(idx) == 0:
                    continue
                et_p[idx] = self._predict_multioutput_probs(et_clf, sc_et.transform(x432[idx]))
        else:
            et_list = [self._predict_multioutput_probs(clf, sc.transform(x432)) for sc, clf in self.et_models.values()]
            et_p = np.mean(et_list, axis=0).astype(np.float32)

        return {
            "extratrees": {"probs": et_p, "logits": safe_logit(et_p)},
        }


def load_cached_baseline_probs(
    key: str,
    split: str,
    peptide_ids: Sequence[str],
    project_root: Path = PROJECT_ROOT,
) -> Optional[Dict[str, np.ndarray]]:
    """Load cached OOF or test predictions for a baseline (e.g., `fart_finetuned`)."""
    run_dir = _discover_latest_baseline_dir(project_root / "results" / "baselines", key)
    if run_dir is None:
        return None
    csv_name = "oof_predictions.csv" if split == "oof" else "test_predictions.csv"
    pred_path = run_dir / csv_name
    if not pred_path.exists():
        return None
    df = pd.read_csv(pred_path)
    if "peptide_id" not in df.columns:
        return None
    df = df.set_index("peptide_id").loc[list(peptide_ids)].reset_index()
    prob_cols = [f"prob_{t}" for t in TASTES]
    if not all(c in df.columns for c in prob_cols):
        return None
    probs = df[prob_cols].values.astype(np.float32)
    return {"probs": probs, "logits": safe_logit(probs)}


def _parse_smiles_atom_output_order(mol: Any) -> List[int]:
    raw = mol.GetProp("_smilesAtomOutputOrder")
    cleaned = raw.strip().strip("[]").rstrip(",")
    return [int(x) for x in cleaned.split(",") if x.strip() != ""]


def align_smiles_tokens_to_atoms(
    smiles: str,
    tokenizer: Any,
    ref_mol: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Order-based heavy-atom alignment for ChemBERTa-77M-MTR SMILES tokens.

    ChemBERTa-77M-MTR strips brackets, explicit H, and chirality markers during
    tokenization, so heavy-atom tokens appear in exact left-to-right RDKit atom
    order (`len(heavy_tok_indices) == mol.GetNumAtoms()`). When `ref_mol` is
    provided, exact graph isomorphism maps view atoms back onto canonical
    `ref_mol` indices for exact canonical heavy-atom-to-residue mapping.
    """
    mol_view = Chem.MolFromSmiles(smiles)
    if mol_view is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    n_atoms = mol_view.GetNumAtoms()

    enc = tokenizer(smiles, truncation=False, add_special_tokens=True)
    input_ids = enc["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    heavy_tok_indices: List[int] = []
    syntax_tok_indices: List[int] = []
    special_tok_indices: List[int] = []
    special_ids = {tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id}

    for pos, (tid, tok_str) in enumerate(zip(input_ids, tokens)):
        if tid in special_ids:
            special_tok_indices.append(pos)
        elif tok_str in HEAVY_ATOM_TOKENS:
            heavy_tok_indices.append(pos)
        else:
            syntax_tok_indices.append(pos)

    assert len(heavy_tok_indices) == n_atoms, (
        f"Heavy-atom token count ({len(heavy_tok_indices)}) != RDKit GetNumAtoms ({n_atoms}) "
        f"for SMILES={smiles!r}"
    )

    if ref_mol is not None:
        match = mol_view.GetSubstructMatch(ref_mol, useChirality=False)
        assert len(match) == n_atoms, f"Graph isomorphism failed between view SMILES and ref_mol for {smiles!r}"
        view_to_ref = [0] * n_atoms
        for ref_idx, view_idx in enumerate(match):
            view_to_ref[view_idx] = ref_idx
        tok_to_ref_atom = {tok_pos: view_to_ref[r] for r, tok_pos in enumerate(heavy_tok_indices)}
    else:
        tok_to_ref_atom = {tok_pos: r for r, tok_pos in enumerate(heavy_tok_indices)}

    _ = Chem.MolToSmiles(mol_view, canonical=True)
    assert len(_parse_smiles_atom_output_order(mol_view)) == n_atoms

    return {
        "input_ids": input_ids,
        "tokens": tokens,
        "n_atoms": n_atoms,
        "heavy_tok_indices": heavy_tok_indices,
        "syntax_tok_indices": syntax_tok_indices,
        "special_tok_indices": special_tok_indices,
        "tok_to_ref_atom": tok_to_ref_atom,
    }


def map_peptide_atoms_to_residues_and_groups(
    seq: str,
    canonical_smiles: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build authoritative RDKit Mol from peptide sequence via `Chem.MolFromSequence`
    and map every heavy atom `0..n_atoms-1` to its 0-based residue index, element
    symbol, and one of the 9 mutually exclusive biochemical functional groups.
    """
    s = str(seq).strip().upper()
    mol = Chem.MolFromSequence(s)
    if mol is None:
        raise ValueError(f"RDKit MolFromSequence failed for {s!r}")
    gen_can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    if canonical_smiles is not None:
        ref_can = Chem.MolToSmiles(Chem.MolFromSmiles(canonical_smiles), canonical=True, isomericSmiles=True)
        assert gen_can == ref_can, f"Canonical SMILES mismatch for {s}: {gen_can} vs {ref_can}"

    length = len(s)
    n_atoms = mol.GetNumAtoms()
    atom_res = np.zeros(n_atoms, dtype=np.int32)
    atom_group = np.zeros(n_atoms, dtype=np.int32)
    atom_elem: List[str] = []
    atom_pdb_name: List[str] = []

    g_idx = {name: i for i, name in enumerate(FUNCTIONAL_GROUPS)}
    backbone_names = {"N", "CA", "C", "O", "OXT"}

    for a_idx in range(n_atoms):
        atom = mol.GetAtomWithIdx(a_idx)
        info = atom.GetPDBResidueInfo()
        res_num = int(info.GetResidueNumber()) - 1
        res_aa = s[res_num]
        pname = info.GetName().strip()
        elem = atom.GetSymbol()

        atom_res[a_idx] = res_num
        atom_elem.append(elem)
        atom_pdb_name.append(pname)

        if pname in backbone_names:
            if res_num == 0 and pname == "N":
                grp = "nterm_amine"
            elif res_num == length - 1 and pname in {"C", "O", "OXT"}:
                grp = "cterm_carboxylate"
            else:
                grp = "amide_backbone"
        else:
            if res_aa in ("D", "E") and (
                (res_aa == "D" and pname in {"CG", "OD1", "OD2"})
                or (res_aa == "E" and pname in {"CD", "OE1", "OE2"})
            ):
                grp = "sidechain_carboxylate"
            elif res_aa in ("R", "K", "H") and (
                (res_aa == "R" and pname in {"NE", "CZ", "NH1", "NH2"})
                or (res_aa == "K" and pname == "NZ")
                or (res_aa == "H" and pname in {"ND1", "NE2", "CE1", "CD2", "CG"})
            ):
                grp = "sidechain_basic_N"
            elif res_aa in ("F", "Y", "W") and pname != "CB":
                grp = "aromatic_ring"
            elif res_aa in ("C", "M") and elem == "S":
                grp = "sulfur_sidechain"
            elif res_aa in ("S", "T", "N", "Q"):
                grp = "polar_uncharged"
            else:
                grp = "aliphatic_hydrophobic"
        atom_group[a_idx] = g_idx[grp]

    return {
        "mol": mol,
        "canonical_smiles": gen_can,
        "n_atoms": n_atoms,
        "atom_residue": atom_res,
        "atom_group": atom_group,
        "atom_element": atom_elem,
        "atom_pdb_name": atom_pdb_name,
    }


def map_view_tokens_to_residues(
    smiles: str,
    tokenizer: Any,
    ref_map: Dict[str, Any],
) -> Dict[str, Any]:
    """Assign every non-special SMILES token (heavy atoms + syntax) to residue `0..L-1`."""
    align = align_smiles_tokens_to_atoms(smiles, tokenizer, ref_mol=ref_map["mol"])
    atom_res = ref_map["atom_residue"]
    n_toks = len(align["input_ids"])
    tok_res = np.full(n_toks, -1, dtype=np.int32)
    tok_atom = np.full(n_toks, -1, dtype=np.int32)

    for tok_pos, ref_a in align["tok_to_ref_atom"].items():
        tok_atom[tok_pos] = ref_a
        tok_res[tok_pos] = int(atom_res[ref_a])

    syntax_set = set(align["syntax_tok_indices"])
    last_res = -1
    for pos in range(n_toks):
        if tok_res[pos] >= 0:
            last_res = int(tok_res[pos])
        elif pos in syntax_set and last_res >= 0:
            tok_res[pos] = last_res
    next_res = -1
    for pos in range(n_toks - 1, -1, -1):
        if tok_res[pos] >= 0:
            next_res = int(tok_res[pos])
        elif pos in syntax_set and tok_res[pos] < 0 and next_res >= 0:
            tok_res[pos] = next_res

    align["tok_residue"] = tok_res
    align["tok_ref_atom"] = tok_atom
    return align


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray([float(p) if np.isfinite(p) else 1.0 for p in p_values], dtype=np.float64)
    order = np.argsort(arr)
    ranked = arr[order]
    q_ranked = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / (i + 1.0)
        running_min = min(running_min, val)
        q_ranked[i] = min(1.0, running_min)
    out = np.empty(m, dtype=np.float64)
    out[order] = q_ranked
    return [round(float(x), 6) for x in out]


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> List[float]:
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 5), round(hi, 5)]


def cluster_bootstrap_mean(
    values: Sequence[float],
    clusters: Sequence[Any],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cluster-resampled mean, 95%/90% percentile CIs, and two-sided bootstrap p-value."""
    vals = np.asarray(values, dtype=np.float64)
    cl = np.asarray(clusters)
    valid = np.isfinite(vals)
    vals = vals[valid]
    cl = cl[valid]
    n_samples = int(len(vals))
    if n_samples == 0:
        return {
            "estimate": 0.0, "ci": [0.0, 0.0], "ci90": [0.0, 0.0],
            "p_two_sided": 1.0, "se": 0.0, "n_samples": 0, "n_clusters": 0,
        }

    uniq, inv = np.unique(cl, return_inverse=True)
    n_cl = int(len(uniq))
    cl_sums = np.bincount(inv, weights=vals, minlength=n_cl).astype(np.float64)
    cl_cnts = np.bincount(inv, minlength=n_cl).astype(np.float64)
    est = float(vals.mean())

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot_means = cl_sums[draws].sum(axis=1) / np.maximum(cl_cnts[draws].sum(axis=1), 1.0)

    ci95 = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]
    ci90 = [float(np.percentile(boot_means, 5.0)), float(np.percentile(boot_means, 95.0))]
    p_le = (float(np.sum(boot_means <= 0.0)) + 0.5) / (n_boot + 1.0)
    p_ge = (float(np.sum(boot_means >= 0.0)) + 0.5) / (n_boot + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "estimate": round(est, 5),
        "ci": [round(ci95[0], 5), round(ci95[1], 5)],
        "ci90": [round(ci90[0], 5), round(ci90[1], 5)],
        "p_two_sided": round(p_two, 6),
        "se": round(float(np.std(boot_means)), 5),
        "n_samples": n_samples,
        "n_clusters": n_cl,
    }


def cluster_bootstrap_rate(
    hits: Sequence[float],
    clusters: Sequence[Any],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cluster-bootstrapped concordance rate (0..1) and one-sided test vs. 0.50."""
    arr = np.asarray(hits, dtype=np.float64)
    cl = np.asarray(clusters)
    n_events = int(len(arr))
    if n_events == 0:
        return {
            "rate": 0.5, "hits": 0, "n_events": 0, "n_clusters": 0,
            "cluster_ci95": [0.0, 1.0], "exact_ci95": [0.0, 1.0], "p_gt_half": 1.0,
        }
    k_hits = int(np.sum(arr > 0.5))
    rate = float(arr.mean())
    uniq, inv = np.unique(cl, return_inverse=True)
    n_cl = int(len(uniq))
    cl_sums = np.bincount(inv, weights=arr, minlength=n_cl).astype(np.float64)
    cl_cnts = np.bincount(inv, minlength=n_cl).astype(np.float64)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot_rates = cl_sums[draws].sum(axis=1) / np.maximum(cl_cnts[draws].sum(axis=1), 1.0)

    ci95 = [round(float(np.percentile(boot_rates, 2.5)), 5), round(float(np.percentile(boot_rates, 97.5)), 5)]
    p_gt = float((np.sum(boot_rates <= 0.5) + 0.5) / (n_boot + 1.0))
    return {
        "rate": round(rate, 5),
        "hits": k_hits,
        "n_events": n_events,
        "n_clusters": n_cl,
        "cluster_ci95": ci95,
        "exact_ci95": clopper_pearson_ci(k_hits, n_events),
        "p_gt_half": round(p_gt, 6),
    }


def _partial_spearman_point(x: np.ndarray, y: np.ndarray, covar: np.ndarray) -> float:
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rc = stats.rankdata(covar)
    rc_c = rc - rc.mean()
    denom = float(np.dot(rc_c, rc_c))
    if denom > 1e-12:
        rx = rx - (float(np.dot(rx - rx.mean(), rc_c)) / denom) * rc_c
        ry = ry - (float(np.dot(ry - ry.mean(), rc_c)) / denom) * rc_c
    sx, sy = float(np.std(rx)), float(np.std(ry))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def cluster_bootstrap_partial_spearman(
    x: Sequence[float],
    y: Sequence[float],
    covar: Sequence[float],
    clusters: Sequence[Any],
    n_boot: int = 3000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cluster-bootstrapped partial Spearman correlation controlling for `covar`."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    ca = np.asarray(covar, dtype=np.float64)
    cl = np.asarray(clusters)
    valid = np.isfinite(xa) & np.isfinite(ya) & np.isfinite(ca)
    xa, ya, ca, cl = xa[valid], ya[valid], ca[valid], cl[valid]
    n_samples = int(len(xa))
    if n_samples < 5:
        return {
            "estimate": 0.0, "ci": [0.0, 0.0], "p_two_sided": 1.0,
            "n_samples": n_samples, "n_clusters": int(len(np.unique(cl))),
        }

    est = _partial_spearman_point(xa, ya, ca)
    uniq = np.unique(cl)
    c2idx = [np.where(cl == c)[0] for c in uniq]
    n_cl = len(uniq)
    rng = np.random.default_rng(seed)

    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([c2idx[i] for i in picked])
        boot_vals[b] = _partial_spearman_point(xa[idx], ya[idx], ca[idx])

    ci95 = [float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))]
    p_le = (float(np.sum(boot_vals <= 0.0)) + 0.5) / (n_boot + 1.0)
    p_ge = (float(np.sum(boot_vals >= 0.0)) + 0.5) / (n_boot + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "estimate": round(est, 5),
        "ci": [round(ci95[0], 5), round(ci95[1], 5)],
        "p_two_sided": round(p_two, 6),
        "n_samples": n_samples,
        "n_clusters": n_cl,
    }


def tost_equivalence_cluster(
    values: Sequence[float],
    clusters: Sequence[Any],
    margin: float,
    n_boot: int = 5000,
    seed: int = 42,
    informative: bool = True,
) -> Dict[str, Any]:
    """Two One-Sided Tests (TOST) equivalence via cluster-bootstrap 90% CI."""
    vals = np.asarray(values, dtype=np.float64)
    cl = np.asarray(clusters)
    valid = np.isfinite(vals)
    vals, cl = vals[valid], cl[valid]
    n_samples = int(len(vals))
    if n_samples == 0 or margin <= 0.0:
        return {
            "mean_delta": 0.0, "ci90": [0.0, 0.0], "margin": round(float(margin), 5),
            "p_tost": 1.0, "equivalent": False, "rejected_as_equivalent": False,
            "informative": False, "n_samples": n_samples, "n_clusters": 0,
        }

    uniq, inv = np.unique(cl, return_inverse=True)
    n_cl = int(len(uniq))
    cl_sums = np.bincount(inv, weights=vals, minlength=n_cl).astype(np.float64)
    cl_cnts = np.bincount(inv, minlength=n_cl).astype(np.float64)
    mean_d = float(vals.mean())

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot = cl_sums[draws].sum(axis=1) / np.maximum(cl_cnts[draws].sum(axis=1), 1.0)

    ci90 = [float(np.percentile(boot, 5.0)), float(np.percentile(boot, 95.0))]
    p_low = (float(np.sum(boot <= -margin)) + 0.5) / (n_boot + 1.0)
    p_high = (float(np.sum(boot >= +margin)) + 0.5) / (n_boot + 1.0)
    p_tost = float(max(p_low, p_high))
    equivalent = bool(informative and (ci90[0] > -margin) and (ci90[1] < margin))
    rejected = bool((ci90[0] >= margin) or (ci90[1] <= -margin))

    return {
        "mean_delta": round(mean_d, 5),
        "ci90": [round(ci90[0], 5), round(ci90[1], 5)],
        "margin": round(float(margin), 5),
        "p_tost": round(p_tost, 6),
        "equivalent": equivalent,
        "rejected_as_equivalent": rejected,
        "informative": bool(informative),
        "n_samples": n_samples,
        "n_clusters": n_cl,
    }


def vertex_bootstrap_pair_weights(
    idx_a: Sequence[int],
    idx_b: Sequence[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """Build peptide-level (vertex) bootstrap event weight matrix (B_valid, n_events).

    Resamples unique peptides with replacement and weights each pair event by the
    product of its two endpoints' multiplicities.
    """
    a = np.asarray(idx_a, dtype=int)
    b = np.asarray(idx_b, dtype=int)
    if len(a) == 0:
        return np.zeros((0, 0), dtype=np.float64), 0
    nodes = np.unique(np.concatenate([a, b]))
    n_nodes = int(len(nodes))
    idx_map = {int(v): i for i, v in enumerate(nodes)}
    ai = np.array([idx_map[int(x)] for x in a], dtype=int)
    bi = np.array([idx_map[int(x)] for x in b], dtype=int)

    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, len(a)), dtype=np.float64)
    for t in range(n_boot):
        w = np.bincount(rng.integers(0, n_nodes, size=n_nodes), minlength=n_nodes)
        W[t] = w[ai] * w[bi]
    ok = W.sum(axis=1) > 0.0
    return W[ok], n_nodes


def vertex_bootstrap_pair_rate(
    hits: Sequence[float],
    W: np.ndarray,
    n_peptides: int,
) -> Dict[str, Any]:
    """Summarize pair concordance rate with peptide-level (vertex) bootstrap 95% CI."""
    h = np.asarray(hits, dtype=np.float64)
    n_ev = int(len(h))
    if n_ev == 0 or len(W) == 0:
        return {
            "n_events": n_ev,
            "hits": 0,
            "rate": 0.0,
            "vertex_ci95": [0.0, 0.0],
            "cluster_ci95": [0.0, 0.0],
            "p_gt_05": 1.0,
            "n_unique_peptides": int(n_peptides),
        }
    denom = W.sum(axis=1)
    r = (W @ h) / denom
    lo, hi = np.percentile(r, [2.5, 97.5])
    p_gt_05 = float((np.sum(r <= 0.5) + 0.5) / (len(r) + 1.0))
    ci = [round(float(lo), 4), round(float(hi), 4)]
    return {
        "n_events": n_ev,
        "hits": int(np.sum(h > 0.5)),
        "rate": round(float(np.mean(h)), 4),
        "vertex_ci95": ci,
        "cluster_ci95": ci,
        "p_gt_05": round(p_gt_05, 6),
        "n_unique_peptides": int(n_peptides),
    }


def vertex_bootstrap_pair_mean(
    values: Sequence[float],
    W: np.ndarray,
    n_peptides: int,
) -> Dict[str, Any]:
    """Summarize paired event mean or model difference with vertex-bootstrap 95% CI."""
    v = np.asarray(values, dtype=np.float64)
    n_ev = int(len(v))
    if n_ev == 0 or len(W) == 0:
        return {
            "estimate": 0.0,
            "ci": [0.0, 0.0],
            "p_two_sided": 1.0,
            "n_events": n_ev,
            "n_unique_peptides": int(n_peptides),
        }
    denom = W.sum(axis=1)
    boot = (W @ v) / denom
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_le = (float(np.sum(boot <= 0.0)) + 0.5) / (len(boot) + 1.0)
    p_ge = (float(np.sum(boot >= 0.0)) + 0.5) / (len(boot) + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "estimate": round(float(np.mean(v)), 5),
        "ci": [round(float(lo), 5), round(float(hi), 5)],
        "p_two_sided": round(p_two, 6),
        "n_events": n_ev,
        "n_unique_peptides": int(n_peptides),
    }


def find_single_sub_pairs(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Find all unique intra-split single-substitution pairs (same length, Hamming distance 1)."""
    seqs = df["sequence"].astype(str).tolist()
    pids = df["peptide_id"].astype(str).tolist()
    y = df[TASTES].values.astype(int)
    cluster_col = "cv_cluster_id" if "cv_cluster_id" in df.columns else "cluster_id"
    clusters = df[cluster_col].values

    by_len: Dict[int, List[int]] = {}
    for idx, seq in enumerate(seqs):
        by_len.setdefault(len(seq), []).append(idx)

    pairs: List[Dict[str, Any]] = []
    for length, indices in sorted(by_len.items()):
        if length < 2 or len(indices) < 2:
            continue
        for pos_a in range(len(indices)):
            i = indices[pos_a]
            si = seqs[i]
            for pos_b in range(pos_a + 1, len(indices)):
                j = indices[pos_b]
                sj = seqs[j]
                diffs = [k for k in range(length) if si[k] != sj[k]]
                if len(diffs) == 1:
                    mut_pos = diffs[0]
                    pairs.append({
                        "idx_a": i,
                        "idx_b": j,
                        "pid_a": pids[i],
                        "pid_b": pids[j],
                        "seq_a": si,
                        "seq_b": sj,
                        "pos": mut_pos,
                        "aa_a": si[mut_pos],
                        "aa_b": sj[mut_pos],
                        "y_a": y[i].tolist(),
                        "y_b": y[j].tolist(),
                        "cluster_a": str(clusters[i]),
                        "cluster_b": str(clusters[j]),
                    })
    return pairs


def find_anagram_pairs(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Find all unique intra-split natural anagram pairs (identical AA composition, different order)."""
    seqs = df["sequence"].astype(str).tolist()
    pids = df["peptide_id"].astype(str).tolist()
    y = df[TASTES].values.astype(int)
    cluster_col = "cv_cluster_id" if "cv_cluster_id" in df.columns else "cluster_id"
    clusters = df[cluster_col].values

    by_comp: Dict[str, List[int]] = {}
    for idx, seq in enumerate(seqs):
        by_comp.setdefault("".join(sorted(seq)), []).append(idx)

    pairs: List[Dict[str, Any]] = []
    for indices in by_comp.values():
        if len(indices) < 2:
            continue
        for pos_a in range(len(indices)):
            i = indices[pos_a]
            for pos_b in range(pos_a + 1, len(indices)):
                j = indices[pos_b]
                if seqs[i] == seqs[j]:
                    continue
                pairs.append({
                    "idx_a": i,
                    "idx_b": j,
                    "pid_a": pids[i],
                    "pid_b": pids[j],
                    "seq_a": seqs[i],
                    "seq_b": seqs[j],
                    "y_a": y[i].tolist(),
                    "y_b": y[j].tolist(),
                    "cluster_a": str(clusters[i]),
                    "cluster_b": str(clusters[j]),
                })
    return pairs
