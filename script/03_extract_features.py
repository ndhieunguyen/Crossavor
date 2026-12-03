#!/usr/bin/env python3
"""
script/03_extract_features.py
Crossavor: Multimodal Feature Cache Extraction

Extracts cached representations from `datasets/train.csv` and `datasets/test.csv`:
  1. ESM-2 35M (`facebook/esm2_t12_35M_UR50D`, 480-d) -> features/esm2_t12_35m_unpooled_tokens.npz
  2. ChemBERTa-77M-MTR canonical SMILES (384-d)       -> features/chemberta_mtr_unpooled_tokens.npz
  3. ChemBERTa-77M-MTR 9 Tyche SMILES views (384-d)   -> features/chemberta_tyche_k9_unpooled_tokens.npz
  4. 432-d BioPython ProtParam + AAC + DPC + groups   -> features/pep_taste_predictor_features_432d.npz
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from Bio.SeqUtils.ProtParam import ProteinAnalysis

if torch.get_num_threads() > 4:
    torch.set_num_threads(4)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.integrity import verify_dataset_integrity
from src.data.tyche_generator import generate_tyche_variants
from src.features.token_extractors import (
    extract_chemberta_unpooled_tokens,
    extract_esm2_unpooled_tokens,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

DATA_DIR = PROJECT_ROOT / "datasets"
FEATURES_DIR = PROJECT_ROOT / "features"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
ALL_DIPEPTIDES = [a + b for a in AA_LIST for b in AA_LIST]
KD_SCALE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
PEP_TASTE_EXTRACTOR_TAG = "pep_taste_predictor_ref_v1"
PEP_TASTE_PREDICTOR_FEATURE_NAMES = (
    ["length", "mw", "pI", "aromaticity", "instability", "gravy", "charge"]
    + [f"AA_{aa}" for aa in AA_LIST]
    + [f"DPC_{dp}" for dp in ALL_DIPEPTIDES]
    + ["GRP_hydrophobic", "GRP_polar", "GRP_charged", "GRP_aromatic", "GRP_tiny"]
)


def extract_pep_432d(seq: str) -> np.ndarray:
    """Extract 432-d physicochemical + AAC + DPC + group descriptors for one sequence."""
    L = len(seq)
    feats = [float(L)]
    if L >= 2:
        try:
            ana = ProteinAnalysis(seq)
            mw, pi = ana.molecular_weight(), ana.isoelectric_point()
            aromaticity, instability = ana.aromaticity(), ana.instability_index()
            gravy, charge = ana.gravy(), ana.charge_at_pH(7.0)
        except Exception:
            mw, pi, aromaticity, instability, gravy, charge = 0.0, 7.0, 0.0, 0.0, 0.0, 0.0
    else:
        mw, pi, instability = 111.0, 7.0, 0.0
        aromaticity = 1.0 if seq in "FWY" else 0.0
        gravy = KD_SCALE.get(seq, 0.0)
        charge = 1.0 if seq in "KRH" else (-1.0 if seq in "DE" else 0.0)
    feats.extend([mw, pi, aromaticity, instability, gravy, charge])
    for aa in AA_LIST:
        feats.append(seq.count(aa) / L)
    denom = max(L - 1, 1)
    for dp in ALL_DIPEPTIDES:
        feats.append(seq.count(dp) / denom)
    for aas in ("AILMFWV", "STNQ", "DEKRH", "FWY", "AGSC"):
        feats.append(sum(seq.count(a) for a in aas) / L)
    return np.array(feats, dtype=np.float64)






def _is_valid_cache(path: Path, train_ids: np.ndarray, test_ids: np.ndarray) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=True) as d:
            return (
                np.array_equal(d.get("train_ids", []), train_ids)
                and np.array_equal(d.get("test_ids", []), test_ids)
            )
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Crossavor: From-scratch multimodal feature extraction")
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "core", "bio432"],
        help="Feature group to extract (default: all)",
    )
    parser.add_argument("--batch_size", type=int, default=64, help="Inference batch size (default: 64)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_existing", action="store_true", help="Skip existing feature caches with matching peptide IDs")
    parser.add_argument("--dry_run", action="store_true", help="Smoke test on 5 train + 2 test samples into features/dry_run/")
    args = parser.parse_args()
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        logging.warning(f"Requested device '{args.device}' unavailable; falling back to CPU.")
        args.device = "cpu"

    t_start = time.time()
    verify_dataset_integrity(PROJECT_ROOT, require_test=True)

    out_dir = (FEATURES_DIR / "dry_run") if args.dry_run else FEATURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_csv(TRAIN_CSV)
    df_test = pd.read_csv(TEST_CSV)
    if args.dry_run:
        df_train = df_train.head(5).copy().reset_index(drop=True)
        df_test = df_test.head(2).copy().reset_index(drop=True)

    train_ids = df_train["peptide_id"].values.astype(str)
    test_ids = df_test["peptide_id"].values.astype(str)
    train_seqs = df_train["sequence"].tolist()
    test_seqs = df_test["sequence"].tolist()
    train_smiles = df_train["canonical_smiles"].tolist()
    test_smiles = df_test["canonical_smiles"].tolist()

    extracted: List[str] = []

    if args.only in ("all", "core", "bio432"):
        p = out_dir / "pep_taste_predictor_features_432d.npz"
        if args.skip_existing and _is_valid_cache(p, train_ids, test_ids):
            logging.info(f"[SKIP] Verified cache exists: {p.relative_to(PROJECT_ROOT)}")
        else:
            X_tr = np.vstack([extract_pep_432d(s) for s in train_seqs]).astype(np.float32)
            X_te = np.vstack([extract_pep_432d(s) for s in test_seqs]).astype(np.float32)
            np.savez_compressed(
                p, X_train=X_tr, X_test=X_te, train_ids=train_ids, test_ids=test_ids,
                extractor_version=PEP_TASTE_EXTRACTOR_TAG,
                feature_names=np.array(PEP_TASTE_PREDICTOR_FEATURE_NAMES),
            )
            extracted.append(p.name)
            logging.info(f"Saved {p.relative_to(PROJECT_ROOT)}: train={X_tr.shape}, test={X_te.shape}")

    if args.only in ("all", "core"):
        p_esm = out_dir / "esm2_t12_35m_unpooled_tokens.npz"
        if not (args.skip_existing and _is_valid_cache(p_esm, train_ids, test_ids)):
            tr_tok, tr_msk, tr_pool, _ = extract_esm2_unpooled_tokens(train_seqs, max_len=18, batch_size=args.batch_size, device=args.device)
            te_tok, te_msk, te_pool, _ = extract_esm2_unpooled_tokens(test_seqs, max_len=18, batch_size=args.batch_size, device=args.device)
            assert np.all(tr_tok[tr_msk == 0] == 0.0) and np.all(te_tok[te_msk == 0] == 0.0)
            np.savez_compressed(
                p_esm, train_tokens=tr_tok, train_mask=tr_msk, train_pooled=tr_pool,
                test_tokens=te_tok, test_mask=te_msk, test_pooled=te_pool,
                train_ids=train_ids, test_ids=test_ids,
            )
            extracted.append(p_esm.name)
            logging.info(f"Saved {p_esm.relative_to(PROJECT_ROOT)}: train={tr_pool.shape}, test={te_pool.shape}")

        p_cb = out_dir / "chemberta_mtr_unpooled_tokens.npz"
        if not (args.skip_existing and _is_valid_cache(p_cb, train_ids, test_ids)):
            tr_tok, tr_msk, tr_pool, _ = extract_chemberta_unpooled_tokens(train_smiles, max_len=256, batch_size=args.batch_size, device=args.device)
            te_tok, te_msk, te_pool, _ = extract_chemberta_unpooled_tokens(test_smiles, max_len=256, batch_size=args.batch_size, device=args.device)
            assert np.all(tr_tok[tr_msk == 0] == 0.0) and np.all(te_tok[te_msk == 0] == 0.0)
            np.savez_compressed(
                p_cb, train_tokens=tr_tok, train_mask=tr_msk, train_pooled=tr_pool,
                test_tokens=te_tok, test_mask=te_msk, test_pooled=te_pool,
                train_ids=train_ids, test_ids=test_ids,
            )
            extracted.append(p_cb.name)
            logging.info(f"Saved {p_cb.relative_to(PROJECT_ROOT)}: train={tr_pool.shape}, test={te_pool.shape}")

        p_ty = out_dir / "chemberta_tyche_k9_unpooled_tokens.npz"
        if not (args.skip_existing and _is_valid_cache(p_ty, train_ids, test_ids)):
            df_both = pd.concat([df_train[["peptide_id", "canonical_smiles"]], df_test[["peptide_id", "canonical_smiles"]]], ignore_index=True)
            ty_map_path = out_dir / "tyche_k9_smiles_mapping.json"
            variants, _ = generate_tyche_variants(df_both, k=9, seed=args.seed, cache_json_path=ty_map_path)
            tr_smis = [variants[pid][k] for pid in train_ids for k in range(1, 10)]
            te_smis = [variants[pid][k] for pid in test_ids for k in range(1, 10)]
            tr_ft, tr_fm, tr_fp, _ = extract_chemberta_unpooled_tokens(
                tr_smis, max_len=320, batch_size=args.batch_size, device=args.device, dtype=np.float16
            )
            te_ft, te_fm, te_fp, _ = extract_chemberta_unpooled_tokens(
                te_smis, max_len=320, batch_size=args.batch_size, device=args.device, dtype=np.float16
            )
            tr_ty_tok = tr_ft.reshape(len(train_ids), 9, 320, tr_ft.shape[-1])
            tr_ty_msk = tr_fm.reshape(len(train_ids), 9, 320)
            tr_ty_pool = tr_fp.reshape(len(train_ids), 9, tr_fp.shape[-1])
            te_ty_tok = te_ft.reshape(len(test_ids), 9, 320, te_ft.shape[-1])
            te_ty_msk = te_fm.reshape(len(test_ids), 9, 320)
            te_ty_pool = te_fp.reshape(len(test_ids), 9, te_fp.shape[-1])
            np.savez_compressed(
                p_ty,
                train_tokens=tr_ty_tok, train_mask=tr_ty_msk, train_pooled=tr_ty_pool,
                test_tokens=te_ty_tok, test_mask=te_ty_msk, test_pooled=te_ty_pool,
                train_ids=train_ids, test_ids=test_ids,
            )
            extracted.append(p_ty.name)
            logging.info(f"Saved {p_ty.relative_to(PROJECT_ROOT)}: train={tr_ty_pool.shape}, test={te_ty_pool.shape}")

    logging.info(f"[DONE] Feature extraction completed ({len(extracted)} new archives) in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
