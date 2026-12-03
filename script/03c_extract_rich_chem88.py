#!/usr/bin/env python3
"""
script/03c_extract_rich_chem88.py
Extracts deterministic 88-d RichChem descriptors and 4-d LengthGate vectors
for both train.csv (N=947) and test.csv (N=166) into `features/rich_chem_88d.npz`.
Zero labels or cross-sample statistics are accessed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.integrity import verify_dataset_integrity
from src.features.rich_chem import (
    LEN_GATE_4_COLS,
    extract_length_gate_features,
    extract_rich_chem_88,
)


def main() -> None:
    verify_dataset_integrity(PROJECT_ROOT, require_test=True)
    train_df = pd.read_csv(PROJECT_ROOT / "datasets/train.csv")
    test_df = pd.read_csv(PROJECT_ROOT / "datasets/test.csv")

    X_tr, feat_names = extract_rich_chem_88(train_df)
    X_te, _ = extract_rich_chem_88(test_df)
    L_tr = extract_length_gate_features(train_df)
    L_te = extract_length_gate_features(test_df)

    assert np.all(np.isfinite(X_tr)) and np.all(np.isfinite(X_te))
    assert np.all(np.isfinite(L_tr)) and np.all(np.isfinite(L_te))

    out_path = PROJECT_ROOT / "features/rich_chem_88d.npz"
    np.savez_compressed(
        out_path,
        X_train=X_tr,
        X_test=X_te,
        len_train=L_tr,
        len_test=L_te,
        feature_names=np.array(feat_names, dtype=object),
        len_feature_names=np.array(LEN_GATE_4_COLS, dtype=object),
        train_ids=train_df["peptide_id"].values.astype(str),
        test_ids=test_df["peptide_id"].values.astype(str),
    )
    print(f"[OK] Saved {out_path}: X_train={X_tr.shape}, X_test={X_te.shape}, len_train={L_tr.shape}, len_test={L_te.shape}", flush=True)


if __name__ == "__main__":
    main()
