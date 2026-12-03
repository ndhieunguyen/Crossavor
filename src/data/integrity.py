"""
src/data/integrity.py
Structural Data Integrity Guard for Crossavor Benchmark
Verifies required dataset files, row counts, split disjointness, and
homology-grouped cross-validation cluster invariants before downstream feature
extraction, baseline training, or model execution proceeds.
"""

import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


def verify_dataset_integrity(project_root: Path = None, quiet: bool = False, require_test: bool = True) -> bool:
    """
    Verifies structural invariants for Crossavor datasets.
    If require_test is False, test.csv is treated as isolated during CV-only runs.
    Raises RuntimeError if any check fails.
    """
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent.parent

    datasets_dir = project_root / "datasets"
    train_path = datasets_dir / "train.csv"
    master_path = datasets_dir / "taste_peptides_multilabel.csv"

    for p in (master_path, train_path):
        if not p.exists():
            raise RuntimeError(f"Data integrity failure: Required dataset file missing: {p}")

    if not quiet:
        logging.info("Verifying Crossavor dataset structural invariants...")

    train_df = pd.read_csv(train_path)
    master_df = pd.read_csv(master_path)

    if require_test:
        test_path = datasets_dir / "test.csv"
        if not test_path.exists():
            raise RuntimeError(f"Data integrity failure: Required test file missing: {test_path}")
        test_df = pd.read_csv(test_path)

        if len(train_df) + len(test_df) != len(master_df):
            raise RuntimeError(
                f"Structural invariant violated: len(train)={len(train_df)} + len(test)={len(test_df)} != len(master)={len(master_df)}"
            )

        if "fold" in test_df.columns:
            raise RuntimeError("Structural invariant violated: 'fold' column found in test.csv! Test must be unpartitioned.")

        overlap = set(train_df["sequence"]).intersection(set(test_df["sequence"]))
        if overlap:
            raise RuntimeError(f"Structural invariant violated: {len(overlap)} exact sequences overlap between train and test!")

    if "cv_cluster_id" not in train_df.columns or "fold" not in train_df.columns:
        raise RuntimeError("Structural invariant violated: train.csv missing 'cv_cluster_id' or 'fold' column!")

    max_folds_per_cluster = int(train_df.groupby("cv_cluster_id")["fold"].nunique().max())
    if max_folds_per_cluster != 1:
        raise RuntimeError(f"Structural invariant violated: cv_cluster_id spans {max_folds_per_cluster} folds (expected 1)!")

    if not quiet:
        logging.info("  [OK] All Crossavor dataset structural invariants verified.")
    return True
