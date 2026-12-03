#!/usr/bin/env python3
"""
script/04_run_baselines.py
Crossavor Benchmark: Baseline Training and Evaluation Suite

Evaluated baselines:
  1. Pep-Taste-Predictor (open-source five-taste peptide predictor):
     - Feature space (432-d): 7 ProtParam descriptors, 20 AAC, 400 DPC, and 5 group ratios.
     - Sub-models:
       * 'as_published': 500 trees, class_weight='balanced', threshold=0.50.
       * 'pep_taste_predictor': 50-trial Optuna tuning over Folds 1-4.
  2. Fine-tuned FART ('fart_finetuned'): FartLabs/FART_Augmented fine-tuned end-to-end
     with a five-taste sigmoid head.
  3. Chance-level reference ('trivial_prevalence'): constant training-fold label prevalence.

Protocol summary (see `datasets/DATASET_PROTOCOL.md`):
  - Enforces schema and split-integrity checks via `verify_dataset_integrity`.
  - Uses `cv_cluster_id` (477 clusters) for 5-fold CV and `cluster_id` (131 components)
    for held-out test cluster bootstrapping (B = 2,000).
  - Tunes hyperparameters on Folds 1-4 (N = 738), with Fold 0 (N = 209) evaluated
    separately as a casein-rich cluster stress test.
  - Enforces a single-touch test-access ledger (`results/test_access_ledger.json`).
"""

import os
import sys
import json
import time
import fcntl
import random
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import optuna

from Bio.SeqUtils.ProtParam import ProteinAnalysis

import torch

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
    f1_score,
    accuracy_score,
    hamming_loss,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(4)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.integrity import verify_dataset_integrity

TASTE_COLS = ["bitter", "umami", "sweet", "sour", "salty"]
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
ALL_DIPEPTIDES = [a1 + a2 for a1 in AA_LIST for a2 in AA_LIST]

KD_SCALE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3
}



def set_seed(seed: int):
    """Set global random seeds for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_rel_path(path: Path) -> str:
    """Safely format path relative to PROJECT_ROOT if possible, else absolute."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


PEP_TASTE_EXTRACTOR_VERSION = "pep_taste_predictor_ref_v1"
PEP_TASTE_PREDICTOR_FEATURE_NAMES = (
    ["length", "mw", "pI", "aromaticity", "instability", "gravy", "charge"]
    + [f"AA_{aa}" for aa in AA_LIST]
    + [f"DPC_{dp}" for dp in ALL_DIPEPTIDES]
    + ["GRP_hydrophobic", "GRP_polar", "GRP_charged", "GRP_aromatic", "GRP_tiny"]
)


def extract_pep_taste_predictor_features(seq: str) -> np.ndarray:
    """
    Extract 432-dimensional feature vector exactly matching Pep-Taste-Predictor reference:
      1. Length (1)
      2. Physicochemical properties (6): mw, pI, aromaticity, instability, gravy, charge_pH7
      3. Amino Acid Composition (20): AAC across AA = 'ACDEFGHIKLMNPQRSTVWY'
      4. Dipeptide Composition (400): DPC across all 400 dipeptides
      5. Physicochemical Groups (5):
         - hydrophobic: 'AILMFWV'
         - polar: 'STNQ'
         - charged: 'DEKRH'
         - aromatic: 'FWY'
         - tiny: 'AGSC'
    Total: 1 + 6 + 20 + 400 + 5 = 432 dimensions.
    """
    L = len(seq)
    feats = [float(L)]
    if L >= 2:
        try:
            ana = ProteinAnalysis(seq)
            mw = ana.molecular_weight()
            pi = ana.isoelectric_point()
            aromaticity = ana.aromaticity()
            instability = ana.instability_index()
            gravy = ana.gravy()
            charge = ana.charge_at_pH(7.0)
        except Exception:
            mw, pi, aromaticity, instability, gravy, charge = 0.0, 7.0, 0.0, 0.0, 0.0, 0.0
    else:
        mw = 111.0
        pi = 7.0
        aromaticity = 1.0 if seq in "FWY" else 0.0
        instability = 0.0
        gravy = KD_SCALE.get(seq, 0.0)
        charge = 1.0 if seq in "KRH" else (-1.0 if seq in "DE" else 0.0)
    feats.extend([mw, pi, aromaticity, instability, gravy, charge])

    for aa in AA_LIST:
        feats.append(seq.count(aa) / L)

    denom = max(L - 1, 1)
    for dp in ALL_DIPEPTIDES:
        feats.append(seq.count(dp) / denom)

    groups = {
        "hydrophobic": "AILMFWV",
        "polar": "STNQ",
        "charged": "DEKRH",
        "aromatic": "FWY",
        "tiny": "AGSC"
    }
    for name, aas in groups.items():
        feats.append(sum(seq.count(a) for a in aas) / L)

    return np.array(feats, dtype=np.float64)


def get_or_create_pep_taste_features(
    df_train: pd.DataFrame,
    df_test: Optional[pd.DataFrame],
    features_dir: Path,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    """Cache and load 432-dimensional Pep-Taste-Predictor feature arrays."""
    features_dir.mkdir(parents=True, exist_ok=True)
    cache_path = features_dir / "pep_taste_predictor_features_432d.npz"

    train_ids = df_train["peptide_id"].values.astype(str)
    test_ids = df_test["peptide_id"].values.astype(str) if df_test is not None else None
    feature_names = PEP_TASTE_PREDICTOR_FEATURE_NAMES

    if cache_path.exists():
        try:
            data = np.load(cache_path, allow_pickle=True)
            cached_train_ids = data.get("train_ids", [])
            cached_version = str(data.get("extractor_version", ""))

            if (cached_version == PEP_TASTE_EXTRACTOR_VERSION) and np.array_equal(cached_train_ids, train_ids):
                X_train = data["X_train"]
                X_test = None
                if df_test is not None:
                    cached_test_ids = data.get("test_ids", [])
                    if (cached_version == PEP_TASTE_EXTRACTOR_VERSION) and np.array_equal(cached_test_ids, test_ids) and ("X_test" in data):
                        X_test = data["X_test"]
                    else:
                        logging.info(f"Extracting verified 432-d features for {len(df_test)} test peptides...")
                        X_test = np.vstack([extract_pep_taste_predictor_features(s) for s in df_test["sequence"]])
                logging.info(f"Loaded verified 432-d features from {safe_rel_path(cache_path)}")
                return X_train, X_test, feature_names
        except Exception as e:
            logging.warning(f"Cache check failed ({e}). Recomputing 432-d features...")

    logging.info(f"Extracting 432-d features for {len(df_train)} train peptides...")
    X_train = np.vstack([extract_pep_taste_predictor_features(s) for s in df_train["sequence"]])
    X_test = None
    if df_test is not None:
        logging.info(f"Extracting 432-d features for {len(df_test)} test peptides...")
        X_test = np.vstack([extract_pep_taste_predictor_features(s) for s in df_test["sequence"]])

    save_dict = {
        "X_train": X_train,
        "train_ids": train_ids,
        "extractor_version": PEP_TASTE_EXTRACTOR_VERSION,
        "feature_names": np.array(feature_names)
    }
    if X_test is not None:
        save_dict["X_test"] = X_test
        save_dict["test_ids"] = test_ids

    np.savez_compressed(cache_path, **save_dict)
    logging.info(f"Saved verified 432-d features to {safe_rel_path(cache_path)}")
    return X_train, X_test, feature_names












def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Compute comprehensive multilabel metrics across all 5 basic tastes.
    Macro-AUPRC is computed via average_precision_score (standard scikit-learn).
    """
    if thresholds is None:
        thresholds = np.full(5, 0.5)

    y_pred = (y_prob >= thresholds).astype(int)

    per_taste = {}
    auprcs = []
    aurocs = []
    mccs = []
    f1s = []

    for c, t in enumerate(TASTE_COLS):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        pred = y_pred[:, c]

        if yt.sum() > 0:
            ap = float(average_precision_score(yt, yp))
        else:
            ap = np.nan
        auprcs.append(ap)

        if 0 < yt.sum() < len(yt):
            try:
                auc = float(roc_auc_score(yt, yp))
            except ValueError:
                auc = np.nan
        else:
            auc = np.nan
        aurocs.append(auc)

        if len(np.unique(pred)) > 1 and len(np.unique(yt)) > 1:
            mcc = float(matthews_corrcoef(yt, pred))
        else:
            mcc = 0.0
        mccs.append(mcc)

        f1 = float(f1_score(yt, pred, zero_division=0))
        f1s.append(f1)

        per_taste[t] = {
            "auprc": ap,
            "roc_auc": auc,
            "mcc": mcc,
            "f1": f1,
            "threshold": float(thresholds[c]),
            "pos_count": int(yt.sum()),
            "prevalence": float(yt.mean())
        }

    macro_auprc = float(np.nanmean(auprcs))
    macro_auroc = float(np.nanmean(aurocs))
    macro_mcc = float(np.mean(mccs))
    macro_f1 = float(np.mean(f1s))

    subset_acc = float(accuracy_score(y_true, y_pred))
    hl = float(hamming_loss(y_true, y_pred))

    return {
        "macro_auprc": macro_auprc,
        "macro_auroc": macro_auroc,
        "macro_mcc": macro_mcc,
        "macro_f1": macro_f1,
        "subset_accuracy": subset_acc,
        "hamming_loss": hl,
        "per_taste": per_taste
    }


def paired_cluster_bootstrap(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clusters: np.ndarray,
    thresholds: np.ndarray,
    n_iterations: int = 2000,
    seed: int = 42
) -> Dict[str, Tuple[float, float]]:
    """
    Cluster-based bootstrap resampling on clusters to estimate 95% Confidence Intervals.
    Handles rare tastes with NaN if a resample has 0 positives.
    """
    rng = np.random.default_rng(seed)
    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters)

    cluster_to_idx = {c: np.where(clusters == c)[0] for c in unique_clusters}

    boot_auprcs = []
    boot_mccs = []

    for _ in range(n_iterations):
        resampled_clusters = rng.choice(unique_clusters, size=n_clusters, replace=True)
        resampled_idx = np.concatenate([cluster_to_idx[c] for c in resampled_clusters])

        y_boot_true = y_true[resampled_idx]
        y_boot_prob = y_prob[resampled_idx]

        m = compute_multilabel_metrics(y_boot_true, y_boot_prob, thresholds=thresholds)
        boot_auprcs.append(m["macro_auprc"])
        boot_mccs.append(m["macro_mcc"])

    boot_auprcs = np.array(boot_auprcs)
    boot_mccs = np.array(boot_mccs)

    valid_auprcs = boot_auprcs[~np.isnan(boot_auprcs)]
    valid_mccs = boot_mccs[~np.isnan(boot_mccs)]

    return {
        "macro_auprc_ci95": (
            float(np.percentile(valid_auprcs, 2.5)),
            float(np.percentile(valid_auprcs, 97.5))
        ),
        "macro_mcc_ci95": (
            float(np.percentile(valid_mccs, 2.5)),
            float(np.percentile(valid_mccs, 97.5))
        )
    }






class BaselineRunner:
    """Orchestrates feature loading, cross-validation, hyperparameter tuning, and test benchmarking."""

    def __init__(
        self,
        model_name: str,
        n_trials: int = 50,
        seed: int = 42,
        device: str = "cpu",
        dry_run: bool = False,
        final_test: bool = False,
        params_from: str = "",
        override_reason: str = "",
        results_dir: Optional[Path] = None,
        features_dir: Optional[Path] = None,
        ledger_path: Optional[Path] = None,
        test_csv_path: Optional[Path] = None
    ):
        self.model_name = model_name
        self.n_trials = 2 if dry_run else n_trials
        self.seed = seed
        self.device = device
        self.dry_run = dry_run
        self.final_test = final_test
        self.params_from = params_from
        self.override_reason = override_reason
        self.ledger_path = Path(ledger_path).resolve() if ledger_path else None
        self._custom_test_csv_path = Path(test_csv_path).resolve() if test_csv_path else None

        set_seed(self.seed)

        self.features_dir = (features_dir or (PROJECT_ROOT / "features")).resolve()
        self.timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

        if results_dir:
            self.results_dir = Path(results_dir).resolve()
        else:
            if self.dry_run:
                self.results_dir = (PROJECT_ROOT / f"results/dry_run/{model_name}").resolve()
            elif self.final_test:
                self.results_dir = (PROJECT_ROOT / f"results/baselines/{model_name}/final_{self.timestamp_str}").resolve()
            else:
                self.results_dir = (PROJECT_ROOT / f"results/baselines/{model_name}/validation_run_{self.timestamp_str}").resolve()

        self.results_dir.mkdir(parents=True, exist_ok=True)

        logging.info("Step 0: Verifying dataset integrity before execution...")
        verify_dataset_integrity(PROJECT_ROOT)

        self.train_csv_path = PROJECT_ROOT / "datasets/train.csv"
        self.test_csv_path = self._custom_test_csv_path or (PROJECT_ROOT / "datasets/test.csv")
        self.df_train = pd.read_csv(self.train_csv_path)

        assert "cv_cluster_id" in self.df_train.columns, "train.csv missing cv_cluster_id column!"
        assert "fold" in self.df_train.columns, "train.csv missing fold column!"
        spans = self.df_train.groupby("cv_cluster_id")["fold"].nunique()
        assert spans.max() == 1, f"Protocol violation: {len(spans[spans > 1])} cv_cluster_id span multiple folds!"

        self.df_test = None
        if self.final_test:
            self._verify_final_test_guards()
            logging.info("Gated flag --final_test verified: Loading held-out test set (test.csv)...")
            self.df_test = pd.read_csv(self.test_csv_path)
            assert "fold" not in self.df_test.columns, "Protocol violation: test.csv must NOT have a fold column!"
            assert len(self.df_test) == 166, f"Expected 166 test instances, found {len(self.df_test)}"

        self._load_features()

    def _verify_final_test_guards(self):
        """Enforces strict provenance and single-touch ledger on the final test set."""
        if not self.params_from:
            raise RuntimeError(
                "Protocol Violation: --final_test requires --params_from pointing to a valid "
                "completed Stage A validation run (best_hyperparameters.json or its folder)."
            )

        p_path = Path(self.params_from).resolve()
        if p_path.is_dir():
            p_file = p_path / "best_hyperparameters.json"
            manifest_file = p_path / "run_manifest.json"
        else:
            p_file = p_path
            manifest_file = p_path.parent / "run_manifest.json"

        if not p_file.exists():
            raise FileNotFoundError(f"Parameter file does not exist: {p_file}")

        if not manifest_file.exists():
            raise RuntimeError(
                f"Protocol Violation: Missing run_manifest.json in {manifest_file.parent}. "
                "Every parameter directory must include a valid run_manifest.json certifying provenance!"
            )

        try:
            with open(manifest_file, "r") as mf:
                mdata = json.load(mf)
        except Exception as e:
            raise RuntimeError(f"Protocol Violation: Unreadable run_manifest.json in {manifest_file.parent}: {e}")

        if mdata.get("dry_run", False):
            raise RuntimeError(
                f"Protocol Violation: Parameter file in {p_file.parent} was generated during a DRY RUN. "
                "Cannot evaluate final test with dry-run parameters!"
            )

        if mdata.get("model_name") != self.model_name:
            raise RuntimeError(
                f"Protocol Violation: Parameter file in {p_file.parent} was generated for model "
                f"'{mdata.get('model_name')}', but current model is '{self.model_name}'!"
            )

        if mdata.get("seed") != self.seed:
            raise RuntimeError(
                f"Protocol Violation: Parameter file was tuned at seed {mdata.get('seed')}, "
                f"but current final test run is configured with seed {self.seed}!"
            )

        try:
            with open(p_file, "r") as pf:
                pdata = json.load(pf)
        except Exception as e:
            raise RuntimeError(f"Protocol Violation: Unreadable best_hyperparameters.json: {e}")

        if pdata.get("dry_run", False):
            raise RuntimeError(f"Protocol Violation: {p_file} indicates dry_run=True!")
        if "model_name" in pdata and pdata["model_name"] != self.model_name:
            raise RuntimeError(
                f"Protocol Violation: Hyperparameters in {p_file} belong to model "
                f"'{pdata['model_name']}', not '{self.model_name}'!"
            )
        if "seed" in pdata and pdata["seed"] != self.seed:
            raise RuntimeError(
                f"Protocol Violation: Hyperparameters in {p_file} tuned at seed {pdata['seed']}, "
                f"but current seed is {self.seed}!"
            )

        ledger_path = getattr(self, "ledger_path", None) or (PROJECT_ROOT / "results/test_access_ledger.json")
        ledger_path.parent.mkdir(parents=True, exist_ok=True)

        with open(ledger_path, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            lf.seek(0)
            content = lf.read()
            ledger = json.loads(content) if content.strip() else []

            # Any prior access (completed or in-progress) consumes the single-touch test evaluation.
            existing_access = [
                entry for entry in ledger
                if entry.get("model_name") == self.model_name
                and entry.get("status") in ["completed", "in_progress", "ACCESSED"]
            ]
            if existing_access:
                if not self.override_reason:
                    prev_entry = existing_access[-1]
                    prev_time = prev_entry.get("timestamp", "earlier")
                    prev_status = prev_entry.get("status", "unknown")
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                    raise RuntimeError(
                        f"Protocol Violation: Model '{self.model_name}' has already consumed its single-touch "
                        f"test set evaluation (prior access status: '{prev_status}' recorded on {prev_time}). "
                        "Further test evaluations are strictly blocked unless an explicit --override_reason is provided and logged."
                    )
                else:
                    logging.warning(
                        f"OVERRIDE WARNING: Single-touch test set for '{self.model_name}' is being re-evaluated "
                        f"with logged reason: {self.override_reason}"
                    )

            # Record in-progress entry before reading test labels.
            entry = {
                "model_name": self.model_name,
                "status": "in_progress",
                "timestamp": datetime.now().isoformat(),
                "params_from": str(self.params_from),
                "seed": self.seed,
                "results_dir": safe_rel_path(self.results_dir),
                "override_reason": self.override_reason or None
            }
            ledger.append(entry)
            lf.seek(0)
            lf.truncate()
            json.dump(ledger, lf, indent=2)
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _record_test_ledger(self):
        """Finalize record in test access ledger upon final test completion."""
        ledger_path = getattr(self, "ledger_path", None) or (PROJECT_ROOT / "results/test_access_ledger.json")
        ledger_path.parent.mkdir(parents=True, exist_ok=True)

        with open(ledger_path, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            lf.seek(0)
            content = lf.read()
            ledger = json.loads(content) if content.strip() else []

            updated = False
            for entry in reversed(ledger):
                if entry.get("model_name") == self.model_name and entry.get("status") == "in_progress":
                    entry["status"] = "completed"
                    entry["completion_timestamp"] = datetime.now().isoformat()
                    updated = True
                    break

            if not updated:
                entry = {
                    "model_name": self.model_name,
                    "status": "completed",
                    "timestamp": datetime.now().isoformat(),
                    "params_from": str(self.params_from),
                    "seed": self.seed,
                    "results_dir": safe_rel_path(self.results_dir),
                    "override_reason": self.override_reason or None
                }
                ledger.append(entry)

            lf.seek(0)
            lf.truncate()
            json.dump(ledger, lf, indent=2)
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        logging.info(f"Finalized test access in ledger: {safe_rel_path(ledger_path)}")

    def _load_features(self):
        """Load or extract representations appropriate for the selected model family."""
        logging.info(f"Loading representations for baseline '{self.model_name}'...")
        if self.model_name in ["pep_taste_predictor", "as_published"]:
            X_tr, X_te, self.feat_names = get_or_create_pep_taste_features(
                self.df_train, self.df_test, self.features_dir
            )
            self.X_train = X_tr
            self.X_test = X_te

        elif self.model_name == "trivial_prevalence":
            self.X_train = np.zeros((len(self.df_train), 1), dtype=np.float32)
            self.X_test = np.zeros((len(self.df_test), 1), dtype=np.float32) if self.df_test is not None else None

    def evaluate_cv(self, params: Dict[str, Any], eval_fold_0: bool = False) -> Tuple[float, np.ndarray, Dict[str, Any]]:
        """
        Evaluate candidate parameters across CV Folds 1..4 (Selection Partition).
        Folds 1..4 drive model selection. Fold 0 is evaluated only when eval_fold_0=True.
        """
        y_train = self.df_train[TASTE_COLS].values
        folds = self.df_train["fold"].values
        n_samples = len(self.df_train)
        oof_probs = np.zeros((n_samples, 5), dtype=np.float32)

        sel_fold_auprcs = []
        fold_metrics = {}

        for f in range(1, 5):
            trn_idx = np.where(folds != f)[0]
            val_idx = np.where(folds == f)[0]

            yp_val = self._fit_predict_fold(trn_idx, val_idx, params)
            oof_probs[val_idx] = yp_val

            m = compute_multilabel_metrics(y_train[val_idx], yp_val)
            sel_fold_auprcs.append(m["macro_auprc"])
            fold_metrics[f"fold_{f}"] = m

        mean_sel_auprc = float(np.mean(sel_fold_auprcs))

        f0_auprc = np.nan
        m_f0 = None
        if eval_fold_0:
            trn_idx_f0 = np.where(folds != 0)[0]
            val_idx_f0 = np.where(folds == 0)[0]
            yp_val_f0 = self._fit_predict_fold(trn_idx_f0, val_idx_f0, params)
            oof_probs[val_idx_f0] = yp_val_f0
            m_f0 = compute_multilabel_metrics(y_train[val_idx_f0], yp_val_f0)
            f0_auprc = float(m_f0["macro_auprc"])
            fold_metrics["fold_0_diagnostic"] = m_f0

        summary = {
            "mean_selection_macro_auprc": mean_sel_auprc,
            "folds_1_to_4_auprcs": [float(x) for x in sel_fold_auprcs],
            "fold_0_casein_auprc": f0_auprc,
            "fold_metrics": fold_metrics
        }
        return mean_sel_auprc, oof_probs, summary

    def _fit_predict_fold(self, trn_idx: np.ndarray, val_idx: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        """Fit model on trn_idx and return predicted probabilities on val_idx."""
        y_train = self.df_train[TASTE_COLS].values
        yt_trn, yt_val = y_train[trn_idx], y_train[val_idx]

        if self.model_name in ["pep_taste_predictor", "as_published"]:
            scaler_type = params.get("scaler", "none")
            X_trn, X_val = self.X_train[trn_idx], self.X_train[val_idx]
            if scaler_type == "standard":
                scaler = StandardScaler()
                X_trn = scaler.fit_transform(X_trn)
                X_val = scaler.transform(X_val)

            clf = MultiOutputClassifier(ExtraTreesClassifier(
                n_estimators=params.get("n_estimators", 500 if self.model_name == "as_published" else 200),
                max_depth=params.get("max_depth", None),
                min_samples_split=params.get("min_samples_split", 2),
                min_samples_leaf=params.get("min_samples_leaf", 1),
                max_features=params.get("max_features", "sqrt"),
                criterion=params.get("criterion", "gini"),
                class_weight=params.get("class_weight", "balanced"),
                random_state=self.seed,
                n_jobs=4
            ))
            clf.fit(X_trn, yt_trn)
            probs = np.column_stack([p[:, 1] for p in clf.predict_proba(X_val)])
            return probs

        elif self.model_name == "trivial_prevalence":
            prev = yt_trn.mean(axis=0)
            return np.tile(prev, (len(val_idx), 1))

        raise ValueError(f"Unknown model_name: {self.model_name}")

    def run_optuna_study(self) -> Dict[str, Any]:
        """Optimize hyperparameters over Folds 1..4 with Macro-AUPRC as primary objective."""
        if self.model_name == "as_published":
            return {"n_estimators": 500, "class_weight": "balanced", "scaler": "none"}
        if self.model_name == "trivial_prevalence":
            return {}

        if self.params_from:
            p_path = Path(self.params_from).resolve()
            if p_path.is_dir():
                p_path = p_path / "best_hyperparameters.json"
            if p_path.exists():
                logging.info(f"Loading pre-tuned hyperparameters from {safe_rel_path(p_path)}...")
                with open(p_path, "r") as f:
                    data = json.load(f)
                return data["best_params"]

        def objective(trial: optuna.Trial) -> float:
            if self.model_name == "pep_taste_predictor":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                    "max_depth": trial.suggest_categorical("max_depth", [8, 15, 22, None]),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 8),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 4),
                    "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.4, 0.6]),
                    "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
                    "scaler": trial.suggest_categorical("scaler", ["none", "standard"])
                }
            else:
                params = {}

            score, _, _ = self.evaluate_cv(params, eval_fold_0=False)
            return score

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed))
        study.optimize(objective, n_trials=self.n_trials)

        logging.info(f"Optuna complete! Best Macro-AUPRC on Folds 1..4: {study.best_value:.4f}")
        logging.info(f"Optimal parameters: {study.best_params}")

        trials_df = study.trials_dataframe()
        trials_df.to_csv(self.results_dir / "optuna_study.csv", index=False)
        return study.best_params

    def run_benchmark(self):
        """Execute full benchmark protocol, save CV results, and run gated final test if enabled."""
        start_time = time.time()
        logging.info(f"=== Running Baseline Engine for Model: {self.model_name} ===")

        best_params = self.run_optuna_study()

        mean_sel_auprc, oof_probs, cv_summary = self.evaluate_cv(best_params, eval_fold_0=True)
        logging.info(f"Locked OOF Macro-AUPRC (Folds 1..4): {mean_sel_auprc:.4f}")
        f0_auprc = cv_summary['fold_0_casein_auprc']
        logging.info(f"Fold 0 Casein Diagnostic Macro-AUPRC: {f0_auprc:.4f}")

        y_train = self.df_train[TASTE_COLS].values
        folds = self.df_train["fold"].values
        f0_idx = np.where(folds == 0)[0]
        f0_prev = y_train[f0_idx].mean(axis=0)
        logging.info("Fold 0 Per-Taste Performance & Lift:")
        for c, t in enumerate(TASTE_COLS):
            t_auprc = cv_summary["fold_metrics"]["fold_0_diagnostic"]["per_taste"][t]["auprc"]
            prev = f0_prev[c]
            lift = (t_auprc / prev) if prev > 0 else np.nan
            logging.info(f"  {t.capitalize():<8}: AUPRC = {t_auprc:.4f} (Prevalence = {prev:.3f}, Lift = {lift:.2f}x)")

        sel_idx = np.where(folds > 0)[0]
        fixed_05 = np.full(5, 0.50, dtype=np.float32)

        oof_metrics_default = compute_multilabel_metrics(y_train[sel_idx], oof_probs[sel_idx], thresholds=fixed_05)

        oof_df = self.df_train[["peptide_id", "sequence", "fold", "cv_cluster_id"]].copy()
        for c, t in enumerate(TASTE_COLS):
            oof_df[f"true_{t}"] = y_train[:, c]
            oof_df[f"prob_{t}"] = oof_probs[:, c]
            oof_df[f"pred_{t}"] = (oof_probs[:, c] >= 0.50).astype(int)
        oof_df.to_csv(self.results_dir / "oof_predictions.csv", index=False)

        best_hyperparams_record = {
            "model_name": self.model_name,
            "seed": self.seed,
            "dry_run": self.dry_run,
            "selection_cv_training_rule": "all_other_folds_including_fold_0",
            "best_params": best_params,
            "mean_selection_macro_auprc": mean_sel_auprc,
            "decision_threshold": 0.50,
            "cv_summary": cv_summary
        }
        with open(self.results_dir / "best_hyperparameters.json", "w") as f:
            json.dump(best_hyperparams_record, f, indent=2)

        cv_metrics_record = {
            "model_name": self.model_name,
            "seed": self.seed,
            "dry_run": self.dry_run,
            "selection_cv_training_rule": "all_other_folds_including_fold_0",
            "selection_folds_1to4_macro_auprc": mean_sel_auprc,
            "oof_metrics_default_threshold_0.50": oof_metrics_default,
            "fold_summary": cv_summary
        }
        with open(self.results_dir / "cv_metrics.json", "w") as f:
            json.dump(cv_metrics_record, f, indent=2)

        test_metrics_record = None
        if self.final_test and self.df_test is not None:
            logging.info("Executing authoritative held-out test evaluation on test.csv (N = 166)...")
            y_test = self.df_test[TASTE_COLS].values
            test_clusters = self.df_test["cluster_id"].values

            test_probs = self._fit_predict_full_test(best_params)

            test_metrics_default = compute_multilabel_metrics(y_test, test_probs, thresholds=fixed_05)
            eval_thresh = fixed_05
            thresh_desc = "fixed 0.50"

            logging.info(f"Computing 2,000-iteration Cluster Bootstrap on test clusters ({thresh_desc})...")
            bootstrap_cis = paired_cluster_bootstrap(
                y_test, test_probs, test_clusters, thresholds=eval_thresh, n_iterations=2000, seed=self.seed
            )

            lens = self.df_test["sequence"].str.len().values
            stratified_metrics = {}
            for bin_name, mask in [
                ("short_le3", lens <= 3),
                ("medium_4to8", (lens >= 4) & (lens <= 8)),
                ("long_ge9", lens >= 9)
            ]:
                if mask.sum() > 0:
                    stratified_metrics[bin_name] = {
                        "n_samples": int(mask.sum()),
                        "metrics": compute_multilabel_metrics(y_test[mask], test_probs[mask], thresholds=eval_thresh)
                    }

            primary_metrics = test_metrics_default
            test_metrics_record = {
                "model_name": self.model_name,
                "primary_threshold_applied": thresh_desc,
                "overall_test_metrics_default_threshold": test_metrics_default,
                "primary_metrics": primary_metrics,
                "cluster_bootstrap_ci95": bootstrap_cis,
                "stratified_length_metrics": stratified_metrics
            }
            with open(self.results_dir / "final_test_benchmark_metrics.json", "w") as f:
                json.dump(test_metrics_record, f, indent=2)

            test_pred_df = self.df_test[["peptide_id", "sequence", "cluster_id", "length"]].copy()
            for c, t in enumerate(TASTE_COLS):
                test_pred_df[f"true_{t}"] = y_test[:, c]
                test_pred_df[f"prob_{t}"] = test_probs[:, c]
                test_pred_df[f"pred_{t}"] = (test_probs[:, c] >= 0.50).astype(int)

            if hasattr(self, "_full_test_seed_probs"):
                for s, s_probs in self._full_test_seed_probs.items():
                    for c, t in enumerate(TASTE_COLS):
                        test_pred_df[f"prob_{t}_seed{s}"] = s_probs[:, c]
            test_pred_df.to_csv(self.results_dir / "test_predictions.csv", index=False)

            self._record_test_ledger()

            logging.info(f"FINAL TEST BENCHMARK COMPLETE for '{self.model_name}':")
            logging.info(f"  Macro-AUPRC: {primary_metrics['macro_auprc']:.4f} (95% CI: {bootstrap_cis['macro_auprc_ci95'][0]:.4f} - {bootstrap_cis['macro_auprc_ci95'][1]:.4f})")
            logging.info(f"  Macro-MCC:   {primary_metrics['macro_mcc']:.4f} (95% CI: {bootstrap_cis['macro_mcc_ci95'][0]:.4f} - {bootstrap_cis['macro_mcc_ci95'][1]:.4f})")

        elapsed = time.time() - start_time
        manifest = {
            "model_name": self.model_name,
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 2),
            "command_args": sys.argv,
            "seed": self.seed,
            "dry_run": self.dry_run,
            "selection_cv_training_rule": "all_other_folds_including_fold_0",
            "final_test_evaluated": bool(self.final_test),
            "dataset_manifest_path": safe_rel_path(PROJECT_ROOT / "datasets/dataset_manifest.json"),
            "results_dir": safe_rel_path(self.results_dir)
        }
        with open(self.results_dir / "run_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

        if not self.dry_run and not self.final_test:
            latest_link = PROJECT_ROOT / f"results/baselines/{self.model_name}/latest_validation"
            try:
                if latest_link.is_symlink() or latest_link.exists():
                    latest_link.unlink()
                latest_link.symlink_to(self.results_dir.name)
            except Exception:
                pass

        logging.info(f"Baseline run successfully logged to {safe_rel_path(self.results_dir)} ({elapsed:.1f}s).")
        return {
            "model": self.model_name,
            "selection_auprc": mean_sel_auprc,
            "test_metrics": test_metrics_record
        }

    def _fit_predict_full_test(self, params: Dict[str, Any]) -> np.ndarray:
        """Fit model on entire train set (N = 947) and predict on test set (N = 166)."""
        y_train = self.df_train[TASTE_COLS].values

        if self.model_name in ["pep_taste_predictor", "as_published"]:
            scaler_type = params.get("scaler", "none")
            X_tr, X_te = self.X_train, self.X_test
            if scaler_type == "standard":
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_tr)
                X_te = scaler.transform(X_te)

            clf = MultiOutputClassifier(ExtraTreesClassifier(
                n_estimators=params.get("n_estimators", 500 if self.model_name == "as_published" else 200),
                max_depth=params.get("max_depth", None),
                min_samples_split=params.get("min_samples_split", 2),
                min_samples_leaf=params.get("min_samples_leaf", 1),
                max_features=params.get("max_features", "sqrt"),
                criterion=params.get("criterion", "gini"),
                class_weight=params.get("class_weight", "balanced"),
                random_state=self.seed,
                n_jobs=4
            ))
            clf.fit(X_tr, y_train)
            return np.column_stack([p[:, 1] for p in clf.predict_proba(X_te)])

        elif self.model_name == "trivial_prevalence":
            prev = y_train.mean(axis=0)
            return np.tile(prev, (len(self.df_test), 1))

        raise ValueError(f"Unknown model_name: {self.model_name}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Crossavor: Unified Baseline Training & Benchmarking Suite"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="pep_taste_predictor",
        choices=[
            "as_published",
            "pep_taste_predictor",
            "fart_finetuned",
            "trivial_prevalence",
            "all"
        ],
        help="Baseline model to train and benchmark (default: pep_taste_predictor)"
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=None,
        help="Number of Optuna trials (default: 50 for pep_taste_predictor, 25 for fart_finetuned)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Computation device for neural backbones (cpu or cuda)"
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Smoke-test mode: runs 2 Optuna trials, logs to results/dry_run/; test set is NEVER loaded."
    )
    parser.add_argument(
        "--final_test",
        action="store_true",
        help="Gated flag: evaluate optimal model once on authoritative held-out test.csv with bootstrap."
    )
    parser.add_argument(
        "--params_from",
        type=str,
        default="",
        help="Path to best_hyperparameters.json (or folder) to evaluate without re-running Optuna search."
    )
    parser.add_argument(
        "--override_reason",
        type=str,
        default="",
        help="Mandatory justification required to re-run final_test if model has already been evaluated."
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="",
        help="Custom output directory for results."
    )
    parser.add_argument(
        "--features_dir",
        type=str,
        default="",
        help="Custom directory for caching extracted features (defaults to features/)."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.dry_run and args.final_test:
        raise RuntimeError("Protocol Violation: --dry_run cannot be combined with --final_test.")

    if args.final_test and args.model == "all":
        raise RuntimeError(
            "Protocol Violation: Cannot run '--model all' together with '--final_test'. "
            "Final test evaluation must be invoked individually per model with its own model-specific --params_from!"
        )

    all_models = [
        "pep_taste_predictor",
        "fart_finetuned",
        "trivial_prevalence",
    ]
    models_to_run = all_models if args.model == "all" else [args.model]

    results_dir = Path(args.results_dir).resolve() if args.results_dir else None
    features_dir = Path(args.features_dir).resolve() if args.features_dir else None

    logging.info(f"Crossavor Baseline Suite: models to evaluate = {models_to_run}")

    for m in models_to_run:
        m_results_dir = (results_dir / m) if results_dir else None
        if m == "fart_finetuned":
            from src.models.fart_baseline import run_fart_finetuned_baseline
            fart_trials = int(args.n_trials) if args.n_trials is not None else 25
            run_fart_finetuned_baseline(
                project_root=PROJECT_ROOT,
                n_trials=fart_trials,
                seed=args.seed,
                device_str=args.device,
                dry_run=args.dry_run,
                final_test=args.final_test,
                params_from=args.params_from,
                output_dir=m_results_dir,
            )
            continue
        runner = BaselineRunner(
            model_name=m,
            n_trials=int(args.n_trials) if args.n_trials is not None else 50,
            seed=args.seed,
            device=args.device,
            dry_run=args.dry_run,
            final_test=args.final_test,
            params_from=args.params_from,
            override_reason=args.override_reason,
            results_dir=m_results_dir,
            features_dir=features_dir
        )
        runner.run_benchmark()

    logging.info("All baseline executions completed successfully.")


if __name__ == "__main__":
    main()
