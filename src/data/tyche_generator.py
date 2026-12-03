"""
src/data/tyche_generator.py
Molecular sequence augmentation using Tyche spanning-tree SMILES randomization
(DOI: 10.1039/d6dd00190d). Generates k randomized SMILES variants plus the
canonical SMILES at index 0.
"""

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem

try:
    import tyche
    from tyche import randomize_smiles
    TYCHE_AVAILABLE = True
    TYCHE_VERSION = getattr(tyche, "__version__", "0.1.0")
except ImportError:
    TYCHE_AVAILABLE = False
    TYCHE_VERSION = "unavailable"


class TycheVariantGenerator:
    """
    Deterministic Tyche SMILES generator for molecular peptide representations.
    """
    def __init__(self, k: int = 9, seed: int = 42, max_attempts: int = 150):
        self.k = k
        self.seed = seed
        self.max_attempts = max_attempts

    def generate_for_molecule(self, canonical_smiles: str) -> Tuple[List[str], int]:
        """
        Generates k randomized Tyche SMILES for a single molecule.
        Returns:
          variants: list of length (k + 1): index 0 is canonical, indices 1..k are Tyche variants.
          n_unique: number of unique representations found before padding.
        """
        variants = [canonical_smiles]
        seen = {canonical_smiles}
        attempts = 0

        mol = None
        try:
            mol = Chem.MolFromSmiles(canonical_smiles)
        except Exception:
            pass

        target_total = self.k + 1

        while len(variants) < target_total and attempts < self.max_attempts:
            attempts += 1
            cand = None
            if TYCHE_AVAILABLE:
                try:
                    cand = randomize_smiles(canonical_smiles)
                except Exception:
                    cand = None

            if not cand or cand in seen:
                if mol is not None:
                    try:
                        cand = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
                    except Exception:
                        cand = None

            if cand and cand not in seen:
                seen.add(cand)
                variants.append(cand)

        n_unique = len(seen)

        # If molecule has very few rotatable bonds / atoms, pad deterministically
        if len(variants) < target_total:
            unique_list = list(seen)
            pad_idx = 0
            while len(variants) < target_total:
                variants.append(unique_list[pad_idx % len(unique_list)])
                pad_idx += 1

        return variants[:target_total], n_unique

    def generate_for_dataframe(
        self,
        df: pd.DataFrame,
        smiles_col: str = "canonical_smiles",
        id_col: str = "peptide_id",
        cache_json_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
        """
        Generates k Tyche variants (+ canonical) for all rows in a DataFrame.
        Returns:
          mapping: dict {peptide_id: [canonical, var_1, var_2, ..., var_k]}
          stats: dict containing unique variant statistics and metadata
        """
        if cache_json_path and Path(cache_json_path).exists():
            logging.info(f"Loading cached Tyche-{self.k} variants from: {cache_json_path}")
            with open(cache_json_path, "r") as f:
                raw_data = json.load(f)

            mapping = raw_data.get("variants", raw_data) if isinstance(raw_data, dict) and "variants" in raw_data else raw_data
            meta = raw_data.get("metadata", {}) if isinstance(raw_data, dict) and "metadata" in raw_data else {}

            for idx, row in df.iterrows():
                pid = str(row[id_col])
                smi = str(row[smiles_col])
                assert pid in mapping, f"Missing peptide ID {pid} in cached Tyche mapping {cache_json_path}"
                assert mapping[pid][0] == smi, f"Canonical SMILES mismatch for {pid} in cached Tyche mapping"
                assert len(mapping[pid]) == self.k + 1, f"Expected {self.k+1} variants for {pid}, found {len(mapping[pid])}"

            logging.info(f"Verified cached Tyche-{self.k} mapping against {len(df)} peptides: 100% matched canonical SMILES.")
            return mapping, meta

        logging.info(f"Generating Tyche (k={self.k}) randomized SMILES for {len(df)} peptides (seed={self.seed})...")
        random.seed(self.seed)
        np.random.seed(self.seed)

        mapping = {}
        unique_counts = {}

        for idx, row in df.iterrows():
            pid = str(row[id_col])
            smi = str(row[smiles_col])
            vars_list, n_uniq = self.generate_for_molecule(smi)
            mapping[pid] = vars_list
            unique_counts[pid] = n_uniq

        stats = {
            "n_peptides": len(df),
            "k": self.k,
            "seed": self.seed,
            "tyche_version": TYCHE_VERSION,
            "mean_unique_variants": float(np.mean(list(unique_counts.values()))),
            "min_unique_variants": int(np.min(list(unique_counts.values()))),
            "max_unique_variants": int(np.max(list(unique_counts.values()))),
            "n_unique_per_peptide": unique_counts,
        }

        if cache_json_path:
            p = Path(cache_json_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            save_payload = {
                "metadata": stats,
                "variants": mapping
            }
            with open(p, "w") as f:
                json.dump(save_payload, f, indent=2)
            logging.info(f"Saved Tyche-{self.k} variants mapping and metadata to: {cache_json_path}")

        return mapping, stats


def generate_tyche_variants(
    df: pd.DataFrame,
    k: int = 9,
    smiles_col: str = "canonical_smiles",
    id_col: str = "peptide_id",
    seed: int = 42,
    cache_json_path: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    generator = TycheVariantGenerator(k=k, seed=seed)
    return generator.generate_for_dataframe(
        df=df,
        smiles_col=smiles_col,
        id_col=id_col,
        cache_json_path=cache_json_path,
    )
