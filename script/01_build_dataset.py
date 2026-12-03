#!/usr/bin/env python3
"""
script/01_build_dataset.py
Crossavor: Master Taste Peptide Dataset Curation Pipeline

Integrates upstream sources (`references/TastepepAI/`, `references/Auto_Taste_ML/`,
and literature DOI metadata from `references/Pep-Taste-Predictor/AIML.xlsx`),
filters to canonical L-amino-acid oligopeptides (L = 2-16), merges overlapping
sequences by positive label union, computes canonical SMILES, exact molecular
weight, and SELFIES metadata, and writes `datasets/taste_peptides_multilabel.csv`.
Splitting and CV fold assignment are performed by `script/02_split_dataset.py`.
"""

import sys
import re
import logging
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
import selfies as sf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TASTEPEPAI_FASTA = PROJECT_ROOT / "references/TastepepAI/Input_taste_peptides.fasta"
TPDB_DIR = PROJECT_ROOT / "references/Auto_Taste_ML/Example/Data"
AIML_XLSX = PROJECT_ROOT / "references/Pep-Taste-Predictor/AIML.xlsx"
OUT_DIR = PROJECT_ROOT / "datasets"

TASTE_COLS = ["bitter", "umami", "sweet", "sour", "salty"]
CANONICAL_AAS = set("ACDEFGHIKLMNPQRSTVWY")


def clean_doi_str(s: str) -> list:
    """Extract and normalize clean DOIs from raw reference strings."""
    if not isinstance(s, str) or pd.isna(s):
        return []
    s = s.strip()
    s = s.replace("10.7506/spkx1002- 6630-20221103-030", "10.7506/spkx1002-6630-20221103-030")
    matches = re.findall(r"10\.\d{4,9}/[^\s,;]+", s)
    clean_dois = []
    for m in matches:
        m = m.rstrip(".,;)")
        if m not in clean_dois:
            clean_dois.append(m)
    return clean_dois


def parse_raw_sources():
    """Parse raw upstream sources with DOI enrichment and positive union."""
    logging.info("Step 1: Ingesting raw upstream databases...")
    records = {}

    logging.info(f"  Loading TastePepAI FASTA: {TASTEPEPAI_FASTA.relative_to(PROJECT_ROOT)}")
    with open(TASTEPEPAI_FASTA, "r") as f:
        lines = f.readlines()

    current_header = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            current_header = line[1:]
        else:
            seq = line.upper()
            if not set(seq).issubset(CANONICAL_AAS) or len(seq) < 2 or len(seq) > 16:
                continue
            digits = current_header.lstrip(">")
            sour = 1 if len(digits) > 0 and digits[0] == "1" else 0
            sweet = 1 if len(digits) > 1 and digits[1] == "1" else 0
            bitter = 1 if len(digits) > 2 and digits[2] == "1" else 0
            salty = 1 if len(digits) > 3 and digits[3] == "1" else 0
            umami = 1 if len(digits) > 4 and digits[4] == "1" else 0
            records[seq] = {
                "sequence": seq,
                "length": len(seq),
                "sour": sour,
                "sweet": sweet,
                "bitter": bitter,
                "umami": umami,
                "salty": salty,
                "sources": {"TastePepAI"}
            }

    logging.info(f"  Loaded {len(records)} unique oligopeptides from TastePepAI.")

    tpdb_files = ["All_Taste_Peptides_with_single_taste.csv", "0_4_Peptides.csv", "0_2_3_Peptides.csv"]
    tpdb_count = 0
    for fname in tpdb_files:
        path = TPDB_DIR / fname
        if not path.exists():
            continue
        df_tpdb = pd.read_csv(path)
        for _, row in df_tpdb.iterrows():
            seq = str(row.get("PepName", "")).strip().upper()
            if not set(seq).issubset(CANONICAL_AAS) or len(seq) < 2 or len(seq) > 16:
                continue
            tpdb_count += 1
            t_str = str(row.get("Taste", "")).lower()
            tpdb_tastes = {
                "bitter": 1 if "bitter" in t_str else 0,
                "umami": 1 if "umami" in t_str else 0,
                "sweet": 1 if "sweet" in t_str else 0,
                "sour": 1 if "sour" in t_str else 0,
                "salty": 1 if "salt" in t_str else 0,
            }
            if seq not in records:
                records[seq] = {
                    "sequence": seq,
                    "length": len(seq),
                    "sour": tpdb_tastes["sour"],
                    "sweet": tpdb_tastes["sweet"],
                    "bitter": tpdb_tastes["bitter"],
                    "umami": tpdb_tastes["umami"],
                    "salty": tpdb_tastes["salty"],
                    "sources": {"TPDB"}
                }
            else:
                records[seq]["sources"].add("TPDB")
                for t in TASTE_COLS:
                    if tpdb_tastes[t] == 1:
                        records[seq][t] = 1

    logging.info(f"  Processed {tpdb_count} TPDB entries. Running unique count: {len(records)}")

    logging.info(f"  Loading AIML Literature Dataset: {AIML_XLSX.relative_to(PROJECT_ROOT)}")
    df_aiml = pd.read_excel(AIML_XLSX)
    df_aiml["peptide"] = df_aiml[" peptide"].dropna().astype(str).str.strip().str.upper()
    doi_map = defaultdict(set)

    for _, row in df_aiml.iterrows():
        p = row["peptide"]
        dois = clean_doi_str(row["References"])
        if dois:
            doi_map[p].update(dois)

    matched_dois = 0
    for seq, data in records.items():
        if seq in doi_map:
            data["study_dois"] = ";".join(sorted(list(doi_map[seq])))
            matched_dois += 1
        else:
            data["study_dois"] = ""

    logging.info(f"  Attached verified literature DOIs to {matched_dois} peptides ({matched_dois/len(records):.1%}).")
    logging.info(f"Total curated master dataset size: {len(records)} peptides.")
    return records


def seq_to_smiles_selfies(seq: str):
    """Deterministically convert amino acid sequence to RDKit canonical SMILES and SELFIES."""
    mol = Chem.MolFromSequence(seq)
    if mol is None:
        return None, None, None
    smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    exact_mw = round(Descriptors.ExactMolWt(mol), 4)
    try:
        sel = sf.encoder(smi)
    except Exception:
        sel = ""
    return smi, sel, exact_mw


def main():
    records = parse_raw_sources()

    logging.info("Step 2: Constructing master DataFrame and chemical representations...")
    rows = []
    for idx, (seq, data) in enumerate(sorted(records.items()), start=1):
        smi, sel, mw = seq_to_smiles_selfies(seq)
        if smi is None:
            continue
        l = len(seq)
        rows.append({
            "peptide_id": f"TP_{idx:04d}",
            "sequence": seq,
            "canonical_smiles": smi,
            "selfies": sel,
            "exact_mw": mw,
            "length": l,
            "is_short": int(l <= 4),
            "is_medium": int(5 <= l <= 8),
            "is_long": int(l >= 9),
            "bitter": data["bitter"],
            "umami": data["umami"],
            "sweet": data["sweet"],
            "sour": data["sour"],
            "salty": data["salty"],
            "study_dois": data.get("study_dois", ""),
            "sources": ";".join(sorted(list(data["sources"]))),
        })

    df = pd.DataFrame(rows)
    df["study_dois"] = df["study_dois"].fillna("")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    master_path = OUT_DIR / "taste_peptides_multilabel.csv"
    df.to_csv(master_path, index=False)

    logging.info(f"Master dataset successfully created at: {master_path.relative_to(PROJECT_ROOT)}")
    logging.info(f"  Total samples: {len(df)}")
    logging.info(f"  Bitter: {df['bitter'].sum()} ({df['bitter'].mean():.1%})")
    logging.info(f"  Umami:  {df['umami'].sum()} ({df['umami'].mean():.1%})")
    logging.info(f"  Sweet:  {df['sweet'].sum()} ({df['sweet'].mean():.1%})")
    logging.info(f"  Sour:   {df['sour'].sum()} ({df['sour'].mean():.1%})")
    logging.info(f"  Salty:  {df['salty'].sum()} ({df['salty'].mean():.1%})")


if __name__ == "__main__":
    main()
