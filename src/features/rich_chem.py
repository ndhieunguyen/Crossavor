"""
src/features/rich_chem.py
Deterministic Per-Peptide Rich Physicochemical & Terminal-Chemistry Features (88-d)
and Length-Regime Conditioning Vector (4-d) for Crossavor.
Zero labels and zero cross-sample statistics are used here; every feature is a
pure deterministic function of a single peptide's `(sequence, canonical_smiles)`:
  - [0:40]  N-terminal & C-terminal amino-acid one-hot indicators (20 + 20)
  - [40:48] Terminal physicochemical flags (N/C acidic, basic, aromatic, hydrophobic)
  - [48:68] Salivary pH ionization & charge chemistry (exact Henderson-Hasselbalch
            net/pos/neg charge at pH 6.0, 6.8, 7.4; charge density; D/E/acid/basic
            ratios; hydrophobic-to-charge ratio; zwitterionic side-chain pair flag;
            log-length & length regime flags)
  - [68:88] RDKit 2D molecular descriptors & taste-relevant SMARTS functional-group
            counts (carboxyl, primary/secondary amine, guanidinium, amide)

Combined with BIO16 (16-d), Branch 3 receives `Rich104` (104-d), standardized
strictly per CV fold inside the training loop (zero leakage).
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_IDX = {a: i for i, a in enumerate(AA_LIST)}
PKA_SIDE = {
    "D": (3.9, -1),
    "E": (4.1, -1),
    "C": (8.3, -1),
    "Y": (10.1, -1),
    "H": (6.0, +1),
    "K": (10.5, +1),
    "R": (12.5, +1),
}
ACIDIC_SET = set("DE")
BASIC_SET = set("KRH")
AROM_SET = set("FWY")
HYDRO_SET = set("AILMFWV")

RICH_CHEM_88_COLS: List[str] = (
    [f"nterm_{a}" for a in AA_LIST]
    + [f"cterm_{a}" for a in AA_LIST]
    + ["nt_acid", "nt_basic", "nt_arom", "nt_hydro", "ct_acid", "ct_basic", "ct_arom", "ct_hydro"]
    + [
        "q60", "q68", "q74", "pos68", "neg68", "qdens68", "pos_dens", "neg_dens",
        "acid_frac", "basic_frac", "net_ab_frac", "charged_frac", "glu_frac", "asp_frac",
        "hydro_to_charge", "has_zwit_pair", "log_len", "is_short", "is_med", "is_long",
    ]
    + [
        "MolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "FCSP3", "Rings", "AromRings",
        "LabuteASA", "BertzCT", "HeavyAtoms", "HallKier", "Chi0v", "Kappa1", "MolMR",
        "n_carboxyl", "n_amine", "n_guanid", "n_amide",
    ]
)

LEN_GATE_4_COLS: List[str] = ["log_len", "is_short_le3", "is_med_4_8", "is_long_ge9"]


def extract_length_gate_features(df: pd.DataFrame) -> np.ndarray:
    """Deterministic 4-d peptide length regime vector for LengthGate modality modulation."""
    lens = df["length"].values.astype(np.float32)
    return np.column_stack([
        np.log1p(lens),
        (lens <= 3).astype(np.float32),
        ((lens >= 4) & (lens <= 8)).astype(np.float32),
        (lens >= 9).astype(np.float32),
    ]).astype(np.float32)


def extract_rich_chem_88(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Extract deterministic 88-d RichChem descriptors from `sequence` and `canonical_smiles`."""
    carboxyl_pat = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
    amine_pat = Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O)]")
    guanid_pat = Chem.MolFromSmarts("NC(=N)N")
    amide_pat = Chem.MolFromSmarts("C(=O)N")

    feats = []
    for seq, smi in zip(df["sequence"].astype(str), df["canonical_smiles"].astype(str)):
        s = seq.strip().upper()
        L = max(1, len(s))

        nt_oh = np.zeros(20, dtype=np.float32)
        ct_oh = np.zeros(20, dtype=np.float32)
        if s[0] in AA_IDX:
            nt_oh[AA_IDX[s[0]]] = 1.0
        if s[-1] in AA_IDX:
            ct_oh[AA_IDX[s[-1]]] = 1.0

        nc_flags = np.array([
            float(s[0] in ACIDIC_SET), float(s[0] in BASIC_SET), float(s[0] in AROM_SET), float(s[0] in HYDRO_SET),
            float(s[-1] in ACIDIC_SET), float(s[-1] in BASIC_SET), float(s[-1] in AROM_SET), float(s[-1] in HYDRO_SET),
        ], dtype=np.float32)

        def net_charge(ph: float) -> Tuple[float, float, float]:
            pos = 1.0 / (1.0 + 10.0 ** (ph - 8.0))
            neg = 1.0 / (1.0 + 10.0 ** (3.1 - ph))
            for ch in s:
                if ch in PKA_SIDE:
                    pka, sgn = PKA_SIDE[ch]
                    if sgn > 0:
                        pos += 1.0 / (1.0 + 10.0 ** (ph - pka))
                    else:
                        neg += 1.0 / (1.0 + 10.0 ** (pka - ph))
            return pos - neg, pos, neg

        q60, _, _ = net_charge(6.0)
        q68, pos68, neg68 = net_charge(6.8)
        q74, _, _ = net_charge(7.4)
        n_acid = sum(ch in ACIDIC_SET for ch in s)
        n_basic = sum(ch in BASIC_SET for ch in s)
        n_hydro = sum(ch in HYDRO_SET for ch in s)
        n_glu = s.count("E")
        n_asp = s.count("D")

        ion_vec = np.array([
            q60, q68, q74, pos68, neg68, abs(q68) / L, pos68 / L, neg68 / L,
            n_acid / L, n_basic / L, (n_acid - n_basic) / L,
            (n_acid + n_basic) / L, n_glu / L, n_asp / L,
            n_hydro / max(1.0, n_acid + n_basic + 0.5),
            float(n_acid > 0 and n_basic > 0),
            np.log1p(L), float(L <= 3), float(4 <= L <= 8), float(L >= 9),
        ], dtype=np.float32)

        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            rd = np.array([
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.NumRotatableBonds(mol),
                rdMolDescriptors.CalcFractionCSP3(mol),
                rdMolDescriptors.CalcNumRings(mol),
                rdMolDescriptors.CalcNumAromaticRings(mol),
                rdMolDescriptors.CalcLabuteASA(mol),
                Descriptors.BertzCT(mol),
                Descriptors.HeavyAtomCount(mol),
                Descriptors.HallKierAlpha(mol),
                Descriptors.Chi0v(mol),
                Descriptors.Kappa1(mol),
                Descriptors.MolMR(mol),
                len(mol.GetSubstructMatches(carboxyl_pat)),
                len(mol.GetSubstructMatches(amine_pat)),
                len(mol.GetSubstructMatches(guanid_pat)),
                len(mol.GetSubstructMatches(amide_pat)),
            ], dtype=np.float32)
            rd = np.nan_to_num(rd, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            rd = np.zeros(20, dtype=np.float32)

        feats.append(np.concatenate([nt_oh, ct_oh, nc_flags, ion_vec, rd]))

    arr = np.vstack(feats).astype(np.float32)
    assert arr.shape[1] == len(RICH_CHEM_88_COLS) == 88
    return arr, list(RICH_CHEM_88_COLS)
