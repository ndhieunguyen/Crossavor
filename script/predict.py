#!/usr/bin/env python3
"""
script/predict.py
Standalone Crossavor Ensemble Inference CLI for Released Checkpoints

Runs deterministic five-taste prediction (bitter, umami, sweet, sour, salty) from
saved Crossavor checkpoints (`*.pt`) directly on peptide sequences or CSV files,
without requiring precomputed `.npz` feature caches or baseline outputs.

Usage:
  python script/predict.py --sequences GLY GDY VPP
  python script/predict.py --input_csv datasets/test.csv --evaluate --output_csv predictions.csv
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from rdkit import Chem, RDLogger
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from transformers import AutoModel, AutoTokenizer

RDLogger.DisableLog("rdApp.*")

if torch.get_num_threads() > 4:
    torch.set_num_threads(4)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.tyche_generator import TycheVariantGenerator
from src.features.rich_chem import extract_length_gate_features, extract_rich_chem_88
from src.models.crossavor import BIO16_COLS, TASTES
from src.models.crossavor_splitplr import CrossavorSplitPLRModel, build_conventional_130d_matrix

ESM2_MODEL_ID = "facebook/esm2_t12_35M_UR50D"
CHEMBERTA_MODEL_ID = "DeepChem/ChemBERTa-77M-MTR"

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
CANONICAL_AAS = set(AA_LIST)
ALL_DIPEPTIDES = [a + b for a in AA_LIST for b in AA_LIST]
KD_SCALE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
PEP432_NAMES = (
    ["length", "mw", "pI", "aromaticity", "instability", "gravy", "charge"]
    + [f"AA_{aa}" for aa in AA_LIST]
    + [f"DPC_{dp}" for dp in ALL_DIPEPTIDES]
    + ["GRP_hydrophobic", "GRP_polar", "GRP_charged", "GRP_aromatic", "GRP_tiny"]
)
BIO16_IDX = [PEP432_NAMES.index(col) for col in BIO16_COLS]


def _set_deterministic(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_device(req: str) -> torch.device:
    if req == "auto" or (req.startswith("cuda") and not torch.cuda.is_available()):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _load_hf_pair(model_id: str, device: torch.device):
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        mod = AutoModel.from_pretrained(model_id, local_files_only=True).to(device).eval()
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id)
        mod = AutoModel.from_pretrained(model_id).to(device).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return tok, mod


def _validate_and_clean_sequence(raw_seq: str) -> str:
    seq = "".join(str(raw_seq).strip().upper().split())
    if not seq:
        raise ValueError("Empty peptide sequence provided.")
    invalid = sorted(set(seq) - CANONICAL_AAS)
    if invalid:
        raise ValueError(
            f"Invalid residue character(s) {invalid} in sequence '{seq}'. "
            "Crossavor accepts the 20 canonical L-amino acids (ACDEFGHIKLMNPQRSTVWY)."
        )
    if len(seq) < 2 or len(seq) > 16:
        raise ValueError(
            f"Sequence '{seq}' has length {len(seq)}; Crossavor supports 2-16 residue oligopeptides."
        )
    return seq


def _sequence_to_canonical_smiles(seq: str) -> str:
    mol = Chem.MolFromSequence(seq)
    if mol is None:
        raise ValueError(f"RDKit failed to construct molecule for sequence '{seq}'.")
    return str(Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))


def _extract_pep_432d(seq: str) -> np.ndarray:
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
    for grp in ("AILMFWV", "STNQ", "DEKRH", "FWY", "AGSC"):
        feats.append(sum(seq.count(a) for a in grp) / L)
    return np.array(feats, dtype=np.float64)


def _load_tyche_lookup(path: Optional[Path]) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    by_id: Dict[str, List[str]] = {}
    by_smi: Dict[str, List[str]] = {}
    if path is None or not path.exists():
        return by_id, by_smi
    raw = json.loads(path.read_text(encoding="utf-8"))
    variants = raw.get("variants", raw) if isinstance(raw, dict) else {}
    for pid, vlist in variants.items():
        if isinstance(vlist, list) and len(vlist) == 10:
            by_id[str(pid)] = list(vlist)
            by_smi[str(vlist[0])] = list(vlist)
    return by_id, by_smi


def _get_tyche_views(
    can_smiles: Sequence[str],
    peptide_ids: Optional[Sequence[str]],
    tyche_by_id: Dict[str, List[str]],
    tyche_by_smi: Dict[str, List[str]],
    seed: int = 42,
) -> List[List[str]]:
    """Return 9 Tyche randomized SMILES per peptide (locked lookup or per-molecule deterministic)."""
    gen = TycheVariantGenerator(k=9, seed=seed)
    out: List[List[str]] = []
    for i, smi in enumerate(can_smiles):
        pid = str(peptide_ids[i]) if peptide_ids is not None else None
        if pid is not None and pid in tyche_by_id and tyche_by_id[pid][0] == smi:
            out.append(list(tyche_by_id[pid][1:]))
        elif smi in tyche_by_smi:
            out.append(list(tyche_by_smi[smi][1:]))
        else:
            random.seed(seed)
            np.random.seed(seed)
            views, _ = gen.generate_for_molecule(smi)
            out.append(list(views[1:]))
    return out


@torch.no_grad()
def _extract_prefix_states(
    texts: Sequence[str],
    tokenizer: Any,
    model: Any,
    prefix_layer_idx: int,
    max_len: int,
    batch_size: int,
    device: torch.device,
    out_dtype: np.dtype,
) -> Tuple[np.ndarray, np.ndarray]:
    hidden_size = int(model.config.hidden_size)
    n = len(texts)
    out_prefix = np.zeros((n, max_len, hidden_size), dtype=out_dtype)
    out_mask = np.zeros((n, max_len), dtype=np.int8)
    for start in range(0, n, batch_size):
        batch = list(texts[start : start + batch_size])
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        seq_len = int(enc["input_ids"].size(1))
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        h = outputs.hidden_states[prefix_layer_idx]
        h = h.masked_fill((attention_mask == 0).unsqueeze(-1), 0.0)
        b = input_ids.size(0)
        out_prefix[start : start + b, :seq_len, :] = h.cpu().numpy().astype(out_dtype)
        out_mask[start : start + b, :seq_len] = attention_mask.cpu().numpy().astype(np.int8)
    return out_prefix, out_mask


def predict_from_checkpoints_live(
    sequences: Sequence[str],
    ckpt_paths: Sequence[Path],
    device: torch.device,
    canonical_smiles: Optional[Sequence[str]] = None,
    peptide_ids: Optional[Sequence[str]] = None,
    tyche_mapping_path: Optional[Path] = None,
    use_tta: bool = True,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run deterministic live multimodal encoding and ensemble prediction over saved checkpoints."""
    _set_deterministic(seed)
    clean_seqs = [_validate_and_clean_sequence(s) for s in sequences]
    can_smis = (
        [str(s) for s in canonical_smiles]
        if canonical_smiles is not None
        else [_sequence_to_canonical_smiles(s) for s in clean_seqs]
    )
    n = len(clean_seqs)

    df_in = pd.DataFrame({
        "sequence": clean_seqs,
        "canonical_smiles": can_smis,
        "length": [len(s) for s in clean_seqs],
    })
    bio432 = np.vstack([_extract_pep_432d(s) for s in clean_seqs]).astype(np.float32)
    bio16 = bio432[:, BIO16_IDX].astype(np.float32)
    rich88, _ = extract_rich_chem_88(df_in)
    rich104 = np.hstack([bio16, rich88]).astype(np.float32)
    X_conv_raw, cont_idx_default, _ = build_conventional_130d_matrix(rich104, clean_seqs)
    len_feat = extract_length_gate_features(df_in)

    esm_tok, esm_mod = _load_hf_pair(ESM2_MODEL_ID, device)
    pep_pre_np, pep_msk_np = _extract_prefix_states(
        clean_seqs, esm_tok, esm_mod, prefix_layer_idx=10, max_len=18,
        batch_size=batch_size, device=device, out_dtype=np.float32,
    )
    del esm_mod, esm_tok

    cb_tok, cb_mod = _load_hf_pair(CHEMBERTA_MODEL_ID, device)
    mol_pre_np, mol_msk_np = _extract_prefix_states(
        can_smis, cb_tok, cb_mod, prefix_layer_idx=1, max_len=256,
        batch_size=batch_size, device=device, out_dtype=np.float16,
    )
    ty_pre_np: Optional[np.ndarray] = None
    ty_msk_np: Optional[np.ndarray] = None
    if use_tta:
        ty_by_id, ty_by_smi = _load_tyche_lookup(tyche_mapping_path)
        ty_views = _get_tyche_views(can_smis, peptide_ids, ty_by_id, ty_by_smi, seed=seed)
        flat_ty_smis = [v for vlist in ty_views for v in vlist]
        ty_flat, tym_flat = _extract_prefix_states(
            flat_ty_smis, cb_tok, cb_mod, prefix_layer_idx=1, max_len=320,
            batch_size=batch_size, device=device, out_dtype=np.float16,
        )
        ty_pre_np = ty_flat.reshape(n, 9, 320, int(ty_flat.shape[-1]))
        ty_msk_np = tym_flat.reshape(n, 9, 320)
    del cb_mod, cb_tok
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pep_pre_t = torch.tensor(pep_pre_np, dtype=torch.float32, device=device)
    pep_msk_t = torch.tensor(pep_msk_np, dtype=torch.int8, device=device)
    mol_pre_t = torch.tensor(mol_pre_np, dtype=torch.float16, device=device)
    mol_msk_t = torch.tensor(mol_msk_np, dtype=torch.int8, device=device)
    len_t = torch.tensor(len_feat, dtype=torch.float32, device=device)

    n_ckpts = len(ckpt_paths)
    per_ckpt_probs = np.zeros((n_ckpts, n, len(TASTES)), dtype=np.float64)

    for ci, cp in enumerate(ckpt_paths):
        ck = torch.load(cp, map_location=device, weights_only=False)
        cont_idx = [int(i) for i in ck.get("cont_idx", cont_idx_default)]
        bin_idx = [int(i) for i in ck["bin_idx"]]
        model = CrossavorSplitPLRModel(
            hp=ck["hp"],
            cont_idx=cont_idx,
            bin_idx=bin_idx,
            pep_dim=int(pep_pre_t.shape[-1]),
            mol_dim=int(mol_pre_t.shape[-1]),
            len_dim=int(len_t.shape[-1]),
        ).to(device)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.eval()

        X_te = X_conv_raw[:, : len(cont_idx) + len(bin_idx)].copy()
        mu = np.asarray(ck["sc_cont_mean"], dtype=np.float32)
        sd = np.asarray(ck["sc_cont_scale"], dtype=np.float32)
        sd = np.where(sd == 0.0, 1.0, sd)
        X_te[:, cont_idx] = np.clip((X_te[:, cont_idx] - mu) / sd, -8.0, 8.0)
        conv_t = torch.tensor(X_te, dtype=torch.float32, device=device)

        ckpt_tta = bool(use_tta and ck["hp"].get("use_tyche_tta", True) and ty_pre_np is not None and ty_msk_np is not None)
        views = list(range(10)) if ckpt_tta else [0]
        acc_v = np.zeros((n, len(TASTES)), dtype=np.float64)
        with torch.no_grad():
            for vk in views:
                v_probs = np.zeros((n, len(TASTES)), dtype=np.float32)
                for start in range(0, n, batch_size):
                    end = min(n, start + batch_size)
                    if vk == 0:
                        ms, mm = mol_pre_t[start:end], mol_msk_t[start:end]
                    else:
                        ms = torch.tensor(ty_pre_np[start:end, vk - 1], dtype=torch.float16, device=device)  # type: ignore[index]
                        mm = torch.tensor(ty_msk_np[start:end, vk - 1], dtype=torch.int8, device=device)    # type: ignore[index]
                    lg = model(
                        pep_pre_t[start:end], pep_msk_t[start:end],
                        ms, mm, conv_t[start:end], len_t[start:end],
                    )
                    v_probs[start:end] = torch.sigmoid(lg).cpu().numpy()
                acc_v += v_probs
        per_ckpt_probs[ci] = acc_v / float(len(views))

    mean_probs = per_ckpt_probs.mean(axis=0).astype(np.float32)
    sd_probs = per_ckpt_probs.std(axis=0).astype(np.float32)
    return {
        "sequences": clean_seqs,
        "canonical_smiles": can_smis,
        "probs": mean_probs,
        "sd": sd_probs,
        "n_checkpoints": n_ckpts,
        "n_views": 10 if use_tta else 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Crossavor standalone ensemble inference from released checkpoints.")
    parser.add_argument(
        "--checkpoints_dir",
        type=str,
        default=str(PROJECT_ROOT / "results/crossavor_concat/checkpoints"),
        help="Directory containing trained Crossavor .pt checkpoints",
    )
    parser.add_argument("--sequences", nargs="+", default=None, help="One or more peptide sequences (2-16 canonical AAs)")
    parser.add_argument("--input_csv", type=str, default=None, help="Input CSV containing a peptide sequence column")
    parser.add_argument("--sequence_col", type=str, default="sequence", help="Sequence column name in --input_csv")
    parser.add_argument("--output_csv", type=str, default=None, help="Optional path to save predictions CSV")
    parser.add_argument(
        "--tyche_mapping",
        type=str,
        default=str(PROJECT_ROOT / "features/tyche_k9_smiles_mapping.json"),
        help="Optional locked Tyche-9 SMILES lookup JSON for exact benchmark parity",
    )
    parser.add_argument("--no_tta", action="store_true", help="Disable 10-view Tyche TTA (use canonical SMILES only)")
    parser.add_argument("--evaluate", action="store_true", help="Compute Macro-AUPRC/AUROC/MCC@0.50 if ground-truth labels exist in --input_csv")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda:0'")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.sequences and not args.input_csv:
        raise SystemExit("Provide either --sequences SEQ1 SEQ2 ... or --input_csv PATH.")

    ckpt_dir = Path(args.checkpoints_dir)
    if not ckpt_dir.exists():
        ckpt_dir = PROJECT_ROOT / args.checkpoints_dir
    ckpt_paths = sorted(ckpt_dir.glob("*.pt"))
    if not ckpt_paths:
        raise SystemExit(f"No .pt checkpoints found in {ckpt_dir}")

    t0 = time.time()
    device = _resolve_device(str(args.device))
    ty_path = Path(args.tyche_mapping) if args.tyche_mapping else None
    if ty_path is not None and not ty_path.exists() and (PROJECT_ROOT / ty_path).exists():
        ty_path = PROJECT_ROOT / ty_path

    in_df: Optional[pd.DataFrame] = None
    can_smis: Optional[List[str]] = None
    pep_ids: Optional[List[str]] = None
    if args.input_csv:
        csv_path = Path(args.input_csv)
        if not csv_path.exists():
            csv_path = PROJECT_ROOT / args.input_csv
        in_df = pd.read_csv(csv_path)
        seqs = in_df[args.sequence_col].astype(str).tolist()
        if "canonical_smiles" in in_df.columns:
            can_smis = in_df["canonical_smiles"].astype(str).tolist()
        if "peptide_id" in in_df.columns:
            pep_ids = in_df["peptide_id"].astype(str).tolist()
    else:
        seqs = list(args.sequences)

    print(
        f"Running Crossavor inference: {len(seqs)} peptide(s), {len(ckpt_paths)} checkpoint(s), "
        f"views={1 if args.no_tta else 10}, device={device}...",
        flush=True,
    )
    res = predict_from_checkpoints_live(
        sequences=seqs,
        ckpt_paths=ckpt_paths,
        device=device,
        canonical_smiles=can_smis,
        peptide_ids=pep_ids,
        tyche_mapping_path=ty_path,
        use_tta=not args.no_tta,
        batch_size=int(args.batch_size),
        seed=int(args.seed),
    )

    out_df = pd.DataFrame({
        "sequence": res["sequences"],
        "canonical_smiles": res["canonical_smiles"],
    })
    if pep_ids is not None:
        out_df.insert(0, "peptide_id", pep_ids)
    for j, t in enumerate(TASTES):
        out_df[f"prob_{t}"] = np.round(res["probs"][:, j], 6)
        out_df[f"pred05_{t}"] = (res["probs"][:, j] >= 0.50).astype(int)
        out_df[f"sd_{t}"] = np.round(res["sd"][:, j], 6)

    if args.output_csv:
        out_path = Path(args.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        print(f"Saved predictions to {out_path}", flush=True)

    if len(out_df) <= 20:
        cols = (["peptide_id"] if "peptide_id" in out_df.columns else []) + ["sequence"] + [f"prob_{t}" for t in TASTES]
        print(out_df[cols].to_string(index=False), flush=True)

    if args.evaluate and in_df is not None and all(t in in_df.columns for t in TASTES):
        y_true = in_df[TASTES].values.astype(int)
        probs = res["probs"].astype(np.float64)
        aps, aucs, mccs = [], [], []
        parts = []
        for j, t in enumerate(TASTES):
            ap = float(average_precision_score(y_true[:, j], probs[:, j]))
            auc = float(roc_auc_score(y_true[:, j], probs[:, j]))
            mcc = float(matthews_corrcoef(y_true[:, j], (probs[:, j] >= 0.50).astype(int)))
            aps.append(ap); aucs.append(auc); mccs.append(mcc)
            parts.append(f"{t}: AP={ap:.4f} AUC={auc:.4f} MCC={mcc:.4f}")
        print(
            f"[EVAL | N={len(in_df)}] Macro-AUPRC={np.mean(aps):.4f} | "
            f"Macro-AUROC={np.mean(aucs):.4f} | Macro-MCC@0.50={np.mean(mccs):.4f}",
            flush=True,
        )
        print("  " + " | ".join(parts), flush=True)

    print(f"[DONE] Inference finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
