#!/usr/bin/env python3
"""
script/04b_eval_fart_zeroshot.py
Zero-shot diagnostic evaluation of the published FART molecular-taste model
(`FartLabs/FART_Augmented`, Zimmermann et al., npj Science of Food 2025) on the
Crossavor oligopeptide benchmark.

Evaluates:
  1. Primary pre-lock zero-shot audit on the development set (datasets/train.csv,
     N = 947), plus Folds 1-4 (N = 738) and Fold 0 casein-rich cluster stress
     test (N = 209).
  2. Tokenizer and stereochemistry audit: token length distribution (0 truncated
     sequences at max_length=512, 0 UNK tokens) and non-isomeric SMILES
     sensitivity (isomericSmiles=False, matching FART's corpus convention).
  3. 10-view randomized-SMILES test-time averaging (matching FART_Augmented's
     official augmentation inference protocol) and view-consensus rate.
  4. Length-regime stratification (L <= 3, L = 4-7, L >= 8) and single-taste vs.
     multi-taste breakdown.
  5. Optional post-lock held-out test audit (datasets/test.csv, N = 166) and
     optional FART training-corpus overlap check (--fart_curated_csv).

Outputs are saved to results/baselines/fart_zeroshot/.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from sklearn.metrics import average_precision_score, brier_score_loss, matthews_corrcoef, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "FartLabs/FART_Augmented"
OVERLAP_TASTES = ["bitter", "umami", "sweet", "sour"]
ALL_TASTES = ["bitter", "umami", "sweet", "sour", "salty"]


def _infer_smiles(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    smiles_list: List[str],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Length-sorted deterministic batched softmax inference (zero effect on outputs)."""
    order = np.argsort([len(s) for s in smiles_list])
    inv_order = np.argsort(order)
    sorted_smiles = [smiles_list[i] for i in order]

    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(sorted_smiles), batch_size):
            batch = sorted_smiles[i : i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            chunks.append(probs)
    return np.vstack(chunks)[inv_order].astype(np.float32)


def _generate_random_smiles_views(smiles_list: List[str], n_views: int = 10, seed: int = 42) -> List[List[str]]:
    """Generate deterministic randomized SMILES views per peptide (matching FART's augmentation)."""
    py_rng = random.Random(seed)
    all_views: List[List[str]] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        views = [smi]
        if mol is not None and n_views > 1:
            # Deterministic RDKit randomized SMILES via seeded atom permutation
            seen = {smi}
            n_atoms = mol.GetNumAtoms()
            attempts = 0
            while len(views) < n_views and attempts < n_views * 6:
                attempts += 1
                perm = list(range(n_atoms))
                py_rng.shuffle(perm)
                rmol = Chem.RenumberAtoms(mol, perm)
                rsmi = Chem.MolToSmiles(rmol, canonical=False, isomericSmiles=True)
                if rsmi not in seen:
                    seen.add(rsmi)
                    views.append(rsmi)
            while len(views) < n_views:
                views.append(smi)
        all_views.append(views)
    return all_views


def _infer_tta(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    smiles_list: List[str],
    device: torch.device,
    n_views: int = 10,
    seed: int = 42,
    batch_size: int = 64,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run n_views randomized-SMILES TTA and compute view-level argmax consensus."""
    views_per_mol = _generate_random_smiles_views(smiles_list, n_views=n_views, seed=seed)
    flat_smiles = [v for views in views_per_mol for v in views]
    flat_probs = _infer_smiles(model, tokenizer, flat_smiles, device=device, batch_size=batch_size)
    probs_3d = flat_probs.reshape(len(smiles_list), n_views, -1)
    mean_probs = probs_3d.mean(axis=1).astype(np.float32)

    view_preds = np.argmax(probs_3d, axis=-1)
    unanimous = np.all(view_preds == view_preds[:, [0]], axis=1)
    majority_frac = np.mean(
        [np.max(np.bincount(row, minlength=probs_3d.shape[-1])) / float(n_views) for row in view_preds]
    )
    consensus_meta = {
        "n_views": int(n_views),
        "seed": int(seed),
        "unanimous_agreement_count": int(unanimous.sum()),
        "unanimous_agreement_pct": round(100.0 * float(unanimous.mean()), 2),
        "mean_majority_vote_pct": round(100.0 * float(majority_frac), 2),
    }
    return mean_probs, consensus_meta


def _tokenizer_audit(tokenizer: AutoTokenizer, smiles_list: List[str]) -> Dict[str, Any]:
    unk_id = tokenizer.unk_token_id
    lens = []
    n_unk = 0
    n_tok = 0
    for s in smiles_list:
        ids = tokenizer.encode(s, truncation=False)
        lens.append(len(ids))
        n_tok += len(ids)
        if unk_id is not None:
            n_unk += ids.count(unk_id)
    arr = np.asarray(lens, dtype=int)
    return {
        "n_sequences": int(len(smiles_list)),
        "min_tokens": int(arr.min()),
        "median_tokens": round(float(np.median(arr)), 1),
        "p95_tokens": round(float(np.percentile(arr, 95)), 1),
        "max_tokens": int(arr.max()),
        "n_truncated_at_512": int((arr > 512).sum()),
        "unk_token_count": int(n_unk),
        "unk_token_pct": round(100.0 * n_unk / max(n_tok, 1), 4),
    }


def _safe_auprc(y: np.ndarray, sc: np.ndarray) -> float:
    return float(average_precision_score(y, sc)) if len(np.unique(y)) > 1 else float(y.mean())


def _safe_auroc(y: np.ndarray, sc: np.ndarray) -> float:
    return float(roc_auc_score(y, sc)) if len(np.unique(y)) > 1 else 0.5


def _safe_mcc(y: np.ndarray, yp: np.ndarray) -> float:
    return float(matthews_corrcoef(y, yp)) if (len(np.unique(y)) > 1 and len(np.unique(yp)) > 1) else 0.0


def _eval_subset(
    sub_df: pd.DataFrame,
    sub_probs: np.ndarray,
    fart_map: Dict[str, int],
    id2label: Dict[int, str],
    name: str,
    cluster_col: Optional[str] = None,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {"subset": name, "n": int(len(sub_df)), "per_taste": {}}
    pred_cls = np.argmax(sub_probs, axis=1)
    res["predicted_argmax_counts"] = {id2label[k]: int((pred_cls == k).sum()) for k in sorted(id2label)}

    auprcs_4, aurocs_4, mccs_arg_4, mccs_05_4, prevs_4 = [], [], [], [], []
    for t in OVERLAP_TASTES:
        y = sub_df[t].values.astype(int)
        sc = sub_probs[:, fart_map[t]]
        yp_arg = (pred_cls == fart_map[t]).astype(int)
        yp_05 = (sc >= 0.5).astype(int)
        ap = _safe_auprc(y, sc)
        auc = _safe_auroc(y, sc)
        m_arg = _safe_mcc(y, yp_arg)
        m_05 = _safe_mcc(y, yp_05)
        brier = float(brier_score_loss(y, sc))
        prev = float(y.mean())
        res["per_taste"][t] = {
            "n_pos": int(y.sum()),
            "prevalence": round(prev, 4),
            "mean_pred_prob": round(float(sc.mean()), 4),
            "auprc": round(ap, 4),
            "auroc": round(auc, 4),
            "mcc_argmax": round(m_arg, 4),
            "mcc_thr05": round(m_05, 4),
            "brier": round(brier, 4),
        }
        auprcs_4.append(ap)
        aurocs_4.append(auc)
        mccs_arg_4.append(m_arg)
        mccs_05_4.append(m_05)
        prevs_4.append(prev)

    salty_y = sub_df["salty"].values.astype(int)
    salty_prev = float(salty_y.mean())
    res["per_taste"]["salty_unsupported"] = {
        "n_pos": int(salty_y.sum()),
        "prevalence": round(salty_prev, 4),
        "auprc_chance": round(salty_prev, 4),
        "auroc_chance": 0.5,
        "mcc_chance": 0.0,
    }
    res["mean_prev_4taste"] = round(float(np.mean(prevs_4)), 4)
    res["mean_prev_5taste"] = round(float(np.mean(prevs_4 + [salty_prev])), 4)
    res["macro_4taste_auprc"] = round(float(np.mean(auprcs_4)), 4)
    res["macro_4taste_auroc"] = round(float(np.mean(aurocs_4)), 4)
    res["macro_4taste_mcc_argmax"] = round(float(np.mean(mccs_arg_4)), 4)
    res["macro_4taste_mcc_thr05"] = round(float(np.mean(mccs_05_4)), 4)
    res["macro_5taste_auprc_with_salty_chance"] = round(float(np.mean(auprcs_4 + [salty_prev])), 4)
    res["macro_5taste_auroc_with_salty_chance"] = round(float(np.mean(aurocs_4 + [0.5])), 4)
    res["macro_5taste_mcc_argmax_with_salty_zero"] = round(float(np.mean(mccs_arg_4 + [0.0])), 4)
    res["macro_5taste_mcc_thr05_with_salty_zero"] = round(float(np.mean(mccs_05_4 + [0.0])), 4)

    if cluster_col is not None and cluster_col in sub_df.columns and n_boot > 0:
        clusters = sub_df[cluster_col].values
        uniq_c = np.unique(clusters)
        c2idx = [np.where(clusters == c)[0] for c in uniq_c]
        rng = np.random.default_rng(42)
        y_mat = sub_df[OVERLAP_TASTES].values.astype(int)
        s_mat = np.column_stack([sub_probs[:, fart_map[t]] for t in OVERLAP_TASTES])
        p_arg_mat = np.column_stack([(pred_cls == fart_map[t]).astype(int) for t in OVERLAP_TASTES])
        y_salty = sub_df["salty"].values.astype(int)

        ap4_b, auc4_b, mcc4_b, ap5_b = [], [], [], []
        for _ in range(n_boot):
            idx = np.concatenate([c2idx[i] for i in rng.integers(0, len(uniq_c), size=len(uniq_c))])
            aps = [_safe_auprc(y_mat[idx, j], s_mat[idx, j]) for j in range(4)]
            aucs = [_safe_auroc(y_mat[idx, j], s_mat[idx, j]) for j in range(4)]
            mccs = [_safe_mcc(y_mat[idx, j], p_arg_mat[idx, j]) for j in range(4)]
            ap4_b.append(np.mean(aps))
            auc4_b.append(np.mean(aucs))
            mcc4_b.append(np.mean(mccs))
            ap5_b.append(np.mean(aps + [float(y_salty[idx].mean())]))
        res["cluster_bootstrap_95ci"] = {
            "n_clusters": int(len(uniq_c)),
            "n_boot": int(n_boot),
            "macro_4taste_auprc": [round(float(x), 4) for x in np.percentile(ap4_b, [2.5, 97.5])],
            "macro_4taste_auroc": [round(float(x), 4) for x in np.percentile(auc4_b, [2.5, 97.5])],
            "macro_4taste_mcc_argmax": [round(float(x), 4) for x in np.percentile(mcc4_b, [2.5, 97.5])],
            "macro_5taste_auprc": [round(float(x), 4) for x in np.percentile(ap5_b, [2.5, 97.5])],
        }
    return res


def _to_nonisomeric(smiles_list: List[str]) -> List[str]:
    return [Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False, canonical=True) for s in smiles_list]


def _to_ik14(smiles_list: List[str]) -> List[str]:
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        out.append(Chem.MolToInchiKey(m)[:14] if m is not None else "")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot FART (FartLabs/FART_Augmented) diagnostic audit.")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or 'cuda:0'")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--include_test", action="store_true", help="Also run post-lock audit on datasets/test.csv")
    parser.add_argument("--run_noniso", action="store_true", help="Run non-isomeric SMILES sensitivity on dev set")
    parser.add_argument("--run_tta10", action="store_true", help="Run 10-view randomized-SMILES TTA audit")
    parser.add_argument("--fart_curated_csv", type=str, default="", help="Optional path to FART fart_curated.csv for overlap audit")
    args = parser.parse_args()

    if args.device == "auto" or (args.device.startswith("cuda") and not torch.cuda.is_available()):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    out_dir = PROJECT_ROOT / "results/baselines/fart_zeroshot"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_dev = pd.read_csv(PROJECT_ROOT / "datasets/train.csv")
    dev_smiles = df_dev["canonical_smiles"].astype(str).tolist()
    dev_len = df_dev["sequence"].astype(str).str.len().values
    dev_n_tastes = df_dev[ALL_TASTES].values.sum(axis=1)

    print(f"Loading {MODEL_ID} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(device)
    model.eval()

    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    fart_map = {t: label2id[t] for t in OVERLAP_TASTES}

    print(f"Evaluating canonical SMILES on development set (N = {len(df_dev)})...", flush=True)
    dev_probs = _infer_smiles(model, tokenizer, dev_smiles, device=device, batch_size=args.batch_size)
    np.save(out_dir / "dev_probs.npy", dev_probs)

    sample_iso = dev_smiles[0]
    sample_noniso = _to_nonisomeric([sample_iso])[0]
    toks_iso = tokenizer.tokenize(sample_iso)
    toks_noniso = tokenizer.tokenize(sample_noniso)

    report: Dict[str, Any] = {
        "model_id": MODEL_ID,
        "id2label": id2label,
        "fart_label_map": fart_map,
        "tokenizer_audit_dev": _tokenizer_audit(tokenizer, dev_smiles),
        "tokenizer_strips_chiral_brackets": (toks_iso == toks_noniso),
        "dev_all_947": _eval_subset(df_dev, dev_probs, fart_map, id2label, "dev_all_947", cluster_col="cv_cluster_id", n_boot=2000),
        "dev_folds_1_to_4": _eval_subset(
            df_dev[df_dev["fold"] != 0], dev_probs[df_dev["fold"].values != 0],
            fart_map, id2label, "dev_folds_1_to_4", cluster_col="cv_cluster_id", n_boot=2000,
        ),
        "dev_fold0_casein": _eval_subset(
            df_dev[df_dev["fold"] == 0], dev_probs[df_dev["fold"].values == 0],
            fart_map, id2label, "dev_fold0_casein", cluster_col=None, n_boot=0,
        ),
        "dev_by_length": {
            "short_le3": _eval_subset(df_dev[dev_len <= 3], dev_probs[dev_len <= 3], fart_map, id2label, "L<=3"),
            "medium_4_to_7": _eval_subset(
                df_dev[(dev_len >= 4) & (dev_len <= 7)], dev_probs[(dev_len >= 4) & (dev_len <= 7)],
                fart_map, id2label, "L=4-7",
            ),
            "long_ge8": _eval_subset(df_dev[dev_len >= 8], dev_probs[dev_len >= 8], fart_map, id2label, "L>=8"),
        },
        "dev_by_multiplicity": {
            "single_taste": _eval_subset(df_dev[dev_n_tastes == 1], dev_probs[dev_n_tastes == 1], fart_map, id2label, "single_taste"),
            "multi_taste": _eval_subset(df_dev[dev_n_tastes >= 2], dev_probs[dev_n_tastes >= 2], fart_map, id2label, "multi_taste"),
        },
    }

    if args.run_noniso:
        print("Evaluating non-isomeric SMILES sensitivity (isomericSmiles=False)...", flush=True)
        dev_noniso = _to_nonisomeric(dev_smiles)
        dev_probs_noniso = _infer_smiles(model, tokenizer, dev_noniso, device=device, batch_size=args.batch_size)
        np.save(out_dir / "dev_probs_noniso.npy", dev_probs_noniso)
        report["dev_nonisomeric_sensitivity"] = _eval_subset(
            df_dev, dev_probs_noniso, fart_map, id2label, "dev_nonisomeric_947",
        )

    if args.run_tta10:
        print("Evaluating 10-view randomized-SMILES TTA on development set (9,470 sequences)...", flush=True)
        dev_probs_tta, dev_cons = _infer_tta(
            model, tokenizer, dev_smiles, device=device, n_views=10, seed=42, batch_size=args.batch_size,
        )
        np.save(out_dir / "dev_probs_tta10.npy", dev_probs_tta)
        tta_eval = _eval_subset(df_dev, dev_probs_tta, fart_map, id2label, "dev_tta10_947", cluster_col="cv_cluster_id", n_boot=2000)
        tta_eval["view_consensus"] = dev_cons
        report["dev_tta10"] = tta_eval

    if args.fart_curated_csv:
        fc_path = Path(args.fart_curated_csv)
        if fc_path.exists():
            print(f"Auditing FART training-corpus overlap against {fc_path.name}...", flush=True)
            fc = pd.read_csv(fc_path)
            fc_noniso = set(_to_nonisomeric(fc["Canonicalized SMILES"].dropna().astype(str).tolist()))
            fc_ik14 = set(_to_ik14(fc["Canonicalized SMILES"].dropna().astype(str).tolist()))
            dev_noniso_arr = _to_nonisomeric(dev_smiles)
            dev_ik14_arr = _to_ik14(dev_smiles)
            in_noniso = np.array([s in fc_noniso for s in dev_noniso_arr], dtype=bool)
            in_ik14 = np.array([k in fc_ik14 for k in dev_ik14_arr], dtype=bool)
            report["fart_corpus_overlap_dev"] = {
                "fart_corpus_n": int(len(fc)),
                "exact_noniso_smiles_overlap": int(in_noniso.sum()),
                "connectivity_inchikey14_overlap": int(in_ik14.sum()),
                "seen_in_fart_ik14": _eval_subset(df_dev[in_ik14], dev_probs[in_ik14], fart_map, id2label, "seen_in_fart"),
                "unseen_in_fart_ik14": _eval_subset(df_dev[~in_ik14], dev_probs[~in_ik14], fart_map, id2label, "unseen_in_fart"),
            }

    if args.include_test:
        df_te = pd.read_csv(PROJECT_ROOT / "datasets/test.csv")
        te_smiles = df_te["canonical_smiles"].astype(str).tolist()
        print(f"Evaluating post-lock held-out test set (N = {len(df_te)})...", flush=True)
        te_probs = _infer_smiles(model, tokenizer, te_smiles, device=device, batch_size=args.batch_size)
        np.save(out_dir / "test_probs.npy", te_probs)
        report["tokenizer_audit_test"] = _tokenizer_audit(tokenizer, te_smiles)
        report["test_all_166"] = _eval_subset(df_te, te_probs, fart_map, id2label, "test_all_166", cluster_col="cluster_id", n_boot=2000)

        if args.run_tta10:
            print("Evaluating 10-view randomized-SMILES TTA on held-out test set (1,660 sequences)...", flush=True)
            te_probs_tta, te_cons = _infer_tta(
                model, tokenizer, te_smiles, device=device, n_views=10, seed=42, batch_size=args.batch_size,
            )
            np.save(out_dir / "test_probs_tta10.npy", te_probs_tta)
            te_tta_eval = _eval_subset(df_te, te_probs_tta, fart_map, id2label, "test_tta10_166", cluster_col="cluster_id", n_boot=2000)
            te_tta_eval["view_consensus"] = te_cons
            report["test_tta10_166"] = te_tta_eval

        if args.fart_curated_csv and Path(args.fart_curated_csv).exists():
            te_noniso_arr = _to_nonisomeric(te_smiles)
            te_ik14_arr = _to_ik14(te_smiles)
            te_in_noniso = np.array([s in fc_noniso for s in te_noniso_arr], dtype=bool)
            te_in_ik14 = np.array([k in fc_ik14 for k in te_ik14_arr], dtype=bool)
            report["fart_corpus_overlap_test"] = {
                "exact_noniso_smiles_overlap": int(te_in_noniso.sum()),
                "connectivity_inchikey14_overlap": int(te_in_ik14.sum()),
                "unseen_in_fart_ik14": _eval_subset(df_te[~te_in_ik14], te_probs[~te_in_ik14], fart_map, id2label, "test_unseen_in_fart"),
            }

    out_json = out_dir / "zeroshot_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved complete zero-shot FART audit to {out_json}", flush=True)
    d9 = report["dev_all_947"]
    print(
        f"  Dev (N=947) canonical: 4-taste AP={d9['macro_4taste_auprc']:.4f} AUC={d9['macro_4taste_auroc']:.4f} "
        f"MCC_arg={d9['macro_4taste_mcc_argmax']:.4f} | 5-taste AP={d9['macro_5taste_auprc_with_salty_chance']:.4f}",
        flush=True,
    )
    if "dev_tta10" in report:
        dt = report["dev_tta10"]
        print(
            f"  Dev (N=947) TTA-10   : 4-taste AP={dt['macro_4taste_auprc']:.4f} AUC={dt['macro_4taste_auroc']:.4f} "
            f"MCC_arg={dt['macro_4taste_mcc_argmax']:.4f} | unanimous={dt['view_consensus']['unanimous_agreement_pct']:.1f}%",
            flush=True,
        )
    if "test_all_166" in report:
        t9 = report["test_all_166"]
        print(
            f"  Test (N=166) canonical: 4-taste AP={t9['macro_4taste_auprc']:.4f} AUC={t9['macro_4taste_auroc']:.4f} "
            f"MCC_arg={t9['macro_4taste_mcc_argmax']:.4f} | 5-taste AP={t9['macro_5taste_auprc_with_salty_chance']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
