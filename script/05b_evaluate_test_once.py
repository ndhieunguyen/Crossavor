#!/usr/bin/env python3
"""
script/05b_evaluate_test_once.py
Crossavor: Gated Single-Touch Held-Out Test Evaluator (N = 166)

Protocol safeguards:
  1. Verifies `cv_results.json` exists and checks `go_gate.passed` unless
     `--override_gate` is explicitly set.
  2. Requires `--confirm_single_touch`.
  3. Enforces an atomic single-touch ledger (`test_access_ledger.json`) so
     `datasets/test.csv` is not evaluated repeatedly for the same model.
  4. Computes Macro-AUPRC, Macro-AUROC, Macro-MCC at 0.50, and paired
     131-component cluster bootstrap comparisons (B = 10,000) against
     Pep-Taste-Predictor and Fine-tuned FART with BH-FDR per-taste q-values.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

if torch.get_num_threads() > 4:
    torch.set_num_threads(4)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.crossavor import TASTES
from src.models.crossavor_splitplr import CrossavorSplitPLRModel, build_conventional_130d_matrix
from src.training.engine import load_crossavor_features


def bh_fdr(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, pvals[idx] * m / float(rank_rev + 1))
        adj[idx] = val
        prev = val
    return [round(float(x), 4) for x in adj]


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-touch final test evaluator for locked Crossavor champion.")
    parser.add_argument("--exp_dir", type=str, default=str(PROJECT_ROOT / "results/crossavor_concat"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--confirm_single_touch", action="store_true", help="Required safety confirmation.")
    parser.add_argument("--override_gate", action="store_true", help="Explicitly override CV Go Gate (logged).")
    args = parser.parse_args()

    if not args.confirm_single_touch:
        raise SystemExit("[BLOCKED] Pass --confirm_single_touch to execute the single held-out test evaluation.")

    exp_dir = Path(args.exp_dir)
    cv_res_path = exp_dir / "cv_results.json"
    if not cv_res_path.exists():
        raise SystemExit(f"[BLOCKED] Missing {cv_res_path}. Run script/05_train_crossavor.py first.")

    cv_res = json.loads(cv_res_path.read_text(encoding="utf-8"))
    if not cv_res["go_gate"]["passed"] and not args.override_gate:
        raise SystemExit(
            f"[BLOCKED] CV Go Gate FAILED (CV_Score={cv_res['go_gate']['observed_cv_score']:.4f} < 0.5548). "
            "Aborted without touching datasets/test.csv."
        )

    ledger_path = exp_dir / "test_access_ledger.json"
    if ledger_path.exists():
        raise SystemExit(f"[BLOCKED] Single-touch test evaluation already recorded at {ledger_path}.")

    te_path = PROJECT_ROOT / "datasets/test.csv"
    if not te_path.exists():
        raise RuntimeError(f"Missing test dataset: {te_path}")
    test_df = pd.read_csv(te_path)
    assert "fold" not in test_df.columns, "test.csv must not contain a fold column!"

    y_test = test_df[TASTES].values.astype(int)
    te_ids = test_df["peptide_id"].values.astype(str)
    te_clusters = test_df["cluster_id"].values.astype(int)
    seqs_te = test_df["sequence"].astype(str).tolist()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    feat, _ = load_crossavor_features(
        PROJECT_ROOT / "features",
        load_test=True,
        need_tokens=False,
        need_tyche=True,
        need_tyche_tokens=False,
        need_lora_prefixes=True,
        need_tyche_prefixes=True,
    )
    X_conv_te_raw, cont_idx, _ = build_conventional_130d_matrix(feat["bio16_test"], seqs_te)

    len_te = torch.tensor(feat["len_test"], dtype=torch.float32, device=device)
    pep_pre = torch.tensor(feat["pep_prefix_test"], dtype=torch.float32, device=device)
    pep_msk = torch.tensor(feat["pep_prefix_mask_test"], dtype=torch.int8, device=device)
    mol_pre = torch.tensor(feat["mol_prefix_test"], dtype=torch.float16, device=device)
    mol_msk = torch.tensor(feat["mol_prefix_mask_test"], dtype=torch.int8, device=device)
    ty_pre = torch.from_numpy(feat["mol_tyche_prefix_test"])
    ty_msk = torch.from_numpy(feat["mol_tyche_prefix_mask_test"])

    ckpt_paths = sorted((exp_dir / "checkpoints").glob("*.pt"))
    assert len(ckpt_paths) > 0, "No checkpoints found!"

    exp_name = str(cv_res.get("experiment", exp_dir.name))
    fusion_mode = str(cv_res.get("fusion_mode", cv_res.get("best_hyperparameters", {}).get("fusion_mode", "concat")))
    ledger_body = json.dumps({
        "experiment": exp_name,
        "fusion_mode": fusion_mode,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_checkpoints": len(ckpt_paths),
        "cv_score": cv_res["go_gate"]["observed_cv_score"],
        "gate_passed": cv_res["go_gate"]["passed"],
        "override_gate": bool(args.override_gate),
    }, indent=2).encode("utf-8")
    try:
        fd = os.open(str(ledger_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            os.write(fd, ledger_body)
        finally:
            os.close(fd)
    except FileExistsError:
        raise SystemExit(f"[BLOCKED] Single-touch test evaluation already recorded at {ledger_path}.")

    probs_ens = np.zeros((len(test_df), 5), dtype=np.float64)
    for cp in ckpt_paths:
        ck = torch.load(cp, map_location=device, weights_only=False)
        model = CrossavorSplitPLRModel(
            hp=ck["hp"], cont_idx=ck["cont_idx"], bin_idx=ck["bin_idx"],
            pep_dim=int(pep_pre.shape[-1]), mol_dim=int(mol_pre.shape[-1]), len_dim=4,
        ).to(device)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.eval()

        X_te = X_conv_te_raw.copy()
        mu = np.array(ck["sc_cont_mean"], dtype=np.float32)
        sd = np.where(np.array(ck["sc_cont_scale"], dtype=np.float32) == 0, 1.0, np.array(ck["sc_cont_scale"], dtype=np.float32))
        X_te[:, cont_idx] = np.clip((X_te[:, cont_idx] - mu) / sd, -8.0, 8.0)
        conv_t = torch.tensor(X_te, dtype=torch.float32, device=device)

        use_tta = bool(ck["hp"].get("use_tyche_tta", True))
        views = list(range(10)) if use_tta else [0]
        acc_v = np.zeros((len(test_df), 5), dtype=np.float64)
        bs = max(1, int(args.batch_size))
        with torch.no_grad():
            for vk in views:
                v_probs = np.zeros((len(test_df), 5), dtype=np.float32)
                for st in range(0, len(test_df), bs):
                    en = min(len(test_df), st + bs)
                    if vk == 0:
                        ms, mm = mol_pre[st:en], mol_msk[st:en]
                    else:
                        ms = ty_pre[st:en, vk - 1].to(device, non_blocking=True)
                        mm = ty_msk[st:en, vk - 1].to(device, non_blocking=True)
                    lg = model(pep_pre[st:en], pep_msk[st:en], ms, mm, conv_t[st:en], len_te[st:en])
                    v_probs[st:en] = torch.sigmoid(lg).cpu().numpy()
                acc_v += v_probs
        probs_ens += acc_v / float(len(views))

    test_probs = (probs_ens / float(len(ckpt_paths))).astype(np.float32)
    np.save(exp_dir / "test_probs.npy", test_probs)

    pred_df = pd.DataFrame({"peptide_id": te_ids, "sequence": seqs_te})
    for j, t in enumerate(TASTES):
        pred_df[f"true_{t}"] = y_test[:, j]
        pred_df[f"prob_{t}"] = np.round(test_probs[:, j], 6)
        pred_df[f"pred05_{t}"] = (test_probs[:, j] >= 0.5).astype(int)
    pred_df.to_csv(exp_dir / "test_predictions.csv", index=False)

    pt = {}
    for j, t in enumerate(TASTES):
        pt[t] = {
            "auprc": round(float(average_precision_score(y_test[:, j], test_probs[:, j])), 4),
            "auroc": round(float(roc_auc_score(y_test[:, j], test_probs[:, j])), 4),
            "mcc_05": round(float(matthews_corrcoef(y_test[:, j], (test_probs[:, j] >= 0.5).astype(int))), 4),
        }

    pep_dirs = sorted((PROJECT_ROOT / "results/baselines/pep_taste_predictor").glob("final_*"))
    fart_test_csv = PROJECT_ROOT / "results/baselines/fart_finetuned/test_predictions.csv"
    ref_models: List[tuple] = []
    pep_mcc = None
    fart_mcc = None
    if pep_dirs and (pep_dirs[-1] / "test_predictions.csv").exists():
        p_pep = pd.read_csv(pep_dirs[-1] / "test_predictions.csv").set_index("peptide_id").loc[te_ids][[f"prob_{t}" for t in TASTES]].values
        pep_mcc = {TASTES[j]: float(matthews_corrcoef(y_test[:, j], (p_pep[:, j] >= 0.5).astype(int))) for j in range(5)}
        ref_models.append(("pep_taste_predictor", p_pep))
    if fart_test_csv.exists():
        p_fart = pd.read_csv(fart_test_csv).set_index("peptide_id").loc[te_ids][[f"prob_{t}" for t in TASTES]].values
        fart_mcc = {TASTES[j]: float(matthews_corrcoef(y_test[:, j], (p_fart[:, j] >= 0.5).astype(int))) for j in range(5)}
        ref_models.append(("fart_finetuned", p_fart))

    test_wins_both = (
        sum(pt[t]["mcc_05"] > max(pep_mcc[t], fart_mcc[t]) for t in TASTES)
        if (pep_mcc is not None and fart_mcc is not None) else -1
    )
    macro_ap = round(float(np.mean([pt[t]["auprc"] for t in TASTES])), 4)
    macro_auc = round(float(np.mean([pt[t]["auroc"] for t in TASTES])), 4)
    macro_mcc = round(float(np.mean([pt[t]["mcc_05"] for t in TASTES])), 4)
    wins_str = f"{test_wins_both}/5" if test_wins_both >= 0 else "n/a (baselines absent)"
    pt_detail = " | ".join(
        f"{t}={pt[t]['mcc_05']:.4f}"
        + (f" (Pep={pep_mcc[t]:.4f}, FART={fart_mcc[t]:.4f})" if (pep_mcc is not None and fart_mcc is not None) else "")
        for t in TASTES
    )
    print(
        f"\n[TEST RESULT | {exp_name}] Macro-AUPRC={macro_ap:.4f} | Macro-AUROC={macro_auc:.4f} | "
        f"Macro-MCC@0.50={macro_mcc:.4f} | Per-Taste Wins vs Both={wins_str}\n"
        f"  Per-Taste MCC@0.50: {pt_detail}",
        flush=True,
    )

    comparisons: Dict[str, Any] = {}
    if ref_models:
        rng = np.random.default_rng(42)
        uniq_cl = np.unique(te_clusters)
        cl_idx = [np.where(te_clusters == c)[0] for c in uniq_cl]
        B = int(args.n_boot)
        boot_idx = [np.concatenate([cl_idx[c] for c in rng.integers(0, len(uniq_cl), size=len(uniq_cl))]) for _ in range(B)]

        def eval_vec(yt, yp):
            aps = [average_precision_score(yt[:, j], yp[:, j]) if len(np.unique(yt[:, j])) > 1 else np.nan for j in range(5)]
            aucs = [roc_auc_score(yt[:, j], yp[:, j]) if len(np.unique(yt[:, j])) > 1 else np.nan for j in range(5)]
            mcs = [matthews_corrcoef(yt[:, j], (yp[:, j] >= 0.5).astype(int)) if (len(np.unique(yt[:, j])) > 1 and len(np.unique((yp[:, j] >= 0.5).astype(int))) > 1) else 0.0 for j in range(5)]
            return float(np.nanmean(aps)), float(np.nanmean(aucs)), float(np.mean(mcs)), aps, mcs

        cur_b = [eval_vec(y_test[idx], test_probs[idx]) for idx in boot_idx]
        cur_ap_b = np.array([x[0] for x in cur_b])
        cur_auc_b = np.array([x[1] for x in cur_b])
        cur_mc_b = np.array([x[2] for x in cur_b])

        for ref_name, ref_p in ref_models:
            ref_b = [eval_vec(y_test[idx], ref_p[idx]) for idx in boot_idx]
            d_ap = cur_ap_b - np.array([x[0] for x in ref_b])
            d_auc = cur_auc_b - np.array([x[1] for x in ref_b])
            d_mc = cur_mc_b - np.array([x[2] for x in ref_b])
            pt_p_ap, pt_p_mc = [], []
            pt_comp = {}
            for j, t in enumerate(TASTES):
                dj_ap = np.array([cur_b[b][3][j] - ref_b[b][3][j] for b in range(B)])
                dj_mc = np.array([cur_b[b][4][j] - ref_b[b][4][j] for b in range(B)])
                dj_ap = dj_ap[np.isfinite(dj_ap)]
                p_ap_j = float(2 * min(np.mean(dj_ap <= 0), np.mean(dj_ap >= 0)))
                p_mc_j = float(2 * min(np.mean(dj_mc <= 0), np.mean(dj_mc >= 0)))
                pt_p_ap.append(p_ap_j)
                pt_p_mc.append(p_mc_j)
                pt_comp[t] = {
                    "delta_auprc": round(float(np.mean(dj_ap)), 4),
                    "ci95_auprc": [round(float(np.percentile(dj_ap, 2.5)), 4), round(float(np.percentile(dj_ap, 97.5)), 4)],
                    "p_auprc": round(p_ap_j, 4),
                    "delta_mcc05": round(float(np.mean(dj_mc)), 4),
                    "ci95_mcc05": [round(float(np.percentile(dj_mc, 2.5)), 4), round(float(np.percentile(dj_mc, 97.5)), 4)],
                    "p_mcc05": round(p_mc_j, 4),
                }
            q_ap, q_mc = bh_fdr(pt_p_ap), bh_fdr(pt_p_mc)
            for j, t in enumerate(TASTES):
                pt_comp[t]["q_bh_auprc"] = q_ap[j]
                pt_comp[t]["q_bh_mcc05"] = q_mc[j]
            comparisons[ref_name] = {
                "macro_auprc": {"delta": round(float(d_ap.mean()), 4), "ci95": [round(float(np.percentile(d_ap, 2.5)), 4), round(float(np.percentile(d_ap, 97.5)), 4)], "p": round(float(2 * min(np.mean(d_ap <= 0), np.mean(d_ap >= 0))), 4)},
                "macro_auroc": {"delta": round(float(d_auc.mean()), 4), "ci95": [round(float(np.percentile(d_auc, 2.5)), 4), round(float(np.percentile(d_auc, 97.5)), 4)], "p": round(float(2 * min(np.mean(d_auc <= 0), np.mean(d_auc >= 0))), 4)},
                "macro_mcc05": {"delta": round(float(d_mc.mean()), 4), "ci95": [round(float(np.percentile(d_mc, 2.5)), 4), round(float(np.percentile(d_mc, 97.5)), 4)], "p": round(float(2 * min(np.mean(d_mc <= 0), np.mean(d_mc >= 0))), 4)},
                "per_taste": pt_comp,
            }

    out = {
        "experiment": exp_name,
        "fusion_mode": fusion_mode,
        "model": "CrossavorSplitPLRModel",
        "n_checkpoints": len(ckpt_paths),
        "test_metrics": {
            "macro_auprc": macro_ap,
            "macro_auroc": macro_auc,
            "macro_mcc_05": macro_mcc,
            "test_wins_vs_both": int(test_wins_both),
            "per_taste": pt,
        },
        "paired_131cluster_bootstrap": comparisons,
    }
    (exp_dir / "test_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
