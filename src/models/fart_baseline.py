"""
src/models/fart_baseline.py
End-to-End Fine-Tuned FART (FartLabs/FART_Augmented) 5-Fold CV + Optuna + Held-Out Test.
Invoked cleanly via `script/04_run_baselines.py --model fart_finetuned --n_trials 25`.
"""

import copy
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from src.data.integrity import verify_dataset_integrity

optuna.logging.set_verbosity(optuna.logging.WARNING)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TASTES = ["bitter", "umami", "sweet", "sour", "salty"]
MODEL_ID = "FartLabs/FART_Augmented"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class _TokenizedSmilesDataset(Dataset):
    def __init__(self, input_ids: List[List[int]], attention_mask: List[List[int]], labels: Optional[np.ndarray] = None):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Dict[str, Any] = {"input_ids": self.input_ids[idx], "attention_mask": self.attention_mask[idx]}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


def _make_collate_fn(pad_token_id: int):
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        bs = len(batch)
        ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        mask = torch.zeros((bs, max_len), dtype=torch.long)
        for i, x in enumerate(batch):
            l = len(x["input_ids"])
            ids[i, :l] = torch.tensor(x["input_ids"], dtype=torch.long)
            mask[i, :l] = torch.tensor(x["attention_mask"], dtype=torch.long)
        out = {"input_ids": ids, "attention_mask": mask}
        if "labels" in batch[0]:
            out["labels"] = torch.tensor(np.stack([x["labels"] for x in batch]), dtype=torch.float32)
        return out
    return collate


def _compute_metrics(probs: np.ndarray, y_true: np.ndarray, thresholds: np.ndarray) -> Dict[str, Any]:
    per_taste = {}
    aps, aucs, mccs, f1s = [], [], [], []
    for j, t in enumerate(TASTES):
        yt = y_true[:, j].astype(int)
        yp = probs[:, j]
        yb = (yp >= thresholds[j]).astype(int)
        ap = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.5
        mcc = float(matthews_corrcoef(yt, yb)) if (len(np.unique(yb)) > 1 and len(np.unique(yt)) > 1) else 0.0
        f1 = float(f1_score(yt, yb, zero_division=0))
        aps.append(ap); aucs.append(auc); mccs.append(mcc); f1s.append(f1)
        per_taste[t] = {"auprc": round(ap, 4), "auroc": round(auc, 4), "mcc": round(mcc, 4), "f1": round(f1, 4), "threshold": round(float(thresholds[j]), 4)}
    return {
        "macro_auprc": round(float(np.mean(aps)), 4),
        "macro_auroc": round(float(np.mean(aucs)), 4),
        "macro_mcc": round(float(np.mean(mccs)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_taste": per_taste,
    }


def _train_one_fold(
    base_template: nn.Module,
    tr_ids: List[List[int]], tr_mask: List[List[int]], y_tr: np.ndarray,
    va_ids: List[List[int]], va_mask: List[List[int]],
    hparams: Dict[str, Any], pad_token_id: int, device: torch.device, seed: int, return_model: bool = False,
) -> Tuple[np.ndarray, Optional[nn.Module]]:
    _set_seed(seed)
    model = copy.deepcopy(base_template).to(device)
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = float(hparams["dropout"])

    collate = _make_collate_fn(pad_token_id)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    tr_loader = DataLoader(
        _TokenizedSmilesDataset(tr_ids, tr_mask, y_tr),
        batch_size=int(hparams["batch_size"]),
        shuffle=True,
        generator=dl_gen,
        collate_fn=collate,
    )
    va_loader = DataLoader(_TokenizedSmilesDataset(va_ids, va_mask), batch_size=64, shuffle=False, collate_fn=collate)

    pw_mode = hparams["pos_weight_mode"]
    if pw_mode == "none":
        criterion = nn.BCEWithLogitsLoss()
    else:
        pos_c = np.clip(y_tr.sum(axis=0), 1.0, None)
        neg_c = np.clip(len(y_tr) - pos_c, 1.0, None)
        pw = np.sqrt(neg_c / pos_c) if pw_mode == "sqrt" else (neg_c / pos_c)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32, device=device))

    head_params, body_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head_params if ("classifier" in n or "score" in n) else body_params).append(p)

    lr = float(hparams["lr"])
    wd = float(hparams["weight_decay"])
    optimizer = torch.optim.AdamW([
        {"params": body_params, "lr": lr, "weight_decay": wd},
        {"params": head_params, "lr": lr * float(hparams["head_lr_mult"]), "weight_decay": wd},
    ])
    total_steps = max(1, int(hparams["epochs"]) * len(tr_loader))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps)

    model.train()
    for _ in range(int(hparams["epochs"])):
        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
            loss = criterion(out.logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

    model.eval()
    probs = []
    with torch.no_grad():
        for batch in va_loader:
            out = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
            probs.append(torch.sigmoid(out.logits).cpu().numpy())
    va_probs = np.vstack(probs).astype(np.float32)
    return va_probs, (model.cpu() if return_model else None)


def _predict_model(model: nn.Module, ids: List[List[int]], mask: List[List[int]], pad_token_id: int, device: torch.device) -> np.ndarray:
    model = model.to(device).eval()
    loader = DataLoader(_TokenizedSmilesDataset(ids, mask), batch_size=64, shuffle=False, collate_fn=_make_collate_fn(pad_token_id))
    probs = []
    with torch.no_grad():
        for batch in loader:
            out = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
            probs.append(torch.sigmoid(out.logits).cpu().numpy())
    model.cpu()
    return np.vstack(probs).astype(np.float32)


def run_fart_finetuned_baseline(
    project_root: Path,
    n_trials: int = 25,
    seed: int = 42,
    device_str: str = "cuda",
    dry_run: bool = False,
    final_test: bool = False,
    params_from: str = "",
    output_dir: Optional[Path] = None,
) -> None:
    """Run fine-tuned FART 5-fold Optuna CV (default 25 trials) and optional held-out test evaluation."""
    t_start = time.time()
    _set_seed(seed)
    verify_dataset_integrity(project_root, require_test=final_test)

    train_df = pd.read_csv(project_root / "datasets/train.csv")
    assert train_df.groupby("cv_cluster_id")["fold"].nunique().max() == 1
    y_train = train_df[TASTES].values.astype(np.float32)
    folds = train_df["fold"].values

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir = output_dir if output_dir is not None else (project_root / ("results/dry_run/fart_finetuned" if dry_run else "results/baselines/fart_finetuned"))
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
    tr_enc = [tokenizer(s, truncation=True, max_length=256) for s in train_df["canonical_smiles"].tolist()]
    tr_ids = [x["input_ids"] for x in tr_enc]
    tr_mask = [x["attention_mask"] for x in tr_enc]

    base_template = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=5, problem_type="multi_label_classification", ignore_mismatched_sizes=True
    ).cpu()

    def eval_5fold(hparams: Dict[str, Any], s_base: int, save_models: bool = False):
        oof = np.zeros_like(y_train, dtype=np.float32)
        models = []
        for f in range(5):
            va_idx = np.where(folds == f)[0]
            tr_idx = np.where(folds != f)[0]
            vp, m = _train_one_fold(
                base_template,
                [tr_ids[i] for i in tr_idx], [tr_mask[i] for i in tr_idx], y_train[tr_idx],
                [tr_ids[i] for i in va_idx], [tr_mask[i] for i in va_idx],
                hparams=hparams, pad_token_id=pad_id, device=device, seed=s_base + f, return_model=save_models,
            )
            oof[va_idx] = vp
            if save_models and m is not None:
                models.append(m)
        macro_ap = float(np.mean([average_precision_score(y_train[:, j], oof[:, j]) for j in range(5)]))
        return oof, macro_ap, models

    if params_from:
        p_path = Path(params_from)
        if not p_path.exists():
            p_path = project_root / params_from
        with open(p_path) as f:
            loaded = json.load(f)
        best_hparams = loaded.get("params", loaded)
    else:
        eff_trials = 2 if dry_run else n_trials
        def objective(trial: optuna.Trial) -> float:
            hp = {
                "lr": trial.suggest_float("lr", 1e-5, 1.5e-4, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True),
                "dropout": trial.suggest_float("dropout", 0.05, 0.30),
                "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
                "epochs": 1 if dry_run else trial.suggest_int("epochs", 8, 20),
                "pos_weight_mode": trial.suggest_categorical("pos_weight_mode", ["none", "sqrt", "balanced"]),
                "head_lr_mult": trial.suggest_categorical("head_lr_mult", [1.0, 3.0, 5.0]),
            }
            _, ap, _ = eval_5fold(hp, s_base=seed + trial.number * 10, save_models=False)
            return ap

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=eff_trials)
        best_hparams = dict(study.best_params)
        if dry_run:
            best_hparams["epochs"] = 1
        study.trials_dataframe().to_csv(out_dir / "optuna_study.csv", index=False)
        with open(out_dir / "best_hyperparameters.json", "w") as f:
            json.dump({"best_5fold_cv_auprc": round(float(study.best_value), 4), "params": best_hparams}, f, indent=2)

    oof_probs, _, fold_models = eval_5fold(best_hparams, s_base=seed, save_models=True)
    for f_idx, m in enumerate(fold_models):
        torch.save(m.state_dict(), ckpt_dir / f"fart_finetuned_fold_{f_idx}.pt")

    fixed_05 = np.full(5, 0.50, dtype=np.float32)
    cv_05 = _compute_metrics(oof_probs, y_train, fixed_05)

    oof_df = train_df[["peptide_id", "sequence", "fold", "cv_cluster_id"]].copy()
    for j, t in enumerate(TASTES):
        oof_df[f"true_{t}"] = y_train[:, j].astype(int)
        oof_df[f"prob_{t}"] = oof_probs[:, j]
    oof_df.to_csv(out_dir / "oof_predictions.csv", index=False)

    with open(out_dir / "cv_metrics.json", "w") as f:
        json.dump({
            "model_name": "fart_finetuned",
            "backbone": MODEL_ID,
            "n_cv_5fold": int(len(train_df)),
            "best_hyperparameters": best_hparams,
            "macro_auprc": cv_05["macro_auprc"],
            "macro_auroc": cv_05["macro_auroc"],
            "macro_mcc_05": cv_05["macro_mcc"],
            "macro_f1_05": cv_05["macro_f1"],
        }, f, indent=2)

    if final_test and not dry_run:
        test_df = pd.read_csv(project_root / "datasets/test.csv")
        assert "fold" not in test_df.columns
        y_test = test_df[TASTES].values.astype(np.float32)
        te_enc = [tokenizer(s, truncation=True, max_length=256) for s in test_df["canonical_smiles"].tolist()]
        te_ids = [x["input_ids"] for x in te_enc]
        te_mask = [x["attention_mask"] for x in te_enc]
        ens_probs = np.mean([_predict_model(m, te_ids, te_mask, pad_id, device) for m in fold_models], axis=0)

        te_df = test_df[["peptide_id", "sequence", "cluster_id"]].copy()
        for j, t in enumerate(TASTES):
            te_df[f"true_{t}"] = y_test[:, j].astype(int)
            te_df[f"prob_{t}"] = ens_probs[:, j]
        te_df.to_csv(out_dir / "test_predictions.csv", index=False)

        with open(out_dir / "final_test_benchmark_metrics.json", "w") as f:
            json.dump({
                "model_name": "fart_finetuned",
                "backbone": MODEL_ID,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(time.time() - t_start, 1),
                "decision_threshold": 0.50,
                "test_metrics_05": _compute_metrics(ens_probs, y_test, fixed_05),
            }, f, indent=2)
