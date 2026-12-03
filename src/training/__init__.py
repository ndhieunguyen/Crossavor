"""Crossavor training utilities: experiment registry, HP grid, metrics, and CV engine."""

from src.training.engine import (
    build_optimizer,
    build_warmup_cosine_scheduler,
    evaluate_5fold_cv,
    load_crossavor_features,
    prepare_fold_tensors,
    resolve_experiment_dir,
    run_experiment,
    seed_everything,
    train_one_fold,
)
from src.training.experiments import EXPERIMENTS, sample_crossavor_hparams
from src.training.metrics import compute_5fold_metrics

__all__ = [
    "EXPERIMENTS",
    "sample_crossavor_hparams",
    "compute_5fold_metrics",
    "seed_everything",
    "load_crossavor_features",
    "prepare_fold_tensors",
    "build_optimizer",
    "build_warmup_cosine_scheduler",
    "train_one_fold",
    "evaluate_5fold_cv",
    "resolve_experiment_dir",
    "run_experiment",
]
