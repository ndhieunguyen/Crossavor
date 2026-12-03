"""
src/training/experiments.py
Crossavor Fusion-Variant Registry (4 Multimodal Variants) and Optuna Grid

Defines the four peptide-molecule fusion variants (`concat`, `gated`, `bilinear`,
and `cross_attn`) sharing the ESM-2, ChemBERTa-2, and physicochemical branches,
`LengthGate`, per-taste gated physicochemical skip, and logit-adjusted multilabel
objective.
"""

from typing import Any, Dict

import optuna


EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "crossavor_concat": {
        "category": "0_Fusion_Main",
        "description": (
            "Crossavor (Concat Fusion): ESM-2 + ChemBERTa-2 + PLR(Rich104) + LengthGate, "
            "direct [proj_p, proj_m] concatenation -> Shared Trunk -> 5 orthogonal TasteHeads."
        ),
        "overrides": {
            "use_pep": True,
            "use_mol": True,
            "use_bio": True,
            "fusion_mode": "concat",
            "use_plr": True,
            "use_length_gate": True,
            "use_ple": False,
        },
    },
    "crossavor_gated": {
        "category": "0_Fusion_Main",
        "description": (
            "Crossavor (Gated/FiLM Fusion): ESM-2 + ChemBERTa-2 + PLR(Rich104) + LengthGate, "
            "bidirectional gated FiLM cross-modal modulation -> Shared Trunk -> 5 orthogonal TasteHeads."
        ),
        "overrides": {
            "use_pep": True,
            "use_mol": True,
            "use_bio": True,
            "fusion_mode": "gated",
            "use_plr": True,
            "use_length_gate": True,
            "use_ple": False,
        },
    },
    "crossavor_bilinear": {
        "category": "0_Fusion_Main",
        "description": (
            "Crossavor (Bilinear Fusion): ESM-2 + ChemBERTa-2 + PLR(Rich104) + LengthGate, "
            "low-rank normalized Hadamard interaction [p, m, u_p*u_m] -> Shared Trunk -> 5 orthogonal TasteHeads."
        ),
        "overrides": {
            "use_pep": True,
            "use_mol": True,
            "use_bio": True,
            "fusion_mode": "bilinear",
            "use_plr": True,
            "use_length_gate": True,
            "use_ple": False,
        },
    },
    "crossavor_cross_attn": {
        "category": "0_Fusion_Main",
        "description": (
            "Crossavor (Token Cross-Attention Fusion): ESM-2 unpooled residue tokens <-> "
            "ChemBERTa-2 unpooled SMILES tokens bidirectional cross-attention + PLR(Rich104) + LengthGate "
            "-> Shared Trunk -> 5 orthogonal TasteHeads."
        ),
        "overrides": {
            "use_pep": True,
            "use_mol": True,
            "use_bio": True,
            "fusion_mode": "cross_attn",
            "use_plr": True,
            "use_length_gate": True,
            "use_ple": False,
        },
    },
}


def sample_crossavor_hparams(trial: optuna.Trial, overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Unified Optuna hyperparameter search grid for Crossavor."""
    hp: Dict[str, Any] = dict(overrides)

    hp.setdefault("use_pep", True)
    hp.setdefault("use_mol", True)
    hp.setdefault("use_bio", True)
    hp.setdefault("fusion_mode", "concat")
    hp.setdefault("input_norm", "layernorm")
    hp.setdefault("use_plr", True)
    hp.setdefault("use_length_gate", True)
    hp.setdefault("use_ple", False)

    fusion_mode = str(hp["fusion_mode"])

    if hp["use_pep"] or hp["use_mol"]:
        if "proj_dim" not in hp:
            hp["proj_dim"] = trial.suggest_categorical("proj_dim", [128, 192, 256])
    else:
        hp.setdefault("proj_dim", 128)

    if fusion_mode == "cross_attn" and hp["use_pep"] and hp["use_mol"]:
        if "attn_heads" not in hp:
            hp["attn_heads"] = trial.suggest_categorical("attn_heads", [4, 8])
    else:
        hp.setdefault("attn_heads", 4)

    if hp["use_bio"]:
        if "bio_embed_dim" not in hp:
            hp["bio_embed_dim"] = trial.suggest_categorical("bio_embed_dim", [64, 96])
        if hp["use_plr"]:
            if "plr_n_freq" not in hp:
                hp["plr_n_freq"] = trial.suggest_categorical("plr_n_freq", [4, 8])
            if "plr_sigma" not in hp:
                hp["plr_sigma"] = trial.suggest_float("plr_sigma", 0.15, 0.35)
        if "use_plr_skip" not in hp:
            hp["use_plr_skip"] = trial.suggest_categorical("use_plr_skip", [True, False])
    else:
        hp.setdefault("bio_embed_dim", 64)
        hp.setdefault("plr_n_freq", 8)
        hp.setdefault("plr_sigma", 0.25)
        hp.setdefault("use_plr_skip", False)

    if "trunk_dim" not in hp:
        hp["trunk_dim"] = trial.suggest_categorical("trunk_dim", [256, 384, 512])

    if "head_hidden_dim" not in hp:
        hp["head_hidden_dim"] = trial.suggest_categorical("head_hidden_dim", [96, 128, 192, 256])

    if hp["use_pep"] or hp["use_mol"]:
        if "dropout" not in hp:
            hp["dropout"] = trial.suggest_float("dropout", 0.12, 0.42)
    else:
        hp.setdefault("dropout", 0.20)

    if hp["use_bio"]:
        if "bio_dropout" not in hp:
            hp["bio_dropout"] = trial.suggest_float("bio_dropout", 0.15, 0.45)
    else:
        hp.setdefault("bio_dropout", hp["dropout"])

    if "trunk_dropout" not in hp:
        hp["trunk_dropout"] = trial.suggest_float("trunk_dropout", 0.12, 0.45)

    if "head_dropout" not in hp:
        hp["head_dropout"] = trial.suggest_float("head_dropout", 0.10, 0.42)

    if hp["use_mol"]:
        if "tyche_mode" not in hp or hp["tyche_mode"] == "auto":
            if fusion_mode == "cross_attn":
                hp["tyche_mode"] = trial.suggest_categorical("tyche_mode", ["canonical", "mean"])
            else:
                hp["tyche_mode"] = trial.suggest_categorical("tyche_mode", ["canonical", "mean", "attention"])
        elif fusion_mode == "cross_attn" and hp["tyche_mode"] == "attention":
            hp["tyche_mode"] = "mean"
    else:
        hp["tyche_mode"] = "canonical"

    if hp["use_pep"] and hp["use_mol"]:
        if "lora_mode" not in hp or hp["lora_mode"] == "auto":
            hp["lora_mode"] = trial.suggest_categorical("lora_mode", ["none", "mol_only", "pep_and_mol"])
    elif hp["use_mol"]:
        if "lora_mode" not in hp or hp["lora_mode"] == "auto":
            hp["lora_mode"] = trial.suggest_categorical("lora_mode", ["none", "mol_only"])
    else:
        hp.setdefault("lora_mode", "none")

    if hp["lora_mode"] != "none":
        if "lora_rank" not in hp:
            hp["lora_rank"] = trial.suggest_categorical("lora_rank", [4, 8])
        if "lora_lr_mult" not in hp:
            hp["lora_lr_mult"] = trial.suggest_float("lora_lr_mult", 0.20, 2.00, log=True)
    else:
        hp["lora_rank"] = 0
        hp["lora_lr_mult"] = 1.0

    if "ortho_lambda" not in hp:
        hp["ortho_lambda"] = trial.suggest_float("ortho_lambda", 0.004, 0.20, log=True)

    if "lr" not in hp:
        hp["lr"] = trial.suggest_float("lr", 1.5e-5, 1.2e-4, log=True)
    if "weight_decay" not in hp:
        hp["weight_decay"] = trial.suggest_float("weight_decay", 5e-6, 3e-2, log=True)
    hp.setdefault("batch_size", 16)
    hp.setdefault("warmup_frac", 0.10)
    if "epochs" not in hp:
        hp["epochs"] = trial.suggest_int("epochs", 20, 68)
    if "swa_frac" not in hp:
        hp["swa_frac"] = trial.suggest_categorical("swa_frac", [0.0, 0.25, 0.40])

    hp.setdefault("loss_type", "la_bce")
    if "la_tau" not in hp:
        hp["la_tau"] = trial.suggest_float("la_tau", 0.55, 1.15)
    if "la_tau_sweet" not in hp:
        hp["la_tau_sweet"] = trial.suggest_float("la_tau_sweet", 0.50, 1.15)
    if "la_tau_salty" not in hp:
        hp["la_tau_salty"] = trial.suggest_float("la_tau_salty", 0.10, 0.75)
    hp["pw_power"] = 0.0
    hp["gamma_neg"] = 0.0
    hp["clip_margin"] = 0.0
    hp["soft_mcc_lambda"] = 0.0

    if "rank_lambda" not in hp:
        hp["rank_lambda"] = trial.suggest_float("rank_lambda", 0.0, 0.35)
    hp.setdefault("rank_beta", 1.5)

    if "neg_smooth" not in hp:
        hp["neg_smooth"] = trial.suggest_float("neg_smooth", 0.0, 0.04)

    if "w_sweet" not in hp:
        hp["w_sweet"] = trial.suggest_float("w_sweet", 0.55, 1.45)
    if "w_sour" not in hp:
        hp["w_sour"] = trial.suggest_float("w_sour", 0.55, 1.45)
    if "w_salty" not in hp:
        hp["w_salty"] = trial.suggest_float("w_salty", 0.55, 1.45)

    return hp
