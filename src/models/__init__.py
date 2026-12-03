"""Crossavor model family, fusion variants, top-2 LoRA adapters, and FART baseline helper."""

from src.models.crossavor import (
    BIO16_COLS,
    ELECTRO_SLICE,
    FUSION_MODES,
    HYDRO_SLICE,
    TASTES,
    BidirectionalGatedFusion,
    CalibratedMultiTasteLoss,
    CrossavorModel,
    LowRankBilinearFusion,
    MaskedAttentionPool,
    ModalityProjector,
    SharedOrthogonalHeads,
    TasteHead,
    TokenCrossAttentionFusion,
    TycheMolecularPooler,
    linear_cka_similarity,
    scale_invariant_frob_overlap,
)
from src.models.lora_blocks import LoRALinear, PretrainedTop2LoRA

__all__ = [
    "TASTES",
    "FUSION_MODES",
    "BIO16_COLS",
    "HYDRO_SLICE",
    "ELECTRO_SLICE",
    "ModalityProjector",
    "TycheMolecularPooler",
    "BidirectionalGatedFusion",
    "LowRankBilinearFusion",
    "MaskedAttentionPool",
    "TokenCrossAttentionFusion",
    "scale_invariant_frob_overlap",
    "linear_cka_similarity",
    "TasteHead",
    "SharedOrthogonalHeads",
    "CrossavorModel",
    "CalibratedMultiTasteLoss",
    "LoRALinear",
    "PretrainedTop2LoRA",
]
