"""
src/features/token_extractors.py
Pretrained foundation model feature extraction:
  1. ESM-2 35M (`facebook/esm2_t12_35M_UR50D`): Unpooled & pooled residue states (dim=480, max_len=18)
  2. ChemBERTa-77M-MTR (`DeepChem/ChemBERTa-77M-MTR`): Unpooled & pooled canonical SMILES (dim=384, max_len=256)
"""

import logging
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def get_model_metadata(model: AutoModel) -> Dict[str, str]:
    """Extract pretrained model architecture metadata."""
    return {
        "model_type": str(getattr(model.config, "model_type", "unknown")),
        "hidden_size": str(getattr(model.config, "hidden_size", "unknown")),
    }


def extract_esm2_unpooled_tokens(
    sequences: List[str],
    model_name: str = "facebook/esm2_t12_35M_UR50D",
    max_len: int = 18,
    batch_size: int = 64,
    device: str = "cpu",
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, str]]:
    """Extract unpooled & masked-mean pooled residue representations from ESM-2."""
    logging.info(f"Loading ESM-2 ({model_name}) on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    meta = get_model_metadata(model)

    tokens_list, mask_list, pooled_list = [], [], []
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch_seqs = sequences[i : i + batch_size]
            raw_lens = [len(tokenizer.encode(s, truncation=False)) for s in batch_seqs]
            max_batch_len = max(raw_lens) if raw_lens else 0
            assert max_batch_len <= max_len, f"ESM-2 token length ({max_batch_len}) exceeds max_len ({max_len})"

            encoded = tokenizer(
                batch_seqs, padding="max_length", max_length=max_len, truncation=False, return_tensors="pt"
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            hidden = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            hidden = hidden.masked_fill((attention_mask == 0).unsqueeze(-1), 0.0)
            mask_exp = attention_mask.unsqueeze(-1).float()
            pooled = ((hidden * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-8)).cpu().numpy().astype(np.float32)

            tokens_list.append(hidden.cpu().numpy().astype(dtype))
            mask_list.append(attention_mask.cpu().numpy().astype(np.int8))
            pooled_list.append(pooled)

    del model, tokenizer
    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.empty_cache()
    return np.vstack(tokens_list), np.vstack(mask_list), np.vstack(pooled_list), meta


def extract_chemberta_unpooled_tokens(
    smiles_list: List[str],
    model_name: str = "DeepChem/ChemBERTa-77M-MTR",
    max_len: int = 256,
    batch_size: int = 64,
    device: str = "cpu",
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, str]]:
    """Extract unpooled & masked-mean pooled canonical SMILES representations from ChemBERTa."""
    logging.info(f"Loading ChemBERTa ({model_name}) on {device} (max_len={max_len})...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    meta = get_model_metadata(model)

    tokens_list, mask_list, pooled_list = [], [], []
    with torch.no_grad():
        for i in range(0, len(smiles_list), batch_size):
            batch_smi = smiles_list[i : i + batch_size]
            raw_lens = [len(tokenizer.encode(s, truncation=False)) for s in batch_smi]
            max_batch_len = max(raw_lens) if raw_lens else 0
            assert max_batch_len <= max_len, f"ChemBERTa token length ({max_batch_len}) exceeds max_len ({max_len})"

            encoded = tokenizer(
                batch_smi, padding="max_length", max_length=max_len, truncation=False, return_tensors="pt"
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            hidden = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            hidden = hidden.masked_fill((attention_mask == 0).unsqueeze(-1), 0.0)
            mask_exp = attention_mask.unsqueeze(-1).float()
            pooled = ((hidden * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-8)).cpu().numpy().astype(np.float32)

            tokens_list.append(hidden.cpu().numpy().astype(dtype))
            mask_list.append(attention_mask.cpu().numpy().astype(np.int8))
            pooled_list.append(pooled)

    del model, tokenizer
    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.empty_cache()
    return np.vstack(tokens_list), np.vstack(mask_list), np.vstack(pooled_list), meta




