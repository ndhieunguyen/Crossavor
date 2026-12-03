#!/usr/bin/env python3
"""
script/03b_extract_lora_prefixes.py
Frozen-Prefix Hidden-State Extractor for Top-2-Layer LoRA Adaptation

Caches the deterministic hidden states entering the top two layers of:
  1. ESM-2 35M (`facebook/esm2_t12_35M_UR50D`):
       input to layer 10 (`hidden_states[10]`, shape (N, 18, 480), float32)
  2. ChemBERTa-77M-MTR (`DeepChem/ChemBERTa-77M-MTR`, canonical SMILES):
       input to layer 1 (`hidden_states[1]`, shape (N, 256, 384), float16)
  3. ChemBERTa-77M-MTR (`DeepChem/ChemBERTa-77M-MTR`, 9 Tyche SMILES views):
       input to layer 1 (`hidden_states[1]`, shape (N, 9, 320, 384), float16)

Because prefix layers 0..(L-3) remain frozen in eval mode, caching their outputs
and running LoRA on the top two transformer layers is mathematically equivalent
to full-backbone top-two-layer LoRA.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.integrity import verify_dataset_integrity


def _load_hf_pair(model_name: str, device: torch.device):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device).eval()
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device).eval()
    return tokenizer, model


def _load_hf_model(model_name: str, device: torch.device):
    try:
        return AutoModel.from_pretrained(model_name, local_files_only=True).to(device).eval()
    except Exception:
        return AutoModel.from_pretrained(model_name).to(device).eval()


def _extract_prefix_states(
    texts: List[str],
    model_name: str,
    prefix_layer_idx: int,
    max_len: int,
    batch_size: int,
    device: torch.device,
    out_dtype: np.dtype,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run frozen prefix layers up to `prefix_layer_idx` with dynamic batch padding."""
    tokenizer, model = _load_hf_pair(model_name, device)
    hidden_size = int(model.config.hidden_size)
    n = len(texts)

    out_prefix = np.zeros((n, max_len, hidden_size), dtype=out_dtype)
    out_mask = np.zeros((n, max_len), dtype=np.int8)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=False, return_tensors="pt")
            seq_len = int(enc["input_ids"].size(1))
            assert seq_len <= max_len, f"{model_name} token len {seq_len} > max_len {max_len}"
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

    del model, tokenizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_prefix, out_mask


def _verify_equivalence(features_dir: Path, device: torch.device) -> None:
    """Confirm cached prefixes passed through top-2 pretrained layers match unpooled tokens."""
    esm_tok = np.load(features_dir / "esm2_t12_35m_unpooled_tokens.npz")
    esm_pre = np.load(features_dir / "esm2_t12_35m_lora_prefix_l10.npz")
    esm = _load_hf_model("facebook/esm2_t12_35M_UR50D", device)
    with torch.no_grad():
        h = torch.tensor(esm_pre["train_prefix"][:8], dtype=torch.float32, device=device)
        m = torch.tensor(esm_pre["train_mask"][:8], dtype=torch.long, device=device)
        ext = esm.get_extended_attention_mask(m, m.shape)
        h = esm.encoder.layer[10](h, attention_mask=ext)[0]
        h = esm.encoder.layer[11](h, attention_mask=ext)[0]
        h = esm.encoder.emb_layer_norm_after(h)
        h = h.masked_fill((m == 0).unsqueeze(-1), 0.0).cpu().numpy()
    diff_e = float(np.max(np.abs(h - esm_tok["train_tokens"][:8])))
    assert diff_e < 1e-4, f"ESM-2 top-2 equivalence failed: max_diff={diff_e}"
    del esm

    ch_tok = np.load(features_dir / "chemberta_mtr_unpooled_tokens.npz")
    ch_pre = np.load(features_dir / "chemberta_mtr_lora_prefix_l1.npz")
    chem = _load_hf_model("DeepChem/ChemBERTa-77M-MTR", device)
    with torch.no_grad():
        hc = torch.tensor(ch_pre["train_prefix"][:8], dtype=torch.float32, device=device)
        mc = torch.tensor(ch_pre["train_mask"][:8], dtype=torch.long, device=device)
        ext_c = (1.0 - mc[:, None, None, :].float()) * torch.finfo(torch.float32).min
        hc = chem.encoder.layer[1](hc, attention_mask=ext_c)[0]
        hc = chem.encoder.layer[2](hc, attention_mask=ext_c)[0]
        hc = hc.masked_fill((mc == 0).unsqueeze(-1), 0.0).cpu().numpy()
    diff_c = float(np.max(np.abs(hc - ch_tok["train_tokens"][:8])))
    assert diff_c < 5e-3, f"ChemBERTa top-2 equivalence failed: max_diff={diff_c}"
    del chem

    print(
        f"  [VERIFIED] Exact top-2 layer equivalence: ESM-2 max_diff={diff_e:.2e} (<1e-4), "
        f"ChemBERTa fp16 max_diff={diff_c:.2e} (<5e-3)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract cached frozen prefixes for top-2-layer LoRA.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    req_dev = str(args.device)
    if req_dev == "auto" or (req_dev.startswith("cuda") and not torch.cuda.is_available()):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(req_dev)
    print(f"Extracting top-2-layer LoRA prefixes on device={device}...", flush=True)

    verify_dataset_integrity(PROJECT_ROOT, require_test=True)
    train_df = pd.read_csv(PROJECT_ROOT / "datasets/train.csv")
    test_df = pd.read_csv(PROJECT_ROOT / "datasets/test.csv")
    tr_ids = train_df["peptide_id"].values.astype(str)
    te_ids = test_df["peptide_id"].values.astype(str)
    feat_dir = PROJECT_ROOT / "features"

    esm_out = feat_dir / "esm2_t12_35m_lora_prefix_l10.npz"
    if args.force or not esm_out.exists():
        t0 = time.time()
        tr_p, tr_m = _extract_prefix_states(
            train_df["sequence"].astype(str).tolist(),
            "facebook/esm2_t12_35M_UR50D", 10, 18, args.batch_size, device, np.float32,
        )
        te_p, te_m = _extract_prefix_states(
            test_df["sequence"].astype(str).tolist(),
            "facebook/esm2_t12_35M_UR50D", 10, 18, args.batch_size, device, np.float32,
        )
        np.savez(
            esm_out,
            train_ids=tr_ids, test_ids=te_ids,
            train_prefix=tr_p, train_mask=tr_m, test_prefix=te_p, test_mask=te_m,
        )
        print(f"  [SAVED] {esm_out.name} ({esm_out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)

    chem_out = feat_dir / "chemberta_mtr_lora_prefix_l1.npz"
    if args.force or not chem_out.exists():
        t0 = time.time()
        tr_p, tr_m = _extract_prefix_states(
            train_df["canonical_smiles"].astype(str).tolist(),
            "DeepChem/ChemBERTa-77M-MTR", 1, 256, args.batch_size, device, np.float16,
        )
        te_p, te_m = _extract_prefix_states(
            test_df["canonical_smiles"].astype(str).tolist(),
            "DeepChem/ChemBERTa-77M-MTR", 1, 256, args.batch_size, device, np.float16,
        )
        np.savez(
            chem_out,
            train_ids=tr_ids, test_ids=te_ids,
            train_prefix=tr_p, train_mask=tr_m, test_prefix=te_p, test_mask=te_m,
        )
        print(f"  [SAVED] {chem_out.name} ({chem_out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)

    tyche_out = feat_dir / "chemberta_tyche_k9_lora_prefix_l1.npz"
    if args.force or not tyche_out.exists():
        t0 = time.time()
        mapping = json.loads((feat_dir / "tyche_k9_smiles_mapping.json").read_text(encoding="utf-8"))
        variants = mapping["variants"]
        tr_smis = [variants[pid][k] for pid in tr_ids for k in range(1, 10)]
        te_smis = [variants[pid][k] for pid in te_ids for k in range(1, 10)]
        tr_flat, tr_m_flat = _extract_prefix_states(
            tr_smis, "DeepChem/ChemBERTa-77M-MTR", 1, 320, args.batch_size, device, np.float16,
        )
        te_flat, te_m_flat = _extract_prefix_states(
            te_smis, "DeepChem/ChemBERTa-77M-MTR", 1, 320, args.batch_size, device, np.float16,
        )
        tr_ty = tr_flat.reshape(len(tr_ids), 9, 320, 384)
        tr_ty_m = tr_m_flat.reshape(len(tr_ids), 9, 320)
        te_ty = te_flat.reshape(len(te_ids), 9, 320, 384)
        te_ty_m = te_m_flat.reshape(len(te_ids), 9, 320)
        np.savez(
            tyche_out,
            train_ids=tr_ids, test_ids=te_ids,
            train_prefix=tr_ty, train_mask=tr_ty_m, test_prefix=te_ty, test_mask=te_ty_m,
        )
        print(f"  [SAVED] {tyche_out.name} ({tyche_out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)

    _verify_equivalence(feat_dir, device)
    print("[DONE] All LoRA prefix caches extracted and numerically verified!", flush=True)


if __name__ == "__main__":
    main()
