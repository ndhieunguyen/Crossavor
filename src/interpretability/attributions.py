"""
src/interpretability/attributions.py
Multi-Stream Gradient Attributions, Domain Nulls & Sanity Audits for Crossavor
Modules:
  1. `verify_pre_attribution_assertions`:
       Verifies live vs. cached ESM-2/ChemBERTa/Split-PLR 130-d & LoRA-prefix parity,
       100% order-based heavy-atom alignment on canonical SMILES, eval-mode
       determinism, end-to-end logit parity, and differentiable `inputs_embeds` exactness.
  2. `run_bio16_attribution_and_permutation`:
       Composite Gauss-Legendre Integrated Gradients on Split-PLR 130-d features
       (from fold-specific on-manifold baseline with exact completeness audit),
       within-length-bin grouped block & single-feature permutation importance,
       Split-PLR/Schindler attribution shares, and companion 5-fold LR comparison.
  3. `run_chemberta_attributions`:
       Canonical-SMILES Expected Gradients + `<pad>` IG mapped onto exact RDKit
       heavy atoms, peptide residues `0..L-1`, and 9-class biochemical functional
       groups vs. exact element-matched heavy-atom null (BH-FDR adjusted).
  4. `run_esm2_attributions`:
       Post-`EsmEmbeddings` Expected Gradients + masked-residue IG per residue.
  5. `run_cross_stream_random_direction_null`:
       Cross-stream ESM-2 vs. ChemBERTa residue-saliency agreement on L >= 4
       peptides evaluated against a method-matched random-direction null on the
       exact same peptides and lengths.
  6. `run_adebayo_sanity_checks`:
       Head-only and full-network weight randomization sanity checks verifying
       attribution sensitivity to learned Crossavor weights.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import average_precision_score

from src.interpretability.core import (
    FUNCTIONAL_GROUPS,
    ComparatorSuite,
    LiveMultimodalEncoder,
    align_smiles_tokens_to_atoms,
    benjamini_hochberg,
    cluster_bootstrap_mean,
    extract_rich104_for_seqs,
    forward_ckpt_tensor,
    get_conv_cols_and_groups,
    map_peptide_atoms_to_residues_and_groups,
    map_view_tokens_to_residues,
    scale_bio16_for_ckpt,
    score_crossavor_bundle,
)
from src.models.crossavor import CrossavorModel, PeriodicNumericalEncoder, TASTES
from src.models.lora_blocks import LoRALinear, PretrainedTop2LoRA


def _select_ckpts_for_sample(
    loaded_ckpts: Sequence[Dict[str, Any]],
    folds: Optional[np.ndarray],
    idx: int,
    fold_matched: bool,
) -> List[Dict[str, Any]]:
    if not fold_matched or folds is None:
        return list(loaded_ckpts)
    f_id = int(folds[idx])
    matched = [c for c in loaded_ckpts if c["fold"] == f_id]
    return matched if matched else list(loaded_ckpts)


def _composite_gl_nodes(n_sub: int = 4, n_gl: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre quadrature nodes and weights over [0, 1]."""
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    xs, ws = [], []
    edges = np.linspace(0.0, 1.0, n_sub + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        half = 0.5 * (hi - lo)
        mid = 0.5 * (hi + lo)
        xs.append(mid + half * nodes)
        ws.append(half * weights)
    return np.concatenate(xs).astype(np.float32), np.concatenate(ws).astype(np.float32)


def _encode_esm_from_post_embeddings_full(
    esm_mod: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable ESM-2 pass from post-embeddings returning (pooled, tokens, prefix_l10)."""
    ext_mask = esm_mod.get_extended_attention_mask(attention_mask, attention_mask.shape)
    enc_out = esm_mod.encoder(
        hidden_states=hidden_states,
        attention_mask=ext_mask,
        output_hidden_states=True,
        return_dict=True,
    )
    mask_zero = (attention_mask == 0).unsqueeze(-1)
    hidden = enc_out.last_hidden_state.masked_fill(mask_zero, 0.0)
    prefix_l10 = enc_out.hidden_states[10].masked_fill(mask_zero, 0.0)
    mask_f = attention_mask.unsqueeze(-1).float()
    pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-8)
    return pooled, hidden, prefix_l10


def _encode_esm_from_post_embeddings(
    esm_mod: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    pooled, _, _ = _encode_esm_from_post_embeddings_full(esm_mod, hidden_states, attention_mask)
    return pooled


def _encode_chem_from_embeds_full(
    chem_mod: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable ChemBERTa pass from inputs_embeds returning (pooled, tokens, prefix_l1)."""
    out = chem_mod(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        output_hidden_states=True,
        return_dict=True,
    )
    mask_zero = (attention_mask == 0).unsqueeze(-1)
    hidden = out.last_hidden_state.masked_fill(mask_zero, 0.0)
    prefix_l1 = out.hidden_states[1].masked_fill(mask_zero, 0.0)
    mask_f = attention_mask.unsqueeze(-1).float()
    pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-8)
    return pooled, hidden, prefix_l1


def _encode_chem_from_embeds(
    chem_mod: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    pooled, _, _ = _encode_chem_from_embeds_full(chem_mod, inputs_embeds, attention_mask)
    return pooled


def _extract_batch_ctx(
    split_data: Dict[str, Any],
    indices: np.ndarray,
    device: torch.device,
) -> Dict[str, Optional[torch.Tensor]]:
    """Slice all auxiliary Crossavor tensors (tokens, LoRA prefixes, Tyche, LenGate) onto `device`."""
    def _opt(key: str, dtype: torch.dtype) -> Optional[torch.Tensor]:
        arr = split_data.get(key)
        return torch.tensor(arr[indices], dtype=dtype, device=device) if arr is not None else None

    return {
        "pep_t": torch.tensor(split_data["pep"][indices], dtype=torch.float32, device=device),
        "mol_t": torch.tensor(split_data["mol"][indices], dtype=torch.float32, device=device),
        "bio_raw_t": torch.tensor(split_data["bio16"][indices], dtype=torch.float32, device=device),
        "len_t": _opt("len_feat", torch.float32),
        "pep_tok_t": _opt("pep_tokens", torch.float32),
        "pep_msk_t": _opt("pep_mask", torch.int8),
        "mol_tok_t": _opt("mol_tokens", torch.float16),
        "mol_msk_t": _opt("mol_mask", torch.int8),
        "pep_pre_t": _opt("pep_prefix", torch.float32),
        "pep_pmsk_t": _opt("pep_prefix_mask", torch.int8),
        "mol_pre_t": _opt("mol_prefix", torch.float16),
        "mol_pmsk_t": _opt("mol_prefix_mask", torch.int8),
        "mol_tyche_t": _opt("mol_tyche", torch.float32),
    }


def verify_pre_attribution_assertions(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    encoder: LiveMultimodalEncoder,
    device: torch.device,
    n_reencode_check: int = 20,
) -> Dict[str, Any]:
    """
    Verify five numerical invariants before running gradient attributions:
      1. Live ESM-2 re-encode matches cached pooled embeddings (min cosine >= 0.9995)
      2. Live ChemBERTa re-encode matches cached pooled embeddings (min cosine >= 0.9995)
      3. 100% RDKit order-based heavy-atom token alignment across all split views
      4. ESM-2 post-EsmEmbeddings forward matches standard forward (< 1e-4)
      5. ChemBERTa inputs_embeds forward matches standard forward (< 1e-4)
    """
    seqs = split_data["sequences"]
    smiles_list = split_data["canonical_smiles"]
    pids = split_data["peptide_ids"]
    n_sub = min(n_reencode_check, len(seqs))

    live_esm, _, live_esm_msk, live_esm_pre = encoder.encode_esm_full_batch(seqs[:n_sub], batch_size=32)
    cached_esm = split_data["pep"][:n_sub]
    esm_cos = float(np.min(
        np.sum(live_esm * cached_esm, axis=1)
        / (np.linalg.norm(live_esm, axis=1) * np.linalg.norm(cached_esm, axis=1) + 1e-12)
    ))

    live_mol, _, live_mol_msk, live_mol_pre = encoder.encode_chemberta_full_batch(smiles_list[:n_sub], batch_size=32)
    cached_mol = split_data["mol"][:n_sub]
    mol_cos = float(np.min(
        np.sum(live_mol * cached_mol, axis=1)
        / (np.linalg.norm(live_mol, axis=1) * np.linalg.norm(cached_mol, axis=1) + 1e-12)
    ))

    live_conv, live_len, _ = extract_rich104_for_seqs(seqs[:n_sub], smiles_list[:n_sub], include_schindler=True)
    cached_conv = split_data["bio16"][:n_sub]
    expected_bio_dim = int(loaded_ckpts[0]["bio_dim"])
    dim_match = (live_conv.shape[1] == cached_conv.shape[1] == expected_bio_dim)
    d_chk = min(live_conv.shape[1], cached_conv.shape[1])
    rich104_diff = float(np.max(np.abs(live_conv[:, :d_chk] - cached_conv[:, :d_chk])))
    len_feat_diff = float(np.max(np.abs(live_len - split_data["len_feat"][:n_sub])))

    esm_pre_diff = 0.0
    if split_data.get("pep_prefix") is not None:
        cp = split_data["pep_prefix"][:n_sub]
        L_e = min(live_esm_pre.shape[1], cp.shape[1])
        esm_pre_diff = float(np.max(np.abs(live_esm_pre[:, :L_e, :] - cp[:, :L_e, :])))

    mol_pre_diff = 0.0
    if split_data.get("mol_prefix") is not None:
        cm = split_data["mol_prefix"][:n_sub].astype(np.float32)
        L_m = min(live_mol_pre.shape[1], cm.shape[1])
        mol_pre_diff = float(np.max(np.abs(live_mol_pre[:, :L_m, :].astype(np.float32) - cm[:, :L_m, :])))

    ck0 = loaded_ckpts[0]
    with torch.no_grad():
        cached_ctx = _extract_batch_ctx(split_data, np.arange(n_sub), device)
        cached_ctx["mol_tyche_t"] = None
        logits_cached = forward_ckpt_tensor(ck0, **cached_ctx)
        live_ctx = dict(cached_ctx)
        live_ctx["pep_t"] = torch.tensor(live_esm, dtype=torch.float32, device=device)
        live_ctx["mol_t"] = torch.tensor(live_mol, dtype=torch.float32, device=device)
        live_ctx["bio_raw_t"] = torch.tensor(live_conv[:, :expected_bio_dim], dtype=torch.float32, device=device)
        live_ctx["len_t"] = torch.tensor(live_len, dtype=torch.float32, device=device)
        live_ctx["pep_pre_t"] = torch.tensor(live_esm_pre, dtype=torch.float32, device=device)
        live_ctx["pep_pmsk_t"] = torch.tensor(live_esm_msk, dtype=torch.int8, device=device)
        live_ctx["mol_pre_t"] = torch.tensor(live_mol_pre, dtype=torch.float16, device=device)
        live_ctx["mol_pmsk_t"] = torch.tensor(live_mol_msk, dtype=torch.int8, device=device)
        logits_live = forward_ckpt_tensor(ck0, **live_ctx)
        e2e_logit_diff = float((logits_live - logits_cached).abs().max().item())

    cb_tok, cb_mod = encoder.ensure_chemberta()
    esm_tok, esm_mod = encoder.ensure_esm()

    n_views = 0
    n_failed = 0
    for _pid, seq, can_smi in zip(pids, seqs, smiles_list):
        ref_map = map_peptide_atoms_to_residues_and_groups(seq, canonical_smiles=can_smi)
        n_views += 1
        try:
            _ = align_smiles_tokens_to_atoms(can_smi, cb_tok, ref_mol=ref_map["mol"])
        except Exception:
            n_failed += 1

    enc_e = esm_tok(seqs[:4], padding=True, truncation=False, return_tensors="pt")
    ids_e, msk_e = enc_e["input_ids"].to(device), enc_e["attention_mask"].to(device)
    with torch.no_grad():
        ref_out = esm_mod(input_ids=ids_e, attention_mask=msk_e, output_hidden_states=True, return_dict=True)
        ref_h = ref_out.last_hidden_state.masked_fill((msk_e == 0).unsqueeze(-1), 0.0)
        ref_p = (ref_h * msk_e.unsqueeze(-1).float()).sum(dim=1) / msk_e.unsqueeze(-1).float().sum(dim=1).clamp(min=1e-8)
        ref_pre_e = ref_out.hidden_states[10].masked_fill((msk_e == 0).unsqueeze(-1), 0.0)
        emb_e = esm_mod.embeddings(input_ids=ids_e, attention_mask=msk_e)
        alt_p, _, alt_pre_e = _encode_esm_from_post_embeddings_full(esm_mod, emb_e, msk_e)
        esm_diff = float(max((ref_p - alt_p).abs().max().item(), (ref_pre_e - alt_pre_e).abs().max().item()))

    enc_c = cb_tok(smiles_list[:4], padding=True, truncation=True, max_length=256, return_tensors="pt")
    ids_c, msk_c = enc_c["input_ids"].to(device), enc_c["attention_mask"].to(device)
    with torch.no_grad():
        ref_cout = cb_mod(input_ids=ids_c, attention_mask=msk_c, output_hidden_states=True, return_dict=True)
        ref_ch = ref_cout.last_hidden_state.masked_fill((msk_c == 0).unsqueeze(-1), 0.0)
        ref_cp = (ref_ch * msk_c.unsqueeze(-1).float()).sum(dim=1) / msk_c.unsqueeze(-1).float().sum(dim=1).clamp(min=1e-8)
        ref_pre_c = ref_cout.hidden_states[1].masked_fill((msk_c == 0).unsqueeze(-1), 0.0)
        emb_c = cb_mod.embeddings.word_embeddings(ids_c)
        alt_cp, _, alt_pre_c = _encode_chem_from_embeds_full(cb_mod, emb_c, msk_c)
        chem_diff = float(max((ref_cp - alt_cp).abs().max().item(), (ref_pre_c - alt_pre_c).abs().max().item()))

    all_eval = all(not ck["model"].training for ck in loaded_ckpts)
    trunk_dims = sorted({int(ck["config"].get("trunk_dim", 0)) for ck in loaded_ckpts})
    head_dims = sorted({int(ck["config"].get("head_hidden_dim", 0)) for ck in loaded_ckpts})

    lora_mode_eff = (
        "pep_and_mol"
        if (bool(loaded_ckpts[0].get("use_pep_lora")) and bool(loaded_ckpts[0].get("use_mol_lora")))
        else ("pep_only" if bool(loaded_ckpts[0].get("use_pep_lora")) else ("mol_only" if bool(loaded_ckpts[0].get("use_mol_lora")) else "none"))
    )
    report = {
        "split": split_data["split"],
        "esm_reencode_min_cosine": round(esm_cos, 6),
        "chem_reencode_min_cosine": round(mol_cos, 6),
        "conv130_dim_exact_match": bool(dim_match),
        "rich104_live_max_abs_diff": round(rich104_diff, 6),
        "len_feat_live_max_abs_diff": round(len_feat_diff, 6),
        "esm_lora_prefix_max_abs_diff": round(esm_pre_diff, 6),
        "chem_lora_prefix_max_abs_diff": round(mol_pre_diff, 6),
        "end_to_end_live_logit_max_abs_diff": round(e2e_logit_diff, 6),
        "n_views_checked": int(n_views),
        "n_views_failed_alignment": int(n_failed),
        "atom_alignment_pass_rate": round(1.0 - n_failed / max(n_views, 1), 6),
        "esm_post_embeddings_max_abs_diff": round(esm_diff, 8),
        "chem_inputs_embeds_max_abs_diff": round(chem_diff, 8),
        "all_checkpoints_eval_mode": all_eval,
        "trunk_dims_in_checkpoints": trunk_dims,
        "head_hidden_dims_in_checkpoints": head_dims,
        "bio_dim_in_checkpoints": expected_bio_dim,
        "lora_mode_in_checkpoints": lora_mode_eff,
        "all_passed": bool(
            esm_cos >= 0.9995
            and mol_cos >= 0.9995
            and dim_match
            and rich104_diff < 1e-3
            and len_feat_diff < 1e-5
            and esm_pre_diff < 1e-4
            and mol_pre_diff < 5e-3
            and e2e_logit_diff < 5e-3
            and n_failed == 0
            and esm_diff < 1e-4
            and chem_diff < 1e-4
            and all_eval
        ),
    }
    if not report["all_passed"]:
        raise AssertionError(f"Pre-attribution assertions failed: {report}")
    return report


def run_bio16_attribution_and_permutation(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    comparators: ComparatorSuite,
    device: torch.device,
    n_perm_repeats: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Bio16 attribution suite:
      - Exact composite 64-node Gauss-Legendre Integrated Gradients from standardized
        zero baseline (training-fold mean) with completeness audit.
      - Within-length-bin grouped block permutation (`BIO16_GROUPS`) and single-feature
        permutation controlling for length confounding.
      - Companion 5-fold Bio16 LR coefficient rank agreement.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    folds = split_data["folds"]
    y = split_data["y"]
    n_samples = len(y)
    lengths = np.array([len(s) for s in split_data["sequences"]], dtype=int)

    bio_dim = int(loaded_ckpts[0]["bio_dim"])
    conv_cols, conv_groups = get_conv_cols_and_groups(bio_dim)
    n_feat = len(conv_cols)
    cont_idx_ref = loaded_ckpts[0].get("cont_idx")
    bin_idx_ref = loaded_ckpts[0].get("bin_idx")
    fold_baselines = comparators.get_fold_conv_baselines(cont_idx=cont_idx_ref, bio_dim=n_feat)
    default_x0_np = np.mean(list(fold_baselines.values()), axis=0).astype(np.float32)

    alphas, weights = _composite_gl_nodes(n_sub=4, n_gl=16)
    ig_tensor = np.zeros((n_samples, len(TASTES), n_feat), dtype=np.float32)
    grad_tensor = np.zeros((n_samples, len(TASTES), n_feat), dtype=np.float32)
    x_delta_tensor = np.zeros((n_samples, n_feat), dtype=np.float32)
    comp_err = np.zeros((n_samples, len(TASTES)), dtype=np.float32)

    groups: List[Tuple[np.ndarray, List[Dict[str, Any]]]] = []
    if fold_matched and folds is not None:
        for f_id in sorted(np.unique(folds).tolist()):
            idx = np.where(folds == f_id)[0]
            ck_sub = [c for c in loaded_ckpts if c["fold"] == f_id]
            groups.append((idx, ck_sub))
    else:
        groups.append((np.arange(n_samples), list(loaded_ckpts)))

    batch_sz = 64
    for idx_arr, ck_sub in groups:
        for start in range(0, len(idx_arr), batch_sz):
            sub = idx_arr[start : start + batch_sz]
            b_n = len(sub)
            ctx = _extract_batch_ctx(split_data, sub, device)
            ctx["mol_tyche_t"] = None

            acc_ig = np.zeros((b_n, len(TASTES), n_feat), dtype=np.float64)
            acc_grad = np.zeros((b_n, len(TASTES), n_feat), dtype=np.float64)
            acc_xdelta = np.zeros((b_n, n_feat), dtype=np.float64)
            acc_diff = np.zeros((b_n, len(TASTES)), dtype=np.float64)

            for ck in ck_sub:
                x_s = scale_bio16_for_ckpt(ctx["bio_raw_t"], ck)  # type: ignore[arg-type]
                x0_np = fold_baselines.get(int(ck["fold"]), default_x0_np)
                x0 = torch.tensor(x0_np, dtype=torch.float32, device=device).unsqueeze(0).expand_as(x_s)
                with torch.no_grad():
                    f_x = forward_ckpt_tensor(ck, bio_scaled_t=x_s, **ctx)
                    f_0 = forward_ckpt_tensor(ck, bio_scaled_t=x0, **ctx)
                    acc_diff += (f_x - f_0).cpu().numpy()

                ck_grad = torch.zeros((b_n, len(TASTES), n_feat), dtype=torch.float32, device=device)
                for a_val, w_val in zip(alphas, weights):
                    xb = (x0 + float(a_val) * (x_s - x0)).detach().requires_grad_(True)
                    logits = forward_ckpt_tensor(ck, bio_scaled_t=xb, **ctx)
                    for t_idx in range(len(TASTES)):
                        g = torch.autograd.grad(
                            logits[:, t_idx].sum(), xb, retain_graph=(t_idx < len(TASTES) - 1), create_graph=False
                        )[0]
                        ck_grad[:, t_idx, :] += float(w_val) * g.detach()

                dx = x_s - x0
                acc_ig += (dx.unsqueeze(1) * ck_grad).cpu().numpy()
                acc_grad += ck_grad.cpu().numpy()
                acc_xdelta += dx.cpu().numpy()

            inv = 1.0 / float(len(ck_sub))
            ig_sub = (acc_ig * inv).astype(np.float32)
            diff_sub = (acc_diff * inv).astype(np.float32)
            ig_tensor[sub] = ig_sub
            grad_tensor[sub] = (acc_grad * inv).astype(np.float32)
            x_delta_tensor[sub] = (acc_xdelta * inv).astype(np.float32)
            comp_err[sub] = np.abs(ig_sub.sum(axis=-1) - diff_sub)

    base_probs = score_crossavor_bundle(
        loaded_ckpts, split_data, folds=folds, fold_matched=fold_matched,
        overrides={"mol_tyche": None},
    )["probs"]
    base_ap = np.array([
        float(average_precision_score(y[:, j], base_probs[:, j])) if len(np.unique(y[:, j])) > 1 else 0.0
        for j in range(len(TASTES))
    ])

    len_bins = np.where(lengths <= 3, 0, np.where(lengths <= 8, 1, 2))
    rng = np.random.default_rng(seed)
    bio_full = split_data["bio16"][:, :n_feat]

    def _perm_within_length(col_indices: Sequence[int]) -> np.ndarray:
        b_copy = bio_full.copy()
        for lb in (0, 1, 2):
            pos = np.where(len_bins == lb)[0]
            if len(pos) <= 1:
                continue
            perm = rng.permutation(pos)
            b_copy[np.ix_(pos, col_indices)] = bio_full[np.ix_(perm, col_indices)]
        return b_copy

    block_perm: Dict[str, Any] = {}
    block_ig_abs: Dict[str, Dict[str, float]] = {}
    for gname, cols in conv_groups.items():
        c_idxs = [conv_cols.index(c) for c in cols if c in conv_cols]
        if not c_idxs:
            continue
        block_ig_abs[gname] = {
            TASTES[j]: round(float(np.abs(ig_tensor[:, j, c_idxs]).sum(axis=-1).mean()), 5)
            for j in range(len(TASTES))
        }
        drops = np.zeros((n_perm_repeats, len(TASTES)), dtype=np.float64)
        for rep in range(n_perm_repeats):
            pr = score_crossavor_bundle(
                loaded_ckpts, split_data, folds=folds, fold_matched=fold_matched,
                overrides={"bio16": _perm_within_length(c_idxs), "mol_tyche": None},
            )["probs"]
            for j in range(len(TASTES)):
                if len(np.unique(y[:, j])) > 1:
                    drops[rep, j] = base_ap[j] - float(average_precision_score(y[:, j], pr[:, j]))
        block_perm[gname] = {
            "n_features": len(c_idxs),
            "macro_ap_drop": round(float(drops.mean()), 5),
            "macro_ap_drop_sd": round(float(drops.mean(axis=1).std(ddof=1)), 5),
            "per_taste": {
                TASTES[j]: {
                    "mean_ap_drop": round(float(drops[:, j].mean()), 5),
                    "sd_ap_drop": round(float(drops[:, j].std(ddof=1)), 5),
                }
                for j in range(len(TASTES))
            },
        }

    mean_abs_global = np.abs(ig_tensor).mean(axis=(0, 1))
    mean_abs = np.abs(ig_tensor).mean(axis=0)
    per_taste_top_idxs = [int(k) for j in range(len(TASTES)) for k in np.argsort(-mean_abs[j])[:5]]
    schindler_key_idxs = [conv_cols.index(c) for c in conv_groups.get("Schindler Charge-Pair Motifs", []) if c in conv_cols]
    top_single_idxs = sorted(
        set(list(range(min(16, n_feat))) + np.argsort(-mean_abs_global)[:24].tolist() + per_taste_top_idxs + schindler_key_idxs)
    )
    feat_perm = np.zeros((len(TASTES), n_feat), dtype=np.float64)
    n_f_rep = min(8, n_perm_repeats)
    for col_i in top_single_idxs:
        drops = np.zeros((n_f_rep, len(TASTES)), dtype=np.float64)
        for rep in range(n_f_rep):
            pr = score_crossavor_bundle(
                loaded_ckpts, split_data, folds=folds, fold_matched=fold_matched,
                overrides={"bio16": _perm_within_length([col_i]), "mol_tyche": None},
            )["probs"]
            for j in range(len(TASTES)):
                if len(np.unique(y[:, j])) > 1:
                    drops[rep, j] = base_ap[j] - float(average_precision_score(y[:, j], pr[:, j]))
        feat_perm[:, col_i] = drops.mean(axis=0)

    lr_coefs = comparators.get_lr_bio16_coefficients(bio_dim=n_feat, cont_idx=cont_idx_ref)
    mean_signed = ig_tensor.mean(axis=0)

    def _family_shares(ig_arr: np.ndarray) -> Dict[str, Any]:
        tot = float(np.abs(ig_arr).sum()) + 1e-12
        out_sh: Dict[str, Any] = {}
        if cont_idx_ref and bin_idx_ref:
            out_sh["continuous_plr_78d"] = round(float(np.abs(ig_arr[..., cont_idx_ref]).sum() / tot), 4)
            out_sh["binary_linear_52d"] = round(float(np.abs(ig_arr[..., bin_idx_ref]).sum() / tot), 4)
        if n_feat >= 130:
            out_sh["bio16_16d"] = round(float(np.abs(ig_arr[..., :16]).sum() / tot), 4)
            out_sh["richchem88_88d"] = round(float(np.abs(ig_arr[..., 16:104]).sum() / tot), 4)
            out_sh["schindler_short26_26d"] = round(float(np.abs(ig_arr[..., 104:130]).sum() / tot), 4)
            sch_cp_idx = [conv_cols.index(c) for c in conv_groups.get("Schindler Charge-Pair Motifs", []) if c in conv_cols]
            if sch_cp_idx:
                out_sh["schindler_charge_pairs_9d"] = round(float(np.abs(ig_arr[..., sch_cp_idx]).sum() / tot), 4)
        return out_sh

    short_m = lengths <= 3
    longer_m = lengths >= 4
    split_plr_shares: Dict[str, Any] = {
        "overall": _family_shares(ig_tensor),
        "short_le3": _family_shares(ig_tensor[short_m]) if short_m.any() else {},
        "longer_ge4": _family_shares(ig_tensor[longer_m]) if longer_m.any() else {},
        "per_taste": {TASTES[j]: _family_shares(ig_tensor[:, j, :]) for j in range(len(TASTES))},
        "per_taste_short_le3": {
            TASTES[j]: _family_shares(ig_tensor[short_m, j, :]) if short_m.any() else {}
            for j in range(len(TASTES))
        },
    }

    per_taste: Dict[str, Any] = {}
    for j, t in enumerate(TASTES):
        pos_mask = y[:, j] == 1
        pos_signed = ig_tensor[pos_mask, j, :].mean(axis=0) if pos_mask.any() else mean_signed[j]
        x_pos_delta = x_delta_tensor[pos_mask].mean(axis=0) if pos_mask.any() else x_delta_tensor.mean(axis=0)
        lr_pos_ig = lr_coefs[j] * x_pos_delta
        rho_lr_ig, p_lr_ig = stats.spearmanr(pos_signed, lr_pos_ig)
        mean_path_grad = grad_tensor[:, j, :].mean(axis=0)
        rho_lr_grad, p_lr_grad = stats.spearmanr(mean_path_grad, lr_coefs[j])
        top5 = [conv_cols[int(k)] for k in np.argsort(-mean_abs[j])[:5]]
        top10 = [conv_cols[int(k)] for k in np.argsort(-mean_abs[j])[:10]]
        per_taste[t] = {
            "mean_signed_ig": {conv_cols[k]: round(float(mean_signed[j, k]), 5) for k in range(n_feat)},
            "mean_abs_ig": {conv_cols[k]: round(float(mean_abs[j, k]), 5) for k in range(n_feat)},
            "pos_class_mean_signed_ig": {conv_cols[k]: round(float(pos_signed[k]), 5) for k in range(n_feat)},
            "single_feat_perm_ap_drop": {conv_cols[k]: round(float(feat_perm[j, k]), 5) for k in top_single_idxs},
            "top5_by_abs_ig": top5,
            "top10_by_abs_ig": top10,
            "spearman_vs_bio16_lr": round(float(rho_lr_ig) if np.isfinite(rho_lr_ig) else 0.0, 4),
            "p_vs_bio16_lr": round(float(p_lr_ig) if np.isfinite(p_lr_ig) else 1.0, 5),
            "spearman_grad_vs_lr_weights": round(float(rho_lr_grad) if np.isfinite(rho_lr_grad) else 0.0, 4),
            "p_grad_vs_lr_weights": round(float(p_lr_grad) if np.isfinite(p_lr_grad) else 1.0, 5),
        }

    return {
        "split": split,
        "bio_dim": n_feat,
        "bio16_cols": list(conv_cols),
        "conv_cols": list(conv_cols),
        "baseline_policy": "fold_train_mean_on_manifold",
        "completeness_max_abs_err": round(float(np.max(comp_err)), 6),
        "completeness_p99_abs_err": round(float(np.percentile(comp_err, 99)), 6),
        "completeness_passed": bool(float(np.percentile(comp_err, 99)) < 1e-2),
        "base_auprc": {TASTES[j]: round(float(base_ap[j]), 5) for j in range(len(TASTES))},
        "split_plr_attribution_shares": split_plr_shares,
        "block_ig_abs": block_ig_abs,
        "block_permutation_within_length": block_perm,
        "per_taste": per_taste,
        "ig_tensor": ig_tensor,
    }


def _expand_ctx(ctx: Dict[str, Optional[torch.Tensor]], b_sz: int) -> Dict[str, Optional[torch.Tensor]]:
    out: Dict[str, Optional[torch.Tensor]] = {}
    for k, v in ctx.items():
        if v is None:
            out[k] = None
        else:
            out[k] = v.expand(b_sz, *([-1] * (v.ndim - 1)))
    return out


def _chem_grad_batch(
    cb_mod: nn.Module,
    ck_list: Sequence[Dict[str, Any]],
    ids_t: torch.Tensor,
    mask_t: torch.Tensor,
    base_embs: torch.Tensor,
    alphas_t: torch.Tensor,
    ctx_single: Dict[str, Optional[torch.Tensor]],
) -> np.ndarray:
    """
    Batched Expected Gradients / Integrated Gradients over B interpolation points
    (end-to-end gradients through frozen ChemBERTa and trained LoRA / cross-attention).
    Returns mean token attributions `(5, n_tok)`.
    """
    b_sz = int(base_embs.shape[0])
    n_tok = int(ids_t.shape[1])
    with torch.no_grad():
        x_emb = cb_mod.embeddings.word_embeddings(ids_t).expand(b_sz, -1, -1)
    diff = x_emb - base_embs
    interp = (base_embs + alphas_t.view(b_sz, 1, 1) * diff).detach().requires_grad_(True)
    mask_rep = mask_t.expand(b_sz, -1)
    pooled_mol, tokens_mol, prefix_mol = _encode_chem_from_embeds_full(cb_mod, interp, mask_rep)
    mask_i8 = mask_rep.to(torch.int8)

    # Low-VRAM exact chain-rule accumulation across all checkpoints (1 backbone graph instead of N_ckpt graphs)
    inv_n = 1.0 / float(len(ck_list))
    g_pool_acc = [torch.zeros_like(pooled_mol) for _ in range(len(TASTES))]
    g_tok_acc = [torch.zeros_like(tokens_mol) for _ in range(len(TASTES))]
    g_pre_acc = [torch.zeros_like(prefix_mol) for _ in range(len(TASTES))]

    for ck in ck_list:
        p_d = pooled_mol.detach().requires_grad_(True)
        t_d = tokens_mol.detach().requires_grad_(True)
        pre_d = prefix_mol.detach().requires_grad_(True)
        ctx_b = _expand_ctx(ctx_single, b_sz)
        ctx_b["mol_t"] = p_d
        ctx_b["mol_tok_t"] = t_d
        ctx_b["mol_msk_t"] = mask_i8
        ctx_b["mol_pre_t"] = pre_d
        ctx_b["mol_pmsk_t"] = mask_i8
        ctx_b["mol_tyche_t"] = None

        logits_ck = forward_ckpt_tensor(ck, **ctx_b)
        for t_idx in range(len(TASTES)):
            gp, gt, gpre = torch.autograd.grad(
                logits_ck[:, t_idx].sum(),
                (p_d, t_d, pre_d),
                retain_graph=(t_idx < len(TASTES) - 1),
                allow_unused=True,
                create_graph=False,
            )
            if gp is not None:
                g_pool_acc[t_idx].add_(gp.detach(), alpha=inv_n)
            if gt is not None:
                g_tok_acc[t_idx].add_(gt.detach(), alpha=inv_n)
            if gpre is not None:
                g_pre_acc[t_idx].add_(gpre.detach(), alpha=inv_n)

    out = np.zeros((len(TASTES), n_tok), dtype=np.float32)
    for t_idx in range(len(TASTES)):
        g = torch.autograd.grad(
            (pooled_mol, tokens_mol, prefix_mol),
            interp,
            grad_outputs=(g_pool_acc[t_idx], g_tok_acc[t_idx], g_pre_acc[t_idx]),
            retain_graph=(t_idx < len(TASTES) - 1),
            create_graph=False,
        )[0]
        out[t_idx] = (diff * g.detach()).sum(dim=-1).mean(dim=0).cpu().numpy()
    return out


def run_chemberta_attributions(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    encoder: LiveMultimodalEncoder,
    device: torch.device,
    n_eg_samples: int = 16,
    n_ig_steps: int = 12,
    sample_indices: Optional[Sequence[int]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    ChemBERTa canonical-SMILES Expected Gradients + `<pad>` IG sensitivity check
    mapped onto canonical heavy atoms, residues `0..L-1`, and 9 biochemical
    functional groups with element-matched heavy-atom permutation null (BH-FDR).
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    seqs = split_data["sequences"]
    smiles_list = split_data["canonical_smiles"]
    pids = split_data["peptide_ids"]
    y = split_data["y"]
    clusters = split_data["clusters"]
    folds = split_data["folds"]

    indices = list(sample_indices) if sample_indices is not None else list(range(len(seqs)))
    cb_tok, cb_mod = encoder.ensure_chemberta()
    pad_id = int(cb_tok.pad_token_id)
    lengths = np.array([len(s) for s in seqs], dtype=int)
    rng = np.random.default_rng(seed)

    residue_eg: Dict[str, np.ndarray] = {}
    residue_pad_ig: Dict[str, np.ndarray] = {}
    atom_eg_map: Dict[str, np.ndarray] = {}

    group_obs = np.zeros((len(indices), len(TASTES), len(FUNCTIONAL_GROUPS)), dtype=np.float32)
    group_nul = np.zeros((len(indices), len(TASTES), len(FUNCTIONAL_GROUPS)), dtype=np.float32)
    group_present = np.zeros((len(indices), len(FUNCTIONAL_GROUPS)), dtype=bool)
    syntax_shares: List[float] = []
    pad_vs_eg_rhos: List[float] = []

    ig_alphas = np.linspace(0.5 / n_ig_steps, 1.0 - 0.5 / n_ig_steps, n_ig_steps)

    for out_i, i in enumerate(indices):
        pid = pids[i]
        seq = seqs[i]
        can_smi = smiles_list[i]
        L = len(seq)
        ref_map = map_peptide_atoms_to_residues_and_groups(seq, canonical_smiles=can_smi)
        n_atoms = int(ref_map["n_atoms"])
        atom_grp = ref_map["atom_group"]
        atom_elems = ref_map["atom_element"]

        ck_list = _select_ckpts_for_sample(loaded_ckpts, folds, i, fold_matched)
        ctx_single = _extract_batch_ctx(split_data, np.array([i]), device)

        cand = np.where((np.abs(lengths - L) <= 2) & (np.arange(len(seqs)) != i))[0]
        if len(cand) < 5:
            cand = np.where(np.arange(len(seqs)) != i)[0]

        atom_eg_sum = np.zeros((len(TASTES), n_atoms), dtype=np.float64)
        res_eg_sum = np.zeros((len(TASTES), L), dtype=np.float64)
        res_pad_sum = np.zeros((len(TASTES), L), dtype=np.float64)
        syn_mass, tot_mass = 0.0, 0.0

        v_map = map_view_tokens_to_residues(can_smi, cb_tok, ref_map)
        enc = cb_tok([can_smi], padding=False, truncation=True, max_length=256, return_tensors="pt")
        ids_t = enc["input_ids"].to(device)
        mask_t = enc["attention_mask"].to(device)
        n_tok = int(ids_t.shape[1])

        b_smis = [smiles_list[int(idx_b)] for idx_b in rng.choice(cand, size=n_eg_samples, replace=True)]
        b_enc = cb_tok(b_smis, padding="max_length", max_length=n_tok, truncation=True, return_tensors="pt")
        with torch.no_grad():
            b_embs = cb_mod.embeddings.word_embeddings(b_enc["input_ids"].to(device))
        eg_alphas_t = torch.tensor(rng.uniform(0.0, 1.0, size=n_eg_samples), dtype=torch.float32, device=device)
        eg_tok = _chem_grad_batch(
            cb_mod, ck_list, ids_t, mask_t, b_embs, eg_alphas_t, ctx_single
        ).astype(np.float64)

        tok_atom = v_map["tok_ref_atom"][:n_tok]
        tok_res = v_map["tok_residue"][:n_tok]
        syn_set = set(v_map["syntax_tok_indices"])
        for pos in range(n_tok):
            ra, rr = int(tok_atom[pos]), int(tok_res[pos])
            if ra >= 0:
                atom_eg_sum[:, ra] += eg_tok[:, pos]
            if rr >= 0:
                res_eg_sum[:, rr] += eg_tok[:, pos]
                tot_mass += float(np.abs(eg_tok[:, pos]).sum())
            if pos in syn_set:
                syn_mass += float(np.abs(eg_tok[:, pos]).sum())

        pad_ids = torch.full_like(ids_t, pad_id)
        pad_ids[:, 0] = ids_t[:, 0]
        pad_ids[:, -1] = ids_t[:, -1]
        with torch.no_grad():
            pad_embs = cb_mod.embeddings.word_embeddings(pad_ids).expand(len(ig_alphas), -1, -1)
        ig_alphas_t = torch.tensor(ig_alphas, dtype=torch.float32, device=device)
        pad_tok = _chem_grad_batch(
            cb_mod, ck_list, ids_t, mask_t, pad_embs, ig_alphas_t, ctx_single
        ).astype(np.float64)
        for pos in range(n_tok):
            rr = int(tok_res[pos])
            if rr >= 0:
                res_pad_sum[:, rr] += pad_tok[:, pos]

        residue_eg[pid] = res_eg_sum.astype(np.float32)
        residue_pad_ig[pid] = res_pad_sum.astype(np.float32)
        atom_eg_map[pid] = atom_eg_sum.astype(np.float32)
        syntax_shares.append(syn_mass / max(tot_mass, 1e-12))

        if L >= 4:
            for t_idx in range(len(TASTES)):
                if np.std(res_eg_sum[t_idx]) > 1e-9 and np.std(res_pad_sum[t_idx]) > 1e-9:
                    rv, _ = stats.spearmanr(res_eg_sum[t_idx], res_pad_sum[t_idx])
                    if np.isfinite(rv):
                        pad_vs_eg_rhos.append(float(rv))

        # Exact analytical element-matched heavy-atom null for 9 SMARTS classes
        # (falls back to all-heavy-atom mean when a group exhausts 100% of an element bucket, e.g. S in sulfur_sidechain)
        elem_buckets: Dict[str, np.ndarray] = {
            el: np.array([a for a, e in enumerate(atom_elems) if e == el], dtype=int)
            for el in set(atom_elems)
        }
        elem_means: Dict[str, np.ndarray] = {
            el: atom_eg_sum[:, idxs].mean(axis=1) for el, idxs in elem_buckets.items()
        }
        all_atom_mean = atom_eg_sum.mean(axis=1)
        for g_i in range(len(FUNCTIONAL_GROUPS)):
            g_atoms = np.where(atom_grp == g_i)[0]
            if len(g_atoms) == 0:
                continue
            group_present[out_i, g_i] = True
            group_obs[out_i, :, g_i] = atom_eg_sum[:, g_atoms].mean(axis=1)
            g_set = set(int(a) for a in g_atoms)
            elem_matched_vecs = []
            for a in g_atoms:
                el = atom_elems[int(a)]
                b_idxs = elem_buckets[el]
                if len(b_idxs) == 0 or set(int(x) for x in b_idxs).issubset(g_set):
                    elem_matched_vecs.append(all_atom_mean)
                else:
                    elem_matched_vecs.append(elem_means[el])
            group_nul[out_i, :, g_i] = np.mean(elem_matched_vecs, axis=0)

    sub_y = y[indices]
    sub_cl = clusters[indices]
    smarts_summary: Dict[str, Dict[str, Any]] = {}
    p_flat: List[float] = []
    keys_flat: List[Tuple[str, str]] = []

    for j, t in enumerate(TASTES):
        smarts_summary[t] = {}
        pos_sel = sub_y[:, j] == 1
        for g_i, g_name in enumerate(FUNCTIONAL_GROUPS):
            valid = pos_sel & group_present[:, g_i]
            n_val = int(valid.sum())
            if n_val < 5:
                smarts_summary[t][g_name] = {
                    "n_pos_with_group": n_val, "mean_eg": None, "mean_null": None,
                    "enrichment": None, "ci": None, "p_two_sided": 1.0, "q_bh": 1.0,
                }
                continue
            excess = group_obs[valid, j, g_i] - group_nul[valid, j, g_i]
            boot = cluster_bootstrap_mean(excess, sub_cl[valid], n_boot=3000, seed=seed + j * 13 + g_i)
            smarts_summary[t][g_name] = {
                "n_pos_with_group": n_val,
                "mean_eg": round(float(group_obs[valid, j, g_i].mean()), 5),
                "mean_null": round(float(group_nul[valid, j, g_i].mean()), 5),
                "enrichment": boot["estimate"],
                "ci": boot["ci"],
                "p_two_sided": boot["p_two_sided"],
                "n_clusters": boot["n_clusters"],
            }
            p_flat.append(boot["p_two_sided"])
            keys_flat.append((t, g_name))

    for (t, g_name), qv in zip(keys_flat, benjamini_hochberg(p_flat)):
        smarts_summary[t][g_name]["q_bh"] = qv

    return {
        "split": split,
        "n_samples": len(indices),
        "sample_indices": indices,
        "peptide_ids": [pids[i] for i in indices],
        "mean_syntax_token_share": round(float(np.mean(syntax_shares)) if syntax_shares else 0.0, 4),
        "eg_vs_pad_ig_median_spearman": round(float(np.median(pad_vs_eg_rhos)), 4) if pad_vs_eg_rhos else None,
        "functional_groups": list(FUNCTIONAL_GROUPS),
        "smarts_enrichment_vs_element_null": smarts_summary,
        "residue_eg": residue_eg,
        "residue_pad_ig": residue_pad_ig,
        "atom_eg": atom_eg_map,
    }


def run_esm2_attributions(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    encoder: LiveMultimodalEncoder,
    device: torch.device,
    n_eg_samples: int = 16,
    n_ig_steps: int = 12,
    sample_indices: Optional[Sequence[int]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute post-EsmEmbeddings Expected Gradients + `<mask>` IG per residue."""
    split = split_data["split"]
    fold_matched = split == "oof"
    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    folds = split_data["folds"]

    indices = list(sample_indices) if sample_indices is not None else list(range(len(seqs)))
    esm_tok, esm_mod = encoder.ensure_esm()
    mask_id = int(esm_tok.mask_token_id)
    lengths = np.array([len(s) for s in seqs], dtype=int)
    rng = np.random.default_rng(seed + 101)
    ig_alphas = np.linspace(0.5 / n_ig_steps, 1.0 - 0.5 / n_ig_steps, n_ig_steps)

    residue_eg: Dict[str, np.ndarray] = {}
    residue_mask_ig: Dict[str, np.ndarray] = {}
    mask_vs_eg_rhos: List[float] = []

    for i in indices:
        pid = pids[i]
        seq = seqs[i]
        L = len(seq)
        ck_list = _select_ckpts_for_sample(loaded_ckpts, folds, i, fold_matched)
        ctx_single = _extract_batch_ctx(split_data, np.array([i]), device)

        enc = esm_tok([seq], padding="max_length", max_length=18, truncation=True, return_tensors="pt")
        ids_t, att_t = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with torch.no_grad():
            x_emb = esm_mod.embeddings(input_ids=ids_t, attention_mask=att_t)

        cand = np.where((lengths == L) & (np.arange(len(seqs)) != i))[0]
        if len(cand) < 5:
            cand = np.where((np.abs(lengths - L) <= 2) & (np.arange(len(seqs)) != i))[0]
        if len(cand) < 2:
            cand = np.where(np.arange(len(seqs)) != i)[0]

        b_seqs = [seqs[int(idx_b)] for idx_b in rng.choice(cand, size=n_eg_samples, replace=True)]
        b_enc = esm_tok(b_seqs, padding="max_length", max_length=18, truncation=True, return_tensors="pt")
        with torch.no_grad():
            b_embs = esm_mod.embeddings(
                input_ids=b_enc["input_ids"].to(device),
                attention_mask=b_enc["attention_mask"].to(device),
            )
        def _esm_chain_grad(interp_in: torch.Tensor, diff_in: torch.Tensor, att_in: torch.Tensor, b_cnt: int) -> np.ndarray:
            pep_pool, pep_toks, pep_pre = _encode_esm_from_post_embeddings_full(esm_mod, interp_in, att_in)
            att_i8 = att_in.to(torch.int8)
            inv_c = 1.0 / float(len(ck_list))
            gp_acc = [torch.zeros_like(pep_pool) for _ in range(len(TASTES))]
            gt_acc = [torch.zeros_like(pep_toks) for _ in range(len(TASTES))]
            gpre_acc = [torch.zeros_like(pep_pre) for _ in range(len(TASTES))]
            for ck in ck_list:
                p_d = pep_pool.detach().requires_grad_(True)
                t_d = pep_toks.detach().requires_grad_(True)
                pre_d = pep_pre.detach().requires_grad_(True)
                ctx_b = _expand_ctx(ctx_single, b_cnt)
                ctx_b["pep_t"] = p_d
                ctx_b["pep_tok_t"] = t_d
                ctx_b["pep_msk_t"] = att_i8
                ctx_b["pep_pre_t"] = pre_d
                ctx_b["pep_pmsk_t"] = att_i8
                ctx_b["mol_tyche_t"] = None
                logits_ck = forward_ckpt_tensor(ck, **ctx_b)
                for t_idx in range(len(TASTES)):
                    gp, gt, gpre = torch.autograd.grad(
                        logits_ck[:, t_idx].sum(),
                        (p_d, t_d, pre_d),
                        retain_graph=(t_idx < len(TASTES) - 1),
                        allow_unused=True,
                        create_graph=False,
                    )
                    if gp is not None:
                        gp_acc[t_idx].add_(gp.detach(), alpha=inv_c)
                    if gt is not None:
                        gt_acc[t_idx].add_(gt.detach(), alpha=inv_c)
                    if gpre is not None:
                        gpre_acc[t_idx].add_(gpre.detach(), alpha=inv_c)
            res_out = np.zeros((len(TASTES), L), dtype=np.float64)
            for t_idx in range(len(TASTES)):
                g = torch.autograd.grad(
                    (pep_pool, pep_toks, pep_pre),
                    interp_in,
                    grad_outputs=(gp_acc[t_idx], gt_acc[t_idx], gpre_acc[t_idx]),
                    retain_graph=(t_idx < len(TASTES) - 1),
                    create_graph=False,
                )[0]
                res_out[t_idx] = (diff_in * g.detach()).sum(dim=-1)[:, 1 : 1 + L].mean(dim=0).cpu().numpy()
            return res_out

        eg_alphas_t = torch.tensor(rng.uniform(0.0, 1.0, size=n_eg_samples), dtype=torch.float32, device=device).view(-1, 1, 1)
        x_rep = x_emb.expand(n_eg_samples, -1, -1)
        diff = x_rep - b_embs
        interp = (b_embs + eg_alphas_t * diff).detach().requires_grad_(True)
        att_eg = att_t.expand(n_eg_samples, -1)
        eg_res = _esm_chain_grad(interp, diff, att_eg, n_eg_samples)
        residue_eg[pid] = eg_res.astype(np.float32)

        # Batched zero-masked residue baseline IG (avoids ESM-2 token_dropout rescaling explosion on <cls>/<eos>)
        m_emb = x_emb.clone()
        m_emb[:, 1 : 1 + L, :] = 0.0
        n_ig = len(ig_alphas)
        ig_alphas_t = torch.tensor(ig_alphas, dtype=torch.float32, device=device).view(-1, 1, 1)
        x_ig = x_emb.expand(n_ig, -1, -1)
        m_ig = m_emb.expand(n_ig, -1, -1)
        diff_m = x_ig - m_ig
        interp_m = (m_ig + ig_alphas_t * diff_m).detach().requires_grad_(True)
        att_ig = att_t.expand(n_ig, -1)
        ig_res = _esm_chain_grad(interp_m, diff_m, att_ig, n_ig)
        residue_mask_ig[pid] = ig_res.astype(np.float32)

        if L >= 4:
            for t_idx in range(len(TASTES)):
                if np.std(eg_res[t_idx]) > 1e-9 and np.std(ig_res[t_idx]) > 1e-9:
                    rv, _ = stats.spearmanr(eg_res[t_idx], ig_res[t_idx])
                    if np.isfinite(rv):
                        mask_vs_eg_rhos.append(float(rv))

    return {
        "split": split,
        "n_samples": len(indices),
        "sample_indices": indices,
        "eg_vs_mask_ig_median_spearman": round(float(np.median(mask_vs_eg_rhos)), 4) if mask_vs_eg_rhos else None,
        "residue_eg": residue_eg,
        "residue_mask_ig": residue_mask_ig,
    }


def run_cross_stream_random_direction_null(
    split_data: Dict[str, Any],
    esm_stage: Dict[str, Any],
    chem_stage: Dict[str, Any],
    n_null_draws: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compare ESM-2 vs. ChemBERTa residue-level EG Spearman rank correlations on
    peptides with length L >= 4 against a method-matched random-direction null
    evaluated on the exact same peptides and lengths.
    """
    seqs = split_data["sequences"]
    pids = split_data["peptide_ids"]
    y = split_data["y"]
    clusters = split_data["clusters"]
    esm_eg = esm_stage["residue_eg"]
    chem_eg = chem_stage["residue_eg"]

    rng = np.random.default_rng(seed + 777)
    per_taste: Dict[str, Any] = {}
    all_l4_rhos: List[float] = []
    all_l4_clusters: List[Any] = []
    all_l4_esm_vecs: List[np.ndarray] = []

    for j, t in enumerate(TASTES):
        pos_rhos: List[float] = []
        pos_clusters: List[Any] = []
        pos_vecs: List[np.ndarray] = []
        t_all_rhos: List[float] = []

        for idx, (pid, seq) in enumerate(zip(pids, seqs)):
            if len(seq) < 4 or pid not in esm_eg or pid not in chem_eg:
                continue
            vec_e = esm_eg[pid][j]
            vec_c = chem_eg[pid][j]
            if np.std(vec_e) < 1e-9 or np.std(vec_c) < 1e-9:
                continue
            rv, _ = stats.spearmanr(vec_e, vec_c)
            if not np.isfinite(rv):
                continue
            t_all_rhos.append(float(rv))
            if y[idx, j] == 1:
                pos_rhos.append(float(rv))
                pos_clusters.append(clusters[idx])
                pos_vecs.append(vec_e)

        if len(pos_rhos) >= 3:
            boot = cluster_bootstrap_mean(pos_rhos, pos_clusters, n_boot=3000, seed=seed + j)
            null_means = np.empty(n_null_draws, dtype=np.float64)
            for d_i in range(n_null_draws):
                draw_r = []
                for vec_e in pos_vecs:
                    rand_dir = rng.standard_normal(len(vec_e))
                    rv_n, _ = stats.spearmanr(vec_e, rand_dir)
                    if np.isfinite(rv_n):
                        draw_r.append(float(rv_n))
                null_means[d_i] = float(np.mean(draw_r)) if draw_r else 0.0

            emp_p = float((np.sum(null_means >= boot["estimate"]) + 1.0) / (n_null_draws + 1.0))
            per_taste[t] = {
                "n_pos_L_ge_4": len(pos_rhos),
                "n_all_L_ge_4": len(t_all_rhos),
                "n_clusters_pos": boot["n_clusters"],
                "mean_spearman_pos": boot["estimate"],
                "median_spearman_pos": round(float(np.median(pos_rhos)), 5),
                "ci_pos": boot["ci"],
                "mean_spearman_all": round(float(np.mean(t_all_rhos)), 5) if t_all_rhos else None,
                "random_dir_null_mean": round(float(np.mean(null_means)), 5),
                "random_dir_null_p95": round(float(np.percentile(null_means, 95)), 5),
                "empirical_p_vs_null": round(emp_p, 6),
                "exceeds_null_p95": bool(boot["estimate"] > float(np.percentile(null_means, 95))),
            }
            all_l4_rhos.extend(pos_rhos)
            all_l4_clusters.extend(pos_clusters)
            all_l4_esm_vecs.extend(pos_vecs)
        else:
            per_taste[t] = {
                "n_pos_L_ge_4": len(pos_rhos),
                "n_all_L_ge_4": len(t_all_rhos),
                "n_clusters_pos": int(len(set(pos_clusters))),
                "mean_spearman_pos": None,
                "median_spearman_pos": None,
                "ci_pos": None,
                "mean_spearman_all": round(float(np.mean(t_all_rhos)), 5) if t_all_rhos else None,
                "random_dir_null_mean": None,
                "random_dir_null_p95": None,
                "empirical_p_vs_null": 1.0,
                "exceeds_null_p95": False,
            }

    overall_boot = cluster_bootstrap_mean(all_l4_rhos, all_l4_clusters, n_boot=3000, seed=seed + 99) if all_l4_rhos else None
    overall_null_p95 = None
    overall_emp_p = 1.0
    if all_l4_esm_vecs and overall_boot is not None:
        null_all = np.empty(n_null_draws, dtype=np.float64)
        for d_i in range(n_null_draws):
            draw_r = [float(stats.spearmanr(ve, rng.standard_normal(len(ve)))[0]) for ve in all_l4_esm_vecs]
            draw_r = [r for r in draw_r if np.isfinite(r)]
            null_all[d_i] = float(np.mean(draw_r)) if draw_r else 0.0
        overall_null_p95 = round(float(np.percentile(null_all, 95)), 5)
        overall_emp_p = round(float((np.sum(null_all >= overall_boot["estimate"]) + 1.0) / (n_null_draws + 1.0)), 6)

    return {
        "split": split_data["split"],
        "n_null_draws": n_null_draws,
        "overall_pos_L_ge_4": {
            "n_events": len(all_l4_rhos),
            "boot": overall_boot,
            "random_dir_null_p95": overall_null_p95,
            "empirical_p_vs_null": overall_emp_p,
        },
        "per_taste": per_taste,
    }


def _clone_randomized_model(model: CrossavorModel, mode: str, seed: int) -> CrossavorModel:
    torch.manual_seed(seed)
    m_copy = copy.deepcopy(model)
    m_copy.eval()
    for name, module in m_copy.named_modules():
        is_head = any(tok in name for tok in ("shared_heads", "head", "classifier"))
        if mode == "head_only" and not is_head:
            continue
        # Preserve frozen pretrained backbone layers inside PretrainedTop2LoRA (randomize only trainable adapters)
        if any(p in name for p in ("pep_lora.", "mol_lora.")):
            if isinstance(module, LoRALinear):
                nn.init.normal_(module.lora_A.weight, std=0.05)
                nn.init.normal_(module.lora_B.weight, std=0.05)
            continue
        if isinstance(module, (nn.Linear, nn.LayerNorm)) and hasattr(module, "reset_parameters"):
            module.reset_parameters()
        elif isinstance(module, PeriodicNumericalEncoder):
            nn.init.normal_(module.freqs, std=0.25)
            nn.init.normal_(module.feat_w, std=0.25)
            nn.init.zeros_(module.feat_b)
    if mode != "head_only" and getattr(m_copy, "plr_skip_gates", None) is not None:
        nn.init.normal_(m_copy.plr_skip_gates, mean=0.0, std=0.5)  # type: ignore[arg-type]
    for p in m_copy.parameters():
        p.requires_grad_(False)
    return m_copy


def run_adebayo_sanity_checks(
    split_data: Dict[str, Any],
    loaded_ckpts: Sequence[Dict[str, Any]],
    trained_bio16_ig: np.ndarray,
    device: torch.device,
    n_samples_check: int = 80,
    seed: int = 42,
    comparators: Optional[ComparatorSuite] = None,
) -> Dict[str, Any]:
    """
    Adebayo cascading weight-randomization audit (head-only & full-network) on
    Split-PLR 130-d Integrated Gradients, confirming attribution collapse under parameter randomization.
    """
    split = split_data["split"]
    fold_matched = split == "oof"
    folds = split_data["folds"]
    n_total = len(split_data["sequences"])
    n_feat = int(trained_bio16_ig.shape[-1])
    rng = np.random.default_rng(seed + 55)
    n_sub = min(n_samples_check, n_total)
    sub = np.sort(rng.choice(n_total, size=n_sub, replace=False))
    alphas, weights = _composite_gl_nodes(n_sub=2, n_gl=8)

    cont_idx_ref = loaded_ckpts[0].get("cont_idx")
    if comparators is not None:
        fold_baselines = comparators.get_fold_conv_baselines(cont_idx=cont_idx_ref, bio_dim=n_feat)
        default_x0_np = np.mean(list(fold_baselines.values()), axis=0).astype(np.float32)
    else:
        fold_baselines = {}
        default_x0_np = np.zeros(n_feat, dtype=np.float32)
        if cont_idx_ref is not None:
            c_set = set(int(i) for i in cont_idx_ref)
            for k in range(n_feat):
                if k not in c_set:
                    default_x0_np[k] = float(np.mean(split_data["bio16"][:, k]))

    out: Dict[str, Any] = {"split": split, "n_samples": int(n_sub), "bio_dim": n_feat}
    for mode_idx, mode in enumerate(("head_only", "full_network")):
        rand_ckpts = []
        for c_i, ck in enumerate(loaded_ckpts):
            rc = dict(ck)
            rc["model"] = _clone_randomized_model(ck["model"], mode=mode, seed=seed + 1000 * (mode_idx + 1) + c_i)
            rand_ckpts.append(rc)

        rand_ig = np.zeros((n_sub, len(TASTES), n_feat), dtype=np.float32)
        for out_i, i in enumerate(sub):
            ck_list = _select_ckpts_for_sample(rand_ckpts, folds, int(i), fold_matched)
            ctx_single = _extract_batch_ctx(split_data, np.array([int(i)]), device)
            ctx_single["mol_tyche_t"] = None

            acc = np.zeros((len(TASTES), n_feat), dtype=np.float64)
            for ck in ck_list:
                x_s = scale_bio16_for_ckpt(ctx_single["bio_raw_t"], ck)  # type: ignore[arg-type]
                x0_np = fold_baselines.get(int(ck["fold"]), default_x0_np)
                x0 = torch.tensor(x0_np, dtype=torch.float32, device=device).unsqueeze(0).expand_as(x_s)
                ck_g = torch.zeros((len(TASTES), n_feat), dtype=torch.float32, device=device)
                for a_val, w_val in zip(alphas, weights):
                    xb = (x0 + float(a_val) * (x_s - x0)).detach().requires_grad_(True)
                    logits = forward_ckpt_tensor(ck, bio_scaled_t=xb, **ctx_single)
                    for t_idx in range(len(TASTES)):
                        g = torch.autograd.grad(
                            logits[0, t_idx], xb, retain_graph=(t_idx < len(TASTES) - 1), create_graph=False
                        )[0]
                        ck_g[t_idx] += float(w_val) * g[0].detach()
                acc += ((x_s - x0)[0].unsqueeze(0) * ck_g).cpu().numpy()
            rand_ig[out_i] = (acc / float(len(ck_list))).astype(np.float32)

        all_rhos: List[float] = []
        per_taste: Dict[str, Any] = {}
        for j, t in enumerate(TASTES):
            t_rhos = []
            for out_i, i in enumerate(sub):
                vec_tr = trained_bio16_ig[int(i), j]
                vec_rd = rand_ig[out_i, j]
                if np.std(vec_tr) > 1e-9 and np.std(vec_rd) > 1e-9:
                    rv, _ = stats.spearmanr(vec_tr, vec_rd)
                    if np.isfinite(rv):
                        t_rhos.append(float(rv))
                        all_rhos.append(float(rv))
            per_taste[t] = {
                "median_spearman": round(float(np.median(t_rhos)), 4) if t_rhos else 0.0,
                "mean_abs_spearman": round(float(np.mean(np.abs(t_rhos))), 4) if t_rhos else 0.0,
            }

        med_abs = float(np.median(np.abs(all_rhos))) if all_rhos else 0.0
        out[mode] = {
            "median_abs_spearman_overall": round(med_abs, 4),
            "passed": bool(med_abs < 0.35),
            "per_taste": per_taste,
        }
    return out
