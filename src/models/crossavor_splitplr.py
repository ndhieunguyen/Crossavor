#!/usr/bin/env python3
"""
src/models/crossavor_splitplr.py
Crossavor Architecture: Periodic/Binary PhysChem Encoder, Short-Peptide Motifs,
Length-Conditioned Modality Gate, and Cluster-Weighted Loss

End-to-end three-branch PyTorch network (1,000,318 trainable parameters in the
primary Concat configuration):
  - Branch 1 (Peptide): ESM-2 35M + rank-4 LoRA (layers 10-11, Q/K/V/O)
                        -> ModalityProjector (480 -> 192-d)
  - Branch 2 (Molecule): ChemBERTa-77M-MTR + rank-4 LoRA (layers 1-2, Q/K/V/O)
                         + 10-view Tyche SMILES TTA -> ModalityProjector (384 -> 192-d)
  - Branch 3 (PhysChem, 130-d -> 64-d):
      * 78 continuous descriptors (52 continuous Rich104 + 26 Schindler/short-peptide
        motifs) -> fold-internal StandardScaler (clipped to [-8, 8]) -> periodic encoder (42-d)
      * 52 binary {0, 1} terminal and length indicators (unscaled) -> linear block (22-d)
      * LayerNorm(Concat(42, 22)) -> 64-d
  - Length-conditioned modality gate (`LengthGate`) and per-taste gated skip (`PhysChemSkip`)
  - Peptide-molecule fusion (`concat`, `gated`, `bilinear`, or `cross_attn`)
    -> shared 384-d trunk -> five orthogonal taste heads
  - `WeightedCalibratedMultiTasteLoss` (per-taste logit-adjusted BCE, pairwise
    surrogate-AUPRC ranking loss, and inverse-cluster sample weighting)

Ablation toggles (defaults correspond to the full model):
  - `use_pep`, `use_mol`, `use_physchem`: toggle any subset of the 3 modalities
  - `use_lora`: toggle LoRA adapters on top-2 transformer layers
  - `use_split_plr`: toggle split periodic/binary encoder vs. unified scaled MLP
  - `use_length_gate`, `use_plr_skip`: toggle length and physicochemical skip gates
  - `use_receptor_split`: route GPCR (bitter/umami/sweet) and ion-channel
    (sour/salty) tastes through separate trunks
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.crossavor import (
    BidirectionalGatedFusion,
    CalibratedMultiTasteLoss,
    FUSION_MODES,
    LowRankBilinearFusion,
    ModalityProjector,
    PeriodicNumericalEncoder,
    RICH104_COLS,
    SharedOrthogonalHeads,
    TASTES,
    TokenCrossAttentionFusion,
)
from src.models.lora_blocks import PretrainedTop2LoRA


BINARY_RICH104_COLS = set(
    [c for c in RICH104_COLS if c.startswith("nterm_") or c.startswith("cterm_")]
    + ["nt_acid", "nt_basic", "nt_arom", "nt_hydro", "ct_acid", "ct_basic", "ct_arom", "ct_hydro"]
    + ["has_zwit_pair", "is_short", "is_med", "is_long"]
)

MISSING_AAC11 = list("ACGIMNPQSTV")  # 11 canonical AAs absent from Bio16 (D,E,K,R,H,F,W,Y,L)

SCHINDLER_AND_SHORT_COLS: List[str] = (
    [f"AA_{aa}" for aa in MISSING_AAC11]
    + [
        "arg_dipep_frac",
        "lys_dipep_frac",
        "gly_basic_adj_frac",
        "gly_acidic_adj_frac",
        "opp_charge_adj_frac",
        "same_charge_adj_frac",
        "acidic_pair_frac",
        "basic_pair_frac",
        "charge_alt_index",
        "max_hydro_run",
        "mid_acid_frac",
        "mid_basic_frac",
        "mid_arom_frac",
        "mid_hydro_frac",
        "mid_small_polar_frac",
    ]
)

CONV130_COLS: List[str] = list(RICH104_COLS) + list(SCHINDLER_AND_SHORT_COLS)

_ACID = set("DE")
_BASIC = set("KRH")
_BASIC_STRONG = set("KR")
_AROM = set("FWY")
_HYDRO = set("AILMFWV")
_SMALL_POLAR = set("AGSTNQCP")


def extract_shortpep_schindler_features(sequences: Sequence[str]) -> np.ndarray:
    """Deterministic pure-sequence 26-d biochemical descriptors (zero dataset/label stats)."""
    feats = np.zeros((len(sequences), len(SCHINDLER_AND_SHORT_COLS)), dtype=np.float32)
    for i, seq in enumerate(sequences):
        s = str(seq).strip().upper()
        L = max(1, len(s))
        for k, aa in enumerate(MISSING_AAC11):
            feats[i, k] = s.count(aa) / float(L)

        n_pairs = max(1, L - 1)
        pairs = [(s[p], s[p + 1]) for p in range(L - 1)]
        c_arg = sum(1 for a, b in pairs if a == "R" or b == "R")
        c_lys = sum(1 for a, b in pairs if a == "K" or b == "K")
        c_gb = sum(1 for a, b in pairs if (a == "G" and b in _BASIC_STRONG) or (b == "G" and a in _BASIC_STRONG))
        c_ga = sum(1 for a, b in pairs if (a == "G" and b in _ACID) or (b == "G" and a in _ACID))
        c_opp = sum(1 for a, b in pairs if (a in _ACID and b in _BASIC) or (b in _ACID and a in _BASIC))
        c_acid_p = sum(1 for a, b in pairs if a in _ACID and b in _ACID)
        c_bas_p = sum(1 for a, b in pairs if a in _BASIC_STRONG and b in _BASIC_STRONG)
        c_same = c_acid_p + c_bas_p

        charges = [1 if ch in _BASIC else (-1 if ch in _ACID else 0) for ch in s]
        nz_ch = [c for c in charges if c != 0]
        alt = (
            sum(1 for a, b in zip(nz_ch[:-1], nz_ch[1:]) if a * b < 0) / float(max(1, len(nz_ch) - 1))
            if len(nz_ch) >= 2 else 0.0
        )

        cur_run = max_run = 0
        for ch in s:
            if ch in _HYDRO:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 0

        off = len(MISSING_AAC11)
        feats[i, off + 0] = c_arg / float(n_pairs)
        feats[i, off + 1] = c_lys / float(n_pairs)
        feats[i, off + 2] = c_gb / float(n_pairs)
        feats[i, off + 3] = c_ga / float(n_pairs)
        feats[i, off + 4] = c_opp / float(n_pairs)
        feats[i, off + 5] = c_same / float(n_pairs)
        feats[i, off + 6] = c_acid_p / float(n_pairs)
        feats[i, off + 7] = c_bas_p / float(n_pairs)
        feats[i, off + 8] = float(alt)
        feats[i, off + 9] = max_run / float(L)

        mid = s[1:-1]
        if len(mid) > 0:
            lm = float(len(mid))
            feats[i, off + 10] = sum(1 for ch in mid if ch in _ACID) / lm
            feats[i, off + 11] = sum(1 for ch in mid if ch in _BASIC) / lm
            feats[i, off + 12] = sum(1 for ch in mid if ch in _AROM) / lm
            feats[i, off + 13] = sum(1 for ch in mid if ch in _HYDRO) / lm
            feats[i, off + 14] = sum(1 for ch in mid if ch in _SMALL_POLAR) / lm
    return feats


def build_conventional_104d_matrix(
    rich104: np.ndarray,
) -> Tuple[np.ndarray, List[int], List[int]]:
    """Constructs the 104-d Rich104 matrix without the 26 Schindler motifs (52 cont + 52 bin)."""
    cont_idx: List[int] = []
    bin_idx: List[int] = []
    for i, cname in enumerate(RICH104_COLS):
        if cname in BINARY_RICH104_COLS:
            bin_idx.append(i)
        else:
            cont_idx.append(i)
    X = rich104.astype(np.float32)
    assert X.shape[1] == 104 and len(cont_idx) == 52 and len(bin_idx) == 52
    return X, cont_idx, bin_idx


def build_conventional_130d_matrix(
    rich104: np.ndarray, sequences: Sequence[str]
) -> Tuple[np.ndarray, List[int], List[int]]:
    """
    Constructs the unpruned 130-d physicochemical & short-peptide feature matrix:
      - 78 continuous columns (52 continuous Rich104 + 26 Schindler/short-peptide) -> PLR
      - 52 binary columns (terminal one-hots & length regime flags, unscaled {0,1}) -> Linear
    """
    cont_idx: List[int] = []
    bin_idx: List[int] = []
    for i, cname in enumerate(RICH104_COLS):
        if cname in BINARY_RICH104_COLS:
            bin_idx.append(i)
        else:
            cont_idx.append(i)
    extra = extract_shortpep_schindler_features(sequences)
    base_d = int(rich104.shape[1])
    X = np.hstack([rich104.astype(np.float32), extra]).astype(np.float32)
    cont_idx.extend(range(base_d, base_d + int(extra.shape[1])))
    assert X.shape[1] == 130 and len(cont_idx) == 78 and len(bin_idx) == 52
    return X, cont_idx, bin_idx


class SplitPLREncoder(nn.Module):
    """Applies periodic PLR embeddings to continuous descriptors and a linear layer to binary flags."""

    def __init__(
        self,
        cont_idx: List[int],
        bin_idx: List[int],
        out_dim: int = 64,
        n_freq: int = 8,
        sigma: float = 0.35,
        dropout: float = 0.17,
    ):
        super().__init__()
        self.register_buffer("cont_idx", torch.tensor(cont_idx, dtype=torch.long))
        self.register_buffer("bin_idx", torch.tensor(bin_idx, dtype=torch.long))
        c_out = max(16, (out_dim * 2) // 3)
        b_out = out_dim - c_out
        self.plr = PeriodicNumericalEncoder(
            in_dim=len(cont_idx), out_dim=c_out, n_freq=n_freq, sigma=sigma, dropout=dropout
        )
        self.bin_proj = nn.Sequential(
            nn.Linear(len(bin_idx), b_out),
            nn.LayerNorm(b_out),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_ln = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.index_select(dim=-1, index=self.cont_idx)
        xb = x.index_select(dim=-1, index=self.bin_idx)
        return self.out_ln(torch.cat([self.plr(xc), self.bin_proj(xb)], dim=-1))


class CrossavorSplitPLRModel(nn.Module):
    """Crossavor end-to-end multimodal PyTorch network with Split-PLR and active gates."""

    def __init__(
        self,
        hp: Dict[str, Any],
        cont_idx: List[int],
        bin_idx: List[int],
        pep_dim: int = 480,
        mol_dim: int = 384,
        len_dim: int = 4,
    ):
        super().__init__()
        self.hp = dict(hp)
        self.fusion_mode = str(hp.get("fusion_mode", "concat"))
        if self.fusion_mode not in FUSION_MODES:
            raise ValueError(f"Unsupported fusion_mode '{self.fusion_mode}'; expected one of {FUSION_MODES}")

        self.use_pep = bool(hp.get("use_pep", True))
        self.use_mol = bool(hp.get("use_mol", True))
        self.use_physchem = bool(hp.get("use_physchem", hp.get("use_bio", True)))
        self.use_bio = self.use_physchem
        if not (self.use_pep or self.use_mol or self.use_physchem):
            raise ValueError("At least one modality (use_pep, use_mol, use_physchem) must be enabled.")

        self.use_lora = bool(hp.get("use_lora", True))
        self.lora_rank = int(hp.get("lora_rank", 4))
        self.use_split_plr = bool(hp.get("use_split_plr", True))
        self.use_length_gate = bool(hp.get("use_length_gate", True))
        self.use_plr_skip = bool(hp.get("use_plr_skip", True)) and self.use_physchem
        self.use_receptor_split = bool(hp.get("use_receptor_split", False))

        self.use_pep_lora = bool(self.use_pep and self.use_lora)
        self.use_mol_lora = bool(self.use_mol and self.use_lora)
        self.uses_tokens = bool(self.fusion_mode == "cross_attn" and self.use_pep and self.use_mol)
        self.tyche_mode = str(hp.get("tyche_mode", "attention"))

        proj_dim = int(hp.get("proj_dim", 192))
        self.proj_dim = proj_dim
        bio_embed_dim = int(hp.get("bio_embed_dim", 64))
        trunk_dim = int(hp.get("trunk_dim", 384))
        head_hidden_dim = int(hp.get("head_hidden_dim", 256))
        dropout = float(hp.get("dropout", 0.16))
        bio_dropout = float(hp.get("bio_dropout", 0.17))
        trunk_dropout = float(hp.get("trunk_dropout", 0.45))
        head_dropout = float(hp.get("head_dropout", 0.25))
        input_norm = str(hp.get("input_norm", "layernorm"))

        self.pep_lora: Optional[PretrainedTop2LoRA] = None
        if self.use_pep:
            self.pep_lora = PretrainedTop2LoRA("esm2", rank=self.lora_rank)
            if not self.use_lora:
                for p in self.pep_lora.parameters():
                    p.requires_grad = False

        self.mol_lora: Optional[PretrainedTop2LoRA] = None
        if self.use_mol:
            self.mol_lora = PretrainedTop2LoRA("chemberta", rank=self.lora_rank)
            if not self.use_lora:
                for p in self.mol_lora.parameters():
                    p.requires_grad = False

        self.proj_p: Optional[ModalityProjector] = (
            ModalityProjector(pep_dim, proj_dim, dropout=dropout, input_norm=input_norm) if self.use_pep else None
        )
        self.proj_m: Optional[ModalityProjector] = (
            ModalityProjector(mol_dim, proj_dim, dropout=dropout, input_norm=input_norm) if self.use_mol else None
        )

        self.proj_bio: Optional[nn.Module] = None
        if self.use_physchem:
            if self.use_split_plr:
                self.proj_bio = SplitPLREncoder(
                    cont_idx=cont_idx,
                    bin_idx=bin_idx,
                    out_dim=bio_embed_dim,
                    n_freq=int(hp.get("plr_n_freq", 8)),
                    sigma=float(hp.get("plr_sigma", 0.35)),
                    dropout=bio_dropout,
                )
            else:
                conv_dim = len(cont_idx) + len(bin_idx)
                self.proj_bio = nn.Sequential(
                    nn.Linear(conv_dim, bio_embed_dim),
                    nn.LayerNorm(bio_embed_dim),
                    nn.GELU(),
                    nn.Dropout(bio_dropout),
                )

        self.fusion_module: Optional[nn.Module] = None
        if self.use_pep and self.use_mol:
            if self.fusion_mode == "concat":
                pm_dim = 2 * proj_dim
            elif self.fusion_mode == "gated":
                self.fusion_module = BidirectionalGatedFusion(proj_dim, dropout=dropout)
                pm_dim = self.fusion_module.out_dim
            elif self.fusion_mode == "bilinear":
                self.fusion_module = LowRankBilinearFusion(proj_dim, dropout=dropout)
                pm_dim = self.fusion_module.out_dim
            elif self.fusion_mode == "cross_attn":
                attn_heads = int(hp.get("attn_heads", 4))
                self.fusion_module = TokenCrossAttentionFusion(proj_dim, num_heads=attn_heads, dropout=dropout)
                pm_dim = self.fusion_module.out_dim
            else:
                raise ValueError(f"Unsupported fusion_mode: {self.fusion_mode}")
        elif self.use_pep or self.use_mol:
            pm_dim = proj_dim
        else:
            pm_dim = 0

        self.n_active_branches = int(self.use_pep) + int(self.use_mol) + int(self.use_physchem)
        if self.use_length_gate and self.n_active_branches >= 2:
            self.len_gate: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(len_dim, 16), nn.GELU(), nn.Linear(16, self.n_active_branches)
            )
            nn.init.zeros_(self.len_gate[2].weight)
            nn.init.zeros_(self.len_gate[2].bias)
        else:
            self.len_gate = None

        z_in_dim = pm_dim + (bio_embed_dim if self.use_physchem else 0)
        if not self.use_receptor_split:
            self.trunk = nn.Sequential(
                nn.Linear(z_in_dim, trunk_dim),
                nn.LayerNorm(trunk_dim),
                nn.GELU(),
                nn.Dropout(trunk_dropout),
            )
            self.trunk_gpcr: Optional[nn.Sequential] = None
            self.trunk_ion: Optional[nn.Sequential] = None
        else:
            self.trunk = None  # type: ignore[assignment]
            self.trunk_gpcr = nn.Sequential(
                nn.Linear(z_in_dim, trunk_dim),
                nn.LayerNorm(trunk_dim),
                nn.GELU(),
                nn.Dropout(trunk_dropout),
            )
            self.trunk_ion = nn.Sequential(
                nn.Linear(z_in_dim, trunk_dim),
                nn.LayerNorm(trunk_dim),
                nn.GELU(),
                nn.Dropout(trunk_dropout),
            )

        self.plr_skip_gates = nn.Parameter(torch.full((5, bio_embed_dim), 0.35)) if self.use_plr_skip else None
        head_in = trunk_dim + (bio_embed_dim if self.use_plr_skip else 0)
        self.shared_heads = SharedOrthogonalHeads(head_in, hidden_dim=head_hidden_dim, dropout=head_dropout)
        self.last_len_gates: Optional[torch.Tensor] = None
        self.last_shared_z: Optional[torch.Tensor] = None

    def lora_parameters(self) -> List[nn.Parameter]:
        if not self.use_lora:
            return []
        ps: List[nn.Parameter] = []
        if self.pep_lora is not None:
            ps.extend(p for p in self.pep_lora.lora_parameters() if p.requires_grad)
        if self.mol_lora is not None:
            ps.extend(p for p in self.mol_lora.lora_parameters() if p.requires_grad)
        return ps

    def gate_parameters(self) -> List[nn.Parameter]:
        ps: List[nn.Parameter] = []
        if self.len_gate is not None:
            ps.extend(list(self.len_gate.parameters()))
        if self.plr_skip_gates is not None:
            ps.append(self.plr_skip_gates)
        return ps

    def other_trainable_parameters(self) -> List[nn.Parameter]:
        excl = {id(p) for p in self.lora_parameters()} | {id(p) for p in self.gate_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in excl]

    def forward(
        self,
        pep_prefix: Optional[torch.Tensor],
        pep_mask: Optional[torch.Tensor],
        mol_prefix: Optional[torch.Tensor],
        mol_mask: Optional[torch.Tensor],
        conv_emb: Optional[torch.Tensor],
        len_feat: torch.Tensor,
    ) -> torch.Tensor:
        pep_tokens = pep_mask_out = pep_emb = None
        mol_tokens = mol_mask_out = mol_emb = None
        if self.use_pep:
            assert self.pep_lora is not None and self.proj_p is not None
            assert pep_prefix is not None and pep_mask is not None
            pep_tokens, pep_mask_out, pep_emb = self.pep_lora(pep_prefix, pep_mask)
        if self.use_mol:
            assert self.mol_lora is not None and self.proj_m is not None
            assert mol_prefix is not None and mol_mask is not None
            mol_tokens, mol_mask_out, mol_emb = self.mol_lora(mol_prefix, mol_mask)

        fused_pm: Optional[torch.Tensor] = None
        if self.use_pep and self.use_mol:
            assert self.proj_p is not None and self.proj_m is not None
            if self.fusion_mode == "cross_attn":
                assert isinstance(self.fusion_module, TokenCrossAttentionFusion)
                p_raw, pm = TokenCrossAttentionFusion._trim_and_guard(pep_tokens.float(), pep_mask_out)
                m_raw, mm = TokenCrossAttentionFusion._trim_and_guard(mol_tokens.float(), mol_mask_out)
                p_tok = self.proj_p(p_raw) * pm.unsqueeze(-1).to(p_raw.dtype)
                m_tok = self.proj_m(m_raw) * mm.unsqueeze(-1).to(m_raw.dtype)
                fused_pm = self.fusion_module(p_tok, pm, m_tok, mm)
            else:
                p0 = self.proj_p(pep_emb)
                m0 = self.proj_m(mol_emb)
                if self.fusion_mode == "concat" or self.fusion_module is None:
                    fused_pm = torch.cat([p0, m0], dim=-1)
                else:
                    fused_pm = self.fusion_module(p0, m0)
        elif self.use_pep:
            assert self.proj_p is not None
            fused_pm = self.proj_p(pep_emb)
        elif self.use_mol:
            assert self.proj_m is not None
            fused_pm = self.proj_m(mol_emb)

        b0: Optional[torch.Tensor] = None
        if self.use_physchem:
            assert self.proj_bio is not None and conv_emb is not None
            b0 = self.proj_bio(conv_emb)

        gates = 2.0 * torch.sigmoid(self.len_gate(len_feat)) if self.len_gate is not None else None
        self.last_len_gates = gates

        parts: List[torch.Tensor] = []
        g_col = 0
        if self.use_pep and self.use_mol:
            assert fused_pm is not None
            if gates is not None:
                d = self.proj_dim
                gp = gates[:, g_col : g_col + 1]
                gm = gates[:, g_col + 1 : g_col + 2]
                g_col += 2
                if fused_pm.size(-1) == 2 * d:
                    fused_pm = torch.cat([fused_pm[:, :d] * gp, fused_pm[:, d:] * gm], dim=-1)
                elif fused_pm.size(-1) == 3 * d:
                    g_inter = 0.5 * (gp + gm)
                    fused_pm = torch.cat([
                        fused_pm[:, :d] * gp,
                        fused_pm[:, d : 2 * d] * gm,
                        fused_pm[:, 2 * d :] * g_inter,
                    ], dim=-1)
            parts.append(fused_pm)
        elif self.use_pep or self.use_mol:
            assert fused_pm is not None
            if gates is not None:
                fused_pm = fused_pm * gates[:, g_col : g_col + 1]
                g_col += 1
            parts.append(fused_pm)

        if self.use_physchem:
            assert b0 is not None
            b_gated = b0 * gates[:, g_col : g_col + 1] if gates is not None else b0
            parts.append(b_gated)

        z_in = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

        if not self.use_receptor_split:
            z_sh = self.trunk(z_in)
            self.last_shared_z = z_sh
            if self.use_plr_skip and self.plr_skip_gates is not None and b0 is not None:
                z_list = [
                    torch.cat([z_sh, b0 * torch.sigmoid(self.plr_skip_gates[j]).unsqueeze(0)], dim=-1)
                    for j in range(5)
                ]
                return self.shared_heads(z_list)
            return self.shared_heads(z_sh)

        assert self.trunk_gpcr is not None and self.trunk_ion is not None
        z_gpcr = self.trunk_gpcr(z_in)
        z_ion = self.trunk_ion(z_in)
        self.last_shared_z = 0.5 * (z_gpcr + z_ion)
        trunks_per_taste = [z_gpcr, z_gpcr, z_gpcr, z_ion, z_ion]
        if self.use_plr_skip and self.plr_skip_gates is not None and b0 is not None:
            z_list = [
                torch.cat([trunks_per_taste[j], b0 * torch.sigmoid(self.plr_skip_gates[j]).unsqueeze(0)], dim=-1)
                for j in range(5)
            ]
        else:
            z_list = trunks_per_taste
        return self.shared_heads(z_list)

    def get_ortho_loss(self) -> torch.Tensor:
        return self.shared_heads.get_ortho_loss()


class WeightedCalibratedMultiTasteLoss(CalibratedMultiTasteLoss):
    """CalibratedMultiTasteLoss with optional fold-normalized inverse-cluster sample weights."""

    def _weighted_pairwise_ranking_loss(
        self, logits: torch.Tensor, hard_targets: torch.Tensor, sample_w: torch.Tensor
    ) -> torch.Tensor:
        s = logits.t()
        y_t = hard_targets.t()
        pair_mask = y_t.unsqueeze(2) * (1.0 - y_t).unsqueeze(1)
        w_pair = 0.5 * (sample_w[:, None] + sample_w[None, :]).unsqueeze(0)
        diff = s.unsqueeze(1) - s.unsqueeze(2)
        if self.rank_beta > 0.0:
            neg_w = torch.sigmoid(s).detach().clamp(min=1e-4).pow(self.rank_beta)
            eff_mask = pair_mask * neg_w.unsqueeze(1) * w_pair
        else:
            eff_mask = pair_mask * w_pair
        w_sum = eff_mask.sum(dim=(1, 2))
        valid = pair_mask.sum(dim=(1, 2)) > 0.5
        taste_rank = (F.softplus(diff) * eff_mask).sum(dim=(1, 2)) / w_sum.clamp(min=1e-6)
        active_w = self.task_weights * valid.to(logits.dtype)
        return (taste_rank * active_w).sum() / self.task_weights.sum().clamp(min=1e-8)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if sample_w is None:
            return super().forward(logits, targets)
        hard_y = targets.float()
        y_eff = (
            torch.where(hard_y > 0.5, torch.ones_like(hard_y), torch.full_like(hard_y, self.neg_smooth))
            if self.neg_smooth > 0.0 else hard_y
        )
        tw = self.task_weights[None, :]
        w_norm = sample_w / sample_w.mean().clamp(min=1e-6)
        adj_logits = logits + (self.la_tau_vec * self.logit_adj)[None, :]
        bce = F.binary_cross_entropy_with_logits(adj_logits, y_eff, reduction="none")
        total = (bce * tw * w_norm[:, None]).mean()
        if self.rank_lambda > 0.0:
            total = total + self.rank_lambda * self._weighted_pairwise_ranking_loss(logits, hard_y, w_norm)
        return total
