"""
src/models/crossavor.py
Crossavor: Three-Branch Multimodal Oligopeptide Taste Prediction Modules

Components:
  1. Three input branches:
       - Peptide sequence: ESM-2 35M (480-d pooled or unpooled tokens, optional LoRA)
       - Molecular string: ChemBERTa-77M-MTR (384-d canonical or 10-view Tyche SMILES)
       - Physicochemical descriptors: periodic numerical embeddings (Gorishniy et al.,
         NeurIPS 2022) and projection layers
  2. Four peptide-molecule fusion mechanisms: `concat`, `gated`, `bilinear`, `cross_attn`.
  3. Length-conditioned modality gate (`LengthGate`) over [log(1+L), L<=3, 4<=L<=8, L>=9].
  4. Shared trunk with optional per-taste gated physicochemical skip and five
     orthogonal `TasteHead` modules.
  5. `CalibratedMultiTasteLoss`: per-taste logit-adjusted BCE, one-sided negative
     label smoothing, pairwise surrogate-AUPRC ranking loss, and optional Soft-MCC.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features.rich_chem import RICH_CHEM_88_COLS
from src.models.lora_blocks import PretrainedTop2LoRA

TASTES = ["bitter", "umami", "sweet", "sour", "salty"]
FUSION_MODES = ("concat", "gated", "bilinear", "cross_attn")

BIO16_COLS = [
    "gravy", "aromaticity",
    "charge", "pI",
    "length", "mw", "instability",
    "AA_D", "AA_E",
    "AA_K", "AA_R", "AA_H",
    "AA_F", "AA_W", "AA_Y", "AA_L",
]
RICH104_COLS = BIO16_COLS + RICH_CHEM_88_COLS
HYDRO_SLICE = slice(0, 2)
ELECTRO_SLICE = slice(2, 4)


class ModalityProjector(nn.Module):
    """Pre-normalized single-layer modality encoder: LN(in) -> Linear -> LN(out) -> GELU -> Dropout."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.20, input_norm: str = "layernorm"):
        super().__init__()
        self.input_norm = input_norm
        self.in_ln = nn.LayerNorm(in_dim) if input_norm == "layernorm" else None
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_norm == "layernorm" and self.in_ln is not None:
            x = self.in_ln(x)
        elif self.input_norm == "l2":
            x = F.normalize(x, p=2, dim=-1, eps=1e-8) * math.sqrt(x.size(-1) / 16.0)
        return self.proj(x)


class PeriodicNumericalEncoder(nn.Module):
    """
    Periodic numerical embeddings (Gorishniy et al., NeurIPS 2022):
    maps each scalar x_i -> [sin(2*pi*c_ij*x_i), cos(2*pi*c_ij*x_i)] -> Linear + GELU -> proj,
    with a linear residual shortcut.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 96,
        n_freq: int = 8,
        sigma: float = 0.25,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_ln = nn.LayerNorm(in_dim)
        self.freqs = nn.Parameter(torch.randn(in_dim, n_freq) * float(sigma))
        self.feat_w = nn.Parameter(torch.randn(in_dim, 2 * n_freq, 4) * (1.0 / math.sqrt(2 * n_freq)))
        self.feat_b = nn.Parameter(torch.zeros(in_dim, 4))
        self.out_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.skip = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.in_ln(x)
        ang = 2.0 * math.pi * xn.unsqueeze(-1) * self.freqs.unsqueeze(0)
        sc = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        h = F.gelu(torch.einsum("bdf,dfk->bdk", sc, self.feat_w) + self.feat_b.unsqueeze(0))
        return self.out_proj(h.reshape(x.size(0), -1)) + 0.5 * self.skip(xn)


class TycheMolecularPooler(nn.Module):
    """Aggregates 1 canonical + K=9 Tyche SMILES molecular views (10 views total)."""

    def __init__(self, dim: int, mode: str = "mean", hidden_dim: int = 64):
        super().__init__()
        self.mode = mode
        if mode == "attention":
            self.attn = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.attn = None
        self.last_weights: Optional[torch.Tensor] = None

    def forward(self, mol_canon: torch.Tensor, mol_tyche: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.mode == "canonical" or mol_tyche is None:
            self.last_weights = None
            return mol_canon
        views = torch.cat([mol_canon.unsqueeze(1), mol_tyche], dim=1)
        if self.mode == "mean" or self.attn is None:
            self.last_weights = None
            return views.mean(dim=1)
        scores = self.attn(views).squeeze(-1)
        w = torch.softmax(scores, dim=-1)
        self.last_weights = w
        return torch.einsum("bk,bkd->bd", w, views)


class BidirectionalGatedFusion(nn.Module):
    """Bidirectional Gated / FiLM cross-modal modulation between peptide & molecule embeddings."""

    def __init__(self, dim: int, dropout: float = 0.20):
        super().__init__()
        self.m_to_p = nn.Sequential(nn.Linear(dim, 3 * dim), nn.Dropout(dropout))
        self.p_to_m = nn.Sequential(nn.Linear(dim, 3 * dim), nn.Dropout(dropout))
        self.norm_p = nn.LayerNorm(dim)
        self.norm_m = nn.LayerNorm(dim)
        self.out_dim = 2 * dim

    def forward(self, p: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        gamma_m, beta_m, gate_m = self.m_to_p(m).chunk(3, dim=-1)
        p_mod = self.norm_p(p + torch.sigmoid(gate_m) * (p * torch.tanh(gamma_m) + beta_m))

        gamma_p, beta_p, gate_p = self.p_to_m(p).chunk(3, dim=-1)
        m_mod = self.norm_m(m + torch.sigmoid(gate_p) * (m * torch.tanh(gamma_p) + beta_p))
        return torch.cat([p_mod, m_mod], dim=-1)


class LowRankBilinearFusion(nn.Module):
    """Normalized low-rank Hadamard bilinear interaction concatenated with residual [p, m]."""

    def __init__(self, dim: int, dropout: float = 0.20):
        super().__init__()
        self.lin_p = nn.Linear(dim, dim)
        self.lin_m = nn.Linear(dim, dim)
        self.norm_up = nn.LayerNorm(dim)
        self.norm_um = nn.LayerNorm(dim)
        self.norm_inter = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.out_dim = 3 * dim

    def forward(self, p: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        u_p = self.norm_up(self.lin_p(p))
        u_m = self.norm_um(self.lin_m(m))
        inter = self.drop(self.norm_inter(u_p * u_m))
        return torch.cat([p, m, inter], dim=-1)


class MaskedAttentionPool(nn.Module):
    """Learned masked attention pooling over a variable-length token sequence (B, L, D) -> (B, D)."""

    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        mid = max(32, dim // 2)
        self.scorer = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mid),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(mid, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        valid = mask.bool()
        row_has_tok = valid.any(dim=1)
        if not bool(row_has_tok.all()):
            valid = valid.clone()
            valid[~row_has_tok, 0] = True
        scores = self.scorer(x).squeeze(-1)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.einsum("bl,bld->bd", weights, x)
        return pooled, weights


class TokenCrossAttentionFusion(nn.Module):
    """True Token-Level Bidirectional Multi-Head Cross-Attention over unpooled residue & SMILES tokens."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        assert dim % num_heads == 0, f"proj_dim ({dim}) must be divisible by num_heads ({num_heads})"
        self.dim = dim
        self.num_heads = num_heads
        self.out_dim = 2 * dim

        self.ln_p1 = nn.LayerNorm(dim)
        self.ln_m1 = nn.LayerNorm(dim)
        self.attn_p2m = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_m2p = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.drop_p = nn.Dropout(dropout)
        self.drop_m = nn.Dropout(dropout)

        self.ln_p2 = nn.LayerNorm(dim)
        self.ffn_p = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
            nn.Dropout(dropout),
        )
        self.ln_m2 = nn.LayerNorm(dim)
        self.ffn_m = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
            nn.Dropout(dropout),
        )

        self.pool_p = MaskedAttentionPool(dim, dropout=dropout)
        self.pool_m = MaskedAttentionPool(dim, dropout=dropout)

        self.last_p_pool_weights: Optional[torch.Tensor] = None
        self.last_m_pool_weights: Optional[torch.Tensor] = None

    @staticmethod
    def _trim_and_guard(x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        valid = mask.bool()
        valid_cols = valid.any(dim=0)
        nz = torch.nonzero(valid_cols, as_tuple=False)
        max_l = int(nz[-1].item()) + 1 if nz.numel() > 0 else 1
        x_t = x[:, :max_l, :]
        m_t = valid[:, :max_l]
        row_has = m_t.any(dim=1)
        if not bool(row_has.all()):
            m_t = m_t.clone()
            m_t[~row_has, 0] = True
        return x_t, m_t

    def forward(
        self,
        pep_tokens: torch.Tensor,
        pep_mask: torch.Tensor,
        mol_tokens: torch.Tensor,
        mol_mask: torch.Tensor,
    ) -> torch.Tensor:
        p, pm = self._trim_and_guard(pep_tokens, pep_mask)
        m, mm = self._trim_and_guard(mol_tokens, mol_mask)

        p_norm = self.ln_p1(p)
        m_norm = self.ln_m1(m)

        p_ctx, _ = self.attn_p2m(query=p_norm, key=m_norm, value=m_norm, key_padding_mask=~mm, need_weights=False)
        m_ctx, _ = self.attn_m2p(query=m_norm, key=p_norm, value=p_norm, key_padding_mask=~pm, need_weights=False)

        p_out = p + self.drop_p(p_ctx)
        p_out = p_out + self.ffn_p(self.ln_p2(p_out))
        p_out = p_out * pm.unsqueeze(-1).to(p_out.dtype)

        m_out = m + self.drop_m(m_ctx)
        m_out = m_out + self.ffn_m(self.ln_m2(m_out))
        m_out = m_out * mm.unsqueeze(-1).to(m_out.dtype)

        p_vec, pw = self.pool_p(p_out, pm)
        m_vec, mw = self.pool_m(m_out, mm)
        self.last_p_pool_weights = pw
        self.last_m_pool_weights = mw
        return torch.cat([p_vec, m_vec], dim=-1)


def scale_invariant_frob_overlap(weights: List[torch.Tensor]) -> torch.Tensor:
    n = len(weights)
    if n < 2:
        return torch.zeros((), device=weights[0].device, dtype=weights[0].dtype)
    W = torch.stack(weights, dim=0)
    H_dim, D_dim = W.size(1), W.size(2)
    frob_sq = (W * W).sum(dim=(-1, -2)) + 1e-12
    W_flat = W.reshape(n * H_dim, D_dim)
    M = torch.mm(W_flat, W_flat.t()).reshape(n, H_dim, n, H_dim)
    overlap_mat = (M * M).sum(dim=(1, 3)) / (frob_sq[:, None] * frob_sq[None, :])
    iu = torch.triu_indices(n, n, offset=1, device=W.device)
    return overlap_mat[iu[0], iu[1]].mean()


def linear_cka_similarity(h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
    if h_a.size(0) < 2:
        return torch.zeros((), device=h_a.device, dtype=h_a.dtype)
    a = h_a - h_a.mean(dim=0, keepdim=True)
    b = h_b - h_b.mean(dim=0, keepdim=True)
    cross = torch.mm(a.t(), b)
    gram_a = torch.mm(a.t(), a)
    gram_b = torch.mm(b.t(), b)
    num = (cross * cross).sum()
    den = torch.sqrt((gram_a * gram_a).sum() + 1e-12) * torch.sqrt((gram_b * gram_b).sum() + 1e-12)
    return (num / den).clamp(min=0.0, max=1.0)


class TasteHead(nn.Module):
    """Independent taste head with tunable hidden width & dropout: in_dim -> hidden_dim -> 1."""

    def __init__(self, in_dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.20):
        super().__init__()
        h_dim = max(16, int(hidden_dim) if hidden_dim is not None else (in_dim // 2))
        self.hidden_dim = h_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h_dim, 1),
        )

    def forward_with_hidden(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net[2](self.net[1](self.net[0](z)))
        out = self.net[4](self.net[3](h))
        return out, h

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class SharedOrthogonalHeads(nn.Module):
    """5 independent TasteHeads supporting shared or per-taste input tensors + orthogonality."""

    def __init__(self, in_dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.22):
        super().__init__()
        self.heads = nn.ModuleList([TasteHead(in_dim, hidden_dim=hidden_dim, dropout=dropout) for _ in range(5)])
        self.last_hiddens: Optional[List[torch.Tensor]] = None
        self.register_buffer("_triu_i", torch.triu_indices(5, 5, offset=1)[0], persistent=False)
        self.register_buffer("_triu_j", torch.triu_indices(5, 5, offset=1)[1], persistent=False)

    def forward(self, z: Any) -> torch.Tensor:
        outs, hids = [], []
        if isinstance(z, (list, tuple)):
            for zj, head in zip(z, self.heads):
                o, h = head.forward_with_hidden(zj)
                outs.append(o)
                hids.append(h)
        else:
            for head in self.heads:
                o, h = head.forward_with_hidden(z)
                outs.append(o)
                hids.append(h)
        self.last_hiddens = hids
        return torch.cat(outs, dim=-1)

    def get_ortho_loss(self) -> torch.Tensor:
        frob = scale_invariant_frob_overlap([h.net[0].weight for h in self.heads])
        if self.last_hiddens is not None and self.training:
            H = torch.stack(self.last_hiddens, dim=0)
            H_n = H / torch.sqrt((H * H).sum(dim=-1, keepdim=True) + 1e-12)
            sim = torch.abs(torch.einsum("ibh,jbh->ijb", H_n, H_n)).mean(dim=-1)
            rep = sim[self._triu_i, self._triu_j].mean()
        else:
            rep = torch.zeros((), device=frob.device, dtype=frob.dtype)
        return 0.5 * frob + 0.5 * rep


class CrossavorModel(nn.Module):
    """
    Crossavor three-branch multimodal taste peptide predictor:
      - Branch 1: ESM-2 35M peptide sequence embeddings
      - Branch 2: ChemBERTa-77M-MTR SMILES embeddings (10-view Tyche TTA)
      - Branch 3: Rich104 physicochemical descriptors with periodic numerical embeddings
      - Length-conditioned modality gate (`use_length_gate`) and optional per-taste skip (`use_plr_skip`)
    """

    def __init__(
        self,
        config: Dict[str, Any],
        pep_dim: int = 480,
        mol_dim: int = 384,
        bio_dim: int = 104,
        len_dim: int = 4,
    ):
        super().__init__()
        self.config = dict(config)
        self.use_pep = bool(config.get("use_pep", True))
        self.use_mol = bool(config.get("use_mol", True))
        self.use_bio = bool(config.get("use_bio", True))
        assert self.use_pep or self.use_mol or self.use_bio, "At least one modality must be enabled!"

        self.fusion_mode = str(config.get("fusion_mode", "concat"))
        assert self.fusion_mode in FUSION_MODES, f"Unknown fusion_mode: {self.fusion_mode}"
        self.tyche_mode = str(config.get("tyche_mode", "canonical"))
        self.lora_mode = str(config.get("lora_mode", "none"))
        self.lora_rank = int(config.get("lora_rank", 4))

        self.use_plr = bool(config.get("use_plr", True))
        self.use_length_gate = bool(config.get("use_length_gate", True))
        self.use_plr_skip = bool(config.get("use_plr_skip", False)) and self.use_bio
        self.use_ple = bool(config.get("use_ple", False))

        self.use_pep_lora = self.use_pep and self.lora_mode == "pep_and_mol"
        self.use_mol_lora = self.use_mol and self.lora_mode in ("mol_only", "pep_and_mol")
        self.uses_tokens = (self.fusion_mode == "cross_attn")

        proj_dim = int(config.get("proj_dim", 192))
        self.proj_dim = proj_dim
        bio_embed_dim = int(config.get("bio_embed_dim", 96))
        trunk_dim = int(config.get("trunk_dim", 384))
        head_hidden_raw = config.get("head_hidden_dim", None)
        head_hidden_dim = int(head_hidden_raw) if head_hidden_raw is not None else None

        dropout = float(config.get("dropout", 0.22))
        bio_dropout = float(config.get("bio_dropout", 0.25))
        trunk_dropout = float(config.get("trunk_dropout", dropout))
        head_dropout = float(config.get("head_dropout", dropout))
        input_norm = str(config.get("input_norm", "layernorm"))
        plr_n_freq = int(config.get("plr_n_freq", 8))
        plr_sigma = float(config.get("plr_sigma", 0.25))

        self.pep_lora: Optional[PretrainedTop2LoRA] = (
            PretrainedTop2LoRA("esm2", rank=self.lora_rank, lora_dropout=0.05) if self.use_pep_lora else None
        )
        self.mol_lora: Optional[PretrainedTop2LoRA] = (
            PretrainedTop2LoRA("chemberta", rank=self.lora_rank, lora_dropout=0.05) if self.use_mol_lora else None
        )

        if self.use_mol and not self.uses_tokens and not self.use_mol_lora:
            self.tyche_pooler: Optional[TycheMolecularPooler] = TycheMolecularPooler(mol_dim, mode=self.tyche_mode)
        else:
            self.tyche_pooler = None

        self.proj_p = ModalityProjector(pep_dim, proj_dim, dropout=dropout, input_norm=input_norm) if self.use_pep else None
        self.proj_m = ModalityProjector(mol_dim, proj_dim, dropout=dropout, input_norm=input_norm) if self.use_mol else None

        if self.use_bio:
            if self.use_plr:
                self.proj_bio: Optional[nn.Module] = PeriodicNumericalEncoder(
                    bio_dim,
                    out_dim=bio_embed_dim,
                    n_freq=plr_n_freq,
                    sigma=plr_sigma,
                    dropout=max(bio_dropout, 0.15),
                )
            else:
                self.proj_bio = ModalityProjector(bio_dim, bio_embed_dim, dropout=bio_dropout, input_norm="layernorm")
        else:
            self.proj_bio = None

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
                attn_heads = int(config.get("attn_heads", 4))
                self.fusion_module = TokenCrossAttentionFusion(proj_dim, num_heads=attn_heads, dropout=dropout)
                pm_dim = self.fusion_module.out_dim
            else:
                raise ValueError(f"Unsupported fusion_mode: {self.fusion_mode}")
        else:
            pm_dim = (proj_dim if self.use_pep else 0) + (proj_dim if self.use_mol else 0)

        # Length-conditioned 3-branch modality gate (zero-initialized -> 2*sigmoid(0) == 1.0)
        if self.use_length_gate and self.use_pep and self.use_mol and self.use_bio:
            self.len_gate: Optional[nn.Module] = nn.Sequential(
                nn.Linear(len_dim, 16),
                nn.GELU(),
                nn.Linear(16, 3),
            )
            nn.init.zeros_(self.len_gate[2].weight)  # type: ignore[arg-type]
            nn.init.zeros_(self.len_gate[2].bias)    # type: ignore[arg-type]
        else:
            self.len_gate = None

        shared_dim = pm_dim + (bio_embed_dim if self.use_bio else 0)
        self.trunk = nn.Sequential(
            nn.Linear(shared_dim, trunk_dim),
            nn.LayerNorm(trunk_dim),
            nn.GELU(),
            nn.Dropout(trunk_dropout),
        )

        if self.use_ple:
            ple_mid = max(64, trunk_dim // 4)
            self.taste_experts: Optional[nn.ModuleList] = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(shared_dim, ple_mid),
                    nn.LayerNorm(ple_mid),
                    nn.GELU(),
                    nn.Dropout(trunk_dropout),
                    nn.Linear(ple_mid, trunk_dim),
                    nn.LayerNorm(trunk_dim),
                    nn.GELU(),
                )
                for _ in range(5)
            ])
            self.ple_gates: Optional[nn.ModuleList] = nn.ModuleList([nn.Linear(shared_dim, 2) for _ in range(5)])
            for g in self.ple_gates:
                nn.init.zeros_(g.weight)
                g.bias.data.copy_(torch.tensor([0.6, 0.0]))
        else:
            self.taste_experts = None
            self.ple_gates = None

        head_in_dim = trunk_dim + (bio_embed_dim if self.use_plr_skip else 0)
        if self.use_plr_skip:
            self.plr_skip_gates: Optional[nn.Parameter] = nn.Parameter(torch.full((5, bio_embed_dim), 0.35))
        else:
            self.plr_skip_gates = None

        self.shared_heads = SharedOrthogonalHeads(
            head_in_dim, hidden_dim=head_hidden_dim, dropout=head_dropout
        )
        self.last_shared_z: Optional[torch.Tensor] = None
        self.last_len_gates: Optional[torch.Tensor] = None

    def lora_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        if self.pep_lora is not None:
            params.extend(self.pep_lora.lora_parameters())
        if self.mol_lora is not None:
            params.extend(self.mol_lora.lora_parameters())
        return params

    def non_lora_trainable_parameters(self) -> List[nn.Parameter]:
        lora_ids = {id(p) for p in self.lora_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in lora_ids]

    def forward(
        self,
        pep_emb: Optional[torch.Tensor] = None,
        mol_emb: Optional[torch.Tensor] = None,
        bio16_emb: Optional[torch.Tensor] = None,
        mol_tyche_emb: Optional[torch.Tensor] = None,
        pep_tokens: Optional[torch.Tensor] = None,
        pep_mask: Optional[torch.Tensor] = None,
        mol_tokens: Optional[torch.Tensor] = None,
        mol_mask: Optional[torch.Tensor] = None,
        pep_prefix: Optional[torch.Tensor] = None,
        mol_prefix: Optional[torch.Tensor] = None,
        len_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.pep_lora is not None:
            assert pep_prefix is not None and pep_mask is not None
            pep_tokens, pep_mask, pep_emb = self.pep_lora(pep_prefix, pep_mask)
        if self.mol_lora is not None:
            assert mol_prefix is not None and mol_mask is not None
            mol_tokens, mol_mask, mol_emb = self.mol_lora(mol_prefix, mol_mask)

        if self.use_pep and self.use_mol and self.fusion_mode == "cross_attn":
            assert pep_tokens is not None and pep_mask is not None
            assert mol_tokens is not None and mol_mask is not None
            assert self.proj_p is not None and self.proj_m is not None and isinstance(self.fusion_module, TokenCrossAttentionFusion)
            p_raw, pm = TokenCrossAttentionFusion._trim_and_guard(pep_tokens.float(), pep_mask)
            m_raw, mm = TokenCrossAttentionFusion._trim_and_guard(mol_tokens.float(), mol_mask)
            p_tok = self.proj_p(p_raw) * pm.unsqueeze(-1).to(p_raw.dtype)
            m_tok = self.proj_m(m_raw) * mm.unsqueeze(-1).to(m_raw.dtype)
            fused_pm: Optional[torch.Tensor] = self.fusion_module(p_tok, pm, m_tok, mm)
        else:
            p0 = self.proj_p(pep_emb) if (self.proj_p is not None and pep_emb is not None) else None
            if self.proj_m is not None and mol_emb is not None:
                m_in = self.tyche_pooler(mol_emb, mol_tyche_emb) if self.tyche_pooler is not None else mol_emb
                m0 = self.proj_m(m_in)
            else:
                m0 = None

            if p0 is not None and m0 is not None:
                if self.fusion_mode == "concat" or self.fusion_module is None:
                    fused_pm = torch.cat([p0, m0], dim=-1)
                else:
                    fused_pm = self.fusion_module(p0, m0)
            else:
                parts = [x for x in (p0, m0) if x is not None]
                fused_pm = torch.cat(parts, dim=-1) if parts else None

        b0 = self.proj_bio(bio16_emb) if (self.proj_bio is not None and bio16_emb is not None) else None
        b0_for_trunk = b0

        if self.len_gate is not None and len_feat is not None and fused_pm is not None and b0_for_trunk is not None:
            gates = 2.0 * torch.sigmoid(self.len_gate(len_feat))
            self.last_len_gates = gates
            d = self.proj_dim
            if fused_pm.size(-1) == 2 * d:
                fused_pm = torch.cat([fused_pm[:, :d] * gates[:, 0:1], fused_pm[:, d:] * gates[:, 1:2]], dim=-1)
            elif fused_pm.size(-1) == 3 * d:
                g_inter = 0.5 * (gates[:, 0:1] + gates[:, 1:2])
                fused_pm = torch.cat([
                    fused_pm[:, :d] * gates[:, 0:1],
                    fused_pm[:, d:2 * d] * gates[:, 1:2],
                    fused_pm[:, 2 * d:] * g_inter,
                ], dim=-1)
            b0_for_trunk = b0_for_trunk * gates[:, 2:3]
        else:
            self.last_len_gates = None

        z_in = torch.cat([x for x in (fused_pm, b0_for_trunk) if x is not None], dim=-1)
        z_shared = self.trunk(z_in)
        self.last_shared_z = z_shared

        if self.use_ple or self.use_plr_skip:
            z_per_taste = []
            for j in range(5):
                if self.use_ple and self.taste_experts is not None and self.ple_gates is not None:
                    z_spec = self.taste_experts[j](z_in)
                    gw = torch.softmax(self.ple_gates[j](z_in), dim=-1)
                    zj = gw[:, 0:1] * z_shared + gw[:, 1:2] * z_spec
                else:
                    zj = z_shared
                if self.use_plr_skip and self.plr_skip_gates is not None and b0 is not None:
                    zj = torch.cat([zj, b0 * torch.sigmoid(self.plr_skip_gates[j]).unsqueeze(0)], dim=-1)
                z_per_taste.append(zj)
            return self.shared_heads(z_per_taste)

        return self.shared_heads(z_shared)

    def get_ortho_loss(self) -> torch.Tensor:
        return self.shared_heads.get_ortho_loss()


class CalibratedMultiTasteLoss(nn.Module):
    """
    Numerically stable multilabel taste loss supporting:
      - `la_bce`: per-taste logit-adjusted BCE (`la_tau_vec` of length 5 or scalar `la_tau`)
      - `bce_pw`: BCEWithLogitsLoss with fractional pos_weight (neg/pos)^pw_power
      - `asl_selective` / `asl_uniform`: asymmetric loss options
      - Per-taste task weights (`taste_weights`) and one-sided negative label smoothing (`neg_smooth`)
      - Sigmoid-weighted pairwise surrogate-AUPRC ranking loss (`rank_lambda`, `rank_beta`)
      - Optional differentiable Soft-MCC auxiliary loss (`soft_mcc_lambda`)
    """

    def __init__(
        self,
        loss_type: str = "la_bce",
        pos_counts: Optional[torch.Tensor] = None,
        n_samples: int = 758,
        pw_power: float = 0.0,
        la_tau: float = 0.7,
        la_tau_vec: Optional[List[float]] = None,
        gamma_neg: float = 1.6,
        clip_margin: float = 0.05,
        minority_weight: float = 1.4,
        taste_weights: Optional[List[float]] = None,
        rank_lambda: float = 0.0,
        rank_beta: float = 1.5,
        neg_smooth: float = 0.0,
        soft_mcc_lambda: float = 0.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.loss_type = loss_type
        self.la_tau = float(la_tau)
        self.gamma_neg = float(gamma_neg)
        self.clip_margin = float(clip_margin)
        self.rank_lambda = float(rank_lambda)
        self.rank_beta = float(rank_beta)
        self.neg_smooth = float(neg_smooth)
        self.soft_mcc_lambda = float(soft_mcc_lambda)
        self.eps = eps

        if la_tau_vec is not None:
            assert len(la_tau_vec) == 5, f"Expected 5 la_tau_vec values, got {len(la_tau_vec)}"
            tau_t = torch.tensor([float(t) for t in la_tau_vec], dtype=torch.float32)
        else:
            tau_t = torch.full((5,), float(la_tau), dtype=torch.float32)
        self.register_buffer("la_tau_vec", tau_t)

        if taste_weights is not None:
            assert len(taste_weights) == 5
            task_w = torch.tensor([float(w) for w in taste_weights], dtype=torch.float32)
        else:
            task_w = torch.tensor([1.0, 1.0, minority_weight, minority_weight, minority_weight], dtype=torch.float32)
        task_w = task_w / task_w.mean().clamp(min=1e-8)
        self.register_buffer("task_weights", task_w)

        if pos_counts is not None:
            pos_c = pos_counts.float().clamp(min=1.0)
            neg_c = (float(n_samples) - pos_c).clamp(min=1.0)
            pi = (pos_c / float(max(1, n_samples))).clamp(min=1e-4, max=1.0 - 1e-4)
            pw = (neg_c / pos_c) ** float(pw_power) if pw_power > 0.0 else torch.ones(5, dtype=torch.float32)
            logit_adj = torch.log(pi / (1.0 - pi))
        else:
            pw = torch.ones(5, dtype=torch.float32)
            logit_adj = torch.zeros(5, dtype=torch.float32)
        self.register_buffer("pos_weight", pw)
        self.register_buffer("logit_adj", logit_adj)

        self.register_buffer("selective_gamma", torch.tensor([0.0, 0.0, gamma_neg, gamma_neg, gamma_neg], dtype=torch.float32))
        self.register_buffer("selective_clip", torch.tensor([0.0, 0.0, clip_margin, clip_margin, clip_margin], dtype=torch.float32))

    def _pairwise_ranking_loss(self, logits: torch.Tensor, hard_targets: torch.Tensor) -> torch.Tensor:
        s = logits.t()
        y_t = hard_targets.t()
        pair_mask = y_t.unsqueeze(2) * (1.0 - y_t).unsqueeze(1)
        diff = s.unsqueeze(1) - s.unsqueeze(2)
        if self.rank_beta > 0.0:
            neg_w = torch.sigmoid(s).detach().clamp(min=1e-4).pow(self.rank_beta)
            eff_mask = pair_mask * neg_w.unsqueeze(1)
        else:
            eff_mask = pair_mask
        w_sum = eff_mask.sum(dim=(1, 2))
        valid = pair_mask.sum(dim=(1, 2)) > 0.5
        taste_rank = (F.softplus(diff) * eff_mask).sum(dim=(1, 2)) / w_sum.clamp(min=1e-6)
        active_w = self.task_weights * valid.to(logits.dtype)
        return (taste_rank * active_w).sum() / self.task_weights.sum().clamp(min=1e-8)

    def _soft_mcc_loss(self, logits: torch.Tensor, hard_targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        tp = (p * hard_targets).sum(dim=0)
        tn = ((1.0 - p) * (1.0 - hard_targets)).sum(dim=0)
        fp = (p * (1.0 - hard_targets)).sum(dim=0)
        fn = ((1.0 - p) * hard_targets).sum(dim=0)
        denom = torch.sqrt(((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)).clamp(min=1e-8))
        soft_mcc = (tp * tn - fp * fn) / denom
        valid = (hard_targets.sum(dim=0) >= 1.0) & ((1.0 - hard_targets).sum(dim=0) >= 1.0)
        active_w = self.task_weights * valid.to(logits.dtype)
        return ((1.0 - soft_mcc) * active_w).sum() / self.task_weights.sum().clamp(min=1e-8)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        hard_y = targets.float()
        if self.neg_smooth > 0.0:
            y_eff = torch.where(hard_y > 0.5, torch.ones_like(hard_y), torch.full_like(hard_y, self.neg_smooth))
        else:
            y_eff = hard_y
        tw = self.task_weights[None, :]

        if self.loss_type == "la_bce":
            adj_logits = logits + (self.la_tau_vec * self.logit_adj)[None, :]
            bce = F.binary_cross_entropy_with_logits(adj_logits, y_eff, reduction="none")
            pointwise = (bce * tw).mean()
        elif self.loss_type == "bce_pw":
            bce = F.binary_cross_entropy_with_logits(logits, y_eff, pos_weight=self.pos_weight, reduction="none")
            pointwise = (bce * tw).mean()
        else:
            probs = torch.sigmoid(logits)
            p_neg_raw = (1.0 - probs).clamp(min=self.eps, max=1.0)
            if self.loss_type == "asl_selective":
                clip_t = self.selective_clip[None, :]
                gn = self.selective_gamma[None, :]
            elif self.loss_type == "asl_uniform":
                clip_t = torch.full((1, logits.size(-1)), self.clip_margin, device=logits.device, dtype=logits.dtype)
                gn = torch.full((1, logits.size(-1)), self.gamma_neg, device=logits.device, dtype=logits.dtype)
            else:
                raise ValueError(f"Unknown loss_type: {self.loss_type}")

            p_neg = (p_neg_raw + clip_t).clamp(min=self.eps, max=1.0)
            one_minus_pneg = (1.0 - p_neg).clamp(min=1e-6)
            mod_weight = torch.where(gn > 0.0, one_minus_pneg.pow(gn), torch.ones_like(p_neg))
            log_p_pos = F.logsigmoid(logits)
            log_p_neg = torch.where(clip_t > 0.0, torch.log(p_neg), F.logsigmoid(-logits))
            loss = -y_eff * log_p_pos - (1.0 - y_eff) * mod_weight * log_p_neg
            pointwise = (loss * tw).mean()

        total = pointwise
        if self.rank_lambda > 0.0:
            total = total + self.rank_lambda * self._pairwise_ranking_loss(logits, hard_y)
        if self.soft_mcc_lambda > 0.0:
            total = total + self.soft_mcc_lambda * self._soft_mcc_loss(logits, hard_y)
        return total
