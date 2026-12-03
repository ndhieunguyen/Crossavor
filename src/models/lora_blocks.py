"""
src/models/lora_blocks.py
Cached-Prefix Top-2-Layer LoRA Blocks for ESM-2 35M and ChemBERTa-77M-MTR

Wraps the top two pretrained transformer blocks of:
  - ESM-2 35M (`facebook/esm2_t12_35M_UR50D`: layers 10-11 + final LayerNorm)
  - ChemBERTa-77M-MTR (`DeepChem/ChemBERTa-77M-MTR`: layers 1-2 of 3)

Pretrained weights are cached once per process on CPU and copied per fold with
frozen base projections and trainable LoRA A/B adapters on Q/K/V/O attention
layers. Because `lora_B` is zero-initialized and base blocks stay in eval mode,
step-0 outputs match the pretrained unpooled tokens.
"""

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel

_TEMPLATE_CACHE: Dict[str, Dict[str, nn.Module]] = {}


def _load_hf_model(model_name: str) -> nn.Module:
    try:
        return AutoModel.from_pretrained(model_name, local_files_only=True).eval()
    except Exception:
        return AutoModel.from_pretrained(model_name).eval()


def _get_top2_template(kind: str) -> Dict[str, nn.Module]:
    """Load and cache immutable CPU copies of the pretrained top-2 layers once per process."""
    if kind in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[kind]

    if kind == "esm2":
        with torch.random.fork_rng(devices=[]):
            full = _load_hf_model("facebook/esm2_t12_35M_UR50D")
        layers = nn.ModuleList([copy.deepcopy(full.encoder.layer[10]), copy.deepcopy(full.encoder.layer[11])])
        post_ln = copy.deepcopy(full.encoder.emb_layer_norm_after)
        del full
        for p in layers.parameters():
            p.requires_grad = False
        for p in post_ln.parameters():
            p.requires_grad = False
        _TEMPLATE_CACHE[kind] = {"layers": layers.eval(), "post_ln": post_ln.eval()}
    elif kind == "chemberta":
        with torch.random.fork_rng(devices=[]):
            full = _load_hf_model("DeepChem/ChemBERTa-77M-MTR")
        layers = nn.ModuleList([copy.deepcopy(full.encoder.layer[1]), copy.deepcopy(full.encoder.layer[2])])
        del full
        for p in layers.parameters():
            p.requires_grad = False
        _TEMPLATE_CACHE[kind] = {"layers": layers.eval()}
    else:
        raise ValueError(f"Unsupported LoRA top-2 backbone kind: {kind}")

    return _TEMPLATE_CACHE[kind]


class LoRALinear(nn.Module):
    """Drop-in LoRA adapter wrapping a frozen nn.Linear: y = base(x) + (alpha / r) * B(A(drop(x)))."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: Optional[float] = None, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else 2.0 * self.rank)
        self.scaling = self.alpha / float(self.rank)
        self.lora_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_B = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_B(self.lora_A(self.lora_drop(x))) * self.scaling


def _inject_lora_attention(layer: nn.Module, rank: int, dropout: float) -> None:
    """Wrap Q, K, V, and attention-output dense projections with LoRALinear."""
    attn_self = layer.attention.self
    attn_self.query = LoRALinear(attn_self.query, rank=rank, dropout=dropout)
    attn_self.key = LoRALinear(attn_self.key, rank=rank, dropout=dropout)
    attn_self.value = LoRALinear(attn_self.value, rank=rank, dropout=dropout)
    layer.attention.output.dense = LoRALinear(layer.attention.output.dense, rank=rank, dropout=dropout)


class PretrainedTop2LoRA(nn.Module):
    """
    Runs the exact pretrained top-2 Transformer layers with LoRA adapters on cached
    frozen-prefix hidden states, dynamically trimming each mini-batch to max active length.
    Returns (adapted_tokens, trimmed_mask, masked_mean_pooled).
    """

    def __init__(self, kind: str, rank: int = 4, lora_dropout: float = 0.05):
        super().__init__()
        self.kind = kind
        self.rank = int(rank)
        tpl = _get_top2_template(kind)
        self.layers = copy.deepcopy(tpl["layers"])
        self.post_ln: Optional[nn.Module] = copy.deepcopy(tpl["post_ln"]) if "post_ln" in tpl else None

        for p in self.layers.parameters():
            p.requires_grad = False
        if self.post_ln is not None:
            for p in self.post_ln.parameters():
                p.requires_grad = False

        for layer in self.layers:
            _inject_lora_attention(layer, rank=self.rank, dropout=lora_dropout)

        # Keep base transformer dropouts deterministic in eval mode; only LoRA dropout toggles with train()
        self._set_base_eval()

    def _set_base_eval(self) -> None:
        self.layers.eval()
        if self.post_ln is not None:
            self.post_ln.eval()
        for mod in self.layers.modules():
            if isinstance(mod, LoRALinear):
                mod.lora_drop.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        self._set_base_eval()
        return self

    def lora_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def forward(
        self,
        prefix_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_cols = attention_mask.bool().any(dim=0)
        nz = torch.nonzero(valid_cols, as_tuple=False)
        max_l = int(nz[-1].item()) + 1 if nz.numel() > 0 else 1

        h = prefix_tokens[:, :max_l, :].float()
        m = attention_mask[:, :max_l]
        # Guard against degenerate all-zero mask rows
        row_has_tok = m.bool().any(dim=1)
        if not bool(row_has_tok.all()):
            m = m.clone()
            m[~row_has_tok, 0] = 1

        ext_mask = (1.0 - m[:, None, None, :].to(h.dtype)) * torch.finfo(h.dtype).min
        for layer in self.layers:
            h = layer(h, attention_mask=ext_mask)[0]
        if self.post_ln is not None:
            h = self.post_ln(h)

        m_f = m.unsqueeze(-1).to(h.dtype)
        h = h * m_f
        pooled = h.sum(dim=1) / m_f.sum(dim=1).clamp(min=1e-8)
        return h, m, pooled
