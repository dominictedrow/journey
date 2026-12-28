"""Phase 10a Meta Learner cross-asset Transformer encoder (docs/components/10_meta_market.md §3.3).

Architecture (D-084):
- Input projection ``Linear(in_dim, d) + Embedding(n_asset_classes, d) -> LayerNorm(d)``
- ``layers`` (default 12) bidirectional pre-LayerNorm Transformer encoder blocks:
  - Multi-head self-attention (``heads`` default 8, ``d_head = d // heads = 32``) via
    ``F.scaled_dot_product_attention(..., is_causal=False)`` attending across the day's asset
    tokens with a padded-asset key mask (never paged KV cache).
  - 4d ReLU FFN with Kaiming-normal (``fan_in``, ``nonlinearity='relu'``) weight init on FFN
    linear layers and PyTorch default init on attention projections.
- Shared scalar head ``LayerNorm(d) -> Linear(d, 1)`` producing one raw score ``s`` per asset.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from qt.common.config import MetaModelCfg


def _make_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"unsupported meta activation {name!r}; expected 'relu' or 'gelu'")


class MetaEncoderBlock(nn.Module):
    """Pre-LayerNorm bidirectional self-attention + 4d FFN block over asset tokens."""

    def __init__(
        self,
        d: int,
        heads: int,
        activation: str = "relu",
        dropout: float = 0.1,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        self.d = int(d)
        self.heads = int(heads)
        self.d_head = self.d // self.heads
        self.dropout = float(dropout)
        self.n_layers = int(n_layers)

        # Attention projections keep PyTorch default init; out_proj is scaled by
        # 1 / sqrt(2 * n_layers) for stable deep-residual gradients (Wave 4).
        self.norm1 = nn.LayerNorm(self.d)
        self.qkv = nn.Linear(self.d, 3 * self.d)
        self.out_proj = nn.Linear(self.d, self.d)
        self.attn_drop = nn.Dropout(self.dropout)

        # 4d ReLU/GELU FFN with Kaiming-normal init (D-084 Q6) + residual scaling on fc2.
        self.norm2 = nn.LayerNorm(self.d)
        self.fc1 = nn.Linear(self.d, 4 * self.d)
        self.act = _make_activation(activation)
        self.ffn_drop1 = nn.Dropout(self.dropout)
        self.fc2 = nn.Linear(4 * self.d, self.d)
        self.ffn_drop2 = nn.Dropout(self.dropout)

        self._init_ffn()

    def _init_ffn(self) -> None:
        nn.init.kaiming_normal_(self.fc1.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.fc2.bias)
        resid_scale = 1.0 / math.sqrt(2.0 * self.n_layers)
        with torch.no_grad():
            self.out_proj.weight.mul_(resid_scale)
            self.fc2.weight.mul_(resid_scale)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        token_mask_f: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one pre-LN self-attention + FFN block.

        Parameters
        ----------
        x:
            ``(B, N, d)`` hidden representations (padded rows are zero).
        attn_mask:
            ``(B, 1, N, N)`` boolean mask where ``True`` means attend. Valid queries attend
            strictly to valid keys; padded queries attend only to themselves to prevent NaN.
        token_mask_f:
            ``(B, N, 1)`` float mask (``1.0`` for valid tokens, ``0.0`` for padded tokens).
        """
        bsz, n_tok, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, n_tok, 3, self.heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, N, H, d_head)
        q = q.transpose(1, 2)  # (B, H, N, d_head)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, n_tok, self.d)
        x = (x + self.attn_drop(self.out_proj(attn_out))) * token_mask_f

        ffn_h = self.norm2(x)
        ffn_h = self.fc2(self.ffn_drop1(self.act(self.fc1(ffn_h))))
        x = (x + self.ffn_drop2(ffn_h)) * token_mask_f
        return x


class MetaLearner(nn.Module):
    """Cross-asset bidirectional Transformer producing one raw score ``s`` per asset token."""

    def __init__(
        self,
        in_dim: int,
        cfg: MetaModelCfg,
        n_asset_classes: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        if n_asset_classes < 1:
            raise ValueError(f"n_asset_classes must be >= 1, got {n_asset_classes}")

        self.in_dim = int(in_dim)
        self.cfg = cfg
        self.n_asset_classes = int(n_asset_classes)
        self.dropout = float(dropout)

        self.in_proj = nn.Linear(self.in_dim, cfg.d)
        self.class_emb = nn.Embedding(self.n_asset_classes, cfg.d)
        self.in_norm = nn.LayerNorm(cfg.d)
        self.in_drop = nn.Dropout(self.dropout)

        self.blocks = nn.ModuleList(
            [
                MetaEncoderBlock(
                    d=cfg.d,
                    heads=cfg.heads,
                    activation=cfg.activation,
                    dropout=self.dropout,
                    n_layers=cfg.layers,
                )
                for _ in range(cfg.layers)
            ]
        )

        self.head_norm = nn.LayerNorm(cfg.d)
        self.head = nn.Linear(cfg.d, 1)

    @staticmethod
    def _build_attn_mask(mask: torch.Tensor) -> torch.Tensor:
        """Build ``(B, 1, N, N)`` boolean SDPA mask that isolates padded rows without NaNs.

        Valid query ``i`` attends exclusively to valid keys ``j`` (``mask[b, j] == True``).
        Padded query ``i`` attends only to itself (``j == i``) so softmax stays finite even if
        an entire batch row is padded.
        """
        bsz, n_tok = mask.shape
        key_valid = mask[:, None, None, :].expand(bsz, 1, n_tok, n_tok)
        eye = torch.eye(n_tok, dtype=torch.bool, device=mask.device)[None, None, :, :]
        pad_query = ~mask[:, None, :, None]
        return torch.where(pad_query, eye, key_valid)

    def forward(
        self,
        x: torch.Tensor,
        asset_class: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-asset raw scores ``s`` of shape ``(B, N_max)``.

        Padded positions (``mask == False``) are sanitized before input projection and zeroed
        out at every layer so valid asset scores are 100% invariant to padded token values.
        """
        if x.ndim != 3:
            raise ValueError(f"expected x with shape (B, N, F), got {tuple(x.shape)}")
        if asset_class.shape != x.shape[:2]:
            raise ValueError(
                f"asset_class shape {tuple(asset_class.shape)} != x[:2] {tuple(x.shape[:2])}"
            )
        if mask.shape != x.shape[:2]:
            raise ValueError(f"mask shape {tuple(mask.shape)} != x[:2] {tuple(x.shape[:2])}")

        valid = mask.to(dtype=torch.bool)
        # Sanitize padded positions BEFORE any linear/embedding op so extreme/NaN padded values
        # can never leak into forward activations or backward gradients.
        x_clean = torch.where(valid.unsqueeze(-1), x, torch.zeros_like(x))
        cls_clean = torch.where(
            valid,
            asset_class.to(dtype=torch.long).clamp(0, self.n_asset_classes - 1),
            torch.zeros_like(asset_class, dtype=torch.long),
        )
        token_mask_f = valid.unsqueeze(-1).to(dtype=x_clean.dtype)

        h = self.in_proj(x_clean) + self.class_emb(cls_clean)
        h = self.in_drop(self.in_norm(h)) * token_mask_f

        # Single-day batches (B == 1) have no cross-row padding, so attn_mask=None unlocks
        # FlashAttention with zero (1, 1, N, N) mask allocation.
        attn_mask = None if x.shape[0] == 1 else self._build_attn_mask(valid)
        for block in self.blocks:
            h = block(h, attn_mask, token_mask_f)

        scores = self.head(self.head_norm(h)).squeeze(-1)
        return scores * valid.to(dtype=scores.dtype)


def masked_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    delta: float = 0.5,
) -> torch.Tensor:
    """Huber loss averaged over valid labeled tokens only; returns zero with grad if none."""
    mask = valid_mask.to(dtype=torch.bool) & torch.isfinite(target)
    pred_safe = torch.where(mask, pred, torch.zeros_like(pred))
    target_safe = torch.where(mask, target, torch.zeros_like(target))
    elem = F.huber_loss(pred_safe, target_safe, reduction="none", delta=float(delta))
    m = mask.to(dtype=elem.dtype)
    return (elem * m).sum() / m.sum().clamp_min(1.0)


def cross_sectional_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    kind: str = "listnet",
    temperature: float = 1.0,
) -> torch.Tensor:
    """Per-day cross-sectional ranking loss across valid assets (``>= 2`` assets/day).

    Computes in float32 for numerical stability under bf16 autocast:
    - ``"listnet"``: cross-entropy between ``softmax(target / T)`` and ``log_softmax(pred / T)``
      over each day's valid asset cross-section.
    - ``"corr"``: ``1 - Pearson(pred, target)`` per day (differentiable IC proxy).
    Returns a zero tensor attached to ``pred`` if no day has ``>= 2`` valid assets.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if kind not in ("listnet", "corr"):
        raise ValueError(f"unsupported rank_loss_type {kind!r}; expected 'listnet' or 'corr'")

    mask = valid_mask.to(dtype=torch.bool) & torch.isfinite(target)
    counts = mask.sum(dim=-1)  # (B,)
    valid_days = counts >= 2  # (B,)
    valid_days_f = valid_days.to(dtype=torch.float32)
    day_denom = valid_days_f.sum().clamp_min(1.0)

    p = pred.float()
    y = target.float()
    day_ok = valid_days.unsqueeze(-1)
    m = mask & day_ok

    if kind == "listnet":
        neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=p.device)
        inv_t = 1.0 / float(temperature)
        y_safe = torch.where(m, y * inv_t, torch.zeros_like(y))
        p_safe = torch.where(m, p * inv_t, torch.zeros_like(p))
        y_masked = torch.where(day_ok, torch.where(m, y_safe, neg_inf), torch.zeros_like(y))
        p_masked = torch.where(day_ok, torch.where(m, p_safe, neg_inf), torch.zeros_like(p))
        q = torch.softmax(y_masked, dim=-1)
        log_p = torch.log_softmax(p_masked, dim=-1)
        q_safe = torch.where(m, q, torch.zeros_like(q))
        log_p_safe = torch.where(m, log_p, torch.zeros_like(log_p))
        ce = -(q_safe * log_p_safe).sum(dim=-1)
        return (ce * valid_days_f).sum() / day_denom

    mf = m.to(dtype=torch.float32)
    cnt = mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
    p_zero = torch.where(m, p, torch.zeros_like(p))
    y_zero = torch.where(m, y, torch.zeros_like(y))
    p_mean = p_zero.sum(dim=-1, keepdim=True) / cnt
    y_mean = y_zero.sum(dim=-1, keepdim=True) / cnt
    dp = torch.where(m, p - p_mean, torch.zeros_like(p))
    dy = torch.where(m, y - y_mean, torch.zeros_like(y))
    cov = (dp * dy).sum(dim=-1)
    p_std = torch.sqrt((dp * dp).sum(dim=-1) + 1e-8)
    y_std = torch.sqrt((dy * dy).sum(dim=-1) + 1e-8)
    corr = (cov / (p_std * y_std)).clamp(-1.0, 1.0)
    return ((1.0 - corr) * valid_days_f).sum() / day_denom


def meta_composite_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    huber_delta: float = 0.5,
    rank_loss_weight: float = 0.0,
    rank_loss_type: str = "listnet",
    rank_temperature: float = 1.0,
) -> torch.Tensor:
    """Combined masked Huber + optional cross-sectional ranking loss for ``MetaLearner``."""
    huber = masked_huber_loss(pred, target, valid_mask, delta=huber_delta)
    if rank_loss_weight <= 0.0:
        return huber
    rank = cross_sectional_rank_loss(
        pred,
        target,
        valid_mask,
        kind=rank_loss_type,
        temperature=rank_temperature,
    )
    return huber + float(rank_loss_weight) * rank
