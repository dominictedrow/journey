"""Standalone Stage B3 price-modification MLP (decoupled from LLM weights).

Predicts per-(asset, feature) and per-market-feature standardized next-session deltas ``Δ``
from raw feature panels, NaN validity masks, per-asset mention flags, and fixed-width
encoded ``article_digest`` vectors.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from qt.common.config import DeltaMlpCfg


def _make_activation(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    raise ValueError(f"unsupported activation {name!r}; expected silu|gelu|relu")


def _build_mlp_blocks(
    in_dim: int,
    hidden: int,
    layers: int,
    activation: str,
    dropout: float,
) -> nn.Sequential:
    mods: list[nn.Module] = []
    cur = in_dim
    for _ in range(layers):
        mods.append(nn.Linear(cur, hidden))
        mods.append(nn.LayerNorm(hidden))
        mods.append(_make_activation(activation))
        mods.append(nn.Dropout(dropout))
        cur = hidden
    return nn.Sequential(*mods)


class DeltaMlpOutput(NamedTuple):
    """Predicted clipped deltas for asset and market features."""

    asset_delta: Tensor   # (B, A, Fa) in [-delta_clip, +delta_clip]
    market_delta: Tensor  # (B, Fm)    in [-delta_clip, +delta_clip]


class DeltaMlp(nn.Module):
    """Per-asset factorized MLP + market MLP decoupled from LLM weights."""

    def __init__(
        self,
        n_asset_features: int,
        n_market_features: int,
        digest_in_dim: int,
        cfg: DeltaMlpCfg,
        *,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_asset_features = int(n_asset_features)
        self.n_market_features = int(n_market_features)
        self.digest_in_dim = int(digest_in_dim)
        self.cfg = cfg
        self.delta_clip = float(cfg.delta_clip)

        # Small projection from raw digest encoding to digest_dim
        self.digest_proj = nn.Sequential(
            nn.Linear(self.digest_in_dim, cfg.digest_dim),
            nn.LayerNorm(cfg.digest_dim),
            _make_activation(cfg.activation),
        )

        # Asset head: [asset_raw_i (Fa), asset_mask_i (Fa), market_raw (Fm),
        #              is_mentioned_i (1), digest_emb (digest_dim)]
        asset_in_dim = 2 * self.n_asset_features + self.n_market_features + 1 + cfg.digest_dim
        self.asset_trunk = _build_mlp_blocks(
            asset_in_dim,
            cfg.hidden,
            cfg.layers,
            cfg.activation,
            dropout,
        )
        self.asset_out = (
            nn.Linear(cfg.hidden, self.n_asset_features) if self.n_asset_features > 0 else None
        )

        # Market head: [market_raw (Fm), market_mask (Fm), digest_emb (digest_dim)]
        market_in_dim = 2 * self.n_market_features + cfg.digest_dim
        self.market_trunk = _build_mlp_blocks(
            market_in_dim,
            cfg.hidden,
            cfg.layers,
            cfg.activation,
            dropout,
        )
        self.market_out = (
            nn.Linear(cfg.hidden, self.n_market_features) if self.n_market_features > 0 else None
        )

    def forward(
        self,
        asset_raw: Tensor,
        market_raw: Tensor,
        is_mentioned: Tensor,
        digest_vec: Tensor,
    ) -> DeltaMlpOutput:
        """Compute per-asset and per-market clipped feature deltas.

        Args:
            asset_raw: ``(B, A, Fa)`` standardized asset features (may contain NaNs).
            market_raw: ``(B, Fm)`` standardized market features (may contain NaNs).
            is_mentioned: ``(B, A)`` bool or float indicator of mentioned assets.
            digest_vec: ``(B, D_dig)`` fixed-width encoded article digest.
        """
        b, n_a, _ = asset_raw.shape
        dtype = digest_vec.dtype

        asset_fin = torch.isfinite(asset_raw)
        asset_mask = asset_fin.to(dtype)
        asset_clean = torch.where(asset_fin, asset_raw.to(dtype), torch.zeros_like(asset_mask))

        market_fin = torch.isfinite(market_raw)
        market_mask = market_fin.to(dtype)
        market_clean = torch.where(market_fin, market_raw.to(dtype), torch.zeros_like(market_mask))

        dig_clean = torch.where(
            torch.isfinite(digest_vec), digest_vec, torch.zeros_like(digest_vec)
        )
        digest_emb = self.digest_proj(dig_clean)  # (B, digest_dim)

        # Asset head (factorized over assets A)
        if self.asset_out is not None and n_a > 0:
            mkt_exp = market_clean.unsqueeze(1).expand(b, n_a, self.n_market_features)
            dig_exp = digest_emb.unsqueeze(1).expand(b, n_a, self.cfg.digest_dim)
            ment = is_mentioned.to(dtype).unsqueeze(-1)  # (B, A, 1)
            a_in = torch.cat([asset_clean, asset_mask, mkt_exp, ment, dig_exp], dim=-1)
            a_h = self.asset_trunk(a_in)
            pred_a = self.delta_clip * torch.tanh(self.asset_out(a_h))
        else:
            pred_a = digest_emb.new_zeros((b, n_a, self.n_asset_features))

        # Market head
        if self.market_out is not None:
            m_in = torch.cat([market_clean, market_mask, digest_emb], dim=-1)
            m_h = self.market_trunk(m_in)
            pred_m = self.delta_clip * torch.tanh(self.market_out(m_h))
        else:
            pred_m = digest_emb.new_zeros((b, self.n_market_features))

        return DeltaMlpOutput(asset_delta=pred_a, market_delta=pred_m)


def _masked_huber(pred: Tensor, target: Tensor, huber_delta: float) -> Tensor:
    pred_f = pred.float()
    valid = torch.isfinite(target)
    safe_pred = torch.where(valid, pred_f, torch.zeros_like(pred_f))
    safe_target = torch.where(valid, target.float(), torch.zeros_like(pred_f))
    elem = F.huber_loss(safe_pred, safe_target, reduction="none", delta=huber_delta)
    valid_f = valid.to(dtype=pred_f.dtype)
    return (elem * valid_f).sum() / valid_f.sum().clamp_min(1.0)


def delta_mlp_loss(
    pred_a: Tensor,
    pred_m: Tensor,
    target_a: Tensor,
    target_m: Tensor,
    huber_delta: float = 0.1,
) -> Tensor:
    """Masked Huber loss over finite asset and market Δ targets (returns 0 if none valid)."""
    loss_a = _masked_huber(pred_a, target_a, huber_delta)
    loss_m = _masked_huber(pred_m, target_m, huber_delta)
    return loss_a + loss_m
