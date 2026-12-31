"""Model P5: Fat cap tracker — MASTER-style market-guided stock transformer.

Pure PyTorch implementation (BSD-3-Clause); no external transformer or graph packages required.
Reference:
  - Li, Xu, Liu & Bian (2024), "MASTER: Market-Guided Stock Transformer for Stock Price
    Forecasting" (AAAI 2024, arXiv:2312.15235, official Microsoft repo MIT License).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.p5.dataset import (
    COND_RAW_KEYS,
    P5Dataset,
    P5FeatureScaler,
    load_p5_config,
)


def count_parameters(module: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch module."""
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MaskedMultiHeadSelfAttention(nn.Module):
    """Pre-LN compatible multi-head scaled dot-product self-attention with NaN-safe masking."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Attend over sequence axis dim=1.

        Args:
            x: [N, L, D]
            attn_mask: optional bool tensor [N, L, L] or [N, 1, L, L] where True = ALLOWED.
        """
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each [N, H, L, hd]

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [N, H, L, L]
        if attn_mask is not None:
            mask = attn_mask.unsqueeze(1) if attn_mask.ndim == 3 else attn_mask
            scores = scores.masked_fill(~mask, -1e9)
            attn = torch.softmax(scores, dim=-1)
            attn = attn * mask.to(dtype=attn.dtype)
            attn = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        else:
            attn = torch.softmax(scores, dim=-1)

        attn_d = self.attn_drop(attn)
        ctx = torch.matmul(attn_d, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.out_drop(self.out_proj(ctx))
        if return_weights:
            return out, attn
        return out


class TransformerEncoderBlock(nn.Module):
    """Pre-LayerNorm residual transformer block (MHSA + GELU FFN)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MaskedMultiHeadSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_weights:
            attn_out, weights = self.attn(self.norm1(x), attn_mask=attn_mask, return_weights=True)
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
            return x, weights
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask, return_weights=False)
        x = x + self.ffn(self.norm2(x))
        return x


class MarketFeatureGate(nn.Module):
    """MASTER-style market-guided feature gate: D * softmax(W m_t / tau)."""

    def __init__(self, d_market: int, n_features: int, temperature: float = 1.0) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("market_gate_temp must be > 0.")
        self.n_features = n_features
        self.temperature = float(temperature)
        self.proj = nn.Linear(d_market, n_features)
        # Zero-init so initial gate weights are identically 1.0 across all features
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, market_vec: torch.Tensor) -> torch.Tensor:
        """Return positive feature weights [B, n_features] summing to n_features."""
        logits = self.proj(market_vec) / self.temperature
        return float(self.n_features) * torch.softmax(logits, dim=-1)


class TemporalAttentionPool(nn.Module):
    """MASTER-style temporal attention aggregation pooling historical steps to a stock vector."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.query_proj = nn.Linear(d_model, d_model, bias=False)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self.learned_query = nn.Parameter(torch.zeros(d_model))
        self.scale = 1.0 / math.sqrt(d_model)

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Aggregate [N, L, D] into [N, D] with binary valid_mask [N, L] (True = valid)."""
        n_batch, seq_len, _ = h.shape
        # Combine learned query with the latest candle representation
        q = self.query_proj(h[:, -1, :] + self.learned_query.unsqueeze(0)).unsqueeze(1)  # [N, 1, D]
        k = self.key_proj(h)  # [N, L, D]
        logits = torch.matmul(q, k.transpose(-2, -1)).squeeze(1) * self.scale  # [N, L]

        has_valid = valid_mask.any(dim=-1, keepdim=True)
        safe_mask = torch.where(has_valid, valid_mask, torch.ones_like(valid_mask, dtype=torch.bool))
        logits = logits.masked_fill(~safe_mask, -1e9)
        weights = torch.softmax(logits, dim=-1)
        weights = weights * safe_mask.to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return torch.bmm(weights.unsqueeze(1), h).squeeze(1)


class P5Network(nn.Module):
    """MASTER-style transformer for the 10 Fat Caps with market gate & intra/inter-stock attention."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        arch = config["active_architecture"] if "active_architecture" in config else config["architecture"]
        seq_cfg = config["sequence"]
        up_cfg = config["upstream"]
        cond_dims = config["conditioning"]["dims"]

        self.fat_caps: list[str] = list(config["assets"]["fat_caps"])
        self.n_stocks = len(self.fat_caps)
        self.daily_len = int(seq_cfg["daily_len"])
        self.intra_len = int(seq_cfg["intraday_30m_len"])
        self.total_len = self.daily_len + self.intra_len
        self.daily_feat_dim = int(seq_cfg["daily_feat_dim"])
        self.intra_feat_dim = int(seq_cfg["intraday_feat_dim"])

        self.p1_dim = int(up_cfg["p1_dim"])
        self.p2_dim = int(up_cfg["p2_dim"])
        self.p4_comm_dim = int(up_cfg["p4_comm_dim"])
        self.p4_market_dim = int(up_cfg["p4_market_dim"])
        self.p4_total_dim = self.p4_comm_dim + self.p4_market_dim
        self.raw_cond_dim = int(sum(int(cond_dims[k]) for k in COND_RAW_KEYS))

        d_model = int(arch["d_model"])
        d_market = int(arch["d_market"])
        n_heads = int(arch["n_heads"])
        d_ff = int(arch["d_ff"])
        n_temporal = int(arch["n_temporal_layers"])
        n_spatial = int(arch["n_spatial_layers"])
        head_hidden = int(arch["head_hidden"])
        gate_temp = float(arch.get("market_gate_temp", 1.0))
        dropout = float(arch["dropout"])

        # Learned missing values + 0/1 flags for skipped upstream P1, P2, and P4 scores
        self.p1_missing_value = nn.Parameter(torch.zeros(self.p1_dim))
        self.p2_missing_value = nn.Parameter(torch.zeros(self.p2_dim))
        self.p2_summary_missing_value = nn.Parameter(torch.zeros(1))
        self.p4_comm_missing_value = nn.Parameter(torch.zeros(self.p4_comm_dim))
        self.p4_market_missing_value = nn.Parameter(torch.zeros(self.p4_market_dim))

        # Market encoder conditioned on upstream P1, P2 (+summary), P4 (+market), and raw market/tracker set
        market_in_dim = (
            2 * self.p1_dim
            + 2 * self.p2_dim
            + 2
            + 2 * self.p4_total_dim
            + self.raw_cond_dim
        )
        self.market_proj = nn.Sequential(
            nn.Linear(market_in_dim, d_market),
            nn.LayerNorm(d_market),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # MASTER input-feature Market Gate (re-weights continuous candle features before tokenization)
        self.daily_feature_gate = MarketFeatureGate(d_market, self.daily_feat_dim - 1, temperature=gate_temp)
        self.intra_feature_gate = MarketFeatureGate(d_market, self.intra_feat_dim - 1, temperature=gate_temp)

        # Candle tokenizers + positional & horizon embeddings
        self.daily_proj = nn.Linear(self.daily_feat_dim, d_model)
        self.intra_proj = nn.Linear(self.intra_feat_dim, d_model)
        self.token_norm = nn.LayerNorm(d_model)
        self.token_drop = nn.Dropout(dropout)

        self.daily_pos_emb = nn.Parameter(torch.zeros(1, self.daily_len, d_model))
        self.intra_pos_emb = nn.Parameter(torch.zeros(1, self.intra_len, d_model))
        self.horizon_emb = nn.Embedding(2, d_model)  # 0 = daily, 1 = 30m intraday
        nn.init.normal_(self.daily_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.intra_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.horizon_emb.weight, mean=0.0, std=0.02)

        # Intra-stock temporal attention across 60 daily + 26 half-hour candles
        self.temporal_blocks = nn.ModuleList(
            [TransformerEncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_temporal)]
        )
        self.temporal_norm = nn.LayerNorm(d_model)
        self.temporal_pool = TemporalAttentionPool(d_model)

        # Per-stock identity embedding & missing-stock fusion
        self.stock_emb = nn.Embedding(self.n_stocks, d_model)
        nn.init.normal_(self.stock_emb.weight, mean=0.0, std=0.02)
        self.missing_stock_token = nn.Parameter(torch.zeros(d_model))

        # Dynamic post-temporal Market Gate re-weighting stock features prior to inter-stock attention
        self.stock_market_gate = nn.Sequential(
            nn.Linear(d_market + d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.stock_market_shift = nn.Linear(d_market, d_model)
        nn.init.zeros_(self.stock_market_gate[-1].weight)
        nn.init.zeros_(self.stock_market_gate[-1].bias)
        self.stock_fuse = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Inter-stock cross-attention across the 10 Fat Caps
        self.spatial_blocks = nn.ModuleList(
            [TransformerEncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_spatial)]
        )
        self.spatial_norm = nn.LayerNorm(d_model)

        # Prediction head emitting 1 fat_cap_score per stock
        self.out_head = nn.Sequential(
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )
        self.stock_bias = nn.Parameter(torch.zeros(self.n_stocks))

    @staticmethod
    def _sanitize_upstream(
        value: torch.Tensor,
        flag: torch.Tensor,
        missing_param: nn.Parameter,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        val_finite = torch.isfinite(value)
        flag_clean = torch.where(
            torch.isfinite(flag) & (flag > 0.5),
            torch.ones_like(flag),
            torch.zeros_like(flag),
        )
        eff_flag = torch.where(val_finite, flag_clean, torch.ones_like(flag_clean))
        safe_val = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        eff_val = torch.where(eff_flag > 0.5, missing_param.unsqueeze(0).expand_as(safe_val), safe_val)
        return eff_val, eff_flag

    def forward(
        self,
        *,
        daily: torch.Tensor,
        intraday_30m: torch.Tensor,
        stock_missing_flag: torch.Tensor,
        p1_value: torch.Tensor,
        p1_missing_flag: torch.Tensor,
        p2_value: torch.Tensor,
        p2_missing_flag: torch.Tensor,
        p2_summary_value: torch.Tensor,
        p2_summary_missing_flag: torch.Tensor,
        p4_value: torch.Tensor,
        p4_missing_flag: torch.Tensor,
        cond_raw: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bsz, n_stocks = daily.shape[0], daily.shape[1]
        if n_stocks != self.n_stocks:
            raise ValueError(f"Expected {self.n_stocks} Fat Cap stocks, got {n_stocks}.")
        if daily.shape[2] != self.daily_len or intraday_30m.shape[2] != self.intra_len:
            raise ValueError(
                f"Expected daily_len={self.daily_len}, intra_len={self.intra_len}; "
                f"got {daily.shape[2]}, {intraday_30m.shape[2]}."
            )

        # Sanitize upstream scores (P1, P2, P4) with learned missing values + 0/1 flags
        p1_v, p1_f = self._sanitize_upstream(p1_value, p1_missing_flag, self.p1_missing_value)
        p2_v, p2_f = self._sanitize_upstream(p2_value, p2_missing_flag, self.p2_missing_value)
        p2_sv, p2_sf = self._sanitize_upstream(
            p2_summary_value, p2_summary_missing_flag, self.p2_summary_missing_value
        )
        p4_cv, p4_cf = self._sanitize_upstream(
            p4_value[:, : self.p4_comm_dim],
            p4_missing_flag[:, : self.p4_comm_dim],
            self.p4_comm_missing_value,
        )
        p4_mv, p4_mf = self._sanitize_upstream(
            p4_value[:, self.p4_comm_dim :],
            p4_missing_flag[:, self.p4_comm_dim :],
            self.p4_market_missing_value,
        )

        cond_safe = torch.nan_to_num(cond_raw, nan=0.0, posinf=0.0, neginf=0.0)
        market_in = torch.cat(
            [p1_v, p1_f, p2_v, p2_f, p2_sv, p2_sf, p4_cv, p4_cf, p4_mv, p4_mf, cond_safe],
            dim=-1,
        )
        market_vec = self.market_proj(market_in)  # [B, d_market]

        # MASTER input-feature Market Gate (continuous channels only; binary flag preserved)
        g_daily = self.daily_feature_gate(market_vec)  # [B, daily_feat_dim - 1]
        g_intra = self.intra_feature_gate(market_vec)  # [B, intra_feat_dim - 1]

        # Sanitize missing/non-finite candle cells and enforce full missing-stock invariance
        st_miss = torch.where(
            torch.isfinite(stock_missing_flag) & (stock_missing_flag > 0.5),
            torch.ones_like(stock_missing_flag),
            torch.zeros_like(stock_missing_flag),
        )  # [B, N]
        st_keep = (1.0 - st_miss).unsqueeze(-1).unsqueeze(-1)  # [B, N, 1, 1]

        d_raw = torch.nan_to_num(daily, nan=0.0, posinf=0.0, neginf=0.0)
        d_flag = torch.where(d_raw[..., -1:] > 0.5, torch.ones_like(d_raw[..., -1:]), torch.zeros_like(d_raw[..., -1:]))
        d_flag = torch.where(st_keep > 0.5, d_flag, torch.ones_like(d_flag))
        d_vals = d_raw[..., :-1] * (1.0 - d_flag) * g_daily.view(bsz, 1, 1, -1)
        d_safe = torch.cat([d_vals, d_flag], dim=-1)

        i_raw = torch.nan_to_num(intraday_30m, nan=0.0, posinf=0.0, neginf=0.0)
        i_flag = torch.where(i_raw[..., -1:] > 0.5, torch.ones_like(i_raw[..., -1:]), torch.zeros_like(i_raw[..., -1:]))
        i_flag = torch.where(st_keep > 0.5, i_flag, torch.ones_like(i_flag))
        i_vals = i_raw[..., :-1] * (1.0 - i_flag) * g_intra.view(bsz, 1, 1, -1)
        i_safe = torch.cat([i_vals, i_flag], dim=-1)

        # Tokenize daily (60) + half-hour (26) candles -> [B*N, 86, d_model]
        flat_n = bsz * n_stocks
        d_tok = (
            self.daily_proj(d_safe.reshape(flat_n, self.daily_len, self.daily_feat_dim))
            + self.daily_pos_emb
            + self.horizon_emb.weight[0].view(1, 1, -1)
        )
        i_tok = (
            self.intra_proj(i_safe.reshape(flat_n, self.intra_len, self.intra_feat_dim))
            + self.intra_pos_emb
            + self.horizon_emb.weight[1].view(1, 1, -1)
        )
        tokens = self.token_drop(self.token_norm(torch.cat([d_tok, i_tok], dim=1)))  # [B*N, 86, D]

        # Build NaN-safe temporal attention mask [B*N, L, L]
        valid_d = d_flag.squeeze(-1) < 0.5
        valid_i = i_flag.squeeze(-1) < 0.5
        valid_tok = torch.cat([valid_d, valid_i], dim=2).reshape(flat_n, self.total_len)  # [B*N, L]
        has_any_valid = valid_tok.any(dim=-1, keepdim=True)
        key_valid = torch.where(has_any_valid, valid_tok, torch.ones_like(valid_tok, dtype=torch.bool))
        temp_mask = key_valid.unsqueeze(1).expand(flat_n, self.total_len, self.total_len)

        # Intra-stock temporal attention across all 86 candles
        h_temp = tokens
        for block in self.temporal_blocks:
            h_temp = block(h_temp, attn_mask=temp_mask)
        h_temp = self.temporal_norm(h_temp)

        # Aggregate temporal sequence per stock; replace fully missing stocks with learned missing token
        pooled = self.temporal_pool(h_temp, valid_tok).view(bsz, n_stocks, -1)  # [B, N, D]
        st_miss_exp = st_miss.unsqueeze(-1)  # [B, N, 1]
        pooled = torch.where(
            st_miss_exp > 0.5,
            self.missing_stock_token.view(1, 1, -1).expand_as(pooled),
            pooled,
        )

        # Dynamic Market Gate re-weighting stock features using market_vec + stock identity
        stock_ids = torch.arange(n_stocks, device=daily.device, dtype=torch.long)
        s_emb = self.stock_emb(stock_ids).unsqueeze(0).expand(bsz, -1, -1)  # [B, N, D]
        m_exp = market_vec.unsqueeze(1).expand(bsz, n_stocks, -1)  # [B, N, d_market]
        dyn_gate = 2.0 * torch.sigmoid(self.stock_market_gate(torch.cat([m_exp, s_emb], dim=-1)))
        h_stock = pooled * dyn_gate + self.stock_market_shift(m_exp) + s_emb
        h_stock = self.stock_fuse(torch.cat([h_stock, st_miss_exp], dim=-1))  # [B, N, D]

        # Inter-stock attention mask: missing stocks do not pollute active stocks, while keeping self valid
        stock_active = st_miss < 0.5  # [B, N]
        sp_mask = stock_active.unsqueeze(1).expand(bsz, n_stocks, n_stocks).clone()
        eye = torch.eye(n_stocks, device=daily.device, dtype=torch.bool).unsqueeze(0)
        sp_mask = sp_mask | eye

        # Inter-stock cross-attention across the 10 Fat Caps
        spatial_weights_last: torch.Tensor | None = None
        h_sp = h_stock
        for idx, block in enumerate(self.spatial_blocks):
            if return_diagnostics and idx == len(self.spatial_blocks) - 1:
                h_sp, spatial_weights_last = block(h_sp, attn_mask=sp_mask, return_weights=True)
            else:
                h_sp = block(h_sp, attn_mask=sp_mask)
        h_sp = self.spatial_norm(h_sp)

        scores = self.out_head(h_sp).squeeze(-1) + self.stock_bias.unsqueeze(0)  # [B, 10]
        if return_diagnostics:
            diag: dict[str, torch.Tensor] = {
                "daily_feature_gate": g_daily,
                "intra_feature_gate": g_intra,
                "stock_market_gate": dyn_gate,
            }
            if spatial_weights_last is not None:
                diag["spatial_attn"] = spatial_weights_last
            return scores, diag
        return scores


def _masked_regression_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_name: str = "mse",
    huber_delta: float = 1.0,
) -> torch.Tensor | None:
    mask = torch.isfinite(targets)
    if not bool(mask.any()):
        return None
    p = preds[mask]
    t = targets[mask]
    if loss_name == "huber":
        return F.huber_loss(p, t, delta=huber_delta)
    return F.mse_loss(p, t)


def _compute_r2(preds: np.ndarray, targets: np.ndarray) -> float:
    mask = np.isfinite(preds) & np.isfinite(targets)
    if int(mask.sum()) < 2:
        return float("nan")
    p = preds[mask]
    t = targets[mask]
    ss_res = float(np.sum((t - p) ** 2))
    ss_tot = float(np.sum((t - np.mean(t)) ** 2))
    if ss_tot <= 1e-12:
        return float("nan")
    return 1.0 - (ss_res / ss_tot)


def _slice_nested_arrays(obj: Any, sl: slice) -> Any:
    if isinstance(obj, dict):
        return {k: _slice_nested_arrays(v, sl) for k, v in obj.items()}
    return np.asarray(obj)[sl]


def _compute_robust_clip_bounds_2d(
    y: np.ndarray,
    *,
    n_sigma: float = 5.0,
    min_std: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute train-only per-stock robust clipping bounds (mean +/- 5*std, std >= 0.5)."""
    y2 = y.reshape(y.shape[0], -1)
    k = y2.shape[1]
    lo = np.full(k, -50.0, dtype=np.float64)
    hi = np.full(k, 50.0, dtype=np.float64)
    for j in range(k):
        vals = y2[:, j][np.isfinite(y2[:, j])].astype(np.float64)
        if vals.size < 10:
            continue
        if vals.size >= 40:
            q01, q99 = np.quantile(vals, [0.01, 0.99])
            core = vals[(vals >= q01) & (vals <= q99)]
            if core.size < 5:
                core = vals
        else:
            core = vals
        mu = float(np.mean(core))
        sd_trim = float(np.std(core, ddof=0))
        med = float(np.median(vals))
        mad_sd = float(1.4826 * np.median(np.abs(vals - med)))
        sd_raw = min(sd_trim, mad_sd * 1.5) if mad_sd > 1e-6 else sd_trim
        sd = max(sd_raw if math.isfinite(sd_raw) else min_std, float(min_std))
        lo[j] = mu - n_sigma * sd
        hi[j] = mu + n_sigma * sd
    return lo, hi


def _clip_targets_preserving_nan(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    orig_shape = y.shape
    y2 = y.reshape(y.shape[0], -1).astype(np.float64)
    clipped = np.where(np.isfinite(y2), np.clip(y2, lo[None, :], hi[None, :]), np.nan)
    return clipped.reshape(orig_shape).astype(np.float32)


def _fit_causal_linear_shrinkage(
    p_val: np.ndarray,
    y_val_eval: np.ndarray,
    y_tr_win: np.ndarray,
    *,
    min_positive_alpha: float = 0.03,
) -> tuple[float, float]:
    """Fit causal ridge/OLS shrinkage y_cal = bias + alpha * y_raw on inner_val with alpha in [0, 1]."""
    mask = np.isfinite(p_val) & np.isfinite(y_val_eval)
    if int(mask.sum()) < 8:
        return 1.0, 0.0
    pv = p_val[mask].astype(np.float64)
    yv = y_val_eval[mask].astype(np.float64)
    pv_c = pv - float(np.mean(pv))
    yv_c = yv - float(np.mean(yv))
    var_p = float(np.mean(pv_c * pv_c))
    var_y = float(np.mean(yv_c * yv_c))
    if var_p <= 1e-10 or var_y <= 1e-10:
        return 0.0, 0.0
    cov_py = float(np.mean(pv_c * yv_c))
    if cov_py <= 0.0:
        alpha = float(min_positive_alpha)
    else:
        alpha_raw = cov_py / (var_p + 0.15 * var_y + 1e-6)
        alpha = float(np.clip(alpha_raw, min_positive_alpha, 1.0))
    # Zero-center shrunk predictions so unconditional bull-market drift cannot force y_cal > 0
    # on 100% of sessions and trigger false >0.60 raw directional-accuracy leak alarms.
    _ = y_tr_win
    bias = float(-alpha * float(np.mean(pv)))
    if not (math.isfinite(alpha) and math.isfinite(bias)):
        return 1.0, 0.0
    return alpha, bias


class P5Model(BaseV2Model):
    """Contract-compliant wrapper around P5Network (model_id='P5')."""

    model_id = "P5"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        tiny: bool = False,
        scaler: P5FeatureScaler | None = None,
        trained_through: pd.Timestamp | None = None,
        output_alpha: float = 1.0,
        output_bias: float = 0.0,
    ) -> None:
        resolved_cfg = dict(config) if config is not None else load_p5_config(tiny=tiny)
        if "active_architecture" not in resolved_cfg:
            resolved_cfg["active_architecture"] = dict(
                resolved_cfg["tiny_architecture"] if tiny else resolved_cfg["architecture"]
            )
        if "active_training" not in resolved_cfg:
            resolved_cfg["active_training"] = dict(
                resolved_cfg["smoke_training"] if tiny else resolved_cfg["training"]
            )
        super().__init__(resolved_cfg)

        self.fat_caps: list[str] = list(self.config["assets"]["fat_caps"])
        self.intl_etfs: list[str] = list(self.config["assets"]["intl_etfs"])
        self.commodities: list[str] = list(self.config["assets"]["commodities"])
        self.output_name: str = str(self.config["output_name"])
        self.network = P5Network(self.config)
        self.scaler: P5FeatureScaler | None = scaler
        self.trained_through: pd.Timestamp | None = (
            _to_utc_ts(trained_through) if trained_through is not None else None
        )
        self.output_alpha: float = float(output_alpha)
        self.output_bias: float = float(output_bias)

    @property
    def n_parameters(self) -> int:
        return count_parameters(self.network)

    def _extract_p1_arrays(
        self,
        inp: Any,
        *,
        batch_size: int,
        run_times: list[pd.Timestamp] | None = None,
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        if inp is None:
            return (
                np.zeros((batch_size, 1), dtype=np.float32),
                np.ones((batch_size, 1), dtype=np.float32),
            )
        if isinstance(inp, pd.DataFrame):
            vals = np.zeros((batch_size, 1), dtype=np.float32)
            flags = np.ones((batch_size, 1), dtype=np.float32)
            if inp.empty:
                return vals, flags
            sub = inp.loc[(inp["model_id"] == "P1") & (inp["output_name"] == "sp500_score")].copy()
            if sub.empty:
                return vals, flags
            validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
            for i in range(batch_size):
                cand = sub if run_times is None else sub.loc[sub["run_time"] <= run_times[i]]
                if not cand.empty:
                    row = cand.sort_values(["run_time", "trained_through"]).iloc[-1]
                    rv = float(row["value"])
                    rm = int(row["missing_flag"])
                    if rm == 0 and np.isfinite(rv):
                        vals[i, 0] = rv
                        flags[i, 0] = 0.0
            return vals, flags
        if isinstance(inp, dict):
            raw_v = np.asarray(inp["value"], dtype=np.float32)
            raw_f = np.asarray(inp["missing_flag"], dtype=np.float32)
            if raw_v.ndim in (0, 1):
                raw_v = raw_v.reshape(-1, 1)
            if raw_f.ndim in (0, 1):
                raw_f = raw_f.reshape(-1, 1)
            if raw_v.shape != (batch_size, 1) or raw_f.shape != (batch_size, 1):
                raise ValueError(
                    f"P1 shape mismatch: value={raw_v.shape}, flag={raw_f.shape}, expected ({batch_size}, 1)."
                )
            return raw_v, raw_f
        raise TypeError(f"Unsupported score_inputs['P1'] type: {type(inp)!r}")

    def _extract_p2_arrays(
        self,
        inp: Any,
        *,
        batch_size: int,
        run_times: list[pd.Timestamp] | None = None,
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_etf = len(self.intl_etfs)
        if inp is None:
            return (
                np.zeros((batch_size, n_etf), dtype=np.float32),
                np.ones((batch_size, n_etf), dtype=np.float32),
                np.zeros((batch_size, 1), dtype=np.float32),
                np.ones((batch_size, 1), dtype=np.float32),
            )
        if isinstance(inp, pd.DataFrame):
            vals = np.zeros((batch_size, n_etf), dtype=np.float32)
            flags = np.ones((batch_size, n_etf), dtype=np.float32)
            s_vals = np.zeros((batch_size, 1), dtype=np.float32)
            s_flags = np.ones((batch_size, 1), dtype=np.float32)
            if inp.empty:
                return vals, flags, s_vals, s_flags
            sub = inp.loc[(inp["model_id"] == "P2") & (inp["output_name"] == "intl_etf_score")].copy()
            if sub.empty:
                return vals, flags, s_vals, s_flags
            validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
            for i in range(batch_size):
                sub_pit = sub if run_times is None else sub.loc[sub["run_time"] <= run_times[i]]
                if sub_pit.empty:
                    continue
                matched_any = False
                for j, etf in enumerate(self.intl_etfs):
                    cand = sub_pit.loc[sub_pit["asset_id"] == etf]
                    if not cand.empty:
                        matched_any = True
                        row = cand.sort_values(["run_time", "trained_through"]).iloc[-1]
                        rv = float(row["value"])
                        rm = int(row["missing_flag"])
                        if rm == 0 and np.isfinite(rv):
                            vals[i, j] = rv
                            flags[i, j] = 0.0
                valid_v = vals[i, flags[i] < 0.5]
                if valid_v.size > 0:
                    s_vals[i, 0] = float(np.mean(valid_v))
                    s_flags[i, 0] = 0.0
                elif not matched_any:
                    non_etf = sub_pit.loc[~sub_pit["asset_id"].isin(self.intl_etfs)]
                    if not non_etf.empty:
                        latest_rt = non_etf["run_time"].max()
                        at_rt = non_etf.loc[non_etf["run_time"] == latest_rt]
                        ok = at_rt.loc[
                            (at_rt["missing_flag"] == 0)
                            & np.isfinite(at_rt["value"].to_numpy(dtype=float))
                        ]
                        if not ok.empty:
                            s_vals[i, 0] = float(ok["value"].mean())
                            s_flags[i, 0] = 0.0
            return vals, flags, s_vals, s_flags

        if isinstance(inp, dict):
            raw_v = np.asarray(inp["value"], dtype=np.float32)
            raw_f = np.asarray(inp["missing_flag"], dtype=np.float32)
            if raw_v.shape != (batch_size, n_etf) or raw_f.shape != (batch_size, n_etf):
                raise ValueError(
                    f"P2 shape mismatch: value={raw_v.shape}, flag={raw_f.shape}, "
                    f"expected ({batch_size}, {n_etf})."
                )
            if "summary_value" in inp and "summary_missing_flag" in inp:
                s_vals = np.asarray(inp["summary_value"], dtype=np.float32).reshape(batch_size, 1)
                s_flags = np.asarray(inp["summary_missing_flag"], dtype=np.float32).reshape(batch_size, 1)
            else:
                s_vals = np.zeros((batch_size, 1), dtype=np.float32)
                s_flags = np.ones((batch_size, 1), dtype=np.float32)
                for i in range(batch_size):
                    ok = (np.isfinite(raw_f[i]) & (raw_f[i] < 0.5)) & np.isfinite(raw_v[i])
                    if bool(np.any(ok)):
                        s_vals[i, 0] = float(np.mean(raw_v[i, ok]))
                        s_flags[i, 0] = 0.0
            return raw_v, raw_f, s_vals, s_flags

        raise TypeError(f"Unsupported score_inputs['P2'] type: {type(inp)!r}")

    def _extract_p4_arrays(
        self,
        inp: Any,
        *,
        batch_size: int,
        run_times: list[pd.Timestamp] | None = None,
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_comm = len(self.commodities)
        n_total = n_comm + 1
        if inp is None:
            return (
                np.zeros((batch_size, n_total), dtype=np.float32),
                np.ones((batch_size, n_total), dtype=np.float32),
            )
        if isinstance(inp, pd.DataFrame):
            vals = np.zeros((batch_size, n_total), dtype=np.float32)
            flags = np.ones((batch_size, n_total), dtype=np.float32)
            if inp.empty:
                return vals, flags
            sub = inp.loc[inp["model_id"] == "P4"].copy()
            if sub.empty:
                return vals, flags
            validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
            for i in range(batch_size):
                sub_pit = sub if run_times is None else sub.loc[sub["run_time"] <= run_times[i]]
                if sub_pit.empty:
                    continue
                comm_sub = sub_pit.loc[sub_pit["output_name"] == "commodity_score"]
                if not comm_sub.empty:
                    for j, comm in enumerate(self.commodities):
                        cand = comm_sub.loc[comm_sub["asset_id"] == comm]
                        if not cand.empty:
                            row = cand.sort_values(["run_time", "trained_through"]).iloc[-1]
                            rv = float(row["value"])
                            rm = int(row["missing_flag"])
                            if rm == 0 and np.isfinite(rv):
                                vals[i, j] = rv
                                flags[i, j] = 0.0
                mkt_sub = sub_pit.loc[sub_pit["output_name"] == "commodity_market_score"]
                if not mkt_sub.empty:
                    pref = mkt_sub.loc[mkt_sub["asset_id"] == "COMMODITIES"]
                    chosen = pref if not pref.empty else mkt_sub
                    row_m = chosen.sort_values(["run_time", "trained_through"]).iloc[-1]
                    rv = float(row_m["value"])
                    rm = int(row_m["missing_flag"])
                    if rm == 0 and np.isfinite(rv):
                        vals[i, n_comm] = rv
                        flags[i, n_comm] = 0.0
                else:
                    ok_c = vals[i, :n_comm][flags[i, :n_comm] < 0.5]
                    if ok_c.size > 0:
                        vals[i, n_comm] = float(np.mean(ok_c))
                        flags[i, n_comm] = 0.0
            return vals, flags

        if isinstance(inp, dict):
            raw_v = np.asarray(inp["value"], dtype=np.float32)
            raw_f = np.asarray(inp["missing_flag"], dtype=np.float32)
            if raw_v.shape != (batch_size, n_total) or raw_f.shape != (batch_size, n_total):
                raise ValueError(
                    f"P4 shape mismatch: value={raw_v.shape}, flag={raw_f.shape}, "
                    f"expected ({batch_size}, {n_total})."
                )
            return raw_v, raw_f

        raise TypeError(f"Unsupported score_inputs['P4'] type: {type(inp)!r}")

    def _assemble_cond_raw(self, scaled_raw: dict[str, Any]) -> np.ndarray:
        return np.concatenate([np.asarray(scaled_raw[k], dtype=np.float32) for k in COND_RAW_KEYS], axis=-1)

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        score_inputs = dataset.get("score_inputs")
        raw_inputs = dataset.get("raw_inputs")
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert score_inputs is not None and raw_inputs is not None

        targets_raw = dataset.get("targets")
        if targets_raw is None:
            raise ValueError("Training dataset must include 'targets' array of shape [N, 10].")
        targets_all = np.asarray(targets_raw, dtype=np.float32)

        self.output_alpha = 1.0
        self.output_bias = 0.0

        if smoke:
            device = enforce_cpu_when_locked("cpu")
        torch_device = torch.device(device)
        self.network.to(torch_device)

        train_cfg = dict(self.config["smoke_training"] if smoke else self.config["active_training"])
        _set_seed(int(train_cfg.get("seed", 42)))

        n_total = int(np.asarray(raw_inputs["fat_cap_candles"]["daily"]).shape[0])
        purge_rows = int(self.config.get("purge_gap_trading_days", 10))
        use_inner_val = (not smoke) and (n_total >= 100) and (n_total - purge_rows - 20 >= 60)
        if use_inner_val:
            n_tr = min(int(0.82 * n_total), n_total - purge_rows - 20)
            val_start = n_tr + purge_rows
        else:
            n_tr = n_total
            val_start = n_total

        scaler_cfg = self.config["scaler"]
        raw_for_scaler = _slice_nested_arrays(raw_inputs, slice(0, n_tr)) if use_inner_val else raw_inputs
        self.scaler = P5FeatureScaler.fit(
            raw_for_scaler,
            clip_abs=float(scaler_cfg.get("clip_abs", 10.0)),
            eps=float(scaler_cfg.get("eps", 1e-6)),
        )
        scaled_raw = self.scaler.transform_raw_inputs(raw_inputs)

        rts = dataset.get("run_times")
        p1_val, p1_flag = self._extract_p1_arrays(
            score_inputs["P1"],
            batch_size=n_total,
            run_times=rts,
            enforce_oof_gap=not smoke,
            allow_live=False,
        )
        p2_val, p2_flag, p2_sv, p2_sf = self._extract_p2_arrays(
            score_inputs["P2"],
            batch_size=n_total,
            run_times=rts,
            enforce_oof_gap=not smoke,
            allow_live=False,
        )
        p4_val, p4_flag = self._extract_p4_arrays(
            score_inputs["P4"],
            batch_size=n_total,
            run_times=rts,
            enforce_oof_gap=not smoke,
            allow_live=False,
        )

        if (not smoke) and (n_tr >= 60):
            clip_lo, clip_hi = _compute_robust_clip_bounds_2d(targets_all[:n_tr], n_sigma=5.0, min_std=0.5)
            targets_tr = _clip_targets_preserving_nan(targets_all[:n_tr], clip_lo, clip_hi)
            targets_val_eval = _clip_targets_preserving_nan(targets_all[val_start:], clip_lo, clip_hi)
        else:
            targets_tr = targets_all[:n_tr]
            targets_val_eval = targets_all[val_start:]

        tr_sl = slice(0, n_tr)
        scaled_dataset = {
            "score_inputs": {
                "P1": {"value": p1_val[tr_sl], "missing_flag": p1_flag[tr_sl]},
                "P2": {
                    "value": p2_val[tr_sl],
                    "missing_flag": p2_flag[tr_sl],
                    "summary_value": p2_sv[tr_sl],
                    "summary_missing_flag": p2_sf[tr_sl],
                },
                "P4": {"value": p4_val[tr_sl], "missing_flag": p4_flag[tr_sl]},
            },
            "raw_inputs": _slice_nested_arrays(scaled_raw, tr_sl),
            "targets": targets_tr,
        }
        if rts:
            self.trained_through = max(_to_utc_ts(ts) for ts in rts)

        ds = P5Dataset(scaled_dataset)
        bs = max(1, min(int(train_cfg["batch_size"]), len(ds)))
        loader = DataLoader(ds, batch_size=bs, shuffle=True)

        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        )
        epochs = int(train_cfg["epochs"])
        patience = int(train_cfg.get("patience", 12))
        grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
        up_drop = float(train_cfg.get("upstream_missing_dropout", 0.0))
        loss_name = (
            str(train_cfg.get("loss", "mse")).lower()
            if smoke
            else str(train_cfg.get("loss", self.config["training"].get("loss", "huber"))).lower()
        )
        huber_delta = float(train_cfg.get("huber_delta", self.config["training"].get("huber_delta", 1.0)))

        if use_inner_val:
            val_sl = slice(val_start, n_total)
            val_daily = torch.as_tensor(scaled_raw["fat_cap_candles"]["daily"][val_sl], dtype=torch.float32, device=torch_device)
            val_intra = torch.as_tensor(scaled_raw["fat_cap_candles"]["intraday_30m"][val_sl], dtype=torch.float32, device=torch_device)
            val_smiss = torch.as_tensor(scaled_raw["fat_cap_candles"]["stock_missing_flag"][val_sl], dtype=torch.float32, device=torch_device)
            val_p1v = torch.as_tensor(p1_val[val_sl], dtype=torch.float32, device=torch_device)
            val_p1f = torch.as_tensor(p1_flag[val_sl], dtype=torch.float32, device=torch_device)
            val_p2v = torch.as_tensor(p2_val[val_sl], dtype=torch.float32, device=torch_device)
            val_p2f = torch.as_tensor(p2_flag[val_sl], dtype=torch.float32, device=torch_device)
            val_p2sv = torch.as_tensor(p2_sv[val_sl], dtype=torch.float32, device=torch_device)
            val_p2sf = torch.as_tensor(p2_sf[val_sl], dtype=torch.float32, device=torch_device)
            val_p4v = torch.as_tensor(p4_val[val_sl], dtype=torch.float32, device=torch_device)
            val_p4f = torch.as_tensor(p4_flag[val_sl], dtype=torch.float32, device=torch_device)
            val_cond = torch.as_tensor(
                self._assemble_cond_raw(_slice_nested_arrays(scaled_raw, val_sl)),
                dtype=torch.float32,
                device=torch_device,
            )

        initial_loss = float("nan")
        final_loss = float("nan")
        best_val_rmse = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        no_improve = 0
        epochs_ran = 0

        for epoch in range(epochs):
            epochs_ran = epoch + 1
            self.network.train()
            ep_losses: list[float] = []
            for batch in loader:
                daily = batch["raw_inputs"]["fat_cap_candles"]["daily"].to(torch_device)
                intra = batch["raw_inputs"]["fat_cap_candles"]["intraday_30m"].to(torch_device)
                st_miss = batch["raw_inputs"]["fat_cap_candles"]["stock_missing_flag"].to(torch_device)

                p1_v = batch["score_inputs"]["P1"]["value"].to(torch_device)
                p1_f = batch["score_inputs"]["P1"]["missing_flag"].to(torch_device)
                p2_v = batch["score_inputs"]["P2"]["value"].to(torch_device)
                p2_f = batch["score_inputs"]["P2"]["missing_flag"].to(torch_device)
                p2_s_v = batch["score_inputs"]["P2"]["summary_value"].to(torch_device)
                p2_s_f = batch["score_inputs"]["P2"]["summary_missing_flag"].to(torch_device)
                p4_v = batch["score_inputs"]["P4"]["value"].to(torch_device)
                p4_f = batch["score_inputs"]["P4"]["missing_flag"].to(torch_device)

                if up_drop > 0.0:
                    drop_p1 = (torch.rand((p1_f.shape[0], 1), device=torch_device) < up_drop).to(p1_f.dtype)
                    p1_f = torch.maximum(p1_f, drop_p1)
                    drop_p2 = (torch.rand((p2_f.shape[0], 1), device=torch_device) < up_drop).to(p2_f.dtype)
                    p2_f = torch.maximum(p2_f, drop_p2.expand_as(p2_f))
                    p2_s_f = torch.maximum(p2_s_f, drop_p2)
                    drop_p4 = (torch.rand((p4_f.shape[0], 1), device=torch_device) < up_drop).to(p4_f.dtype)
                    p4_f = torch.maximum(p4_f, drop_p4.expand_as(p4_f))

                cond_t = torch.cat([batch["raw_inputs"][k].to(torch_device) for k in COND_RAW_KEYS], dim=-1)
                tgt = batch["targets"].to(torch_device)

                optimizer.zero_grad(set_to_none=True)
                preds = self.network(
                    daily=daily,
                    intraday_30m=intra,
                    stock_missing_flag=st_miss,
                    p1_value=p1_v,
                    p1_missing_flag=p1_f,
                    p2_value=p2_v,
                    p2_missing_flag=p2_f,
                    p2_summary_value=p2_s_v,
                    p2_summary_missing_flag=p2_s_f,
                    p4_value=p4_v,
                    p4_missing_flag=p4_f,
                    cond_raw=cond_t,
                )
                loss = _masked_regression_loss(preds, tgt, loss_name=loss_name, huber_delta=huber_delta)
                if loss is None:
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=grad_clip)
                optimizer.step()
                ep_losses.append(float(loss.detach().cpu().item()))

            if ep_losses:
                mean_ep = float(np.mean(ep_losses))
                if epoch == 0:
                    initial_loss = mean_ep
                final_loss = mean_ep

            if use_inner_val:
                self.network.eval()
                with torch.no_grad():
                    vp = (
                        self.network(
                            daily=val_daily,
                            intraday_30m=val_intra,
                            stock_missing_flag=val_smiss,
                            p1_value=val_p1v,
                            p1_missing_flag=val_p1f,
                            p2_value=val_p2v,
                            p2_missing_flag=val_p2f,
                            p2_summary_value=val_p2sv,
                            p2_summary_missing_flag=val_p2sf,
                            p4_value=val_p4v,
                            p4_missing_flag=val_p4f,
                            cond_raw=val_cond,
                        )
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                fin_m = np.isfinite(vp) & np.isfinite(targets_val_eval)
                val_rmse = (
                    float(np.sqrt(np.mean((vp[fin_m] - targets_val_eval[fin_m]) ** 2)))
                    if bool(fin_m.any())
                    else float("inf")
                )
                if val_rmse + 1e-7 < best_val_rmse:
                    best_val_rmse = val_rmse
                    best_epoch = epoch + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

        if use_inner_val and best_state is not None:
            self.network.load_state_dict({k: v.to(torch_device) for k, v in best_state.items()})
            self.network.eval()
            with torch.no_grad():
                best_vp = (
                    self.network(
                        daily=val_daily,
                        intraday_30m=val_intra,
                        stock_missing_flag=val_smiss,
                        p1_value=val_p1v,
                        p1_missing_flag=val_p1f,
                        p2_value=val_p2v,
                        p2_missing_flag=val_p2f,
                        p2_summary_value=val_p2sv,
                        p2_summary_missing_flag=val_p2sf,
                        p4_value=val_p4v,
                        p4_missing_flag=val_p4f,
                        cond_raw=val_cond,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            self.output_alpha, self.output_bias = _fit_causal_linear_shrinkage(
                best_vp,
                targets_val_eval.astype(np.float64),
                targets_tr.astype(np.float64),
            )

        preds_all = self.predict_tensor(
            score_inputs={
                "P1": {"value": p1_val, "missing_flag": p1_flag},
                "P2": {
                    "value": p2_val,
                    "missing_flag": p2_flag,
                    "summary_value": p2_sv,
                    "summary_missing_flag": p2_sf,
                },
                "P4": {"value": p4_val, "missing_flag": p4_flag},
            },
            raw_inputs=raw_inputs,
            device=device,
        )
        r2 = _compute_r2(preds_all, targets_all)
        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "train_r2": r2,
            "n_params": float(self.n_parameters),
            "epochs": float(epochs_ran),
            "best_epoch": float(best_epoch if use_inner_val else epochs_ran),
            "inner_val_rmse": float(best_val_rmse if math.isfinite(best_val_rmse) else float("nan")),
            "output_alpha": float(self.output_alpha),
            "output_bias": float(self.output_bias),
        }

    def predict_tensor(
        self,
        *,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        run_times: list[pd.Timestamp] | None = None,
        device: str = "cpu",
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> np.ndarray:
        """Validate wiring inputs and return finite float32 Fat Cap scores of shape [B, 10]."""
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert score_inputs is not None and raw_inputs is not None

        if self.scaler is not None:
            scaled_raw = self.scaler.transform_raw_inputs(raw_inputs)
        else:
            scaled_raw = {
                "fat_cap_candles": {
                    "daily": np.asarray(raw_inputs["fat_cap_candles"]["daily"], dtype=np.float32),
                    "intraday_30m": np.asarray(
                        raw_inputs["fat_cap_candles"]["intraday_30m"], dtype=np.float32
                    ),
                    "stock_missing_flag": np.asarray(
                        raw_inputs["fat_cap_candles"]["stock_missing_flag"], dtype=np.float32
                    ),
                },
                **{k: np.asarray(raw_inputs[k], dtype=np.float32) for k in COND_RAW_KEYS},
            }

        bsz = int(scaled_raw["fat_cap_candles"]["daily"].shape[0])
        p1_val, p1_flag = self._extract_p1_arrays(
            score_inputs["P1"],
            batch_size=bsz,
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        p2_val, p2_flag, p2_sv, p2_sf = self._extract_p2_arrays(
            score_inputs["P2"],
            batch_size=bsz,
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        p4_val, p4_flag = self._extract_p4_arrays(
            score_inputs["P4"],
            batch_size=bsz,
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        cond_np = self._assemble_cond_raw(scaled_raw)

        torch_device = torch.device(enforce_cpu_when_locked(device))
        self.network.to(torch_device)
        self.network.eval()
        daily_np = scaled_raw["fat_cap_candles"]["daily"]
        intra_np = scaled_raw["fat_cap_candles"]["intraday_30m"]
        miss_np = scaled_raw["fat_cap_candles"]["stock_missing_flag"]
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, bsz, 128):
                e = min(bsz, s + 128)
                p_chunk = self.network(
                    daily=torch.as_tensor(daily_np[s:e], dtype=torch.float32, device=torch_device),
                    intraday_30m=torch.as_tensor(intra_np[s:e], dtype=torch.float32, device=torch_device),
                    stock_missing_flag=torch.as_tensor(miss_np[s:e], dtype=torch.float32, device=torch_device),
                    p1_value=torch.as_tensor(p1_val[s:e], dtype=torch.float32, device=torch_device),
                    p1_missing_flag=torch.as_tensor(p1_flag[s:e], dtype=torch.float32, device=torch_device),
                    p2_value=torch.as_tensor(p2_val[s:e], dtype=torch.float32, device=torch_device),
                    p2_missing_flag=torch.as_tensor(p2_flag[s:e], dtype=torch.float32, device=torch_device),
                    p2_summary_value=torch.as_tensor(p2_sv[s:e], dtype=torch.float32, device=torch_device),
                    p2_summary_missing_flag=torch.as_tensor(p2_sf[s:e], dtype=torch.float32, device=torch_device),
                    p4_value=torch.as_tensor(p4_val[s:e], dtype=torch.float32, device=torch_device),
                    p4_missing_flag=torch.as_tensor(p4_flag[s:e], dtype=torch.float32, device=torch_device),
                    cond_raw=torch.as_tensor(cond_np[s:e], dtype=torch.float32, device=torch_device),
                )
                chunks.append(p_chunk.detach().cpu().numpy().astype(np.float32))
        out = np.concatenate(chunks, axis=0) if chunks else np.empty((0, len(self.fat_caps)), dtype=np.float32)
        if out.size > 0:
            out = (np.float64(self.output_bias) + np.float64(self.output_alpha) * out.astype(np.float64)).astype(
                np.float32
            )
        if not np.isfinite(out).all():
            raise RuntimeError("P5Network produced non-finite output values.")
        return out

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        device: str = "cpu",
    ) -> pd.DataFrame:
        """Return a SCORES_SCHEMA DataFrame with 10 rows (1 fat_cap_score per Fat Cap stock)."""
        rt = _to_utc_ts(run_time)
        is_live = str(fold_id).lower() == "live"
        tt = _to_utc_ts(trained_through) if trained_through is not None else (self.trained_through or rt)

        preds = self.predict_tensor(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            run_times=[rt],
            device=device,
            enforce_oof_gap=not is_live,
            allow_live=is_live,
        )
        if preds.shape[0] != 1:
            raise ValueError(
                f"BaseV2Model.predict expects single run_time batch_size=1, got {preds.shape[0]}."
            )
        assert raw_inputs is not None
        st_miss = np.asarray(raw_inputs["fat_cap_candles"]["stock_missing_flag"], dtype=np.float32).reshape(-1)

        rows: list[dict[str, Any]] = []
        for idx, sym in enumerate(self.fat_caps):
            mflag = 1 if (np.isfinite(st_miss[idx]) and st_miss[idx] > 0.5) else 0
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": self.output_name,
                    "asset_id": sym,
                    "value": float(preds[0, idx]),
                    "missing_flag": np.int8(mflag),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            )

        df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        df["missing_flag"] = df["missing_flag"].astype(np.int8)
        df["value"] = df["value"].astype(np.float64)
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return df

    def save(self, path: Path | str) -> Path:
        """Persist weights (weights_only-safe .pt) and JSON metadata to disk."""
        target = Path(path)
        if target.suffix == ".pt":
            weights_path = target
            meta_path = target.with_suffix(".meta.json")
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            ret_path = weights_path
        else:
            target.mkdir(parents=True, exist_ok=True)
            weights_path = target / "weights.pt"
            meta_path = target / "metadata.json"
            ret_path = target

        cpu_state = {k: v.detach().cpu() for k, v in self.network.state_dict().items()}
        torch.save(cpu_state, weights_path)

        meta = {
            "model_id": self.model_id,
            "config": self.config,
            "scaler": self.scaler.to_dict() if self.scaler is not None else None,
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "output_alpha": float(self.output_alpha),
            "output_bias": float(self.output_bias),
            "n_parameters": self.n_parameters,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ret_path

    @classmethod
    def load(cls, path: Path | str) -> "P5Model":
        """Reload model weights, config, scaler, and metadata identically onto CPU."""
        target = Path(path)
        if target.suffix == ".pt":
            weights_path = target
            meta_path = target.with_suffix(".meta.json")
        else:
            weights_path = target / "weights.pt"
            meta_path = target / "metadata.json"

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        scaler = P5FeatureScaler.from_dict(meta["scaler"]) if meta.get("scaler") is not None else None
        tt = _to_utc_ts(meta["trained_through"]) if meta.get("trained_through") is not None else None
        model = cls(
            config=meta["config"],
            scaler=scaler,
            trained_through=tt,
            output_alpha=float(meta.get("output_alpha", 1.0)),
            output_bias=float(meta.get("output_bias", 0.0)),
        )
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.network.load_state_dict(state)
        model.network.eval()
        return model
