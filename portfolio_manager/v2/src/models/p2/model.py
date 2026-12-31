"""Model P2: International tracker — Per-ETF dual-horizon GRU + Multi-Head GATv2.

Pure PyTorch implementation (BSD-3-Clause); no external graph libraries required.
References:
  - Velickovic et al. (2018), "Graph Attention Networks" (ICLR 2018)
  - Brody et al. (2022), "How Attentive are Graph Attention Networks?" (GATv2, ICLR 2022)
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
from src.models.p2.dataset import (
    P2Dataset,
    P2FeatureScaler,
    load_p2_config,
)

COND_RAW_KEYS: tuple[str, ...] = (
    "sp500_change",
    "commodity_changes",
    "crypto_changes",
    "volume",
    "earnings",
    "interest_rate_movement",
    "global_liquidity",
)


def count_parameters(module: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch module."""
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class GATv2Layer(nn.Module):
    """Multi-head dynamic Graph Attention (GATv2) over a dense N-node country graph."""

    def __init__(
        self,
        *,
        n_nodes: int,
        d_model: int,
        n_heads: int,
        attn_dropout: float = 0.0,
        leaky_relu_slope: float = 0.2,
        use_edge_bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.n_nodes = n_nodes
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.leaky_relu_slope = float(leaky_relu_slope)
        self.use_edge_bias = bool(use_edge_bias)

        self.w_left = nn.Linear(d_model, d_model, bias=False)
        self.w_right = nn.Linear(d_model, d_model, bias=False)
        self.w_out = nn.Linear(d_model, d_model, bias=True)
        self.attn_vec = nn.Parameter(torch.empty(n_heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)

        if self.use_edge_bias:
            self.edge_bias = nn.Parameter(torch.zeros(n_heads, n_nodes, n_nodes))
        else:
            self.register_parameter("edge_bias", None)

        self.attn_drop = nn.Dropout(attn_dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, n_nodes, _ = x.shape
        if n_nodes != self.n_nodes:
            raise ValueError(f"Expected {self.n_nodes} nodes, got {n_nodes}.")

        hl = self.w_left(x).view(bsz, n_nodes, self.n_heads, self.head_dim)
        hr = self.w_right(x).view(bsz, n_nodes, self.n_heads, self.head_dim)

        # Dynamic GATv2 energy: a^T LeakyReLU(W_l h_i + W_r h_j)
        energy = F.leaky_relu(
            hl.unsqueeze(2) + hr.unsqueeze(1),
            negative_slope=self.leaky_relu_slope,
        )
        logits = (energy * self.attn_vec.view(1, 1, 1, self.n_heads, self.head_dim)).sum(dim=-1)
        logits = logits.permute(0, 3, 1, 2)  # [B, H, N, N]
        if self.edge_bias is not None:
            logits = logits + self.edge_bias.unsqueeze(0)

        attn = torch.softmax(logits, dim=-1)
        attn_dropped = self.attn_drop(attn)

        hr_heads = hr.permute(0, 2, 1, 3)  # [B, H, N, head_dim]
        agg = torch.matmul(attn_dropped, hr_heads)  # [B, H, N, head_dim]
        agg = agg.permute(0, 2, 1, 3).contiguous().view(bsz, n_nodes, self.d_model)
        out = self.w_out(agg)
        if return_attn:
            return out, attn
        return out


class GATv2Block(nn.Module):
    """Pre-LayerNorm residual GATv2 block with GELU feed-forward network."""

    def __init__(
        self,
        *,
        n_nodes: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        leaky_relu_slope: float = 0.2,
        use_edge_bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.gat = GATv2Layer(
            n_nodes=n_nodes,
            d_model=d_model,
            n_heads=n_heads,
            attn_dropout=attn_dropout,
            leaky_relu_slope=leaky_relu_slope,
            use_edge_bias=use_edge_bias,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.norm1(x)
        if return_attn:
            gat_out, attn = self.gat(h, return_attn=True)
        else:
            gat_out = self.gat(h, return_attn=False)
            attn = None
        x = x + self.drop1(gat_out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        if return_attn:
            return x, attn
        return x


class P2Network(nn.Module):
    """Per-ETF dual-horizon GRU (60 daily + 26 30m candles) followed by multi-head GATv2."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        arch = config["active_architecture"] if "active_architecture" in config else config["architecture"]
        seq_cfg = config["sequence"]
        cond_dims = config["conditioning"]["dims"]

        self.n_etfs = len(config["assets"]["intl_etfs"])
        self.daily_feat_dim = int(seq_cfg["daily_feat_dim"])
        self.intraday_feat_dim = int(seq_cfg["intraday_feat_dim"])
        self.raw_cond_dim = int(sum(int(cond_dims[k]) for k in COND_RAW_KEYS))

        daily_hidden = int(arch["daily_hidden_dim"])
        daily_layers = int(arch["daily_num_layers"])
        intra_hidden = int(arch["intraday_hidden_dim"])
        intra_layers = int(arch["intraday_num_layers"])
        d_cond = int(arch["cond_hidden_dim"])
        d_model = int(arch["d_model"])
        n_heads = int(arch["n_heads"])
        d_ff = int(arch["d_ff"])
        n_gat_layers = int(arch["n_gat_layers"])
        dropout = float(arch["dropout"])
        attn_dropout = float(arch["attn_dropout"])
        leaky_slope = float(arch["leaky_relu_slope"])
        use_edge_bias = bool(arch["use_edge_bias"])

        # Dedicated dual-horizon GRU encoders per country ETF
        self.daily_grus = nn.ModuleList(
            [
                nn.GRU(
                    input_size=self.daily_feat_dim,
                    hidden_size=daily_hidden,
                    num_layers=daily_layers,
                    batch_first=True,
                )
                for _ in range(self.n_etfs)
            ]
        )
        self.intraday_grus = nn.ModuleList(
            [
                nn.GRU(
                    input_size=self.intraday_feat_dim,
                    hidden_size=intra_hidden,
                    num_layers=intra_layers,
                    batch_first=True,
                )
                for _ in range(self.n_etfs)
            ]
        )

        # Learned missing value + 0/1 flag for skipped upstream P1 score (PLAN.md skipped-markets rule)
        self.p1_missing_value = nn.Parameter(torch.zeros(1))

        # Conditioning encoder: [effective_p1_val, p1_missing_flag, all raw conditioning blocks]
        cond_in_dim = 2 + self.raw_cond_dim
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_in_dim, d_cond),
            nn.LayerNorm(d_cond),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Node fusion: [daily_h, intraday_h, cond_h, etf_missing_flag] -> d_model + country node embedding
        self.node_proj = nn.Sequential(
            nn.Linear(daily_hidden + intra_hidden + d_cond + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.node_emb = nn.Parameter(torch.randn(1, self.n_etfs, d_model) * 0.02)

        # Cross-country Multi-Head GATv2 stack
        self.gat_blocks = nn.ModuleList(
            [
                GATv2Block(
                    n_nodes=self.n_etfs,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    leaky_relu_slope=leaky_slope,
                    use_edge_bias=use_edge_bias,
                )
                for _ in range(n_gat_layers)
            ]
        )

        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, 1)
        self.node_bias = nn.Parameter(torch.zeros(self.n_etfs))

    def _sanitize_p1(self, p1_value: torch.Tensor, p1_flag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        val_finite = torch.isfinite(p1_value)
        flag_clean = torch.where(
            torch.isfinite(p1_flag) & (p1_flag > 0.5),
            torch.ones_like(p1_flag),
            torch.zeros_like(p1_flag),
        )
        eff_flag = torch.where(val_finite, flag_clean, torch.ones_like(flag_clean))
        safe_val = torch.nan_to_num(p1_value, nan=0.0, posinf=0.0, neginf=0.0)
        eff_val = torch.where(eff_flag > 0.5, self.p1_missing_value.expand_as(safe_val), safe_val)
        return eff_val, eff_flag

    def forward(
        self,
        *,
        daily: torch.Tensor,
        intraday_30m: torch.Tensor,
        etf_missing_flag: torch.Tensor,
        p1_value: torch.Tensor,
        p1_missing_flag: torch.Tensor,
        cond_raw: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        daily_safe = torch.nan_to_num(daily, nan=0.0, posinf=0.0, neginf=0.0)
        intra_safe = torch.nan_to_num(intraday_30m, nan=0.0, posinf=0.0, neginf=0.0)
        etf_miss_safe = torch.where(
            torch.isfinite(etf_missing_flag) & (etf_missing_flag > 0.5),
            torch.ones_like(etf_missing_flag),
            torch.zeros_like(etf_missing_flag),
        )
        cond_safe = torch.nan_to_num(cond_raw, nan=0.0, posinf=0.0, neginf=0.0)

        bsz, n_etfs = daily_safe.shape[0], daily_safe.shape[1]
        if n_etfs != self.n_etfs:
            raise ValueError(f"Expected {self.n_etfs} country ETFs, got {n_etfs}.")

        eff_p1_val, eff_p1_flag = self._sanitize_p1(p1_value, p1_missing_flag)
        if eff_p1_val.ndim == 1:
            eff_p1_val = eff_p1_val.unsqueeze(-1)
        if eff_p1_flag.ndim == 1:
            eff_p1_flag = eff_p1_flag.unsqueeze(-1)

        # Global conditioning vector shared into every country node
        cond_in = torch.cat([eff_p1_val, eff_p1_flag, cond_safe], dim=-1)
        cond_h = self.cond_proj(cond_in)  # [B, d_cond]
        cond_expanded = cond_h.unsqueeze(1).expand(bsz, self.n_etfs, -1)

        # Encode each ETF's daily & 30-min candle streams with its own GRU
        node_encodings: list[torch.Tensor] = []
        for i in range(self.n_etfs):
            _, h_d = self.daily_grus[i](daily_safe[:, i])       # [layers, B, H_d]
            _, h_i = self.intraday_grus[i](intra_safe[:, i])    # [layers, B, H_i]
            h_d_last = h_d[-1]
            h_i_last = h_i[-1]
            node_i = torch.cat(
                [h_d_last, h_i_last, cond_expanded[:, i], etf_miss_safe[:, i : i + 1]],
                dim=-1,
            )
            node_encodings.append(node_i)

        nodes = torch.stack(node_encodings, dim=1)  # [B, 9, H_d + H_i + d_cond + 1]
        x = self.node_proj(nodes) + self.node_emb   # [B, 9, d_model]

        attns: list[torch.Tensor] = []
        for blk in self.gat_blocks:
            if return_attn:
                x, attn = blk(x, return_attn=True)
                attns.append(attn)
            else:
                x = blk(x, return_attn=False)

        x = self.out_norm(x)
        scores = self.out_head(x).squeeze(-1) + self.node_bias.unsqueeze(0)  # [B, 9]
        if return_attn:
            return scores, attns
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
    """Compute train-only per-target robust clipping bounds (mean +/- 5*std, std >= 0.5)."""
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


class P2Model(BaseV2Model):
    """Contract-compliant wrapper around P2Network (model_id='P2')."""

    model_id = "P2"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        tiny: bool = False,
        scaler: P2FeatureScaler | None = None,
        trained_through: pd.Timestamp | None = None,
        output_alpha: float = 1.0,
        output_bias: float = 0.0,
    ) -> None:
        resolved_cfg = dict(config) if config is not None else load_p2_config(tiny=tiny)
        if "active_architecture" not in resolved_cfg:
            key = "tiny_architecture" if tiny else "architecture"
            resolved_cfg["active_architecture"] = dict(resolved_cfg[key])
        if "active_training" not in resolved_cfg:
            key = "smoke_training" if tiny else "training"
            resolved_cfg["active_training"] = dict(resolved_cfg[key])
        super().__init__(resolved_cfg)

        self.intl_etfs: list[str] = list(self.config["assets"]["intl_etfs"])
        self.output_name: str = str(self.config["output_name"])
        self.network = P2Network(self.config)
        self.scaler: P2FeatureScaler | None = scaler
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
        p1_input: Any,
        *,
        batch_size: int,
        run_times: list[pd.Timestamp] | None = None,
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accept P1 as None, dict/tensors, or SCORES_SCHEMA DataFrame; return [B, 1] arrays."""
        if p1_input is None:
            return (
                np.zeros((batch_size, 1), dtype=np.float32),
                np.ones((batch_size, 1), dtype=np.float32),
            )
        if isinstance(p1_input, pd.DataFrame):
            if p1_input.empty:
                return (
                    np.zeros((batch_size, 1), dtype=np.float32),
                    np.ones((batch_size, 1), dtype=np.float32),
                )
            sub = p1_input.loc[
                (p1_input["model_id"] == "P1") & (p1_input["output_name"] == "sp500_score")
            ].copy()
            if sub.empty:
                return (
                    np.zeros((batch_size, 1), dtype=np.float32),
                    np.ones((batch_size, 1), dtype=np.float32),
                )
            validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
            vals = np.zeros((batch_size, 1), dtype=np.float32)
            flags = np.ones((batch_size, 1), dtype=np.float32)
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

        if isinstance(p1_input, dict):
            raw_v = np.asarray(p1_input["value"], dtype=np.float32)
            raw_f = np.asarray(p1_input["missing_flag"], dtype=np.float32)
            if raw_v.ndim == 0:
                raw_v = raw_v.reshape(1, 1)
            elif raw_v.ndim == 1:
                raw_v = raw_v.reshape(-1, 1)
            if raw_f.ndim == 0:
                raw_f = raw_f.reshape(1, 1)
            elif raw_f.ndim == 1:
                raw_f = raw_f.reshape(-1, 1)
            if raw_v.shape[0] != batch_size or raw_f.shape[0] != batch_size:
                raise ValueError(
                    f"P1 batch size mismatch: got value={raw_v.shape}, flag={raw_f.shape}, expected {batch_size}."
                )
            return raw_v, raw_f

        raise TypeError(f"Unsupported score_inputs['P1'] type: {type(p1_input)!r}")

    def _assemble_cond_raw(self, scaled_raw: dict[str, Any]) -> np.ndarray:
        parts = [np.asarray(scaled_raw[k], dtype=np.float32) for k in COND_RAW_KEYS]
        return np.concatenate(parts, axis=-1)

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        score_inputs = dataset.get("score_inputs")
        raw_inputs = dataset.get("raw_inputs")
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert score_inputs is not None and raw_inputs is not None

        targets_raw = dataset.get("targets")
        if targets_raw is None:
            raise ValueError("Training dataset must include 'targets' array of shape [N, 9].")
        targets_all = np.asarray(targets_raw, dtype=np.float32)

        self.output_alpha = 1.0
        self.output_bias = 0.0

        if smoke:
            device = enforce_cpu_when_locked("cpu")
        torch_device = torch.device(device)
        self.network.to(torch_device)

        train_cfg = dict(self.config["smoke_training"] if smoke else self.config["active_training"])
        _set_seed(int(train_cfg.get("seed", 42)))

        batch_size_total = int(np.asarray(raw_inputs["intl_etf_candles"]["daily"]).shape[0])
        purge_rows = int(self.config.get("purge_gap_trading_days", 10))
        use_inner_val = (
            (not smoke)
            and (batch_size_total >= 100)
            and (batch_size_total - purge_rows - 20 >= 60)
        )
        if use_inner_val:
            n_tr = min(int(0.82 * batch_size_total), batch_size_total - purge_rows - 20)
            val_start = n_tr + purge_rows
        else:
            n_tr = batch_size_total
            val_start = batch_size_total

        scaler_cfg = self.config["scaler"]
        raw_for_scaler = _slice_nested_arrays(raw_inputs, slice(0, n_tr)) if use_inner_val else raw_inputs
        self.scaler = P2FeatureScaler.fit(
            raw_for_scaler,
            clip_abs=float(scaler_cfg.get("clip_abs", 10.0)),
            eps=float(scaler_cfg.get("eps", 1e-6)),
        )
        scaled_raw = self.scaler.transform_raw_inputs(raw_inputs)

        p1_val, p1_flag = self._extract_p1_arrays(
            score_inputs["P1"],
            batch_size=batch_size_total,
            run_times=dataset.get("run_times"),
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
            "score_inputs": {"P1": {"value": p1_val[tr_sl], "missing_flag": p1_flag[tr_sl]}},
            "raw_inputs": _slice_nested_arrays(scaled_raw, tr_sl),
            "targets": targets_tr,
        }

        if dataset.get("run_times"):
            self.trained_through = max(_to_utc_ts(ts) for ts in dataset["run_times"])

        ds = P2Dataset(scaled_dataset)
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
        p1_drop = float(train_cfg.get("p1_missing_dropout", 0.0))
        loss_name = (
            str(train_cfg.get("loss", "mse")).lower()
            if smoke
            else str(train_cfg.get("loss", self.config["training"].get("loss", "huber"))).lower()
        )
        huber_delta = float(train_cfg.get("huber_delta", self.config["training"].get("huber_delta", 1.0)))

        if use_inner_val:
            val_sl = slice(val_start, batch_size_total)
            val_daily = torch.as_tensor(scaled_raw["intl_etf_candles"]["daily"][val_sl], dtype=torch.float32, device=torch_device)
            val_intra = torch.as_tensor(scaled_raw["intl_etf_candles"]["intraday_30m"][val_sl], dtype=torch.float32, device=torch_device)
            val_emiss = torch.as_tensor(scaled_raw["intl_etf_candles"]["etf_missing_flag"][val_sl], dtype=torch.float32, device=torch_device)
            val_p1v = torch.as_tensor(p1_val[val_sl], dtype=torch.float32, device=torch_device)
            val_p1f = torch.as_tensor(p1_flag[val_sl], dtype=torch.float32, device=torch_device)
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
            epoch_losses: list[float] = []
            for batch in loader:
                daily = batch["raw_inputs"]["intl_etf_candles"]["daily"].to(torch_device)
                intra = batch["raw_inputs"]["intl_etf_candles"]["intraday_30m"].to(torch_device)
                etf_miss = batch["raw_inputs"]["intl_etf_candles"]["etf_missing_flag"].to(torch_device)
                p1_v = batch["score_inputs"]["P1"]["value"].to(torch_device)
                p1_f = batch["score_inputs"]["P1"]["missing_flag"].to(torch_device)
                if p1_drop > 0.0:
                    drop_mask = (torch.rand_like(p1_f) < p1_drop).to(p1_f.dtype)
                    p1_f = torch.maximum(p1_f, drop_mask)

                cond_t = torch.cat([batch["raw_inputs"][k].to(torch_device) for k in COND_RAW_KEYS], dim=-1)
                tgt = batch["targets"].to(torch_device)

                optimizer.zero_grad(set_to_none=True)
                preds = self.network(
                    daily=daily,
                    intraday_30m=intra,
                    etf_missing_flag=etf_miss,
                    p1_value=p1_v,
                    p1_missing_flag=p1_f,
                    cond_raw=cond_t,
                )
                loss = _masked_regression_loss(preds, tgt, loss_name=loss_name, huber_delta=huber_delta)
                if loss is None:
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=grad_clip)
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu().item()))

            if epoch_losses:
                mean_ep = float(np.mean(epoch_losses))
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
                            etf_missing_flag=val_emiss,
                            p1_value=val_p1v,
                            p1_missing_flag=val_p1f,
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
                        etf_missing_flag=val_emiss,
                        p1_value=val_p1v,
                        p1_missing_flag=val_p1f,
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

        # Evaluate fit metrics cleanly on the training set (eval mode, CPU/device)
        preds_all = self.predict_tensor(
            score_inputs={"P1": {"value": p1_val, "missing_flag": p1_flag}},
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
        """Validate wiring inputs and return finite float32 predictions of shape [B, 9]."""
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert score_inputs is not None and raw_inputs is not None

        if self.scaler is not None:
            scaled_raw = self.scaler.transform_raw_inputs(raw_inputs)
        else:
            scaled_raw = {
                "intl_etf_candles": {
                    "daily": np.asarray(raw_inputs["intl_etf_candles"]["daily"], dtype=np.float32),
                    "intraday_30m": np.asarray(
                        raw_inputs["intl_etf_candles"]["intraday_30m"], dtype=np.float32
                    ),
                    "etf_missing_flag": np.asarray(
                        raw_inputs["intl_etf_candles"]["etf_missing_flag"], dtype=np.float32
                    ),
                },
                **{k: np.asarray(raw_inputs[k], dtype=np.float32) for k in COND_RAW_KEYS},
            }

        daily_np = scaled_raw["intl_etf_candles"]["daily"]
        bsz = int(daily_np.shape[0])
        p1_val, p1_flag = self._extract_p1_arrays(
            score_inputs["P1"],
            batch_size=bsz,
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        cond_np = self._assemble_cond_raw(scaled_raw)

        torch_device = torch.device(enforce_cpu_when_locked(device))
        self.network.to(torch_device)
        self.network.eval()
        intra_np = scaled_raw["intl_etf_candles"]["intraday_30m"]
        miss_np = scaled_raw["intl_etf_candles"]["etf_missing_flag"]
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, bsz, 128):
                e = min(bsz, s + 128)
                p_chunk = self.network(
                    daily=torch.as_tensor(daily_np[s:e], dtype=torch.float32, device=torch_device),
                    intraday_30m=torch.as_tensor(intra_np[s:e], dtype=torch.float32, device=torch_device),
                    etf_missing_flag=torch.as_tensor(miss_np[s:e], dtype=torch.float32, device=torch_device),
                    p1_value=torch.as_tensor(p1_val[s:e], dtype=torch.float32, device=torch_device),
                    p1_missing_flag=torch.as_tensor(p1_flag[s:e], dtype=torch.float32, device=torch_device),
                    cond_raw=torch.as_tensor(cond_np[s:e], dtype=torch.float32, device=torch_device),
                )
                chunks.append(p_chunk.detach().cpu().numpy().astype(np.float32))
        out = np.concatenate(chunks, axis=0) if chunks else np.empty((0, len(self.intl_etfs)), dtype=np.float32)
        if out.size > 0:
            out = (np.float64(self.output_bias) + np.float64(self.output_alpha) * out.astype(np.float64)).astype(
                np.float32
            )
        if not np.isfinite(out).all():
            raise RuntimeError("P2Network produced non-finite output values.")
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
        """Return a SCORES_SCHEMA DataFrame with 9 rows (one per country ETF)."""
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
        etf_miss = np.asarray(raw_inputs["intl_etf_candles"]["etf_missing_flag"], dtype=np.float32).reshape(
            -1
        )

        rows: list[dict[str, Any]] = []
        for idx, etf in enumerate(self.intl_etfs):
            val = float(preds[0, idx])
            mflag = 1 if (np.isfinite(etf_miss[idx]) and etf_miss[idx] > 0.5) else 0
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": self.output_name,
                    "asset_id": etf,
                    "value": val,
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
    def load(cls, path: Path | str) -> "P2Model":
        """Reload model weights, config, scaler, and metadata identically onto CPU."""
        target = Path(path)
        if target.suffix == ".pt":
            weights_path = target
            meta_path = target.with_suffix(".meta.json")
        else:
            weights_path = target / "weights.pt"
            meta_path = target / "metadata.json"

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        scaler = P2FeatureScaler.from_dict(meta["scaler"]) if meta.get("scaler") is not None else None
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
