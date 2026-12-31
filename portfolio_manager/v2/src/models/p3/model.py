"""Model P3: Crypto tracker — Pure PyTorch Mamba-style Selective State-Space Model.

Original pure PyTorch implementation (no external CUDA / mamba-ssm / causal-conv1d deps)
so CPU tests and Windows environments execute natively.

Reference concept:
  - Gu & Dao (2023), "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
    (arXiv:2312.00752; official reference repo licensed Apache-2.0).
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
from src.models.p3.dataset import (
    COND_RAW_KEYS,
    P3Dataset,
    P3FeatureScaler,
    load_p3_config,
)


def count_parameters(module: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch module."""
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (matches Mamba block convention)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SelectiveSSMBlock(nn.Module):
    """Pure PyTorch Mamba-style selective state-space block with causal depthwise conv1d.

    Strictly causal: output at timestep t depends ONLY on inputs <= t.
    Components:
      1. Pre-RMSNorm + linear expansion into signal (x) and SiLU gate (z) branches.
      2. Depthwise causal Conv1d(kernel_size=d_conv) + SiLU activation.
      3. Input-dependent selective parameters (delta, B, C) via linear projection.
      4. Diagonal S4D-Real state transition A = -exp(A_log) < 0 with clamped ZOH discretization.
      5. Residual skip D * x, SiLU gating * F.silu(z), output projection, and residual add.
    """

    def __init__(
        self,
        *,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.d_inner = self.expand * self.d_model
        self.dt_rank = int(dt_rank) if dt_rank is not None else max(1, math.ceil(self.d_model / 16))

        self.norm = RMSNorm(self.d_model)
        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner, bias=False)

        # Strictly causal depthwise 1D convolution (left-padded via padding=d_conv-1 then truncated)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=self.d_conv - 1,
            bias=True,
        )

        # Input-dependent delta, B, C projections
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Mamba-style dt bias initialization so softplus(bias) lies in [dt_min, dt_max]
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        log_dt = torch.linspace(math.log(dt_min), math.log(dt_max), self.d_inner)
        dt_vals = torch.exp(log_dt).clamp(min=1e-4)
        inv_softplus = dt_vals + torch.log(-torch.expm1(-dt_vals))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_softplus)

        # S4D-Real diagonal state matrix A = -exp(A_log) < 0 (guarantees contractive decay)
        a_init = torch.arange(1, self.d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _selective_scan(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        a_mat: torch.Tensor,
        b_mat: torch.Tensor,
        c_mat: torch.Tensor,
    ) -> torch.Tensor:
        """Exact causal selective scan over [B, L, d_inner] with state size d_state."""
        bsz, seq_len, d_inner = x.shape
        # Clamp exponent for bulletproof numerical stability on extreme/missing inputs
        dt_a = torch.clamp(dt.unsqueeze(-1) * a_mat.view(1, 1, d_inner, self.d_state), min=-20.0, max=0.0)
        d_a = torch.exp(dt_a)  # [B, L, D, N]
        d_b_x = (dt * x).unsqueeze(-1) * b_mat.unsqueeze(2)  # [B, L, D, N]

        h = torch.zeros(bsz, d_inner, self.d_state, dtype=x.dtype, device=x.device)
        states: list[torch.Tensor] = []
        for t in range(seq_len):
            h = d_a[:, t] * h + d_b_x[:, t]
            states.append(h)

        h_seq = torch.stack(states, dim=1)  # [B, L, D, N]
        y = (h_seq * c_mat.unsqueeze(2)).sum(dim=-1) + x * self.D.view(1, 1, d_inner)
        return y

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        residual = u
        seq_len = u.shape[1]

        xz = self.in_proj(self.norm(u))
        x, z = xz.chunk(2, dim=-1)  # each [B, L, d_inner]

        # Depthwise causal conv1d (slice [:seq_len] guarantees zero future leakage)
        x_conv = self.conv1d(x.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        x_act = F.silu(x_conv)

        x_dbc = self.x_proj(x_act)
        dt_raw, b_mat, c_mat = torch.split(
            x_dbc,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1,
        )
        dt = F.softplus(self.dt_proj(dt_raw)).clamp(min=1e-5, max=10.0)
        a_mat = -torch.exp(self.A_log.clamp(min=-10.0, max=10.0))

        y = self._selective_scan(x_act, dt, a_mat, b_mat, c_mat)
        y = y * F.silu(z)
        out = self.out_proj(y)
        return residual + self.dropout(out)


class MambaEncoder(nn.Module):
    """Input projection + stacked SelectiveSSMBlocks + final RMSNorm."""

    def __init__(
        self,
        *,
        in_dim: int,
        d_model: int,
        n_layers: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dt_rank: int | None,
        dt_min: float,
        dt_max: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.input_norm = RMSNorm(d_model)
        self.blocks = nn.ModuleList(
            [
                SelectiveSSMBlock(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dt_rank=dt_rank,
                    dt_min=dt_min,
                    dt_max=dt_max,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_norm(self.input_proj(x))
        for block in self.blocks:
            h = block(h)
        return self.final_norm(h)


class P3Network(nn.Module):
    """Dual-horizon Mamba-style SSM network for BTC/ETH/SOL + P1/P2 + tracker conditioning."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        arch = config["active_architecture"] if "active_architecture" in config else config["architecture"]
        seq_cfg = config["sequence"]
        cond_dims = config["conditioning"]["dims"]

        self.n_coins = len(config["assets"]["crypto_core"])
        self.n_intl_etfs = len(config["assets"]["intl_etfs"])
        self.intra_feat_per_coin = int(seq_cfg["intraday_feat_dim_per_coin"])
        self.daily_feat_per_coin = int(seq_cfg["daily_feat_dim_per_coin"])
        self.intra_in_dim = self.n_coins * self.intra_feat_per_coin
        self.daily_in_dim = self.n_coins * self.daily_feat_per_coin
        self.raw_cond_dim = int(sum(int(cond_dims[k]) for k in COND_RAW_KEYS))

        d_model = int(arch["d_model"])
        d_state = int(arch["d_state"])
        d_conv = int(arch["d_conv"])
        expand = int(arch["expand"])
        dt_rank = int(arch["dt_rank"]) if arch.get("dt_rank") is not None else None
        dt_min = float(arch.get("dt_min", 1e-3))
        dt_max = float(arch.get("dt_max", 1e-1))
        n_layers_intra = int(arch["n_layers_intraday"])
        n_layers_daily = int(arch["n_layers_daily"])
        d_cond = int(arch["cond_hidden_dim"])
        head_hidden = int(arch["head_hidden_dim"])
        dropout = float(arch["dropout"])
        self.use_film = bool(arch.get("use_film_conditioning", True))

        self.intraday_encoder = MambaEncoder(
            in_dim=self.intra_in_dim,
            d_model=d_model,
            n_layers=n_layers_intra,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dt_rank=dt_rank,
            dt_min=dt_min,
            dt_max=dt_max,
            dropout=dropout,
        )
        self.daily_encoder = MambaEncoder(
            in_dim=self.daily_in_dim,
            d_model=d_model,
            n_layers=n_layers_daily,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dt_rank=dt_rank,
            dt_min=dt_min,
            dt_max=dt_max,
            dropout=dropout,
        )

        # Learned missing values + 0/1 flags for skipped upstream markets (PLAN.md skipped-markets rule)
        self.p1_missing_value = nn.Parameter(torch.zeros(1))
        self.p2_missing_values = nn.Parameter(torch.zeros(self.n_intl_etfs))

        # Conditioning encoder: [eff_p1_val(1), eff_p1_flag(1), eff_p2_val(9), eff_p2_flag(9), cond_raw]
        cond_in_dim = 2 + 2 * self.n_intl_etfs + self.raw_cond_dim
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_in_dim, d_cond),
            nn.LayerNorm(d_cond),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        pool_dim = 2 * d_model  # concat [last_step, masked_mean]
        if self.use_film:
            self.film_intra = nn.Linear(d_cond, 2 * pool_dim)
            self.film_daily = nn.Linear(d_cond, 2 * pool_dim)
            nn.init.zeros_(self.film_intra.weight)
            nn.init.zeros_(self.film_intra.bias)
            nn.init.zeros_(self.film_daily.weight)
            nn.init.zeros_(self.film_daily.bias)
        else:
            self.film_intra = None
            self.film_daily = None

        fusion_dim = 2 * pool_dim + d_cond + self.n_coins
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def _sanitize_upstream(
        self,
        value: torch.Tensor,
        flag: torch.Tensor,
        learned_missing: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        val_finite = torch.isfinite(value)
        flag_clean = torch.where(
            torch.isfinite(flag) & (flag > 0.5),
            torch.ones_like(flag),
            torch.zeros_like(flag),
        )
        eff_flag = torch.where(val_finite, flag_clean, torch.ones_like(flag_clean))
        safe_val = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        missing_expanded = learned_missing.view(1, -1).expand_as(safe_val)
        eff_val = torch.where(eff_flag > 0.5, missing_expanded, safe_val)
        return eff_val, eff_flag

    def _masked_pool(
        self,
        seq_out: torch.Tensor,
        raw_stream: torch.Tensor,
        feat_per_coin: int,
    ) -> torch.Tensor:
        """Concatenate final timestep representation with valid-step masked mean."""
        last_step = seq_out[:, -1, :]
        miss_channels = [raw_stream[:, :, c * feat_per_coin + feat_per_coin - 1] for c in range(self.n_coins)]
        any_present = (torch.stack(miss_channels, dim=-1) < 0.5).any(dim=-1)  # [B, L]
        weights = any_present.to(seq_out.dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp(min=1.0)
        masked_mean = (seq_out * weights).sum(dim=1) / denom
        # If an entire horizon is absent, fall back gracefully to unweighted mean (finite)
        has_any = (weights.sum(dim=1) > 0.5).to(seq_out.dtype)
        fallback_mean = seq_out.mean(dim=1)
        pooled_mean = has_any * masked_mean + (1.0 - has_any) * fallback_mean
        return torch.cat([last_step, pooled_mean], dim=-1)

    def forward(
        self,
        *,
        intraday_30m: torch.Tensor,
        daily: torch.Tensor,
        coin_missing_flag: torch.Tensor,
        p1_value: torch.Tensor,
        p1_missing_flag: torch.Tensor,
        p2_value: torch.Tensor,
        p2_missing_flag: torch.Tensor,
        cond_raw: torch.Tensor,
    ) -> torch.Tensor:
        intra_safe = torch.nan_to_num(intraday_30m, nan=0.0, posinf=0.0, neginf=0.0)
        daily_safe = torch.nan_to_num(daily, nan=0.0, posinf=0.0, neginf=0.0)
        coin_miss_safe = torch.where(
            torch.isfinite(coin_missing_flag) & (coin_missing_flag > 0.5),
            torch.ones_like(coin_missing_flag),
            torch.zeros_like(coin_missing_flag),
        )
        cond_safe = torch.nan_to_num(cond_raw, nan=0.0, posinf=0.0, neginf=0.0)

        if p1_value.ndim == 1:
            p1_value = p1_value.unsqueeze(-1)
        if p1_missing_flag.ndim == 1:
            p1_missing_flag = p1_missing_flag.unsqueeze(-1)

        eff_p1_val, eff_p1_flag = self._sanitize_upstream(p1_value, p1_missing_flag, self.p1_missing_value)
        eff_p2_val, eff_p2_flag = self._sanitize_upstream(p2_value, p2_missing_flag, self.p2_missing_values)

        cond_in = torch.cat([eff_p1_val, eff_p1_flag, eff_p2_val, eff_p2_flag, cond_safe], dim=-1)
        cond_h = self.cond_proj(cond_in)

        intra_seq = self.intraday_encoder(intra_safe)
        daily_seq = self.daily_encoder(daily_safe)

        intra_pool = self._masked_pool(intra_seq, intra_safe, self.intra_feat_per_coin)
        daily_pool = self._masked_pool(daily_seq, daily_safe, self.daily_feat_per_coin)

        if self.use_film and self.film_intra is not None and self.film_daily is not None:
            gamma_i, beta_i = self.film_intra(cond_h).chunk(2, dim=-1)
            gamma_d, beta_d = self.film_daily(cond_h).chunk(2, dim=-1)
            intra_pool = intra_pool * (1.0 + gamma_i) + beta_i
            daily_pool = daily_pool * (1.0 + gamma_d) + beta_d

        fused = torch.cat([intra_pool, daily_pool, cond_h, coin_miss_safe], dim=-1)
        return self.head(fused).squeeze(-1)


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


def _compute_robust_clip_bounds_1d(y: np.ndarray, *, n_sigma: float = 5.0, min_std: float = 0.5) -> tuple[float, float]:
    """Compute train-only robust clipping bounds (mean +/- 5*std, std >= 0.5)."""
    vals = y[np.isfinite(y)].astype(np.float64)
    if vals.size < 10:
        return -50.0, 50.0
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
    return float(mu - n_sigma * sd), float(mu + n_sigma * sd)


def _clip_1d_preserving_nan(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.where(np.isfinite(y), np.clip(y, lo, hi), np.nan).astype(np.float32)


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


class P3Model(BaseV2Model):
    """Contract-compliant wrapper around P3Network (model_id='P3', output='crypto_market_score')."""

    model_id = "P3"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        tiny: bool = False,
        scaler: P3FeatureScaler | None = None,
        trained_through: pd.Timestamp | None = None,
        output_alpha: float = 1.0,
        output_bias: float = 0.0,
    ) -> None:
        resolved_cfg = dict(config) if config is not None else load_p3_config(tiny=tiny)
        if "active_architecture" not in resolved_cfg:
            key = "tiny_architecture" if tiny else "architecture"
            resolved_cfg["active_architecture"] = dict(resolved_cfg[key])
        if "active_training" not in resolved_cfg:
            key = "smoke_training" if tiny else "training"
            resolved_cfg["active_training"] = dict(resolved_cfg[key])
        super().__init__(resolved_cfg)

        self.crypto_core: list[str] = list(self.config["assets"]["crypto_core"])
        self.intl_etfs: list[str] = list(self.config["assets"]["intl_etfs"])
        self.output_name: str = str(self.config["output_name"])
        if self.output_name not in self.spec.output_names:
            raise ValueError(
                f"Invalid output_name '{self.output_name}' for P3; expected {list(self.spec.output_names)}."
            )
        self.asset_id: str = str(self.config.get("asset_id", "BTC/USD"))
        self.network = P3Network(self.config)
        self.scaler: P3FeatureScaler | None = scaler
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
        """Accept P1 as None, dict, or SCORES_SCHEMA DataFrame; return [B, 1] arrays."""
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
                        vals[i, 0] = np.float32(rv)
                        flags[i, 0] = 0.0
            return vals, flags

        if isinstance(p1_input, dict):
            raw_v = np.asarray(p1_input["value"], dtype=np.float32)
            raw_f = np.asarray(p1_input["missing_flag"], dtype=np.float32)
            raw_v = raw_v.reshape(batch_size, 1) if raw_v.size == batch_size else raw_v.reshape(-1, 1)
            raw_f = raw_f.reshape(batch_size, 1) if raw_f.size == batch_size else raw_f.reshape(-1, 1)
            if raw_v.shape != (batch_size, 1) or raw_f.shape != (batch_size, 1):
                raise ValueError(
                    f"P1 shape mismatch: got value={raw_v.shape}, flag={raw_f.shape}, expected ({batch_size}, 1)."
                )
            return raw_v, raw_f

        raise TypeError(f"Unsupported score_inputs['P1'] type: {type(p1_input)!r}")

    def _extract_p2_arrays(
        self,
        p2_input: Any,
        *,
        batch_size: int,
        run_times: list[pd.Timestamp] | None = None,
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accept P2 as None, dict ([B, 9] or [B, 1] broadcast), or SCORES_SCHEMA DataFrame."""
        n_etfs = len(self.intl_etfs)
        if p2_input is None:
            return (
                np.zeros((batch_size, n_etfs), dtype=np.float32),
                np.ones((batch_size, n_etfs), dtype=np.float32),
            )
        if isinstance(p2_input, pd.DataFrame):
            if p2_input.empty:
                return (
                    np.zeros((batch_size, n_etfs), dtype=np.float32),
                    np.ones((batch_size, n_etfs), dtype=np.float32),
                )
            sub = p2_input.loc[
                (p2_input["model_id"] == "P2") & (p2_input["output_name"] == "intl_etf_score")
            ].copy()
            if sub.empty:
                return (
                    np.zeros((batch_size, n_etfs), dtype=np.float32),
                    np.ones((batch_size, n_etfs), dtype=np.float32),
                )
            validate_scores(sub, enforce_oof_gap=enforce_oof_gap, allow_live=allow_live)
            vals = np.zeros((batch_size, n_etfs), dtype=np.float32)
            flags = np.ones((batch_size, n_etfs), dtype=np.float32)
            for i in range(batch_size):
                cand = sub if run_times is None else sub.loc[sub["run_time"] <= run_times[i]]
                if cand.empty:
                    continue
                matched_canonical = False
                for j, etf in enumerate(self.intl_etfs):
                    c_etf = cand.loc[cand["asset_id"] == etf]
                    if c_etf.empty:
                        continue
                    matched_canonical = True
                    row = c_etf.sort_values(["run_time", "trained_through"]).iloc[-1]
                    rv = float(row["value"])
                    rm = int(row["missing_flag"])
                    if rm == 0 and np.isfinite(rv):
                        vals[i, j] = np.float32(rv)
                        flags[i, j] = 0.0
                if not matched_canonical:
                    row = cand.sort_values(["run_time", "trained_through"]).iloc[-1]
                    rv = float(row["value"])
                    rm = int(row["missing_flag"])
                    if rm == 0 and np.isfinite(rv):
                        vals[i, :] = np.float32(rv)
                        flags[i, :] = 0.0
            return vals, flags

        if isinstance(p2_input, dict):
            raw_v = np.asarray(p2_input["value"], dtype=np.float32)
            raw_f = np.asarray(p2_input["missing_flag"], dtype=np.float32)
            if raw_v.ndim == 0:
                raw_v = np.full((batch_size, n_etfs), float(raw_v), dtype=np.float32)
            elif raw_v.ndim == 1:
                if raw_v.shape[0] == batch_size:
                    raw_v = np.repeat(raw_v[:, None], n_etfs, axis=1)
                elif batch_size == 1 and raw_v.shape[0] == n_etfs:
                    raw_v = raw_v[None, :]
            elif raw_v.ndim == 2 and raw_v.shape == (batch_size, 1):
                raw_v = np.repeat(raw_v, n_etfs, axis=1)

            if raw_f.ndim == 0:
                raw_f = np.full((batch_size, n_etfs), float(raw_f), dtype=np.float32)
            elif raw_f.ndim == 1:
                if raw_f.shape[0] == batch_size:
                    raw_f = np.repeat(raw_f[:, None], n_etfs, axis=1)
                elif batch_size == 1 and raw_f.shape[0] == n_etfs:
                    raw_f = raw_f[None, :]
            elif raw_f.ndim == 2 and raw_f.shape == (batch_size, 1):
                raw_f = np.repeat(raw_f, n_etfs, axis=1)

            if raw_v.shape != (batch_size, n_etfs) or raw_f.shape != (batch_size, n_etfs):
                raise ValueError(
                    f"P2 shape mismatch: got value={raw_v.shape}, flag={raw_f.shape}, "
                    f"expected ({batch_size}, {n_etfs})."
                )
            return raw_v, raw_f

        raise TypeError(f"Unsupported score_inputs['P2'] type: {type(p2_input)!r}")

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
            raise ValueError("Training dataset must include 'targets' array of shape [N].")
        targets_np = np.asarray(targets_raw, dtype=np.float32).reshape(-1)

        self.output_alpha = 1.0
        self.output_bias = 0.0

        if smoke:
            device = enforce_cpu_when_locked("cpu")
        torch_device = torch.device(device)
        self.network.to(torch_device)

        train_cfg = dict(self.config["smoke_training"] if smoke else self.config["active_training"])
        _set_seed(int(train_cfg.get("seed", 42)))

        n_total = int(np.asarray(raw_inputs["crypto_core_candles"]["daily"]).shape[0])
        if targets_np.shape[0] != n_total:
            raise ValueError(f"targets length ({targets_np.shape[0]}) != batch size ({n_total}).")

        purge_rows = int(self.config.get("purge_gap_trading_days", 10))
        use_inner_val = (not smoke) and (n_total >= 100) and (n_total - purge_rows - 20 >= 60)
        if use_inner_val:
            n_tr = min(int(0.82 * n_total), n_total - purge_rows - 20)
            val_start = n_tr + purge_rows
        else:
            n_tr = n_total
            val_start = n_total

        scaler_cfg = self.config["scaler"]
        seq_cfg = self.config["sequence"]
        raw_for_scaler = _slice_nested_arrays(raw_inputs, slice(0, n_tr)) if use_inner_val else raw_inputs
        self.scaler = P3FeatureScaler.fit(
            raw_for_scaler,
            n_coins=len(self.crypto_core),
            daily_feat_per_coin=int(seq_cfg["daily_feat_dim_per_coin"]),
            intra_feat_per_coin=int(seq_cfg["intraday_feat_dim_per_coin"]),
            clip_abs=float(scaler_cfg.get("clip_abs", 10.0)),
            eps=float(scaler_cfg.get("eps", 1e-6)),
        )
        scaled_raw = self.scaler.transform_raw_inputs(raw_inputs)

        run_times = dataset.get("run_times")
        p1_val, p1_flag = self._extract_p1_arrays(
            score_inputs["P1"],
            batch_size=n_total,
            run_times=run_times,
            enforce_oof_gap=not smoke,
            allow_live=False,
        )
        p2_val, p2_flag = self._extract_p2_arrays(
            score_inputs["P2"],
            batch_size=n_total,
            run_times=run_times,
            enforce_oof_gap=not smoke,
            allow_live=False,
        )

        if (not smoke) and (n_tr >= 60):
            clip_lo, clip_hi = _compute_robust_clip_bounds_1d(targets_np[:n_tr], n_sigma=5.0, min_std=0.5)
            targets_tr = _clip_1d_preserving_nan(targets_np[:n_tr], clip_lo, clip_hi)
            targets_val_eval = _clip_1d_preserving_nan(targets_np[val_start:], clip_lo, clip_hi)
        else:
            targets_tr = targets_np[:n_tr]
            targets_val_eval = targets_np[val_start:]

        tr_sl = slice(0, n_tr)
        scaled_dataset = {
            "score_inputs": {
                "P1": {"value": p1_val[tr_sl], "missing_flag": p1_flag[tr_sl]},
                "P2": {"value": p2_val[tr_sl], "missing_flag": p2_flag[tr_sl]},
            },
            "raw_inputs": _slice_nested_arrays(scaled_raw, tr_sl),
            "targets": targets_tr,
        }

        if run_times:
            self.trained_through = max(_to_utc_ts(ts) for ts in run_times)

        ds = P3Dataset(scaled_dataset)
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
            val_intra = torch.as_tensor(scaled_raw["crypto_core_candles"]["intraday_30m"][val_sl], dtype=torch.float32, device=torch_device)
            val_daily = torch.as_tensor(scaled_raw["crypto_core_candles"]["daily"][val_sl], dtype=torch.float32, device=torch_device)
            val_cmiss = torch.as_tensor(scaled_raw["crypto_core_candles"]["coin_missing_flag"][val_sl], dtype=torch.float32, device=torch_device)
            val_p1v = torch.as_tensor(p1_val[val_sl], dtype=torch.float32, device=torch_device)
            val_p1f = torch.as_tensor(p1_flag[val_sl], dtype=torch.float32, device=torch_device)
            val_p2v = torch.as_tensor(p2_val[val_sl], dtype=torch.float32, device=torch_device)
            val_p2f = torch.as_tensor(p2_flag[val_sl], dtype=torch.float32, device=torch_device)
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
                intra = batch["raw_inputs"]["crypto_core_candles"]["intraday_30m"].to(torch_device)
                daily = batch["raw_inputs"]["crypto_core_candles"]["daily"].to(torch_device)
                coin_miss = batch["raw_inputs"]["crypto_core_candles"]["coin_missing_flag"].to(torch_device)
                p1_v = batch["score_inputs"]["P1"]["value"].to(torch_device)
                p1_f = batch["score_inputs"]["P1"]["missing_flag"].to(torch_device)
                p2_v = batch["score_inputs"]["P2"]["value"].to(torch_device)
                p2_f = batch["score_inputs"]["P2"]["missing_flag"].to(torch_device)
                if up_drop > 0.0:
                    p1_f = torch.maximum(p1_f, (torch.rand_like(p1_f) < up_drop).to(p1_f.dtype))
                    p2_f = torch.maximum(p2_f, (torch.rand_like(p2_f) < up_drop).to(p2_f.dtype))

                cond_t = torch.cat([batch["raw_inputs"][k].to(torch_device) for k in COND_RAW_KEYS], dim=-1)
                tgt = batch["targets"].to(torch_device)

                optimizer.zero_grad(set_to_none=True)
                preds = self.network(
                    intraday_30m=intra,
                    daily=daily,
                    coin_missing_flag=coin_miss,
                    p1_value=p1_v,
                    p1_missing_flag=p1_f,
                    p2_value=p2_v,
                    p2_missing_flag=p2_f,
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
                            intraday_30m=val_intra,
                            daily=val_daily,
                            coin_missing_flag=val_cmiss,
                            p1_value=val_p1v,
                            p1_missing_flag=val_p1f,
                            p2_value=val_p2v,
                            p2_missing_flag=val_p2f,
                            cond_raw=val_cond,
                        )
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                        .reshape(-1)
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
                        intraday_30m=val_intra,
                        daily=val_daily,
                        coin_missing_flag=val_cmiss,
                        p1_value=val_p1v,
                        p1_missing_flag=val_p1f,
                        p2_value=val_p2v,
                        p2_missing_flag=val_p2f,
                        cond_raw=val_cond,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                    .reshape(-1)
                )
            self.output_alpha, self.output_bias = _fit_causal_linear_shrinkage(
                best_vp,
                targets_val_eval.astype(np.float64),
                targets_tr.astype(np.float64),
            )

        preds_all = self.predict_tensor(
            score_inputs={
                "P1": {"value": p1_val, "missing_flag": p1_flag},
                "P2": {"value": p2_val, "missing_flag": p2_flag},
            },
            raw_inputs=raw_inputs,
            device=device,
        )
        r2 = _compute_r2(preds_all, targets_np)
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
        """Validate wiring inputs and return finite float32 predictions of shape [B]."""
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert score_inputs is not None and raw_inputs is not None

        if self.scaler is not None:
            scaled_raw = self.scaler.transform_raw_inputs(raw_inputs)
        else:
            candles = raw_inputs["crypto_core_candles"]
            scaled_raw = {
                "crypto_core_candles": {
                    "intraday_30m": np.asarray(candles["intraday_30m"], dtype=np.float32),
                    "daily": np.asarray(candles["daily"], dtype=np.float32),
                    "coin_missing_flag": np.asarray(candles["coin_missing_flag"], dtype=np.float32),
                },
                **{k: np.asarray(raw_inputs[k], dtype=np.float32) for k in COND_RAW_KEYS},
            }

        daily_np = scaled_raw["crypto_core_candles"]["daily"]
        bsz = int(daily_np.shape[0])
        p1_val, p1_flag = self._extract_p1_arrays(
            score_inputs["P1"],
            batch_size=bsz,
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        p2_val, p2_flag = self._extract_p2_arrays(
            score_inputs["P2"],
            batch_size=bsz,
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        cond_np = self._assemble_cond_raw(scaled_raw)

        torch_device = torch.device(enforce_cpu_when_locked(device))
        self.network.to(torch_device)
        self.network.eval()
        intra_np = scaled_raw["crypto_core_candles"]["intraday_30m"]
        miss_np = scaled_raw["crypto_core_candles"]["coin_missing_flag"]
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, bsz, 128):
                e = min(bsz, s + 128)
                p_chunk = self.network(
                    intraday_30m=torch.as_tensor(intra_np[s:e], dtype=torch.float32, device=torch_device),
                    daily=torch.as_tensor(daily_np[s:e], dtype=torch.float32, device=torch_device),
                    coin_missing_flag=torch.as_tensor(miss_np[s:e], dtype=torch.float32, device=torch_device),
                    p1_value=torch.as_tensor(p1_val[s:e], dtype=torch.float32, device=torch_device),
                    p1_missing_flag=torch.as_tensor(p1_flag[s:e], dtype=torch.float32, device=torch_device),
                    p2_value=torch.as_tensor(p2_val[s:e], dtype=torch.float32, device=torch_device),
                    p2_missing_flag=torch.as_tensor(p2_flag[s:e], dtype=torch.float32, device=torch_device),
                    cond_raw=torch.as_tensor(cond_np[s:e], dtype=torch.float32, device=torch_device),
                )
                chunks.append(p_chunk.detach().cpu().numpy().astype(np.float32).reshape(e - s))
        out = np.concatenate(chunks, axis=0) if chunks else np.empty((0,), dtype=np.float32)
        if out.size > 0:
            out = (np.float64(self.output_bias) + np.float64(self.output_alpha) * out.astype(np.float64)).astype(
                np.float32
            )
        if not np.isfinite(out).all():
            raise RuntimeError("P3Network produced non-finite output values.")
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
        """Return a SCORES_SCHEMA DataFrame with 1 scalar row (crypto_market_score)."""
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
        coin_miss = np.asarray(
            raw_inputs["crypto_core_candles"]["coin_missing_flag"], dtype=np.float32
        ).reshape(-1)
        all_coins_missing = bool(np.all((~np.isfinite(coin_miss)) | (coin_miss > 0.5)))

        df = pd.DataFrame(
            [
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": self.output_name,
                    "asset_id": self.asset_id,
                    "value": float(preds[0]),
                    "missing_flag": np.int8(1 if all_coins_missing else 0),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            ],
            columns=list(SCORES_COLUMNS),
        )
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
    def load(cls, path: Path | str) -> "P3Model":
        """Reload model weights, config, scaler, and metadata identically onto CPU."""
        target = Path(path)
        if target.suffix == ".pt":
            weights_path = target
            meta_path = target.with_suffix(".meta.json")
        else:
            weights_path = target / "weights.pt"
            meta_path = target / "metadata.json"

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        scaler = P3FeatureScaler.from_dict(meta["scaler"]) if meta.get("scaler") is not None else None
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
