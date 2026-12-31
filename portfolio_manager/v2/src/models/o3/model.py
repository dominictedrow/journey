"""Model O3: CoFinDiff-style conditional diffusion trajectory generator (pure PyTorch).

Architecture notes:
- Conditional DDPM/DDIM diffusion over 2-channel step log-returns:
    ch0 = intraday (stocks) or 2-hour continuous (crypto) log-return
    ch1 = explicit session-boundary overnight jump log-return (stocks only; masked to 0 elsewhere)
- Dilated gated residual 1D WaveNet denoiser (DiffWave / CoFinDiff style) with FiLM conditioning,
  handling BOTH 130-step equity (10 trading days x 30m) and 168-step crypto (14 days x 2h) horizons
  with zero odd-length pooling mismatches.
- Conditioning vector encodes exact WIRING_TABLE['O3'] upstream scores (with learned missing values
  + 0/1 flags), dual-resolution causal asset candles, and dual-mode order book (L1 top-of-book
  for stocks, L2+ full depth for crypto).
- Exposes BOTH ``sample_paths(...) -> np.ndarray [n_paths, horizon_steps]`` (for downstream O4)
  and ``predict(...) -> pd.DataFrame`` conforming strictly to ``SCORES_SCHEMA``.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.o3.dataset import (
    O3ScalerState,
    build_overnight_mask,
    build_structural_features,
    horizon_steps_for_type,
    infer_asset_type,
    inputs_to_arrays,
    load_o3_config,
)
from src.models.o3.garch import empirical_crps


@dataclass
class CalibratedO3ScalerState(O3ScalerState):
    """O3ScalerState extended with leak-free purged inner-tail dispersion & drift calibration."""

    vol_temp_equity: float = 1.0
    vol_temp_crypto: float = 1.0
    drift_scale_equity: float = 1.0
    drift_scale_crypto: float = 1.0

    @classmethod
    def from_base(
        cls,
        base: O3ScalerState,
        *,
        vol_temp_equity: float = 1.0,
        vol_temp_crypto: float = 1.0,
        drift_scale_equity: float = 1.0,
        drift_scale_crypto: float = 1.0,
    ) -> "CalibratedO3ScalerState":
        payload = base.to_dict()
        payload.update(
            {
                "vol_temp_equity": float(vol_temp_equity),
                "vol_temp_crypto": float(vol_temp_crypto),
                "drift_scale_equity": float(drift_scale_equity),
                "drift_scale_crypto": float(drift_scale_crypto),
            }
        )
        return cls(**payload)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibratedO3ScalerState":
        allowed = {
            "intra_ret_mean",
            "intra_ret_std",
            "jump_ret_mean",
            "jump_ret_std",
            "crypto_ret_mean",
            "crypto_ret_std",
            "daily_mean",
            "daily_std",
            "intra_mean",
            "intra_std",
            "ob_mean",
            "ob_std",
            "clip",
            "vol_temp_equity",
            "vol_temp_crypto",
            "drift_scale_equity",
            "drift_scale_crypto",
        }
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


def compute_o3_horizon_cum_log_ret_bound(
    horizon_steps: int,
    step_vol_scale: float,
    *,
    mult: float = 4.5,
    min_bound: float = 0.35,
    max_bound: float = 2.2,
) -> float:
    """Causal volatility-scaled cumulative log-return bound `±min(2.2, max(0.35, 4.5*sqrt(H)*step_vol_scale))`."""
    h_f = max(float(horizon_steps), 1.0)
    s_f = max(float(step_vol_scale) if math.isfinite(float(step_vol_scale)) else 1e-4, 1e-4)
    raw_bound = float(mult) * math.sqrt(h_f) * s_f
    return float(min(float(max_bound), max(float(min_bound), raw_bound)))


def _postprocess_o3_step_returns_to_paths(
    step_rets: np.ndarray,
    *,
    anchor_price: float,
    is_crypto: bool,
    step_vol_scale: float,
    scaler: O3ScalerState,
    max_abs_log_ret: float,
    horizon_vol_mult: float = 4.5,
    min_cum_bound: float = 0.35,
    max_cum_bound: float = 2.2,
) -> np.ndarray:
    """Apply per-class `(vol_temp, drift_scale)` calibration and causal horizon bound identically for single & batch."""
    vol_temp = float(
        getattr(scaler, "vol_temp_crypto", 1.0) if is_crypto else getattr(scaler, "vol_temp_equity", 1.0)
    )
    drift_scale = float(
        getattr(scaler, "drift_scale_crypto", 1.0) if is_crypto else getattr(scaler, "drift_scale_equity", 1.0)
    )
    sr = np.asarray(step_rets, dtype=np.float64)
    if abs(vol_temp - 1.0) > 1e-9 or abs(drift_scale - 1.0) > 1e-9:
        path_mean = np.mean(sr, axis=0, keepdims=True)
        sr = drift_scale * path_mean + vol_temp * (sr - path_mean)
        sr = np.clip(sr, -float(max_abs_log_ret), float(max_abs_log_ret))
    h_bound = compute_o3_horizon_cum_log_ret_bound(
        int(sr.shape[-1]),
        float(step_vol_scale),
        mult=horizon_vol_mult,
        min_bound=min_cum_bound,
        max_bound=max_cum_bound,
    )
    cum_log_ret = np.clip(np.cumsum(sr, axis=-1), -h_bound, h_bound)
    return (float(anchor_price) * np.exp(cum_log_ret)).astype(np.float64)


def count_parameters(module: nn.Module, *, trainable_only: bool = True) -> int:
    if trainable_only:
        return int(sum(p.numel() for p in module.parameters() if p.requires_grad))
    return int(sum(p.numel() for p in module.parameters()))


def make_beta_schedule(
    num_timesteps: int,
    *,
    schedule: str = "cosine",
    cosine_s: float = 0.008,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
) -> torch.Tensor:
    """Create float32 diffusion beta schedule (cosine from Nichol & Dhariwal 2021, or linear)."""
    mode = str(schedule).lower()
    if mode == "cosine":
        steps = num_timesteps + 1
        x = torch.linspace(0, num_timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / num_timesteps) + cosine_s) / (1.0 + cosine_s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(min=1e-5, max=0.999).to(torch.float32)
    if mode == "linear":
        return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
    raise ValueError(f"Unsupported beta_schedule '{schedule}'. Expected 'cosine' or 'linear'.")


class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal embedding for discrete diffusion timesteps t."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1)
        )
        args = t.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class CandleBranchEncoder(nn.Module):
    """Compact 1D Conv + masked mean/last pooler for candle history tensors."""

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.missing_emb = nn.Parameter(torch.zeros(hidden_dim * 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, F] where last feature is binary missing flag
        bad = (~torch.isfinite(x))
        xc = torch.where(bad, torch.zeros_like(x), x)
        miss = torch.where(bad[..., -1:] | (xc[..., -1:] >= 0.5), torch.ones_like(xc[..., -1:]), torch.zeros_like(xc[..., -1:]))
        vals = xc[..., :-1] * (1.0 - miss)
        inp = torch.cat([vals, miss], dim=-1).transpose(1, 2)  # [B, F, L]

        h = self.conv(inp)  # [B, H, L]
        valid = (1.0 - miss.squeeze(-1)).unsqueeze(1)  # [B, 1, L]
        h_masked = h * valid
        denom = valid.sum(dim=-1).clamp(min=1.0)
        mean_pool = h_masked.sum(dim=-1) / denom
        last_pool = h[:, :, -1]
        pooled = torch.cat([mean_pool, last_pool], dim=-1)

        all_missing = (valid.sum(dim=-1) < 0.5)  # [B, 1]
        return torch.where(all_missing, self.missing_emb.unsqueeze(0).expand_as(pooled), pooled)


class O3ConditionEncoder(nn.Module):
    """Encode O3 wiring inputs: 10 upstream models + dual-resolution candles + L1/L2 OB."""

    def __init__(
        self,
        *,
        daily_feat_dim: int,
        intraday_feat_dim: int,
        ob_feat_dim: int,
        upstream_value_dim: int,
        candle_hidden: int,
        cond_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.upstream_value_dim = upstream_value_dim
        self.upstream_missing_values = nn.Parameter(torch.zeros(upstream_value_dim))
        self.missing_candles_emb = nn.Parameter(torch.zeros(candle_hidden * 4))
        self.missing_ob_emb = nn.Parameter(torch.zeros(candle_hidden))

        self.daily_enc = CandleBranchEncoder(daily_feat_dim, candle_hidden)
        self.intra_enc = CandleBranchEncoder(intraday_feat_dim, candle_hidden)
        self.ob_enc = nn.Sequential(
            nn.Linear(ob_feat_dim, candle_hidden),
            nn.SiLU(),
            nn.Linear(candle_hidden, candle_hidden),
            nn.SiLU(),
        )
        fused_in = (upstream_value_dim * 2) + (candle_hidden * 4) + candle_hidden + 2  # +is_crypto, log_vol
        self.fuse = nn.Sequential(
            nn.Linear(fused_in, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.null_cond_emb = nn.Parameter(torch.zeros(cond_dim))

    def forward(
        self,
        *,
        upstream_values: torch.Tensor,     # [B, 13]
        upstream_flags: torch.Tensor,      # [B, 13]
        daily: torch.Tensor,               # [B, L_d, 6]
        intraday: torch.Tensor,            # [B, L_i, 3]
        ob_features: torch.Tensor,         # [B, 13]
        candles_missing: torch.Tensor,     # [B]
        is_crypto: torch.Tensor,           # [B]
        causal_daily_vol: torch.Tensor,    # [B]
    ) -> torch.Tensor:
        # Sanitize upstream scores with learned missing values + explicit 0/1 flags
        uv_finite = torch.isfinite(upstream_values)
        uf_clean = torch.where(
            torch.isfinite(upstream_flags) & (upstream_flags >= 0.5),
            torch.ones_like(upstream_flags),
            torch.zeros_like(upstream_flags),
        )
        eff_flag = torch.where(uv_finite, uf_clean, torch.ones_like(uf_clean))
        uv_safe = torch.nan_to_num(upstream_values, nan=0.0, posinf=0.0, neginf=0.0)
        eff_val = torch.where(
            eff_flag >= 0.5,
            self.upstream_missing_values.unsqueeze(0).expand_as(uv_safe),
            uv_safe,
        )

        # Candles encoder with whole-branch learned missing embedding
        c_daily = self.daily_enc(daily)
        c_intra = self.intra_enc(intraday)
        c_cat = torch.cat([c_daily, c_intra], dim=-1)
        cm = (torch.nan_to_num(candles_missing, nan=1.0) >= 0.5).unsqueeze(-1)
        c_emb = torch.where(cm, self.missing_candles_emb.unsqueeze(0).expand_as(c_cat), c_cat)

        # Dual-mode order book encoder with whole-branch learned missing embedding
        ob_clean = torch.nan_to_num(ob_features, nan=0.0, posinf=0.0, neginf=0.0)
        ob_miss = ((~torch.isfinite(ob_features[:, 11])) | (ob_clean[:, 11] >= 0.5)).unsqueeze(-1)
        ob_emb_raw = self.ob_enc(ob_clean)
        ob_emb = torch.where(ob_miss, self.missing_ob_emb.unsqueeze(0).expand_as(ob_emb_raw), ob_emb_raw)

        vol_clean = torch.clamp(torch.nan_to_num(causal_daily_vol, nan=0.015), min=1e-5, max=10.0)
        log_vol = torch.log(vol_clean).unsqueeze(-1)
        crypto_ind = torch.clamp(torch.nan_to_num(is_crypto, nan=0.0), min=0.0, max=1.0).unsqueeze(-1)

        fused = torch.cat([eff_val, eff_flag, c_emb, ob_emb, crypto_ind, log_vol], dim=-1)
        return self.fuse(fused)


class FiLMWaveNetBlock(nn.Module):
    """Gated dilated 1D residual block with FiLM scale/shift conditioning."""

    def __init__(
        self,
        hidden_channels: int,
        skip_channels: int,
        cond_dim: int,
        dilation: int,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.norm = nn.GroupNorm(num_groups=min(8, hidden_channels), num_channels=hidden_channels)
        self.film_proj = nn.Linear(cond_dim, hidden_channels * 2)
        self.dilated_conv = nn.Conv1d(
            hidden_channels,
            hidden_channels * 2,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
        )
        self.drop = nn.Dropout(dropout)
        self.res_proj = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1)
        self.skip_proj = nn.Conv1d(hidden_channels, skip_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,          # [B, C, H]
        cond: torch.Tensor,       # [B, cond_dim]
        valid_mask: torch.Tensor, # [B, 1, H]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(x)
        gamma, beta = self.film_proj(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        h = h * valid_mask
        conv_out = self.dilated_conv(h)
        filt, gate = conv_out.chunk(2, dim=1)
        z = torch.tanh(filt) * torch.sigmoid(gate)
        z = self.drop(z) * valid_mask
        res = (x + self.res_proj(z)) * valid_mask
        skip = self.skip_proj(z) * valid_mask
        return res, skip


class CoFinDiffWaveNetDenoiser(nn.Module):
    """CoFinDiff-style 1D conditional WaveNet denoiser supporting 130- and 168-step trajectories."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        inp = cfg["inputs"]
        arch = cfg["architecture"]

        n_traj = int(inp["n_traj_channels"])       # 2
        n_struct = int(inp["n_struct_channels"])   # 4
        hidden = int(arch["hidden_channels"])
        skip_ch = int(arch["skip_channels"])
        cond_dim = int(arch["cond_dim"])
        candle_hidden = int(arch["candle_hidden"])
        dilations = [int(d) for d in arch["dilations"]]
        kernel_size = int(arch.get("kernel_size", 3))
        dropout = float(arch.get("dropout", 0.0))

        self.in_proj = nn.Conv1d(n_traj + n_struct, hidden, kernel_size=1)
        self.t_embed = SinusoidalTimestepEmbedding(cond_dim)
        self.t_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_encoder = O3ConditionEncoder(
            daily_feat_dim=int(inp["daily_feat_dim"]),
            intraday_feat_dim=int(inp["intraday_feat_dim"]),
            ob_feat_dim=int(inp["ob_feat_dim"]),
            upstream_value_dim=int(inp["upstream_value_dim"]),
            candle_hidden=candle_hidden,
            cond_dim=cond_dim,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                FiLMWaveNetBlock(
                    hidden_channels=hidden,
                    skip_channels=skip_ch,
                    cond_dim=cond_dim,
                    dilation=d,
                    kernel_size=kernel_size,
                    dropout=dropout,
                )
                for d in dilations
            ]
        )
        self.out_head = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(skip_ch, skip_ch, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(skip_ch, n_traj, kernel_size=1),
        )

    def encode_condition(self, cond_kwargs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.cond_encoder(**cond_kwargs)

    def forward(
        self,
        x_t: torch.Tensor,          # [B, 2, H]
        t: torch.Tensor,            # [B] int64
        struct_feats: torch.Tensor, # [B, 4, H]
        valid_steps: torch.Tensor,  # [B, H]
        loss_mask: torch.Tensor,    # [B, 2, H]
        cond_emb: torch.Tensor,     # [B, cond_dim]
    ) -> torch.Tensor:
        vm = (valid_steps > 0.5).to(x_t.dtype).unsqueeze(1)  # [B, 1, H]
        lm = (loss_mask > 0.5).to(x_t.dtype)
        inp = torch.cat([x_t * lm, struct_feats * vm], dim=1)
        h = self.in_proj(inp) * vm

        t_emb = self.t_mlp(self.t_embed(t))
        c = t_emb + cond_emb

        skip_sum = torch.zeros(
            (x_t.shape[0], self.blocks[0].skip_proj.out_channels, x_t.shape[2]),
            dtype=x_t.dtype,
            device=x_t.device,
        )
        for block in self.blocks:
            h, skip = block(h, c, vm)
            skip_sum = skip_sum + skip
        skip_sum = skip_sum / math.sqrt(float(len(self.blocks)))
        eps_hat = self.out_head(skip_sum)
        return eps_hat * lm


class O3DiffusionModel(BaseV2Model):
    """Portfolio Manager v2 Model O3 (Trajectory generator — CoFinDiff conditional diffusion)."""

    model_id = "O3"

    def __init__(self, config: dict[str, Any] | None = None, *, tiny: bool = False) -> None:
        resolved = copy.deepcopy(config) if config is not None else load_o3_config(tiny=tiny)
        if config is not None and tiny and "tiny" in resolved:
            tiny_sec = resolved["tiny"]
            if "diffusion" in tiny_sec:
                resolved["diffusion"] = {**resolved["diffusion"], **tiny_sec["diffusion"]}
            if "architecture" in tiny_sec:
                resolved["architecture"] = dict(tiny_sec["architecture"])
        super().__init__(resolved)

        self.denoiser = CoFinDiffWaveNetDenoiser(self.config)
        self.scaler: O3ScalerState | None = None
        self.trained_through: pd.Timestamp | None = None

        diff_cfg = self.config["diffusion"]
        self.num_timesteps = int(diff_cfg["num_train_timesteps"])
        betas = make_beta_schedule(
            self.num_timesteps,
            schedule=str(diff_cfg.get("beta_schedule", "cosine")),
            cosine_s=float(diff_cfg.get("cosine_s", 0.008)),
            beta_start=float(diff_cfg.get("beta_start", 1e-4)),
            beta_end=float(diff_cfg.get("beta_end", 2e-2)),
        )
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self._betas = betas
        self._alphas_cumprod = alphas_cumprod
        self._sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self._sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    def count_parameters(self, *, trainable_only: bool = True) -> int:
        return count_parameters(self.denoiser, trainable_only=trainable_only)

    def _q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> torch.Tensor:
        dev = x0.device
        a = self._sqrt_alphas_cumprod.to(dev)[t].view(-1, 1, 1)
        b = self._sqrt_one_minus_alphas_cumprod.to(dev)[t].view(-1, 1, 1)
        return (a * x0 + b * noise) * loss_mask

    def _weighted_denoising_mse(
        self,
        eps_hat: torch.Tensor,
        eps_true: torch.Tensor,
        loss_mask: torch.Tensor,
        jump_weight: float,
    ) -> torch.Tensor:
        sq = (eps_hat - eps_true) ** 2
        w = torch.ones_like(loss_mask)
        w[:, 1, :] = float(jump_weight)
        eff_w = w * loss_mask
        return (sq * eff_w).sum() / eff_w.sum().clamp(min=1.0)

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = "cpu" if smoke else enforce_cpu_when_locked(device)
        torch_dev = torch.device(resolved_device)

        score_inputs = dataset.get("score_inputs")
        raw_inputs = dataset.get("raw_inputs")
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert raw_inputs is not None

        arrs = inputs_to_arrays(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            config=self.config,
            enforce_oof_gap=not smoke,
            allow_live=False,
        )
        trajs = np.asarray(dataset["trajectories"], dtype=np.float32)
        loss_mask = np.asarray(dataset["loss_mask"], dtype=np.float32)
        struct_feats = np.asarray(dataset["struct_feats"], dtype=np.float32)
        valid_steps = np.asarray(dataset["valid_steps"], dtype=np.float32)
        is_crypto = arrs["is_crypto"]
        step_scales = arrs["step_vol_scales"]
        n_samples = int(trajs.shape[0])
        if n_samples == 0:
            raise ValueError("Cannot train O3 on an empty dataset.")

        hp_key = "smoke_training" if smoke else "training"
        hp = self.config.get(hp_key, self.config.get("training", {}))
        lr = float(hp.get("lr", 0.005 if smoke else 3e-4))
        weight_decay = float(hp.get("weight_decay", 0.0 if smoke else 1e-4))
        batch_size = max(1, min(int(hp.get("batch_size", 32)), n_samples))
        max_epochs = int(hp.get("max_epochs", 220 if smoke else 120))
        grad_clip = float(hp.get("grad_clip_norm", 1.0))
        seed = int(hp.get("seed", 42))
        scaler_clip = float(self.config["inputs"].get("scaler_clip", 10.0))
        cfg_drop_prob = float(self.config["diffusion"].get("cfg_drop_prob", 0.0 if smoke else 0.1))
        jump_weight = float(self.config["diffusion"].get("jump_loss_weight", 1.5))

        torch.manual_seed(seed)
        np.random.seed(seed)

        # Fit train-only scaler strictly on training split
        base_scaler = O3ScalerState.fit(
            trajectories=trajs,
            loss_mask=loss_mask,
            is_crypto=is_crypto,
            step_vol_scales=step_scales,
            daily=arrs["daily"],
            intraday=arrs["intraday"],
            ob_features=arrs["ob_features"],
            clip=scaler_clip,
        )
        self.scaler = CalibratedO3ScalerState.from_base(base_scaler)
        x0_np = self.scaler.normalize_trajectories(trajs, loss_mask, is_crypto, step_scales)
        daily_np = self.scaler.transform_daily(arrs["daily"])
        intra_np = self.scaler.transform_intraday(arrs["intraday"])
        ob_np = self.scaler.transform_ob(arrs["ob_features"])

        x0 = torch.from_numpy(x0_np).to(torch_dev)
        lm = torch.from_numpy(loss_mask).to(torch_dev)
        sf = torch.from_numpy(struct_feats).to(torch_dev)
        vs = torch.from_numpy(valid_steps).to(torch_dev)

        up_v = torch.from_numpy(arrs["upstream_values"]).to(torch_dev)
        up_f = torch.from_numpy(arrs["upstream_flags"]).to(torch_dev)
        daily_t = torch.from_numpy(daily_np).to(torch_dev)
        intra_t = torch.from_numpy(intra_np).to(torch_dev)
        ob_t = torch.from_numpy(ob_np).to(torch_dev)
        cm_t = torch.from_numpy(arrs["candles_missing"]).to(torch_dev)
        ic_t = torch.from_numpy(is_crypto).to(torch_dev)
        cvol_t = torch.from_numpy(arrs["causal_daily_vol"]).to(torch_dev)

        self.denoiser.to(torch_dev)
        self.denoiser.train()

        # Fixed deterministic probe set (t, eps) to track denoising MSE cleanly before & after training
        probe_gen = torch.Generator(device="cpu").manual_seed(seed + 999)
        t_probe = torch.randint(0, self.num_timesteps, (n_samples,), generator=probe_gen).to(torch_dev)
        eps_probe = torch.randn(x0.shape, generator=probe_gen).to(torch_dev) * lm
        xt_probe = self._q_sample(x0, t_probe, eps_probe, lm)

        def _eval_probe() -> float:
            self.denoiser.eval()
            with torch.no_grad():
                c_emb = self.denoiser.encode_condition(
                    {
                        "upstream_values": up_v,
                        "upstream_flags": up_f,
                        "daily": daily_t,
                        "intraday": intra_t,
                        "ob_features": ob_t,
                        "candles_missing": cm_t,
                        "is_crypto": ic_t,
                        "causal_daily_vol": cvol_t,
                    }
                )
                pred = self.denoiser(xt_probe, t_probe, sf, vs, lm, c_emb)
                mse = self._weighted_denoising_mse(pred, eps_probe, lm, jump_weight)
            self.denoiser.train()
            return float(mse.item())

        initial_probe_mse = _eval_probe()

        optimizer = torch.optim.AdamW(self.denoiser.parameters(), lr=lr, weight_decay=weight_decay)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        early_stop_patience = int(hp.get("early_stop_patience", 0 if smoke else 8))
        early_stop_min_delta = float(hp.get("early_stop_min_delta", 0.0005))
        use_early_stop = (not smoke) and (early_stop_patience > 0) and (n_samples >= 32)
        best_probe = initial_probe_mse
        best_state: dict[str, torch.Tensor] | None = None
        stale_checks = 0
        epochs_ran = 0

        last_loss = initial_probe_mse
        for ep in range(max_epochs):
            epochs_ran = ep + 1
            perm = torch.randperm(n_samples, generator=gen).to(torch_dev)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                bsz = int(idx.numel())
                t = torch.randint(0, self.num_timesteps, (bsz,), generator=gen).to(torch_dev)
                eps = torch.randn(x0[idx].shape, generator=gen).to(torch_dev) * lm[idx]
                x_t = self._q_sample(x0[idx], t, eps, lm[idx])

                optimizer.zero_grad(set_to_none=True)
                cond_emb = self.denoiser.encode_condition(
                    {
                        "upstream_values": up_v[idx],
                        "upstream_flags": up_f[idx],
                        "daily": daily_t[idx],
                        "intraday": intra_t[idx],
                        "ob_features": ob_t[idx],
                        "candles_missing": cm_t[idx],
                        "is_crypto": ic_t[idx],
                        "causal_daily_vol": cvol_t[idx],
                    }
                )
                if cfg_drop_prob > 0.0:
                    drop_mask = (torch.rand((bsz, 1), generator=gen).to(torch_dev) < cfg_drop_prob)
                    null_c = self.denoiser.cond_encoder.null_cond_emb.unsqueeze(0).expand_as(cond_emb)
                    cond_emb = torch.where(drop_mask, null_c, cond_emb)

                eps_hat = self.denoiser(x_t, t, sf[idx], vs[idx], lm[idx], cond_emb)
                loss = self._weighted_denoising_mse(eps_hat, eps, lm[idx], jump_weight)
                loss.backward()
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.denoiser.parameters(), max_norm=grad_clip)
                optimizer.step()
                last_loss = float(loss.item())

            if use_early_stop and ((ep + 1) % 2 == 0 or ep + 1 == max_epochs):
                cur_probe = _eval_probe()
                if cur_probe + early_stop_min_delta < best_probe:
                    best_probe = cur_probe
                    best_state = {k: v.detach().cpu().clone() for k, v in self.denoiser.state_dict().items()}
                    stale_checks = 0
                else:
                    stale_checks += 1
                    if stale_checks >= early_stop_patience:
                        break

        if use_early_stop and best_state is not None:
            self.denoiser.load_state_dict({k: v.to(torch_dev) for k, v in best_state.items()})

        final_probe_mse = _eval_probe()
        self.denoiser.eval()

        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])

        cal_metrics: dict[str, float] = {}
        if (not smoke) and dataset.get("calibration_dataset") is not None:
            cal_metrics = self.calibrate_on_purged_tail(
                dataset["calibration_dataset"],
                device=resolved_device,
                ddim_steps=int(hp.get("calibration_ddim_steps", 20)),
                n_paths=int(hp.get("calibration_n_paths", 64)),
                max_samples=int(hp.get("calibration_max_samples", 256)),
                seed=seed + 777,
            )

        reduction = (initial_probe_mse - final_probe_mse) / max(initial_probe_mse, 1e-12)
        return {
            "initial_loss": initial_probe_mse,
            "final_loss": final_probe_mse,
            "last_train_loss": last_loss,
            "mse_reduction_frac": float(reduction),
            "epochs": float(epochs_ran if not smoke else max_epochs),
            "n_samples": float(n_samples),
            "n_params": float(self.count_parameters()),
            **cal_metrics,
        }

    def calibrate_on_purged_tail(
        self,
        cal_dataset: dict[str, Any],
        *,
        device: str = "cpu",
        ddim_steps: int = 20,
        n_paths: int = 64,
        max_samples: int = 256,
        seed: int = 42,
    ) -> dict[str, float]:
        """Grid-search `(vol_temp, drift_scale)` per asset class on purged inner-val trajectories to minimize terminal CRPS."""
        if self.scaler is None:
            self.scaler = CalibratedO3ScalerState()
        elif not isinstance(self.scaler, CalibratedO3ScalerState):
            self.scaler = CalibratedO3ScalerState.from_base(self.scaler)

        trajs_all = np.asarray(cal_dataset["trajectories"], dtype=np.float32)
        lmask_all = np.asarray(cal_dataset["loss_mask"], dtype=np.float32)
        n_tot = int(trajs_all.shape[0])
        if n_tot == 0:
            return {}

        arrs_full = inputs_to_arrays(
            score_inputs=cal_dataset.get("score_inputs"),
            raw_inputs=cal_dataset["raw_inputs"],
            config=self.config,
            enforce_oof_gap=False,
            allow_live=True,
        )
        is_cr_all = arrs_full["is_crypto"]
        eq_idxs = np.flatnonzero(is_cr_all < 0.5)
        cr_idxs = np.flatnonzero(is_cr_all >= 0.5)
        half_cap = max(1, int(max_samples) // 2)
        if eq_idxs.size > half_cap:
            eq_idxs = eq_idxs[np.linspace(0, eq_idxs.size - 1, half_cap, dtype=np.int64)]
        if cr_idxs.size > half_cap:
            cr_idxs = cr_idxs[np.linspace(0, cr_idxs.size - 1, half_cap, dtype=np.int64)]

        inp_cfg = self.config["inputs"]
        max_abs_ret = float(inp_cfg.get("max_abs_step_log_return", 0.35))
        h_mult = float(inp_cfg.get("horizon_vol_bound_mult", 4.5))
        min_cb = float(inp_cfg.get("min_cum_log_ret_bound", 0.35))
        max_cb = float(inp_cfg.get("max_cum_log_ret_bound", 2.2))

        torch_dev = torch.device(enforce_cpu_when_locked(device))
        self.denoiser.to(torch_dev)
        self.denoiser.eval()

        vol_grid = (0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.38, 0.46, 0.55, 0.65, 0.75, 0.85, 1.0, 1.12, 1.25)
        drift_grid = (0.0, 0.15, 0.30, 0.50, 0.75, 1.0)
        out_stats: dict[str, float] = {}

        # Reset calibration to identity while sampling raw denoised step returns
        self.scaler.vol_temp_equity = 1.0
        self.scaler.vol_temp_crypto = 1.0
        self.scaler.drift_scale_equity = 1.0
        self.scaler.drift_scale_crypto = 1.0

        for cls_label, sel_idxs, is_cr_cls in (("equity", eq_idxs, False), ("crypto", cr_idxs, True)):
            if sel_idxs.size == 0:
                continue
            h_cls = horizon_steps_for_type(cls_label, self.config)
            bars_per_session = int(self.config["horizons"]["equity_bars_per_session"])
            bars_per_day = int(self.config["horizons"]["crypto_bars_per_day"])
            ov_mask_np = build_overnight_mask(h_cls, cls_label, bars_per_session=bars_per_session)
            sf_np = build_structural_features(
                h_cls,
                cls_label,
                bars_per_session=bars_per_session,
                bars_per_day=bars_per_day,
            )
            lm_np = np.zeros((2, h_cls), dtype=np.float32)
            if is_cr_cls:
                lm_np[0, :] = 1.0
            else:
                lm_np[0, :] = 1.0 - ov_mask_np
                lm_np[1, :] = ov_mask_np
            vs_np = np.ones((h_cls,), dtype=np.float32)

            raw_sr_list: list[np.ndarray] = []
            sv_list: list[float] = []
            real_term_list: list[float] = []

            chunk_sz = 16
            n_steps = max(1, min(int(ddim_steps), self.num_timesteps))
            step_seq = np.linspace(self.num_timesteps - 1, 0, n_steps, dtype=int).tolist()
            alphas_bar = self._alphas_cumprod.to(torch_dev)

            for c_start in range(0, sel_idxs.size, chunk_sz):
                c_idx = sel_idxs[c_start : c_start + chunk_sz]
                bsz = int(c_idx.size)
                tot = bsz * int(n_paths)
                daily_np = self.scaler.transform_daily(arrs_full["daily"][c_idx])
                intra_np = self.scaler.transform_intraday(arrs_full["intraday"][c_idx])
                ob_np = self.scaler.transform_ob(arrs_full["ob_features"][c_idx])

                with torch.no_grad():
                    cond_b = self.denoiser.encode_condition(
                        {
                            "upstream_values": torch.from_numpy(arrs_full["upstream_values"][c_idx]).to(torch_dev),
                            "upstream_flags": torch.from_numpy(arrs_full["upstream_flags"][c_idx]).to(torch_dev),
                            "daily": torch.from_numpy(daily_np).to(torch_dev),
                            "intraday": torch.from_numpy(intra_np).to(torch_dev),
                            "ob_features": torch.from_numpy(ob_np).to(torch_dev),
                            "candles_missing": torch.from_numpy(arrs_full["candles_missing"][c_idx]).to(torch_dev),
                            "is_crypto": torch.from_numpy(arrs_full["is_crypto"][c_idx]).to(torch_dev),
                            "causal_daily_vol": torch.from_numpy(arrs_full["causal_daily_vol"][c_idx]).to(torch_dev),
                        }
                    )
                    cond_exp = cond_b.repeat_interleave(int(n_paths), dim=0)
                    sf_t = torch.from_numpy(sf_np).to(torch_dev).unsqueeze(0).expand(tot, -1, -1)
                    lm_t = torch.from_numpy(lm_np).to(torch_dev).unsqueeze(0).expand(tot, -1, -1)
                    vs_t = torch.from_numpy(vs_np).to(torch_dev).unsqueeze(0).expand(tot, -1)

                    gen = torch.Generator(device="cpu").manual_seed(int(seed) + c_start)
                    x = torch.randn((tot, 2, h_cls), generator=gen).to(torch_dev) * lm_t
                    for i_s, t_idx in enumerate(step_seq):
                        t_tensor = torch.full((tot,), int(t_idx), dtype=torch.long, device=torch_dev)
                        eps_hat = self.denoiser(x, t_tensor, sf_t, vs_t, lm_t, cond_exp)
                        ab_t = alphas_bar[t_idx]
                        ab_prev = (
                            alphas_bar[step_seq[i_s + 1]]
                            if (i_s + 1 < len(step_seq))
                            else torch.tensor(1.0, device=torch_dev)
                        )
                        x0_pred = (
                            (x - torch.sqrt((1.0 - ab_t).clamp(min=1e-12)) * eps_hat)
                            / torch.sqrt(ab_t).clamp(min=1e-6)
                        ).clamp(-10.0, 10.0)
                        if i_s + 1 < len(step_seq):
                            x = torch.sqrt(ab_prev) * x0_pred + torch.sqrt((1.0 - ab_prev).clamp(min=0.0)) * eps_hat
                        else:
                            x = x0_pred
                        x = x * lm_t

                z_chunk = x.detach().cpu().numpy().reshape(bsz, int(n_paths), 2, h_cls)
                for b_i, orig_idx in enumerate(c_idx.tolist()):
                    sv = float(arrs_full["step_vol_scales"][orig_idx])
                    sr_b = self.scaler.denormalize_trajectory(
                        z_chunk[b_i],
                        overnight_mask=ov_mask_np,
                        is_crypto=is_cr_cls,
                        step_vol_scale=sv,
                        max_abs_log_ret=max_abs_ret,
                    )
                    real_log_sum = float(
                        np.sum(
                            (trajs_all[orig_idx, :, :h_cls] * (lmask_all[orig_idx, :, :h_cls] > 0.5)),
                            dtype=np.float64,
                        )
                    )
                    y_term = float(np.exp(np.clip(real_log_sum, -10.0, 10.0)) - 1.0)
                    if math.isfinite(y_term):
                        raw_sr_list.append(sr_b)
                        sv_list.append(sv)
                        real_term_list.append(y_term)

            if not raw_sr_list:
                continue

            means_list = [np.mean(sr, axis=0, keepdims=True) for sr in raw_sr_list]
            centered_list = [sr - pm for sr, pm in zip(raw_sr_list, means_list)]
            hbounds_list = [
                compute_o3_horizon_cum_log_ret_bound(h_cls, sv, mult=h_mult, min_bound=min_cb, max_bound=max_cb)
                for sv in sv_list
            ]

            def _mean_crps(vt: float, ds: float) -> float:
                vals: list[float] = []
                for pm, cent, hb, yr in zip(means_list, centered_list, hbounds_list, real_term_list):
                    sr_c = np.clip(ds * pm + vt * cent, -max_abs_ret, max_abs_ret)
                    cum_end = np.clip(np.sum(sr_c, axis=-1), -hb, hb)
                    ens_ret = np.exp(cum_end) - 1.0
                    vals.append(empirical_crps(ens_ret, yr))
                return float(np.mean(vals))

            base_crps = _mean_crps(1.0, 1.0)
            best_crps = base_crps
            best_vt = 1.0
            best_ds = 1.0
            for vt in vol_grid:
                for ds in drift_grid:
                    c_val = _mean_crps(float(vt), float(ds))
                    if math.isfinite(c_val) and c_val + 1e-9 < best_crps:
                        best_crps = c_val
                        best_vt = float(vt)
                        best_ds = float(ds)

            if is_cr_cls:
                self.scaler.vol_temp_crypto = best_vt
                self.scaler.drift_scale_crypto = best_ds
                out_stats["cal_n_crypto"] = float(len(raw_sr_list))
                out_stats["cal_crps_before_crypto"] = float(base_crps)
                out_stats["cal_crps_after_crypto"] = float(best_crps)
                out_stats["vol_temp_crypto"] = float(best_vt)
                out_stats["drift_scale_crypto"] = float(best_ds)
            else:
                self.scaler.vol_temp_equity = best_vt
                self.scaler.drift_scale_equity = best_ds
                out_stats["cal_n_equity"] = float(len(raw_sr_list))
                out_stats["cal_crps_before_equity"] = float(base_crps)
                out_stats["cal_crps_after_equity"] = float(best_crps)
                out_stats["vol_temp_equity"] = float(best_vt)
                out_stats["drift_scale_equity"] = float(best_ds)

        return out_stats

    def _prepare_single_context(
        self,
        *,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        run_time: pd.Timestamp | str | None,
        asset_type: str | None,
        enforce_oof_gap: bool,
        allow_live: bool,
    ) -> dict[str, Any]:
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert raw_inputs is not None
        rt = _to_utc_ts(run_time) if run_time is not None else None
        arrs = inputs_to_arrays(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            config=self.config,
            run_time=rt,
            asset_type_override=asset_type,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        if arrs["batch_size"] != 1:
            raise ValueError(
                f"Expected batch_size=1 for single-asset sampling/prediction, got {arrs['batch_size']}."
            )
        return arrs

    def _ddim_sample_normalized(
        self,
        *,
        arrs: dict[str, Any],
        n_paths: int,
        horizon_steps: int,
        resolved_type: str,
        ddim_steps: int,
        eta: float,
        guidance_scale: float,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run deterministic/stochastic DDIM reverse diffusion on denoiser's current device."""
        dev = next(self.denoiser.parameters()).device
        self.denoiser.eval()

        bars_per_session = int(self.config["horizons"]["equity_bars_per_session"])
        bars_per_day = int(self.config["horizons"]["crypto_bars_per_day"])
        ov_mask_np = build_overnight_mask(horizon_steps, resolved_type, bars_per_session=bars_per_session)
        sf_np = build_structural_features(
            horizon_steps,
            resolved_type,
            bars_per_session=bars_per_session,
            bars_per_day=bars_per_day,
        )
        lm_np = np.zeros((2, horizon_steps), dtype=np.float32)
        if resolved_type == "crypto":
            lm_np[0, :] = 1.0
        else:
            lm_np[0, :] = 1.0 - ov_mask_np
            lm_np[1, :] = ov_mask_np
        vs_np = np.ones((horizon_steps,), dtype=np.float32)

        scaler = self.scaler if self.scaler is not None else O3ScalerState()
        daily_np = scaler.transform_daily(arrs["daily"])
        intra_np = scaler.transform_intraday(arrs["intraday"])
        ob_np = scaler.transform_ob(arrs["ob_features"])

        with torch.no_grad():
            cond_1 = self.denoiser.encode_condition(
                {
                    "upstream_values": torch.from_numpy(arrs["upstream_values"]).to(dev),
                    "upstream_flags": torch.from_numpy(arrs["upstream_flags"]).to(dev),
                    "daily": torch.from_numpy(daily_np).to(dev),
                    "intraday": torch.from_numpy(intra_np).to(dev),
                    "ob_features": torch.from_numpy(ob_np).to(dev),
                    "candles_missing": torch.from_numpy(arrs["candles_missing"]).to(dev),
                    "is_crypto": torch.from_numpy(arrs["is_crypto"]).to(dev),
                    "causal_daily_vol": torch.from_numpy(arrs["causal_daily_vol"]).to(dev),
                }
            )
            cond_exp = cond_1.expand(n_paths, -1)
            null_exp = self.denoiser.cond_encoder.null_cond_emb.unsqueeze(0).expand(n_paths, -1)
            sf_t = torch.from_numpy(sf_np).to(dev).unsqueeze(0).expand(n_paths, -1, -1)
            lm_t = torch.from_numpy(lm_np).to(dev).unsqueeze(0).expand(n_paths, -1, -1)
            vs_t = torch.from_numpy(vs_np).to(dev).unsqueeze(0).expand(n_paths, -1)

            # Use a local CPU generator so global RNG state is never mutated and save/reload matches identically
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            x = torch.randn((n_paths, 2, horizon_steps), generator=gen).to(dev) * lm_t

            n_steps = max(1, min(int(ddim_steps), self.num_timesteps))
            step_seq = np.linspace(self.num_timesteps - 1, 0, n_steps, dtype=int).tolist()
            alphas_bar = self._alphas_cumprod.to(dev)

            for i, t_idx in enumerate(step_seq):
                t_tensor = torch.full((n_paths,), int(t_idx), dtype=torch.long, device=dev)
                eps_cond = self.denoiser(x, t_tensor, sf_t, vs_t, lm_t, cond_exp)
                if abs(guidance_scale - 1.0) > 1e-6:
                    eps_uncond = self.denoiser(x, t_tensor, sf_t, vs_t, lm_t, null_exp)
                    eps_hat = eps_uncond + float(guidance_scale) * (eps_cond - eps_uncond)
                else:
                    eps_hat = eps_cond

                ab_t = alphas_bar[t_idx]
                ab_prev = alphas_bar[step_seq[i + 1]] if (i + 1 < len(step_seq)) else torch.tensor(1.0, device=dev)
                sqrt_ab_t = torch.sqrt(ab_t)
                sqrt_1m_ab_t = torch.sqrt((1.0 - ab_t).clamp(min=1e-12))

                x0_pred = ((x - sqrt_1m_ab_t * eps_hat) / sqrt_ab_t.clamp(min=1e-6)).clamp(-10.0, 10.0)
                if i + 1 < len(step_seq):
                    sigma = (
                        float(eta)
                        * torch.sqrt(
                            ((1.0 - ab_prev) / (1.0 - ab_t).clamp(min=1e-12)).clamp(min=0.0)
                            * (1.0 - ab_t / ab_prev.clamp(min=1e-12)).clamp(min=0.0)
                        )
                    )
                    dir_coeff = torch.sqrt((1.0 - ab_prev - sigma ** 2).clamp(min=0.0))
                    noise = torch.randn(x.shape, generator=gen).to(dev) * lm_t if float(eta) > 0.0 else 0.0
                    x = torch.sqrt(ab_prev) * x0_pred + dir_coeff * eps_hat + sigma * noise
                else:
                    x = x0_pred
                x = x * lm_t

        return x.detach().cpu().numpy(), ov_mask_np

    def sample_paths(
        self,
        *,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        run_time: pd.Timestamp | str | None = None,
        n_paths: int | None = None,
        asset_type: str | None = None,
        anchor_price: float | None = None,
        ddim_steps: int | None = None,
        eta: float | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> np.ndarray:
        """Generate simulated forward price paths of shape [n_paths, horizon_steps] (float64)."""
        arrs = self._prepare_single_context(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            run_time=run_time,
            asset_type=asset_type,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        diff_cfg = self.config["diffusion"]
        m_paths = int(n_paths if n_paths is not None else diff_cfg.get("default_n_paths", 100))
        steps_ddim = int(ddim_steps if ddim_steps is not None else diff_cfg.get("default_ddim_steps", 25))
        eff_eta = float(eta if eta is not None else diff_cfg.get("default_eta", 0.0))
        eff_gs = float(guidance_scale if guidance_scale is not None else diff_cfg.get("default_guidance_scale", 1.0))
        eff_seed = int(seed if seed is not None else self.config.get("training", {}).get("seed", 42))

        resolved_type = infer_asset_type(arrs["asset_ids"][0], asset_type or arrs["asset_types"][0])
        is_crypto = resolved_type == "crypto"
        horizon_steps = horizon_steps_for_type(resolved_type, self.config)
        p0 = float(anchor_price) if (anchor_price is not None and math.isfinite(anchor_price) and anchor_price > 0.0) else float(arrs["anchor_price"][0])
        if not math.isfinite(p0) or p0 <= 0.0:
            p0 = 1.0

        z_traj, ov_mask = self._ddim_sample_normalized(
            arrs=arrs,
            n_paths=m_paths,
            horizon_steps=horizon_steps,
            resolved_type=resolved_type,
            ddim_steps=steps_ddim,
            eta=eff_eta,
            guidance_scale=eff_gs,
            seed=eff_seed,
        )
        scaler = self.scaler if self.scaler is not None else CalibratedO3ScalerState()
        inp_cfg = self.config["inputs"]
        max_abs_ret = float(inp_cfg.get("max_abs_step_log_return", 0.35))
        step_vol = float(arrs["step_vol_scales"][0])
        step_rets = scaler.denormalize_trajectory(
            z_traj,
            overnight_mask=ov_mask,
            is_crypto=is_crypto,
            step_vol_scale=step_vol,
            max_abs_log_ret=max_abs_ret,
        )
        paths = _postprocess_o3_step_returns_to_paths(
            step_rets,
            anchor_price=p0,
            is_crypto=is_crypto,
            step_vol_scale=step_vol,
            scaler=scaler,
            max_abs_log_ret=max_abs_ret,
            horizon_vol_mult=float(inp_cfg.get("horizon_vol_bound_mult", 4.5)),
            min_cum_bound=float(inp_cfg.get("min_cum_log_ret_bound", 0.35)),
            max_cum_bound=float(inp_cfg.get("max_cum_log_ret_bound", 2.2)),
        )
        if not np.all(np.isfinite(paths)) or np.any(paths <= 0.0):
            raise RuntimeError("O3 generated non-finite or non-positive price paths.")
        return paths

    def predict_paths_and_scores(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        n_paths: int | None = None,
        asset_type: str | None = None,
        anchor_price: float | None = None,
        ddim_steps: int | None = None,
        eta: float | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Return both [n_paths, horizon_steps] price paths AND SCORES_SCHEMA summary DataFrame."""
        rt = _to_utc_ts(run_time)
        is_live = str(fold_id).lower() == "live"
        if trained_through is not None:
            tt = _to_utc_ts(trained_through)
        elif self.trained_through is not None:
            tt = self.trained_through
        elif is_live:
            tt = rt
        else:
            raise ValueError("trained_through must be provided for non-live OOF predictions.")

        arrs = self._prepare_single_context(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            run_time=rt,
            asset_type=asset_type,
            enforce_oof_gap=not is_live,
            allow_live=is_live,
        )
        asset_id = arrs["asset_ids"][0]
        p0 = float(anchor_price) if (anchor_price is not None and math.isfinite(anchor_price) and anchor_price > 0.0) else float(arrs["anchor_price"][0])
        if not math.isfinite(p0) or p0 <= 0.0:
            p0 = 1.0
        candles_miss = bool(arrs["candles_missing"][0] >= 0.5)

        paths = self.sample_paths(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            run_time=rt,
            n_paths=n_paths,
            asset_type=asset_type,
            anchor_price=p0,
            ddim_steps=ddim_steps,
            eta=eta,
            guidance_scale=guidance_scale,
            seed=seed,
            enforce_oof_gap=not is_live,
            allow_live=is_live,
        )
        terminal_returns = (paths[:, -1] / p0) - 1.0
        p10, p50, p90 = np.percentile(terminal_returns, [10.0, 50.0, 90.0])
        pvol = float(np.std(terminal_returns, ddof=0))
        values = np.asarray([float(p10), float(p50), float(p90), pvol], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise RuntimeError("O3 produced non-finite summary score(s).")

        flag_val = np.int8(1 if candles_miss else 0)
        df = pd.DataFrame(
            {
                "run_time": [rt] * 4,
                "model_id": [self.model_id] * 4,
                "output_name": list(self.spec.output_names),
                "asset_id": [asset_id] * 4,
                "value": values,
                "missing_flag": np.full((4,), flag_val, dtype=np.int8),
                "fold_id": [str(fold_id)] * 4,
                "trained_through": [tt] * 4,
            }
        )[list(SCORES_COLUMNS)]
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return paths, df

    def predict_paths_and_scores_batch(
        self,
        *,
        run_time: pd.Timestamp,
        arrs: dict[str, Any],
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        n_paths: int | None = None,
        ddim_steps: int | None = None,
        eta: float | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        run_times: Sequence[pd.Timestamp] | None = None,
        skip_validate: bool = False,
    ) -> tuple[list[np.ndarray], pd.DataFrame]:
        """Batched DDIM sampling across homogenous-horizon assets (bit-identical to single calls)."""
        rt = _to_utc_ts(run_time)
        is_live = str(fold_id).lower() == "live"
        tt = (
            _to_utc_ts(trained_through)
            if trained_through is not None
            else (self.trained_through if self.trained_through is not None else rt)
        )
        bsz = int(arrs["batch_size"])
        if bsz == 0:
            return [], pd.DataFrame(columns=list(SCORES_COLUMNS))
        item_rts = [_to_utc_ts(t) for t in run_times] if run_times is not None else [rt] * bsz
        if len(item_rts) != bsz:
            raise ValueError(f"run_times length ({len(item_rts)}) != batch_size ({bsz}).")

        diff_cfg = self.config["diffusion"]
        m_paths = int(n_paths if n_paths is not None else diff_cfg.get("default_n_paths", 100))
        steps_ddim = int(ddim_steps if ddim_steps is not None else diff_cfg.get("default_ddim_steps", 25))
        eff_eta = float(eta if eta is not None else diff_cfg.get("default_eta", 0.0))
        eff_gs = float(guidance_scale if guidance_scale is not None else diff_cfg.get("default_guidance_scale", 1.0))
        eff_seed = int(seed if seed is not None else self.config.get("training", {}).get("seed", 42))

        resolved_type = infer_asset_type(arrs["asset_ids"][0], arrs["asset_types"][0])
        is_crypto = resolved_type == "crypto"
        horizon_steps = horizon_steps_for_type(resolved_type, self.config)

        dev = next(self.denoiser.parameters()).device
        self.denoiser.eval()
        bars_per_session = int(self.config["horizons"]["equity_bars_per_session"])
        bars_per_day = int(self.config["horizons"]["crypto_bars_per_day"])
        ov_mask_np = build_overnight_mask(horizon_steps, resolved_type, bars_per_session=bars_per_session)
        sf_np = build_structural_features(
            horizon_steps,
            resolved_type,
            bars_per_session=bars_per_session,
            bars_per_day=bars_per_day,
        )
        lm_np = np.zeros((2, horizon_steps), dtype=np.float32)
        if is_crypto:
            lm_np[0, :] = 1.0
        else:
            lm_np[0, :] = 1.0 - ov_mask_np
            lm_np[1, :] = ov_mask_np
        vs_np = np.ones((horizon_steps,), dtype=np.float32)

        scaler = self.scaler if self.scaler is not None else O3ScalerState()
        daily_np = scaler.transform_daily(arrs["daily"])
        intra_np = scaler.transform_intraday(arrs["intraday"])
        ob_np = scaler.transform_ob(arrs["ob_features"])
        tot = bsz * m_paths

        with torch.no_grad():
            cond_b = self.denoiser.encode_condition(
                {
                    "upstream_values": torch.from_numpy(arrs["upstream_values"]).to(dev),
                    "upstream_flags": torch.from_numpy(arrs["upstream_flags"]).to(dev),
                    "daily": torch.from_numpy(daily_np).to(dev),
                    "intraday": torch.from_numpy(intra_np).to(dev),
                    "ob_features": torch.from_numpy(ob_np).to(dev),
                    "candles_missing": torch.from_numpy(arrs["candles_missing"]).to(dev),
                    "is_crypto": torch.from_numpy(arrs["is_crypto"]).to(dev),
                    "causal_daily_vol": torch.from_numpy(arrs["causal_daily_vol"]).to(dev),
                }
            )
            cond_exp = cond_b.repeat_interleave(m_paths, dim=0)
            null_exp = self.denoiser.cond_encoder.null_cond_emb.unsqueeze(0).expand(tot, -1)
            sf_t = torch.from_numpy(sf_np).to(dev).unsqueeze(0).expand(tot, -1, -1)
            lm_t = torch.from_numpy(lm_np).to(dev).unsqueeze(0).expand(tot, -1, -1)
            vs_t = torch.from_numpy(vs_np).to(dev).unsqueeze(0).expand(tot, -1)

            gens = [torch.Generator(device="cpu").manual_seed(eff_seed) for _ in range(bsz)]
            x_init = torch.cat(
                [torch.randn((m_paths, 2, horizon_steps), generator=g) for g in gens],
                dim=0,
            ).to(dev)
            x = x_init * lm_t

            n_steps = max(1, min(steps_ddim, self.num_timesteps))
            step_seq = np.linspace(self.num_timesteps - 1, 0, n_steps, dtype=int).tolist()
            alphas_bar = self._alphas_cumprod.to(dev)

            for i, t_idx in enumerate(step_seq):
                t_tensor = torch.full((tot,), int(t_idx), dtype=torch.long, device=dev)
                eps_cond = self.denoiser(x, t_tensor, sf_t, vs_t, lm_t, cond_exp)
                if abs(eff_gs - 1.0) > 1e-6:
                    eps_uncond = self.denoiser(x, t_tensor, sf_t, vs_t, lm_t, null_exp)
                    eps_hat = eps_uncond + eff_gs * (eps_cond - eps_uncond)
                else:
                    eps_hat = eps_cond

                ab_t = alphas_bar[t_idx]
                ab_prev = alphas_bar[step_seq[i + 1]] if (i + 1 < len(step_seq)) else torch.tensor(1.0, device=dev)
                sqrt_ab_t = torch.sqrt(ab_t)
                sqrt_1m_ab_t = torch.sqrt((1.0 - ab_t).clamp(min=1e-12))

                x0_pred = ((x - sqrt_1m_ab_t * eps_hat) / sqrt_ab_t.clamp(min=1e-6)).clamp(-10.0, 10.0)
                if i + 1 < len(step_seq):
                    sigma = (
                        eff_eta
                        * torch.sqrt(
                            ((1.0 - ab_prev) / (1.0 - ab_t).clamp(min=1e-12)).clamp(min=0.0)
                            * (1.0 - ab_t / ab_prev.clamp(min=1e-12)).clamp(min=0.0)
                        )
                    )
                    dir_coeff = torch.sqrt((1.0 - ab_prev - sigma ** 2).clamp(min=0.0))
                    if eff_eta > 0.0:
                        noise = (
                            torch.cat(
                                [torch.randn((m_paths, 2, horizon_steps), generator=g) for g in gens],
                                dim=0,
                            ).to(dev)
                            * lm_t
                        )
                    else:
                        noise = 0.0
                    x = torch.sqrt(ab_prev) * x0_pred + dir_coeff * eps_hat + sigma * noise
                else:
                    x = x0_pred
                x = x * lm_t

        z_all = x.detach().cpu().numpy().reshape(bsz, m_paths, 2, horizon_steps)
        inp_cfg = self.config["inputs"]
        max_abs_ret = float(inp_cfg.get("max_abs_step_log_return", 0.35))
        h_mult = float(inp_cfg.get("horizon_vol_bound_mult", 4.5))
        min_cb = float(inp_cfg.get("min_cum_log_ret_bound", 0.35))
        max_cb = float(inp_cfg.get("max_cum_log_ret_bound", 2.2))
        paths_out: list[np.ndarray] = []
        rows: list[dict[str, Any]] = []
        for b in range(bsz):
            aid = str(arrs["asset_ids"][b])
            p0 = float(arrs["anchor_price"][b])
            if not math.isfinite(p0) or p0 <= 0.0:
                p0 = 1.0
            step_vol_b = float(arrs["step_vol_scales"][b])
            step_rets = scaler.denormalize_trajectory(
                z_all[b],
                overnight_mask=ov_mask_np,
                is_crypto=is_crypto,
                step_vol_scale=step_vol_b,
                max_abs_log_ret=max_abs_ret,
            )
            p_b = _postprocess_o3_step_returns_to_paths(
                step_rets,
                anchor_price=p0,
                is_crypto=is_crypto,
                step_vol_scale=step_vol_b,
                scaler=scaler,
                max_abs_log_ret=max_abs_ret,
                horizon_vol_mult=h_mult,
                min_cum_bound=min_cb,
                max_cum_bound=max_cb,
            )
            paths_out.append(p_b)
            term_ret = (p_b[:, -1] / p0) - 1.0
            p10, p50, p90 = np.percentile(term_ret, [10.0, 50.0, 90.0])
            pvol = float(np.std(term_ret, ddof=0))
            mflag = int(arrs["candles_missing"][b] >= 0.5)
            rt_b = item_rts[b]
            for out_name, val in zip(self.spec.output_names, (float(p10), float(p50), float(p90), pvol)):
                rows.append(
                    {
                        "run_time": rt_b,
                        "model_id": self.model_id,
                        "output_name": out_name,
                        "asset_id": aid,
                        "value": val,
                        "missing_flag": mflag,
                        "fold_id": str(fold_id),
                        "trained_through": tt,
                    }
                )
        df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        df["missing_flag"] = df["missing_flag"].astype("int8")
        if not skip_validate:
            validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return paths_out, df

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return SCORES_SCHEMA summary rows (path_p10, path_p50, path_p90, path_vol)."""
        _, df = self.predict_paths_and_scores(
            run_time=run_time,
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            fold_id=fold_id,
            trained_through=trained_through,
        )
        return df

    def save(self, path: Path | str) -> Path:
        out_path = Path(path)
        meta = {
            "model_id": self.model_id,
            "config": self.config,
            "scaler": self.scaler.to_dict() if self.scaler is not None else None,
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "n_params": self.count_parameters(),
        }
        state_cpu = {k: v.detach().cpu() for k, v in self.denoiser.state_dict().items()}
        if out_path.suffix == ".pt":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": state_cpu, "metadata": meta}, out_path)
            return out_path
        out_path.mkdir(parents=True, exist_ok=True)
        torch.save(state_cpu, out_path / "weights.pt")
        (out_path / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> "O3DiffusionModel":
        in_path = Path(path)
        if in_path.is_file():
            payload = torch.load(in_path, map_location="cpu", weights_only=True)
            state_dict = payload["state_dict"]
            meta = payload["metadata"]
        else:
            state_dict = torch.load(in_path / "weights.pt", map_location="cpu", weights_only=True)
            meta = json.loads((in_path / "metadata.json").read_text(encoding="utf-8"))
        model = cls(config=meta["config"])
        model.denoiser.load_state_dict(state_dict)
        model.denoiser.to("cpu")
        model.denoiser.eval()
        if meta.get("scaler") is not None:
            model.scaler = CalibratedO3ScalerState.from_dict(meta["scaler"])
        if meta.get("trained_through") is not None:
            model.trained_through = _to_utc_ts(meta["trained_through"])
        return model
