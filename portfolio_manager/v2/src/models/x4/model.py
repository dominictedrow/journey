"""Model X4: GDP projection — true MIDAS regression with exponential Almon lag polynomials.

Reference: Ghysels, Santa-Clara & Valkanov (2004, 2006),
"Predicting Volatility: Getting the Most out of Return Data Sampled at Different Frequencies"
and "MIDAS Regressions: Further Results and New Directions".

Blends three native sampling frequencies without flattening raw lags:
  - Daily bank (16 series, L_daily lags)
  - Monthly bank (12 series, L_monthly lags)
  - Quarterly bank (4 series: 2 global + 2 economy-specific, L_quarterly lags)
plus upstream X3 Global Health Score (4 numbers), feeding a hierarchical panel linear
regression (shared global beta + economy-specific deviation beta for CN, JP, EU, UK,
DE, IN, KR, CA, US, TW) with explicit missingness indicators.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.x4.dataset import (
    X4_DAILY_SERIES,
    X4_ECONOMIES,
    X4_MONTHLY_SERIES,
    X4_QUARTERLY_SERIES,
    X4_X3_OUTPUTS,
    inputs_to_x4_tensors,
)
from src.paths import CONFIGS_DIR

DEFAULT_X4_CONFIG_PATH = CONFIGS_DIR / "models" / "x4.yaml"

_GDP_Q_IDX: int = (
    X4_QUARTERLY_SERIES.index("econ_gdp_ar")
    if "econ_gdp_ar" in X4_QUARTERLY_SERIES
    else X4_QUARTERLY_SERIES.index("gdp_first_pub")
)


def _robust_trimmed_mean(vals: np.ndarray) -> float:
    fin = vals[np.isfinite(vals)].astype(np.float64)
    if fin.size == 0:
        return float("nan")
    if fin.size < 6:
        return float(np.median(fin))
    q10, q90 = np.quantile(fin, [0.10, 0.90])
    core = fin[(fin >= q10) & (fin <= q90)]
    if core.size == 0:
        return float(np.median(fin))
    return float(np.mean(core))


def load_x4_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load X4 YAML config; when tiny=True, overlay compact lag horizons for CPU smoke runs."""
    cfg_path = Path(path) if path is not None else DEFAULT_X4_CONFIG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if tiny and "tiny" in cfg:
        cfg = copy.deepcopy(cfg)
        tiny_cfg = dict(cfg["tiny"])
        for lag_key in ("daily_lags", "monthly_lags", "quarterly_lags"):
            if lag_key in tiny_cfg:
                cfg.setdefault("inputs", {})[lag_key] = int(tiny_cfg[lag_key])
        cfg["architecture"] = {
            **cfg.get("architecture", {}),
            **{k: v for k, v in tiny_cfg.items() if k not in ("daily_lags", "monthly_lags", "quarterly_lags")},
        }
    return cfg


@dataclass
class X4ScalerState:
    """Train-only per-series standardization statistics + per-economy fallback GDP anchor."""

    daily_mean: list[float]
    daily_std: list[float]
    monthly_mean: list[float]
    monthly_std: list[float]
    quarterly_mean: list[float]
    quarterly_std: list[float]
    x3_mean: list[float]
    x3_std: list[float]
    clip: float = 10.0
    econ_gdp_fallback: list[float] = field(default_factory=lambda: [0.0] * len(X4_ECONOMIES))

    @staticmethod
    def _fit_3d(x: np.ndarray, m: np.ndarray) -> tuple[list[float], list[float]]:
        # x, m: (N, K, L)
        means, stds = [], []
        for k in range(x.shape[1]):
            xk = x[:, k, :]
            mk = m[:, k, :]
            valid = np.isfinite(xk) & (mk < 0.5)
            vals = xk[valid]
            if vals.size == 0:
                means.append(0.0)
                stds.append(1.0)
            else:
                mu = float(np.mean(vals))
                sd = float(np.std(vals, ddof=0))
                if not np.isfinite(sd) or sd < 1e-6:
                    sd = 1.0
                means.append(mu)
                stds.append(sd)
        return means, stds

    @staticmethod
    def _fit_2d(x: np.ndarray, m: np.ndarray) -> tuple[list[float], list[float]]:
        means, stds = [], []
        for j in range(x.shape[1]):
            valid = np.isfinite(x[:, j]) & (m[:, j] < 0.5)
            vals = x[valid, j]
            if vals.size == 0:
                means.append(0.0)
                stds.append(1.0)
            else:
                mu = float(np.mean(vals))
                sd = float(np.std(vals, ddof=0))
                if not np.isfinite(sd) or sd < 1e-6:
                    sd = 1.0
                means.append(mu)
                stds.append(sd)
        return means, stds

    @staticmethod
    def _fit_econ_gdp_fallback(dataset: Mapping[str, Any], *, n_economies: int = len(X4_ECONOMIES)) -> list[float]:
        qx = np.asarray(dataset["quarterly_x"], dtype=np.float64)[:, _GDP_Q_IDX, :]
        qm = np.asarray(dataset["quarterly_m"], dtype=np.float64)[:, _GDP_Q_IDX, :]
        q_valid = np.isfinite(qx) & (qm < 0.5)
        e_idx = (
            np.asarray(dataset["econ_idx"], dtype=np.int64)
            if "econ_idx" in dataset
            else np.zeros(qx.shape[0], dtype=np.int64)
        )
        y_arr = np.asarray(dataset["y"], dtype=np.float64) if "y" in dataset else None

        global_pool = qx[q_valid]
        if global_pool.size == 0 and y_arr is not None:
            global_pool = y_arr[np.isfinite(y_arr)]
        global_mean = _robust_trimmed_mean(global_pool)
        if not math.isfinite(global_mean):
            global_mean = 0.0

        fallbacks: list[float] = []
        for e in range(n_economies):
            rows_e = e_idx == e
            vals_e = qx[rows_e][q_valid[rows_e]] if np.any(rows_e) else np.empty(0, dtype=np.float64)
            if vals_e.size == 0 and y_arr is not None and np.any(rows_e):
                vals_e = y_arr[rows_e]
            m_e = _robust_trimmed_mean(vals_e)
            fallbacks.append(float(m_e) if math.isfinite(m_e) else float(global_mean))
        return fallbacks

    @classmethod
    def fit(cls, dataset: dict[str, Any], *, clip: float = 10.0) -> "X4ScalerState":
        dm, ds = cls._fit_3d(dataset["daily_x"], dataset["daily_m"])
        mm, ms = cls._fit_3d(dataset["monthly_x"], dataset["monthly_m"])
        qm, qs = cls._fit_3d(dataset["quarterly_x"], dataset["quarterly_m"])
        xm, xs = cls._fit_2d(dataset["x3_x"], dataset["x3_m"])
        fb = cls._fit_econ_gdp_fallback(dataset)
        return cls(dm, ds, mm, ms, qm, qs, xm, xs, clip=float(clip), econ_gdp_fallback=fb)

    def compute_anchor(
        self,
        pack: Mapping[str, Any],
        econ_idx: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute causal trailing-4Q first-published GDP anchor in raw percentage units."""
        qx = np.asarray(pack["quarterly_x"], dtype=np.float64)[:, _GDP_Q_IDX, :]
        qm = np.asarray(pack["quarterly_m"], dtype=np.float64)[:, _GDP_Q_IDX, :]
        valid = np.isfinite(qx) & (qm < 0.5)
        n_rows = qx.shape[0]
        counts = valid.sum(axis=1)
        sums = np.where(valid, qx, 0.0).sum(axis=1)

        fb_list = self.econ_gdp_fallback if self.econ_gdp_fallback else [0.0] * len(X4_ECONOMIES)
        global_fb = float(np.mean(fb_list)) if fb_list else 0.0
        e_arr = econ_idx if econ_idx is not None else pack.get("econ_idx")
        if e_arr is not None:
            e_np = np.asarray(e_arr, dtype=np.int64).reshape(-1)
            fb_vec = np.asarray([fb_list[int(e) % len(fb_list)] for e in e_np], dtype=np.float64)
        else:
            fb_vec = np.full(n_rows, global_fb, dtype=np.float64)

        anchor = np.where(counts > 0, sums / np.maximum(counts, 1), fb_vec)
        return np.where(np.isfinite(anchor), anchor, 0.0).astype(np.float32)

    def _tx_3d(self, x: np.ndarray, m: np.ndarray, mu: list[float], sd: list[float]) -> np.ndarray:
        mu_a = np.asarray(mu, dtype=np.float32)[None, :, None]
        sd_a = np.asarray(sd, dtype=np.float32)[None, :, None]
        valid = np.isfinite(x) & (m < 0.5)
        safe = np.where(valid, x, mu_a)
        z = np.clip((safe - mu_a) / sd_a, -self.clip, self.clip)
        return np.where(valid, z, 0.0).astype(np.float32)

    def _tx_2d(self, x: np.ndarray, m: np.ndarray, mu: list[float], sd: list[float]) -> np.ndarray:
        mu_a = np.asarray(mu, dtype=np.float32)[None, :]
        sd_a = np.asarray(sd, dtype=np.float32)[None, :]
        valid = np.isfinite(x) & (m < 0.5)
        safe = np.where(valid, x, mu_a)
        z = np.clip((safe - mu_a) / sd_a, -self.clip, self.clip)
        return np.where(valid, z, 0.0).astype(np.float32)

    def transform(self, pack: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        y_anchor = self.compute_anchor(pack)
        return {
            "daily_x": self._tx_3d(pack["daily_x"], pack["daily_m"], self.daily_mean, self.daily_std),
            "daily_m": np.where(np.isfinite(pack["daily_m"]), pack["daily_m"], 1.0).clip(0.0, 1.0).astype(np.float32),
            "monthly_x": self._tx_3d(pack["monthly_x"], pack["monthly_m"], self.monthly_mean, self.monthly_std),
            "monthly_m": np.where(np.isfinite(pack["monthly_m"]), pack["monthly_m"], 1.0).clip(0.0, 1.0).astype(np.float32),
            "quarterly_x": self._tx_3d(
                pack["quarterly_x"], pack["quarterly_m"], self.quarterly_mean, self.quarterly_std
            ),
            "quarterly_m": np.where(np.isfinite(pack["quarterly_m"]), pack["quarterly_m"], 1.0)
            .clip(0.0, 1.0)
            .astype(np.float32),
            "x3_x": self._tx_2d(pack["x3_x"], pack["x3_m"], self.x3_mean, self.x3_std),
            "x3_m": np.where(np.isfinite(pack["x3_m"]), pack["x3_m"], 1.0).clip(0.0, 1.0).astype(np.float32),
            "y_anchor": y_anchor,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "X4ScalerState":
        raw_fb = data.get("econ_gdp_fallback")
        fb = [float(v) for v in raw_fb] if raw_fb is not None else [0.0] * len(X4_ECONOMIES)
        return cls(
            daily_mean=[float(v) for v in data["daily_mean"]],
            daily_std=[float(v) for v in data["daily_std"]],
            monthly_mean=[float(v) for v in data["monthly_mean"]],
            monthly_std=[float(v) for v in data["monthly_std"]],
            quarterly_mean=[float(v) for v in data["quarterly_mean"]],
            quarterly_std=[float(v) for v in data["quarterly_std"]],
            x3_mean=[float(v) for v in data["x3_mean"]],
            x3_std=[float(v) for v in data["x3_std"]],
            clip=float(data.get("clip", 10.0)),
            econ_gdp_fallback=fb,
        )


class ExponentialAlmonLag(nn.Module):
    """Per-series Exponential Almon lag polynomial weighting with missing-lag masking.

    For normalized lag position ``l_tilde = l / max(L - 1, 1)`` in ``[0, 1]``:
      ``w_k(l) = exp(theta1_k * l_tilde + theta2_k * l_tilde^2) * valid_{k,l} / Z_k``.
    """

    def __init__(self, n_series: int, n_lags: int, *, clamp: float = 20.0) -> None:
        super().__init__()
        self.n_series = int(n_series)
        self.n_lags = int(n_lags)
        self.clamp = float(clamp)
        self.theta1 = nn.Parameter(torch.zeros(n_series, dtype=torch.float32))
        self.theta2 = nn.Parameter(torch.full((n_series,), -0.5, dtype=torch.float32))
        grid = torch.linspace(0.0, 1.0, max(n_lags, 1), dtype=torch.float32) if n_lags > 1 else torch.zeros(1)
        self.register_buffer("lag_grid", grid)

    def raw_weights(self) -> torch.Tensor:
        """Return unmasked normalized Almon weights of shape (n_series, n_lags)."""
        t1 = self.theta1.clamp(-self.clamp, self.clamp).unsqueeze(-1)
        t2 = self.theta2.clamp(-self.clamp, self.clamp).unsqueeze(-1)
        logits = t1 * self.lag_grid.unsqueeze(0) + t2 * (self.lag_grid.unsqueeze(0) ** 2)
        return F.softmax(logits, dim=-1)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x, m: (N, K, L), m == 1 means missing
        valid = torch.isfinite(x) & (m < 0.5)
        clean_x = torch.where(valid, x, torch.zeros_like(x))

        t1 = self.theta1.clamp(-self.clamp, self.clamp).unsqueeze(-1)
        t2 = self.theta2.clamp(-self.clamp, self.clamp).unsqueeze(-1)
        base_logits = t1 * self.lag_grid.unsqueeze(0) + t2 * (self.lag_grid.unsqueeze(0) ** 2)  # (K, L)
        logits = base_logits.unsqueeze(0).expand(x.shape[0], -1, -1)  # (N, K, L)

        # Safe masked softmax: zero weights when all lags of a series are missing
        any_valid = valid.any(dim=-1, keepdim=True)  # (N, K, 1)
        masked_logits = logits.masked_fill(~valid, -1e9)
        max_logit = masked_logits.max(dim=-1, keepdim=True).values
        max_logit = torch.where(any_valid, max_logit, torch.zeros_like(max_logit))
        exp_w = torch.exp((masked_logits - max_logit).clamp(min=-80.0, max=0.0)) * valid.to(x.dtype)
        denom = exp_w.sum(dim=-1, keepdim=True) + 1e-12
        weights = torch.where(any_valid, exp_w / denom, torch.zeros_like(exp_w))

        factors = (weights * clean_x).sum(dim=-1)  # (N, K)
        series_missing = (~any_valid.squeeze(-1)).to(x.dtype)  # (N, K)
        return factors, series_missing

    def penalty(self) -> torch.Tensor:
        return (self.theta1.pow(2) + self.theta2.pow(2)).mean()


class MIDASRegressionNet(nn.Module):
    """Anchored hierarchical panel MIDAS network predicting residual GDP deviation around y_anchor."""

    def __init__(
        self,
        *,
        n_daily: int = len(X4_DAILY_SERIES),
        n_monthly: int = len(X4_MONTHLY_SERIES),
        n_quarterly: int = len(X4_QUARTERLY_SERIES),
        n_x3: int = len(X4_X3_OUTPUTS),
        n_economies: int = len(X4_ECONOMIES),
        daily_lags: int = 20,
        monthly_lags: int = 6,
        quarterly_lags: int = 4,
        almon_clamp: float = 20.0,
    ) -> None:
        super().__init__()
        self.n_daily = int(n_daily)
        self.n_monthly = int(n_monthly)
        self.n_quarterly = int(n_quarterly)
        self.n_x3 = int(n_x3)
        self.n_economies = int(n_economies)
        self.daily_lags = int(daily_lags)
        self.monthly_lags = int(monthly_lags)
        self.quarterly_lags = int(quarterly_lags)

        self.daily_midas = ExponentialAlmonLag(n_daily, daily_lags, clamp=almon_clamp)
        self.monthly_midas = ExponentialAlmonLag(n_monthly, monthly_lags, clamp=almon_clamp)
        self.quarterly_midas = ExponentialAlmonLag(n_quarterly, quarterly_lags, clamp=almon_clamp)

        n_factors = n_daily + n_monthly + n_quarterly + n_x3
        self.n_reg_features = 2 * n_factors

        # Shared global MIDAS slope + scalar per-economy sensitivity + strongly regularized deviation slopes
        self.beta_shared = nn.Parameter(torch.zeros(self.n_reg_features, dtype=torch.float32))
        self.b_shared = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.scale_econ = nn.Parameter(torch.zeros(n_economies, dtype=torch.float32))
        self.beta_econ = nn.Parameter(torch.zeros(n_economies, self.n_reg_features, dtype=torch.float32))
        self.b_econ = nn.Parameter(torch.zeros(n_economies, dtype=torch.float32))

        self.register_buffer("output_alpha", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("output_bias", torch.tensor(0.0, dtype=torch.float32))

    def forward_residual(
        self,
        daily_x: torch.Tensor,
        daily_m: torch.Tensor,
        monthly_x: torch.Tensor,
        monthly_m: torch.Tensor,
        quarterly_x: torch.Tensor,
        quarterly_m: torch.Tensor,
        x3_x: torch.Tensor,
        x3_m: torch.Tensor,
        econ_idx: torch.Tensor,
    ) -> torch.Tensor:
        f_d, m_d = self.daily_midas(daily_x, daily_m)
        f_m, m_m = self.monthly_midas(monthly_x, monthly_m)
        f_q, m_q = self.quarterly_midas(quarterly_x, quarterly_m)

        x3_valid = torch.isfinite(x3_x) & (x3_m < 0.5)
        f_x3 = torch.where(x3_valid, x3_x, torch.zeros_like(x3_x))
        m_x3 = (~x3_valid).to(x3_x.dtype)

        factors = torch.cat([f_d, f_m, f_q, f_x3], dim=-1)
        miss = torch.cat([m_d, m_m, m_q, m_x3], dim=-1)
        z = torch.cat([factors, miss], dim=-1)  # (N, 2 * n_factors)

        shared_proj = (self.beta_shared.unsqueeze(0) * z).sum(dim=-1)
        econ_scale = 1.0 + 0.5 * torch.tanh(self.scale_econ[econ_idx])
        econ_dev = (self.beta_econ[econ_idx] * z).sum(dim=-1)
        bias = self.b_shared.squeeze(0) + self.b_econ[econ_idx]
        return econ_scale * shared_proj + econ_dev + bias

    def forward(
        self,
        daily_x: torch.Tensor,
        daily_m: torch.Tensor,
        monthly_x: torch.Tensor,
        monthly_m: torch.Tensor,
        quarterly_x: torch.Tensor,
        quarterly_m: torch.Tensor,
        x3_x: torch.Tensor,
        x3_m: torch.Tensor,
        econ_idx: torch.Tensor,
        y_anchor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        delta_raw = self.forward_residual(
            daily_x,
            daily_m,
            monthly_x,
            monthly_m,
            quarterly_x,
            quarterly_m,
            x3_x,
            x3_m,
            econ_idx,
        )
        pred = self.output_alpha * delta_raw + self.output_bias
        if y_anchor is not None:
            pred = y_anchor + pred
        return pred


def _slice_x4_pack(dataset: Mapping[str, Any], idx: np.ndarray) -> dict[str, Any]:
    return {
        "daily_x": np.asarray(dataset["daily_x"])[idx],
        "daily_m": np.asarray(dataset["daily_m"])[idx],
        "monthly_x": np.asarray(dataset["monthly_x"])[idx],
        "monthly_m": np.asarray(dataset["monthly_m"])[idx],
        "quarterly_x": np.asarray(dataset["quarterly_x"])[idx],
        "quarterly_m": np.asarray(dataset["quarterly_m"])[idx],
        "x3_x": np.asarray(dataset["x3_x"])[idx],
        "x3_m": np.asarray(dataset["x3_m"])[idx],
        "econ_idx": np.asarray(dataset["econ_idx"])[idx],
        "y": np.asarray(dataset["y"])[idx],
    }


def _select_x4_residual_shrinkage(
    delta_hat_val: np.ndarray,
    res_val_eval: np.ndarray,
) -> tuple[float, float]:
    """Select optimal shrinkage alpha in [0.0, 1.0] minimizing purged inner-val residual RMSE."""
    mask = np.isfinite(delta_hat_val) & np.isfinite(res_val_eval)
    if int(mask.sum()) < 10:
        return 0.25, 0.0
    dh = delta_hat_val[mask].astype(np.float64)
    rv = res_val_eval[mask].astype(np.float64)

    num = float(np.sum(dh * rv))
    if num <= 0.0:
        return 0.0, 0.0
    ridge = 0.15 * float(np.sum(rv * rv)) / max(float(dh.size), 1.0) + 1e-6
    den = float(np.sum(dh * dh)) + ridge
    if den <= 1e-10:
        return 0.0, 0.0
    alpha = float(np.clip(num / den, 0.02, 1.0))

    # Verify alpha strictly matches or improves upon anchor (alpha=0) on inner_val RMSE
    anchor_mse = float(np.mean(rv * rv))
    shrunk_mse = float(np.mean((rv - alpha * dh) ** 2))
    if shrunk_mse > anchor_mse:
        # Exact unpenalized minimizer on [0, 1] is guaranteed <= anchor_mse when num > 0
        exact_den = float(np.sum(dh * dh))
        alpha = float(np.clip(num / max(exact_den, 1e-10), 0.0, 1.0))
    return alpha, 0.0


class X4GDPProjectionModel(BaseV2Model):
    """Model X4 (GDP projection) wrapper conforming to BaseV2Model and SCORES_SCHEMA."""

    model_id = "X4"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config if config is not None else load_x4_config())
        self.economies: tuple[str, ...] = tuple(self.config.get("economies", X4_ECONOMIES))
        self.x3_outputs: tuple[str, ...] = tuple(self.config.get("x3_outputs", X4_X3_OUTPUTS))
        self.scaler: X4ScalerState | None = None
        self.net: MIDASRegressionNet = self._build_net()
        self.trained_through: pd.Timestamp | None = None

    @property
    def output_alpha(self) -> float:
        return float(self.net.output_alpha.detach().cpu().item())

    @property
    def output_bias(self) -> float:
        return float(self.net.output_bias.detach().cpu().item())

    def _build_net(self) -> MIDASRegressionNet:
        inp = self.config.get("inputs", {})
        arch = self.config.get("architecture", {})
        return MIDASRegressionNet(
            n_daily=len(X4_DAILY_SERIES),
            n_monthly=len(X4_MONTHLY_SERIES),
            n_quarterly=len(X4_QUARTERLY_SERIES),
            n_x3=len(self.x3_outputs),
            n_economies=len(self.economies),
            daily_lags=int(inp.get("daily_lags", 20)),
            monthly_lags=int(inp.get("monthly_lags", 6)),
            quarterly_lags=int(inp.get("quarterly_lags", 4)),
            almon_clamp=float(arch.get("almon_clamp", 20.0)),
        )

    def _to_tensors_9(
        self,
        pack: Mapping[str, np.ndarray],
        econ_idx: np.ndarray,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        return (
            torch.tensor(pack["daily_x"], dtype=torch.float32, device=device),
            torch.tensor(pack["daily_m"], dtype=torch.float32, device=device),
            torch.tensor(pack["monthly_x"], dtype=torch.float32, device=device),
            torch.tensor(pack["monthly_m"], dtype=torch.float32, device=device),
            torch.tensor(pack["quarterly_x"], dtype=torch.float32, device=device),
            torch.tensor(pack["quarterly_m"], dtype=torch.float32, device=device),
            torch.tensor(pack["x3_x"], dtype=torch.float32, device=device),
            torch.tensor(pack["x3_m"], dtype=torch.float32, device=device),
            torch.tensor(econ_idx, dtype=torch.long, device=device),
        )

    def _to_tensors(
        self,
        pack: Mapping[str, np.ndarray],
        econ_idx: np.ndarray,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        base9 = self._to_tensors_9(pack, econ_idx, device)
        if "y_anchor" in pack:
            anchor_np = np.asarray(pack["y_anchor"], dtype=np.float32)
        elif self.scaler is not None:
            anchor_np = self.scaler.compute_anchor(pack, econ_idx=econ_idx)
        else:
            anchor_np = np.zeros(len(econ_idx), dtype=np.float32)
        return (*base9, torch.tensor(anchor_np, dtype=torch.float32, device=device))

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = enforce_cpu_when_locked(device)
        dev = torch.device(resolved_device)

        tcfg_key = "smoke_training" if smoke else "training"
        tcfg = self.config.get(tcfg_key, self.config.get("training", {}))
        arch = self.config.get("architecture", {})

        seed = int(tcfg.get("seed", 42))
        torch.manual_seed(seed)
        np.random.seed(seed)

        clip = float(tcfg.get("scaler_clip", 10.0))
        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])

        econ_idx_all = np.asarray(dataset["econ_idx"], dtype=np.int64)
        y_np_all = np.asarray(dataset["y"], dtype=np.float32)
        n_total = int(y_np_all.shape[0])
        if n_total == 0:
            raise ValueError("Cannot train X4 on an empty dataset.")

        self.net = self._build_net().to(dev)
        with torch.no_grad():
            self.net.output_alpha.fill_(1.0)
            self.net.output_bias.fill_(0.0)

        lr = float(tcfg.get("lr", 0.08 if smoke else 0.02))
        max_epochs = int(tcfg.get("max_epochs", 250))
        grad_clip = float(tcfg.get("grad_clip_norm", 2.0))
        almon_l2 = float(arch.get("almon_l2", 0.0001 if smoke else 0.05))
        shared_l2 = float(arch.get("shared_l2", 0.00001 if smoke else 0.5))
        econ_l2 = float(arch.get("econ_l2", 0.00005 if smoke else 5.0))
        econ_bias_l2 = float(arch.get("econ_bias_l2", 0.0 if smoke else 0.1))

        if smoke:
            self.scaler = X4ScalerState.fit(dataset, clip=clip)
            tx_all = self.scaler.transform(dataset)
            tensors_all = self._to_tensors(tx_all, econ_idx_all, dev)
            y_t = torch.tensor(y_np_all, dtype=torch.float32, device=dev)

            opt = torch.optim.Adam(self.net.parameters(), lr=lr)
            self.net.eval()
            with torch.no_grad():
                init_pred = self.net(*tensors_all)
                init_mse = float(F.mse_loss(init_pred, y_t).item())

            self.net.train()
            final_loss = init_mse
            for _ in range(max_epochs):
                opt.zero_grad()
                pred = self.net(*tensors_all)
                mse_loss = F.mse_loss(pred, y_t)
                reg_almon = (
                    self.net.daily_midas.penalty()
                    + self.net.monthly_midas.penalty()
                    + self.net.quarterly_midas.penalty()
                )
                reg_shared = self.net.beta_shared.pow(2).sum()
                reg_econ = self.net.beta_econ.pow(2).sum()
                reg_bias = self.net.b_econ.pow(2).sum() + self.net.scale_econ.pow(2).sum()
                loss = (
                    mse_loss
                    + almon_l2 * reg_almon
                    + shared_l2 * reg_shared
                    + econ_l2 * reg_econ
                    + econ_bias_l2 * reg_bias
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), grad_clip)
                opt.step()
                final_loss = float(loss.item())

            self.net.eval()
            with torch.no_grad():
                final_pred = self.net(*tensors_all)
                final_mse = float(F.mse_loss(final_pred, y_t).item())
                y_var = float(torch.var(y_t, unbiased=False).item())
                r2 = float(1.0 - final_mse / y_var) if y_var > 1e-12 else 0.0

            return {
                "init_mse": init_mse,
                "final_mse": final_mse,
                "final_loss": final_loss,
                "mse_reduction_frac": float((init_mse - final_mse) / max(init_mse, 1e-12)),
                "train_r2": r2,
                "output_alpha": float(self.output_alpha),
                "output_bias": float(self.output_bias),
                "n_samples": float(n_total),
            }

        # Production (not smoke): Purged chronological inner-validation split + winsorized residual Huber fit
        val_frac = float(tcfg.get("inner_val_frac", 0.20))
        purge_days = int(tcfg.get("inner_purge_days", 95))
        patience = int(tcfg.get("patience", 25))
        huber_delta = float(tcfg.get("huber_delta", 2.0))
        res_clip = float(tcfg.get("residual_clip", 8.0))
        loss_name = str(tcfg.get("loss", "huber")).lower()

        tr_idx = np.arange(n_total, dtype=np.int64)
        val_idx = np.empty(0, dtype=np.int64)
        if n_total >= 80:
            raw_rts = dataset.get("run_times")
            if raw_rts is not None and len(raw_rts) == n_total:
                rts_utc = [_to_utc_ts(t) for t in raw_rts]
                uniq_rts = sorted(set(rts_utc))
                if len(uniq_rts) >= 10:
                    cut_pos = max(1, min(len(uniq_rts) - 1, int(round((1.0 - val_frac) * len(uniq_rts)))))
                    val_start_rt = uniq_rts[cut_pos]
                    tr_max_rt = val_start_rt - pd.Timedelta(days=purge_days)
                    raw_ends = dataset.get("label_end_times")
                    ends_utc = (
                        [_to_utc_ts(t) for t in raw_ends]
                        if (raw_ends is not None and len(raw_ends) == n_total)
                        else None
                    )
                    cand_tr = np.asarray(
                        [
                            i
                            for i, rt in enumerate(rts_utc)
                            if rt <= tr_max_rt and (ends_utc is None or ends_utc[i] < val_start_rt)
                        ],
                        dtype=np.int64,
                    )
                    cand_val = np.asarray(
                        [i for i, rt in enumerate(rts_utc) if rt >= val_start_rt],
                        dtype=np.int64,
                    )
                    if cand_tr.size >= 30 and cand_val.size >= 20:
                        tr_idx = cand_tr
                        val_idx = cand_val
            else:
                n_tr_end = int(0.70 * n_total)
                n_val_start = int(0.82 * n_total)
                if n_tr_end >= 30 and (n_total - n_val_start) >= 20:
                    tr_idx = np.arange(0, n_tr_end, dtype=np.int64)
                    val_idx = np.arange(n_val_start, n_total, dtype=np.int64)

        use_inner_val = val_idx.size >= 20
        tr_pack_raw = _slice_x4_pack(dataset, tr_idx)
        self.scaler = X4ScalerState.fit(tr_pack_raw, clip=clip)

        tx_all = self.scaler.transform(dataset)
        y_anchor_all = tx_all["y_anchor"]
        tensors_all = self._to_tensors(tx_all, econ_idx_all, dev)
        y_t_all = torch.tensor(y_np_all, dtype=torch.float32, device=dev)

        tx_tr = self.scaler.transform(tr_pack_raw)
        tr_tensors_9 = self._to_tensors_9(tx_tr, tr_pack_raw["econ_idx"], dev)
        res_tr_raw = tr_pack_raw["y"].astype(np.float64) - tx_tr["y_anchor"].astype(np.float64)
        res_tr_win = np.clip(res_tr_raw, -res_clip, res_clip).astype(np.float32)
        res_tr_t = torch.tensor(res_tr_win, dtype=torch.float32, device=dev)

        if use_inner_val:
            val_pack_raw = _slice_x4_pack(dataset, val_idx)
            tx_val = self.scaler.transform(val_pack_raw)
            val_tensors_9 = self._to_tensors_9(tx_val, val_pack_raw["econ_idx"], dev)
            res_val_raw = val_pack_raw["y"].astype(np.float64) - tx_val["y_anchor"].astype(np.float64)
            res_val_eval = np.clip(res_val_raw, -res_clip, res_clip).astype(np.float64)

        opt = torch.optim.Adam(self.net.parameters(), lr=lr)

        self.net.eval()
        with torch.no_grad():
            init_pred = self.net(*tensors_all)
            init_mse = float(F.mse_loss(init_pred, y_t_all).item())

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        no_improve = 0
        final_loss = init_mse

        for ep in range(max_epochs):
            self.net.train()
            opt.zero_grad()
            delta_pred = self.net.forward_residual(*tr_tensors_9)
            if loss_name == "huber":
                data_loss = F.huber_loss(delta_pred, res_tr_t, delta=huber_delta)
            else:
                data_loss = F.mse_loss(delta_pred, res_tr_t)

            reg_almon = (
                self.net.daily_midas.penalty()
                + self.net.monthly_midas.penalty()
                + self.net.quarterly_midas.penalty()
            )
            reg_shared = self.net.beta_shared.pow(2).sum()
            reg_econ = self.net.beta_econ.pow(2).sum()
            reg_bias = self.net.b_econ.pow(2).sum() + self.net.scale_econ.pow(2).sum()
            loss = (
                data_loss
                + almon_l2 * reg_almon
                + shared_l2 * reg_shared
                + econ_l2 * reg_econ
                + econ_bias_l2 * reg_bias
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), grad_clip)
            opt.step()
            final_loss = float(loss.item())

            if use_inner_val:
                self.net.eval()
                with torch.no_grad():
                    val_delta = self.net.forward_residual(*val_tensors_9).detach().cpu().numpy().astype(np.float64)
                val_rmse = float(np.sqrt(np.mean((val_delta - res_val_eval) ** 2)))
                if val_rmse + 1e-7 < best_val_loss:
                    best_val_loss = val_rmse
                    best_epoch = ep + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

        if use_inner_val and best_state is not None:
            self.net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            self.net.eval()
            with torch.no_grad():
                best_val_delta = self.net.forward_residual(*val_tensors_9).detach().cpu().numpy().astype(np.float64)
            sel_alpha, sel_bias = _select_x4_residual_shrinkage(best_val_delta, res_val_eval)
            with torch.no_grad():
                self.net.output_alpha.fill_(float(sel_alpha))
                self.net.output_bias.fill_(float(sel_bias))

        self.net.eval()
        with torch.no_grad():
            final_pred = self.net(*tensors_all)
            final_mse = float(F.mse_loss(final_pred, y_t_all).item())
            anchor_mse = float(np.mean((y_anchor_all.astype(np.float64) - y_np_all.astype(np.float64)) ** 2))
            y_var = float(torch.var(y_t_all, unbiased=False).item())
            r2 = float(1.0 - final_mse / y_var) if y_var > 1e-12 else 0.0

        return {
            "init_mse": init_mse,
            "anchor_mse": anchor_mse,
            "final_mse": final_mse,
            "final_loss": final_loss,
            "mse_reduction_frac": float((init_mse - final_mse) / max(init_mse, 1e-12)),
            "train_r2": r2,
            "best_epoch": float(best_epoch if use_inner_val else max_epochs),
            "output_alpha": float(self.output_alpha),
            "output_bias": float(self.output_bias),
            "n_samples": float(n_total),
        }

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        if self.scaler is None:
            raise RuntimeError("X4 model must be fitted or loaded before predict().")

        rt = _to_utc_ts(run_time)
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)

        pack = inputs_to_x4_tensors(score_inputs, raw_inputs, rt, self.config, strict_required=True)
        tx = self.scaler.transform(pack)
        dev = next(self.net.parameters()).device
        tensors = self._to_tensors(tx, pack["econ_idx"], dev)

        self.net.eval()
        with torch.no_grad():
            preds = self.net(*tensors).cpu().numpy().astype(np.float64)
        preds = np.where(np.isfinite(preds), preds, 0.0)

        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        out_name = str(self.config.get("output_name", "gdp_projection"))

        rows = []
        for idx, econ in enumerate(self.economies):
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": out_name,
                    "asset_id": econ,
                    "value": np.float64(preds[idx]),
                    "missing_flag": np.int8(1 if bool(pack["all_missing"][idx]) else 0),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            )
        df = pd.DataFrame(rows)[list(SCORES_COLUMNS)]
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return df

    def get_almon_weights(self) -> dict[str, dict[str, list[float]]]:
        """Return learned normalized exponential Almon lag weights per frequency bank."""
        with torch.no_grad():
            d_w = self.net.daily_midas.raw_weights().cpu().numpy()
            m_w = self.net.monthly_midas.raw_weights().cpu().numpy()
            q_w = self.net.quarterly_midas.raw_weights().cpu().numpy()
        return {
            "daily": {name: [float(v) for v in d_w[i]] for i, name in enumerate(X4_DAILY_SERIES)},
            "monthly": {name: [float(v) for v in m_w[i]] for i, name in enumerate(X4_MONTHLY_SERIES)},
            "quarterly": {name: [float(v) for v in q_w[i]] for i, name in enumerate(X4_QUARTERLY_SERIES)},
        }

    def save(self, path: Path | str) -> Path:
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.scaler is None:
            raise RuntimeError("Cannot save an unfitted X4 model.")
        torch.save(self.net.state_dict(), out_dir / "weights.pt")
        meta = {
            "model_id": self.model_id,
            "config": self.config,
            "scaler": self.scaler.to_dict(),
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "output_alpha": float(self.output_alpha),
            "output_bias": float(self.output_bias),
            "weights_file": "weights.pt",
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu") -> "X4GDPProjectionModel":
        in_dir = Path(path)
        meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        dev = torch.device(enforce_cpu_when_locked(device))
        obj = cls(config=meta["config"])
        obj.scaler = X4ScalerState.from_dict(meta["scaler"])
        tt = meta.get("trained_through")
        obj.trained_through = _to_utc_ts(tt) if tt else None
        state = torch.load(in_dir / str(meta.get("weights_file", "weights.pt")), map_location=dev, weights_only=True)
        obj.net = obj._build_net().to(dev)
        if "output_alpha" not in state:
            state = dict(state)
            state["output_alpha"] = torch.tensor(float(meta.get("output_alpha", 1.0)), dtype=torch.float32, device=dev)
        if "output_bias" not in state:
            state = dict(state)
            state["output_bias"] = torch.tensor(float(meta.get("output_bias", 0.0)), dtype=torch.float32, device=dev)
        if "scale_econ" not in state:
            state = dict(state)
            state["scale_econ"] = torch.zeros(len(obj.economies), dtype=torch.float32, device=dev)
        obj.net.load_state_dict(state)
        obj.net.eval()
        return obj

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))
