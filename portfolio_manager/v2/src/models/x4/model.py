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
from dataclasses import asdict, dataclass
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
    """Train-only per-series standardization statistics (missing entries excluded)."""

    daily_mean: list[float]
    daily_std: list[float]
    monthly_mean: list[float]
    monthly_std: list[float]
    quarterly_mean: list[float]
    quarterly_std: list[float]
    x3_mean: list[float]
    x3_std: list[float]
    clip: float = 10.0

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

    @classmethod
    def fit(cls, dataset: dict[str, Any], *, clip: float = 10.0) -> "X4ScalerState":
        dm, ds = cls._fit_3d(dataset["daily_x"], dataset["daily_m"])
        mm, ms = cls._fit_3d(dataset["monthly_x"], dataset["monthly_m"])
        qm, qs = cls._fit_3d(dataset["quarterly_x"], dataset["quarterly_m"])
        xm, xs = cls._fit_2d(dataset["x3_x"], dataset["x3_m"])
        return cls(dm, ds, mm, ms, qm, qs, xm, xs, clip=float(clip))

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

    def transform(self, pack: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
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
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "X4ScalerState":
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
    """Hierarchical panel MIDAS network over daily, monthly, quarterly macro series + X3."""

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

        # Shared global MIDAS slope + per-economy hierarchical deviation slopes
        self.beta_shared = nn.Parameter(torch.zeros(self.n_reg_features, dtype=torch.float32))
        self.b_shared = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.beta_econ = nn.Parameter(torch.zeros(n_economies, self.n_reg_features, dtype=torch.float32))
        self.b_econ = nn.Parameter(torch.zeros(n_economies, dtype=torch.float32))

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

        beta = self.beta_shared.unsqueeze(0) + self.beta_econ[econ_idx]
        bias = self.b_shared.squeeze(0) + self.b_econ[econ_idx]
        return (beta * z).sum(dim=-1) + bias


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

    def _to_tensors(self, pack: dict[str, np.ndarray], econ_idx: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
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
        self.scaler = X4ScalerState.fit(dataset, clip=clip)
        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])

        tx = self.scaler.transform(dataset)
        econ_idx = np.asarray(dataset["econ_idx"], dtype=np.int64)
        y_np = np.asarray(dataset["y"], dtype=np.float32)

        self.net = self._build_net().to(dev)
        tensors = self._to_tensors(tx, econ_idx, dev)
        y_t = torch.tensor(y_np, dtype=torch.float32, device=dev)

        lr = float(tcfg.get("lr", 0.08 if smoke else 0.03))
        max_epochs = int(tcfg.get("max_epochs", 250 if smoke else 300))
        grad_clip = float(tcfg.get("grad_clip_norm", 2.0))
        almon_l2 = float(arch.get("almon_l2", 0.0001 if smoke else 0.001))
        shared_l2 = float(arch.get("shared_l2", 0.0001 if smoke else 0.001))
        econ_l2 = float(arch.get("econ_l2", 0.001 if smoke else 0.01))

        opt = torch.optim.Adam(self.net.parameters(), lr=lr)

        self.net.eval()
        with torch.no_grad():
            init_pred = self.net(*tensors)
            init_mse = float(F.mse_loss(init_pred, y_t).item())

        self.net.train()
        final_loss = init_mse
        for _ in range(max_epochs):
            opt.zero_grad()
            pred = self.net(*tensors)
            mse_loss = F.mse_loss(pred, y_t)
            reg_almon = (
                self.net.daily_midas.penalty()
                + self.net.monthly_midas.penalty()
                + self.net.quarterly_midas.penalty()
            )
            reg_shared = self.net.beta_shared.pow(2).mean()
            reg_econ = self.net.beta_econ.pow(2).mean()
            loss = mse_loss + almon_l2 * reg_almon + shared_l2 * reg_shared + econ_l2 * reg_econ
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), grad_clip)
            opt.step()
            final_loss = float(loss.item())

        self.net.eval()
        with torch.no_grad():
            final_pred = self.net(*tensors)
            final_mse = float(F.mse_loss(final_pred, y_t).item())
            y_var = float(torch.var(y_t, unbiased=False).item())
            r2 = float(1.0 - final_mse / y_var) if y_var > 1e-12 else 0.0

        return {
            "init_mse": init_mse,
            "final_mse": final_mse,
            "final_loss": final_loss,
            "mse_reduction_frac": float((init_mse - final_mse) / max(init_mse, 1e-12)),
            "train_r2": r2,
            "n_samples": float(y_np.shape[0]),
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
        obj.net.load_state_dict(state)
        obj.net.eval()
        return obj

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))
