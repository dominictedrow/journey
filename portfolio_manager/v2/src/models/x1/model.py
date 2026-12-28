"""Model X1: Crypto risk score — TabPFN regressor with offline context-attention fallback.

Real mode (``backend="tabpfn"``):
  Wraps Prior Labs' installed ``tabpfn.TabPFNRegressor``. Defaults to ``model_version="v2"``
  (Prior Labs License: Apache 2.0 + attribution requirement) rather than ``"v3.5"``
  (non-commercial license). See ``reports/M8.md`` for full license verification details.

Offline CPU fallback (``backend="context_attn"``):
  Pure-PyTorch in-context tabular attention regressor storing the training table as context
  buffers, requiring zero HuggingFace downloads and zero GPU usage. Used for Wave 1 smoke
  tests on ``tests/fake_data/``.
"""

from __future__ import annotations

import copy
import json
import math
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
from src.models.x1.dataset import X1_FEATURE_NAMES, raw_inputs_to_x1_features
from src.paths import CONFIGS_DIR

DEFAULT_X1_CONFIG_PATH = CONFIGS_DIR / "models" / "x1.yaml"

_NON_COMMERCIAL_TABPFN_VERSIONS = {"v2.5", "v2.6", "v3", "v3.5", "v3.5-fast"}


def load_x1_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load X1 YAML config; when tiny=True, overlay offline CPU smoke settings."""
    cfg_path = Path(path) if path is not None else DEFAULT_X1_CONFIG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if tiny and "tiny" in cfg:
        cfg = copy.deepcopy(cfg)
        cfg["architecture"] = dict(cfg["tiny"])
        cfg["backend"] = str(cfg["tiny"].get("backend", "context_attn"))
    return cfg


@dataclass
class X1ScalerState:
    """Train-only per-feature standardization stats (missing entries excluded)."""

    mean: list[float]
    std: list[float]
    clip: float = 10.0

    @classmethod
    def fit(cls, x: np.ndarray, m: np.ndarray, *, clip: float = 10.0) -> "X1ScalerState":
        n_feat = x.shape[1]
        means: list[float] = []
        stds: list[float] = []
        for j in range(n_feat):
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
        return cls(mean=means, std=stds, clip=float(clip))

    def transform(self, x: np.ndarray, m: np.ndarray, *, keep_nan: bool = False) -> np.ndarray:
        mu = np.asarray(self.mean, dtype=np.float32)[None, :]
        sd = np.asarray(self.std, dtype=np.float32)[None, :]
        safe_x = np.where(np.isfinite(x) & (m < 0.5), x, mu)
        z = np.clip((safe_x - mu) / sd, -self.clip, self.clip)
        if keep_nan:
            z = np.where(np.isfinite(x) & (m < 0.5), z, np.nan)
        else:
            z = np.where(np.isfinite(x) & (m < 0.5), z, 0.0)
        return z.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "X1ScalerState":
        return cls(
            mean=[float(v) for v in data["mean"]],
            std=[float(v) for v in data["std"]],
            clip=float(data.get("clip", 10.0)),
        )


class ContextAttentionRegressor(nn.Module):
    """Pure-PyTorch PFN-style in-context tabular attention regressor (offline fallback).

    Stores the standardized training table ``(ctx_x, ctx_m, ctx_y)`` as registered buffers
    so every prediction reads the training context directly (mirroring TabPFN's paradigm).
    """

    def __init__(
        self,
        n_features: int,
        n_ctx: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 128,
        dropout: float = 0.0,
        attn_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.n_features = int(n_features)
        self.n_ctx = int(n_ctx)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads

        self.feature_enc = nn.Sequential(
            nn.Linear(2 * n_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.y_enc = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.norm_ctx = nn.LayerNorm(d_model)
        self.log_tau = nn.Parameter(torch.tensor(math.log(max(attn_temperature, 1e-3)), dtype=torch.float32))
        self.missing_row_emb = nn.Parameter(torch.zeros(1, d_model))

        self.head = nn.Sequential(
            nn.Linear(2 * d_model + 1, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, 1),
        )

        self.register_buffer("ctx_x", torch.zeros(max(n_ctx, 1), n_features, dtype=torch.float32))
        self.register_buffer("ctx_m", torch.ones(max(n_ctx, 1), n_features, dtype=torch.float32))
        self.register_buffer("ctx_y", torch.zeros(max(n_ctx, 1), dtype=torch.float32))

    def set_context(self, x: torch.Tensor, m: torch.Tensor, y: torch.Tensor) -> None:
        self.n_ctx = int(x.shape[0])
        self.register_buffer("ctx_x", x.detach().clone().to(dtype=torch.float32))
        self.register_buffer("ctx_m", m.detach().clone().to(dtype=torch.float32))
        self.register_buffer("ctx_y", y.detach().clone().to(dtype=torch.float32))

    def _encode_rows(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        clean_x = torch.where(torch.isfinite(x) & (m < 0.5), x, torch.zeros_like(x))
        clean_m = torch.where(torch.isfinite(m), m, torch.ones_like(m)).clamp(0.0, 1.0)
        h = self.feature_enc(torch.cat([clean_x, clean_m], dim=-1))
        all_missing = (clean_m.mean(dim=-1, keepdim=True) > 0.9999).to(h.dtype)
        return h + all_missing * self.missing_row_emb

    def forward(
        self,
        query_x: torch.Tensor,
        query_m: torch.Tensor,
        *,
        ctx_x: torch.Tensor | None = None,
        ctx_m: torch.Tensor | None = None,
        ctx_y: torch.Tensor | None = None,
        mask_self: bool = False,
    ) -> torch.Tensor:
        cx = self.ctx_x if ctx_x is None else ctx_x
        cm = self.ctx_m if ctx_m is None else ctx_m
        cy = self.ctx_y if ctx_y is None else ctx_y

        b_size = query_x.shape[0]
        n_ctx = cx.shape[0]

        h_q = self._encode_rows(query_x, query_m)  # (B, D)
        h_c = self._encode_rows(cx, cm)  # (N, D)
        h_v = h_c + self.y_enc(cy.unsqueeze(-1))  # (N, D)

        q = self.q_proj(h_q).view(b_size, self.n_heads, self.head_dim)  # (B, H, d)
        k = self.k_proj(h_c).view(n_ctx, self.n_heads, self.head_dim)  # (N, H, d)
        v = self.v_proj(h_v).view(n_ctx, self.n_heads, self.head_dim)  # (N, H, d)

        tau = torch.clamp(self.log_tau.exp(), min=0.05, max=20.0)
        logits = torch.einsum("bhd,nhd->bhn", q, k) / (math.sqrt(self.head_dim) * tau)

        if mask_self and b_size == n_ctx and n_ctx > 1:
            diag = torch.eye(n_ctx, device=logits.device, dtype=torch.bool).unsqueeze(1)
            logits = logits.masked_fill(diag, -1e9)

        attn = F.softmax(logits, dim=-1)  # (B, H, N)
        ctx_summary = torch.einsum("bhn,nhd->bhd", attn, v).reshape(b_size, self.d_model)
        ctx_summary = self.norm_ctx(self.attn_out(ctx_summary))

        # Mean-head kernel target readout directly over stored context targets
        attn_mean = attn.mean(dim=1)  # (B, N)
        y_nw = torch.matmul(attn_mean, cy).unsqueeze(-1)  # (B, 1)

        fused = torch.cat([h_q, ctx_summary, y_nw], dim=-1)
        return self.head(fused).squeeze(-1)


def _instantiate_tabpfn_regressor(
    cfg: dict[str, Any],
    *,
    device: str,
) -> Any:
    """Instantiate installed TabPFNRegressor with license-safe default version ('v2')."""
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    tcfg = cfg.get("tabpfn", {})
    version_str = str(tcfg.get("model_version", "v2")).lower()
    overrides: dict[str, Any] = {
        "n_estimators": int(tcfg.get("n_estimators", 8)),
        "fit_mode": str(tcfg.get("fit_mode", "fit_preprocessors")),
        "random_state": int(tcfg.get("random_state", 42)),
        "ignore_pretraining_limits": bool(tcfg.get("ignore_pretraining_limits", False)),
        "device": device,
        "show_progress_bar": False,
    }
    if version_str in _NON_COMMERCIAL_TABPFN_VERSIONS and not bool(tcfg.get("allow_non_commercial", False)):
        raise PermissionError(
            f"TabPFN model version '{version_str}' weights carry a NON-COMMERCIAL license. "
            "Use model_version='v2' (Prior Labs License: Apache 2.0 + attribution) or set "
            "tabpfn.allow_non_commercial=true only for non-commercial research."
        )

    version_map = {mv.value: mv for mv in ModelVersion}
    if version_str in version_map:
        return TabPFNRegressor.create_default_for_version(version_map[version_str], **overrides)
    if version_str == "auto":
        return TabPFNRegressor(**overrides)
    raise ValueError(f"Unsupported tabpfn.model_version '{version_str}'. Valid: {sorted(version_map)} + ['auto']")


class X1CryptoRiskModel(BaseV2Model):
    """Model X1 (Crypto risk score) supporting TabPFN and offline context-attention fallback."""

    model_id = "X1"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config if config is not None else load_x1_config())
        self.backend: str = str(self.config.get("backend", "tabpfn")).lower()
        if self.backend not in ("tabpfn", "context_attn"):
            raise ValueError(f"Unsupported X1 backend '{self.backend}'. Choose 'tabpfn' or 'context_attn'.")
        self.scaler: X1ScalerState | None = None
        self.net: ContextAttentionRegressor | None = None
        self.tabpfn_estimator: Any | None = None
        self.trained_through: pd.Timestamp | None = None
        self.feature_names: list[str] = list(X1_FEATURE_NAMES)

    def _build_context_net(self, n_features: int, n_ctx: int) -> ContextAttentionRegressor:
        arch = self.config.get("architecture", {})
        return ContextAttentionRegressor(
            n_features=n_features,
            n_ctx=n_ctx,
            d_model=int(arch.get("d_model", 64)),
            n_heads=int(arch.get("n_heads", 4)),
            d_ff=int(arch.get("d_ff", 128)),
            dropout=float(arch.get("dropout", 0.0)),
            attn_temperature=float(arch.get("attn_temperature", 1.0)),
        )

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = enforce_cpu_when_locked(device)
        x_raw = np.asarray(dataset["X"], dtype=np.float32)
        m_raw = np.asarray(dataset["M"], dtype=np.float32)
        y_raw = np.asarray(dataset["y"], dtype=np.float32)
        if x_raw.ndim != 2 or y_raw.ndim != 1 or x_raw.shape[0] != y_raw.shape[0]:
            raise ValueError("Invalid X1 dataset shapes; expected X:(N,F), M:(N,F), y:(N,).")
        if x_raw.shape[0] < 2:
            raise ValueError("X1 requires at least 2 training rows.")

        tcfg_key = "smoke_training" if smoke else "training"
        tcfg = self.config.get(tcfg_key, self.config.get("training", {}))
        clip = float(tcfg.get("scaler_clip", 10.0))
        self.scaler = X1ScalerState.fit(x_raw, m_raw, clip=clip)
        self.feature_names = list(dataset.get("feature_names", X1_FEATURE_NAMES))
        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])

        if self.backend == "tabpfn":
            if smoke:
                raise RuntimeError(
                    "TabPFN backend must not download weights during offline smoke tests. "
                    "Use tiny=True or backend='context_attn' for smoke mode."
                )
            append_mask = bool(self.config.get("tabpfn", {}).get("append_missing_mask", True))
            x_scaled = self.scaler.transform(x_raw, m_raw, keep_nan=True)
            x_fit = np.concatenate([x_scaled, m_raw], axis=1) if append_mask else x_scaled
            est = _instantiate_tabpfn_regressor(self.config, device=resolved_device)
            est.fit(x_fit, y_raw)
            self.tabpfn_estimator = est
            preds = np.asarray(est.predict(x_fit), dtype=np.float64)
            mse = float(np.mean((preds - y_raw.astype(np.float64)) ** 2))
            var = float(np.var(y_raw.astype(np.float64)))
            r2 = float(1.0 - mse / var) if var > 1e-12 else 0.0
            return {"train_mse": mse, "train_r2": r2, "n_samples": float(x_raw.shape[0])}

        # Offline pure-PyTorch context-attention backend
        seed = int(tcfg.get("seed", 42))
        torch.manual_seed(seed)
        np.random.seed(seed)

        dev = torch.device(resolved_device)
        x_scaled = torch.tensor(self.scaler.transform(x_raw, m_raw, keep_nan=False), dtype=torch.float32, device=dev)
        m_t = torch.tensor(m_raw, dtype=torch.float32, device=dev)
        y_t = torch.tensor(y_raw, dtype=torch.float32, device=dev)

        net = self._build_context_net(n_features=x_raw.shape[1], n_ctx=x_raw.shape[0]).to(dev)
        net.set_context(x_scaled, m_t, y_t)
        self.net = net

        lr = float(tcfg.get("lr", 0.02 if smoke else 0.005))
        wd = float(tcfg.get("weight_decay", 0.0 if smoke else 0.001))
        max_epochs = int(tcfg.get("max_epochs", 150 if smoke else 200))
        grad_clip = float(tcfg.get("grad_clip_norm", 1.0))
        loo_w = float(tcfg.get("loo_loss_weight", 0.15 if smoke else 0.25))

        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)

        net.eval()
        with torch.no_grad():
            init_pred = net(x_scaled, m_t, mask_self=False)
            init_mse = float(F.mse_loss(init_pred, y_t).item())
            init_loo = float(F.mse_loss(net(x_scaled, m_t, mask_self=True), y_t).item())

        net.train()
        final_loss = init_mse
        for _ in range(max_epochs):
            opt.zero_grad()
            pred_full = net(x_scaled, m_t, mask_self=False)
            pred_loo = net(x_scaled, m_t, mask_self=True)
            loss = (1.0 - loo_w) * F.mse_loss(pred_full, y_t) + loo_w * F.mse_loss(pred_loo, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()
            final_loss = float(loss.item())

        net.eval()
        with torch.no_grad():
            final_pred = net(x_scaled, m_t, mask_self=False)
            final_mse = float(F.mse_loss(final_pred, y_t).item())
            final_loo = float(F.mse_loss(net(x_scaled, m_t, mask_self=True), y_t).item())
            y_var = float(torch.var(y_t, unbiased=False).item())
            r2 = float(1.0 - final_mse / y_var) if y_var > 1e-12 else 0.0

        return {
            "init_mse": init_mse,
            "final_mse": final_mse,
            "final_loss": final_loss,
            "init_loo_mse": init_loo,
            "final_loo_mse": final_loo,
            "mse_reduction_frac": float((init_mse - final_mse) / max(init_mse, 1e-12)),
            "train_r2": r2,
            "n_samples": float(x_raw.shape[0]),
        }

    def predict_array(self, x_raw: np.ndarray, m_raw: np.ndarray) -> np.ndarray:
        """Predict scalar crypto risk scores for a batch of feature rows (B, F)."""
        if self.scaler is None:
            raise RuntimeError("X1 model must be fitted or loaded before predict().")
        if self.backend == "tabpfn":
            if self.tabpfn_estimator is None:
                raise RuntimeError("TabPFN estimator is not initialized.")
            append_mask = bool(self.config.get("tabpfn", {}).get("append_missing_mask", True))
            x_scaled = self.scaler.transform(x_raw, m_raw, keep_nan=True)
            x_in = np.concatenate([x_scaled, m_raw], axis=1) if append_mask else x_scaled
            preds = np.asarray(self.tabpfn_estimator.predict(x_in), dtype=np.float64)
            return np.where(np.isfinite(preds), preds, 0.0)

        if self.net is None:
            raise RuntimeError("ContextAttentionRegressor is not initialized.")
        self.net.eval()
        dev = next(self.net.parameters()).device
        x_scaled = torch.tensor(self.scaler.transform(x_raw, m_raw, keep_nan=False), dtype=torch.float32, device=dev)
        m_t = torch.tensor(m_raw, dtype=torch.float32, device=dev)
        with torch.no_grad():
            out = self.net(x_scaled, m_t, mask_self=False).cpu().numpy().astype(np.float64)
        return np.where(np.isfinite(out), out, 0.0)

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        rt = _to_utc_ts(run_time)
        if score_inputs:
            self.validate_inputs(score_inputs, raw_inputs, strict_required=False)
        else:
            self.validate_inputs({}, raw_inputs, strict_required=True)

        x_row, m_row, all_missing = raw_inputs_to_x1_features(
            raw_inputs,
            rt,
            self.config,
            strict_required=True,
        )
        pred_val = float(self.predict_array(x_row[None, :], m_row[None, :])[0])
        if not np.isfinite(pred_val):
            pred_val = 0.0

        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt

        df = pd.DataFrame(
            [
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": str(self.config.get("output_name", "crypto_macro_risk")),
                    "asset_id": str(self.config.get("asset_id", "BTC/USD")),
                    "value": np.float64(pred_val),
                    "missing_flag": np.int8(1 if all_missing else 0),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            ]
        )[list(SCORES_COLUMNS)]
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return df

    def save(self, path: Path | str) -> Path:
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.scaler is None:
            raise RuntimeError("Cannot save an unfitted X1 model.")

        meta: dict[str, Any] = {
            "model_id": self.model_id,
            "backend": self.backend,
            "config": self.config,
            "scaler": self.scaler.to_dict(),
            "feature_names": self.feature_names,
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
        }
        if self.backend == "tabpfn":
            from tabpfn import save_fitted_tabpfn_model

            if self.tabpfn_estimator is None:
                raise RuntimeError("Cannot save unfitted TabPFN estimator.")
            fit_path = out_dir / "tabpfn_model.tabpfn_fit"
            save_fitted_tabpfn_model(self.tabpfn_estimator, fit_path)
            meta["tabpfn_file"] = fit_path.name
        else:
            if self.net is None:
                raise RuntimeError("Cannot save unfitted ContextAttentionRegressor.")
            meta["n_features"] = int(self.net.n_features)
            meta["n_ctx"] = int(self.net.n_ctx)
            torch.save(self.net.state_dict(), out_dir / "weights.pt")
            meta["weights_file"] = "weights.pt"

        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu") -> "X1CryptoRiskModel":
        in_dir = Path(path)
        meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        obj = cls(config=meta["config"])
        obj.backend = str(meta["backend"]).lower()
        obj.scaler = X1ScalerState.from_dict(meta["scaler"])
        obj.feature_names = list(meta.get("feature_names", X1_FEATURE_NAMES))
        tt = meta.get("trained_through")
        obj.trained_through = _to_utc_ts(tt) if tt else None

        if obj.backend == "tabpfn":
            from tabpfn import load_fitted_tabpfn_model

            fit_path = in_dir / str(meta.get("tabpfn_file", "tabpfn_model.tabpfn_fit"))
            obj.tabpfn_estimator = load_fitted_tabpfn_model(fit_path, device=device)
        else:
            dev = torch.device(enforce_cpu_when_locked(device))
            net = obj._build_context_net(
                n_features=int(meta["n_features"]),
                n_ctx=int(meta["n_ctx"]),
            ).to(dev)
            state = torch.load(in_dir / str(meta.get("weights_file", "weights.pt")), map_location=dev, weights_only=True)
            net.load_state_dict(state)
            net.eval()
            obj.net = net
        return obj

    def count_parameters(self) -> int | None:
        if self.backend == "tabpfn":
            return None
        if self.net is None:
            tmp = self._build_context_net(n_features=len(self.feature_names), n_ctx=1)
            return int(sum(p.numel() for p in tmp.parameters()))
        return int(sum(p.numel() for p in self.net.parameters()))
