"""Model X2: Consumer well-being — Unsupervised Variational State-Space Model (VSSM).

Pure PyTorch causal filtering state-space model with 1 hidden latent trend state z_t:
  - Prior transition: z_0 ~ N(0, 1), z_t | z_{t-1} ~ N(a * z_{t-1}, sigma_eps^2)
    with a = ar_max * sigmoid(ar_logit) in (0, ar_max) for a smooth positive trend.
  - Strictly causal filtering posterior: q(z_t | z_{t-1}, x_{1:t}) via a unidirectional
    GRU over [x_t, m_t] combined with z_{t-1}.
  - Observation decoder: p(x_t | z_t) = N(dec(z_t), diag(sigma_obs^2)) with loss masked
    strictly to observed entries.
  - Training-split sign-pinning: fits s in {-1, +1} strictly on the training split so
    corr(s * z_train, consumer_sentiment_umich_train) >= 0, preventing sign flips on retrain.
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
import yaml

from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.x2.dataset import (
    X2_DEFAULT_REFERENCE_FIELD,
    inputs_to_x2_tensors,
    x2_feature_names,
)
from src.paths import CONFIGS_DIR

DEFAULT_X2_CONFIG_PATH = CONFIGS_DIR / "models" / "x2.yaml"


def load_x2_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load X2 YAML config; when tiny=True, overlay compact CPU-smoke hyperparameters."""
    cfg_path = Path(path) if path is not None else DEFAULT_X2_CONFIG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if tiny and "tiny" in cfg:
        cfg = copy.deepcopy(cfg)
        tiny_cfg = dict(cfg["tiny"])
        for inp_key in ("seq_len", "step_days"):
            if inp_key in tiny_cfg:
                cfg.setdefault("inputs", {})[inp_key] = int(tiny_cfg[inp_key])
        cfg["architecture"] = {
            **cfg.get("architecture", {}),
            **{k: v for k, v in tiny_cfg.items() if k not in ("seq_len", "step_days")},
        }
    return cfg


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 2:
        return float("nan")
    xv = x[valid].astype(np.float64)
    yv = y[valid].astype(np.float64)
    xs = float(np.std(xv))
    ys = float(np.std(yv))
    if xs < 1e-12 or ys < 1e-12:
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])


@dataclass
class X2ScalerState:
    """Train-only per-feature standardization statistics (missing/non-finite entries excluded)."""

    mean: list[float]
    std: list[float]
    clip: float = 10.0

    @classmethod
    def fit(cls, x: np.ndarray, m: np.ndarray, *, clip: float = 10.0) -> "X2ScalerState":
        # x, m: (N, T, D)
        n_feat = int(x.shape[-1])
        means: list[float] = []
        stds: list[float] = []
        for j in range(n_feat):
            xj = x[..., j]
            mj = m[..., j]
            valid = np.isfinite(xj) & (mj < 0.5)
            vals = xj[valid]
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

    def transform(self, x: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_a = np.asarray(self.mean, dtype=np.float32)
        sd_a = np.asarray(self.std, dtype=np.float32)
        clean_m = np.where(np.isfinite(m), m, 1.0).clip(0.0, 1.0).astype(np.float32)
        valid = np.isfinite(x) & (clean_m < 0.5)
        safe_x = np.where(valid, x, mu_a)
        z = np.clip((safe_x - mu_a) / sd_a, -self.clip, self.clip)
        out_x = np.where(valid, z, 0.0).astype(np.float32)
        out_m = np.where(valid, 0.0, 1.0).astype(np.float32)
        return out_x, out_m

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "X2ScalerState":
        return cls(
            mean=[float(v) for v in data["mean"]],
            std=[float(v) for v in data["std"]],
            clip=float(data.get("clip", 10.0)),
        )


class VariationalStateSpaceNet(nn.Module):
    """Strictly causal AR(1) Variational State-Space Model with 1 latent trend state z_t."""

    def __init__(
        self,
        *,
        input_dim: int,
        enc_hidden_dim: int = 48,
        dec_hidden_dim: int = 32,
        dropout: float = 0.1,
        ar_init_logit: float = 1.7,
        ar_max: float = 0.99,
        log_var_min: float = -6.0,
        log_var_max: float = 2.0,
        obs_log_var_min: float = -4.0,
        obs_log_var_max: float = 2.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.enc_hidden_dim = int(enc_hidden_dim)
        self.dec_hidden_dim = int(dec_hidden_dim)
        self.ar_max = float(ar_max)
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)
        self.obs_log_var_min = float(obs_log_var_min)
        self.obs_log_var_max = float(obs_log_var_max)

        # Strictly causal unidirectional filtering encoder
        self.encoder_gru = nn.GRU(
            input_size=2 * self.input_dim,
            hidden_size=self.enc_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.post_net = nn.Sequential(
            nn.Linear(self.enc_hidden_dim + 1, self.enc_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.enc_hidden_dim, 2),
        )

        # AR(1) latent transition parameters: z_t = a * z_{t-1} + eps_t
        self.ar_logit = nn.Parameter(torch.tensor(float(ar_init_logit), dtype=torch.float32))
        self.log_var_eps = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

        # Observation likelihood decoder: p(x_t | z_t)
        self.decoder = nn.Sequential(
            nn.Linear(1, self.dec_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.dec_hidden_dim, self.input_dim),
        )
        self.obs_log_var = nn.Parameter(torch.zeros(self.input_dim, dtype=torch.float32))

    @property
    def ar_coef(self) -> torch.Tensor:
        return self.ar_max * torch.sigmoid(self.ar_logit)

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        *,
        stochastic: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run causal filtering over (B, T, D) inputs and decode reconstructions."""
        if stochastic is None:
            stochastic = self.training

        valid = torch.isfinite(x) & (m < 0.5)
        clean_x = torch.where(valid, x, torch.zeros_like(x))
        clean_m = (~valid).to(x.dtype)

        enc_in = torch.cat([clean_x, clean_m], dim=-1)  # (B, T, 2D)
        h_seq, _ = self.encoder_gru(enc_in)  # (B, T, H)

        batch_size, seq_len, _ = h_seq.shape
        device = h_seq.device
        dtype = h_seq.dtype

        a = self.ar_coef.to(dtype=dtype)
        lv_eps = self.log_var_eps.clamp(self.log_var_min, self.log_var_max).to(dtype=dtype)
        zero_lv = torch.zeros((), device=device, dtype=dtype)
        zero_z = torch.zeros((batch_size, 1), device=device, dtype=dtype)

        mu_list: list[torch.Tensor] = []
        lv_list: list[torch.Tensor] = []
        z_list: list[torch.Tensor] = []
        kl_list: list[torch.Tensor] = []

        z_prev = zero_z
        for t in range(seq_len):
            h_t = h_seq[:, t, :]
            post_in = torch.cat([h_t, z_prev], dim=-1)
            mu_t, raw_lv_t = self.post_net(post_in).chunk(2, dim=-1)
            lv_t = raw_lv_t.clamp(self.log_var_min, self.log_var_max)

            if stochastic:
                std_t = torch.exp(0.5 * lv_t)
                z_t = mu_t + std_t * torch.randn_like(mu_t)
            else:
                z_t = mu_t

            if t == 0:
                mu_p = zero_z
                lv_p = zero_lv
            else:
                mu_p = a * z_prev
                lv_p = lv_eps

            var_p = torch.exp(lv_p)
            kl_t = 0.5 * (
                torch.exp(lv_t - lv_p) + ((mu_t - mu_p) ** 2) / var_p - 1.0 + (lv_p - lv_t)
            )  # (B, 1)

            mu_list.append(mu_t)
            lv_list.append(lv_t)
            z_list.append(z_t)
            kl_list.append(kl_t)
            z_prev = z_t

        mu_seq = torch.cat(mu_list, dim=-1)  # (B, T)
        lv_seq = torch.cat(lv_list, dim=-1)  # (B, T)
        z_seq = torch.cat(z_list, dim=-1)  # (B, T)
        kl_seq = torch.cat(kl_list, dim=-1)  # (B, T)

        x_hat = self.decoder(z_seq.unsqueeze(-1))  # (B, T, D)
        return {
            "mu": mu_seq,
            "log_var": lv_seq,
            "z": z_seq,
            "kl": kl_seq,
            "x_hat": x_hat,
            "valid": valid,
        }

    def compute_loss(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        *,
        beta_kl: float = 0.05,
        stochastic: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.forward(x, m, stochastic=stochastic)
        valid_f = out["valid"].to(x.dtype)
        clean_x = torch.where(out["valid"], x, torch.zeros_like(x))
        diff = clean_x - out["x_hat"]

        obs_lv = self.obs_log_var.clamp(self.obs_log_var_min, self.obs_log_var_max).view(1, 1, -1)
        nll_elem = 0.5 * ((diff ** 2) * torch.exp(-obs_lv) + obs_lv)

        denom = valid_f.sum().clamp(min=1.0)
        recon_nll = (nll_elem * valid_f).sum() / denom
        recon_mse = ((diff ** 2) * valid_f).sum() / denom
        kl_mean = out["kl"].mean()
        neg_elbo = recon_nll + float(beta_kl) * kl_mean
        return {
            "loss": neg_elbo,
            "recon_nll": recon_nll,
            "recon_mse": recon_mse,
            "kl": kl_mean,
            "mu": out["mu"],
        }


class X2ConsumerWellbeingModel(BaseV2Model):
    """Model X2 (Consumer well-being) wrapper conforming to BaseV2Model and SCORES_SCHEMA."""

    model_id = "X2"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config if config is not None else load_x2_config())
        self.feature_names: tuple[str, ...] = x2_feature_names(self.config)
        self.reference_field: str = str(self.config.get("reference_field", X2_DEFAULT_REFERENCE_FIELD))
        self.scaler: X2ScalerState | None = None
        self.net: VariationalStateSpaceNet = self._build_net()
        self.sign_multiplier: int = 1
        self.train_ref_corr: float | None = None
        self.trained_through: pd.Timestamp | None = None

    def _build_net(self) -> VariationalStateSpaceNet:
        arch = self.config.get("architecture", {})
        return VariationalStateSpaceNet(
            input_dim=len(self.feature_names),
            enc_hidden_dim=int(arch.get("enc_hidden_dim", 48)),
            dec_hidden_dim=int(arch.get("dec_hidden_dim", 32)),
            dropout=float(arch.get("dropout", 0.1)),
            ar_init_logit=float(arch.get("ar_init_logit", 1.7)),
            ar_max=float(arch.get("ar_max", 0.99)),
            log_var_min=float(arch.get("log_var_min", -6.0)),
            log_var_max=float(arch.get("log_var_max", 2.0)),
            obs_log_var_min=float(arch.get("obs_log_var_min", -4.0)),
            obs_log_var_max=float(arch.get("obs_log_var_max", 2.0)),
        )

    def _resolve_reference_arrays(self, dataset: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        if "ref_values" in dataset and "ref_mask" in dataset:
            ref_v = np.asarray(dataset["ref_values"], dtype=np.float64)
            ref_m = np.asarray(dataset["ref_mask"], dtype=np.float64)
            return ref_v, ref_m
        if self.reference_field in self.feature_names:
            idx = self.feature_names.index(self.reference_field)
            x = np.asarray(dataset["x"], dtype=np.float64)
            m = np.asarray(dataset["m"], dtype=np.float64)
            return x[..., idx], m[..., idx]
        zeros = np.zeros(dataset["x"].shape[:2], dtype=np.float64)
        ones = np.ones(dataset["x"].shape[:2], dtype=np.float64)
        return zeros, ones

    def _fit_sign_pinning(
        self,
        mu_train: np.ndarray,
        ref_values: np.ndarray,
        ref_mask: np.ndarray,
    ) -> tuple[int, float]:
        """Determine sign s in {-1, +1} strictly on training split so corr(s * z, umich) >= 0."""
        # Prefer last timestep of each window (directly matches predict() output)
        if mu_train.ndim == 2 and ref_values.ndim == 2:
            last_valid = np.isfinite(mu_train[:, -1]) & np.isfinite(ref_values[:, -1]) & (ref_mask[:, -1] < 0.5)
            if int(last_valid.sum()) >= 3:
                r = _safe_pearson(mu_train[last_valid, -1], ref_values[last_valid, -1])
                if np.isfinite(r):
                    sign = 1 if r >= 0.0 else -1
                    return sign, float(sign * r)

        flat_valid = np.isfinite(mu_train) & np.isfinite(ref_values) & (ref_mask < 0.5)
        r_all = _safe_pearson(mu_train[flat_valid], ref_values[flat_valid])
        if np.isfinite(r_all):
            sign = 1 if r_all >= 0.0 else -1
            return sign, float(sign * r_all)
        return 1, 0.0

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = enforce_cpu_when_locked(device)
        dev = torch.device(resolved_device)

        tcfg_key = "smoke_training" if smoke else "training"
        tcfg = self.config.get(tcfg_key, self.config.get("training", {}))

        seed = int(tcfg.get("seed", 42))
        torch.manual_seed(seed)
        np.random.seed(seed)

        x_raw = np.asarray(dataset["x"], dtype=np.float32)
        m_raw = np.asarray(dataset["m"], dtype=np.float32)
        if x_raw.ndim != 3 or m_raw.shape != x_raw.shape:
            raise ValueError(f"Expected X2 dataset x,m shape (N, T, D), got {x_raw.shape} and {m_raw.shape}.")
        if x_raw.shape[2] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {x_raw.shape[2]}.")

        clip = float(tcfg.get("scaler_clip", 10.0))
        self.scaler = X2ScalerState.fit(x_raw, m_raw, clip=clip)
        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])

        x_sc, m_sc = self.scaler.transform(x_raw, m_raw)
        x_t = torch.tensor(x_sc, dtype=torch.float32, device=dev)
        m_t = torch.tensor(m_sc, dtype=torch.float32, device=dev)

        self.net = self._build_net().to(dev)
        lr = float(tcfg.get("lr", 0.02 if smoke else 0.005))
        weight_decay = float(tcfg.get("weight_decay", 0.0 if smoke else 1e-4))
        max_epochs = int(tcfg.get("max_epochs", 180 if smoke else 200))
        batch_size = max(1, min(int(tcfg.get("batch_size", 16)), x_t.shape[0]))
        beta_kl = float(tcfg.get("beta_kl", 0.01 if smoke else 0.05))
        grad_clip = float(tcfg.get("grad_clip_norm", 1.0))

        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay)

        self.net.eval()
        with torch.no_grad():
            init_stats = self.net.compute_loss(x_t, m_t, beta_kl=beta_kl, stochastic=False)
            init_loss = float(init_stats["loss"].item())
            init_mse = float(init_stats["recon_mse"].item())

        n_samples = int(x_t.shape[0])
        self.net.train()
        for _ in range(max_epochs):
            perm = torch.randperm(n_samples, device=dev)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                stats = self.net.compute_loss(x_t[idx], m_t[idx], beta_kl=beta_kl, stochastic=True)
                loss = stats["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), grad_clip)
                opt.step()

        self.net.eval()
        with torch.no_grad():
            final_stats = self.net.compute_loss(x_t, m_t, beta_kl=beta_kl, stochastic=False)
            final_loss = float(final_stats["loss"].item())
            final_mse = float(final_stats["recon_mse"].item())
            final_kl = float(final_stats["kl"].item())
            mu_train = final_stats["mu"].cpu().numpy()
            ar_coef = float(self.net.ar_coef.item())

        ref_v, ref_m = self._resolve_reference_arrays(dataset)
        sign, pinned_corr = self._fit_sign_pinning(mu_train, ref_v, ref_m)
        self.sign_multiplier = int(sign)
        self.train_ref_corr = float(pinned_corr)

        return {
            "init_loss": init_loss,
            "final_loss": final_loss,
            "init_recon_mse": init_mse,
            "final_recon_mse": final_mse,
            "final_kl": final_kl,
            "mse_reduction_frac": float((init_mse - final_mse) / max(init_mse, 1e-12)),
            "learned_ar_coef": ar_coef,
            "sign_multiplier": float(self.sign_multiplier),
            "train_ref_corr": float(pinned_corr),
            "n_samples": float(n_samples),
        }

    def filter_latent(self, x: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Return deterministic sign-pinned latent trajectory mu_t for (N, T, D) inputs."""
        if self.scaler is None:
            raise RuntimeError("X2 model must be fitted or loaded before filter_latent().")
        x_sc, m_sc = self.scaler.transform(
            np.asarray(x, dtype=np.float32),
            np.asarray(m, dtype=np.float32),
        )
        dev = next(self.net.parameters()).device
        x_t = torch.tensor(x_sc, dtype=torch.float32, device=dev)
        m_t = torch.tensor(m_sc, dtype=torch.float32, device=dev)
        self.net.eval()
        with torch.no_grad():
            out = self.net(x_t, m_t, stochastic=False)
            mu = out["mu"].cpu().numpy().astype(np.float64)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        return float(self.sign_multiplier) * mu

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
            raise RuntimeError("X2 model must be fitted or loaded before predict().")

        rt = _to_utc_ts(run_time)
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)

        pack = inputs_to_x2_tensors(score_inputs, raw_inputs, rt, self.config, strict_required=True)
        mu_seq = self.filter_latent(pack["x"][None, :, :], pack["m"][None, :, :])
        val = float(mu_seq[0, -1])
        if not np.isfinite(val):
            val = 0.0

        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt

        df = pd.DataFrame(
            [
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": str(self.config.get("output_name", "consumer_wellbeing")),
                    "asset_id": str(self.config.get("asset_id", "MACRO")),
                    "value": np.float64(val),
                    "missing_flag": np.int8(1 if bool(pack["all_missing"]) else 0),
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
            raise RuntimeError("Cannot save an unfitted X2 model.")
        torch.save(self.net.state_dict(), out_dir / "weights.pt")
        meta = {
            "model_id": self.model_id,
            "config": self.config,
            "scaler": self.scaler.to_dict(),
            "sign_multiplier": int(self.sign_multiplier),
            "reference_field": self.reference_field,
            "train_ref_corr": self.train_ref_corr,
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "weights_file": "weights.pt",
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu") -> "X2ConsumerWellbeingModel":
        in_dir = Path(path)
        meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        dev = torch.device(enforce_cpu_when_locked(device))
        obj = cls(config=meta["config"])
        obj.scaler = X2ScalerState.from_dict(meta["scaler"])
        obj.sign_multiplier = 1 if int(meta.get("sign_multiplier", 1)) >= 0 else -1
        obj.reference_field = str(meta.get("reference_field", X2_DEFAULT_REFERENCE_FIELD))
        obj.train_ref_corr = meta.get("train_ref_corr")
        tt = meta.get("trained_through")
        obj.trained_through = _to_utc_ts(tt) if tt else None
        state = torch.load(
            in_dir / str(meta.get("weights_file", "weights.pt")),
            map_location=dev,
            weights_only=True,
        )
        obj.net = obj._build_net().to(dev)
        obj.net.load_state_dict(state)
        obj.net.eval()
        return obj

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))
