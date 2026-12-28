"""Model X3: Global health score — Unsupervised Masked Autoencoder + PCA shrinkage.

Pure PyTorch tabular Masked Autoencoder (MAE) over FULL_MACRO_SET_RAW + upstream P2:
  - Randomly masks observed input features during training (learned mask_token_embed)
    and reconstructs them, while replacing genuinely missing features (including
    skipped P2 with missing_flag=1) with a learned missing_embed + explicit 0/1 flags.
  - Fits a train-only SVD/PCA shrinkage projection from the MAE latent representation h
    (dim enc_dim) down to 4 orthogonal global health numbers:
    (global_health_1, global_health_2, global_health_3, global_health_4).
  - Sign-pins global_health_1 (PC1) strictly on the training split to the reference
    series ``world_industrial_production`` so corr(global_health_1, wip_train) >= 0.
    Components 2..4 use deterministic max-abs-loading sign alignment so retraining
    never randomly flips signs.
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
from src.models.x3.dataset import (
    X3_DEFAULT_REFERENCE_FIELD,
    X3_OUTPUT_NAMES,
    inputs_to_x3_tensors,
    x3_feature_names,
)
from src.paths import CONFIGS_DIR

DEFAULT_X3_CONFIG_PATH = CONFIGS_DIR / "models" / "x3.yaml"


def load_x3_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load X3 YAML config; when tiny=True, overlay compact CPU-smoke hyperparameters."""
    cfg_path = Path(path) if path is not None else DEFAULT_X3_CONFIG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if tiny and "tiny" in cfg:
        cfg = copy.deepcopy(cfg)
        cfg["architecture"] = {**cfg.get("architecture", {}), **dict(cfg["tiny"])}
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
class X3ScalerState:
    """Train-only per-feature standardization statistics (missing/non-finite excluded)."""

    mean: list[float]
    std: list[float]
    clip: float = 10.0

    @classmethod
    def fit(cls, x: np.ndarray, m: np.ndarray, *, clip: float = 10.0) -> "X3ScalerState":
        n_feat = int(x.shape[1])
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
    def from_dict(cls, data: dict[str, Any]) -> "X3ScalerState":
        return cls(
            mean=[float(v) for v in data["mean"]],
            std=[float(v) for v in data["std"]],
            clip=float(data.get("clip", 10.0)),
        )


@dataclass
class X3ShrinkState:
    """Train-only PCA/SVD shrinkage projection + sign-pinning metadata."""

    mean: list[float]
    components: list[list[float]]  # shape (n_outputs, enc_dim)
    sign_vector: list[int]         # shape (n_outputs,), values in {-1, +1}
    explained_var_ratio: list[float]

    def project(self, h: np.ndarray) -> np.ndarray:
        mu = np.asarray(self.mean, dtype=np.float64)[None, :]
        comp = np.asarray(self.components, dtype=np.float64)
        signs = np.asarray(self.sign_vector, dtype=np.float64)[None, :]
        z = (np.asarray(h, dtype=np.float64) - mu) @ comp.T
        z = z * signs
        return np.where(np.isfinite(z), z, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "X3ShrinkState":
        return cls(
            mean=[float(v) for v in data["mean"]],
            components=[[float(c) for c in row] for row in data["components"]],
            sign_vector=[1 if int(s) >= 0 else -1 for s in data["sign_vector"]],
            explained_var_ratio=[float(v) for v in data.get("explained_var_ratio", [])],
        )


class GlobalHealthMAENet(nn.Module):
    """Tabular Masked Autoencoder over macro features + upstream P2 score slots."""

    def __init__(
        self,
        *,
        n_features: int,
        enc_hidden_dim: int = 128,
        enc_dim: int = 64,
        dec_hidden_dim: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.enc_hidden_dim = int(enc_hidden_dim)
        self.enc_dim = int(enc_dim)
        self.dec_hidden_dim = int(dec_hidden_dim)

        # Learned replacement vectors for genuinely missing vs artificially masked entries
        self.missing_embed = nn.Parameter(torch.zeros(self.n_features, dtype=torch.float32))
        self.mask_token_embed = nn.Parameter(torch.zeros(self.n_features, dtype=torch.float32))

        self.encoder = nn.Sequential(
            nn.Linear(3 * self.n_features, self.enc_hidden_dim),
            nn.LayerNorm(self.enc_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.enc_hidden_dim, self.enc_dim),
            nn.LayerNorm(self.enc_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.enc_dim, self.dec_hidden_dim),
            nn.LayerNorm(self.dec_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.dec_hidden_dim, self.n_features),
        )

    def encode(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        art_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        valid = torch.isfinite(x) & (m < 0.5)
        clean_x = torch.where(valid, x, torch.zeros_like(x))
        if art_mask is None:
            am = torch.zeros_like(valid)
        else:
            am = art_mask.bool() & valid

        miss_emb = self.missing_embed.unsqueeze(0).expand_as(clean_x)
        mask_emb = self.mask_token_embed.unsqueeze(0).expand_as(clean_x)
        x_in = torch.where(valid, clean_x, miss_emb)
        x_in = torch.where(am, mask_emb, x_in)

        obs_flag = (~valid).to(x.dtype)
        art_flag = am.to(x.dtype)
        enc_in = torch.cat([x_in, obs_flag, art_flag], dim=-1)
        h = self.encoder(enc_in)
        return h, valid, am, clean_x

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        art_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h, valid, am, clean_x = self.encode(x, m, art_mask=art_mask)
        x_hat = self.decoder(h)
        return {"h": h, "x_hat": x_hat, "valid": valid, "art_mask": am, "clean_x": clean_x}

    def compute_mae_loss(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        *,
        mask_ratio: float = 0.30,
        visible_loss_weight: float = 0.25,
        unmasked_row_prob: float = 0.20,
        apply_mask: bool = True,
    ) -> dict[str, torch.Tensor]:
        valid = torch.isfinite(x) & (m < 0.5)
        if apply_mask and mask_ratio > 0.0:
            row_mask = torch.rand((x.shape[0], 1), device=x.device, dtype=x.dtype) >= float(unmasked_row_prob)
            art_mask = (torch.rand_like(x) < float(mask_ratio)) & valid & row_mask
        else:
            art_mask = torch.zeros_like(valid)

        out = self.forward(x, m, art_mask=art_mask)
        sq_err = (out["clean_x"] - out["x_hat"]) ** 2

        am_f = out["art_mask"].to(x.dtype)
        vis_f = (out["valid"] & (~out["art_mask"])).to(x.dtype)
        valid_f = out["valid"].to(x.dtype)

        masked_cnt = am_f.sum()
        vis_cnt = vis_f.sum()
        masked_mse = (sq_err * am_f).sum() / masked_cnt.clamp(min=1.0)
        vis_mse = (sq_err * vis_f).sum() / vis_cnt.clamp(min=1.0)
        full_mse = (sq_err * valid_f).sum() / valid_f.sum().clamp(min=1.0)

        if apply_mask and mask_ratio > 0.0 and float(masked_cnt.item()) > 0.0:
            loss = masked_mse + float(visible_loss_weight) * vis_mse
        else:
            loss = full_mse

        return {
            "loss": loss,
            "masked_mse": masked_mse,
            "full_mse": full_mse,
            "h": out["h"],
        }


class X3GlobalHealthModel(BaseV2Model):
    """Model X3 (Global health score) wrapper conforming to BaseV2Model and SCORES_SCHEMA."""

    model_id = "X3"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config if config is not None else load_x3_config())
        self.feature_names: tuple[str, ...] = x3_feature_names(self.config)
        self.output_names: tuple[str, ...] = tuple(self.config.get("output_names", X3_OUTPUT_NAMES))
        self.reference_field: str = str(self.config.get("reference_field", X3_DEFAULT_REFERENCE_FIELD))
        self.scaler: X3ScalerState | None = None
        self.shrink: X3ShrinkState | None = None
        self.net: GlobalHealthMAENet = self._build_net()
        self.train_ref_corr: float | None = None
        self.trained_through: pd.Timestamp | None = None

    def _build_net(self) -> GlobalHealthMAENet:
        arch = self.config.get("architecture", {})
        return GlobalHealthMAENet(
            n_features=len(self.feature_names),
            enc_hidden_dim=int(arch.get("enc_hidden_dim", 128)),
            enc_dim=int(arch.get("enc_dim", 64)),
            dec_hidden_dim=int(arch.get("dec_hidden_dim", 128)),
            dropout=float(arch.get("dropout", 0.15)),
        )

    def _fit_pca_and_sign_pinning(
        self,
        h_train: np.ndarray,
        ref_values: np.ndarray | None,
        ref_mask: np.ndarray | None,
    ) -> tuple[X3ShrinkState, float]:
        """Shrink enc_dim latent vector to n_outputs via train-only SVD/PCA and sign-pin PC1."""
        n_samples, enc_dim = h_train.shape
        n_out = len(self.output_names)
        h_clean = np.where(np.isfinite(h_train), h_train, 0.0).astype(np.float64)
        mu = h_clean.mean(axis=0)
        hc = h_clean - mu

        components = np.zeros((n_out, enc_dim), dtype=np.float64)
        evr = np.zeros(n_out, dtype=np.float64)
        if n_samples >= 2:
            _, s_vals, vt = np.linalg.svd(hc, full_matrices=False)
            k = min(n_out, vt.shape[0])
            components[:k] = vt[:k]
            var_vals = s_vals ** 2
            tot_var = float(var_vals.sum())
            if tot_var > 1e-12:
                evr[:k] = var_vals[:k] / tot_var

        # Deterministic max-abs-loading alignment for secondary components (2..n_out)
        sign_vector = [1] * n_out
        for j in range(1, n_out):
            row = components[j]
            max_idx = int(np.argmax(np.abs(row)))
            if row[max_idx] < 0.0:
                sign_vector[j] = -1

        # Tie global_health_1 (PC1) strictly to world_industrial_production on training split
        z_raw = hc @ components.T
        pinned_corr = 0.0
        if ref_values is not None and ref_mask is not None:
            rv = np.asarray(ref_values, dtype=np.float64)
            rm = np.asarray(ref_mask, dtype=np.float64)
            valid = np.isfinite(z_raw[:, 0]) & np.isfinite(rv) & (rm < 0.5)
            r = _safe_pearson(z_raw[valid, 0], rv[valid])
            if np.isfinite(r):
                sign_vector[0] = 1 if r >= 0.0 else -1
                pinned_corr = float(sign_vector[0] * r)

        shrink = X3ShrinkState(
            mean=[float(v) for v in mu],
            components=[[float(c) for c in row] for row in components],
            sign_vector=sign_vector,
            explained_var_ratio=[float(v) for v in evr],
        )
        return shrink, pinned_corr

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = enforce_cpu_when_locked(device)
        dev = torch.device(resolved_device)

        tcfg_key = "smoke_training" if smoke else "training"
        tcfg = self.config.get(tcfg_key, self.config.get("training", {}))
        arch = self.config.get("architecture", {})

        seed = int(tcfg.get("seed", 42))
        torch.manual_seed(seed)
        np.random.seed(seed)

        x_raw = np.asarray(dataset["x"], dtype=np.float32)
        m_raw = np.asarray(dataset["m"], dtype=np.float32)
        if x_raw.ndim != 2 or m_raw.shape != x_raw.shape:
            raise ValueError(f"Expected X3 dataset x,m shape (N, F), got {x_raw.shape} and {m_raw.shape}.")
        if x_raw.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {x_raw.shape[1]}.")

        clip = float(tcfg.get("scaler_clip", 10.0))
        self.scaler = X3ScalerState.fit(x_raw, m_raw, clip=clip)
        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])

        x_sc, m_sc = self.scaler.transform(x_raw, m_raw)
        x_t = torch.tensor(x_sc, dtype=torch.float32, device=dev)
        m_t = torch.tensor(m_sc, dtype=torch.float32, device=dev)

        self.net = self._build_net().to(dev)
        lr = float(tcfg.get("lr", 0.015 if smoke else 0.003))
        weight_decay = float(tcfg.get("weight_decay", 0.0 if smoke else 1e-4))
        max_epochs = int(tcfg.get("max_epochs", 220 if smoke else 220))
        batch_size = max(1, min(int(tcfg.get("batch_size", 16)), x_t.shape[0]))
        grad_clip = float(tcfg.get("grad_clip_norm", 1.0))
        mask_ratio = float(arch.get("mask_ratio", 0.25 if smoke else 0.30))
        vis_weight = float(arch.get("visible_loss_weight", 0.25))
        unmasked_row_prob = float(arch.get("unmasked_row_prob", 0.20))

        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(max_epochs, 1))

        self.net.eval()
        with torch.no_grad():
            init_eval = self.net.compute_mae_loss(x_t, m_t, apply_mask=False)
            init_full_mse = float(init_eval["full_mse"].item())
            init_masked_eval = self.net.compute_mae_loss(
                x_t,
                m_t,
                mask_ratio=mask_ratio,
                visible_loss_weight=vis_weight,
                unmasked_row_prob=unmasked_row_prob,
                apply_mask=True,
            )
            init_masked_loss = float(init_masked_eval["loss"].item())

        n_samples = int(x_t.shape[0])
        self.net.train()
        final_train_loss = init_masked_loss
        for _ in range(max_epochs):
            perm = torch.randperm(n_samples, device=dev)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                stats = self.net.compute_mae_loss(
                    x_t[idx],
                    m_t[idx],
                    mask_ratio=mask_ratio,
                    visible_loss_weight=vis_weight,
                    unmasked_row_prob=unmasked_row_prob,
                    apply_mask=True,
                )
                loss = stats["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), grad_clip)
                opt.step()
                final_train_loss = float(loss.item())
            sched.step()

        self.net.eval()
        with torch.no_grad():
            final_eval = self.net.compute_mae_loss(x_t, m_t, apply_mask=False)
            final_full_mse = float(final_eval["full_mse"].item())
            h_train = final_eval["h"].cpu().numpy()

        ref_v = dataset.get("ref_values")
        ref_m = dataset.get("ref_mask")
        self.shrink, pinned_corr = self._fit_pca_and_sign_pinning(h_train, ref_v, ref_m)
        self.train_ref_corr = float(pinned_corr)

        return {
            "init_masked_loss": init_masked_loss,
            "final_train_loss": final_train_loss,
            "init_full_mse": init_full_mse,
            "final_full_mse": final_full_mse,
            "mse_reduction_frac": float((init_full_mse - final_full_mse) / max(init_full_mse, 1e-12)),
            "pc1_explained_var_ratio": float(self.shrink.explained_var_ratio[0]),
            "sign_multiplier_1": float(self.shrink.sign_vector[0]),
            "train_ref_corr": float(pinned_corr),
            "n_samples": float(n_samples),
        }

    def transform_health_scores(self, x: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Encode (N, F) inputs through MAE + PCA shrinkage + sign-pinning to (N, 4)."""
        if self.scaler is None or self.shrink is None:
            raise RuntimeError("X3 model must be fitted or loaded before transform_health_scores().")
        x_sc, m_sc = self.scaler.transform(
            np.asarray(x, dtype=np.float32),
            np.asarray(m, dtype=np.float32),
        )
        dev = next(self.net.parameters()).device
        x_t = torch.tensor(x_sc, dtype=torch.float32, device=dev)
        m_t = torch.tensor(m_sc, dtype=torch.float32, device=dev)
        self.net.eval()
        with torch.no_grad():
            h, _, _, _ = self.net.encode(x_t, m_t, art_mask=None)
            h_np = h.cpu().numpy()
        z = self.shrink.project(h_np)
        return np.where(np.isfinite(z), z, 0.0)

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        if self.scaler is None or self.shrink is None:
            raise RuntimeError("X3 model must be fitted or loaded before predict().")

        rt = _to_utc_ts(run_time)
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)

        pack = inputs_to_x3_tensors(score_inputs, raw_inputs, rt, self.config, strict_required=True)
        scores = self.transform_health_scores(pack["x"][None, :], pack["m"][None, :])[0]
        scores = np.where(np.isfinite(scores), scores, 0.0)

        is_live = str(fold_id).lower() == "live"
        tt_raw = trained_through if trained_through is not None else self.trained_through
        tt = _to_utc_ts(tt_raw) if tt_raw is not None else rt
        asset_id = str(self.config.get("asset_id", "MACRO"))
        miss_flag = np.int8(1 if bool(pack["all_missing"]) else 0)

        rows = []
        for idx, out_name in enumerate(self.output_names):
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": str(out_name),
                    "asset_id": asset_id,
                    "value": np.float64(scores[idx]),
                    "missing_flag": miss_flag,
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

    def save(self, path: Path | str) -> Path:
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.scaler is None or self.shrink is None:
            raise RuntimeError("Cannot save an unfitted X3 model.")
        torch.save(self.net.state_dict(), out_dir / "weights.pt")
        meta = {
            "model_id": self.model_id,
            "config": self.config,
            "scaler": self.scaler.to_dict(),
            "shrink": self.shrink.to_dict(),
            "reference_field": self.reference_field,
            "train_ref_corr": self.train_ref_corr,
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "weights_file": "weights.pt",
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu") -> "X3GlobalHealthModel":
        in_dir = Path(path)
        meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        dev = torch.device(enforce_cpu_when_locked(device))
        obj = cls(config=meta["config"])
        obj.scaler = X3ScalerState.from_dict(meta["scaler"])
        obj.shrink = X3ShrinkState.from_dict(meta["shrink"])
        obj.reference_field = str(meta.get("reference_field", X3_DEFAULT_REFERENCE_FIELD))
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
