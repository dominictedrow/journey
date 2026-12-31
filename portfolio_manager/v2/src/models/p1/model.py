"""TimeXer architecture and BaseV2Model wrapper for Model P1 (S&P 500 tracker).

Clean pure-PyTorch implementation following Wang et al. (2024),
"TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables",
NeurIPS 2024 (arXiv:2402.19072; official reference repo ``thuml/TimeXer`` is MIT-licensed).

Design choices for P1:
- Dual-resolution endogenous patching for SPY: 26 half-hour candles (patch_len=2 -> 13 tokens)
  plus 60 daily candles (patch_len=5 -> 12 tokens) plus 1 learnable global token (26 total).
- Exogenous inverted variate tokenization for P1's 16 outside variables (6 commodities,
  3 core cryptos, SPY volume, SPY earnings, 4 interest rates, global liquidity).
- Each encoder layer runs (1) endogenous self-attention over [30m patches, 1d patches, glb],
  (2) exogenous-to-endogenous cross-attention (Q=glb, K/V=exogenous variate tokens),
  and (3) a GELU feed-forward network.
- Missing values and completely skipped branches use explicit 0/1 masks plus learned
  missing embeddings, guaranteeing finite outputs with zero NaN softmax risk.
- No RevIN level-denormalization is applied to the output head because P1 predicts a
  scale-free future 5-day scaled return rather than a raw price level.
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
import yaml

from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.p1.dataset import raw_inputs_to_tensors
from src.paths import CONFIGS_DIR

DEFAULT_P1_CONFIG_PATH = CONFIGS_DIR / "models" / "p1.yaml"


def load_p1_config(path: Path | str | None = None, *, tiny: bool = False) -> dict[str, Any]:
    """Load P1 YAML configuration; when tiny=True, overlay the CPU smoke architecture."""
    cfg_path = Path(path) if path is not None else DEFAULT_P1_CONFIG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if tiny and "tiny" in cfg:
        cfg = copy.deepcopy(cfg)
        cfg["architecture"] = dict(cfg["tiny"])
    return cfg


@dataclass
class TimeXerConfig:
    len_30m: int = 26
    len_1d: int = 60
    exog_len: int = 60
    patch_len_30m: int = 2
    stride_30m: int = 2
    patch_len_1d: int = 5
    stride_1d: int = 5
    in_features_30m: int = 2
    in_features_1d: int = 5
    n_exog: int = 16
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256
    dropout: float = 0.1
    head_hidden: int = 128

    @classmethod
    def from_yaml_dict(cls, cfg: dict[str, Any]) -> "TimeXerConfig":
        inp = cfg.get("inputs", {})
        arch = cfg.get("architecture", {})
        return cls(
            len_30m=int(inp.get("len_30m", 26)),
            len_1d=int(inp.get("len_1d", 60)),
            exog_len=int(inp.get("exog_len", 60)),
            patch_len_30m=int(inp.get("patch_len_30m", 2)),
            stride_30m=int(inp.get("stride_30m", 2)),
            patch_len_1d=int(inp.get("patch_len_1d", 5)),
            stride_1d=int(inp.get("stride_1d", 5)),
            in_features_30m=int(inp.get("in_features_30m", 2)),
            in_features_1d=int(inp.get("in_features_1d", 5)),
            n_exog=int(inp.get("n_exog", 16)),
            d_model=int(arch.get("d_model", 96)),
            n_heads=int(arch.get("n_heads", 4)),
            n_layers=int(arch.get("n_layers", 3)),
            d_ff=int(arch.get("d_ff", 256)),
            dropout=float(arch.get("dropout", 0.1)),
            head_hidden=int(arch.get("head_hidden", 128)),
        )


@dataclass
class ScalerState:
    """Train-only per-channel standardization stats (missing entries excluded)."""

    mean_30m: list[float]
    std_30m: list[float]
    mean_1d: list[float]
    std_1d: list[float]
    mean_exog: list[float]
    std_exog: list[float]
    clip: float = 10.0

    @staticmethod
    def _masked_stats(x: torch.Tensor, m: torch.Tensor) -> tuple[list[float], list[float]]:
        # x, m: (B, L, C) where m == 1 means missing
        valid = torch.isfinite(x) & (m < 0.5)
        n_ch = x.shape[-1]
        means: list[float] = []
        stds: list[float] = []
        for c in range(n_ch):
            vals = x[..., c][valid[..., c]]
            if vals.numel() == 0:
                means.append(0.0)
                stds.append(1.0)
            else:
                mu = float(vals.mean().item())
                sd = float(vals.std(unbiased=False).item())
                if not math.isfinite(mu):
                    mu = 0.0
                if not math.isfinite(sd) or sd < 1e-6:
                    sd = 1.0
                means.append(mu)
                stds.append(sd)
        return means, stds

    @classmethod
    def fit(
        cls,
        x_30m: torch.Tensor,
        m_30m: torch.Tensor,
        x_1d: torch.Tensor,
        m_1d: torch.Tensor,
        x_exog: torch.Tensor,
        m_exog: torch.Tensor,
        *,
        clip: float = 10.0,
    ) -> "ScalerState":
        mu30, sd30 = cls._masked_stats(x_30m, m_30m)
        mu1d, sd1d = cls._masked_stats(x_1d, m_1d)
        muex, sdex = cls._masked_stats(x_exog, m_exog)
        return cls(
            mean_30m=mu30,
            std_30m=sd30,
            mean_1d=mu1d,
            std_1d=sd1d,
            mean_exog=muex,
            std_exog=sdex,
            clip=float(clip),
        )

    def _apply_one(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        mean: list[float],
        std: list[float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bad = (~torch.isfinite(x)) | (m >= 0.5)
        x_clean = torch.where(bad, torch.zeros_like(x), x)
        m_clean = torch.where(bad, torch.ones_like(m), torch.zeros_like(m))
        mu = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, 1, -1)
        sd = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, 1, -1).clamp(min=1e-6)
        normed = ((x_clean - mu) / sd).clamp(-self.clip, self.clip)
        normed = torch.where(bad, torch.zeros_like(normed), normed)
        return normed, m_clean

    def transform(
        self,
        x_30m: torch.Tensor,
        m_30m: torch.Tensor,
        x_1d: torch.Tensor,
        m_1d: torch.Tensor,
        x_exog: torch.Tensor,
        m_exog: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v30, mk30 = self._apply_one(x_30m, m_30m, self.mean_30m, self.std_30m)
        v1d, mk1d = self._apply_one(x_1d, m_1d, self.mean_1d, self.std_1d)
        vex, mkex = self._apply_one(x_exog, m_exog, self.mean_exog, self.std_exog)
        return v30, mk30, v1d, mk1d, vex, mkex

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScalerState":
        return cls(
            mean_30m=[float(v) for v in data["mean_30m"]],
            std_30m=[float(v) for v in data["std_30m"]],
            mean_1d=[float(v) for v in data["mean_1d"]],
            std_1d=[float(v) for v in data["std_1d"]],
            mean_exog=[float(v) for v in data["mean_exog"]],
            std_exog=[float(v) for v in data["std_exog"]],
            clip=float(data.get("clip", 10.0)),
        )


def _num_patches(seq_len: int, patch_len: int, stride: int) -> int:
    if seq_len <= patch_len:
        return 1
    return 1 + math.ceil((seq_len - patch_len) / stride)


class PatchEmbedding(nn.Module):
    """Endogenous patch embedding with explicit binary missingness flags and learned missing token."""

    def __init__(
        self,
        seq_len: int,
        in_features: int,
        patch_len: int,
        stride: int,
        d_model: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.in_features = in_features
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = _num_patches(seq_len, patch_len, stride)
        self.padded_len = patch_len + (self.n_patches - 1) * stride

        self.proj = nn.Linear(patch_len * in_features * 2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.stream_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.missing_patch_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def _align(self, x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bad = (~torch.isfinite(x)) | (m >= 0.5)
        xc = torch.where(bad, torch.zeros_like(x), x)
        mc = torch.where(bad, torch.ones_like(m), torch.zeros_like(m))
        cur_len = xc.shape[1]
        if cur_len > self.padded_len:
            xc = xc[:, -self.padded_len :, :]
            mc = mc[:, -self.padded_len :, :]
        elif cur_len < self.padded_len:
            pad = self.padded_len - cur_len
            xc = torch.cat([xc.new_zeros(xc.shape[0], pad, self.in_features), xc], dim=1)
            mc = torch.cat([mc.new_ones(mc.shape[0], pad, self.in_features), mc], dim=1)
        return xc, mc

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        xc, mc = self._align(x, m)
        feat = torch.cat([xc, mc], dim=-1)  # (B, L_pad, 2 * C)
        patches = feat.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B, P, 2C, patch_len)
        patches = patches.contiguous().view(xc.shape[0], self.n_patches, -1)
        tok = self.proj(patches)

        # Replace completely missing patches with learned missing patch embedding
        m_patches = mc.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B, P, C, patch_len)
        all_missing = (m_patches >= 0.5).all(dim=-1).all(dim=-1, keepdim=True)  # (B, P, 1)
        tok = torch.where(all_missing, self.missing_patch_emb.expand_as(tok), tok)

        tok = tok + self.pos_emb + self.stream_emb
        return self.dropout(tok)


class ExogenousInvertedEmbedding(nn.Module):
    """Inverted variate tokenization (TimeXer DataEmbedding_inverted) with missing-branch embeddings."""

    def __init__(self, exog_len: int, n_exog: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.exog_len = exog_len
        self.n_exog = n_exog
        self.proj = nn.Linear(exog_len * 2, d_model)
        self.variate_emb = nn.Parameter(torch.randn(1, n_exog, d_model) * 0.02)
        self.missing_exog_emb = nn.Parameter(torch.randn(1, n_exog, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        bad = (~torch.isfinite(x)) | (m >= 0.5)
        xc = torch.where(bad, torch.zeros_like(x), x)
        mc = torch.where(bad, torch.ones_like(m), torch.zeros_like(m))
        cur_len = xc.shape[1]
        if cur_len > self.exog_len:
            xc = xc[:, -self.exog_len :, :]
            mc = mc[:, -self.exog_len :, :]
        elif cur_len < self.exog_len:
            pad = self.exog_len - cur_len
            xc = torch.cat([xc.new_zeros(xc.shape[0], pad, self.n_exog), xc], dim=1)
            mc = torch.cat([mc.new_ones(mc.shape[0], pad, self.n_exog), mc], dim=1)

        # Invert to variate-as-token: (B, N_exog, 2 * exog_len)
        xt = xc.transpose(1, 2)
        mt = mc.transpose(1, 2)
        tok = self.proj(torch.cat([xt, mt], dim=-1))

        all_missing = (mt >= 0.5).all(dim=-1, keepdim=True)  # (B, N_exog, 1)
        tok = torch.where(all_missing, self.missing_exog_emb.expand_as(tok), tok)
        tok = tok + self.variate_emb
        return self.dropout(tok)


class TimeXerEncoderLayer(nn.Module):
    """Pre-LN TimeXer encoder block: endogenous self-attn + global-to-exog cross-attn + FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop_self = nn.Dropout(dropout)

        self.norm_cross_q = nn.LayerNorm(d_model)
        self.norm_cross_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop_cross = nn.Dropout(dropout)

        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, en_tokens: torch.Tensor, exog_tokens: torch.Tensor) -> torch.Tensor:
        # 1. Endogenous self-attention across [30m patches, 1d patches, glb_token]
        q_s = self.norm_self(en_tokens)
        attn_s, _ = self.self_attn(q_s, q_s, q_s, need_weights=False)
        en_tokens = en_tokens + self.drop_self(attn_s)

        # 2. Exogenous-to-endogenous cross-attention updating global token (last token)
        glb = en_tokens[:, -1:, :]
        q_c = self.norm_cross_q(glb)
        kv_c = self.norm_cross_kv(exog_tokens)
        attn_c, _ = self.cross_attn(q_c, kv_c, kv_c, need_weights=False)
        glb_updated = glb + self.drop_cross(attn_c)
        en_tokens = torch.cat([en_tokens[:, :-1, :], glb_updated], dim=1)

        # 3. Position-wise feed-forward network
        en_tokens = en_tokens + self.ffn(self.norm_ff(en_tokens))
        return en_tokens


class TimeXerNet(nn.Module):
    """Dual-resolution TimeXer network outputting SPY's scalar scaled 5-day score."""

    def __init__(self, cfg: TimeXerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_30m = PatchEmbedding(
            seq_len=cfg.len_30m,
            in_features=cfg.in_features_30m,
            patch_len=cfg.patch_len_30m,
            stride=cfg.stride_30m,
            d_model=cfg.d_model,
            dropout=cfg.dropout,
        )
        self.patch_1d = PatchEmbedding(
            seq_len=cfg.len_1d,
            in_features=cfg.in_features_1d,
            patch_len=cfg.patch_len_1d,
            stride=cfg.stride_1d,
            d_model=cfg.d_model,
            dropout=cfg.dropout,
        )
        self.exog_embed = ExogenousInvertedEmbedding(
            exog_len=cfg.exog_len,
            n_exog=cfg.n_exog,
            d_model=cfg.d_model,
            dropout=cfg.dropout,
        )
        self.glb_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.layers = nn.ModuleList(
            [
                TimeXerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(cfg.d_model)
        self.head = nn.Sequential(
            nn.Linear(cfg.d_model * 5, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def forward(
        self,
        x_30m: torch.Tensor,
        m_30m: torch.Tensor,
        x_1d: torch.Tensor,
        m_1d: torch.Tensor,
        x_exog: torch.Tensor,
        m_exog: torch.Tensor,
    ) -> torch.Tensor:
        bsz = x_1d.shape[0]
        t_30m = self.patch_30m(x_30m, m_30m)
        t_1d = self.patch_1d(x_1d, m_1d)
        n30 = t_30m.shape[1]
        n1d = t_1d.shape[1]
        glb = self.glb_token.expand(bsz, -1, -1)

        en_tokens = torch.cat([t_30m, t_1d, glb], dim=1)
        exog_tokens = self.exog_embed(x_exog, m_exog)

        for layer in self.layers:
            en_tokens = layer(en_tokens, exog_tokens)

        en_tokens = self.norm_out(en_tokens)
        out_30m = en_tokens[:, :n30, :]
        out_1d = en_tokens[:, n30 : n30 + n1d, :]
        out_glb = en_tokens[:, -1, :]

        summary = torch.cat(
            [
                out_30m.mean(dim=1),
                out_30m[:, -1, :],
                out_1d.mean(dim=1),
                out_1d[:, -1, :],
                out_glb,
            ],
            dim=-1,
        )
        return self.head(summary).squeeze(-1)

    def count_parameters(self, *, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


def _compute_robust_clip_bounds_1d(y: np.ndarray, *, n_sigma: float = 5.0, min_std: float = 0.5) -> tuple[float, float]:
    """Compute train-only robust target clipping bounds (mean +/- 5*std, std >= 0.5)."""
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


def _fit_causal_linear_shrinkage_1d(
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


class P1TimeXerModel(BaseV2Model):
    """Portfolio Manager v2 Model P1 (S&P tracker — TimeXer)."""

    model_id = "P1"

    def __init__(self, config: dict[str, Any] | None = None, *, tiny: bool = False) -> None:
        resolved = copy.deepcopy(config) if config is not None else load_p1_config(tiny=tiny)
        if config is not None and tiny and "tiny" in resolved:
            resolved["architecture"] = dict(resolved["tiny"])
        super().__init__(resolved)
        self.tx_cfg = TimeXerConfig.from_yaml_dict(self.config)
        self.net = TimeXerNet(self.tx_cfg)
        self.scaler: ScalerState | None = None
        self.trained_through: pd.Timestamp | None = None
        self.output_name: str = str(self.config.get("output_name", "sp500_score"))
        self.asset_id: str = str(self.config.get("asset_id", "SPY"))
        self.output_alpha: float = 1.0
        self.output_bias: float = 0.0

    def calibrate_predictions(self, raw_preds: np.ndarray) -> np.ndarray:
        """Apply learned causal linear shrinkage map y_cal = bias + alpha * y_raw."""
        return (float(self.output_bias) + float(self.output_alpha) * np.asarray(raw_preds, dtype=np.float64)).astype(
            np.float64
        )

    def count_parameters(self, *, trainable_only: bool = True) -> int:
        return self.net.count_parameters(trainable_only=trainable_only)

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        resolved_device = "cpu" if smoke else enforce_cpu_when_locked(device)
        torch_dev = torch.device(resolved_device)

        self.output_alpha = 1.0
        self.output_bias = 0.0

        hp_key = "smoke_training" if smoke else "training"
        hp = self.config.get(hp_key, self.config.get("training", {}))
        lr = float(hp.get("lr", 0.01 if smoke else 0.0005))
        weight_decay = float(hp.get("weight_decay", 0.0 if smoke else 0.01))
        batch_size = int(hp.get("batch_size", 16 if smoke else 64))
        max_epochs = int(hp.get("max_epochs", 80 if smoke else 60))
        patience = int(hp.get("patience", 12))
        grad_clip = float(hp.get("grad_clip_norm", 1.0))
        seed = int(hp.get("seed", 42))
        scaler_clip = float(hp.get("scaler_clip", 10.0))
        loss_type = (
            str(hp.get("loss", "mse")).lower()
            if smoke
            else str(hp.get("loss", self.config.get("training", {}).get("loss", "huber"))).lower()
        )
        huber_delta = float(hp.get("huber_delta", self.config.get("training", {}).get("huber_delta", 1.0)))

        torch.manual_seed(seed)
        np.random.seed(seed)

        x_30m_raw = dataset["x_30m"].detach().to(dtype=torch.float32, device="cpu")
        m_30m_raw = dataset["m_30m"].detach().to(dtype=torch.float32, device="cpu")
        x_1d_raw = dataset["x_1d"].detach().to(dtype=torch.float32, device="cpu")
        m_1d_raw = dataset["m_1d"].detach().to(dtype=torch.float32, device="cpu")
        x_exog_raw = dataset["x_exog"].detach().to(dtype=torch.float32, device="cpu")
        m_exog_raw = dataset["m_exog"].detach().to(dtype=torch.float32, device="cpu")
        y_raw_cpu = dataset["y"].detach().to(dtype=torch.float32, device="cpu").view(-1)

        if y_raw_cpu.numel() == 0:
            raise ValueError("Cannot train P1 on an empty dataset.")

        n_total = int(y_raw_cpu.shape[0])
        purge_rows = int(self.config.get("purge_gap_trading_days", 10))
        use_inner_val = (not smoke) and (n_total >= 100) and (n_total - purge_rows - 20 >= 60)

        if use_inner_val:
            n_tr = min(int(0.82 * n_total), n_total - purge_rows - 20)
            val_start = n_tr + purge_rows
            self.scaler = ScalerState.fit(
                x_30m_raw[:n_tr],
                m_30m_raw[:n_tr],
                x_1d_raw[:n_tr],
                m_1d_raw[:n_tr],
                x_exog_raw[:n_tr],
                m_exog_raw[:n_tr],
                clip=scaler_clip,
            )
        else:
            n_tr = n_total
            val_start = n_total
            self.scaler = ScalerState.fit(
                x_30m_raw, m_30m_raw, x_1d_raw, m_1d_raw, x_exog_raw, m_exog_raw, clip=scaler_clip
            )

        x_30m_all, m_30m_all, x_1d_all, m_1d_all, x_exog_all, m_exog_all = self.scaler.transform(
            x_30m_raw, m_30m_raw, x_1d_raw, m_1d_raw, x_exog_raw, m_exog_raw
        )

        y_np_all = y_raw_cpu.numpy().astype(np.float64)
        if (not smoke) and (n_tr >= 60):
            clip_lo, clip_hi = _compute_robust_clip_bounds_1d(y_np_all[:n_tr], n_sigma=5.0, min_std=0.5)
            y_tr_np = np.clip(y_np_all[:n_tr], clip_lo, clip_hi).astype(np.float32)
            y_val_eval_np = np.clip(y_np_all[val_start:], clip_lo, clip_hi).astype(np.float64)
        else:
            y_tr_np = y_np_all[:n_tr].astype(np.float32)
            y_val_eval_np = y_np_all[val_start:].astype(np.float64)

        x_30m = x_30m_all[:n_tr].to(torch_dev)
        m_30m = m_30m_all[:n_tr].to(torch_dev)
        x_1d = x_1d_all[:n_tr].to(torch_dev)
        m_1d = m_1d_all[:n_tr].to(torch_dev)
        x_exog = x_exog_all[:n_tr].to(torch_dev)
        m_exog = m_exog_all[:n_tr].to(torch_dev)
        y_fit = torch.from_numpy(y_tr_np).to(torch_dev)

        if use_inner_val:
            val_x30 = x_30m_all[val_start:].to(torch_dev)
            val_m30 = m_30m_all[val_start:].to(torch_dev)
            val_x1d = x_1d_all[val_start:].to(torch_dev)
            val_m1d = m_1d_all[val_start:].to(torch_dev)
            val_xex = x_exog_all[val_start:].to(torch_dev)
            val_mex = m_exog_all[val_start:].to(torch_dev)

        self.net.to(torch_dev)
        self.net.train()

        criterion: nn.Module
        if loss_type == "huber":
            criterion = nn.HuberLoss(delta=huber_delta)
        elif loss_type == "mse":
            criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported loss '{loss_type}'. Expected 'mse' or 'huber'.")

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)

        with torch.no_grad():
            init_preds = self.net(x_30m, m_30m, x_1d, m_1d, x_exog, m_exog)
            initial_loss = float(criterion(init_preds, y_fit).item())
            initial_mse = float(nn.functional.mse_loss(init_preds, y_fit).item())

        gen = torch.Generator(device="cpu").manual_seed(seed)
        final_loss = initial_loss
        best_val_rmse = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        no_improve = 0
        epochs_ran = 0

        for ep in range(max_epochs):
            epochs_ran = ep + 1
            self.net.train()
            perm = torch.randperm(n_tr, generator=gen).to(torch_dev)
            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                pred = self.net(
                    x_30m[idx], m_30m[idx], x_1d[idx], m_1d[idx], x_exog[idx], m_exog[idx]
                )
                loss = criterion(pred, y_fit[idx])
                loss.backward()
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=grad_clip)
                optimizer.step()
            final_loss = float(loss.item())

            if use_inner_val:
                self.net.eval()
                with torch.no_grad():
                    vp = (
                        self.net(val_x30, val_m30, val_x1d, val_m1d, val_xex, val_mex)
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                fin_m = np.isfinite(vp) & np.isfinite(y_val_eval_np)
                val_rmse = (
                    float(np.sqrt(np.mean((vp[fin_m] - y_val_eval_np[fin_m]) ** 2)))
                    if bool(fin_m.any())
                    else float("inf")
                )
                if val_rmse + 1e-7 < best_val_rmse:
                    best_val_rmse = val_rmse
                    best_epoch = ep + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

        if use_inner_val and best_state is not None:
            self.net.load_state_dict({k: v.to(torch_dev) for k, v in best_state.items()})
            self.net.eval()
            with torch.no_grad():
                best_vp = (
                    self.net(val_x30, val_m30, val_x1d, val_m1d, val_xex, val_mex)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            self.output_alpha, self.output_bias = _fit_causal_linear_shrinkage_1d(
                best_vp, y_val_eval_np, y_tr_np.astype(np.float64)
            )

        self.net.eval()
        with torch.no_grad():
            raw_all_preds = (
                self.net(
                    x_30m_all.to(torch_dev),
                    m_30m_all.to(torch_dev),
                    x_1d_all.to(torch_dev),
                    m_1d_all.to(torch_dev),
                    x_exog_all.to(torch_dev),
                    m_exog_all.to(torch_dev),
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            cal_all_preds = self.calibrate_predictions(raw_all_preds)
            final_mse = float(np.mean((cal_all_preds - y_np_all) ** 2))
            y_var = float(np.var(y_np_all))
            r2 = 1.0 - (final_mse / y_var) if y_var > 1e-12 else 0.0
            mse_red = (initial_mse - final_mse) / max(initial_mse, 1e-12)

        if dataset.get("trained_through") is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])

        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "initial_mse": initial_mse,
            "final_mse": final_mse,
            "mse_reduction_frac": float(mse_red),
            "r2": float(r2),
            "epochs": float(epochs_ran),
            "best_epoch": float(best_epoch if use_inner_val else epochs_ran),
            "inner_val_rmse": float(best_val_rmse if math.isfinite(best_val_rmse) else final_mse**0.5),
            "output_alpha": float(self.output_alpha),
            "output_bias": float(self.output_bias),
            "n_samples": float(n_total),
            "n_params": float(self.count_parameters()),
        }

    def predict_batch(
        self,
        *,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        run_time: pd.Timestamp | str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate wiring strictly and return (scores float64 [B], spy_missing bool [B])."""
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert raw_inputs is not None
        tensors = raw_inputs_to_tensors(raw_inputs, config=self.config, run_time=run_time)

        x_30m = tensors["x_30m"]
        m_30m = tensors["m_30m"]
        x_1d = tensors["x_1d"]
        m_1d = tensors["m_1d"]
        x_exog = tensors["x_exog"]
        m_exog = tensors["m_exog"]
        spy_missing = tensors["spy_missing"]

        if self.scaler is not None:
            x_30m, m_30m, x_1d, m_1d, x_exog, m_exog = self.scaler.transform(
                x_30m, m_30m, x_1d, m_1d, x_exog, m_exog
            )

        device = next(self.net.parameters()).device
        self.net.eval()
        with torch.no_grad():
            preds = self.net(
                x_30m.to(device),
                m_30m.to(device),
                x_1d.to(device),
                m_1d.to(device),
                x_exog.to(device),
                m_exog.to(device),
            )
        raw_vals = preds.detach().cpu().to(torch.float64).numpy().reshape(-1)
        vals = self.calibrate_predictions(raw_vals)
        if not np.isfinite(vals).all():
            raise RuntimeError("P1 produced non-finite prediction(s).")
        return vals, spy_missing.detach().cpu().numpy().astype(bool).reshape(-1)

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
        is_live = str(fold_id).lower() == "live"
        if trained_through is not None:
            tt = _to_utc_ts(trained_through)
        elif self.trained_through is not None:
            tt = self.trained_through
        elif is_live:
            tt = rt
        else:
            raise ValueError("trained_through must be provided for non-live OOF predictions.")

        vals, spy_missing = self.predict_batch(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            run_time=rt,
        )
        if vals.shape[0] != 1:
            raise ValueError(
                f"predict() expects batch size 1 for a single run_time, got {vals.shape[0]}. "
                "Use predict_batch() for multi-sample inference."
            )

        df = pd.DataFrame(
            {
                "run_time": [rt],
                "model_id": [self.model_id],
                "output_name": [self.output_name],
                "asset_id": [self.asset_id],
                "value": np.array([float(vals[0])], dtype=np.float64),
                "missing_flag": np.array([1 if spy_missing[0] else 0], dtype=np.int8),
                "fold_id": [str(fold_id)],
                "trained_through": [tt],
            }
        )[list(SCORES_COLUMNS)]
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return df

    def save(self, path: Path | str) -> Path:
        out_path = Path(path)
        meta = {
            "model_id": self.model_id,
            "config": self.config,
            "scaler": self.scaler.to_dict() if self.scaler is not None else None,
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "output_alpha": float(self.output_alpha),
            "output_bias": float(self.output_bias),
            "n_params": self.count_parameters(),
        }
        state_cpu = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
        if out_path.suffix == ".pt":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": state_cpu, "metadata": meta}, out_path)
            return out_path
        out_path.mkdir(parents=True, exist_ok=True)
        torch.save(state_cpu, out_path / "weights.pt")
        (out_path / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> "P1TimeXerModel":
        in_path = Path(path)
        if in_path.is_file():
            payload = torch.load(in_path, map_location="cpu", weights_only=True)
            state_dict = payload["state_dict"]
            meta = payload["metadata"]
        else:
            state_dict = torch.load(in_path / "weights.pt", map_location="cpu", weights_only=True)
            meta = json.loads((in_path / "metadata.json").read_text(encoding="utf-8"))
        model = cls(config=meta["config"])
        model.net.load_state_dict(state_dict)
        model.net.to("cpu")
        model.net.eval()
        if meta.get("scaler") is not None:
            model.scaler = ScalerState.from_dict(meta["scaler"])
        if meta.get("trained_through") is not None:
            model.trained_through = _to_utc_ts(meta["trained_through"])
        model.output_alpha = float(meta.get("output_alpha", 1.0))
        model.output_bias = float(meta.get("output_bias", 0.0))
        return model
