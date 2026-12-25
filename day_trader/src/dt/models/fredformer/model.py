"""#6 FredFormer: Spectral energy whitening + Nystrom cross-channel frequency attention."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dt.common.config import FredFormerCfg
from dt.common.schemas import SpecialistOutput


@dataclass(frozen=True)
class FredFormerForward:
    """Outputs of a FredFormer forward pass."""

    forecast: torch.Tensor  # (B, H) multi-step forecast
    latent: torch.Tensor  # (B, latent_dim) spectral state embedding
    whitened_spectrum: torch.Tensor  # (B, F_bins, V, 2) real/imag whitened rFFT spectrum


class SpectralWhitening(nn.Module):
    """Channel-wise per-frequency RMS whitening eliminating 1/f low-frequency bias."""

    def __init__(self, num_freq_bins: int, in_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_freq_bins = num_freq_bins
        self.in_channels = in_channels
        self.eps = eps
        self.band_gain = nn.Parameter(torch.ones(1, num_freq_bins, 1, 1))
        self.channel_gain = nn.Parameter(torch.ones(1, 1, in_channels, 1))

    def forward(self, spectrum_ri: torch.Tensor) -> torch.Tensor:
        """Normalize energy across frequency bins while keeping cross-channel phase/amplitude.

        Args:
            spectrum_ri: Real/imag rFFT tensor of shape ``(B, F_bins, V, 2)``.

        Returns:
            Whitened tensor of shape ``(B, F_bins, V, 2)``.
        """
        # Energy per frequency bin across channels: (B, F_bins, 1, 1)
        power_per_bin = (spectrum_ri.square().sum(dim=-1, keepdim=True)).mean(
            dim=2, keepdim=True
        )
        rms_per_bin = torch.sqrt(power_per_bin + self.eps)
        whitened = spectrum_ri / rms_per_bin
        return whitened * self.band_gain * self.channel_gain


class NystromFrequencyAttention(nn.Module):
    """Linear-complexity Nystrom attention (Xiong et al., 2021) over frequency tokens."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        num_landmarks: int = 16,
        dropout: float = 0.1,
        pinv_iters: int = 6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.num_landmarks = num_landmarks
        self.pinv_iters = pinv_iters
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.res_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            groups=d_model,
        )

    @staticmethod
    def _segment_pool(x: torch.Tensor, num_landmarks: int) -> torch.Tensor:
        """Pool ``(B, H, N, D)`` into ``(B, H, M, D)`` landmarks via adaptive average pooling."""
        bsz, heads, seq_len, dim = x.shape
        m = min(num_landmarks, seq_len)
        flat = x.reshape(bsz * heads, seq_len, dim).transpose(1, 2)  # (B*H, D, N)
        pooled = F.adaptive_avg_pool1d(flat, m).transpose(1, 2)  # (B*H, M, D)
        return pooled.reshape(bsz, heads, m, dim)

    def _iterative_pinv(self, mat: torch.Tensor) -> torch.Tensor:
        """Approximate Moore-Penrose pseudoinverse via stabilized Newton-Schulz iterations."""
        identity = torch.eye(mat.shape[-1], device=mat.device, dtype=mat.dtype)
        # Normalize by spectral-norm upper bound ||A||_1 * ||A||_inf
        norm_1 = mat.abs().sum(dim=-2).max(dim=-1, keepdim=True).values.unsqueeze(-1)
        norm_inf = mat.abs().sum(dim=-1).max(dim=-1, keepdim=True).values.unsqueeze(-1)
        denom = (norm_1 * norm_inf).clamp_min(1e-6)
        v = mat.transpose(-1, -2) / denom
        for _ in range(self.pinv_iters):
            av = torch.matmul(mat, v)
            v = 0.25 * torch.matmul(
                v,
                13.0 * identity
                - torch.matmul(
                    av,
                    15.0 * identity
                    - torch.matmul(av, 7.0 * identity - av),
                ),
            )
        return v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Nystrom self-attention to ``x`` of shape ``(B, N, d_model)``."""
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, N, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q_land = self._segment_pool(q, self.num_landmarks)  # (B, H, M, D)
        k_land = self._segment_pool(k, self.num_landmarks)

        kernel_1 = F.softmax(torch.matmul(q, k_land.transpose(-1, -2)) * self.scale, dim=-1)
        kernel_2 = F.softmax(torch.matmul(q_land, k_land.transpose(-1, -2)) * self.scale, dim=-1)
        kernel_3 = F.softmax(torch.matmul(q_land, k.transpose(-1, -2)) * self.scale, dim=-1)

        kernel_2_inv = self._iterative_pinv(kernel_2)
        kv = torch.matmul(self.attn_drop(kernel_3), v)  # (B, H, M, D)
        out = torch.matmul(self.attn_drop(kernel_1), torch.matmul(kernel_2_inv, kv))  # (B, H, N, D)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.d_model)

        # Depthwise residual skip on value stream (standard Nystromformer stabilization)
        v_flat = v.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        v_conv = self.res_conv(v_flat.transpose(1, 2)).transpose(1, 2)
        return self.out_proj(out + v_conv)


class _FredFormerBlock(nn.Module):
    """Pre-LN Nystrom frequency attention block + feed-forward network."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        num_landmarks: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = NystromFrequencyAttention(
            d_model=d_model,
            n_heads=n_heads,
            num_landmarks=num_landmarks,
            dropout=dropout,
        )
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.ffn(self.norm2(x))
        return x


class FredFormer(nn.Module):
    """#6 FredFormer specialist for stationary multivariate 1m intraday bar forecasting."""

    def __init__(self, cfg: FredFormerCfg | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FredFormerCfg(
            seq_len=128,
            in_channels=36,
            horizon=15,
            d_model=64,
            n_heads=4,
            n_layers=2,
            nystrom_landmarks=16,
            latent_dim=64,
            dropout=0.1,
        )
        self.num_freq_bins = self.cfg.seq_len // 2 + 1
        self.whitening = SpectralWhitening(
            num_freq_bins=self.num_freq_bins,
            in_channels=self.cfg.in_channels,
        )
        # Project per-frequency cross-channel (real, imag) vector into d_model token
        self.freq_embed = nn.Linear(self.cfg.in_channels * 2, self.cfg.d_model)
        self.freq_pos = nn.Parameter(
            torch.randn(1, self.num_freq_bins, self.cfg.d_model) * 0.02
        )

        self.blocks = nn.ModuleList(
            [
                _FredFormerBlock(
                    d_model=self.cfg.d_model,
                    n_heads=self.cfg.n_heads,
                    num_landmarks=self.cfg.nystrom_landmarks,
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.cfg.d_model)

        # Learned attention pooling across frequency bins -> spectral latent
        self.pool_weights = nn.Linear(self.cfg.d_model, 1)
        self.latent_head = nn.Sequential(
            nn.Linear(self.cfg.d_model * 2, self.cfg.latent_dim),
            nn.GELU(),
            nn.LayerNorm(self.cfg.latent_dim),
        )
        self.forecast_head = nn.Sequential(
            nn.Linear(self.cfg.latent_dim, self.cfg.d_model),
            nn.GELU(),
            nn.Linear(self.cfg.d_model, self.cfg.horizon),
        )

    def forward(self, x: torch.Tensor) -> FredFormerForward:
        """Run spectral whitening + Nystrom attention on ``x`` of shape ``(B, L, V)``."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, L, V), got shape {tuple(x.shape)}")
        _, seq_len, channels = x.shape
        if seq_len != self.cfg.seq_len or channels != self.cfg.in_channels:
            raise ValueError(
                f"Expected (B, {self.cfg.seq_len}, {self.cfg.in_channels}), got {tuple(x.shape)}"
            )

        # Causal per-window RevIN centering/scaling strictly within [t-L+1 .. t]
        win_mean = x.mean(dim=1, keepdim=True)
        win_std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        x_norm = (x - win_mean) / win_std

        # rFFT along causal time axis: (B, F_bins, V) complex -> (B, F_bins, V, 2) real/imag
        spec_c = torch.fft.rfft(x_norm, dim=1, norm="ortho")
        spec_ri = torch.stack((spec_c.real, spec_c.imag), dim=-1)
        whitened = self.whitening(spec_ri)  # (B, F_bins, V, 2)

        # Cross-channel frequency tokens: (B, F_bins, d_model)
        tokens = self.freq_embed(whitened.flatten(start_dim=2)) + self.freq_pos
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.final_norm(tokens)

        # Combine attention-pooled and mean-pooled frequency representations
        w = F.softmax(self.pool_weights(tokens), dim=1)
        attn_pool = (tokens * w).sum(dim=1)
        mean_pool = tokens.mean(dim=1)
        latent = self.latent_head(torch.cat((attn_pool, mean_pool), dim=-1))

        # Project back to multi-step H-minute target return trajectory (channel 0 scale)
        raw_forecast = self.forecast_head(latent)  # (B, H)
        forecast = raw_forecast * win_std[:, 0, 0:1] + win_mean[:, 0, 0:1]
        return FredFormerForward(
            forecast=forecast,
            latent=latent,
            whitened_spectrum=whitened,
        )

    @torch.no_grad()
    def predict_output(
        self,
        x: torch.Tensor,
        decision_ts_utc: datetime,
        is_oof: bool = True,
    ) -> SpecialistOutput:
        """Emit standardized ``SpecialistOutput`` for one snapshot ``(L, V)`` or ``(1, L, V)``."""
        was_training = self.training
        self.eval()
        try:
            inp = x.unsqueeze(0) if x.ndim == 2 else x
            if inp.shape[0] != 1:
                raise ValueError("predict_output expects a single decision snapshot (batch=1)")
            out = self.forward(inp)
            fc = out.forecast[0].detach().cpu().numpy().astype(np.float32)
            lat = out.latent[0].detach().cpu().numpy().astype(np.float32)

            # High-frequency energy ratio in whitened spectrum (upper half of frequency bins)
            spec_energy = out.whitened_spectrum[0].square().sum(dim=(-1, -2))  # (F_bins,)
            mid = spec_energy.shape[0] // 2
            hf_ratio = float(
                (spec_energy[mid:].sum() / spec_energy.sum().clamp_min(1e-8)).detach().cpu().item()
            )
            fc_1m = float(fc[0])
            fc_5m = float(fc[min(4, len(fc) - 1)])
            fc_15m = float(fc[-1])
            fc_cum = float(fc.sum())
            fc_slope = float((fc[-1] - fc[0]) / max(1, len(fc) - 1))

            scalars = {
                "forecast_1m": fc_1m,
                "forecast_5m": fc_5m,
                "forecast_15m": fc_15m,
                "forecast_cum_15m": fc_cum,
                "forecast_slope": fc_slope,
                "spectral_high_freq_ratio": hf_ratio,
            }
            scalar_vec = np.concatenate(
                [fc, np.asarray([fc_cum, fc_slope, hf_ratio], dtype=np.float32)]
            ).astype(np.float32)
            return SpecialistOutput(
                specialist_name="fredformer",
                decision_ts_utc=decision_ts_utc,
                scalars=scalars,
                scalar_vec=scalar_vec,
                latent=lat,
                is_oof=is_oof,
            )
        finally:
            if was_training:
                self.train()
