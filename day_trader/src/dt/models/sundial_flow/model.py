"""#8 Sundial Patched Causal Transformer + TimeFlow Optimal-Transport Trajectory Head."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dt.common.config import SundialFlowCfg
from dt.common.schemas import SpecialistOutput


@dataclass(frozen=True)
class BarrierMetrics:
    """First-passage barrier hit probabilities and path risk statistics over sampled paths."""

    p_hit_target_first: torch.Tensor  # (B, num_brackets)
    p_hit_stop_first: torch.Tensor  # (B, num_brackets)
    p10: torch.Tensor  # (B,) terminal 10th percentile
    p50: torch.Tensor  # (B,) terminal median
    p90: torch.Tensor  # (B,) terminal 90th percentile
    cvar_95: torch.Tensor  # (B,) mean of worst 5% path drawdowns (<= 0)


@dataclass(frozen=True)
class SundialFlowForward:
    """Outputs of Sundial + TimeFlow inference."""

    paths: torch.Tensor  # (B, num_paths, H) joint cumulative tick trajectories
    latent: torch.Tensor  # (B, latent_dim)
    metrics: BarrierMetrics


def compute_barrier_metrics(
    paths: torch.Tensor,
    bracket_grid_ticks: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    cvar_alpha: float = 0.05,
) -> BarrierMetrics:
    """Compute exact first-passage P(Hit +Target before -Stop), quantiles, and path CVaR_95.

    Args:
        paths: Sampled cumulative trajectories of shape ``(B, M, H)`` in ticks relative to t=0.
        bracket_grid_ticks: List of ``(stop_ticks, target_ticks)`` positive pairs.
        cvar_alpha: Tail fraction for drawdown Expected Shortfall (default 0.05).

    Returns:
        ``BarrierMetrics`` with probabilities in ``[0, 1]`` and conservative tie-break (stop first).
    """
    if paths.ndim != 3:
        raise ValueError(f"Expected paths of shape (B, M, H), got {tuple(paths.shape)}")
    bsz, num_paths, horizon = paths.shape
    device = paths.device
    dtype = paths.dtype

    p_target_list: list[torch.Tensor] = []
    p_stop_list: list[torch.Tensor] = []
    steps = torch.arange(horizon, device=device, dtype=torch.long).view(1, 1, horizon)
    sentinel = torch.full((bsz, num_paths, horizon), horizon, device=device, dtype=torch.long)

    for stop_ticks, target_ticks in bracket_grid_ticks:
        hit_target_mask = paths >= float(target_ticks)
        hit_stop_mask = paths <= -float(stop_ticks)

        first_target = torch.where(hit_target_mask, steps, sentinel).min(dim=-1).values
        first_stop = torch.where(hit_stop_mask, steps, sentinel).min(dim=-1).values

        # Conservative tie-break: same-bar breach of both stop and target counts as stop-first
        target_before_stop = (first_target < first_stop) & (first_target < horizon)
        stop_before_target = (first_stop <= first_target) & (first_stop < horizon)

        p_target_list.append(target_before_stop.to(dtype).mean(dim=-1))
        p_stop_list.append(stop_before_target.to(dtype).mean(dim=-1))

    p_hit_target = torch.stack(p_target_list, dim=-1)  # (B, num_brackets)
    p_hit_stop = torch.stack(p_stop_list, dim=-1)  # (B, num_brackets)

    terminal = paths[:, :, -1]  # (B, M)
    p10 = torch.quantile(terminal, 0.10, dim=-1)
    p50 = torch.quantile(terminal, 0.50, dim=-1)
    p90 = torch.quantile(terminal, 0.90, dim=-1)

    # Path drawdown: minimum excursion along trajectory (capped at <= 0)
    min_excursion = paths.min(dim=-1).values.clamp_max(0.0)  # (B, M)
    k_tail = max(1, int(math.ceil(cvar_alpha * num_paths)))
    worst_drawdowns = torch.topk(min_excursion, k=k_tail, dim=-1, largest=False).values
    cvar_95 = worst_drawdowns.mean(dim=-1)

    return BarrierMetrics(
        p_hit_target_first=p_hit_target,
        p_hit_stop_first=p_hit_stop,
        p10=p10,
        p50=p50,
        p90=p90,
        cvar_95=cvar_95,
    )


class _SinusoidalFlowTimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow-matching time tau in [0, 1]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=tau.device, dtype=tau.dtype)
            / max(half - 1, 1)
        )
        args = tau * freqs.view(*([1] * (tau.ndim - 1)), half) * (2.0 * math.pi)
        emb = torch.cat((torch.sin(args), torch.cos(args)), dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.mlp(emb)


class TimeFlowVelocityMLP(nn.Module):
    """Conditional OT Flow-Matching velocity network v_theta(y_tau, tau | h_t)."""

    def __init__(self, horizon: int, cond_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.horizon = horizon
        self.time_emb = _SinusoidalFlowTimeEmbedding(cond_dim)
        self.in_proj = nn.Linear(horizon + cond_dim * 2, hidden_dim)
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, horizon),
        )

    def forward(
        self, y_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """Predict velocity ``v_theta(y_tau, tau | cond)`` with arbitrary leading batch dims."""
        t_emb = self.time_emb(tau)
        h = self.in_proj(torch.cat((y_tau, t_emb, cond), dim=-1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.out_proj(h)


class SundialFlow(nn.Module):
    """#8 Sundial patched causal Transformer with conditional OT TimeFlow head."""

    def __init__(self, cfg: SundialFlowCfg | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SundialFlowCfg(
            seq_len=128,
            patch_len=8,
            in_channels=16,
            horizon=15,
            d_model=64,
            n_heads=4,
            n_layers=2,
            num_paths=100,
            euler_steps=8,
            bracket_grid_ticks=[(4, 6), (6, 10), (8, 14), (12, 20)],
            latent_dim=64,
        )
        if self.cfg.seq_len % self.cfg.patch_len != 0:
            raise ValueError(
                f"seq_len ({self.cfg.seq_len}) must be divisible by "
                f"patch_len ({self.cfg.patch_len})"
            )
        self.num_patches = self.cfg.seq_len // self.cfg.patch_len
        patch_dim = self.cfg.patch_len * self.cfg.in_channels

        self.patch_embed = nn.Linear(patch_dim, self.cfg.d_model)
        self.patch_pos = nn.Parameter(
            torch.randn(1, self.num_patches, self.cfg.d_model) * 0.02
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.cfg.d_model,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.cfg.n_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(self.cfg.d_model)
        self.latent_proj = nn.Sequential(
            nn.Linear(self.cfg.d_model, self.cfg.latent_dim),
            nn.GELU(),
            nn.LayerNorm(self.cfg.latent_dim),
        )
        self.velocity_net = TimeFlowVelocityMLP(
            horizon=self.cfg.horizon,
            cond_dim=self.cfg.d_model,
            hidden_dim=max(self.cfg.d_model * 2, 128),
        )

    def encode_context(
        self, x: torch.Tensor, obs_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode causal ``(B, L, C)`` history into conditioning ``h_t`` and ``latent``."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, L, C), got shape {tuple(x.shape)}")
        bsz, seq_len, channels = x.shape
        if seq_len != self.cfg.seq_len or channels != self.cfg.in_channels:
            raise ValueError(
                f"Expected (B, {self.cfg.seq_len}, {self.cfg.in_channels}), got {tuple(x.shape)}"
            )

        if obs_mask is not None:
            mask_f = obs_mask.to(dtype=x.dtype).unsqueeze(-1)  # (B, L, 1)
            denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean = (x * mask_f).sum(dim=1, keepdim=True) / denom
            var = ((x - mean).square() * mask_f).sum(dim=1, keepdim=True) / denom
            x_norm = ((x - mean) / torch.sqrt(var + 1e-5)) * mask_f
        else:
            mean = x.mean(dim=1, keepdim=True)
            std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
            x_norm = (x - mean) / std

        patches = x_norm.reshape(bsz, self.num_patches, self.cfg.patch_len * channels)
        tokens = self.patch_embed(patches) + self.patch_pos

        # Strict causal mask over patches so patch p only attends to <= p
        causal_mask = torch.triu(
            torch.full(
                (self.num_patches, self.num_patches),
                float("-inf"),
                device=x.device,
                dtype=x.dtype,
            ),
            diagonal=1,
        )
        encoded = self.final_norm(self.encoder(tokens, mask=causal_mask))
        h_t = encoded[:, -1, :]  # (B, d_model)
        latent = self.latent_proj(h_t)  # (B, latent_dim)
        return h_t, latent

    def loss_flow_matching(
        self,
        x: torch.Tensor,
        y_true: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Conditional Optimal-Transport Flow-Matching loss on linear paths.

        ``y_tau = (1 - tau) * eps + tau * y_true``, target velocity ``u = y_true - eps``.
        """
        if y_true.shape != (x.shape[0], self.cfg.horizon):
            raise ValueError(
                f"Expected y_true shape ({x.shape[0]}, {self.cfg.horizon}), "
                f"got {tuple(y_true.shape)}"
            )
        h_t, _ = self.encode_context(x, obs_mask=obs_mask)
        tau = torch.rand((x.shape[0], 1), device=x.device, dtype=x.dtype)
        eps = torch.randn_like(y_true)
        y_tau = (1.0 - tau) * eps + tau * y_true
        target_velocity = y_true - eps
        pred_velocity = self.velocity_net(y_tau, tau, h_t)
        return F.mse_loss(pred_velocity, target_velocity)

    def sample_paths(
        self,
        h_t: torch.Tensor,
        num_paths: int | None = None,
        euler_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate ``num_paths`` joint H-step trajectories via explicit Euler integration."""
        m = num_paths or self.cfg.num_paths
        steps = euler_steps or self.cfg.euler_steps
        bsz = h_t.shape[0]
        device = h_t.device
        dtype = h_t.dtype

        y = torch.randn(
            (bsz, m, self.cfg.horizon),
            device=device,
            dtype=dtype,
            generator=generator,
        )
        cond = h_t.unsqueeze(1).expand(bsz, m, h_t.shape[-1])
        dt = 1.0 / float(steps)

        for k in range(steps):
            tau_val = float(k) * dt
            tau = torch.full((bsz, m, 1), tau_val, device=device, dtype=dtype)
            vel = self.velocity_net(y, tau, cond)
            y = y + dt * vel
        return y

    def forward(
        self,
        x: torch.Tensor,
        obs_mask: torch.Tensor | None = None,
        num_paths: int | None = None,
        euler_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> SundialFlowForward:
        """Encode history, integrate 100 joint trajectories, and compute barrier risk metrics."""
        h_t, latent = self.encode_context(x, obs_mask=obs_mask)
        paths = self.sample_paths(
            h_t,
            num_paths=num_paths,
            euler_steps=euler_steps,
            generator=generator,
        )
        metrics = compute_barrier_metrics(paths, self.cfg.bracket_grid_ticks)
        return SundialFlowForward(paths=paths, latent=latent, metrics=metrics)

    @torch.no_grad()
    def predict_output(
        self,
        x: torch.Tensor,
        decision_ts_utc: datetime,
        obs_mask: torch.Tensor | None = None,
        is_oof: bool = True,
        generator: torch.Generator | None = None,
    ) -> SpecialistOutput:
        """Emit standardized ``SpecialistOutput`` for one snapshot ``(L, C)`` or ``(1, L, C)``."""
        was_training = self.training
        self.eval()
        try:
            inp = x.unsqueeze(0) if x.ndim == 2 else x
            mask = (
                obs_mask.unsqueeze(0)
                if (obs_mask is not None and obs_mask.ndim == 1)
                else obs_mask
            )
            if inp.shape[0] != 1:
                raise ValueError("predict_output expects batch size 1")
            out = self.forward(inp, obs_mask=mask, generator=generator)
            m = out.metrics
            p_tgt = m.p_hit_target_first[0].detach().cpu().numpy().astype(np.float32)
            p_stp = m.p_hit_stop_first[0].detach().cpu().numpy().astype(np.float32)
            p10 = float(m.p10[0].detach().cpu().item())
            p50 = float(m.p50[0].detach().cpu().item())
            p90 = float(m.p90[0].detach().cpu().item())
            cvar_95 = float(m.cvar_95[0].detach().cpu().item())
            lat = out.latent[0].detach().cpu().numpy().astype(np.float32)

            scalars: dict[str, float] = {
                "p10": p10,
                "p50": p50,
                "p90": p90,
                "cvar_95": cvar_95,
            }
            for idx, (stop_t, tgt_t) in enumerate(self.cfg.bracket_grid_ticks):
                scalars[f"p_hit_tgt_{stop_t}_{tgt_t}"] = float(p_tgt[idx])
                scalars[f"p_hit_stp_{stop_t}_{tgt_t}"] = float(p_stp[idx])

            scalar_vec = np.concatenate(
                [p_tgt, p_stp, np.asarray([p10, p50, p90, cvar_95], dtype=np.float32)]
            ).astype(np.float32)
            return SpecialistOutput(
                specialist_name="sundial_flow",
                decision_ts_utc=decision_ts_utc,
                scalars=scalars,
                scalar_vec=scalar_vec,
                latent=lat,
                is_oof=is_oof,
            )
        finally:
            if was_training:
                self.train()
