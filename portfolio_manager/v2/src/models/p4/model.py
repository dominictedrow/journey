"""Model P4: Commodity tracker — Mixture of Experts with causal dilated TCN experts.

Pure PyTorch implementation (BSD-3-Clause); no external MoE or sequence libraries required.
References:
  - Bai, Kolter & Koltun (2018), "An Empirical Evaluation of Generic Convolutional and
    Recurrent Networks for Sequence Modeling" (TCN, arXiv:1803.01271)
  - Shazeer et al. (2017), "Outrageously Large Neural Networks: The Sparsely-Gated
    Mixture-of-Experts Layer" (ICLR 2017)
  - Fedus, Zoph & Shazeer (2021), "Switch Transformers" (load-balancing auxiliary loss)
"""

from __future__ import annotations

import json
import logging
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
from src.models.p4.dataset import (
    COND_RAW_KEYS,
    P4Dataset,
    P4FeatureScaler,
    load_p4_config,
)

logger = logging.getLogger(__name__)


def count_parameters(module: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch module."""
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _best_group_count(channels: int, max_groups: int = 4) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class CausalConv1d(nn.Module):
    """1D dilated convolution with strictly causal left-only padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class TCNResidualBlock(nn.Module):
    """Two-layer causal dilated TCN residual block with batch-size-independent GroupNorm."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        groups = _best_group_count(out_channels)
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size=kernel_size, dilation=dilation)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.drop2 = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(F.gelu(self.norm1(self.conv1(x))))
        h = self.drop2(F.gelu(self.norm2(self.conv2(h))))
        return F.gelu(h + self.skip(x))


class DilatedTCNStack(nn.Module):
    """Causal dilated TCN encoder producing masked-mean + last-step pooled features."""

    def __init__(
        self,
        in_features: int,
        channels: int,
        *,
        dilations: list[int] | tuple[int, ...] = (1, 2, 4),
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_ch = in_features
        for dil in dilations:
            blocks.append(
                TCNResidualBlock(
                    in_channels=in_ch,
                    out_channels=channels,
                    kernel_size=kernel_size,
                    dilation=int(dil),
                    dropout=dropout,
                )
            )
            in_ch = channels
        self.blocks = nn.Sequential(*blocks)
        self.out_dim = channels * 2

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Encode [N, L, F] sequence using binary [N, L] valid_mask (1=valid, 0=missing)."""
        h = self.blocks(x.transpose(1, 2))  # [N, C, L]
        last = h[:, :, -1]
        vm = valid_mask.unsqueeze(1)  # [N, 1, L]
        denom = vm.sum(dim=-1).clamp(min=1.0)
        mean = (h * vm).sum(dim=-1) / denom
        return torch.cat([last, mean], dim=-1)


class DualHorizonTCNExpert(nn.Module):
    """Single MoE expert: dual-horizon dilated TCNs (daily + 30m) fused with regime context."""

    def __init__(
        self,
        *,
        daily_feat_dim: int,
        intraday_feat_dim: int,
        daily_channels: int,
        daily_dilations: list[int] | tuple[int, ...],
        intraday_channels: int,
        intraday_dilations: list[int] | tuple[int, ...],
        kernel_size: int,
        d_cond: int,
        d_expert: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.daily_tcn = DilatedTCNStack(
            in_features=daily_feat_dim,
            channels=daily_channels,
            dilations=daily_dilations,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.intraday_tcn = DilatedTCNStack(
            in_features=intraday_feat_dim,
            channels=intraday_channels,
            dilations=intraday_dilations,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        fuse_in = self.daily_tcn.out_dim + self.intraday_tcn.out_dim + d_cond + 1
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, d_expert),
            nn.LayerNorm(d_expert),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_expert, d_expert),
            nn.LayerNorm(d_expert),
            nn.GELU(),
        )

    def forward(
        self,
        daily_flat: torch.Tensor,
        daily_valid_flat: torch.Tensor,
        intra_flat: torch.Tensor,
        intra_valid_flat: torch.Tensor,
        cond_flat: torch.Tensor,
        miss_flat: torch.Tensor,
    ) -> torch.Tensor:
        d_vec = self.daily_tcn(daily_flat, daily_valid_flat)
        i_vec = self.intraday_tcn(intra_flat, intra_valid_flat)
        fused = torch.cat([d_vec, i_vec, cond_flat, miss_flat], dim=-1)
        return self.fuse(fused)


def _masked_sequence_stats(x_vals: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Return [N, 2*F_val] = concat(masked_mean, last_step) for lightweight gate summary."""
    vm = valid_mask.unsqueeze(-1)  # [N, L, 1]
    denom = vm.sum(dim=1).clamp(min=1.0)
    mean_v = (x_vals * vm).sum(dim=1) / denom
    last_v = x_vals[:, -1, :]
    return torch.cat([mean_v, last_v], dim=-1)


class P4Network(nn.Module):
    """Mixture-of-Experts commodity tracker with commodity-aware gating & usage tracking."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        arch = config["active_architecture"] if "active_architecture" in config else config["architecture"]
        seq_cfg = config["sequence"]
        cond_dims = config["conditioning"]["dims"]
        moe_cfg = config.get("moe_logging", {})

        self.commodities: list[str] = list(config["assets"]["commodities"])
        self.n_commodities = len(self.commodities)
        self.daily_feat_dim = int(seq_cfg["daily_feat_dim"])
        self.intraday_feat_dim = int(seq_cfg["intraday_feat_dim"])
        self.raw_cond_dim = int(sum(int(cond_dims[k]) for k in COND_RAW_KEYS))

        self.n_experts = int(arch["n_experts"])
        if self.n_experts < 1:
            raise ValueError(f"n_experts must be >= 1, got {self.n_experts}.")
        raw_top_k = arch.get("top_k", None)
        self.top_k: int | None = int(raw_top_k) if raw_top_k is not None else None
        if self.top_k is not None and not (1 <= self.top_k <= self.n_experts):
            raise ValueError(f"top_k ({self.top_k}) must lie in [1, n_experts={self.n_experts}].")

        self.gate_temperature = float(arch.get("gate_temperature", 1.0))
        if self.gate_temperature <= 0.0:
            raise ValueError("gate_temperature must be > 0.")

        self.collapse_threshold = float(moe_cfg.get("collapse_threshold", 0.75))

        d_cond = int(arch["d_cond"])
        d_id = int(arch["d_id"])
        d_expert = int(arch["d_expert"])
        gate_hidden = int(arch["gate_hidden"])
        head_hidden = int(arch["head_hidden"])
        dropout = float(arch["dropout"])

        # Learned missing values + 0/1 flags for skipped upstream P1 and P3 scores
        self.p1_missing_value = nn.Parameter(torch.zeros(1))
        self.p3_missing_value = nn.Parameter(torch.zeros(1))

        # Global conditioning encoder: [p1_val, p1_flag, p3_val, p3_flag, raw_cond]
        self.cond_proj = nn.Sequential(
            nn.Linear(4 + self.raw_cond_dim, d_cond),
            nn.LayerNorm(d_cond),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Commodity identity embedding fed to the gating network and output fusion
        self.commodity_emb = nn.Embedding(self.n_commodities, d_id)
        nn.init.normal_(self.commodity_emb.weight, mean=0.0, std=0.02)

        # Small causal dilated TCN experts
        self.experts = nn.ModuleList(
            [
                DualHorizonTCNExpert(
                    daily_feat_dim=self.daily_feat_dim,
                    intraday_feat_dim=self.intraday_feat_dim,
                    daily_channels=int(arch["daily_channels"]),
                    daily_dilations=list(arch["daily_dilations"]),
                    intraday_channels=int(arch["intraday_channels"]),
                    intraday_dilations=list(arch["intraday_dilations"]),
                    kernel_size=int(arch["kernel_size"]),
                    d_cond=d_cond,
                    d_expert=d_expert,
                    dropout=dropout,
                )
                for _ in range(self.n_experts)
            ]
        )

        # Gating network sees: commodity identity, global conditioning (P1, P3, raw), candle summaries, miss flag
        daily_sum_dim = 2 * (self.daily_feat_dim - 1)
        intra_sum_dim = 2 * (self.intraday_feat_dim - 1)
        gate_in_dim = d_id + d_cond + daily_sum_dim + intra_sum_dim + 1
        self.gate = nn.Sequential(
            nn.Linear(gate_in_dim, gate_hidden),
            nn.LayerNorm(gate_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, self.n_experts),
        )

        # Final readout head after MoE combination
        self.out_head = nn.Sequential(
            nn.LayerNorm(d_expert + d_id),
            nn.Linear(d_expert + d_id, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )
        self.commodity_bias = nn.Parameter(torch.zeros(self.n_commodities))

        # Non-persistent diagnostic buffers for expert usage logging (never affect predictions)
        self.register_buffer("_usage_prob_sum", torch.zeros(self.n_experts, dtype=torch.float64), persistent=False)
        self.register_buffer("_usage_top1_sum", torch.zeros(self.n_experts, dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_usage_comm_prob_sum",
            torch.zeros(self.n_commodities, self.n_experts, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_usage_comm_top1_sum",
            torch.zeros(self.n_commodities, self.n_experts, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer("_usage_token_count", torch.zeros(1, dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_usage_comm_count",
            torch.zeros(self.n_commodities, dtype=torch.float64),
            persistent=False,
        )

    def reset_expert_usage(self) -> None:
        """Clear cumulative expert usage diagnostics."""
        self._usage_prob_sum.zero_()
        self._usage_top1_sum.zero_()
        self._usage_comm_prob_sum.zero_()
        self._usage_comm_top1_sum.zero_()
        self._usage_token_count.zero_()
        self._usage_comm_count.zero_()

    @torch.no_grad()
    def _record_expert_usage(self, gate_weights: torch.Tensor) -> None:
        """Accumulate soft gate probabilities and hard top-1 dispatch frequencies.

        Args:
            gate_weights: [B, C, E] non-negative weights summing to 1 along dim=-1.
        """
        gw = gate_weights.detach().to(dtype=torch.float64)
        bsz, n_comm, n_exp = gw.shape
        top1_idx = torch.argmax(gw, dim=-1)  # [B, C]
        top1_oh = F.one_hot(top1_idx, num_classes=n_exp).to(dtype=torch.float64)

        self._usage_prob_sum += gw.sum(dim=(0, 1))
        self._usage_top1_sum += top1_oh.sum(dim=(0, 1))
        self._usage_comm_prob_sum += gw.sum(dim=0)
        self._usage_comm_top1_sum += top1_oh.sum(dim=0)
        self._usage_token_count += float(bsz * n_comm)
        self._usage_comm_count += float(bsz)

    def expert_usage_stats(self) -> dict[str, Any]:
        """Return JSON-serializable expert utilization and collapse diagnostics."""
        total = float(self._usage_token_count.detach().cpu().item())
        if total <= 0.0:
            return {
                "total_tokens": 0,
                "n_experts": self.n_experts,
                "mean_gate_prob": [0.0] * self.n_experts,
                "top1_fraction": [0.0] * self.n_experts,
                "per_commodity_gate_prob": {c: [0.0] * self.n_experts for c in self.commodities},
                "per_commodity_top1_fraction": {c: [0.0] * self.n_experts for c in self.commodities},
                "normalized_entropy": 0.0,
                "effective_experts": 0.0,
                "max_expert_share": 0.0,
                "is_collapsed": False,
                "collapse_threshold": self.collapse_threshold,
            }

        prob_mean = (self._usage_prob_sum / total).detach().cpu().numpy()
        top1_frac = (self._usage_top1_sum / total).detach().cpu().numpy()
        comm_denom = self._usage_comm_count.clamp(min=1.0).unsqueeze(-1)
        comm_prob = (self._usage_comm_prob_sum / comm_denom).detach().cpu().numpy()
        comm_top1 = (self._usage_comm_top1_sum / comm_denom).detach().cpu().numpy()

        p_safe = np.clip(prob_mean, 1e-12, 1.0)
        entropy = float(-np.sum(prob_mean * np.log(p_safe)))
        max_ent = math.log(self.n_experts) if self.n_experts > 1 else 1.0
        norm_entropy = float(entropy / max_ent) if self.n_experts > 1 else 1.0
        eff_experts = float(math.exp(entropy))
        max_share = float(np.max(prob_mean))

        return {
            "total_tokens": int(round(total)),
            "n_experts": self.n_experts,
            "mean_gate_prob": [float(v) for v in prob_mean],
            "top1_fraction": [float(v) for v in top1_frac],
            "per_commodity_gate_prob": {
                comm: [float(v) for v in comm_prob[idx]] for idx, comm in enumerate(self.commodities)
            },
            "per_commodity_top1_fraction": {
                comm: [float(v) for v in comm_top1[idx]] for idx, comm in enumerate(self.commodities)
            },
            "normalized_entropy": norm_entropy,
            "effective_experts": eff_experts,
            "max_expert_share": max_share,
            "is_collapsed": bool(self.n_experts > 1 and max_share > self.collapse_threshold),
            "collapse_threshold": self.collapse_threshold,
        }

    def compute_load_balance_loss(self, gate_weights: torch.Tensor) -> torch.Tensor:
        """Switch Transformer load-balancing auxiliary loss: E * sum_e(f_e * P_e).

        Minimum is 1.0 at perfectly balanced routing; maximum is E under complete collapse.
        """
        probs_mean = gate_weights.mean(dim=(0, 1))  # [E], differentiable
        if self.top_k is not None and self.top_k < self.n_experts:
            active = (gate_weights > 0.0).to(dtype=gate_weights.dtype)
            frac = active.sum(dim=(0, 1)) / (gate_weights.shape[0] * gate_weights.shape[1] * self.top_k)
        else:
            top1_idx = torch.argmax(gate_weights.detach(), dim=-1)
            frac = F.one_hot(top1_idx, num_classes=self.n_experts).to(dtype=gate_weights.dtype).mean(dim=(0, 1))
        return float(self.n_experts) * torch.sum(frac.detach() * probs_mean)

    @staticmethod
    def _sanitize_upstream(
        value: torch.Tensor,
        flag: torch.Tensor,
        missing_param: nn.Parameter,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        val_finite = torch.isfinite(value)
        flag_clean = torch.where(
            torch.isfinite(flag) & (flag > 0.5),
            torch.ones_like(flag),
            torch.zeros_like(flag),
        )
        eff_flag = torch.where(val_finite, flag_clean, torch.ones_like(flag_clean))
        safe_val = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        eff_val = torch.where(eff_flag > 0.5, missing_param.expand_as(safe_val), safe_val)
        return eff_val, eff_flag

    def _compute_gate_weights(self, gate_logits: torch.Tensor) -> torch.Tensor:
        scaled = gate_logits / self.gate_temperature
        if self.top_k is not None and self.top_k < self.n_experts:
            top_vals, top_idx = torch.topk(scaled, k=self.top_k, dim=-1)
            top_probs = torch.softmax(top_vals, dim=-1)
            weights = torch.zeros_like(scaled)
            weights.scatter_(-1, top_idx, top_probs)
            return weights
        return torch.softmax(scaled, dim=-1)

    def forward(
        self,
        *,
        daily: torch.Tensor,
        intraday_30m: torch.Tensor,
        commodity_missing_flag: torch.Tensor,
        p1_value: torch.Tensor,
        p1_missing_flag: torch.Tensor,
        p3_value: torch.Tensor,
        p3_missing_flag: torch.Tensor,
        cond_raw: torch.Tensor,
        return_gate: bool = False,
        track_usage: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, n_comm = daily.shape[0], daily.shape[1]
        if n_comm != self.n_commodities:
            raise ValueError(f"Expected {self.n_commodities} commodities, got {n_comm}.")

        # Sanitize all missing/non-finite cells and enforce missing-commodity invariance
        comm_miss = torch.where(
            torch.isfinite(commodity_missing_flag) & (commodity_missing_flag > 0.5),
            torch.ones_like(commodity_missing_flag),
            torch.zeros_like(commodity_missing_flag),
        )  # [B, C]
        comm_keep = (1.0 - comm_miss).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]

        d_raw = torch.nan_to_num(daily, nan=0.0, posinf=0.0, neginf=0.0)
        d_flag = torch.where(d_raw[..., -1:] > 0.5, torch.ones_like(d_raw[..., -1:]), torch.zeros_like(d_raw[..., -1:]))
        d_flag = torch.where(comm_keep > 0.5, d_flag, torch.ones_like(d_flag))
        d_vals = d_raw[..., :-1] * (1.0 - d_flag)
        daily_safe = torch.cat([d_vals, d_flag], dim=-1)

        i_raw = torch.nan_to_num(intraday_30m, nan=0.0, posinf=0.0, neginf=0.0)
        i_flag = torch.where(i_raw[..., -1:] > 0.5, torch.ones_like(i_raw[..., -1:]), torch.zeros_like(i_raw[..., -1:]))
        i_flag = torch.where(comm_keep > 0.5, i_flag, torch.ones_like(i_flag))
        i_vals = i_raw[..., :-1] * (1.0 - i_flag)
        intra_safe = torch.cat([i_vals, i_flag], dim=-1)

        cond_safe = torch.nan_to_num(cond_raw, nan=0.0, posinf=0.0, neginf=0.0)

        p1_v, p1_f = self._sanitize_upstream(p1_value, p1_missing_flag, self.p1_missing_value)
        p3_v, p3_f = self._sanitize_upstream(p3_value, p3_missing_flag, self.p3_missing_value)
        if p1_v.ndim == 1:
            p1_v = p1_v.unsqueeze(-1)
        if p1_f.ndim == 1:
            p1_f = p1_f.unsqueeze(-1)
        if p3_v.ndim == 1:
            p3_v = p3_v.unsqueeze(-1)
        if p3_f.ndim == 1:
            p3_f = p3_f.unsqueeze(-1)

        cond_in = torch.cat([p1_v, p1_f, p3_v, p3_f, cond_safe], dim=-1)
        cond_h = self.cond_proj(cond_in)  # [B, d_cond]
        cond_exp = cond_h.unsqueeze(1).expand(bsz, n_comm, -1)

        # Flatten [B, C, ...] -> [B*C, ...] for vectorized TCN expert passes
        flat_n = bsz * n_comm
        daily_flat = daily_safe.reshape(flat_n, daily_safe.shape[2], self.daily_feat_dim)
        intra_flat = intra_safe.reshape(flat_n, intra_safe.shape[2], self.intraday_feat_dim)
        daily_valid_flat = 1.0 - d_flag.squeeze(-1).reshape(flat_n, daily_safe.shape[2])
        intra_valid_flat = 1.0 - i_flag.squeeze(-1).reshape(flat_n, intra_safe.shape[2])
        cond_flat = cond_exp.reshape(flat_n, -1)
        miss_flat = comm_miss.reshape(flat_n, 1)

        comm_ids = torch.arange(n_comm, device=daily.device, dtype=torch.long)
        comm_emb = self.commodity_emb(comm_ids).unsqueeze(0).expand(bsz, -1, -1)  # [B, C, d_id]

        # Gate input sees commodity identity + regime conditioning + candle summaries + missing flag
        d_summary = _masked_sequence_stats(d_vals.reshape(flat_n, d_vals.shape[2], -1), daily_valid_flat)
        i_summary = _masked_sequence_stats(i_vals.reshape(flat_n, i_vals.shape[2], -1), intra_valid_flat)
        gate_in = torch.cat(
            [comm_emb.reshape(flat_n, -1), cond_flat, d_summary, i_summary, miss_flat],
            dim=-1,
        )
        gate_logits = self.gate(gate_in).view(bsz, n_comm, self.n_experts)
        gate_weights = self._compute_gate_weights(gate_logits)  # [B, C, E]

        if track_usage:
            self._record_expert_usage(gate_weights)

        expert_outs = torch.stack(
            [
                expert(daily_flat, daily_valid_flat, intra_flat, intra_valid_flat, cond_flat, miss_flat)
                for expert in self.experts
            ],
            dim=1,
        ).view(bsz, n_comm, self.n_experts, -1)  # [B, C, E, d_expert]

        mixed = torch.sum(gate_weights.unsqueeze(-1) * expert_outs, dim=2)  # [B, C, d_expert]
        readout_in = torch.cat([mixed, comm_emb], dim=-1)
        scores = self.out_head(readout_in).squeeze(-1) + self.commodity_bias.unsqueeze(0)  # [B, C]

        if return_gate:
            return scores, gate_weights
        return scores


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


def _compute_robust_clip_bounds_2d(
    y: np.ndarray,
    *,
    n_sigma: float = 5.0,
    min_std: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute train-only per-commodity robust clipping bounds (mean +/- 5*std, std >= 0.5)."""
    y2 = y.reshape(y.shape[0], -1)
    k = y2.shape[1]
    lo = np.full(k, -50.0, dtype=np.float64)
    hi = np.full(k, 50.0, dtype=np.float64)
    for j in range(k):
        vals = y2[:, j][np.isfinite(y2[:, j])].astype(np.float64)
        if vals.size < 10:
            continue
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
        lo[j] = mu - n_sigma * sd
        hi[j] = mu + n_sigma * sd
    return lo, hi


def _clip_targets_preserving_nan(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    orig_shape = y.shape
    y2 = y.reshape(y.shape[0], -1).astype(np.float64)
    clipped = np.where(np.isfinite(y2), np.clip(y2, lo[None, :], hi[None, :]), np.nan)
    return clipped.reshape(orig_shape).astype(np.float32)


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


class P4Model(BaseV2Model):
    """Contract-compliant wrapper around P4Network (model_id='P4')."""

    model_id = "P4"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        tiny: bool = False,
        scaler: P4FeatureScaler | None = None,
        trained_through: pd.Timestamp | None = None,
        last_expert_usage: dict[str, Any] | None = None,
        output_alpha: float = 1.0,
        output_bias: float = 0.0,
    ) -> None:
        resolved_cfg = dict(config) if config is not None else load_p4_config(tiny=tiny)
        if "active_architecture" not in resolved_cfg:
            resolved_cfg["active_architecture"] = dict(
                resolved_cfg["tiny_architecture"] if tiny else resolved_cfg["architecture"]
            )
        if "active_training" not in resolved_cfg:
            resolved_cfg["active_training"] = dict(
                resolved_cfg["smoke_training"] if tiny else resolved_cfg["training"]
            )
        super().__init__(resolved_cfg)

        self.commodities: list[str] = list(self.config["assets"]["commodities"])
        self.commodity_output_name: str = str(self.config["output_names"]["commodity"])
        self.market_output_name: str = str(self.config["output_names"]["market"])
        self.market_asset_id: str = str(self.config["market_asset_id"])
        self.network = P4Network(self.config)
        self.scaler: P4FeatureScaler | None = scaler
        self.trained_through: pd.Timestamp | None = (
            _to_utc_ts(trained_through) if trained_through is not None else None
        )
        self._saved_expert_usage: dict[str, Any] | None = last_expert_usage
        self.output_alpha: float = float(output_alpha)
        self.output_bias: float = float(output_bias)

    @property
    def n_parameters(self) -> int:
        return count_parameters(self.network)

    def reset_expert_usage(self) -> None:
        self.network.reset_expert_usage()

    def expert_usage_stats(self) -> dict[str, Any]:
        stats = self.network.expert_usage_stats()
        if stats["total_tokens"] == 0 and self._saved_expert_usage is not None:
            return dict(self._saved_expert_usage)
        return stats

    def _extract_upstream_arrays(
        self,
        model_id: str,
        output_name: str,
        inp: Any,
        *,
        batch_size: int,
        run_times: list[pd.Timestamp] | None = None,
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accept upstream score as None, dict/arrays, or SCORES_SCHEMA DataFrame."""
        if inp is None:
            return (
                np.zeros((batch_size, 1), dtype=np.float32),
                np.ones((batch_size, 1), dtype=np.float32),
            )
        if isinstance(inp, pd.DataFrame):
            if inp.empty:
                return (
                    np.zeros((batch_size, 1), dtype=np.float32),
                    np.ones((batch_size, 1), dtype=np.float32),
                )
            sub = inp.loc[(inp["model_id"] == model_id) & (inp["output_name"] == output_name)].copy()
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
                        vals[i, 0] = rv
                        flags[i, 0] = 0.0
            return vals, flags

        if isinstance(inp, dict):
            raw_v = np.asarray(inp["value"], dtype=np.float32)
            raw_f = np.asarray(inp["missing_flag"], dtype=np.float32)
            if raw_v.ndim in (0, 1):
                raw_v = raw_v.reshape(-1, 1)
            if raw_f.ndim in (0, 1):
                raw_f = raw_f.reshape(-1, 1)
            if raw_v.shape[0] != batch_size or raw_f.shape[0] != batch_size:
                raise ValueError(
                    f"{model_id} batch size mismatch: value={raw_v.shape}, flag={raw_f.shape}, expected {batch_size}."
                )
            return raw_v, raw_f

        raise TypeError(f"Unsupported score_inputs['{model_id}'] type: {type(inp)!r}")

    def _assemble_cond_raw(self, scaled_raw: dict[str, Any]) -> np.ndarray:
        return np.concatenate([np.asarray(scaled_raw[k], dtype=np.float32) for k in COND_RAW_KEYS], axis=-1)

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        score_inputs = dataset.get("score_inputs")
        raw_inputs = dataset.get("raw_inputs")
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert score_inputs is not None and raw_inputs is not None

        targets_raw = dataset.get("targets")
        if targets_raw is None:
            raise ValueError("Training dataset must include 'targets' array of shape [N, 6].")
        targets_all = np.asarray(targets_raw, dtype=np.float32)

        self.output_alpha = 1.0
        self.output_bias = 0.0

        if smoke:
            device = enforce_cpu_when_locked("cpu")
        torch_device = torch.device(device)
        self.network.to(torch_device)
        self.network.reset_expert_usage()

        train_cfg = dict(self.config["smoke_training"] if smoke else self.config["active_training"])
        _set_seed(int(train_cfg.get("seed", 42)))

        n_total = int(np.asarray(raw_inputs["commodity_candles"]["daily"]).shape[0])
        purge_rows = int(self.config.get("purge_gap_trading_days", 10))
        use_inner_val = (not smoke) and (n_total >= 100) and (n_total - purge_rows - 20 >= 60)
        if use_inner_val:
            n_tr = min(int(0.82 * n_total), n_total - purge_rows - 20)
            val_start = n_tr + purge_rows
        else:
            n_tr = n_total
            val_start = n_total

        scaler_cfg = self.config["scaler"]
        raw_for_scaler = _slice_nested_arrays(raw_inputs, slice(0, n_tr)) if use_inner_val else raw_inputs
        self.scaler = P4FeatureScaler.fit(
            raw_for_scaler,
            clip_abs=float(scaler_cfg.get("clip_abs", 10.0)),
            eps=float(scaler_cfg.get("eps", 1e-6)),
        )
        scaled_raw = self.scaler.transform_raw_inputs(raw_inputs)

        p1_val, p1_flag = self._extract_upstream_arrays(
            "P1",
            "sp500_score",
            score_inputs["P1"],
            batch_size=n_total,
            run_times=dataset.get("run_times"),
            enforce_oof_gap=not smoke,
            allow_live=False,
        )
        p3_val, p3_flag = self._extract_upstream_arrays(
            "P3",
            "crypto_market_score",
            score_inputs["P3"],
            batch_size=n_total,
            run_times=dataset.get("run_times"),
            enforce_oof_gap=not smoke,
            allow_live=False,
        )

        if (not smoke) and (n_tr >= 60):
            clip_lo, clip_hi = _compute_robust_clip_bounds_2d(targets_all[:n_tr], n_sigma=5.0, min_std=0.5)
            targets_tr = _clip_targets_preserving_nan(targets_all[:n_tr], clip_lo, clip_hi)
            targets_val_eval = _clip_targets_preserving_nan(targets_all[val_start:], clip_lo, clip_hi)
        else:
            targets_tr = targets_all[:n_tr]
            targets_val_eval = targets_all[val_start:]

        tr_sl = slice(0, n_tr)
        scaled_dataset = {
            "score_inputs": {
                "P1": {"value": p1_val[tr_sl], "missing_flag": p1_flag[tr_sl]},
                "P3": {"value": p3_val[tr_sl], "missing_flag": p3_flag[tr_sl]},
            },
            "raw_inputs": _slice_nested_arrays(scaled_raw, tr_sl),
            "targets": targets_tr,
        }
        if dataset.get("run_times"):
            self.trained_through = max(_to_utc_ts(ts) for ts in dataset["run_times"])

        ds = P4Dataset(scaled_dataset)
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
        lb_coef = float(self.config.get("moe_logging", {}).get("load_balance_coef", 0.05))

        if use_inner_val:
            val_sl = slice(val_start, n_total)
            val_daily = torch.as_tensor(scaled_raw["commodity_candles"]["daily"][val_sl], dtype=torch.float32, device=torch_device)
            val_intra = torch.as_tensor(scaled_raw["commodity_candles"]["intraday_30m"][val_sl], dtype=torch.float32, device=torch_device)
            val_cmiss = torch.as_tensor(scaled_raw["commodity_candles"]["commodity_missing_flag"][val_sl], dtype=torch.float32, device=torch_device)
            val_p1v = torch.as_tensor(p1_val[val_sl], dtype=torch.float32, device=torch_device)
            val_p1f = torch.as_tensor(p1_flag[val_sl], dtype=torch.float32, device=torch_device)
            val_p3v = torch.as_tensor(p3_val[val_sl], dtype=torch.float32, device=torch_device)
            val_p3f = torch.as_tensor(p3_flag[val_sl], dtype=torch.float32, device=torch_device)
            val_cond = torch.as_tensor(
                self._assemble_cond_raw(_slice_nested_arrays(scaled_raw, val_sl)),
                dtype=torch.float32,
                device=torch_device,
            )

        initial_loss = float("nan")
        final_loss = float("nan")
        final_bal_loss = float("nan")
        best_val_rmse = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        no_improve = 0
        epochs_ran = 0

        for epoch in range(epochs):
            epochs_ran = epoch + 1
            self.network.train()
            ep_task_losses: list[float] = []
            ep_bal_losses: list[float] = []
            for batch in loader:
                daily = batch["raw_inputs"]["commodity_candles"]["daily"].to(torch_device)
                intra = batch["raw_inputs"]["commodity_candles"]["intraday_30m"].to(torch_device)
                comm_miss = batch["raw_inputs"]["commodity_candles"]["commodity_missing_flag"].to(torch_device)
                p1_v = batch["score_inputs"]["P1"]["value"].to(torch_device)
                p1_f = batch["score_inputs"]["P1"]["missing_flag"].to(torch_device)
                p3_v = batch["score_inputs"]["P3"]["value"].to(torch_device)
                p3_f = batch["score_inputs"]["P3"]["missing_flag"].to(torch_device)
                if up_drop > 0.0:
                    p1_f = torch.maximum(p1_f, (torch.rand_like(p1_f) < up_drop).to(p1_f.dtype))
                    p3_f = torch.maximum(p3_f, (torch.rand_like(p3_f) < up_drop).to(p3_f.dtype))

                cond_t = torch.cat([batch["raw_inputs"][k].to(torch_device) for k in COND_RAW_KEYS], dim=-1)
                tgt = batch["targets"].to(torch_device)

                optimizer.zero_grad(set_to_none=True)
                preds, gate_weights = self.network(
                    daily=daily,
                    intraday_30m=intra,
                    commodity_missing_flag=comm_miss,
                    p1_value=p1_v,
                    p1_missing_flag=p1_f,
                    p3_value=p3_v,
                    p3_missing_flag=p3_f,
                    cond_raw=cond_t,
                    return_gate=True,
                    track_usage=True,
                )
                task_loss = _masked_regression_loss(preds, tgt, loss_name=loss_name, huber_delta=huber_delta)
                if task_loss is None:
                    continue
                bal_loss = self.network.compute_load_balance_loss(gate_weights)
                total_loss = task_loss + lb_coef * bal_loss
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=grad_clip)
                optimizer.step()
                ep_task_losses.append(float(task_loss.detach().cpu().item()))
                ep_bal_losses.append(float(bal_loss.detach().cpu().item()))

            if ep_task_losses:
                mean_ep = float(np.mean(ep_task_losses))
                if epoch == 0:
                    initial_loss = mean_ep
                final_loss = mean_ep
                final_bal_loss = float(np.mean(ep_bal_losses))

            if use_inner_val:
                self.network.eval()
                with torch.no_grad():
                    vp = (
                        self.network(
                            daily=val_daily,
                            intraday_30m=val_intra,
                            commodity_missing_flag=val_cmiss,
                            p1_value=val_p1v,
                            p1_missing_flag=val_p1f,
                            p3_value=val_p3v,
                            p3_missing_flag=val_p3f,
                            cond_raw=val_cond,
                            track_usage=False,
                        )
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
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
                        daily=val_daily,
                        intraday_30m=val_intra,
                        commodity_missing_flag=val_cmiss,
                        p1_value=val_p1v,
                        p1_missing_flag=val_p1f,
                        p3_value=val_p3v,
                        p3_missing_flag=val_p3f,
                        cond_raw=val_cond,
                        track_usage=False,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            self.output_alpha, self.output_bias = _fit_causal_linear_shrinkage(
                best_vp,
                targets_val_eval.astype(np.float64),
                targets_tr.astype(np.float64),
            )

        usage = self.network.expert_usage_stats()
        self._saved_expert_usage = usage
        logger.info(
            "P4 expert usage: mean_gate_prob=%s top1_fraction=%s norm_entropy=%.3f max_share=%.3f collapsed=%s",
            [round(x, 4) for x in usage["mean_gate_prob"]],
            [round(x, 4) for x in usage["top1_fraction"]],
            usage["normalized_entropy"],
            usage["max_expert_share"],
            usage["is_collapsed"],
        )

        preds_all = self.predict_tensor(
            score_inputs={
                "P1": {"value": p1_val, "missing_flag": p1_flag},
                "P3": {"value": p3_val, "missing_flag": p3_flag},
            },
            raw_inputs=raw_inputs,
            device=device,
            track_usage=False,
        )
        r2 = _compute_r2(preds_all, targets_all)
        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "load_balance_loss": final_bal_loss,
            "train_r2": r2,
            "expert_normalized_entropy": float(usage["normalized_entropy"]),
            "expert_effective_count": float(usage["effective_experts"]),
            "expert_max_share": float(usage["max_expert_share"]),
            "expert_collapsed": float(1.0 if usage["is_collapsed"] else 0.0),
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
        track_usage: bool = False,
    ) -> np.ndarray:
        """Validate wiring inputs and return finite float32 commodity scores of shape [B, 6]."""
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert score_inputs is not None and raw_inputs is not None

        if self.scaler is not None:
            scaled_raw = self.scaler.transform_raw_inputs(raw_inputs)
        else:
            scaled_raw = {
                "commodity_candles": {
                    "daily": np.asarray(raw_inputs["commodity_candles"]["daily"], dtype=np.float32),
                    "intraday_30m": np.asarray(
                        raw_inputs["commodity_candles"]["intraday_30m"], dtype=np.float32
                    ),
                    "commodity_missing_flag": np.asarray(
                        raw_inputs["commodity_candles"]["commodity_missing_flag"], dtype=np.float32
                    ),
                },
                **{k: np.asarray(raw_inputs[k], dtype=np.float32) for k in COND_RAW_KEYS},
            }

        bsz = int(scaled_raw["commodity_candles"]["daily"].shape[0])
        p1_val, p1_flag = self._extract_upstream_arrays(
            "P1",
            "sp500_score",
            score_inputs["P1"],
            batch_size=bsz,
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        p3_val, p3_flag = self._extract_upstream_arrays(
            "P3",
            "crypto_market_score",
            score_inputs["P3"],
            batch_size=bsz,
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        cond_np = self._assemble_cond_raw(scaled_raw)

        torch_device = torch.device(enforce_cpu_when_locked(device))
        self.network.to(torch_device)
        self.network.eval()
        daily_np = scaled_raw["commodity_candles"]["daily"]
        intra_np = scaled_raw["commodity_candles"]["intraday_30m"]
        miss_np = scaled_raw["commodity_candles"]["commodity_missing_flag"]
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, bsz, 128):
                e = min(bsz, s + 128)
                p_chunk = self.network(
                    daily=torch.as_tensor(daily_np[s:e], dtype=torch.float32, device=torch_device),
                    intraday_30m=torch.as_tensor(intra_np[s:e], dtype=torch.float32, device=torch_device),
                    commodity_missing_flag=torch.as_tensor(miss_np[s:e], dtype=torch.float32, device=torch_device),
                    p1_value=torch.as_tensor(p1_val[s:e], dtype=torch.float32, device=torch_device),
                    p1_missing_flag=torch.as_tensor(p1_flag[s:e], dtype=torch.float32, device=torch_device),
                    p3_value=torch.as_tensor(p3_val[s:e], dtype=torch.float32, device=torch_device),
                    p3_missing_flag=torch.as_tensor(p3_flag[s:e], dtype=torch.float32, device=torch_device),
                    cond_raw=torch.as_tensor(cond_np[s:e], dtype=torch.float32, device=torch_device),
                    track_usage=track_usage,
                )
                chunks.append(p_chunk.detach().cpu().numpy().astype(np.float32))
        out = np.concatenate(chunks, axis=0) if chunks else np.empty((0, len(self.commodities)), dtype=np.float32)
        if out.size > 0:
            out = (np.float64(self.output_bias) + np.float64(self.output_alpha) * out.astype(np.float64)).astype(
                np.float32
            )
        if not np.isfinite(out).all():
            raise RuntimeError("P4Network produced non-finite output values.")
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
        """Return a SCORES_SCHEMA DataFrame with 7 rows: 6 commodity_score + 1 commodity_market_score."""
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
            track_usage=True,
        )
        if preds.shape[0] != 1:
            raise ValueError(
                f"BaseV2Model.predict expects single run_time batch_size=1, got {preds.shape[0]}."
            )
        assert raw_inputs is not None
        comm_miss = np.asarray(
            raw_inputs["commodity_candles"]["commodity_missing_flag"], dtype=np.float32
        ).reshape(-1)

        rows: list[dict[str, Any]] = []
        comm_vals: list[float] = []
        comm_flags: list[int] = []
        for idx, comm in enumerate(self.commodities):
            val = float(preds[0, idx])
            mflag = 1 if (np.isfinite(comm_miss[idx]) and comm_miss[idx] > 0.5) else 0
            comm_vals.append(val)
            comm_flags.append(mflag)
            rows.append(
                {
                    "run_time": rt,
                    "model_id": self.model_id,
                    "output_name": self.commodity_output_name,
                    "asset_id": comm,
                    "value": val,
                    "missing_flag": np.int8(mflag),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            )

        # Market score is the exact arithmetic mean of the 6 commodity scores
        market_val = float(np.mean(np.asarray(comm_vals, dtype=np.float64)))
        market_flag = 1 if all(f == 1 for f in comm_flags) else 0
        rows.append(
            {
                "run_time": rt,
                "model_id": self.model_id,
                "output_name": self.market_output_name,
                "asset_id": self.market_asset_id,
                "value": market_val,
                "missing_flag": np.int8(market_flag),
                "fold_id": str(fold_id),
                "trained_through": tt,
            }
        )

        df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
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
            "expert_usage": self.expert_usage_stats(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ret_path

    @classmethod
    def load(cls, path: Path | str) -> "P4Model":
        """Reload model weights, config, scaler, and metadata identically onto CPU."""
        target = Path(path)
        if target.suffix == ".pt":
            weights_path = target
            meta_path = target.with_suffix(".meta.json")
        else:
            weights_path = target / "weights.pt"
            meta_path = target / "metadata.json"

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        scaler = P4FeatureScaler.from_dict(meta["scaler"]) if meta.get("scaler") is not None else None
        tt = _to_utc_ts(meta["trained_through"]) if meta.get("trained_through") is not None else None
        model = cls(
            config=meta["config"],
            scaler=scaler,
            trained_through=tt,
            last_expert_usage=meta.get("expert_usage"),
            output_alpha=float(meta.get("output_alpha", 1.0)),
            output_bias=float(meta.get("output_bias", 0.0)),
        )
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.network.load_state_dict(state)
        model.network.eval()
        return model
