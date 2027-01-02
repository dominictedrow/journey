"""Model O4: Combined verdict — multi-head MLP with guaranteed valid-order level geometry.

Architecture:
  - Encodes a scale-invariant summary of O1 (prob_bullish, prob_bearish, prob_neutral),
    O2 (fill_prob_best, log(optimal_limit_price)), and O3 (path_p10, path_p50, path_p90, path_vol),
    plus learned missing values, per-channel & per-branch missing flags, 3 derived summary stats
    (dir_edge, iqr, skew_proxy), and is_short flag (25 input features total).
  - Shared LayerNorm+SiLU residual MLP trunk feeding three dedicated heads:
      entry_head -> entry_offset_vol > 0  (softplus + eps_vol)
      tp_head    -> tp_distance_vol  > 0  (softplus + eps_vol, initialized at 2.8x daily vol)
      sl_head    -> sl_distance_vol  > 0  (softplus + eps_vol, initialized at 1.4x daily vol)
  - Symmetric log-price level geometry (assembled in float64):
      entry_price       = ref_price   * exp(-sign * d_entry)
      take_profit_price = entry_price * exp(+sign * d_tp)
      stop_loss_price   = entry_price * exp(-sign * d_sl)
    where sign = +1 (long) or -1 (short), guaranteeing:
      - LONG:  0 < stop_loss_price < entry_price < take_profit_price
      - SHORT: 0 < take_profit_price < entry_price < stop_loss_price
    for ALL finite/missing inputs and ALL parameter values.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps
from contracts.validators import ContractViolationError, _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.o4.dataset import (
    O4_BRANCH_SLICES,
    O4_INPUT_FEAT_DIM,
    O4_OUTPUT_NAMES,
    O4_UPSTREAM_MODELS,
    O4_VALUE_DIM,
    O4ScalerState,
    assert_strict_o4_wiring,
    compute_derived_summary,
    load_o4_config,
    parse_score_inputs_to_arrays,
    resolve_ref_price_and_vol,
)


def count_parameters(module: nn.Module, *, trainable_only: bool = True) -> int:
    if trainable_only:
        return int(sum(p.numel() for p in module.parameters() if p.requires_grad))
    return int(sum(p.numel() for p in module.parameters()))


def _inv_softplus(y: float) -> float:
    """Numerically stable inverse of softplus(x) = log(1 + exp(x)) for y > 0."""
    val = max(float(y), 1e-6)
    if val > 20.0:
        return val + math.log(-math.expm1(-val))
    return math.log(math.expm1(val))


def _check_no_future_score_rows(score_inputs: dict[str, Any] | None, run_time: pd.Timestamp) -> None:
    if not score_inputs:
        return
    for key, payload in score_inputs.items():
        if isinstance(payload, pd.DataFrame) and not payload.empty and "run_time" in payload.columns:
            rt_col = pd.to_datetime(payload["run_time"], utc=True)
            if (rt_col > run_time).any():
                raise ContractViolationError(
                    f"[O4] Future upstream score row(s) detected in '{key}' > run_time ({run_time.isoformat()})."
                )


class _ResidualMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class O4MultiHeadMLP(nn.Module):
    """Multi-head MLP mapping O1/O2/O3 summary features to valid-order entry/TP/SL prices."""

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        n_layers: int = 3,
        head_hidden_dim: int = 64,
        dropout: float = 0.1,
        init_head_weight_std: float = 1e-3,
        tp_mult: float = 2.8,
        sl_mult: float = 1.4,
        min_tp_vol: float = 0.0,
        min_sl_vol: float = 0.0,
        init_entry_mult: float = 0.05,
        min_daily_vol: float = 0.002,
        max_daily_vol: float = 0.20,
        min_ref_price: float = 1e-6,
        eps_vol: float = 1e-3,
        eps_entry_frac: float = 1e-5,
        eps_tp_frac: float = 1e-4,
        eps_sl_frac: float = 1e-4,
        max_rel_distance: float = 1.5,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_layers = max(int(n_layers), 1)
        self.min_daily_vol = float(min_daily_vol)
        self.max_daily_vol = float(max_daily_vol)
        self.min_ref_price = float(min_ref_price)
        self.eps_vol = float(eps_vol)
        self.min_tp_vol = max(float(min_tp_vol), 0.0)
        self.min_sl_vol = max(float(min_sl_vol), 0.0)
        self.eps_entry_frac = float(eps_entry_frac)
        self.eps_tp_frac = float(eps_tp_frac)
        self.eps_sl_frac = float(eps_sl_frac)
        self.max_rel_distance = float(max_rel_distance)

        # Learned replacement values for missing/skipped upstream score channels.
        self.missing_values = nn.Parameter(torch.zeros(O4_VALUE_DIM))

        self.input_layer = nn.Sequential(
            nn.Linear(O4_INPUT_FEAT_DIM, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [_ResidualMLPBlock(self.hidden_dim, dropout) for _ in range(self.n_layers - 1)]
        )

        self.entry_head = nn.Sequential(
            nn.Linear(self.hidden_dim, head_hidden_dim),
            nn.SiLU(),
            nn.Linear(head_hidden_dim, 1),
        )
        self.tp_head = nn.Sequential(
            nn.Linear(self.hidden_dim, head_hidden_dim),
            nn.SiLU(),
            nn.Linear(head_hidden_dim, 1),
        )
        self.sl_head = nn.Sequential(
            nn.Linear(self.hidden_dim, head_hidden_dim),
            nn.SiLU(),
            nn.Linear(head_hidden_dim, 1),
        )

        self._init_heads(
            tp_mult=tp_mult,
            sl_mult=sl_mult,
            init_entry_mult=init_entry_mult,
            std=init_head_weight_std,
        )

    def _init_heads(
        self,
        *,
        tp_mult: float,
        sl_mult: float,
        init_entry_mult: float,
        std: float,
    ) -> None:
        # Initialize each head near starting levels (respecting configured vol floors).
        tp_floor = max(self.min_tp_vol, self.eps_vol)
        sl_floor = max(self.min_sl_vol, self.eps_vol)
        specs = (
            (self.entry_head[-1], init_entry_mult, self.eps_vol),
            (self.tp_head[-1], tp_mult, tp_floor),
            (self.sl_head[-1], sl_mult, sl_floor),
        )
        for layer, target_mult, floor_v in specs:
            nn.init.normal_(layer.weight, mean=0.0, std=std)
            bias_val = _inv_softplus(max(float(target_mult) - float(floor_v), 1e-6))
            nn.init.constant_(layer.bias, bias_val)

    def build_features(
        self,
        scaled_values: torch.Tensor,
        missing_flags: torch.Tensor,
        derived_summary: torch.Tensor,
        direction_sign: torch.Tensor,
    ) -> torch.Tensor:
        bad_v = ~torch.isfinite(scaled_values)
        bad_m = ~torch.isfinite(missing_flags)
        miss = torch.where(
            bad_v | bad_m | (missing_flags >= 0.5),
            torch.ones_like(missing_flags),
            torch.zeros_like(missing_flags),
        )
        clean_v = torch.where(bad_v, torch.zeros_like(scaled_values), scaled_values)
        learned_fill = self.missing_values.unsqueeze(0).expand_as(clean_v)
        filled_v = torch.where(miss >= 0.5, learned_fill, clean_v)

        # Explicit branch-level missing indicators for O1, O2, O3.
        branch_miss = torch.stack(
            [
                (miss[:, O4_BRANCH_SLICES["O1"]].mean(dim=-1) >= 0.999).to(miss.dtype),
                (miss[:, O4_BRANCH_SLICES["O2"]].mean(dim=-1) >= 0.999).to(miss.dtype),
                (miss[:, O4_BRANCH_SLICES["O3"]].mean(dim=-1) >= 0.999).to(miss.dtype),
            ],
            dim=-1,
        )

        clean_derived = torch.where(
            torch.isfinite(derived_summary),
            derived_summary,
            torch.zeros_like(derived_summary),
        )
        clean_sign = torch.where(
            torch.isfinite(direction_sign),
            direction_sign,
            torch.ones_like(direction_sign),
        )
        is_short = (clean_sign < 0.0).to(clean_v.dtype).unsqueeze(-1)
        return torch.cat([filled_v, miss, branch_miss, clean_derived, is_short], dim=-1)

    def forward(
        self,
        *,
        scaled_values: torch.Tensor,
        missing_flags: torch.Tensor,
        derived_summary: torch.Tensor,
        direction_sign: torch.Tensor,
        ref_price: torch.Tensor,
        est_daily_vol: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = self.build_features(scaled_values, missing_flags, derived_summary, direction_sign)
        h = self.input_layer(x)
        for block in self.blocks:
            h = block(h)

        raw_entry = self.entry_head(h).squeeze(-1)
        raw_tp = self.tp_head(h).squeeze(-1)
        raw_sl = self.sl_head(h).squeeze(-1)

        entry_offset_vol = F.softplus(raw_entry) + self.eps_vol
        tp_distance_vol = F.softplus(raw_tp) + max(self.min_tp_vol, self.eps_vol)
        sl_distance_vol = F.softplus(raw_sl) + max(self.min_sl_vol, self.eps_vol)

        safe_vol = torch.where(
            torch.isfinite(est_daily_vol) & (est_daily_vol > 0.0),
            est_daily_vol,
            torch.full_like(est_daily_vol, 0.02),
        ).clamp(min=self.min_daily_vol, max=self.max_daily_vol)

        cap = self.max_rel_distance
        d_entry = cap * torch.tanh((entry_offset_vol * safe_vol) / cap) + self.eps_entry_frac
        d_tp = cap * torch.tanh((tp_distance_vol * safe_vol) / cap) + self.eps_tp_frac
        d_sl = cap * torch.tanh((sl_distance_vol * safe_vol) / cap) + self.eps_sl_frac

        # Assemble absolute levels in float64 for strict inequality guarantees at any price scale.
        sign64 = torch.where(
            direction_sign < 0.0,
            -torch.ones_like(direction_sign, dtype=torch.float64),
            torch.ones_like(direction_sign, dtype=torch.float64),
        )
        ref64 = torch.where(
            torch.isfinite(ref_price) & (ref_price >= self.min_ref_price),
            ref_price.to(torch.float64),
            torch.full_like(ref_price, 100.0, dtype=torch.float64),
        )
        entry_price = ref64 * torch.exp(-sign64 * d_entry.to(torch.float64))
        take_profit_price = entry_price * torch.exp(sign64 * d_tp.to(torch.float64))
        stop_loss_price = entry_price * torch.exp(-sign64 * d_sl.to(torch.float64))

        return {
            "entry_offset_vol": entry_offset_vol,
            "tp_distance_vol": tp_distance_vol,
            "sl_distance_vol": sl_distance_vol,
            "entry_offset_frac": d_entry,
            "tp_distance_frac": d_tp,
            "sl_distance_frac": d_sl,
            "entry_price": entry_price,
            "take_profit_price": take_profit_price,
            "stop_loss_price": stop_loss_price,
        }


def compute_distance_loss(
    outputs: dict[str, torch.Tensor],
    *,
    target_d_entry: torch.Tensor,
    target_d_tp: torch.Tensor,
    target_d_sl: torch.Tensor,
    entry_weight: float = 1.0,
    tp_weight: float = 1.0,
    sl_weight: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Scale-invariant MSE loss in log-distance space."""
    le = (
        torch.log(outputs["entry_offset_frac"].clamp(min=eps))
        - torch.log(target_d_entry.clamp(min=eps))
    ) ** 2
    ltp = (
        torch.log(outputs["tp_distance_frac"].clamp(min=eps))
        - torch.log(target_d_tp.clamp(min=eps))
    ) ** 2
    lsl = (
        torch.log(outputs["sl_distance_frac"].clamp(min=eps))
        - torch.log(target_d_sl.clamp(min=eps))
    ) ** 2
    return (entry_weight * le + tp_weight * ltp + sl_weight * lsl).mean()


def compute_pnl_surrogate_loss(
    outputs: dict[str, torch.Tensor],
    *,
    future_log_high: torch.Tensor,
    future_log_low: torch.Tensor,
    future_log_close: torch.Tensor,
    direction_sign: torch.Tensor,
    est_daily_vol: torch.Tensor,
    spread_bps: torch.Tensor | float = 5.0,
    temperature: float = 0.005,
    prior_weight: float = 0.05,
    tp_prior_mult: float = 2.8,
    sl_prior_mult: float = 1.4,
) -> torch.Tensor:
    """Differentiable surrogate for tradable triple-barrier PnL (conservative SL-first per step).

    future_log_high / future_log_low / future_log_close have shape [B, T] as log(price / ref_price).
    """
    temp = max(float(temperature), 1e-5)
    sign = torch.where(direction_sign < 0.0, -torch.ones_like(direction_sign), torch.ones_like(direction_sign))
    d_e = outputs["entry_offset_frac"]
    d_tp = outputs["tp_distance_frac"]
    d_sl = outputs["sl_distance_frac"]

    # Favorable excursion relative to ref_price along direction sign (shape [B, T]).
    fav_path = torch.where(sign.unsqueeze(-1) > 0.0, future_log_high, -future_log_low)
    adv_path = torch.where(sign.unsqueeze(-1) > 0.0, -future_log_low, future_log_high)
    close_ret_end = sign * future_log_close[:, -1]

    # Soft fill probability: passive limit fills if favorable move touches -d_e (price dips for long).
    # Note: for long, buying at ref * exp(-d_e) fills when low <= ref * exp(-d_e), i.e., adv_path >= d_e.
    max_entry_touch = adv_path.max(dim=-1).values
    p_fill = torch.sigmoid((max_entry_touch - d_e) / temp)

    # First-passage survival recursion after entry (conservative SL checked before TP each step).
    batch_size, n_steps = fav_path.shape
    alive = torch.ones((batch_size,), dtype=d_e.dtype, device=d_e.device)
    exp_ret = torch.zeros((batch_size,), dtype=d_e.dtype, device=d_e.device)
    for t in range(n_steps):
        # Excursion measured from entry price: entry log offset is -sign * d_e.
        hit_sl = torch.sigmoid((adv_path[:, t] - (d_e + d_sl)) / temp)
        hit_tp = torch.sigmoid((fav_path[:, t] - (d_tp - d_e)) / temp)
        p_sl = alive * hit_sl
        p_tp = alive * (1.0 - hit_sl) * hit_tp
        exp_ret = exp_ret - p_sl * d_sl + p_tp * d_tp
        alive = alive * (1.0 - hit_sl) * (1.0 - hit_tp)

    # Timeout exit at final bar relative to entry price.
    exp_ret = exp_ret + alive * (close_ret_end + d_e)
    cost = (
        spread_bps.to(d_e.dtype) * 1e-4
        if isinstance(spread_bps, torch.Tensor)
        else torch.full_like(d_e, float(spread_bps) * 1e-4)
    )
    expected_pnl = p_fill * (exp_ret - cost)

    # Gentle prior toward starting levels (2.8x TP, 1.4x SL in daily-vol units).
    safe_vol = est_daily_vol.clamp(min=1e-4)
    prior_loss = (
        (outputs["tp_distance_vol"] - tp_prior_mult) ** 2
        + (outputs["sl_distance_vol"] - sl_prior_mult) ** 2
        + (outputs["entry_offset_frac"] / safe_vol) ** 2 * 0.01
    ).mean()
    return -expected_pnl.mean() + float(prior_weight) * prior_loss


def _check_ordering(
    entry: np.ndarray,
    tp: np.ndarray,
    sl: np.ndarray,
    sign: np.ndarray,
) -> float:
    long_mask = sign >= 0.0
    short_mask = ~long_mask
    ok_long = np.all((sl[long_mask] > 0.0) & (sl[long_mask] < entry[long_mask]) & (entry[long_mask] < tp[long_mask])) if np.any(long_mask) else True
    ok_short = np.all((tp[short_mask] > 0.0) & (tp[short_mask] < entry[short_mask]) & (entry[short_mask] < sl[short_mask])) if np.any(short_mask) else True
    if ok_long and ok_short:
        return 1.0
    total = len(entry)
    n_ok = int(np.sum((sl[long_mask] > 0.0) & (sl[long_mask] < entry[long_mask]) & (entry[long_mask] < tp[long_mask]))) + int(
        np.sum((tp[short_mask] > 0.0) & (tp[short_mask] < entry[short_mask]) & (entry[short_mask] < sl[short_mask]))
    )
    return float(n_ok / max(total, 1))


class O4Model(BaseV2Model):
    """BaseV2Model wrapper for Model O4 (Combined verdict — multi-head MLP)."""

    model_id: str = "O4"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        resolved_cfg = copy.deepcopy(config) if config is not None else load_o4_config(tiny=False)
        super().__init__(resolved_cfg)
        geom = self.config.get("geometry", {})
        arch = self.config.get("architecture", {})
        scaler_cfg = self.config.get("scaler", {})

        self.net = O4MultiHeadMLP(
            hidden_dim=int(arch.get("hidden_dim", 128)),
            n_layers=int(arch.get("n_layers", 3)),
            head_hidden_dim=int(arch.get("head_hidden_dim", 64)),
            dropout=float(arch.get("dropout", 0.1)),
            init_head_weight_std=float(arch.get("init_head_weight_std", 1e-3)),
            tp_mult=float(geom.get("take_profit_daily_vol_mult", 2.8)),
            sl_mult=float(geom.get("stop_loss_daily_vol_mult", 1.4)),
            min_tp_vol=float(geom.get("min_tp_daily_vol_mult", 0.0)),
            min_sl_vol=float(geom.get("min_sl_daily_vol_mult", 0.0)),
            init_entry_mult=float(geom.get("init_entry_offset_daily_vol_mult", 0.05)),
            min_daily_vol=float(geom.get("min_daily_vol", 0.002)),
            max_daily_vol=float(geom.get("max_daily_vol", 0.20)),
            min_ref_price=float(geom.get("min_ref_price", 1e-6)),
            eps_vol=float(geom.get("eps_vol", 1e-3)),
            eps_entry_frac=float(geom.get("eps_entry_frac", 1e-5)),
            eps_tp_frac=float(geom.get("eps_tp_frac", 1e-4)),
            eps_sl_frac=float(geom.get("eps_sl_frac", 1e-4)),
            max_rel_distance=float(geom.get("max_rel_distance", 1.5)),
        )
        self.scaler = O4ScalerState.identity(
            clip_abs=float(scaler_cfg.get("clip_abs", 10.0)),
            eps=float(scaler_cfg.get("eps", 1e-6)),
            min_ref_price=float(geom.get("min_ref_price", 1e-6)),
        )
        self.trained_through: pd.Timestamp | None = None
        self.is_fitted: bool = False
        self.net.eval()

    def count_parameters(self, *, trainable_only: bool = True) -> int:
        return count_parameters(self.net, trainable_only=trainable_only)

    def validate_inputs(
        self,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        *,
        strict_required: bool = False,
    ) -> None:
        assert_strict_o4_wiring(score_inputs, raw_inputs, strict_required=strict_required)

    def _arrays_to_tensors(
        self,
        raw_values: np.ndarray,
        missing_flags: np.ndarray,
        direction_sign: np.ndarray,
        horizon_days: np.ndarray,
        *,
        device: torch.device,
    ) -> dict[str, Any]:
        scaled_v, eff_miss = self.scaler.transform(raw_values, missing_flags)
        derived = compute_derived_summary(raw_values, eff_miss)
        ref_price, est_daily_vol, ref_missing = resolve_ref_price_and_vol(
            raw_values, eff_miss, horizon_days=horizon_days, config=self.config
        )
        return {
            "scaled_values": torch.tensor(scaled_v, dtype=torch.float32, device=device),
            "missing_flags": torch.tensor(eff_miss, dtype=torch.float32, device=device),
            "derived_summary": torch.tensor(derived, dtype=torch.float32, device=device),
            "direction_sign": torch.tensor(direction_sign, dtype=torch.float32, device=device),
            "ref_price": torch.tensor(ref_price, dtype=torch.float64, device=device),
            "est_daily_vol": torch.tensor(est_daily_vol, dtype=torch.float32, device=device),
            "ref_missing": ref_missing,
            "eff_miss": eff_miss,
            "ref_price_np": ref_price,
            "est_daily_vol_np": est_daily_vol,
        }

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        safe_device_str = enforce_cpu_when_locked(device)
        torch_device = torch.device(safe_device_str)
        tr_cfg = self.config.get("smoke_training" if smoke else "training", {})
        loss_cfg = self.config.get("loss", {})
        scaler_cfg = self.config.get("scaler", {})
        geom = self.config.get("geometry", {})

        seed = int(tr_cfg.get("seed", 42))
        torch.manual_seed(seed)
        np.random.seed(seed)

        raw_values = np.asarray(dataset["raw_values"], dtype=np.float64)
        missing_flags = np.asarray(dataset["missing_flags"], dtype=np.float64)
        direction_sign = np.asarray(dataset["direction_sign"], dtype=np.float64)
        n_samples = int(raw_values.shape[0])
        if n_samples == 0:
            raise ValueError("Cannot train O4 on an empty dataset.")
        horizon_days = np.asarray(
            dataset.get("horizon_days", np.full((n_samples,), float(geom.get("default_horizon_days", 10.0)))),
            dtype=np.float64,
        )

        # Fit scaler strictly on training split only.
        self.scaler = O4ScalerState.fit(
            raw_values,
            missing_flags,
            clip_abs=float(scaler_cfg.get("clip_abs", 10.0)),
            eps=float(scaler_cfg.get("eps", 1e-6)),
            min_ref_price=float(geom.get("min_ref_price", 1e-6)),
        )

        use_pnl = ("future_log_high" in dataset) and ("target_tp_distance_frac" not in dataset)
        if use_pnl:
            fut_h = torch.tensor(np.asarray(dataset["future_log_high"], dtype=np.float32), device=torch_device)
            fut_l = torch.tensor(np.asarray(dataset["future_log_low"], dtype=np.float32), device=torch_device)
            fut_c = torch.tensor(np.asarray(dataset["future_log_close"], dtype=np.float32), device=torch_device)
            spread_bps = dataset.get("spread_bps", float(loss_cfg.get("default_spread_bps", 5.0)))
            spread_t: torch.Tensor | float = (
                torch.tensor(np.asarray(spread_bps, dtype=np.float32), device=torch_device)
                if isinstance(spread_bps, (list, tuple, np.ndarray))
                else float(spread_bps)
            )
            tgt_e = tgt_tp = tgt_sl = None
        else:
            tgt_e = torch.tensor(
                np.asarray(dataset["target_entry_offset_frac"], dtype=np.float32), device=torch_device
            )
            tgt_tp = torch.tensor(
                np.asarray(dataset["target_tp_distance_frac"], dtype=np.float32), device=torch_device
            )
            tgt_sl = torch.tensor(
                np.asarray(dataset["target_sl_distance_frac"], dtype=np.float32), device=torch_device
            )
            fut_h = fut_l = fut_c = None
            spread_t = float(loss_cfg.get("default_spread_bps", 5.0))

        tensors = self._arrays_to_tensors(
            raw_values, missing_flags, direction_sign, horizon_days, device=torch_device
        )

        self.net.to(torch_device)
        lr = float(tr_cfg.get("lr", 0.015 if smoke else 0.001))
        wd = float(tr_cfg.get("weight_decay", 0.0 if smoke else 1e-4))
        batch_size = max(1, min(int(tr_cfg.get("batch_size", 32)), n_samples))
        max_epochs = int(tr_cfg.get("max_epochs", 350 if smoke else 120))
        grad_clip = float(tr_cfg.get("grad_clip_norm", 1.0))
        miss_drop = float(tr_cfg.get("upstream_missing_dropout", 0.0))

        entry_w = float(loss_cfg.get("entry_weight", 1.0))
        tp_w = float(loss_cfg.get("tp_weight", 1.0))
        sl_w = float(loss_cfg.get("sl_weight", 1.0))
        pnl_temp = float(loss_cfg.get("pnl_temperature", 0.005))
        pnl_prior_w = float(loss_cfg.get("pnl_prior_weight", 0.05))
        tp_prior_m = float(geom.get("take_profit_daily_vol_mult", 2.8))
        sl_prior_m = float(geom.get("stop_loss_daily_vol_mult", 1.4))

        def _compute_loss(idx_t: torch.Tensor | None, *, apply_drop: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            sv = tensors["scaled_values"] if idx_t is None else tensors["scaled_values"][idx_t]
            mf = tensors["missing_flags"] if idx_t is None else tensors["missing_flags"][idx_t]
            dv = tensors["derived_summary"] if idx_t is None else tensors["derived_summary"][idx_t]
            ds = tensors["direction_sign"] if idx_t is None else tensors["direction_sign"][idx_t]
            rp = tensors["ref_price"] if idx_t is None else tensors["ref_price"][idx_t]
            ev = tensors["est_daily_vol"] if idx_t is None else tensors["est_daily_vol"][idx_t]
            if apply_drop and miss_drop > 0.0:
                drop_mask = (torch.rand((sv.shape[0], len(O4_UPSTREAM_MODELS)), device=sv.device) < miss_drop)
                mf = mf.clone()
                for b_i, mid in enumerate(O4_UPSTREAM_MODELS):
                    sl = O4_BRANCH_SLICES[mid]
                    mf[:, sl] = torch.where(
                        drop_mask[:, b_i : b_i + 1],
                        torch.ones_like(mf[:, sl]),
                        mf[:, sl],
                    )
            out = self.net(
                scaled_values=sv,
                missing_flags=mf,
                derived_summary=dv,
                direction_sign=ds,
                ref_price=rp,
                est_daily_vol=ev,
            )
            if use_pnl:
                fh = fut_h if idx_t is None else fut_h[idx_t]
                fl = fut_l if idx_t is None else fut_l[idx_t]
                fc = fut_c if idx_t is None else fut_c[idx_t]
                sp = spread_t[idx_t] if (idx_t is not None and isinstance(spread_t, torch.Tensor)) else spread_t
                loss_val = compute_pnl_surrogate_loss(
                    out,
                    future_log_high=fh,
                    future_log_low=fl,
                    future_log_close=fc,
                    direction_sign=ds,
                    est_daily_vol=ev,
                    spread_bps=sp,
                    temperature=pnl_temp,
                    prior_weight=pnl_prior_w,
                    tp_prior_mult=tp_prior_m,
                    sl_prior_mult=sl_prior_m,
                )
            else:
                te = tgt_e if idx_t is None else tgt_e[idx_t]
                tt = tgt_tp if idx_t is None else tgt_tp[idx_t]
                ts = tgt_sl if idx_t is None else tgt_sl[idx_t]
                loss_val = compute_distance_loss(
                    out,
                    target_d_entry=te,
                    target_d_tp=tt,
                    target_d_sl=ts,
                    entry_weight=entry_w,
                    tp_weight=tp_w,
                    sl_weight=sl_w,
                )
            return loss_val, out

        self.net.eval()
        with torch.no_grad():
            init_loss_t, _ = _compute_loss(None, apply_drop=False)
            initial_loss = float(init_loss_t.item())

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=wd)
        self.net.train()
        for _epoch in range(max_epochs):
            perm = torch.randperm(n_samples, device=torch_device)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss, _ = _compute_loss(idx, apply_drop=True)
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), grad_clip)
                optimizer.step()

        self.net.eval()
        with torch.no_grad():
            final_loss_t, final_out = _compute_loss(None, apply_drop=False)
            final_loss = float(final_loss_t.item())

            entry_np = final_out["entry_price"].cpu().numpy()
            tp_np = final_out["take_profit_price"].cpu().numpy()
            sl_np = final_out["stop_loss_price"].cpu().numpy()
            order_valid_rate = _check_ordering(entry_np, tp_np, sl_np, direction_sign)

            r2_log_dist = float("nan")
            if not use_pnl:
                pred_log = np.stack(
                    [
                        np.log(final_out["entry_offset_frac"].cpu().numpy().clip(min=1e-6)),
                        np.log(final_out["tp_distance_frac"].cpu().numpy().clip(min=1e-6)),
                        np.log(final_out["sl_distance_frac"].cpu().numpy().clip(min=1e-6)),
                    ],
                    axis=1,
                )
                true_log = np.stack(
                    [
                        np.log(tgt_e.cpu().numpy().clip(min=1e-6)),
                        np.log(tgt_tp.cpu().numpy().clip(min=1e-6)),
                        np.log(tgt_sl.cpu().numpy().clip(min=1e-6)),
                    ],
                    axis=1,
                )
                ss_res = float(np.sum((pred_log - true_log) ** 2))
                ss_tot = float(np.sum((true_log - np.mean(true_log, axis=0, keepdims=True)) ** 2))
                r2_log_dist = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

        # Ensure model rests on CPU when locked.
        if torch_device.type != "cpu":
            self.net.to("cpu")

        if "trained_through" in dataset and dataset["trained_through"] is not None:
            self.trained_through = _to_utc_ts(dataset["trained_through"])
        self.is_fitted = True

        return {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "loss_ratio": float(final_loss / max(abs(initial_loss), 1e-12)),
            "r2_log_dist": float(r2_log_dist),
            "order_valid_rate": float(order_valid_rate),
            "n_params": float(self.count_parameters()),
            "loss_mode_pnl": 1.0 if use_pnl else 0.0,
        }

    def predict_levels(
        self,
        *,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None = None,
        run_time: pd.Timestamp | str | None = None,
        asset_id: str | None = None,
        direction: str | float | int | None = None,
        horizon_days: float | None = None,
    ) -> dict[str, Any]:
        """Predict strictly ordered (entry_price, take_profit_price, stop_loss_price) + diagnostics."""
        self.validate_inputs(score_inputs, raw_inputs, strict_required=False)
        if run_time is not None:
            _check_no_future_score_rows(score_inputs, _to_utc_ts(run_time))

        parsed = parse_score_inputs_to_arrays(
            score_inputs,
            asset_id=asset_id,
            direction=direction,
            horizon_days=horizon_days,
            config=self.config,
            raw_inputs=raw_inputs,
        )
        device = next(self.net.parameters()).device
        tensors = self._arrays_to_tensors(
            parsed["raw_values"],
            parsed["missing_flags"],
            parsed["direction_sign"],
            parsed["horizon_days"],
            device=device,
        )
        self.net.eval()
        with torch.no_grad():
            out = self.net(
                scaled_values=tensors["scaled_values"],
                missing_flags=tensors["missing_flags"],
                derived_summary=tensors["derived_summary"],
                direction_sign=tensors["direction_sign"],
                ref_price=tensors["ref_price"],
                est_daily_vol=tensors["est_daily_vol"],
            )

        entry = out["entry_price"].cpu().numpy()
        tp = out["take_profit_price"].cpu().numpy()
        sl = out["stop_loss_price"].cpu().numpy()
        sign = parsed["direction_sign"]
        eff_miss = tensors["eff_miss"]
        all_up_missing = (eff_miss.mean(axis=1) >= 0.999).astype(np.int8)
        # Missing flag = 1 whenever O2 price anchor is unavailable or all upstream branches skipped.
        out_missing = np.maximum(tensors["ref_missing"], all_up_missing).astype(np.int8)

        return {
            "entry_price": entry,
            "take_profit_price": tp,
            "stop_loss_price": sl,
            "entry_offset_frac": out["entry_offset_frac"].cpu().numpy(),
            "tp_distance_frac": out["tp_distance_frac"].cpu().numpy(),
            "sl_distance_frac": out["sl_distance_frac"].cpu().numpy(),
            "entry_offset_vol": out["entry_offset_vol"].cpu().numpy(),
            "tp_distance_vol": out["tp_distance_vol"].cpu().numpy(),
            "sl_distance_vol": out["sl_distance_vol"].cpu().numpy(),
            "direction_sign": sign,
            "ref_price": tensors["ref_price_np"],
            "est_daily_vol": tensors["est_daily_vol_np"],
            "missing_flag": out_missing,
            "order_valid_rate": _check_ordering(entry, tp, sl, sign),
        }

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        asset_id: str = "UNKNOWN",
        direction: str | float | int | None = None,
        horizon_days: float | None = None,
    ) -> pd.DataFrame:
        """Return strictly valid SCORES_SCHEMA DataFrame with 3 O4 output rows."""
        rt = _to_utc_ts(run_time)
        is_live = str(fold_id).lower() == "live"
        if trained_through is not None:
            tt = _to_utc_ts(trained_through)
        elif self.trained_through is not None:
            tt = _to_utc_ts(self.trained_through)
        elif is_live:
            tt = rt
        else:
            raise ValueError(f"trained_through is required for non-live fold_id='{fold_id}'.")

        levels = self.predict_levels(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            run_time=rt,
            asset_id=asset_id,
            direction=direction,
            horizon_days=horizon_days,
        )
        if levels["entry_price"].shape[0] != 1:
            raise ValueError(
                f"predict() expects single-asset inputs (batch=1), got batch={levels['entry_price'].shape[0]}. "
                "Use predict_levels() for batched inference."
            )

        mf = int(levels["missing_flag"][0])
        values = (
            float(levels["entry_price"][0]),
            float(levels["take_profit_price"][0]),
            float(levels["stop_loss_price"][0]),
        )
        rows = [
            {
                "run_time": rt,
                "model_id": self.model_id,
                "output_name": out_name,
                "asset_id": str(asset_id),
                "value": val,
                "missing_flag": np.int8(mf),
                "fold_id": str(fold_id),
                "trained_through": tt,
            }
            for out_name, val in zip(O4_OUTPUT_NAMES, values, strict=True)
        ]
        df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        validate_scores(df, enforce_oof_gap=True, allow_live=is_live)
        return df

    def save(self, path: Path | str) -> Path:
        """Persist O4 weights, config, and train-only scaler state to disk."""
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        cpu_state = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
        torch.save(cpu_state, out_dir / "weights.pt")
        meta = {
            "schema_version": 1,
            "model_id": self.model_id,
            "config": self.config,
            "scaler_state": self.scaler.to_dict(),
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
            "is_fitted": bool(self.is_fitted),
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: Path | str) -> "O4Model":
        """Reload O4Model identically on CPU from a saved directory."""
        in_dir = Path(path)
        meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        if str(meta.get("model_id")) != "O4":
            raise ValueError(f"Expected saved model_id='O4', got {meta.get('model_id')!r}.")
        model = cls(config=meta["config"])
        model.scaler = O4ScalerState.from_dict(meta["scaler_state"])
        tt_raw = meta.get("trained_through")
        model.trained_through = _to_utc_ts(tt_raw) if tt_raw is not None else None
        model.is_fitted = bool(meta.get("is_fitted", False))
        state = torch.load(in_dir / "weights.pt", map_location="cpu", weights_only=True)
        model.net.load_state_dict(state)
        model.net.eval()
        return model
