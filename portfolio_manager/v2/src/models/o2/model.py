"""Model O2: Order book tracker — Dual-mode discrete-time fill-probability survival model.

Architecture highlights:
  - Dual input encoders for both data regimes required by PLAN.md:
      1. ``full_depth`` (L2 multi-level order book, levels 0..4: depth imbalance, slopes,
         weighted mid, queue depth, temporal drift).
      2. ``top_of_book`` (L1 best bid/ask only: spread bps, size imbalance, microprice,
         temporal drift, mid volatility).
  - Upstream score fusion over all 10 models in WIRING_TABLE["O2"] (F1, O1, N3, N4, P1-P5, X1)
    with learned per-slot missing values + 0/1 flags.
  - Monotone discrete-time hazard / survival head:
      * ``logit(lambda_{0, k}) = eta_base(h, k)``
      * ``logit(lambda_{m, k}) = logit(lambda_{m-1, k}) - softplus(delta_{m, k})``
    Strictly guarantees ``P(fill <= t | offset_m) >= P(fill <= t | offset_{m+1})`` across every
    time horizon and every input (including missing/extreme states).
  - Optimal limit price rule maximizing ``P(fill | offset) * price_savings(offset)``.
"""

from __future__ import annotations

import json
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
from contracts.validators import _to_utc_ts
from src.lock import enforce_cpu_when_locked
from src.models.o2.dataset import (
    L1_FEAT_DIM,
    L2_FEAT_DIM,
    O2_SCORE_SLOTS,
    O2Dataset,
    O2FeatureScaler,
    extract_o2_score_arrays,
    load_o2_config,
    normalize_o2_order_book_input,
)


def count_parameters(module: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch module."""
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def discrete_time_survival_loss(
    hazard_logits: torch.Tensor,
    fill_probs: torch.Tensor,
    event_bucket: torch.Tensor,
    event_filled: torch.Tensor,
    label_mask: torch.Tensor | None = None,
    *,
    brier_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact right-censored discrete-time survival NLL and final-horizon Brier score.

    Args:
        hazard_logits: [B, M, K]
        fill_probs:    [B, M, K] cumulative fill probabilities F(t_k | offset_m)
        event_bucket:  [B, M] int64 bucket index of fill or right-censoring in [0, K-1]
        event_filled:  [B, M] float32 (1.0 if filled at event_bucket, 0.0 if censored)
        label_mask:    [B, M] float32 optional validity mask
    """
    _, _, n_buckets = hazard_logits.shape
    buckets = torch.arange(n_buckets, device=hazard_logits.device).view(1, 1, n_buckets)
    eb = event_bucket.clamp(min=0, max=n_buckets - 1).unsqueeze(-1)
    ef = event_filled.clamp(min=0.0, max=1.0).unsqueeze(-1)

    at_risk = (buckets <= eb).to(hazard_logits.dtype)
    y_haz = ef * (buckets == eb).to(hazard_logits.dtype)
    if label_mask is not None:
        lm = (torch.isfinite(label_mask) & (label_mask > 0.5)).to(hazard_logits.dtype).unsqueeze(-1)
    else:
        lm = torch.ones_like(eb, dtype=hazard_logits.dtype)

    weights = at_risk * lm
    bce = F.binary_cross_entropy_with_logits(hazard_logits, y_haz, reduction="none")
    denom = weights.sum().clamp(min=1.0)
    nll = (bce * weights).sum() / denom

    lm_final = lm.squeeze(-1)
    brier_denom = lm_final.sum().clamp(min=1.0)
    brier = (((fill_probs[:, :, -1] - event_filled.clamp(0.0, 1.0)).pow(2)) * lm_final).sum() / brier_denom

    total = nll + brier_weight * brier
    return total, nll, brier


class O2Network(nn.Module):
    """Dual-mode order book encoder + upstream score fusion + monotone hazard survival head."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        arch = config["active_architecture"] if "active_architecture" in config else config["architecture"]
        ob_cfg = config["order_book"]
        surv_cfg = config["survival"]

        self.l2_dim = int(ob_cfg.get("l2_feat_dim", L2_FEAT_DIM))
        self.l1_dim = int(ob_cfg.get("l1_feat_dim", L1_FEAT_DIM))
        self.n_slots = len(O2_SCORE_SLOTS)
        self.n_offsets = len(surv_cfg["offset_grid_bps"])
        self.n_buckets = len(surv_cfg["time_bucket_edges_sec"])

        ob_hidden = int(arch["ob_hidden_dim"])
        score_hidden = int(arch["score_hidden_dim"])
        trunk_hidden = int(arch["trunk_hidden_dim"])
        n_trunk_layers = int(arch.get("n_trunk_layers", 2))
        dropout = float(arch["dropout"])

        self.l2_encoder = nn.Sequential(
            nn.Linear(self.l2_dim, ob_hidden),
            nn.LayerNorm(ob_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ob_hidden, ob_hidden),
            nn.LayerNorm(ob_hidden),
            nn.GELU(),
        )
        self.l1_encoder = nn.Sequential(
            nn.Linear(self.l1_dim, ob_hidden),
            nn.LayerNorm(ob_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ob_hidden, ob_hidden),
            nn.LayerNorm(ob_hidden),
            nn.GELU(),
        )
        self.ob_missing_emb = nn.Parameter(torch.zeros(1, ob_hidden))

        # Learned missing values + binary flags for all 13 upstream score slots.
        self.score_missing_values = nn.Parameter(torch.zeros(self.n_slots))
        self.score_encoder = nn.Sequential(
            nn.Linear(2 * self.n_slots, score_hidden),
            nn.LayerNorm(score_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Fusion trunk: [ob_h, score_h, is_full_depth, ob_missing_flag, side_sign]
        in_trunk = ob_hidden + score_hidden + 3
        trunk_layers: list[nn.Module] = []
        prev_d = in_trunk
        for _ in range(max(1, n_trunk_layers)):
            trunk_layers.extend(
                [
                    nn.Linear(prev_d, trunk_hidden),
                    nn.LayerNorm(trunk_hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_d = trunk_hidden
        self.trunk = nn.Sequential(*trunk_layers)

        # Monotone survival head: base logits for most aggressive offset + non-negative decrements.
        self.base_hazard_head = nn.Linear(trunk_hidden, self.n_buckets)
        self.decrement_head = nn.Linear(trunk_hidden, (self.n_offsets - 1) * self.n_buckets)

    def _sanitize_scores(
        self, score_values: torch.Tensor, score_flags: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        finite = torch.isfinite(score_values)
        flag_clean = torch.where(
            torch.isfinite(score_flags) & (score_flags > 0.5),
            torch.ones_like(score_flags),
            torch.zeros_like(score_flags),
        )
        eff_flag = torch.where(finite, flag_clean, torch.ones_like(flag_clean))
        safe_val = torch.nan_to_num(score_values, nan=0.0, posinf=0.0, neginf=0.0)
        missing_exp = self.score_missing_values.view(1, -1).expand_as(safe_val)
        eff_val = torch.where(eff_flag > 0.5, missing_exp, safe_val)
        return eff_val, eff_flag

    def forward(
        self,
        *,
        l2_features: torch.Tensor,
        l1_features: torch.Tensor,
        is_full_depth: torch.Tensor,
        ob_missing_flag: torch.Tensor,
        side: torch.Tensor,
        score_values: torch.Tensor,
        score_flags: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (hazard_logits [B, M, K], survival [B, M, K], fill_probs [B, M, K])."""
        l2_safe = torch.nan_to_num(l2_features, nan=0.0, posinf=0.0, neginf=0.0)
        l1_safe = torch.nan_to_num(l1_features, nan=0.0, posinf=0.0, neginf=0.0)
        fd_flag = torch.where(
            torch.isfinite(is_full_depth) & (is_full_depth > 0.5),
            torch.ones_like(is_full_depth),
            torch.zeros_like(is_full_depth),
        ).view(-1, 1)
        miss_flag = torch.where(
            torch.isfinite(ob_missing_flag) & (ob_missing_flag > 0.5),
            torch.ones_like(ob_missing_flag),
            torch.zeros_like(ob_missing_flag),
        ).view(-1, 1)
        side_safe = torch.where(
            torch.isfinite(side) & (side >= 0.0),
            torch.ones_like(side),
            -torch.ones_like(side),
        ).view(-1, 1)

        h_l2 = self.l2_encoder(l2_safe)
        h_l1 = self.l1_encoder(l1_safe)
        ob_h = torch.where(fd_flag > 0.5, h_l2, h_l1)
        ob_h = torch.where(miss_flag > 0.5, self.ob_missing_emb.expand_as(ob_h), ob_h)

        eff_sv, eff_sf = self._sanitize_scores(score_values, score_flags)
        score_h = self.score_encoder(torch.cat([eff_sv, eff_sf], dim=-1))

        trunk_h = self.trunk(torch.cat([ob_h, score_h, fd_flag, miss_flag, side_safe], dim=-1))

        bsz = trunk_h.shape[0]
        base_logits = self.base_hazard_head(trunk_h)  # [B, K]
        raw_dec = self.decrement_head(trunk_h).view(bsz, self.n_offsets - 1, self.n_buckets)
        step_dec = F.softplus(raw_dec)  # Strictly >= 0
        zeros = torch.zeros((bsz, 1, self.n_buckets), dtype=base_logits.dtype, device=base_logits.device)
        cum_dec = torch.cat([zeros, torch.cumsum(step_dec, dim=1)], dim=1)
        hazard_logits = base_logits.unsqueeze(1) - cum_dec  # Non-increasing across offset axis

        hazards = torch.sigmoid(hazard_logits).clamp(min=1e-7, max=1.0 - 1e-7)
        survival = torch.cumprod(1.0 - hazards, dim=-1)
        fill_probs = (1.0 - survival).clamp(min=0.0, max=1.0)
        return hazard_logits, survival, fill_probs


class O2Model(BaseV2Model):
    """Contract-compliant wrapper around O2Network (model_id='O2')."""

    model_id = "O2"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        tiny: bool = False,
        scaler: O2FeatureScaler | None = None,
        trained_through: pd.Timestamp | None = None,
    ) -> None:
        resolved = dict(config) if config is not None else load_o2_config(tiny=tiny)
        if "active_architecture" not in resolved:
            key = "tiny_architecture" if tiny else "architecture"
            resolved["active_architecture"] = dict(resolved[key])
        if "active_training" not in resolved:
            key = "smoke_training" if tiny else "training"
            resolved["active_training"] = dict(resolved[key])
        super().__init__(resolved)

        self.offset_grid_bps = np.asarray(self.config["survival"]["offset_grid_bps"], dtype=np.float64)
        self.time_bucket_edges_sec = np.asarray(self.config["survival"]["time_bucket_edges_sec"], dtype=np.float64)
        self.decision_bucket_idx = int(self.config["survival"].get("decision_bucket_idx", -1))
        self.savings_ref = str(self.config["survival"].get("savings_ref", "spread")).lower()
        self.fallback_mid_price = float(self.config["order_book"].get("fallback_mid_price", 1.0))
        self.min_limit_price = float(self.config["order_book"].get("min_limit_price", 1e-6))

        self.network = O2Network(self.config)
        self.scaler: O2FeatureScaler | None = scaler
        self.trained_through: pd.Timestamp | None = (
            _to_utc_ts(trained_through) if trained_through is not None else None
        )

    @property
    def n_parameters(self) -> int:
        return count_parameters(self.network)

    def _prepare_arrays(
        self,
        *,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        asset_ids: list[str] | None = None,
        run_times: list[pd.Timestamp] | None = None,
        mode: str | None = None,
        sides: list[str] | np.ndarray | None = None,
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        self.validate_inputs(score_inputs, raw_inputs, strict_required=True)
        assert score_inputs is not None and raw_inputs is not None

        ob_dict = normalize_o2_order_book_input(
            raw_inputs["recent_order_book"],
            config=self.config,
            asset_ids=asset_ids,
            run_times=run_times,
            mode=mode,
            sides=sides,
        )
        bsz = int(ob_dict["l2_features"].shape[0])
        sv, sf = extract_o2_score_arrays(
            score_inputs,
            batch_size=bsz,
            asset_ids=ob_dict["asset_ids"],
            run_times=run_times,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        return ob_dict, sv, sf

    def _fit_impl(self, dataset: dict[str, Any], *, device: str, smoke: bool) -> dict[str, float]:
        targets = dataset.get("targets")
        if not isinstance(targets, dict) or "event_bucket" not in targets or "event_filled" not in targets:
            raise ValueError("O2 training dataset must include targets={'event_bucket', 'event_filled'}.")

        if smoke:
            device = enforce_cpu_when_locked("cpu")
        torch_device = torch.device(device)
        self.network.to(torch_device)

        train_cfg = dict(self.config["active_training"])
        _set_seed(int(train_cfg.get("seed", 42)))

        run_times = dataset.get("run_times")
        ob_dict, sv, sf = self._prepare_arrays(
            score_inputs=dataset.get("score_inputs"),
            raw_inputs=dataset.get("raw_inputs"),
            asset_ids=dataset.get("asset_ids"),
            run_times=run_times,
            enforce_oof_gap=not smoke,
            allow_live=False,
        )

        event_bucket = np.asarray(targets["event_bucket"], dtype=np.int64)
        event_filled = np.asarray(targets["event_filled"], dtype=np.float32)
        if "label_mask" in targets and targets["label_mask"] is not None:
            label_mask = np.asarray(targets["label_mask"], dtype=np.float32)
        else:
            label_mask = np.ones_like(event_filled, dtype=np.float32)

        scaler_cfg = self.config["scaler"]
        self.scaler = O2FeatureScaler.fit(
            l2_features=ob_dict["l2_features"],
            l1_features=ob_dict["l1_features"],
            is_full_depth=ob_dict["is_full_depth"],
            ob_missing_flag=ob_dict["ob_missing_flag"],
            clip_abs=float(scaler_cfg.get("clip_abs", 10.0)),
            eps=float(scaler_cfg.get("eps", 1e-6)),
        )
        l2_scaled, l1_scaled = self.scaler.transform(ob_dict["l2_features"], ob_dict["l1_features"])

        if run_times:
            self.trained_through = max(_to_utc_ts(ts) for ts in run_times)

        ds = O2Dataset(
            l2_features=l2_scaled,
            l1_features=l1_scaled,
            is_full_depth=ob_dict["is_full_depth"],
            ob_missing_flag=ob_dict["ob_missing_flag"],
            sides=ob_dict["sides"],
            score_values=sv,
            score_flags=sf,
            event_bucket=event_bucket,
            event_filled=event_filled,
            label_mask=label_mask,
        )
        bs = max(1, min(int(train_cfg["batch_size"]), len(ds)))
        loader = DataLoader(ds, batch_size=bs, shuffle=True)

        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        )
        epochs = int(train_cfg["epochs"])
        grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
        brier_weight = float(train_cfg.get("brier_weight", 0.0))
        up_drop = float(train_cfg.get("upstream_missing_dropout", 0.0))
        mode_drop = float(train_cfg.get("mode_dropout_to_l1", 0.0))

        initial_nll = float("nan")
        final_nll = float("nan")
        initial_brier = float("nan")
        final_brier = float("nan")

        self.network.train()
        for epoch in range(epochs):
            ep_nll: list[float] = []
            ep_brier: list[float] = []
            for batch in loader:
                b_l2 = batch["l2_features"].to(torch_device)
                b_l1 = batch["l1_features"].to(torch_device)
                b_fd = batch["is_full_depth"].to(torch_device)
                b_miss = batch["ob_missing_flag"].to(torch_device)
                b_side = batch["side"].to(torch_device)
                b_sv = batch["score_values"].to(torch_device)
                b_sf = batch["score_flags"].to(torch_device)
                b_eb = batch["event_bucket"].to(torch_device)
                b_ef = batch["event_filled"].to(torch_device)
                b_lm = batch["label_mask"].to(torch_device)

                if up_drop > 0.0:
                    b_sf = torch.maximum(b_sf, (torch.rand_like(b_sf) < up_drop).to(b_sf.dtype))
                if mode_drop > 0.0:
                    drop_mask = (torch.rand_like(b_fd) < mode_drop).to(b_fd.dtype)
                    b_fd = b_fd * (1.0 - drop_mask)

                optimizer.zero_grad(set_to_none=True)
                haz_logits, _, fill_probs = self.network(
                    l2_features=b_l2,
                    l1_features=b_l1,
                    is_full_depth=b_fd,
                    ob_missing_flag=b_miss,
                    side=b_side,
                    score_values=b_sv,
                    score_flags=b_sf,
                )
                total_loss, nll, brier = discrete_time_survival_loss(
                    haz_logits, fill_probs, b_eb, b_ef, b_lm, brier_weight=brier_weight
                )
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=grad_clip)
                optimizer.step()
                ep_nll.append(float(nll.detach().cpu().item()))
                ep_brier.append(float(brier.detach().cpu().item()))

            if ep_nll:
                m_nll = float(np.mean(ep_nll))
                m_brier = float(np.mean(ep_brier))
                if epoch == 0:
                    initial_nll = m_nll
                    initial_brier = m_brier
                final_nll = m_nll
                final_brier = m_brier

        # Exact end-of-fit evaluation in eval mode
        self.network.eval()
        with torch.no_grad():
            haz_logits, _, fill_probs = self.network(
                l2_features=torch.from_numpy(l2_scaled).to(torch_device),
                l1_features=torch.from_numpy(l1_scaled).to(torch_device),
                is_full_depth=torch.from_numpy(ob_dict["is_full_depth"]).to(torch_device),
                ob_missing_flag=torch.from_numpy(ob_dict["ob_missing_flag"]).to(torch_device),
                side=torch.from_numpy(ob_dict["sides"]).to(torch_device),
                score_values=torch.from_numpy(sv).to(torch_device),
                score_flags=torch.from_numpy(sf).to(torch_device),
            )
            _, eval_nll, eval_brier = discrete_time_survival_loss(
                haz_logits,
                fill_probs,
                torch.from_numpy(event_bucket).to(torch_device),
                torch.from_numpy(event_filled).to(torch_device),
                torch.from_numpy(label_mask).to(torch_device),
                brier_weight=0.0,
            )

        return {
            "initial_loss": initial_nll,
            "final_loss": float(eval_nll.cpu().item()),
            "initial_nll": initial_nll,
            "final_nll": float(eval_nll.cpu().item()),
            "initial_brier": initial_brier,
            "final_brier": float(eval_brier.cpu().item()),
            "epoch_last_nll": final_nll,
            "epoch_last_brier": final_brier,
            "n_params": float(self.n_parameters),
            "epochs": float(epochs),
        }

    def _select_optimal_limits(
        self,
        *,
        fill_probs_np: np.ndarray,
        mid_prices: np.ndarray,
        half_spread_bps: np.ndarray,
        sides: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Choose optimal limit price maximizing ``P(fill | offset) * price_savings(offset)``."""
        p_fill_h = fill_probs_np[:, :, self.decision_bucket_idx]  # [B, M]
        if self.savings_ref == "spread":
            savings_bps = np.maximum(0.0, self.offset_grid_bps[None, :] + half_spread_bps[:, None])
        else:
            savings_bps = np.maximum(0.0, self.offset_grid_bps[None, :])

        expected_utility = p_fill_h * savings_bps
        best_idx = np.argmax(expected_utility, axis=-1)
        bsz = p_fill_h.shape[0]
        rows = np.arange(bsz)
        fill_prob_best = np.clip(p_fill_h[rows, best_idx], 0.0, 1.0)
        best_offsets_bps = self.offset_grid_bps[best_idx]

        safe_mid = np.where(
            np.isfinite(mid_prices) & (mid_prices > self.min_limit_price),
            mid_prices,
            max(self.fallback_mid_price, self.min_limit_price),
        )
        side_sign = np.where(sides >= 0.0, 1.0, -1.0)
        # Buy: mid * (1 - offset_bps * 1e-4); Sell: mid * (1 + offset_bps * 1e-4)
        opt_price = safe_mid * (1.0 - side_sign * best_offsets_bps * 1e-4)
        opt_price = np.maximum(opt_price, self.min_limit_price)
        return fill_prob_best, opt_price, best_idx, expected_utility

    def predict_curve(
        self,
        *,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        asset_ids: list[str] | None = None,
        run_times: list[pd.Timestamp] | None = None,
        mode: str | None = None,
        sides: list[str] | np.ndarray | None = None,
        device: str = "cpu",
        enforce_oof_gap: bool = False,
        allow_live: bool = True,
    ) -> dict[str, Any]:
        """Return full survival curve, fill probabilities, utility grid, and best limit decision."""
        safe_device = enforce_cpu_when_locked(device)
        ob_dict, sv, sf = self._prepare_arrays(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            asset_ids=asset_ids,
            run_times=run_times,
            mode=mode,
            sides=sides,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=allow_live,
        )
        if self.scaler is not None:
            l2_s, l1_s = self.scaler.transform(ob_dict["l2_features"], ob_dict["l1_features"])
        else:
            l2_s = np.nan_to_num(ob_dict["l2_features"], nan=0.0, posinf=0.0, neginf=0.0)
            l1_s = np.nan_to_num(ob_dict["l1_features"], nan=0.0, posinf=0.0, neginf=0.0)

        torch_device = torch.device(safe_device)
        self.network.to(torch_device).eval()
        with torch.no_grad():
            _, survival_t, fill_probs_t = self.network(
                l2_features=torch.from_numpy(l2_s).to(torch_device),
                l1_features=torch.from_numpy(l1_s).to(torch_device),
                is_full_depth=torch.from_numpy(ob_dict["is_full_depth"]).to(torch_device),
                ob_missing_flag=torch.from_numpy(ob_dict["ob_missing_flag"]).to(torch_device),
                side=torch.from_numpy(ob_dict["sides"]).to(torch_device),
                score_values=torch.from_numpy(sv).to(torch_device),
                score_flags=torch.from_numpy(sf).to(torch_device),
            )
            survival_np = survival_t.cpu().numpy().astype(np.float64)
            fill_probs_np = fill_probs_t.cpu().numpy().astype(np.float64)

        fill_prob_best, opt_price, best_idx, expected_utility = self._select_optimal_limits(
            fill_probs_np=fill_probs_np,
            mid_prices=ob_dict["mid_prices"].astype(np.float64),
            half_spread_bps=ob_dict["half_spread_bps"].astype(np.float64),
            sides=ob_dict["sides"].astype(np.float64),
        )
        return {
            "asset_ids": ob_dict["asset_ids"],
            "is_full_depth": ob_dict["is_full_depth"],
            "ob_missing_flag": ob_dict["ob_missing_flag"],
            "offset_grid_bps": self.offset_grid_bps.copy(),
            "time_bucket_edges_sec": self.time_bucket_edges_sec.copy(),
            "survival": survival_np,
            "fill_probs": fill_probs_np,
            "expected_utility": expected_utility,
            "best_offset_idx": best_idx,
            "fill_prob_best": fill_prob_best,
            "optimal_limit_price": opt_price,
        }

    def predict(
        self,
        *,
        run_time: pd.Timestamp,
        score_inputs: dict[str, Any] | None,
        raw_inputs: dict[str, Any] | None,
        fold_id: str = "live",
        trained_through: pd.Timestamp | None = None,
        asset_ids: list[str] | None = None,
        mode: str | None = None,
        sides: list[str] | np.ndarray | None = None,
        device: str = "cpu",
    ) -> pd.DataFrame:
        """Return fill_prob_best and optimal_limit_price conforming strictly to SCORES_SCHEMA."""
        rt = _to_utc_ts(run_time)
        is_live = str(fold_id).lower() == "live"
        res = self.predict_curve(
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            asset_ids=asset_ids,
            run_times=[rt] * len(asset_ids) if asset_ids is not None else [rt],
            mode=mode,
            sides=sides,
            device=device,
            enforce_oof_gap=not is_live,
            allow_live=is_live,
        )
        tt = (
            _to_utc_ts(trained_through)
            if trained_through is not None
            else (self.trained_through if self.trained_through is not None else rt)
        )

        rows: list[dict[str, Any]] = []
        for i, aid in enumerate(res["asset_ids"]):
            mflag = 1 if float(res["ob_missing_flag"][i]) > 0.5 else 0
            opt_px = float(res["optimal_limit_price"][i])
            if mflag == 1 and not (np.isfinite(opt_px) and opt_px > 0.0):
                opt_px = float(max(self.fallback_mid_price, self.min_limit_price))
            fp = float(np.clip(res["fill_prob_best"][i], 0.0, 1.0))
            for out_name, val in (("fill_prob_best", fp), ("optimal_limit_price", opt_px)):
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": self.model_id,
                        "output_name": out_name,
                        "asset_id": str(aid),
                        "value": val,
                        "missing_flag": mflag,
                        "fold_id": str(fold_id),
                        "trained_through": tt,
                    }
                )
        df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        df["missing_flag"] = df["missing_flag"].astype("int8")
        return self.format_scores_df(df, enforce_oof_gap=(not is_live))

    def save(self, path: Path | str) -> Path:
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(self.config, indent=2), encoding="utf-8")
        torch.save(self.network.state_dict(), out_dir / "weights.pt")
        if self.scaler is not None:
            self.scaler.save(out_dir / "scaler.json")
        meta = {
            "model_id": self.model_id,
            "n_parameters": self.n_parameters,
            "trained_through": self.trained_through.isoformat() if self.trained_through is not None else None,
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: Path | str) -> "O2Model":
        in_dir = Path(path)
        cfg = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
        scaler_path = in_dir / "scaler.json"
        scaler = O2FeatureScaler.load(scaler_path) if scaler_path.is_file() else None
        meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        tt = pd.Timestamp(meta["trained_through"]) if meta.get("trained_through") else None
        model = cls(config=cfg, scaler=scaler, trained_through=tt)
        state = torch.load(in_dir / "weights.pt", map_location="cpu", weights_only=True)
        model.network.load_state_dict(state, strict=True)
        model.network.eval()
        return model
