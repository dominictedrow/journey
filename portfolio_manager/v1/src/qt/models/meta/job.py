"""Phase 10a Meta Learner walk-forward trainer, isotonic calibrator, live runner, and CLI.

Usage:
    python -m qt.models.meta.job --fit
    python -m qt.models.meta.job --fit --drop-slot polymarket
    python -m qt.models.meta.job --fit --compact
    python -m qt.models.meta.job --score --version 1 --run-id live_1 --asof 2026-01-15T23:30:00Z
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import torch
from scipy.stats import spearmanr
from torch import nn

from qt.common.config import MetaModelCfg, ModelSettings, Settings
from qt.common.paths import REPO_ROOT
from qt.models import registry
from qt.models.meta.calibrate import (
    DEFAULT_CALIBRATION_EPS,
    DEFAULT_PLATT_L2,
    CalibrationMethod,
    MetaCalibrator,
    compute_calibration_ece,
)
from qt.models.meta.data import (
    DIGEST_LOOKBACK_DAYS,
    N_ASSET_CLASSES,
    REGIME_QUADRANTS,
    VOTE_FEATURES_PER_MARKET,
    MetaDayDataset,
    MetaDaySample,
    MetaScaler,
    RegimeRow,
    build_day_sample,
    build_meta_dataset_from_db,
    collate_meta_days,
    load_assets_info,
    load_digest_events,
    load_live_votes,
    load_reconciled_portfolio_weights,
    select_compact_asset_feature_indices,
)
from qt.models.meta.model import MetaLearner, meta_composite_loss
from qt.models.slots import MARKETS, VOTE_SLOTS, load_meta_scores, write_meta_scores
from qt.models.train.calibrate import fit_isotonic
from qt.models.train.device import DevicePlan, detect
from qt.models.train.parallel import FoldWorkQueue, parse_gpu_list, run_worker_processes
from qt.models.train.resources import check_start
from qt.models.train.split import Inner, inner_split
from qt.models.votes.data import (
    VotePanel,
    build_live_vote_panel_from_db,
    open_vote_panel,
    panel_is_fresh_for,
)
from qt.validation.holdout import check_training, in_holdout
from qt.validation.splits import walk_forward

log = logging.getLogger(__name__)

META_MODEL_NAME = "meta_learner"
META_SLOT = "meta"
DEFAULT_ISOTONIC_EPS: float = 0.02


# ---------------------------------------------------------------- atomic IO helpers
def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def resolve_panel_dir(settings: Settings, panel_dir: Path | None = None) -> Path:
    if panel_dir is not None:
        return Path(panel_dir)
    p = Path(settings.config.models.votes.panel_dir)
    return p if p.is_absolute() else (REPO_ROOT / p)


# ---------------------------------------------------------------- isotonic wrapper
@dataclass(frozen=True)
class IsotonicCalibrator:
    """Monotonic ``s -> c in [eps, 1 - eps]`` calibrator serialized cleanly as ``isotonic.npz``."""

    x_thresholds: np.ndarray  # (K,) float64 ascending
    y_thresholds: np.ndarray  # (K,) float64 non-decreasing in [eps, 1 - eps]
    eps: float = DEFAULT_ISOTONIC_EPS

    @classmethod
    def fit(
        cls,
        scores: np.ndarray,
        labels: np.ndarray,
        *,
        eps: float = DEFAULT_ISOTONIC_EPS,
    ) -> IsotonicCalibrator:
        """Fit isotonic ``s -> P(label == +1 | label != 0)`` on held-out ``cal`` tokens.

        Outputs are clipped to ``[eps, 1 - eps]`` so calibrated probabilities never collapse
        to exact ``0.0`` or ``1.0`` (Wave 4).
        """
        eps_f = float(eps)
        if not (0.0 <= eps_f < 0.5):
            raise ValueError(f"isotonic_eps must be in [0.0, 0.5), got {eps_f}")
        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        keep = np.isfinite(s) & (y != 0)
        s_k = s[keep]
        y_up = (y[keep] == 1).astype(np.float64)
        if len(s_k) == 0:
            return cls(
                x_thresholds=np.array([0.0], dtype=np.float64),
                y_thresholds=np.array([0.5], dtype=np.float64),
                eps=eps_f,
            )
        if len(s_k) == 1:
            p = float(np.clip(y_up[0], eps_f, 1.0 - eps_f))
            return cls(
                x_thresholds=np.array([float(s_k[0])], dtype=np.float64),
                y_thresholds=np.array([p], dtype=np.float64),
                eps=eps_f,
            )
        iso = fit_isotonic(s_k, y_up)
        return cls(
            x_thresholds=np.asarray(iso.X_thresholds_, dtype=np.float64),
            y_thresholds=np.clip(
                np.asarray(iso.y_thresholds_, dtype=np.float64), eps_f, 1.0 - eps_f
            ),
            eps=eps_f,
        )

    def predict(
        self,
        scores: np.ndarray,
        asset_class: np.ndarray | None = None,
    ) -> np.ndarray:
        """Map raw scalar scores ``s`` monotonically to calibrated ``c in [eps, 1 - eps]``."""
        _ = asset_class
        s = np.asarray(scores, dtype=np.float64)
        c = np.interp(s, self.x_thresholds, self.y_thresholds)
        c = np.clip(c, self.eps, 1.0 - self.eps)
        return np.where(np.isfinite(s), c, np.nan)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            np.savez(
                f,
                x_thresholds=self.x_thresholds,
                y_thresholds=self.y_thresholds,
                eps=np.array(self.eps, dtype=np.float64),
            )

    @classmethod
    def load(cls, path: Path) -> IsotonicCalibrator:
        with np.load(path) as z:
            eps = float(z["eps"]) if "eps" in z else DEFAULT_ISOTONIC_EPS
            return cls(
                x_thresholds=z["x_thresholds"].astype(np.float64),
                y_thresholds=z["y_thresholds"].astype(np.float64),
                eps=eps,
            )


# ---------------------------------------------------------------- seed trainer & ensemble
@dataclass
class FittedMetaSeed:
    model: nn.Module
    scaler: MetaScaler
    best_epoch: int
    best_val_loss: float

    def save(self, seed_dir: Path) -> None:
        seed_dir.mkdir(parents=True, exist_ok=True)
        cpu_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        torch.save(cpu_state, seed_dir / "weights.pt")
        self.scaler.save(seed_dir / "scaler.npz")
        _atomic_write_json(
            seed_dir / "metrics.json",
            {"best_epoch": int(self.best_epoch), "best_val_loss": float(self.best_val_loss)},
        )


def _autocast_ctx(plan: DevicePlan, device: torch.device):
    if plan.autocast == "bfloat16" and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.1,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup over ``warmup_frac`` of ``total_steps``, followed by cosine annealing."""
    total = max(1, int(total_steps))
    frac = float(np.clip(warmup_frac, 0.0, 0.99))
    warmup = min(total - 1, max(1, int(round(total * frac)))) if (frac > 0.0 and total > 1) else 0

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        denom = max(1, total - warmup)
        progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _eval_huber_loss(
    model: nn.Module,
    scaler: MetaScaler,
    dataset: MetaDayDataset,
    indices: np.ndarray,
    batch_size: int,
    huber_delta: float,
    device: torch.device,
    plan: DevicePlan,
    *,
    rank_loss_weight: float = 0.0,
    rank_loss_type: str = "listnet",
    rank_temperature: float = 1.0,
) -> float:
    """Compute token-weighted composite (Huber + optional ranking) loss over ``indices``."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = dataset.get_batch(indices[start : start + batch_size])
            x = batch["x"].to(device)
            cls = batch["asset_class"].to(device)
            mask = batch["mask"].to(device)
            target = batch["target"].to(device)
            valid = batch["valid_mask"].to(device)
            x_s = scaler.transform_tensor(x, mask)
            n_tok = int((valid & torch.isfinite(target)).sum().item())
            if n_tok == 0:
                continue
            with _autocast_ctx(plan, device):
                pred = model(x_s, cls, mask)
                loss = meta_composite_loss(
                    pred,
                    target,
                    valid,
                    huber_delta=huber_delta,
                    rank_loss_weight=rank_loss_weight,
                    rank_loss_type=rank_loss_type,
                    rank_temperature=rank_temperature,
                )
            total_loss += float(loss.item()) * n_tok
            total_tokens += n_tok
    if total_tokens == 0:
        return float("inf")
    return total_loss / total_tokens


def train_meta_seed(
    build_model: Callable[[], nn.Module],
    dataset: MetaDayDataset,
    inner: Inner,
    ms: ModelSettings,
    meta_cfg: MetaModelCfg,
    plan: DevicePlan,
    *,
    seed: int,
    batch_size: int,
) -> FittedMetaSeed:
    """Train one MetaLearner seed on ``inner.fit`` with early stopping on ``inner.val``.

    - Standardizer (``MetaScaler``) is fit strictly on ``inner.fit`` valid tokens.
    - ``best_state`` is cloned onto CPU to avoid GPU VRAM spikes.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(plan.device)

    scaler = MetaScaler.fit_days(dataset, inner.fit)
    model = build_model().to(device)

    opt_kwargs: dict[str, Any] = {"lr": float(ms.lr), "weight_decay": float(ms.weight_decay)}
    if plan.fused_adamw and device.type == "cuda":
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    bad_epochs = 0
    accum_steps = max(1, int(ms.accum_steps))
    n_batches = max(1, math.ceil(len(inner.fit) / max(1, batch_size)))
    steps_per_epoch = max(1, math.ceil(n_batches / accum_steps))
    total_steps = max(1, int(ms.max_epochs) * steps_per_epoch)
    warmup_frac = float(getattr(meta_cfg, "warmup_frac", 0.1))
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_steps, warmup_frac=warmup_frac)

    for epoch in range(1, int(ms.max_epochs) + 1):
        model.train()
        perm = rng.permutation(inner.fit)
        optimizer.zero_grad(set_to_none=True)
        step_in_accum = 0

        for start in range(0, len(perm), batch_size):
            batch = dataset.get_batch(perm[start : start + batch_size])
            x = batch["x"].to(device)
            cls = batch["asset_class"].to(device)
            mask = batch["mask"].to(device)
            target = batch["target"].to(device)
            valid = batch["valid_mask"].to(device)
            x_s = scaler.transform_tensor(x, mask)

            with _autocast_ctx(plan, device):
                pred = model(x_s, cls, mask)
                loss = meta_composite_loss(
                    pred,
                    target,
                    valid,
                    huber_delta=meta_cfg.huber_delta,
                    rank_loss_weight=float(getattr(meta_cfg, "rank_loss_weight", 0.0)),
                    rank_loss_type=str(getattr(meta_cfg, "rank_loss_type", "listnet")),
                    rank_temperature=float(getattr(meta_cfg, "rank_temperature", 1.0)),
                )

            (loss / accum_steps).backward()
            step_in_accum += 1
            if step_in_accum >= accum_steps:
                if ms.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(ms.grad_clip))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step_in_accum = 0

        if step_in_accum > 0:
            if ms.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(ms.grad_clip))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        val_loss = _eval_huber_loss(
            model,
            scaler,
            dataset,
            inner.val,
            batch_size,
            meta_cfg.huber_delta,
            device,
            plan,
            rank_loss_weight=float(getattr(meta_cfg, "rank_loss_weight", 0.0)),
            rank_loss_type=str(getattr(meta_cfg, "rank_loss_type", "listnet")),
            rank_temperature=float(getattr(meta_cfg, "rank_temperature", 1.0)),
        )
        if val_loss < best_val - float(ms.min_delta):
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= int(ms.patience):
                break

    model.to("cpu")
    model.load_state_dict(best_state)
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return FittedMetaSeed(model=model, scaler=scaler, best_epoch=best_epoch, best_val_loss=best_val)


def predict_ensemble_days(
    seeds: Sequence[FittedMetaSeed],
    dataset: MetaDayDataset,
    indices: np.ndarray | Sequence[int],
    batch_size: int = 16,
    *,
    plan: DevicePlan | None = None,
) -> list[np.ndarray]:
    """Predict seed-averaged raw scores ``s`` for each day index in ``indices``.

    Runs on GPU with ``torch.amp.autocast("cuda", dtype=torch.bfloat16)`` when CUDA is
    available (targeting ``plan.device`` or ``cuda:0``; never ``cuda:1``), falling back to
    CPU fp32 when running on CPU. Restores each seed model to its original device afterward.
    """
    idx_list = [int(i) for i in indices]
    if not idx_list:
        return []
    if not seeds:
        raise ValueError("seeds must be non-empty")

    if plan is not None:
        device = torch.device(plan.device)
        use_bf16 = device.type == "cuda" and plan.autocast == "bfloat16"
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
        use_bf16 = True
    else:
        device = torch.device("cpu")
        use_bf16 = False

    acc_days: list[np.ndarray] = [
        np.zeros(len(dataset.samples[day_i].asset_ids), dtype=np.float64) for day_i in idx_list
    ]
    n_seeds = float(len(seeds))

    for fit in seeds:
        first_param = next(fit.model.parameters(), None)
        orig_device = first_param.device if first_param is not None else torch.device("cpu")
        fit.model.to(device)
        fit.model.eval()
        try:
            with torch.no_grad():
                for start in range(0, len(idx_list), batch_size):
                    chunk = idx_list[start : start + batch_size]
                    batch = dataset.get_batch(chunk)
                    x = batch["x"].to(device)
                    cls = batch["asset_class"].to(device)
                    mask = batch["mask"].to(device)
                    x_s = fit.scaler.transform_tensor(x, mask)
                    amp_ctx = (
                        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if use_bf16
                        else contextlib.nullcontext()
                    )
                    with amp_ctx:
                        s = fit.model(x_s, cls, mask)
                    s_np = s.float().cpu().numpy()
                    for b, day_i in enumerate(chunk):
                        n_tok = len(dataset.samples[day_i].asset_ids)
                        acc_days[start + b] += s_np[b, :n_tok]
        finally:
            fit.model.to(orig_device)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return [arr / n_seeds for arr in acc_days]


def predict_day_scores(
    seeds: Sequence[FittedMetaSeed],
    calibrator: MetaCalibrator | IsotonicCalibrator,
    sample: MetaDaySample,
) -> pd.DataFrame:
    """Score a single ``MetaDaySample`` and return ``DataFrame[s, c]`` indexed by ``asset_id``."""
    if len(sample.asset_ids) == 0:
        return pd.DataFrame(
            {"s": np.zeros(0, dtype=float), "c": np.zeros(0, dtype=float)},
            index=pd.Index([], name="asset_id", dtype="int64"),
        )
    batch = collate_meta_days([sample])
    x, cls, mask = batch["x"], batch["asset_class"], batch["mask"]
    acc: torch.Tensor | None = None
    with torch.no_grad():
        for fit in seeds:
            fit.model.eval()
            x_s = fit.scaler.transform_tensor(x, mask)
            s = fit.model(x_s, cls, mask)
            acc = s if acc is None else (acc + s)
    assert acc is not None
    raw_s = (acc[0, : len(sample.asset_ids)] / float(len(seeds))).cpu().numpy().astype(float)
    cal_c = calibrator.predict(raw_s, asset_class=sample.asset_class).astype(float)
    df = pd.DataFrame(
        {"s": raw_s, "c": cal_c},
        index=pd.Index(sample.asset_ids, name="asset_id", dtype="int64"),
    )
    return df.sort_index()


# ---------------------------------------------------------------- OOS evaluation
def _evaluate_oos_tokens(
    scores: np.ndarray,
    convictions: np.ndarray,
    targets: np.ndarray,
    labels: np.ndarray,
    huber_delta: float,
) -> dict[str, float]:
    """Compute OOS Huber loss, Spearman IC, and binary calibration log-loss/Brier."""
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(convictions, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    fin = np.isfinite(s) & np.isfinite(t)
    if not np.any(fin):
        return {
            "n_tokens": 0.0,
            "huber_loss": float("nan"),
            "spearman_ic": float("nan"),
            "log_loss": float("nan"),
            "brier": float("nan"),
        }

    err = np.abs(s[fin] - t[fin])
    huber = np.where(err <= huber_delta, 0.5 * err * err, huber_delta * (err - 0.5 * huber_delta))
    huber_loss = float(np.mean(huber))

    ic_res = spearmanr(s[fin], t[fin])
    ic = float(ic_res.statistic) if np.isfinite(ic_res.statistic) else 0.0

    nz = fin & (y != 0) & np.isfinite(c)
    if np.any(nz):
        y_up = (y[nz] == 1).astype(np.float64)
        p = np.clip(c[nz], 1e-12, 1.0 - 1e-12)
        ll = float(-np.mean(y_up * np.log(p) + (1.0 - y_up) * np.log(1.0 - p)))
        brier = float(np.mean((p - y_up) ** 2))
        ece = compute_calibration_ece(p, y[nz])
        if len(y_up) >= 20:
            s_nz = s[nz]
            q10, q90 = float(np.quantile(s_nz, 0.1)), float(np.quantile(s_nz, 0.9))
            lo_m = s_nz <= q10
            hi_m = s_nz >= q90
            decile_spread = (
                float(np.mean(y_up[hi_m]) - np.mean(y_up[lo_m]))
                if (np.any(lo_m) and np.any(hi_m))
                else float("nan")
            )
        else:
            decile_spread = float("nan")
    else:
        ll = float("nan")
        brier = float("nan")
        ece = float("nan")
        decile_spread = float("nan")

    return {
        "n_tokens": float(np.sum(fin)),
        "huber_loss": huber_loss,
        "spearman_ic": ic,
        "log_loss": ll,
        "brier": brier,
        "ece": ece,
        "decile_spread": decile_spread,
    }


def _collect_labeled_tokens_with_class(
    dataset: MetaDayDataset,
    day_indices: Sequence[int] | np.ndarray,
    day_scores: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten ``(scores, targets, labels, asset_class)`` across valid labeled tokens."""
    s_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []
    for day_i, sc in zip(day_indices, day_scores, strict=True):
        sample = dataset.samples[int(day_i)]
        m = sample.labeled_mask
        if not np.any(m):
            continue
        s_parts.append(np.asarray(sc, dtype=np.float64)[m])
        t_parts.append(sample.meta_target[m].astype(np.float64))
        y_parts.append(sample.label[m].astype(np.int64))
        c_parts.append(sample.asset_class[m].astype(np.int64))
    if not s_parts:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )
    return (
        np.concatenate(s_parts),
        np.concatenate(t_parts),
        np.concatenate(y_parts),
        np.concatenate(c_parts),
    )


def _collect_labeled_tokens(
    dataset: MetaDayDataset,
    day_indices: Sequence[int] | np.ndarray,
    day_scores: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten ``(scores, targets, labels)`` across valid labeled tokens of ``day_indices``."""
    s, t, y, _ = _collect_labeled_tokens_with_class(dataset, day_indices, day_scores)
    return s, t, y


# ---------------------------------------------------------------- walk-forward fit
def fit_meta(
    conn: psycopg.Connection | None,
    settings: Settings,
    *,
    dataset: MetaDayDataset | None = None,
    panel_dir: Path | None = None,
    panel: VotePanel | None = None,
    root: Path | None = None,
    model_name: str = META_MODEL_NAME,
    drop_vote_slots: Collection[str] | None = None,
    compact_inputs: bool = False,
    compact_include_xs: bool | None = None,
    compact_include_adj_delta: bool | None = None,
    now: datetime | None = None,
    skip_resource_check: bool = False,
    device_plan: DevicePlan | None = None,
    gpus: Sequence[int] | None = None,
    fold_worker: bool = False,
    ckpt_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Run walk-forward Huber training + held-out isotonic calibration and save artifacts.

    Registers in ``model_registry`` when ``conn`` is provided, and NEVER calls ``activate``.
    """
    if not skip_resource_check:
        check_start(settings.config.models.resources, now or datetime.now(UTC))

    meta_cfg = settings.config.models.meta
    cfg_drop_slots = tuple(getattr(meta_cfg, "drop_vote_slots", ()) or ())
    effective_drop_slots: tuple[str, ...] = tuple(
        sorted(set(cfg_drop_slots) | set(drop_vote_slots or ()))
    )
    use_compact_xs = (
        bool(getattr(meta_cfg, "compact_include_xs", False))
        if compact_include_xs is None
        else bool(compact_include_xs)
    )
    use_compact_adj_delta = (
        bool(getattr(meta_cfg, "compact_include_adj_delta", False))
        if compact_include_adj_delta is None
        else bool(compact_include_adj_delta)
    )

    if dataset is None:
        if conn is None:
            raise ValueError("conn is required when dataset is not supplied directly")
        resolved_panel = resolve_panel_dir(settings, panel_dir)
        p = panel if panel is not None else open_vote_panel(resolved_panel)
        dataset = build_meta_dataset_from_db(
            conn,
            settings,
            p,
            drop_vote_slots=effective_drop_slots,
            compact_inputs=compact_inputs,
            compact_include_xs=use_compact_xs,
            compact_include_adj_delta=use_compact_adj_delta,
        )
    if len(dataset) == 0:
        raise RuntimeError("meta dataset is empty; cannot fit meta learner")

    ms = settings.config.models.for_slot(META_SLOT)
    val_cfg = settings.config.validation
    plan = device_plan if device_plan is not None else detect(ms.gpu, ms.compile)
    micro_batch = int(meta_cfg.micro_batch)
    in_dim = dataset.in_dim

    # Strictly pre-holdout guard on both decision and known dates.
    check_training(dataset.decision, val_cfg.holdout)
    check_training(dataset.known, val_cfg.holdout)

    folds = list(walk_forward(dataset.decision, dataset.known, val_cfg))
    if not folds:
        raise RuntimeError("walk_forward produced 0 folds for meta learner")

    def _build_model() -> nn.Module:
        return MetaLearner(
            in_dim=in_dim,
            cfg=meta_cfg,
            n_asset_classes=N_ASSET_CLASSES,
            dropout=float(ms.dropout),
        )

    isotonic_eps = float(getattr(meta_cfg, "isotonic_eps", DEFAULT_CALIBRATION_EPS))
    cal_method: CalibrationMethod = getattr(meta_cfg, "calibration_method", "isotonic")
    cal_per_market = bool(getattr(meta_cfg, "calibration_per_market", False))
    cal_platt_l2 = float(getattr(meta_cfg, "calibration_platt_l2", DEFAULT_PLATT_L2))
    cal_final_source = str(getattr(meta_cfg, "calibration_final_source", "cal"))
    resolved_panel = resolve_panel_dir(settings, panel_dir)
    use_ckpt = ckpt_dir_override is not None or (gpus is not None and len(gpus) > 1) or fold_worker
    fold_queue: FoldWorkQueue | None = None
    ckpt_dir: Path | None = None
    if use_ckpt:
        ckpt_key = hashlib.sha256(
            json.dumps(
                {
                    "model_name": model_name,
                    "meta_cfg": meta_cfg.model_dump(mode="json"),
                    "ms": ms.model_dump(mode="json"),
                    "val_cfg": val_cfg.model_dump(mode="json"),
                    "drop_vote_slots": list(effective_drop_slots),
                    "compact_inputs": bool(compact_inputs),
                    "compact_include_xs": bool(use_compact_xs),
                    "compact_include_adj_delta": bool(use_compact_adj_delta),
                    "n_days": len(dataset),
                    "in_dim": int(in_dim),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:12]
        ckpt_dir = (
            ckpt_dir_override
            if ckpt_dir_override is not None
            else resolved_panel.parent / "meta_ckpt" / f"{model_name}_{ckpt_key}"
        )
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        fold_queue = FoldWorkQueue(ckpt_dir, [f.id for f in folds], done_suffix=".npz")

    folds_by_id = {f.id: f for f in folds}

    def _run_meta_fold(
        fold: Any,
    ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int64)
        if len(fold.train_idx) == 0:
            log.info("meta_skip_empty_train_fold", extra={"fold_id": fold.id})
            return False, empty_f, empty_f, empty_f, empty_i, empty_i
        try:
            inner = inner_split(
                dataset.decision,
                dataset.known,
                fold.train_idx,
                ms.val_frac,
                ms.cal_frac,
                val_cfg.holdout,
            )
        except ValueError as exc:
            log.info(
                "meta_skip_short_fold",
                extra={"fold_id": fold.id, "n_train": len(fold.train_idx), "reason": str(exc)},
            )
            return False, empty_f, empty_f, empty_f, empty_i, empty_i
        fold_seeds = [
            train_meta_seed(
                _build_model,
                dataset,
                inner,
                ms,
                meta_cfg,
                plan,
                seed=fold.id * int(ms.seeds) + k,
                batch_size=micro_batch,
            )
            for k in range(int(ms.seeds))
        ]
        cal_day_scores = predict_ensemble_days(
            fold_seeds, dataset, inner.cal, micro_batch, plan=plan
        )
        cal_s, _, cal_y, cal_cls = _collect_labeled_tokens_with_class(
            dataset, inner.cal, cal_day_scores
        )
        calibrator = MetaCalibrator.fit(
            cal_s,
            cal_y,
            asset_class=cal_cls,
            method=cal_method,
            per_market=cal_per_market,
            eps=isotonic_eps,
            platt_l2=cal_platt_l2,
        )

        test_day_scores = predict_ensemble_days(
            fold_seeds, dataset, fold.test_idx, micro_batch, plan=plan
        )
        test_s, test_t, test_y, test_cls = _collect_labeled_tokens_with_class(
            dataset, fold.test_idx, test_day_scores
        )
        test_c = (
            calibrator.predict(test_s, asset_class=test_cls)
            if len(test_s) > 0
            else np.zeros(0, dtype=np.float64)
        )
        del fold_seeds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True, test_s, test_c, test_t, test_y, test_cls

    def _save_meta_fold_ckpt(
        fold_id: int,
        test_s: np.ndarray,
        test_c: np.ndarray,
        test_t: np.ndarray,
        test_y: np.ndarray,
        test_cls: np.ndarray,
    ) -> None:
        assert fold_queue is not None
        dst = fold_queue.done_path(fold_id)
        tmp = dst.with_name(dst.name + f".tmp{os.getpid()}.npz")
        np.savez(
            tmp,
            test_s=test_s,
            test_c=test_c,
            test_t=test_t,
            test_y=test_y,
            test_cls=test_cls,
        )
        tmp.replace(dst)

    if fold_worker:
        assert fold_queue is not None
        worker_done: list[int] = []
        while (fid := fold_queue.claim_next()) is not None:
            fold = folds_by_id[fid]
            try:
                ran, ts, tc, tt, ty, tcls = _run_meta_fold(fold)
                if ran:
                    _save_meta_fold_ckpt(fid, ts, tc, tt, ty, tcls)
                    print(
                        f"meta_fold_done model={model_name} id={fid} "
                        f"n_tokens={len(ts)} pid={os.getpid()}",
                        flush=True,
                    )
                else:
                    fold_queue.mark_skipped(fid, "short_or_empty")
                worker_done.append(fid)
            finally:
                fold_queue.release(fid)
        return {
            "slot": META_SLOT,
            "model": model_name,
            "fold_worker": True,
            "completed_folds": worker_done,
            "ckpt_dir": str(ckpt_dir),
        }

    if (
        fold_queue is not None
        and gpus is not None
        and len(gpus) > 1
        and len(fold_queue.pending_ids()) > 1
    ):
        worker_cmd = [
            sys.executable,
            "-m",
            "qt.models.meta.job",
            "--fit",
            "--fold-worker",
            "--panel-dir",
            str(resolved_panel),
            "--model-name",
            model_name,
            "--ckpt-dir",
            str(ckpt_dir),
        ]
        if compact_inputs:
            worker_cmd.append("--compact")
        for ds_slot in effective_drop_slots:
            worker_cmd.extend(["--drop-slot", ds_slot])
        if skip_resource_check:
            worker_cmd.append("--skip-resource-check")
        print(
            f"meta_dual_gpu_dispatch model={model_name} gpus={list(gpus)} "
            f"pending_folds={len(fold_queue.pending_ids())} ckpt_dir={ckpt_dir}",
            flush=True,
        )
        worker_results = run_worker_processes([(worker_cmd, int(g)) for g in gpus])
        for res in worker_results:
            for line in str(res.get("stdout", "")).splitlines():
                if line.strip():
                    print(f"[gpu{res['gpu']}] {line}", flush=True)

    oos_s_parts: list[np.ndarray] = []
    oos_c_parts: list[np.ndarray] = []
    oos_t_parts: list[np.ndarray] = []
    oos_y_parts: list[np.ndarray] = []
    oos_cls_parts: list[np.ndarray] = []
    completed_folds = 0

    for fold in folds:
        if fold_queue is not None and fold_queue.skip_path(fold.id).exists():
            continue
        if fold_queue is not None and fold_queue.done_path(fold.id).exists():
            with np.load(fold_queue.done_path(fold.id)) as z:
                test_s = z["test_s"]
                test_c = z["test_c"]
                test_t = z["test_t"]
                test_y = z["test_y"]
                if "test_cls" in z:
                    test_cls = z["test_cls"]
                else:
                    cls_parts = [
                        dataset.samples[int(di)].asset_class[dataset.samples[int(di)].labeled_mask]
                        for di in fold.test_idx
                        if np.any(dataset.samples[int(di)].labeled_mask)
                    ]
                    test_cls = (
                        np.concatenate(cls_parts).astype(np.int64)
                        if cls_parts
                        else np.zeros(0, dtype=np.int64)
                    )
            completed_folds += 1
        else:
            ran, test_s, test_c, test_t, test_y, test_cls = _run_meta_fold(fold)
            if not ran:
                if fold_queue is not None:
                    fold_queue.mark_skipped(fold.id, "short_or_empty")
                continue
            if fold_queue is not None:
                _save_meta_fold_ckpt(fold.id, test_s, test_c, test_t, test_y, test_cls)
            completed_folds += 1
        if len(test_s) > 0:
            oos_s_parts.append(test_s)
            oos_c_parts.append(test_c)
            oos_t_parts.append(test_t)
            oos_y_parts.append(test_y)
            oos_cls_parts.append(test_cls)

    if completed_folds == 0:
        raise RuntimeError("walk_forward produced 0 trainable folds for meta learner")

    if oos_s_parts:
        oos_s_all = np.concatenate(oos_s_parts)
        oos_c_all = np.concatenate(oos_c_parts)
        oos_t_all = np.concatenate(oos_t_parts)
        oos_y_all = np.concatenate(oos_y_parts)
        oos_cls_all = np.concatenate(oos_cls_parts)
        metrics = _evaluate_oos_tokens(
            oos_s_all,
            oos_c_all,
            oos_t_all,
            oos_y_all,
            meta_cfg.huber_delta,
        )
    else:
        oos_s_all = np.zeros(0, dtype=np.float64)
        oos_y_all = np.zeros(0, dtype=np.int64)
        oos_cls_all = np.zeros(0, dtype=np.int64)
        metrics = _evaluate_oos_tokens(
            np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64), meta_cfg.huber_delta
        )
    metrics["n_folds"] = float(completed_folds)
    metrics["device"] = plan.device  # type: ignore[assignment]
    log.info("meta_oof_done", extra={"model": model_name, **metrics})

    # Final live ensemble fit strictly on pre-holdout rows whose labels are ALSO known pre-holdout.
    pre_idx = np.flatnonzero(
        ~in_holdout(dataset.decision, val_cfg.holdout)
        & ~in_holdout(dataset.known, val_cfg.holdout)
    )
    final_inner = inner_split(
        dataset.decision,
        dataset.known,
        pre_idx,
        ms.val_frac,
        ms.cal_frac,
        val_cfg.holdout,
    )
    final_seeds = [
        train_meta_seed(
            _build_model,
            dataset,
            final_inner,
            ms,
            meta_cfg,
            plan,
            seed=k,
            batch_size=micro_batch,
        )
        for k in range(int(ms.seeds))
    ]
    if cal_final_source == "oof" and int(np.sum(oos_y_all != 0)) >= 20:
        final_calibrator = MetaCalibrator.fit(
            oos_s_all,
            oos_y_all,
            asset_class=oos_cls_all,
            method=cal_method,
            per_market=cal_per_market,
            eps=isotonic_eps,
            platt_l2=cal_platt_l2,
        )
    else:
        final_cal_scores = predict_ensemble_days(
            final_seeds, dataset, final_inner.cal, micro_batch, plan=plan
        )
        final_cal_s, _, final_cal_y, final_cal_cls = _collect_labeled_tokens_with_class(
            dataset, final_inner.cal, final_cal_scores
        )
        final_calibrator = MetaCalibrator.fit(
            final_cal_s,
            final_cal_y,
            asset_class=final_cal_cls,
            method=cal_method,
            per_market=cal_per_market,
            eps=isotonic_eps,
            platt_l2=cal_platt_l2,
        )

    conf = {
        "slot": META_SLOT,
        "meta_cfg": meta_cfg.model_dump(mode="json"),
        "trainer": ms.model_dump(mode="json"),
        "holdout_start": str(val_cfg.holdout.start),
        "drop_vote_slots": list(effective_drop_slots),
        "compact_inputs": bool(compact_inputs),
        "compact_include_xs": bool(use_compact_xs),
        "compact_include_adj_delta": bool(use_compact_adj_delta),
    }

    def _json_safe(obj: Any) -> Any:
        if isinstance(obj, float):
            return None if not np.isfinite(obj) else obj
        if isinstance(obj, dict):
            return {k: _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_safe(v) for v in obj]
        return obj

    if conn is not None:
        ver_row = conn.execute(
            "SELECT max(version) FROM model_registry WHERE name = %s", (model_name,)
        ).fetchone()
        version = 1 + (int(ver_row[0]) if ver_row is not None and ver_row[0] is not None else 0)
        # Register ONLY — NEVER call registry.activate!
        out_dir = registry.register(
            conn, model_name, version, META_SLOT, conf, {}, _json_safe(metrics), root=root
        )
    else:
        version = 1
        out_dir = registry.model_dir(model_name, version, root)
        out_dir.mkdir(parents=True, exist_ok=True)

    for k, fit in enumerate(final_seeds):
        fit.save(out_dir / f"seed_{k}")
    final_calibrator.save(out_dir / "isotonic.npz")

    vote_dim = len(VOTE_SLOTS) * len(MARKETS) * VOTE_FEATURES_PER_MARKET
    regime_dim = (3 + len(REGIME_QUADRANTS)) if meta_cfg.include_regime else 0
    use_compact_asset = bool(compact_inputs) and (int(in_dim) != vote_dim + regime_dim)

    artifact_meta: dict[str, Any] = {
        "slot": META_SLOT,
        "model": model_name,
        "version": version,
        "in_dim": int(in_dim),
        "n_asset_classes": N_ASSET_CLASSES,
        "n_seeds": len(final_seeds),
        "dropout": float(ms.dropout),
        "cfg": meta_cfg.model_dump(mode="json"),
        "drop_vote_slots": list(effective_drop_slots),
        "compact_inputs": bool(compact_inputs),
        "compact_asset_features": bool(use_compact_asset),
        "compact_include_xs": bool(use_compact_xs),
        "compact_include_adj_delta": bool(use_compact_adj_delta),
        "calibrator": final_calibrator.describe(),
        "events": list(settings.config.models.llm.events),
    }
    _atomic_write_json(out_dir / "artifact_meta.json", artifact_meta)

    if conn is not None and hasattr(conn, "commit"):
        conn.commit()

    return {
        "slot": META_SLOT,
        "model": model_name,
        "version": version,
        "n_folds": completed_folds,
        "metrics": metrics,
        "model_dir": str(out_dir),
    }


# ---------------------------------------------------------------- artifact loading & live scoring
def load_meta_artifacts(
    model_path: Path,
) -> tuple[list[FittedMetaSeed], MetaCalibrator, dict[str, Any]]:
    """Load saved MetaLearner seed weights, scalers, and calibrator onto CPU."""
    meta = json.loads((model_path / "artifact_meta.json").read_text(encoding="utf-8"))
    meta.setdefault("compact_include_xs", False)
    meta.setdefault("compact_include_adj_delta", False)
    meta.setdefault("drop_vote_slots", [])
    cfg = MetaModelCfg.model_validate(meta["cfg"])
    in_dim = int(meta["in_dim"])
    n_classes = int(meta.get("n_asset_classes", N_ASSET_CLASSES))
    n_seeds = int(meta["n_seeds"])

    seeds: list[FittedMetaSeed] = []
    for k in range(n_seeds):
        seed_dir = model_path / f"seed_{k}"
        net = MetaLearner(in_dim=in_dim, cfg=cfg, n_asset_classes=n_classes, dropout=0.0)
        state = torch.load(seed_dir / "weights.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(state)
        net.eval()
        scaler = MetaScaler.load(seed_dir / "scaler.npz")
        m_path = seed_dir / "metrics.json"
        m_info = json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else {}
        seeds.append(
            FittedMetaSeed(
                model=net,
                scaler=scaler,
                best_epoch=int(m_info.get("best_epoch", -1)),
                best_val_loss=float(m_info.get("best_val_loss", float("nan"))),
            )
        )
    calibrator = MetaCalibrator.load(model_path / "isotonic.npz")
    return seeds, calibrator, meta


def _load_latest_universe_weekly(
    conn: psycopg.Connection,
    max_week: date,
) -> dict[date, set[int]]:
    """Load only the newest ``universe_weekly`` snapshot ``<= max_week`` for live scoring."""
    wk_row = conn.execute(
        "SELECT week FROM universe_weekly "
        "WHERE tier_eligible = true AND week <= %s "
        "ORDER BY week DESC LIMIT 1",
        (max_week,),
    ).fetchone()
    if wk_row is None or wk_row[0] is None:
        return {}
    latest_week = wk_row[0]
    rows = conn.execute(
        "SELECT asset_id FROM universe_weekly "
        "WHERE tier_eligible = true AND week = %s ORDER BY asset_id",
        (latest_week,),
    ).fetchall()
    return {latest_week: {int(r[0]) for r in rows}}


def _load_latest_regime_row(
    conn: psycopg.Connection,
    max_asof: datetime,
) -> RegimeRow | None:
    """Load only the single latest ``regime`` row ``<= max_asof`` for live scoring."""
    row = conn.execute(
        "SELECT asof, hmm_calm, hmm_normal, hmm_stress, quadrant "
        "FROM regime WHERE asof <= %s "
        "ORDER BY asof DESC, regime_version DESC LIMIT 1",
        (max_asof,),
    ).fetchone()
    if row is None:
        return None
    r_asof, calm, norm, stress, quad = row
    r_asof_utc = r_asof.replace(tzinfo=UTC) if r_asof.tzinfo is None else r_asof.astimezone(UTC)
    return RegimeRow(
        asof=r_asof_utc,
        hmm_calm=float(calm) if calm is not None else float("nan"),
        hmm_normal=float(norm) if norm is not None else float("nan"),
        hmm_stress=float(stress) if stress is not None else float("nan"),
        quadrant=None if quad is None else str(quad),
    )


def score_day(
    conn: psycopg.Connection,
    settings: Settings,
    model_name: str,
    version: int,
    run_id: str,
    asof: datetime,
    portfolio_weights: Mapping[int, float] | None = None,
    *,
    root: Path | None = None,
    panel_dir: Path | None = None,
    panel: VotePanel | None = None,
) -> pd.DataFrame:
    """Score one live day ``asof``, write to ``meta_scores``, and return ``DataFrame[s, c]``."""
    model_path = registry.model_dir(model_name, version, root)
    seeds, calibrator, meta = load_meta_artifacts(model_path)
    cfg = MetaModelCfg.model_validate(meta["cfg"])
    drop_slots = tuple(meta.get("drop_vote_slots", ()) or ())
    compact_inputs = bool(meta.get("compact_inputs", False))
    compact_include_xs = bool(meta.get("compact_include_xs", False))
    compact_include_adj_delta = bool(meta.get("compact_include_adj_delta", False))
    events = list(meta.get("events", settings.config.models.llm.events))

    resolved_panel = resolve_panel_dir(settings, panel_dir)
    if panel is not None:
        p = panel
    elif (resolved_panel / "meta.json").exists():
        disk_panel = open_vote_panel(resolved_panel)
        p = (
            disk_panel
            if panel_is_fresh_for(disk_panel, asof)
            else build_live_vote_panel_from_db(conn, settings, asof, reference_dir=resolved_panel)
        )
    else:
        p = build_live_vote_panel_from_db(conn, settings, asof, reference_dir=resolved_panel)
    day_idx = p.day_index(asof)
    if day_idx < 0:
        raise RuntimeError(f"vote panel has no data <= {asof.isoformat()} for meta scoring")

    assets = load_assets_info(conn, [int(a) for a in p.asset_ids])
    live_votes = load_live_votes(conn, run_id, asof)
    votes_for_day = {(v.slot, v.market): v for v in live_votes}

    asof_utc = asof.replace(tzinfo=UTC) if asof.tzinfo is None else asof.astimezone(UTC)
    universe_weekly = _load_latest_universe_weekly(conn, asof_utc.date())
    regime_row = _load_latest_regime_row(conn, asof_utc) if cfg.include_regime else None

    vote_dim = len(VOTE_SLOTS) * len(MARKETS) * VOTE_FEATURES_PER_MARKET
    regime_dim = (3 + len(REGIME_QUADRANTS)) if cfg.include_regime else 0
    if not compact_inputs:
        use_compact_asset = False
    elif "compact_asset_features" in meta:
        use_compact_asset = bool(meta["compact_asset_features"])
    else:
        meta_in_dim = meta.get("in_dim")
        if meta_in_dim is not None and int(meta_in_dim) == vote_dim + regime_dim:
            use_compact_asset = False
        else:
            use_compact_asset = bool(
                select_compact_asset_feature_indices(p, include_xs=compact_include_xs)
            )
    if compact_inputs and not use_compact_asset:
        digests = []
    else:
        digests = load_digest_events(
            conn,
            assets,
            min_asof=asof_utc - timedelta(days=DIGEST_LOOKBACK_DAYS),
            max_asof=asof_utc,
        )

    weights = portfolio_weights if cfg.include_portfolio_weight else None
    if weights is None and cfg.include_portfolio_weight and not compact_inputs:
        weights = load_reconciled_portfolio_weights(conn, asof_utc)

    sorted_weeks = sorted(universe_weekly)
    sample = build_day_sample(
        p,
        day_idx,
        asof_utc,
        assets,
        cfg,
        universe_weekly=universe_weekly,
        sorted_weeks=sorted_weeks,
        votes_for_day=votes_for_day,
        regime_row=regime_row,
        digests=digests,
        events=events,
        portfolio_weights=weights,
        day_labels=None,
        drop_vote_slots=drop_slots,
        compact_inputs=compact_inputs,
        compact_asset_features=use_compact_asset,
        compact_include_xs=compact_include_xs,
        compact_include_adj_delta=compact_include_adj_delta,
    )

    scores = predict_day_scores(seeds, calibrator, sample)
    write_meta_scores(conn, run_id, asof_utc, model_name, version, scores)
    return load_meta_scores(conn, run_id, model_name, version)


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m qt.models.meta.job")
    ap.add_argument(
        "--fit",
        action="store_true",
        help="run walk-forward OOF training + isotonic calibration and register (never activates)",
    )
    ap.add_argument(
        "--score",
        action="store_true",
        help="score live asset (s, c) for --asof and write to meta_scores",
    )
    ap.add_argument(
        "--drop-slot",
        action="append",
        choices=VOTE_SLOTS,
        default=None,
        help="vote slot to drop/mask out during training (repeatable; EXP-002 ablation)",
    )
    ap.add_argument(
        "--compact",
        action="store_true",
        help="train on compact inputs (votes + regime only; EXP-003)",
    )
    ap.add_argument(
        "--panel-dir",
        type=Path,
        default=None,
        help="override vote feature panel directory",
    )
    ap.add_argument(
        "--model-name",
        type=str,
        default=META_MODEL_NAME,
        help="model_registry name (default: meta_learner)",
    )
    ap.add_argument(
        "--version",
        type=int,
        default=None,
        help="registered model version for --score (default: latest registered)",
    )
    ap.add_argument(
        "--asof",
        type=datetime.fromisoformat,
        default=None,
        help="ISO timestamp for --score (default: now UTC)",
    )
    ap.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="run_id for --score (default: generated UTC id)",
    )
    ap.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="comma-separated GPU indices for multi-GPU fold workers (e.g. 0,1)",
    )
    ap.add_argument(
        "--fold-worker",
        action="store_true",
        help="internal worker mode: claim & run folds from --ckpt-dir then exit",
    )
    ap.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="override fold checkpoint directory (used by --fold-worker)",
    )
    ap.add_argument(
        "--skip-resource-check",
        action="store_true",
        help="skip blackout/RAM pre-check (used by spawned fold workers)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    from qt.common import config
    from qt.common import logging as qtlog
    from qt.db import conn as dbconn

    ap = build_parser()
    args = ap.parse_args(argv)
    if not (args.fit or args.score):
        ap.error("nothing to do: pass --fit and/or --score")

    settings = config.load()
    connect = lambda: dbconn.connect(settings)  # noqa: E731
    qtlog.setup(settings, connect=connect)

    resolved_panel = resolve_panel_dir(settings, args.panel_dir)
    drop_slots = set(args.drop_slot) if args.drop_slot else None

    with connect() as conn:
        if args.fit:
            summary = fit_meta(
                conn,
                settings,
                panel_dir=resolved_panel,
                model_name=args.model_name,
                drop_vote_slots=drop_slots,
                compact_inputs=bool(args.compact),
                skip_resource_check=bool(args.skip_resource_check),
                gpus=parse_gpu_list(args.gpus),
                fold_worker=bool(args.fold_worker),
                ckpt_dir_override=args.ckpt_dir,
            )
            print(json.dumps(summary, indent=2, sort_keys=True, default=str))

        if args.score:
            version = args.version
            if version is None:
                row = conn.execute(
                    "SELECT max(version) FROM model_registry WHERE name = %s",
                    (args.model_name,),
                ).fetchone()
                if row is None or row[0] is None:
                    raise RuntimeError(f"no registered version found for {args.model_name}")
                version = int(row[0])
            now = datetime.now(UTC)
            asof = args.asof.replace(tzinfo=args.asof.tzinfo or UTC) if args.asof else now
            run_id = args.run_id or f"meta_{now.strftime('%Y%m%dT%H%M%SZ')}"
            scores = score_day(
                conn,
                settings,
                args.model_name,
                version,
                run_id,
                asof,
                panel_dir=resolved_panel,
            )
            conn.commit()
            print(
                json.dumps(
                    {
                        "slot": META_SLOT,
                        "model": args.model_name,
                        "version": version,
                        "run_id": run_id,
                        "asof": asof.isoformat(),
                        "rows_written": len(scores),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
