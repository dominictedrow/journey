"""Walk-forward training, EXP-009 promotion gate, and live inference hook for Market Transformer.

Usage:
    python -m qt.models.market_transformer.job --fit --version 1
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import torch

from qt.common.config import (
    HoldoutCfg,
    MarketTransformerCfg,
    ModelSettings,
    Settings,
)
from qt.common.config import (
    load as load_settings,
)
from qt.models import registry
from qt.models.market_transformer.data import (
    BAR_DIM,
    CTX_DIM,
    BarContextScaler,
    MarketTransformerData,
    build_context_vector,
    build_samples_from_bars,
    compute_atr_and_rvol,
    compute_bar_window_features,
    load_latest_crypto_l2,
    load_recent_bars_from_db,
    load_training_bars_from_db,
    normalize_side,
)
from qt.models.market_transformer.model import (
    MarketTransformer,
    market_transformer_loss,
    pinball_loss,
    predict_limit_price,
)
from qt.models.slots import stub_name
from qt.models.train.device import detect
from qt.models.train.resources import check_start
from qt.models.train.split import inner_split
from qt.validation.holdout import check_training
from qt.validation.splits import walk_forward

log = logging.getLogger(__name__)

SLOT_NAME = "market_transformer"
MODEL_NAME = "market_transformer"


# ---------------------------------------------------------------- EXP-009 gate
@dataclass(frozen=True)
class Exp009Result:
    """Evaluation summary for EXP-009 (Market Transformer vs static q70 limit-price rule)."""

    mt_fill_rate: float
    q70_fill_rate: float
    target_fill_rate: float
    mt_slippage_bps: float
    q70_slippage_bps: float
    n_evaluated: int
    n_paper_fills: int
    passed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        return d


def passes_exp009_gate(
    mt_fill_rate: float,
    target_fill_rate: float,
    mt_slippage_bps: float,
    q70_slippage_bps: float,
    n_paper_fills: int,
    cfg: MarketTransformerCfg,
) -> bool:
    """EXP-009 promotion gate (doc 10 §4.4, D-084):

    1. ``abs(mt_fill_rate - target_fill_rate) <= cfg.fill_rate_tol`` (default 0.05)
    2. Strictly lower slippage: ``mt_slippage_bps < q70_slippage_bps``
    3. Sufficient paper fills: ``n_paper_fills >= cfg.min_paper_fills`` (default 300)
    """
    vals = (mt_fill_rate, target_fill_rate, mt_slippage_bps, q70_slippage_bps)
    if not all(np.isfinite(float(v)) for v in vals):
        return False
    fill_ok = abs(float(mt_fill_rate) - float(target_fill_rate)) <= float(cfg.fill_rate_tol) + 1e-12
    slip_ok = float(mt_slippage_bps) < float(q70_slippage_bps)
    fills_ok = int(n_paper_fills) >= int(cfg.min_paper_fills)
    return bool(fill_ok and slip_ok and fills_ok)


def _bar_touch_stats(
    limits: np.ndarray,
    ref_closes: np.ndarray,
    next_lows: np.ndarray,
    next_highs: np.ndarray,
    sides: np.ndarray,
) -> tuple[float, float]:
    """Compute bar-touch fill rate and mean slippage (bps) on filled orders."""
    lim = np.asarray(limits, dtype=np.float64)
    ref = np.asarray(ref_closes, dtype=np.float64)
    lo = np.asarray(next_lows, dtype=np.float64)
    hi = np.asarray(next_highs, dtype=np.float64)
    sd = np.asarray(sides, dtype=np.int64)
    if len(lim) == 0:
        return (float("nan"), float("nan"))

    is_buy = sd == 0
    filled = np.where(is_buy, lo <= lim, hi >= lim)
    fill_rate = float(filled.mean())
    if not np.any(filled):
        return (fill_rate, float("nan"))
    sign = np.where(is_buy, 1.0, -1.0)
    bps = sign[filled] * (lim[filled] - ref[filled]) / ref[filled] * 10_000.0
    return (fill_rate, float(np.nanmean(bps)))


def evaluate_exp009(
    pred_limits: Sequence[float] | np.ndarray,
    q70_limits: Sequence[float] | np.ndarray,
    ref_closes: Sequence[float] | np.ndarray,
    next_lows: Sequence[float] | np.ndarray,
    next_highs: Sequence[float] | np.ndarray,
    sides: Sequence[int] | np.ndarray,
    *,
    target_fill_rate: float,
    n_paper_fills: int,
    cfg: MarketTransformerCfg,
) -> Exp009Result:
    """Evaluate Market Transformer limit prices against the static ``q70`` rule for EXP-009."""
    mt_fr, mt_bps = _bar_touch_stats(pred_limits, ref_closes, next_lows, next_highs, sides)
    q70_fr, q70_bps = _bar_touch_stats(q70_limits, ref_closes, next_lows, next_highs, sides)

    reasons: list[str] = []
    if not np.isfinite(mt_fr) or abs(mt_fr - target_fill_rate) > cfg.fill_rate_tol + 1e-12:
        reasons.append(
            f"fill_rate {mt_fr:.4f} outside target {target_fill_rate:.4f} +/- {cfg.fill_rate_tol}"
        )
    if not (np.isfinite(mt_bps) and np.isfinite(q70_bps)) or not (mt_bps < q70_bps):
        reasons.append(f"slippage_bps {mt_bps:.2f} not strictly lower than q70 {q70_bps:.2f}")
    if int(n_paper_fills) < int(cfg.min_paper_fills):
        reasons.append(f"paper fills {n_paper_fills} < min_paper_fills {cfg.min_paper_fills}")

    passed = passes_exp009_gate(
        mt_fr, target_fill_rate, mt_bps, q70_bps, int(n_paper_fills), cfg
    )
    return Exp009Result(
        mt_fill_rate=mt_fr,
        q70_fill_rate=q70_fr,
        target_fill_rate=float(target_fill_rate),
        mt_slippage_bps=mt_bps,
        q70_slippage_bps=q70_bps,
        n_evaluated=int(len(pred_limits)),
        n_paper_fills=int(n_paper_fills),
        passed=passed,
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------- training
@dataclass
class FoldFitResult:
    best_state: dict[str, torch.Tensor]  # CPU-cloned state_dict
    scaler: BarContextScaler
    best_val_loss: float
    epochs_run: int
    oof_quantiles: np.ndarray | None = None
    oof_side_logits: np.ndarray | None = None


@dataclass
class WalkForwardResult:
    final_state: dict[str, torch.Tensor]
    final_scaler: BarContextScaler
    oof_quantiles: np.ndarray
    oof_side_logits: np.ndarray
    oof_mask: np.ndarray
    metrics: dict[str, Any]
    exp009: Exp009Result | None


def _make_warmup_cosine_scheduler(
    opt: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup over ``warmup_frac`` of total optimizer steps followed by cosine decay."""
    tot = max(1, int(total_steps))
    wf = min(0.99, max(0.0, float(warmup_frac)))
    warmup_steps = int(round(wf * tot))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        decay_steps = max(1, tot - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)


def _fit_one(
    data: MarketTransformerData,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    mt_cfg: MarketTransformerCfg,
    slot_cfg: ModelSettings,
    *,
    device: str = "cpu",
    seed: int = 42,
    max_epochs: int | None = None,
    batch_size: int | None = None,
    non_crossing_weight: float = 1.0,
) -> tuple[dict[str, torch.Tensor], BarContextScaler, float, int]:
    """Fit one MarketTransformer on ``fit_idx`` with early stopping on ``val_idx``."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    fit_w = data.sample_window_idx(fit_idx)
    val_w = data.sample_window_idx(val_idx)
    uniq_fit_w = np.unique(fit_w)
    scaler = BarContextScaler.fit(data.bars, data.context, indices=uniq_fit_w)

    bs = int(batch_size or mt_cfg.micro_batch)
    fit_s = np.asarray(data.side[fit_idx], dtype=np.int64)
    fit_t = np.asarray(data.target[fit_idx], dtype=np.float32)
    val_s = np.asarray(data.side[val_idx], dtype=np.int64)
    val_t = np.asarray(data.target[val_idx], dtype=np.float32)
    rng = np.random.default_rng(seed)

    dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    use_autocast = use_cuda
    use_fused = use_cuda
    accum = max(1, int(slot_cfg.accum_steps))
    model = MarketTransformer(
        bar_dim=int(data.bars.shape[-1]),
        ctx_dim=int(data.context.shape[-1]),
        cfg=mt_cfg,
        dropout=float(slot_cfg.dropout),
    ).to(dev)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(slot_cfg.lr),
        weight_decay=float(slot_cfg.weight_decay),
        fused=use_fused or None,
    )

    epochs = int(max_epochs if max_epochs is not None else slot_cfg.max_epochs)
    patience = int(slot_cfg.patience)
    min_delta = float(slot_cfg.min_delta)
    grad_clip = float(slot_cfg.grad_clip)
    aux_side_w = float(getattr(mt_cfg, "aux_side_weight", 0.0))
    warmup_frac = float(getattr(mt_cfg, "warmup_frac", 0.1))

    n_batches_epoch = max(1, (len(fit_s) + bs - 1) // bs)
    opt_steps_epoch = max(1, (n_batches_epoch + accum - 1) // accum)
    scheduler = _make_warmup_cosine_scheduler(
        opt,
        total_steps=max(1, epochs * opt_steps_epoch),
        warmup_frac=warmup_frac,
    )

    bar_mean, bar_std, ctx_mean, ctx_std = scaler.to_torch_params(dev)
    q_tensor = torch.tensor(mt_cfg.quantiles, dtype=torch.float32, device=dev)

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    stale = 0
    epochs_run = 0

    cast = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        if use_autocast
        else contextlib.nullcontext
    )

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        model.train()
        opt.zero_grad(set_to_none=True)
        order = rng.permutation(len(fit_s))
        n_steps = (len(order) + bs - 1) // bs
        for step, start in enumerate(range(0, len(order), bs), 1):
            idx = order[start : start + bs]
            w_idx = fit_w[idx]
            b_tok = torch.from_numpy(data.bars[w_idx]).to(dev, non_blocking=use_cuda)
            ctx = torch.from_numpy(data.context[w_idx]).to(dev, non_blocking=use_cuda)
            b_tok, ctx = BarContextScaler.scale_batch_torch(
                b_tok, ctx, bar_mean, bar_std, ctx_mean, ctx_std
            )
            sd = torch.from_numpy(fit_s[idx]).to(dev, non_blocking=use_cuda)
            tgt = torch.from_numpy(fit_t[idx]).to(dev, non_blocking=use_cuda)
            with cast():
                pred_q, side_logits = model(b_tok, ctx, sd)
                if aux_side_w <= 0.0:
                    loss = pinball_loss(pred_q.float(), tgt, q_tensor)
                else:
                    loss, _ = market_transformer_loss(
                        pred_q.float(),
                        side_logits.float(),
                        tgt,
                        sd,
                        q_tensor,
                        aux_side_weight=aux_side_w,
                        non_crossing_weight=non_crossing_weight,
                        return_parts=False,
                    )
                loss = loss / accum
            loss.backward()
            if step % accum == 0 or step == n_steps:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)

        model.eval()
        val_sum = torch.zeros((), dtype=torch.float64, device=dev)
        val_n = 0
        with torch.no_grad(), cast():
            for start in range(0, len(val_s), bs):
                end = min(len(val_s), start + bs)
                w_idx = val_w[start:end]
                b_tok = torch.from_numpy(data.bars[w_idx]).to(dev, non_blocking=use_cuda)
                ctx = torch.from_numpy(data.context[w_idx]).to(dev, non_blocking=use_cuda)
                b_tok, ctx = BarContextScaler.scale_batch_torch(
                    b_tok, ctx, bar_mean, bar_std, ctx_mean, ctx_std
                )
                sd = torch.from_numpy(val_s[start:end]).to(dev, non_blocking=use_cuda)
                tgt = torch.from_numpy(val_t[start:end]).to(dev, non_blocking=use_cuda)
                pred_q, side_logits = model(b_tok, ctx, sd)
                if aux_side_w <= 0.0:
                    vloss = pinball_loss(pred_q.float(), tgt, q_tensor)
                else:
                    vloss, _ = market_transformer_loss(
                        pred_q.float(),
                        side_logits.float(),
                        tgt,
                        sd,
                        q_tensor,
                        aux_side_weight=aux_side_w,
                        non_crossing_weight=non_crossing_weight,
                        return_parts=False,
                    )
                n_b = int(tgt.shape[0])
                val_sum = val_sum + vloss.detach().to(torch.float64) * n_b
                val_n += n_b
        val_loss = float(val_sum.item()) / max(1, val_n)

        if val_loss < best_val - min_delta:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if use_cuda:
        model.to("cpu")
        del model, opt, scheduler, bar_mean, bar_std, ctx_mean, ctx_std, q_tensor
        gc.collect()
        torch.cuda.empty_cache()
    return best_state, scaler, best_val, epochs_run


def _predict_batch(
    state_dict: dict[str, torch.Tensor],
    scaler: BarContextScaler,
    bars: np.ndarray,
    context: np.ndarray,
    side: np.ndarray,
    mt_cfg: MarketTransformerCfg,
    *,
    device: str = "cpu",
    batch_size: int | None = None,
    window_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched inference with on-device float32 scaling and return numpy arrays."""
    dev = torch.device(device)
    use_cuda = dev.type == "cuda"
    model = MarketTransformer(
        bar_dim=int(bars.shape[-1]),
        ctx_dim=int(context.shape[-1]),
        cfg=mt_cfg,
        dropout=0.0,
    ).to(dev)
    model.load_state_dict(state_dict)
    model.eval()

    bar_mean, bar_std, ctx_mean, ctx_std = scaler.to_torch_params(dev)
    bs = int(batch_size or mt_cfg.micro_batch)
    n = len(side)
    q_out = np.empty((n, len(mt_cfg.quantiles)), dtype=np.float32)
    s_out = np.empty((n, 2), dtype=np.float32)

    cast = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        if use_cuda
        else contextlib.nullcontext
    )
    with torch.no_grad(), cast():
        for start in range(0, n, bs):
            end = min(n, start + bs)
            if window_idx is not None:
                w = window_idx[start:end]
                bt = torch.from_numpy(bars[w]).to(dev, non_blocking=use_cuda)
                ct = torch.from_numpy(context[w]).to(dev, non_blocking=use_cuda)
            else:
                bt = torch.from_numpy(bars[start:end]).to(dev, non_blocking=use_cuda)
                ct = torch.from_numpy(context[start:end]).to(dev, non_blocking=use_cuda)
            bt, ct = BarContextScaler.scale_batch_torch(
                bt, ct, bar_mean, bar_std, ctx_mean, ctx_std
            )
            st = torch.as_tensor(side[start:end], dtype=torch.long, device=dev)
            pq, sl = model(bt, ct, st)
            q_out[start:end] = pq.float().detach().cpu().numpy()
            s_out[start:end] = sl.float().detach().cpu().numpy()
    if use_cuda:
        model.to("cpu")
        del model, bar_mean, bar_std, ctx_mean, ctx_std
        gc.collect()
        torch.cuda.empty_cache()
    return q_out, s_out


def train_fold(
    data: MarketTransformerData,
    train_idx: np.ndarray,
    test_idx: np.ndarray | None,
    mt_cfg: MarketTransformerCfg,
    slot_cfg: ModelSettings,
    holdout: HoldoutCfg,
    *,
    device: str = "cpu",
    seed: int = 42,
    max_epochs: int | None = None,
    batch_size: int | None = None,
) -> FoldFitResult:
    """Train one walk-forward fold using ``inner_split`` (fit/val) and optionally score test_idx."""
    inner = inner_split(
        data.decision_dates,
        data.known_dates,
        train_idx,
        float(slot_cfg.val_frac),
        0.0,
        holdout,
    )
    best_state, scaler, best_val, epochs_run = _fit_one(
        data,
        inner.fit,
        inner.val,
        mt_cfg,
        slot_cfg,
        device=device,
        seed=seed,
        max_epochs=max_epochs,
        batch_size=batch_size,
    )
    oof_q: np.ndarray | None = None
    oof_s: np.ndarray | None = None
    if test_idx is not None and len(test_idx) > 0:
        oof_q, oof_s = _predict_batch(
            best_state,
            scaler,
            data.bars,
            data.context,
            data.side[test_idx],
            mt_cfg,
            device=device,
            batch_size=batch_size,
            window_idx=data.sample_window_idx(test_idx),
        )
    return FoldFitResult(
        best_state=best_state,
        scaler=scaler,
        best_val_loss=best_val,
        epochs_run=epochs_run,
        oof_quantiles=oof_q,
        oof_side_logits=oof_s,
    )


def fit_walk_forward(
    data: MarketTransformerData,
    settings: Settings,
    *,
    device: str | None = None,
    max_epochs: int | None = None,
    batch_size: int | None = None,
    n_paper_fills: int = 0,
    seed: int = 42,
) -> WalkForwardResult:
    """Run Stage 1 walk-forward training strictly before ``holdout.start`` and evaluate EXP-009."""
    if len(data) == 0:
        raise ValueError("MarketTransformerData is empty")

    holdout = settings.config.validation.holdout
    check_training(data.decision_dates, holdout)
    check_training(data.known_dates, holdout)

    mt_cfg = settings.config.models.market_transformer
    cfg_target_mode = str(getattr(mt_cfg, "target_mode", data.target_mode))
    if data.target_mode != cfg_target_mode:
        raise ValueError(
            f"MarketTransformerData.target_mode={data.target_mode!r} does not match "
            f"config target_mode={cfg_target_mode!r}"
        )
    slot_cfg = settings.config.models.for_slot(SLOT_NAME)
    if device is None:
        device = detect(slot_cfg.gpu, slot_cfg.compile).device

    n = len(data)
    n_q = len(mt_cfg.quantiles)
    oof_q = np.full((n, n_q), np.nan, dtype=np.float32)
    oof_s = np.full((n, 2), np.nan, dtype=np.float32)
    oof_mask = np.zeros(n, dtype=bool)

    folds = list(walk_forward(data.decision_dates, data.known_dates, settings.config.validation))
    fold_losses: list[float] = []
    for fold_pos, fold in enumerate(folds, 1):
        if len(fold.train_idx) == 0 or len(fold.test_idx) == 0:
            continue
        res = train_fold(
            data,
            fold.train_idx,
            fold.test_idx,
            mt_cfg,
            slot_cfg,
            holdout,
            device=device,
            seed=seed + fold.id,
            max_epochs=max_epochs,
            batch_size=batch_size,
        )
        fold_losses.append(res.best_val_loss)
        assert res.oof_quantiles is not None and res.oof_side_logits is not None
        oof_q[fold.test_idx] = res.oof_quantiles
        oof_s[fold.test_idx] = res.oof_side_logits
        oof_mask[fold.test_idx] = True
        print(
            f"mt_fold_done fold={fold_pos}/{len(folds)} id={fold.id} "
            f"val_loss={res.best_val_loss:.5f} epochs={res.epochs_run}",
            flush=True,
        )

    # Fit final deployable model on all pre-holdout rows.
    all_idx = np.arange(n)
    final_res = train_fold(
        data,
        all_idx,
        None,
        mt_cfg,
        slot_cfg,
        holdout,
        device=device,
        seed=seed,
        max_epochs=max_epochs,
        batch_size=batch_size,
    )

    metrics: dict[str, Any] = {
        "n_rows": n,
        "n_folds": len(fold_losses),
        "n_oof_rows": int(oof_mask.sum()),
        "mean_fold_val_loss": float(np.mean(fold_losses)) if fold_losses else None,
        "final_val_loss": float(final_res.best_val_loss),
        "final_epochs": int(final_res.epochs_run),
    }

    exp009_res: Exp009Result | None = None
    if oof_mask.any():
        idx = np.flatnonzero(oof_mask)
        pb = float(
            pinball_loss(
                torch.as_tensor(oof_q[idx], dtype=torch.float32),
                torch.as_tensor(data.target[idx], dtype=torch.float32),
                mt_cfg.quantiles,
            ).item()
        )
        aux_side_w = float(getattr(mt_cfg, "aux_side_weight", 0.0))
        side_acc = (
            float((np.argmax(oof_s[idx], axis=1) == data.side[idx]).mean())
            if aux_side_w > 0.0
            else None
        )
        metrics["oof_pinball_loss"] = pb
        metrics["oof_aux_side_acc"] = side_acc

        target_mode = str(getattr(mt_cfg, "target_mode", data.target_mode))
        pred_limits = np.array(
            [
                predict_limit_price(
                    float(data.ref_closes[i]),
                    int(data.side[i]),
                    oof_q[i],
                    mt_cfg.quantiles,
                    mt_cfg.target_quantile,
                    target_mode=target_mode,
                )
                for i in idx
            ],
            dtype=np.float64,
        )
        k_atr = float(settings.config.execution.entry_limit_atr)
        q70_limits = np.where(
            data.side[idx] == 0,
            np.maximum(1e-6, data.ref_closes[idx] - k_atr * data.atrs[idx]),
            data.ref_closes[idx] + k_atr * data.atrs[idx],
        )
        exp009_res = evaluate_exp009(
            pred_limits,
            q70_limits,
            data.ref_closes[idx],
            data.next_lows[idx],
            data.next_highs[idx],
            data.side[idx],
            target_fill_rate=mt_cfg.target_quantile,
            n_paper_fills=n_paper_fills,
            cfg=mt_cfg,
        )
        metrics["exp009"] = exp009_res.to_dict()

    return WalkForwardResult(
        final_state=final_res.best_state,
        final_scaler=final_res.scaler,
        oof_quantiles=oof_q,
        oof_side_logits=oof_s,
        oof_mask=oof_mask,
        metrics=metrics,
        exp009=exp009_res,
    )


# ---------------------------------------------------------------- artifacts & registry
def save_artifacts(
    out_dir: Path,
    state_dict: dict[str, torch.Tensor],
    scaler: BarContextScaler,
    mt_cfg: MarketTransformerCfg,
    *,
    bar_dim: int = BAR_DIM,
    ctx_dim: int = CTX_DIM,
) -> Path:
    """Write ``weights.pt``, ``scaler.npz``, and ``config.json`` under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
    torch.save(cpu_state, out_dir / "weights.pt")
    scaler.save(out_dir / "scaler.npz")
    cfg_payload = {
        "arch_version": 2,
        "bar_dim": int(bar_dim),
        "ctx_dim": int(ctx_dim),
        "target_mode": str(getattr(mt_cfg, "target_mode", "favorable")),
        "market_transformer": mt_cfg.model_dump(),
    }
    cfg_path = out_dir / "config.json"
    tmp_path = cfg_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(cfg_payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(cfg_path)
    return out_dir


_ARTIFACT_CACHE: dict[Path, tuple[MarketTransformer, BarContextScaler, MarketTransformerCfg]] = {}


def clear_artifact_cache() -> None:
    """Release cached Market Transformer model artifacts from CPU memory."""
    if _ARTIFACT_CACHE:
        _ARTIFACT_CACHE.clear()
        gc.collect()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def load_artifacts(
    artifact_dir: Path,
) -> tuple[MarketTransformer, BarContextScaler, MarketTransformerCfg]:
    """Load saved Market Transformer weights, scaler, and config onto CPU."""
    cfg_payload = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    raw_mt = cfg_payload.get("market_transformer")
    if not isinstance(raw_mt, dict):
        raise ValueError(f"invalid market_transformer config.json in {artifact_dir}")
    arch_version = int(cfg_payload.get("arch_version", 1))
    has_target_mode = "target_mode" in cfg_payload or "target_mode" in raw_mt
    if arch_version < 2 or not has_target_mode:
        raise ValueError(
            f"incompatible pre-Wave-4 market_transformer artifact in {artifact_dir} "
            f"(arch_version={arch_version}, has_target_mode={has_target_mode}); "
            "retrain with Wave 4 architecture"
        )
    mt_cfg = MarketTransformerCfg.model_validate(raw_mt)
    bar_dim = int(cfg_payload["bar_dim"])
    ctx_dim = int(cfg_payload["ctx_dim"])
    scaler = BarContextScaler.load(artifact_dir / "scaler.npz")
    model = MarketTransformer(bar_dim=bar_dim, ctx_dim=ctx_dim, cfg=mt_cfg, dropout=0.0)
    state = torch.load(artifact_dir / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, scaler, mt_cfg


def _exclude_sources_from_settings(settings: Settings) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for ov in getattr(settings.config.collect, "identity_overrides", ()):
        for src in getattr(ov, "exclude_sources", ()):
            out.append((str(ov.security_key), str(src)))
    return out


def _next_model_version(conn: psycopg.Connection) -> int:
    row = conn.execute(
        "SELECT max(version) FROM model_registry WHERE name = %s",
        (MODEL_NAME,),
    ).fetchone()
    return 1 if row is None or row[0] is None else int(row[0]) + 1


def fit_and_register(
    conn: psycopg.Connection,
    settings: Settings,
    version: int | None = None,
    *,
    data: MarketTransformerData | None = None,
    root: Path | None = None,
    device: str | None = None,
    max_epochs: int | None = None,
    batch_size: int | None = None,
    n_paper_fills: int = 0,
    check_resources: bool = True,
) -> tuple[Path, WalkForwardResult]:
    """Train Stage 1 Market Transformer, save artifacts, and register in ``model_registry``.

    NEVER activates the model — promotion requires passing EXP-009 and explicit activation.
    """
    if check_resources:
        check_start(settings.config.models.resources, datetime.now(UTC))

    resolved_version = _next_model_version(conn) if version is None else int(version)

    mt_cfg = settings.config.models.market_transformer
    if data is None:
        bars_df = load_training_bars_from_db(
            conn,
            holdout=settings.config.validation.holdout,
            start_date="2016-01-01",
            source_priority=settings.config.features.bars.source_priority,
            exclude_sources=_exclude_sources_from_settings(settings),
        )
        data = build_samples_from_bars(
            bars_df,
            lookback_bars=mt_cfg.lookback_bars,
            holdout=settings.config.validation.holdout,
            filter_holdout=True,
            target_clip=mt_cfg.target_clip,
            target_mode=str(getattr(mt_cfg, "target_mode", "favorable")),
        )
        del bars_df
        gc.collect()

    wf = fit_walk_forward(
        data,
        settings,
        device=device,
        max_epochs=max_epochs,
        batch_size=batch_size,
        n_paper_fills=n_paper_fills,
    )

    reg_cfg = {
        "market_transformer": mt_cfg.model_dump(),
        "bar_dim": int(data.bars.shape[-1]),
        "ctx_dim": int(data.context.shape[-1]),
    }
    out_dir = registry.register(
        conn,
        MODEL_NAME,
        resolved_version,
        SLOT_NAME,
        reg_cfg,
        pins={},
        metrics=_json_safe(wf.metrics),
        root=root,
    )
    save_artifacts(
        out_dir,
        wf.final_state,
        wf.final_scaler,
        mt_cfg,
        bar_dim=int(data.bars.shape[-1]),
        ctx_dim=int(data.context.shape[-1]),
    )
    return out_dir, wf


# ---------------------------------------------------------------- live inference hook
def limit_price_for_order(
    conn: psycopg.Connection | None,
    settings: Settings,
    asset_id: int,
    side: str | int,
    ref_price: float,
    *,
    asof: datetime | None = None,
    notional: float = 0.0,
    adv: float | None = None,
    atr: float | None = None,
    asset_class: str = "equity",
    quote: Mapping[str, Any] | None = None,
    l2: Mapping[str, Any] | None = None,
    bars: pd.DataFrame | None = None,
    target_quantile: float | None = None,
    root: Path | None = None,
) -> float | None:
    """Predict a limit price for one proposed order using the active Market Transformer.

    Returns ``None`` (signaling the caller to fall back to the static ``q70`` rule) whenever:
    - no active model is registered for ``market_transformer``,
    - the active model is ``stub_market_transformer``, or
    - any artifact-loading, feature-building, or inference error occurs.
    """
    try:
        if conn is None:
            return None
        act = registry.active(conn, SLOT_NAME)
        if act is None or act[0] == stub_name(SLOT_NAME):
            return None

        art_dir = registry.model_dir(act[0], act[1], root=root)
        cached = _ARTIFACT_CACHE.get(art_dir)
        if cached is None:
            if _ARTIFACT_CACHE:
                _ARTIFACT_CACHE.clear()
                gc.collect()
            cached = load_artifacts(art_dir)
            _ARTIFACT_CACHE[art_dir] = cached
        model, scaler, mt_cfg = cached

        now_ts = asof or datetime.now(UTC)
        if bars is None:
            bars = load_recent_bars_from_db(
                conn,
                int(asset_id),
                now_ts,
                mt_cfg.lookback_bars,
                source_priority=settings.config.features.bars.source_priority,
                exclude_sources=_exclude_sources_from_settings(settings),
            )
        if len(bars) < mt_cfg.lookback_bars:
            log.warning(
                "market_transformer_insufficient_bars",
                extra={"asset_id": asset_id, "have": len(bars), "need": mt_cfg.lookback_bars},
            )
            return None

        tail = bars.tail(mt_cfg.lookback_bars)
        prev_close = (
            float(bars["close"].iloc[-(mt_cfg.lookback_bars + 1)])
            if len(bars) > mt_cfg.lookback_bars
            else None
        )
        opens = tail["open"].to_numpy(dtype=np.float64)
        highs = tail["high"].to_numpy(dtype=np.float64)
        lows = tail["low"].to_numpy(dtype=np.float64)
        closes = tail["close"].to_numpy(dtype=np.float64)
        vols = tail["volume"].to_numpy(dtype=np.float64)

        bar_win = compute_bar_window_features(
            opens, highs, lows, closes, vols, prev_close=prev_close
        )
        calc_atr, calc_rvol = compute_atr_and_rvol(highs, lows, closes)
        use_atr = calc_atr if atr is None else float(atr)
        use_adv = (
            float(np.nanmean(closes * np.maximum(0.0, vols)))
            if adv is None
            else float(adv)
        )

        untrained_mask = scaler.untrained_ctx_mask
        l2_trained = not (len(untrained_mask) >= 14 and bool(np.all(untrained_mask[8:14])))
        if l2 is None and (asset_class or "").lower() == "crypto" and l2_trained:
            l2 = load_latest_crypto_l2(conn, int(asset_id), now_ts)

        ctx = build_context_vector(
            ref_close=float(ref_price),
            atr=use_atr,
            rvol=calc_rvol,
            notional=float(notional),
            adv=use_adv,
            asset_class=asset_class,
            quote=quote,
            l2=l2,
        )

        b_z, c_z = scaler.transform(bar_win[None, :, :], ctx[None, :])
        side_int = normalize_side(side)
        with torch.no_grad():
            pred_q, _ = model(
                torch.as_tensor(b_z, dtype=torch.float32),
                torch.as_tensor(c_z, dtype=torch.float32),
                torch.tensor([side_int], dtype=torch.long),
            )
        live_mt_cfg = getattr(
            getattr(getattr(settings, "config", None), "models", None),
            "market_transformer",
            None,
        )
        default_tq = (
            float(live_mt_cfg.target_quantile)
            if live_mt_cfg is not None
            else float(mt_cfg.target_quantile)
        )
        use_tq = default_tq if target_quantile is None else float(target_quantile)
        price = predict_limit_price(
            float(ref_price),
            side_int,
            pred_q[0],
            mt_cfg.quantiles,
            use_tq,
            target_mode=str(getattr(mt_cfg, "target_mode", "favorable")),
        )
        return float(price) if np.isfinite(price) and price > 0.0 else None
    except Exception:
        log.warning(
            "market_transformer_fallback_q70",
            extra={"asset_id": asset_id, "side": side},
            exc_info=True,
        )
        return None


# ---------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 10b Market Transformer trainer")
    parser.add_argument("--fit", action="store_true", help="Fit Stage 1 walk-forward model")
    parser.add_argument(
        "--version",
        type=int,
        default=None,
        help="Model registry version (default: auto-increment max(version) + 1)",
    )
    parser.add_argument("--profile", type=str, default=None, help="Config profile")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. cpu)")
    parser.add_argument("--max-epochs", type=int, default=None, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size")
    parser.add_argument("--n-paper-fills", type=int, default=0, help="Observed paper fills count")
    args = parser.parse_args(argv)

    if not args.fit:
        parser.error("specify --fit")

    settings = load_settings(profile=args.profile)
    from qt.db.conn import connect

    with connect(settings) as conn:
        out_dir, wf = fit_and_register(
            conn,
            settings,
            args.version,
            device=args.device,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
            n_paper_fills=args.n_paper_fills,
        )
        conn.commit()
    print(json.dumps({"artifact_dir": str(out_dir), "metrics": wf.metrics}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
