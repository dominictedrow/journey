"""Micro-batch streaming trainer for Phase 9 vote models (D-083, D-085).

Preserves every Phase 7 training contract (``DevicePlan``, ``Inner`` fit/val/cal split,
fold-local standardization, AdamW fused on CUDA, bf16 autocast on CUDA / fp32 on MPS & CPU,
gradient clipping & accumulation, early stopping on validation log loss, temperature calibration,
3-seed ensembling, and RAM/blackout guards) without uploading the full dataset to RAM or VRAM.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import nn

from qt.common.config import ModelSettings, ResourcesCfg
from qt.models.train.calibrate import apply_temperature, fit_temperature
from qt.models.train.device import DevicePlan
from qt.models.train.resources import ResourceError, in_blackout
from qt.models.train.split import Inner

log = logging.getLogger("qt.models.train.streaming")
NUM_CLASSES = 3


class StreamingDataset(Protocol):
    """Dataset yielding micro-batches by row index without materializing the full matrix."""

    def __len__(self) -> int: ...

    def get_batch(self, indices: np.ndarray) -> Any:
        """Return a CPU ``torch.Tensor`` or dict/tuple of CPU tensors for ``indices``."""
        ...


@dataclass(frozen=True)
class StreamingScaler:
    """Per-feature mean/std fit strictly on ``inner.fit`` via chunked Welford/two-pass."""

    mean: np.ndarray  # float32
    std: np.ndarray  # float32
    _dev_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @classmethod
    def fit_batches(
        cls,
        dataset: StreamingDataset,
        fit_indices: np.ndarray,
        batch_size: int,
        *,
        extract: Callable[[Any], np.ndarray] | None = None,
    ) -> StreamingScaler:
        """Fit mean/std strictly on ``fit_indices`` in chunks so CPU RSS stays bounded."""
        if len(fit_indices) == 0:
            raise ValueError("fit_indices must be non-empty")
        extract_fn = extract or _default_extract
        count: np.ndarray | None = None
        mean: np.ndarray | None = None
        m2: np.ndarray | None = None

        for start in range(0, len(fit_indices), batch_size):
            idx = fit_indices[start : start + batch_size]
            arr = np.asarray(extract_fn(dataset.get_batch(idx)), dtype=np.float64)
            # Collapse batch dim; keep feature shape.
            valid = np.isfinite(arr)
            if count is None:
                shape = arr.shape[1:]
                count = np.zeros(shape, dtype=np.float64)
                mean = np.zeros(shape, dtype=np.float64)
                m2 = np.zeros(shape, dtype=np.float64)
            # Batch-parallel Welford update (Chan's algorithm), NaN-safe.
            n_b = valid.sum(axis=0)
            has = n_b > 0
            if not np.any(has):
                continue
            safe = np.where(valid, arr, 0.0)
            mean_b = np.zeros_like(mean)
            mean_b[has] = safe.sum(axis=0)[has] / n_b[has]
            diff = np.where(valid, arr - mean_b[None, ...], 0.0)
            m2_b = (diff * diff).sum(axis=0)

            n_tot = count + n_b
            delta = mean_b - mean
            upd = n_tot > 0
            mean_new = mean.copy()
            mean_new[upd] = mean[upd] + delta[upd] * (n_b[upd] / n_tot[upd])
            w = np.where(upd, count * n_b / np.maximum(n_tot, 1.0), 0.0)
            m2_new = m2 + m2_b + (delta * delta) * w
            count, mean, m2 = n_tot, mean_new, m2_new

        assert count is not None and mean is not None and m2 is not None
        var = np.where(count > 0, m2 / np.maximum(count, 1.0), 1.0)
        std = np.sqrt(np.maximum(var, 0.0))
        std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def _device_stats(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        stats = self._dev_cache.get(device)
        if stats is None:
            with torch.inference_mode(False), torch.no_grad():
                mean_t = torch.as_tensor(self.mean, dtype=torch.float32, device=device)
                std_t = torch.as_tensor(self.std, dtype=torch.float32, device=device)
            stats = (mean_t, std_t)
            self._dev_cache[device] = stats
        return stats

    def clear_device_cache(self) -> None:
        """Release cached per-device mean/std tensors so GPU VRAM can be reclaimed."""
        self._dev_cache.clear()

    def transform_tensor(
        self, x: torch.Tensor, device: torch.device | None = None
    ) -> torch.Tensor:
        dev = device if device is not None else x.device
        if x.device != dev:
            x = x.to(dev)
        mean, std = self._device_stats(dev)
        z = (x.float() - mean) / std
        return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    def save(self, path: Path) -> None:
        with path.open("wb") as f:
            np.savez(f, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: Path) -> StreamingScaler:
        with np.load(path) as z:
            return cls(mean=z["mean"].astype(np.float32), std=z["std"].astype(np.float32))


def _default_extract(batch: Any) -> np.ndarray:
    if isinstance(batch, torch.Tensor):
        return batch.detach().cpu().numpy()
    if isinstance(batch, dict) and "x" in batch:
        v = batch["x"]
        return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    raise TypeError(f"cannot extract numeric tensor from batch type {type(batch).__name__}")


def _to_device(batch: Any, dev: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(dev)
    if isinstance(batch, dict):
        return {k: _to_device(v, dev) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(_to_device(v, dev) for v in batch)
    return batch


def _apply_scaler(batch: Any, scaler: StreamingScaler | None) -> Any:
    if scaler is None:
        return batch
    if isinstance(batch, torch.Tensor):
        return scaler.transform_tensor(batch)
    if isinstance(batch, dict) and "x" in batch and isinstance(batch["x"], torch.Tensor):
        out = dict(batch)
        out["x"] = scaler.transform_tensor(batch["x"])
        return out
    return batch


def _forward_model(model: nn.Module, batch: Any) -> torch.Tensor:
    if isinstance(batch, dict):
        return model(**batch)
    return model(batch)


def _maybe_compile_streaming(
    model: nn.Module,
    plan: DevicePlan,
    probe: Any,
) -> tuple[nn.Module, bool]:
    if not plan.compile:
        return model, False
    dev = torch.device(plan.device)
    cast = (
        (lambda: torch.autocast(dev.type, dtype=torch.bfloat16))
        if plan.autocast
        else contextlib.nullcontext
    )
    try:
        cm = torch.compile(model, dynamic=True)
        with cast():
            _forward_model(cm, probe).float().sum().backward()
        model.zero_grad(set_to_none=True)
        return cm, True
    except Exception as e:  # noqa: BLE001
        log.warning("torch.compile failed on %s, running eager: %s", plan.device, e)
        model.zero_grad(set_to_none=True)
        return model, False


@dataclass
class FittedStreaming:
    model: nn.Module
    scaler: StreamingScaler | None
    device: str
    temperature: float = 1.0
    history: list[float] = field(default_factory=list)
    best_epoch: int = -1
    compiled: bool = False

    @torch.no_grad()
    def logits_for(
        self,
        dataset: StreamingDataset,
        indices: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        dev = torch.device(self.device)
        moved = next(self.model.parameters(), None)
        was_cpu = moved is not None and moved.device.type == "cpu" and dev.type != "cpu"
        if was_cpu:
            self.model.to(dev)
        self.model.eval()
        cast = (
            (lambda: torch.autocast(dev.type, dtype=torch.bfloat16))
            if dev.type == "cuda"
            else contextlib.nullcontext
        )
        chunks: list[np.ndarray] = []
        try:
            with cast():
                for start in range(0, len(indices), batch_size):
                    idx = indices[start : start + batch_size]
                    batch = _apply_scaler(_to_device(dataset.get_batch(idx), dev), self.scaler)
                    out = _forward_model(self.model, batch).float().cpu().numpy().astype(np.float64)
                    chunks.append(out)
        finally:
            if was_cpu:
                self.model.to("cpu")
                if self.scaler is not None:
                    self.scaler.clear_device_cache()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        if not chunks:
            return np.zeros((0, NUM_CLASSES), dtype=np.float64)
        return np.concatenate(chunks, axis=0)

    def predict_for(
        self,
        dataset: StreamingDataset,
        indices: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """(n, 3) temperature-calibrated probabilities (down, flat, up)."""
        return apply_temperature(self.logits_for(dataset, indices, batch_size), self.temperature)

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), d / "weights.pt")
        if self.scaler is not None:
            self.scaler.save(d / "scaler.npz")
        cal = {
            "temperature": self.temperature,
            "best_epoch": self.best_epoch,
            "history": self.history,
        }
        (d / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002


def train_streaming_one(
    build_model: Callable[[], nn.Module],
    dataset: StreamingDataset,
    y: np.ndarray,
    inner: Inner,
    ms: ModelSettings,
    plan: DevicePlan,
    seed: int,
    *,
    batch_size: int | None = None,
    use_scaler: bool = True,
    scaler: StreamingScaler | None = None,
    resources_cfg: ResourcesCfg | None = None,
    clock: Callable[[], datetime] | None = None,
) -> FittedStreaming:
    """Train one 3-class vote seed using micro-batch streaming.

    ``y`` holds market_cash labels in ``{-1, 0, +1}``; class index is ``y + 1``.
    """
    _set_seed(seed)
    rng = np.random.default_rng(seed)
    bs = batch_size or ms.batch_size
    dev = torch.device(plan.device)
    y_cls = np.asarray(y, dtype=np.int64) + 1

    if use_scaler and scaler is None:
        scaler = StreamingScaler.fit_batches(dataset, inner.fit, bs)
    elif not use_scaler:
        scaler = None
    model = build_model().to(dev)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=ms.lr,
        weight_decay=ms.weight_decay,
        fused=plan.fused_adamw or None,
    )
    probe_idx = inner.fit[: min(bs, len(inner.fit))]
    probe_batch = _apply_scaler(_to_device(dataset.get_batch(probe_idx), dev), scaler)
    fwd, compiled = _maybe_compile_streaming(model, plan, probe_batch)
    del probe_batch
    cast = (
        (lambda: torch.autocast(dev.type, dtype=torch.bfloat16))
        if plan.autocast
        else contextlib.nullcontext
    )
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64

    best, best_state, best_epoch, bad, hist = np.inf, None, -1, 0, []
    now_fn = clock or (lambda: datetime.now(UTC))

    for epoch in range(ms.max_epochs):
        if resources_cfg is not None and in_blackout(now_fn(), resources_cfg.train_blackout_et):
            raise ResourceError("entered training blackout window during streaming epoch")
        model.train()
        order = rng.permutation(inner.fit)
        opt.zero_grad(set_to_none=True)
        for step, start in enumerate(range(0, len(order), bs)):
            idx = order[start : start + bs]
            batch = _apply_scaler(_to_device(dataset.get_batch(idx), dev), scaler)
            yb = _to_device(torch.as_tensor(y_cls[idx], dtype=torch.int64), dev)
            with cast():
                logits = _forward_model(fwd, batch).float()
                loss = nn.functional.cross_entropy(logits, yb) / ms.accum_steps
            loss.backward()
            last = start + bs >= len(order)
            if (step + 1) % ms.accum_steps == 0 or last:
                nn.utils.clip_grad_norm_(model.parameters(), ms.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)

        # Validation pass (micro-batched; single device->host sync per epoch)
        model.eval()
        val_loss_acc = torch.zeros((), dtype=acc_dtype, device=dev)
        val_n = 0
        with torch.no_grad(), cast():
            for start in range(0, len(inner.val), bs):
                idx = inner.val[start : start + bs]
                batch = _apply_scaler(_to_device(dataset.get_batch(idx), dev), scaler)
                yb = _to_device(torch.as_tensor(y_cls[idx], dtype=torch.int64), dev)
                logits = _forward_model(fwd, batch).float()
                val_loss_acc += nn.functional.cross_entropy(
                    logits, yb, reduction="sum"
                ).to(acc_dtype)
                val_n += len(idx)
        val_loss = val_loss_acc.item() / max(val_n, 1)
        hist.append(val_loss)
        if val_loss < best - ms.min_delta:
            best, best_epoch, bad = val_loss, epoch, 0
            # Keep best checkpoint on CPU so large input layers don't double GPU VRAM usage.
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= ms.patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        del best_state
    del opt, fwd
    if compiled:
        torch._dynamo.reset()
    fitted = FittedStreaming(
        model=model,
        scaler=scaler,
        device=plan.device,
        history=hist,
        best_epoch=best_epoch,
        compiled=compiled,
    )
    if len(inner.cal) and ms.calibration == "temperature":
        cal_logits = fitted.logits_for(dataset, inner.cal, bs)
        fitted.temperature = fit_temperature(cal_logits, y_cls[inner.cal])
    # Offload finished seed to CPU so multi-seed ensembles don't stack weights in VRAM.
    if dev.type == "cuda":
        fitted.model.to("cpu")
        if fitted.scaler is not None:
            fitted.scaler.clear_device_cache()
        gc.collect()
        torch.cuda.empty_cache()
    return fitted


def train_streaming_seeds(
    build_model: Callable[[], nn.Module],
    dataset: StreamingDataset,
    y: np.ndarray,
    inner: Inner,
    ms: ModelSettings,
    plan: DevicePlan,
    *,
    base_seed: int = 0,
    batch_size: int | None = None,
    use_scaler: bool = True,
    resources_cfg: ResourcesCfg | None = None,
) -> list[FittedStreaming]:
    """Train ``ms.seeds`` independent seeds on the same fold (fitting scaler once per fold)."""
    bs = batch_size or ms.batch_size
    scaler_bs = max(bs, 8)
    shared_scaler = (
        StreamingScaler.fit_batches(dataset, inner.fit, scaler_bs) if use_scaler else None
    )
    return [
        train_streaming_one(
            build_model,
            dataset,
            y,
            inner,
            ms,
            plan,
            base_seed + k,
            batch_size=batch_size,
            use_scaler=use_scaler,
            scaler=shared_scaler,
            resources_cfg=resources_cfg,
        )
        for k in range(ms.seeds)
    ]


def predict_streaming_ensemble(
    fits: list[FittedStreaming],
    dataset: StreamingDataset,
    indices: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """Average calibrated 3-class probabilities across seeds."""
    return np.mean([f.predict_for(dataset, indices, batch_size) for f in fits], axis=0)
