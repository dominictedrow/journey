"""The shared training loop (component doc 07 §6; D-068 Q5–Q17).

One fold, one seed: standardize on the fit rows only, AdamW (fused on CUDA), bf16 autocast and
``torch.compile`` on CUDA (eager fallback), gradient clipping and accumulation, early stopping on
the validation rows' log loss, then calibration on the ``cal`` rows. ``train_seeds`` averages the
probabilities of several seeds. Labels are -1/0/1; class index = label + 1 (down, flat, up).
``loss="mse"`` is the binary path (the SVM, doc 08 §4): one output, MSE on its sigmoid against a
0/1 label, early stopping on that loss, no calibration.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from qt.common.config import ModelSettings
from qt.models.train.augment import mixup_lambda, stationary_bootstrap
from qt.models.train.calibrate import apply_temperature, fit_isotonic, fit_temperature
from qt.models.train.device import DevicePlan
from qt.models.train.scaler import Scaler
from qt.models.train.split import Inner

log = logging.getLogger(__name__)
UP = 2  # class index of label +1

# build(n_inputs, n_classes, dropout) -> an nn.Module returning logits
Builder = Callable[[int, int, float], nn.Module]


def _mse_sigmoid(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return nn.functional.mse_loss(torch.sigmoid(out[:, 0]), y)


# loss name -> (outputs, label dtype, label offset, loss fn)
LOSSES = {"ce": (3, torch.int64, 1, nn.functional.cross_entropy),
          "mse": (1, torch.float32, 0, _mse_sigmoid)}  # fmt: skip


@dataclass
class Fitted:
    model: nn.Module
    scaler: Scaler
    device: str
    temperature: float | None = None
    iso: tuple[np.ndarray, np.ndarray] | None = None  # isotonic thresholds (x, y)
    history: list[float] = field(default_factory=list)  # val log loss per epoch
    best_epoch: int = -1
    compiled: bool = False

    @torch.no_grad()
    def logits(self, x: np.ndarray) -> np.ndarray:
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
        try:
            z = torch.as_tensor(self.scaler.transform(x)).to(dev)
            with cast():
                return self.model(z).float().cpu().numpy().astype(np.float64)
        finally:
            if was_cpu:
                self.model.to("cpu")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

    def predict(self, x: np.ndarray) -> np.ndarray:
        """(n, 3) probabilities (down, flat, up), temperature-scaled if fitted."""
        return apply_temperature(self.logits(x), self.temperature or 1.0)

    def p_up(self, x: np.ndarray) -> np.ndarray:
        """P(up), isotonic-calibrated if fitted (the meta learner's conviction c)."""
        p = self.predict(x)[:, UP]
        return p if self.iso is None else np.interp(p, *self.iso)

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), d / "weights.pt")
        self.scaler.save(d / "scaler.npz")
        cal = {"temperature": self.temperature, "best_epoch": self.best_epoch,
               "history": self.history}  # fmt: skip
        if self.iso is not None:
            cal["iso"] = [self.iso[0].tolist(), self.iso[1].tolist()]
        (d / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002  third-party code may still read the global RNG


def _maybe_compile(model: nn.Module, plan: DevicePlan,
                   probe: torch.Tensor) -> tuple[nn.Module, bool]:  # fmt: skip
    if not plan.compile:
        return model, False
    try:
        cm = torch.compile(model, dynamic=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cm(probe).float().sum().backward()  # compile errors surface at the first call
        model.zero_grad(set_to_none=True)
        return cm, True
    except Exception as e:  # noqa: BLE001
        log.warning("torch.compile failed on %s, running eager: %s", plan.device, e)
        model.zero_grad(set_to_none=True)
        return model, False


def train_one(build: Builder, x: np.ndarray, y: np.ndarray, inner: Inner, ms: ModelSettings,
              plan: DevicePlan, seed: int, loss: str = "ce") -> Fitted:  # fmt: skip
    """Train one seed on ``inner.fit``, early-stop on ``inner.val``, calibrate on ``inner.cal``."""
    _set_seed(seed)
    rng = np.random.default_rng(seed)
    scaler = Scaler.fit(x[inner.fit])  # training rows only (Q9)
    dev = torch.device(plan.device)
    xs = torch.as_tensor(scaler.transform(x), device=dev)
    binary = loss != "ce"  # `loss` is reused below for the batch loss
    n_out, ydt, off, loss_fn = LOSSES[loss]
    ys = torch.as_tensor(np.asarray(y) + off, dtype=ydt, device=dev)
    model = build(x.shape[1], n_out, ms.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=ms.lr, weight_decay=ms.weight_decay,
                            fused=plan.fused_adamw or None)  # fmt: skip
    fwd, compiled = _maybe_compile(model, plan, xs[inner.fit[: min(8, len(inner.fit))]])
    cast = (lambda: torch.autocast(dev.type, dtype=torch.bfloat16)) if plan.autocast \
        else contextlib.nullcontext  # fmt: skip
    vi = torch.as_tensor(inner.val, device=dev)
    aug = ms.augmentation

    best, best_state, best_epoch, bad, hist = np.inf, None, -1, 0, []
    for epoch in range(ms.max_epochs):
        model.train()
        rows = inner.fit
        if aug.bootstrap:  # resample the fit rows in blocks (training rows only, Q12)
            rows = rows[stationary_bootstrap(len(rows), aug.mean_block, rng)]
        order = rng.permutation(rows)  # shuffle within the fold's fit rows only (Q15)
        for i, start in enumerate(range(0, len(order), ms.batch_size)):
            b = torch.as_tensor(order[start:start + ms.batch_size], device=dev)
            with cast():
                if aug.mixup:  # convex mix of inputs, loss mixed with the same weight
                    lam = mixup_lambda(aug.mixup_alpha, rng)
                    perm = torch.as_tensor(rng.permutation(len(b)), device=dev)
                    out = fwd(lam * xs[b] + (1 - lam) * xs[b][perm]).float()
                    loss = lam * loss_fn(out, ys[b]) + (1 - lam) * loss_fn(out, ys[b][perm])
                else:
                    loss = loss_fn(fwd(xs[b]).float(), ys[b])
                loss = loss / ms.accum_steps
            loss.backward()
            last = start + ms.batch_size >= len(order)
            if (i + 1) % ms.accum_steps == 0 or last:
                nn.utils.clip_grad_norm_(model.parameters(), ms.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad(), cast():
            v = float(loss_fn(fwd(xs[vi]).float(), ys[vi]))
        hist.append(v)
        if v < best - ms.min_delta:
            best, best_epoch, bad = v, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= ms.patience:
                break
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        del best_state
    del opt, xs, ys, vi, fwd
    if compiled:
        torch._dynamo.reset()
    fitted = Fitted(model, scaler, plan.device, history=hist, best_epoch=best_epoch,
                    compiled=compiled)  # fmt: skip
    if not binary:
        if len(inner.cal) and ms.calibration == "temperature":
            y_cal = np.asarray(y, dtype=np.int64)[inner.cal] + off
            fitted.temperature = fit_temperature(fitted.logits(x[inner.cal]), y_cal)
        elif len(inner.cal) and ms.calibration == "isotonic":
            iso = fit_isotonic(fitted.predict(x[inner.cal])[:, UP], np.asarray(y)[inner.cal] == 1)
            fitted.iso = (iso.X_thresholds_, iso.y_thresholds_)
    if dev.type == "cuda":
        fitted.model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
    return fitted


def train_seeds(build: Builder, x, y, inner: Inner, ms: ModelSettings,
                plan: DevicePlan, base_seed: int = 0) -> list[Fitted]:  # fmt: skip
    """``ms.seeds`` independent runs (seeds base_seed, base_seed + 1, ...)."""
    return [train_one(build, x, y, inner, ms, plan, base_seed + k) for k in range(ms.seeds)]


def predict_ensemble(fits: list[Fitted], x: np.ndarray) -> np.ndarray:
    """Mean of the seeds' (calibrated) probabilities."""
    return np.mean([f.predict(x) for f in fits], axis=0)
