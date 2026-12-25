"""Reusable future-perturbation point-in-time (PIT) no-lookahead audit harness."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch


@dataclass(frozen=True)
class PitAuditResult:
    """Result of a future-perturbation point-in-time invariance audit."""

    passed: bool
    max_abs_diff: float
    cutoff_index: int
    tolerance: float
    message: str


def _to_numpy(obj: Any) -> np.ndarray:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().astype(np.float64)
    if isinstance(obj, pd.DataFrame):
        return obj.to_numpy(dtype=np.float64)
    if isinstance(obj, pd.Series):
        return obj.to_numpy(dtype=np.float64)
    return np.asarray(obj, dtype=np.float64)


def _default_perturb(
    data: Any,
    cutoff_index: int,
    time_axis: int,
    rng: np.random.Generator,
    scale: float,
) -> Any:
    """Deep-copy ``data`` and corrupt strictly indices ``> cutoff_index`` along ``time_axis``."""
    if isinstance(data, torch.Tensor):
        cloned = data.clone()
        slc = [slice(None)] * cloned.ndim
        slc[time_axis] = slice(cutoff_index + 1, None)
        tail = cloned[tuple(slc)]
        noise = torch.from_numpy(
            rng.normal(loc=0.0, scale=scale, size=tuple(tail.shape))
        ).to(device=cloned.device, dtype=cloned.dtype)
        cloned[tuple(slc)] = tail + noise + scale
        return cloned

    if isinstance(data, np.ndarray):
        cloned = data.copy()
        slc = [slice(None)] * cloned.ndim
        slc[time_axis] = slice(cutoff_index + 1, None)
        tail = cloned[tuple(slc)]
        noise = rng.normal(loc=0.0, scale=scale, size=tail.shape).astype(cloned.dtype)
        cloned[tuple(slc)] = tail + noise + scale
        return cloned

    if isinstance(data, pd.DataFrame):
        cloned = data.copy(deep=True)
        num_cols = cloned.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0 and cutoff_index + 1 < len(cloned):
            n_rows = len(cloned) - (cutoff_index + 1)
            noise = rng.normal(loc=0.0, scale=scale, size=(n_rows, len(num_cols))) + scale
            cloned.iloc[cutoff_index + 1 :, cloned.columns.get_indexer(num_cols)] = (
                cloned.iloc[cutoff_index + 1 :][num_cols].to_numpy(dtype=np.float64) + noise
            )
        return cloned

    raise TypeError(
        f"Unsupported input type {type(data).__name__} for default perturbation; "
        "provide a custom perturb_fn."
    )


def audit_future_perturbation(
    fn: Callable[[Any], Any],
    inputs: Any,
    cutoff_index: int,
    *,
    time_axis: int = 0,
    output_time_axis: int | None = 0,
    perturb_fn: Callable[[Any, int], Any] | None = None,
    atol: float = 1e-6,
    perturb_scale: float = 50.0,
    seed: int = 42,
) -> PitAuditResult:
    """Verify ``fn`` is strictly point-in-time: perturbing inputs at ``> cutoff_index`` must not
    alter outputs at ``<= cutoff_index``.

    Args:
        fn: Callable model or feature transform taking ``inputs`` and returning array/tensor/df.
        inputs: Input sequence/panel/dict.
        cutoff_index: Inclusive time index ``t`` up to which outputs must remain invariant.
        time_axis: Time dimension in ``inputs`` when using default perturbation.
        output_time_axis: Time dimension in output to slice ``[:cutoff_index + 1]``. Set to
            ``None`` if ``fn`` returns a single decision-time output at ``cutoff_index``.
        perturb_fn: Optional custom callable ``(inputs_copy, cutoff_index) -> perturbed_inputs``.
        atol: Maximum permitted absolute difference.
        perturb_scale: Magnitude of future corruption noise.
        seed: Random seed for reproducible audit.
    """
    clean_out = _to_numpy(fn(inputs))

    rng = np.random.default_rng(seed)
    if perturb_fn is not None:
        perturbed_inputs = perturb_fn(copy.deepcopy(inputs), cutoff_index)
    else:
        perturbed_inputs = _default_perturb(
            inputs,
            cutoff_index=cutoff_index,
            time_axis=time_axis,
            rng=rng,
            scale=perturb_scale,
        )

    perturbed_out = _to_numpy(fn(perturbed_inputs))

    if clean_out.shape != perturbed_out.shape:
        return PitAuditResult(
            passed=False,
            max_abs_diff=float("inf"),
            cutoff_index=cutoff_index,
            tolerance=atol,
            message=f"Output shape changed under future perturbation: "
            f"{clean_out.shape} vs {perturbed_out.shape}",
        )

    if output_time_axis is not None:
        slc = [slice(None)] * clean_out.ndim
        slc[output_time_axis] = slice(0, cutoff_index + 1)
        clean_prefix = clean_out[tuple(slc)]
        pert_prefix = perturbed_out[tuple(slc)]
    else:
        clean_prefix = clean_out
        pert_prefix = perturbed_out

    # Treat matching NaNs as equal (e.g. warmup rows), mismatched NaNs as failure
    both_nan = np.isnan(clean_prefix) & np.isnan(pert_prefix)
    any_mismatch_nan = np.isnan(clean_prefix) ^ np.isnan(pert_prefix)
    if np.any(any_mismatch_nan):
        return PitAuditResult(
            passed=False,
            max_abs_diff=float("inf"),
            cutoff_index=cutoff_index,
            tolerance=atol,
            message="PIT violation: NaN pattern changed at <= cutoff_index after future edit",
        )

    diff = np.abs(np.where(both_nan, 0.0, clean_prefix - pert_prefix))
    max_diff = float(np.max(diff)) if diff.size > 0 else 0.0
    passed = max_diff <= atol
    msg = (
        f"PIT audit passed (max_abs_diff={max_diff:.3e} <= {atol:.3e})"
        if passed
        else f"PIT LOOKAHEAD VIOLATION: max_abs_diff={max_diff:.3e} > {atol:.3e} "
        f"at cutoff_index={cutoff_index}"
    )
    return PitAuditResult(
        passed=passed,
        max_abs_diff=max_diff,
        cutoff_index=cutoff_index,
        tolerance=atol,
        message=msg,
    )


def assert_pit_invariant(
    fn: Callable[[Any], Any],
    inputs: Any,
    cutoff_index: int,
    *,
    time_axis: int = 0,
    output_time_axis: int | None = 0,
    perturb_fn: Callable[[Any, int], Any] | None = None,
    atol: float = 1e-6,
    perturb_scale: float = 50.0,
    seed: int = 42,
) -> PitAuditResult:
    """Run ``audit_future_perturbation`` and raise ``AssertionError`` on any lookahead leak."""
    res = audit_future_perturbation(
        fn,
        inputs,
        cutoff_index,
        time_axis=time_axis,
        output_time_axis=output_time_axis,
        perturb_fn=perturb_fn,
        atol=atol,
        perturb_scale=perturb_scale,
        seed=seed,
    )
    if not res.passed:
        raise AssertionError(res.message)
    return res
