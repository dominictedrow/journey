"""A walk-forward fold's training rows split by date into fit | val | cal (D-068 Q16/Q17).

The outer folds come from ``qt.validation.splits.walk_forward`` (purged, embargoed, never
random). Inside a fold the newest dates are held out: ``val`` for early stopping, then ``cal``
(the newest) for calibration. A row in an earlier part whose label is still open when the next
part starts is purged, so no part trains on a label that overlaps a later part.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qt.common.config import HoldoutCfg
from qt.validation.holdout import check_training


@dataclass(frozen=True)
class Inner:
    fit: np.ndarray
    val: np.ndarray
    cal: np.ndarray


def inner_split(decision, known, train_idx: np.ndarray, val_frac: float, cal_frac: float,
                holdout: HoldoutCfg) -> Inner:  # fmt: skip
    """Split ``train_idx`` (row positions) by unique decision date. Refuses holdout rows."""
    decision = np.asarray(decision, dtype="datetime64[D]")
    known = np.asarray(known, dtype="datetime64[D]")
    train_idx = np.asarray(train_idx)
    check_training(decision[train_idx], holdout)
    check_training(known[train_idx], holdout)
    days = np.unique(decision[train_idx])
    n = len(days)
    n_cal = int(round(n * cal_frac))
    n_val = max(1, int(round(n * val_frac)))
    if n - n_val - n_cal < 1:
        raise ValueError(f"fold too short to split: {n} dates")
    val_start = days[n - n_val - n_cal]
    cal_start = days[n - n_cal] if n_cal else None
    d, k = decision[train_idx], known[train_idx]
    fit = train_idx[(d < val_start) & (k < val_start)]
    if cal_start is None:
        val, cal = train_idx[d >= val_start], train_idx[:0]
    else:
        val = train_idx[(d >= val_start) & (d < cal_start) & (k < cal_start)]
        cal = train_idx[d >= cal_start]
    if not len(fit) or not len(val):
        raise ValueError("fold leaves no fit or validation rows after the purge")
    return Inner(fit, val, cal)
