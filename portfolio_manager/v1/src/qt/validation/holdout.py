"""Sealed holdout guard (component doc §5.3, Q4).

The last 12 months (a fixed date in config, never "now - 12 months") are off limits:
- scoring a holdout row raises unless ``validation.holdout.unlock`` is true (go-live only);
- training on a holdout row always raises, flag or not.
"""

from __future__ import annotations

import numpy as np

from qt.common.config import HoldoutCfg


class HoldoutError(RuntimeError):
    pass


def _as_days(dates) -> np.ndarray:
    return np.asarray(dates, dtype="datetime64[D]")


def in_holdout(decision_dates, cfg: HoldoutCfg) -> np.ndarray:
    return _as_days(decision_dates) >= np.datetime64(cfg.start, "D")


def check_scoring(decision_dates, cfg: HoldoutCfg) -> None:
    if not cfg.unlock and in_holdout(decision_dates, cfg).any():
        raise HoldoutError(
            f"refusing to score rows on/after the sealed holdout ({cfg.start}); "
            "validation.holdout.unlock is for the go-live decision only"
        )


def check_training(decision_dates, cfg: HoldoutCfg) -> None:
    if in_holdout(decision_dates, cfg).any():
        raise HoldoutError(
            f"training rows inside the sealed holdout ({cfg.start}) are never allowed"
        )
