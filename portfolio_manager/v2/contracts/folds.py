"""Expanding walk-forward folds with exact XNYS purge gaps and hard sealed test period lock."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from contracts.calendar import subtract_xnys_sessions
from contracts.validators import _require_utc_series, _to_utc_ts
from contracts.wiring import WIRING_TABLE

MIN_SEALED_DAYS = 183


class SealedPeriodError(PermissionError):
    """Raised if code attempts to open the sealed test period before Wave 4."""


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp  # trained_through
    val_start: pd.Timestamp  # strictly >= purge_gap_trading_days XNYS sessions after train_end
    val_end: pd.Timestamp    # strictly >= purge_gap_trading_days XNYS sessions before sealed_start
    purge_gap_trading_days: int


class ExpandingWalkForwardSplitter:
    """Expanding walk-forward splitter enforcing XNYS trading-day purge gaps and sealed holdout lock.

    Defaults:
      - Standard models: purge_gap_trading_days = 10 XNYS sessions
      - X1 (Crypto risk score): purge_gap_trading_days = 20 XNYS sessions
      - Sealed test period: at least 183 calendar days (~6 months) prior to dataset end,
        with val_end also purged by purge_gap_trading_days XNYS sessions before sealed_start so
        labels originating inside validation folds never touch sealed prices.
    """

    def __init__(
        self,
        *,
        purge_gap_trading_days: int = 10,
        model_id: str | None = None,
        sealed_start: pd.Timestamp | str | None = None,
        sealed_min_days: int = MIN_SEALED_DAYS,
    ) -> None:
        min_gap = 10
        if model_id is not None:
            if model_id not in WIRING_TABLE:
                raise ValueError(f"Unknown model_id '{model_id}'.")
            min_gap = WIRING_TABLE[model_id].purge_gap_trading_days
        if purge_gap_trading_days < min_gap:
            raise ValueError(
                f"Purge gap must be at least {min_gap} XNYS trading days"
                + (f" for model {model_id}." if model_id else ".")
            )
        if sealed_min_days < MIN_SEALED_DAYS:
            raise ValueError(f"sealed_min_days cannot be smaller than {MIN_SEALED_DAYS} days (6 months).")
        self.purge_gap_trading_days = int(purge_gap_trading_days)
        self.sealed_min_days = int(sealed_min_days)
        self.sealed_start = _to_utc_ts(sealed_start) if sealed_start is not None else None

    def _validate_timestamps(self, timestamps: pd.Series | pd.DatetimeIndex) -> pd.Series:
        ser = pd.Series(timestamps) if isinstance(timestamps, pd.DatetimeIndex) else timestamps.reset_index(drop=True)
        if ser.empty:
            return ser
        return _require_utc_series(ser, "timestamps", "ExpandingWalkForwardSplitter")

    def resolve_sealed_start(self, max_time: pd.Timestamp) -> pd.Timestamp:
        mt = _to_utc_ts(max_time)
        min_required_cutoff = mt - pd.Timedelta(days=self.sealed_min_days)
        if self.sealed_start is not None:
            # Never allow sealed_start to weaken the minimum 6-month sealed window
            return min(self.sealed_start, min_required_cutoff)
        return min_required_cutoff

    def resolve_usable_end(self, max_time: pd.Timestamp) -> pd.Timestamp:
        """Latest validation timestamp whose forward label window cannot bleed into sealed_start."""
        cutoff = self.resolve_sealed_start(max_time)
        return subtract_xnys_sessions(cutoff, self.purge_gap_trading_days)

    def check_sealed_access(
        self,
        timestamps: pd.Series | pd.DatetimeIndex,
        *,
        max_dataset_time: pd.Timestamp | None = None,
        allow_sealed: bool = False,
    ) -> None:
        ser = self._validate_timestamps(timestamps)
        if allow_sealed or ser.empty:
            return
        ts_max = pd.Timestamp(ser.max()).tz_convert("UTC")
        if max_dataset_time is not None:
            md = _to_utc_ts(max_dataset_time)
            # Never allow spoofing max_dataset_time past actual data to hide sealed dates
            ref_max = min(ts_max, md)
        else:
            ref_max = ts_max
        cutoff = self.resolve_sealed_start(ref_max)
        if (ser >= cutoff).any():
            raise SealedPeriodError(
                f"Access to sealed test period (>= {cutoff.isoformat()}) is blocked until Wave 4."
            )

    def split_yearly(
        self,
        timestamps: pd.Series | pd.DatetimeIndex,
        *,
        min_train_years: int = 3,
        allow_sealed: bool = False,
    ) -> list[WalkForwardFold]:
        """Generate expanding yearly folds strictly purged on XNYS sessions."""
        ser = self._validate_timestamps(timestamps).sort_values().reset_index(drop=True)
        if ser.empty:
            return []
        usable_end = ser.max() if allow_sealed else self.resolve_usable_end(ser.max())
        usable = ser[ser <= usable_end]
        if usable.empty:
            return []

        years = sorted(pd.DatetimeIndex(usable).year.unique())
        if len(years) <= min_train_years:
            return []

        folds: list[WalkForwardFold] = []
        for idx in range(min_train_years, len(years)):
            val_year = years[idx]
            val_dates = usable[pd.DatetimeIndex(usable).year == val_year]
            if val_dates.empty:
                continue
            val_start = pd.Timestamp(val_dates.min()).tz_convert("UTC")
            val_end = pd.Timestamp(val_dates.max()).tz_convert("UTC")
            train_cutoff = subtract_xnys_sessions(val_start, self.purge_gap_trading_days)
            train_dates = usable[usable <= train_cutoff]
            if train_dates.empty:
                continue
            folds.append(
                WalkForwardFold(
                    fold_id=f"wf_{val_year}",
                    train_start=pd.Timestamp(train_dates.min()).tz_convert("UTC"),
                    train_end=pd.Timestamp(train_dates.max()).tz_convert("UTC"),
                    val_start=val_start,
                    val_end=val_end,
                    purge_gap_trading_days=self.purge_gap_trading_days,
                )
            )
        return folds

    def split_n_blocks(
        self,
        timestamps: pd.Series | pd.DatetimeIndex,
        *,
        n_folds: int = 3,
        allow_sealed: bool = False,
    ) -> list[WalkForwardFold]:
        """Expanding block splitter preserving exact XNYS trading-day purge gaps."""
        ser = self._validate_timestamps(timestamps).drop_duplicates().sort_values().reset_index(drop=True)
        if len(ser) < 10:
            return []
        usable_end = ser.max() if allow_sealed else self.resolve_usable_end(ser.max())
        usable = pd.DatetimeIndex(ser[ser <= usable_end])
        if len(usable) < 10:
            return []

        edges = np.linspace(0, len(usable), n_folds + 2, dtype=int)
        folds: list[WalkForwardFold] = []
        for i in range(1, n_folds + 1):
            val_slice = usable[edges[i] : edges[i + 1]]
            if len(val_slice) == 0:
                continue
            val_start = pd.Timestamp(val_slice[0]).tz_convert("UTC")
            val_end = pd.Timestamp(val_slice[-1]).tz_convert("UTC")
            train_cutoff = subtract_xnys_sessions(val_start, self.purge_gap_trading_days)
            train_slice = usable[usable <= train_cutoff]
            if len(train_slice) == 0:
                continue
            folds.append(
                WalkForwardFold(
                    fold_id=f"wf_block_{i}",
                    train_start=pd.Timestamp(train_slice[0]).tz_convert("UTC"),
                    train_end=pd.Timestamp(train_slice[-1]).tz_convert("UTC"),
                    val_start=val_start,
                    val_end=val_end,
                    purge_gap_trading_days=self.purge_gap_trading_days,
                )
            )
        return folds
