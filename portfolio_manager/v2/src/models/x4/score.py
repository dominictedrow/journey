"""Point-in-time scoring script for Model X4 (GDP projection — MIDAS regression)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.models.x4.dataset import extract_x4_inputs_from_tables
from src.models.x4.model import X4GDPProjectionModel


def score_x4(
    model: X4GDPProjectionModel,
    series_df: pd.DataFrame,
    scores_df: pd.DataFrame | None,
    run_times: Iterable[pd.Timestamp | str],
    *,
    fold_id: str = "live",
    trained_through: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
) -> pd.DataFrame:
    """Generate strictly causal 10-economy SCORES_SCHEMA predictions for Model X4."""
    is_live = str(fold_id).lower() == "live"
    tt = _to_utc_ts(trained_through) if trained_through is not None else model.trained_through

    frames: list[pd.DataFrame] = []
    for raw_rt in run_times:
        rt = _to_utc_ts(raw_rt)
        score_inputs, raw_inputs = extract_x4_inputs_from_tables(series_df, scores_df, rt, model.config)
        df_one = model.predict(
            run_time=rt,
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            fold_id=fold_id,
            trained_through=tt,
        )
        frames.append(df_one)

    if not frames:
        empty = pd.DataFrame(columns=list(SCORES_COLUMNS))
        empty["value"] = empty["value"].astype("float64")
        empty["missing_flag"] = empty["missing_flag"].astype("int8")
        return coerce_utc_timestamps(empty, ("run_time", "trained_through"))

    out = pd.concat(frames, ignore_index=True)[list(SCORES_COLUMNS)]
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    validate_scores(out, enforce_oof_gap=enforce_oof_gap, allow_live=is_live)
    return out


def write_x4_scores(df: pd.DataFrame, out_path: Path | str, *, allow_live: bool = False) -> Path:
    """Validate and persist X4 scores to Parquet using the frozen SCORES_SCHEMA."""
    validate_scores(df, enforce_oof_gap=True, allow_live=allow_live)
    return write_parquet(df, out_path, "scores")
