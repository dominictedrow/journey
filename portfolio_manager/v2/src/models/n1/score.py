"""Point-in-time scoring script for Model N1 (News filter)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.models.n1.dataset import extract_n1_raw_inputs
from src.models.n1.model import N1NewsFilterModel, empty_scores_df


def score_n1(
    model: N1NewsFilterModel,
    articles_df: pd.DataFrame,
    run_times: Iterable[pd.Timestamp | str],
    *,
    fold_id: str = "live",
    trained_through: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
) -> pd.DataFrame:
    """Generate strictly causal article-level SCORES_SCHEMA predictions for Model N1."""
    is_live = str(fold_id).lower() == "live"
    tt = _to_utc_ts(trained_through) if trained_through is not None else model.trained_through

    frames: list[pd.DataFrame] = []
    prev_rt: pd.Timestamp | None = None
    sorted_rts = sorted(_to_utc_ts(rt) for rt in run_times)
    for rt in sorted_rts:
        raw_inputs = extract_n1_raw_inputs(
            articles_df,
            rt,
            model.config,
            last_run_time=prev_rt,
        )
        df_one = model.predict(
            run_time=rt,
            score_inputs={},
            raw_inputs=raw_inputs,
            fold_id=fold_id,
            trained_through=tt,
        )
        if not df_one.empty:
            frames.append(df_one)
        prev_rt = rt

    if not frames:
        return empty_scores_df()

    out = pd.concat(frames, ignore_index=True)[list(SCORES_COLUMNS)]
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    validate_scores(out, enforce_oof_gap=enforce_oof_gap, allow_live=is_live)
    return out


def write_n1_scores(df: pd.DataFrame, out_path: Path | str, *, allow_live: bool = False) -> Path:
    """Validate and persist N1 scores to Parquet using the frozen SCORES_SCHEMA."""
    validate_scores(df, enforce_oof_gap=True, allow_live=allow_live)
    return write_parquet(df, out_path, "scores")
