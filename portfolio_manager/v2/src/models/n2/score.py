"""Point-in-time scoring script for Model N2 (Market decider)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.models.n1.model import empty_scores_df
from src.models.n2.dataset import extract_n2_inputs
from src.models.n2.model import N2MarketDeciderModel


def score_n2(
    model: N2MarketDeciderModel,
    articles_df: pd.DataFrame,
    n1_scores_df: pd.DataFrame | None,
    run_times: Iterable[pd.Timestamp | str],
    *,
    fold_id: str = "live",
    trained_through: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
) -> pd.DataFrame:
    """Generate strictly causal SCORES_SCHEMA predictions for Model N2 across ``run_times``."""
    is_live = str(fold_id).lower() == "live"
    tt = _to_utc_ts(trained_through) if trained_through is not None else model.trained_through

    frames: list[pd.DataFrame] = []
    for raw_rt in run_times:
        rt = _to_utc_ts(raw_rt)
        sc_inputs, raw_inputs = extract_n2_inputs(articles_df, n1_scores_df, rt, model.config)
        df_one = model.predict(
            run_time=rt,
            score_inputs=sc_inputs,
            raw_inputs=raw_inputs,
            fold_id=fold_id,
            trained_through=tt,
        )
        frames.append(df_one)

    if not frames:
        return empty_scores_df()

    out = pd.concat(frames, ignore_index=True)[list(SCORES_COLUMNS)]
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    validate_scores(out, enforce_oof_gap=enforce_oof_gap, allow_live=is_live)
    return out


def write_n2_scores(df: pd.DataFrame, out_path: Path | str, *, allow_live: bool = False) -> Path:
    """Validate and persist N2 scores to Parquet using the frozen SCORES_SCHEMA."""
    validate_scores(df, enforce_oof_gap=True, allow_live=allow_live)
    return write_parquet(df, out_path, "scores")
