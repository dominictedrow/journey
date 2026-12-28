"""Point-in-time scoring utilities for Models N3, N4, N5, and N6."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.models.n3_n6.backbone import ADAPTER_NAMES
from src.models.n3_n6.dataset import extract_n3_n6_inputs
from src.models.n3_n6.model import _BaseNewsLoRAModel, empty_scores_df


def score_n3_n6_model(
    model: _BaseNewsLoRAModel,
    *,
    articles_df: pd.DataFrame,
    series_df: pd.DataFrame,
    upstream_scores_df: pd.DataFrame | None,
    run_times: Iterable[pd.Timestamp | str],
    fold_id: str = "live",
    trained_through: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
) -> pd.DataFrame:
    """Generate strictly causal SCORES_SCHEMA predictions for one model in {N3, N4, N5, N6}."""
    is_live = str(fold_id).lower() == "live"
    tt = _to_utc_ts(trained_through) if trained_through is not None else model.trained_through

    frames: list[pd.DataFrame] = []
    for rt in sorted(_to_utc_ts(t) for t in run_times):
        sc_in, raw_in = extract_n3_n6_inputs(
            model_id=model.model_id,
            articles_df=articles_df,
            series_df=series_df,
            upstream_scores_df=upstream_scores_df,
            run_time=rt,
            config=model.config,
        )
        df_one = model.predict(
            run_time=rt,
            score_inputs=sc_in,
            raw_inputs=raw_in,
            fold_id=fold_id,
            trained_through=tt,
        )
        if not df_one.empty:
            frames.append(df_one)

    if not frames:
        return empty_scores_df()

    out = pd.concat(frames, ignore_index=True)[list(SCORES_COLUMNS)]
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    validate_scores(out, enforce_oof_gap=enforce_oof_gap, allow_live=is_live)
    return out


def score_all_n3_n6(
    models: dict[str, _BaseNewsLoRAModel],
    *,
    articles_df: pd.DataFrame,
    series_df: pd.DataFrame,
    upstream_scores_df: pd.DataFrame | None,
    run_times: Iterable[pd.Timestamp | str],
    fold_id: str = "live",
    trained_through: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
) -> pd.DataFrame:
    """Run PIT scoring across all available models in {N3, N4, N5, N6} and concatenate scores."""
    is_live = str(fold_id).lower() == "live"
    frames: list[pd.DataFrame] = []
    for mid in ADAPTER_NAMES:
        if mid not in models:
            continue
        df_m = score_n3_n6_model(
            models[mid],
            articles_df=articles_df,
            series_df=series_df,
            upstream_scores_df=upstream_scores_df,
            run_times=run_times,
            fold_id=fold_id,
            trained_through=trained_through,
            enforce_oof_gap=enforce_oof_gap,
        )
        if not df_m.empty:
            frames.append(df_m)

    if not frames:
        return empty_scores_df()

    out = pd.concat(frames, ignore_index=True)[list(SCORES_COLUMNS)]
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    validate_scores(out, enforce_oof_gap=enforce_oof_gap, allow_live=is_live)
    return out


def write_n3_n6_scores(df: pd.DataFrame, out_path: Path | str, *, allow_live: bool = False) -> Path:
    """Validate and persist N3-N6 scores to Parquet conforming strictly to SCORES_SCHEMA."""
    validate_scores(df, enforce_oof_gap=True, allow_live=allow_live)
    return write_parquet(df, out_path, "scores")
