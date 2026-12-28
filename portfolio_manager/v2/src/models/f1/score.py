"""Point-in-time scoring script for Model F1 (Asset decision — LightGBM ranker)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.models.f1.dataset import extract_f1_inputs_at_time
from src.models.f1.model import F1AssetDecisionModel


def score_f1(
    model: F1AssetDecisionModel,
    series_df: pd.DataFrame,
    scores_df: pd.DataFrame | None,
    run_times: Iterable[pd.Timestamp | str],
    *,
    assets: Sequence[str] | None = None,
    membership_df: pd.DataFrame | None = None,
    portfolio_status_by_time: Mapping[pd.Timestamp, Mapping[str, Any] | pd.DataFrame] | None = None,
    sector_map: Mapping[str, int | float | str] | None = None,
    fold_id: str = "live",
    trained_through: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
    allow_missing_membership: bool = False,
    x1_history: Sequence[float] | np.ndarray | pd.Series | None = None,
    gate_alts: bool = True,
    alt_history_years: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Generate strictly causal SCORES_SCHEMA predictions for Model F1 across ``run_times``."""
    is_live = str(fold_id).lower() == "live"
    tt = _to_utc_ts(trained_through) if trained_through is not None else model.trained_through

    x1_rows = (
        scores_df.loc[
            (scores_df["model_id"] == "X1")
            & (scores_df["output_name"] == "crypto_macro_risk")
            & (scores_df["missing_flag"] == 0)
        ]
        .sort_values("run_time")
        .copy()
        if scores_df is not None and not scores_df.empty
        else pd.DataFrame()
    )

    frames: list[pd.DataFrame] = []
    for raw_rt in run_times:
        rt = _to_utc_ts(raw_rt)
        if x1_history is not None:
            hist_vals = np.asarray(x1_history, dtype=np.float64)
        elif not x1_rows.empty:
            hist_vals = x1_rows.loc[x1_rows["run_time"] <= rt, "value"].to_numpy(dtype=np.float64)
        else:
            hist_vals = np.array([], dtype=np.float64)

        pf_status = portfolio_status_by_time.get(rt) if portfolio_status_by_time else None
        score_in, raw_in, _ = extract_f1_inputs_at_time(
            series_df,
            scores_df,
            rt,
            assets=assets,
            membership_df=membership_df,
            portfolio_status=pf_status,
            sector_map=sector_map,
            config=model.config,
            allow_missing_membership=allow_missing_membership,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=is_live,
            x1_history=hist_vals if model.x1_unlock_threshold is None else None,
            x1_threshold=model.x1_unlock_threshold,
            gate_alts=gate_alts,
            alt_history_years=alt_history_years,
        )
        df_one = model.predict(
            run_time=rt,
            score_inputs=score_in,
            raw_inputs=raw_in,
            fold_id=fold_id,
            trained_through=tt,
        )
        if not df_one.empty:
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


def write_f1_scores(df: pd.DataFrame, out_path: Path | str, *, allow_live: bool = False) -> Path:
    """Validate and persist F1 scores to Parquet using the frozen SCORES_SCHEMA."""
    validate_scores(df, enforce_oof_gap=True, allow_live=allow_live)
    return write_parquet(df, out_path, "scores")
