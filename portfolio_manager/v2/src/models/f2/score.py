"""Point-in-time scoring script for Model F2 (Investment amount — SAC / PPO)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.models.f2.env import extract_f2_inputs_at_time
from src.models.f2.model import F2InvestmentAmountModel


def score_f2(
    model: F2InvestmentAmountModel,
    series_df: pd.DataFrame | None,
    scores_df: pd.DataFrame | None,
    run_times: Iterable[pd.Timestamp | str],
    *,
    cash_by_time: Mapping[pd.Timestamp, float | Mapping[str, Any]] | None = None,
    open_positions_by_time: Mapping[pd.Timestamp, Any] | None = None,
    easy_to_borrow_assets: Sequence[str] | None = None,
    fold_id: str = "live",
    trained_through: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
    alts_unlocked_override: bool | None = None,
) -> pd.DataFrame:
    """Generate strictly causal SCORES_SCHEMA target_dollars (+ CASH) predictions for Model F2."""
    is_live = str(fold_id).lower() == "live"
    tt = _to_utc_ts(trained_through) if trained_through is not None else model.trained_through

    frames: list[pd.DataFrame] = []
    for raw_rt in run_times:
        rt = _to_utc_ts(raw_rt)
        cash_val = cash_by_time.get(rt) if cash_by_time is not None else None
        open_pos = open_positions_by_time.get(rt) if open_positions_by_time is not None else None
        score_in, raw_in, aux_info = extract_f2_inputs_at_time(
            series_df,
            scores_df,
            rt,
            cash=cash_val,
            open_positions=open_pos,
            config=model.config,
            enforce_oof_gap=enforce_oof_gap,
            allow_live=is_live,
        )
        df_one = model.predict(
            run_time=rt,
            score_inputs=score_in,
            raw_inputs=raw_in,
            fold_id=fold_id,
            trained_through=tt,
            x1_threshold=aux_info.get("x1_threshold"),
            alts_unlocked_override=alts_unlocked_override,
            easy_to_borrow_assets=easy_to_borrow_assets,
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


def write_f2_scores(df: pd.DataFrame, out_path: Path | str, *, allow_live: bool = False) -> Path:
    """Validate and persist F2 target_dollars scores to Parquet using frozen SCORES_SCHEMA."""
    validate_scores(df, enforce_oof_gap=True, allow_live=allow_live)
    return write_parquet(df, out_path, "scores")
