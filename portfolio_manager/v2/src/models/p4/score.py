"""Scoring entrypoint for Model P4 (Commodity tracker)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from contracts.schemas import SCORES_COLUMNS, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.p4.dataset import extract_p4_features_at_time
from src.models.p4.model import P4Model


def score_p4(
    *,
    model: P4Model | Path | str,
    run_times: list[pd.Timestamp] | pd.DatetimeIndex,
    series: pd.DataFrame,
    p1_scores: pd.DataFrame | None = None,
    p3_scores: pd.DataFrame | None = None,
    scores: pd.DataFrame | None = None,
    fold_id: str = "live",
    trained_through: pd.Timestamp | None = None,
    device: str = "cpu",
    out_path: Path | str | None = None,
) -> pd.DataFrame:
    """Score one or more UTC run_times with a trained P4Model and return SCORES_SCHEMA DataFrame.

    Emits 7 rows per run_time: 6 `commodity_score` rows plus 1 `commodity_market_score` row
    (`asset_id="COMMODITIES"`) equal to the arithmetic mean of the 6 commodity scores.
    """
    safe_device = enforce_cpu_when_locked(device)
    p4_model = model if isinstance(model, P4Model) else P4Model.load(model)
    is_live = str(fold_id).lower() == "live"

    upstream = {
        "P1": p1_scores if p1_scores is not None else scores,
        "P3": p3_scores if p3_scores is not None else scores,
    }

    frames: list[pd.DataFrame] = []
    for rt_raw in run_times:
        rt = _to_utc_ts(rt_raw)
        score_inputs, raw_inputs = extract_p4_features_at_time(
            run_time=rt,
            series=series,
            upstream_scores=upstream,
            config=p4_model.config,
            enforce_oof_gap=not is_live,
            allow_live=is_live,
        )
        df_rt = p4_model.predict(
            run_time=rt,
            score_inputs=score_inputs,
            raw_inputs=raw_inputs,
            fold_id=fold_id,
            trained_through=trained_through,
            device=safe_device,
        )
        frames.append(df_rt)

    out_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(SCORES_COLUMNS))
    validate_scores(out_df, enforce_oof_gap=True, allow_live=is_live)
    if out_path is not None:
        write_parquet(out_df, out_path, "scores")
    return out_df
