"""Scoring entrypoint for Model P5 (Fat cap tracker)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from contracts.schemas import SCORES_COLUMNS, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.p5.dataset import extract_p5_features_at_time
from src.models.p5.model import P5Model


def score_p5(
    *,
    model: P5Model | Path | str,
    run_times: list[pd.Timestamp] | pd.DatetimeIndex,
    series: pd.DataFrame,
    p1_scores: pd.DataFrame | None = None,
    p2_scores: pd.DataFrame | None = None,
    p4_scores: pd.DataFrame | None = None,
    scores: pd.DataFrame | None = None,
    fold_id: str = "live",
    trained_through: pd.Timestamp | None = None,
    device: str = "cpu",
    out_path: Path | str | None = None,
) -> pd.DataFrame:
    """Score one or more UTC run_times with a trained P5Model and return SCORES_SCHEMA DataFrame.

    Emits 10 rows per run_time (`output_name="fat_cap_score"`, 1 row per Fat Cap stock).
    """
    safe_device = enforce_cpu_when_locked(device)
    p5_model = model if isinstance(model, P5Model) else P5Model.load(model)
    is_live = str(fold_id).lower() == "live"

    upstream = {
        "P1": p1_scores if p1_scores is not None else scores,
        "P2": p2_scores if p2_scores is not None else scores,
        "P4": p4_scores if p4_scores is not None else scores,
    }

    frames: list[pd.DataFrame] = []
    for rt_raw in run_times:
        rt = _to_utc_ts(rt_raw)
        score_inputs, raw_inputs = extract_p5_features_at_time(
            run_time=rt,
            series=series,
            upstream_scores=upstream,
            config=p5_model.config,
            enforce_oof_gap=not is_live,
            allow_live=is_live,
        )
        df_rt = p5_model.predict(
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
