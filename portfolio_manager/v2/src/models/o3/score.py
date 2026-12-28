"""Point-in-time scoring and path generation helpers for Model O3."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.models.o3.dataset import extract_o3_inputs_at_time
from src.models.o3.model import O3DiffusionModel


def score_o3(
    model: O3DiffusionModel,
    *,
    series_df: pd.DataFrame,
    order_book_df: pd.DataFrame | None,
    scores_df: pd.DataFrame | None,
    asset_ids: Iterable[str],
    run_times: Iterable[pd.Timestamp | str],
    fold_id: str = "live",
    trained_through: pd.Timestamp | str | None = None,
    n_paths: int | None = None,
    ddim_steps: int | None = None,
    seed: int = 42,
    enforce_oof_gap: bool = True,
    return_paths: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[tuple[str, pd.Timestamp], np.ndarray]]:
    """Generate strictly causal SCORES_SCHEMA rows (and optional raw paths) for Model O3."""
    is_live = str(fold_id).lower() == "live"
    tt = _to_utc_ts(trained_through) if trained_through is not None else model.trained_through

    frames: list[pd.DataFrame] = []
    paths_map: dict[tuple[str, pd.Timestamp], np.ndarray] = {}

    for raw_rt in run_times:
        rt = _to_utc_ts(raw_rt)
        for aid in asset_ids:
            sc_in, raw_in = extract_o3_inputs_at_time(
                run_time=rt,
                asset_id=str(aid),
                series=series_df,
                order_book=order_book_df,
                scores=scores_df,
                config=model.config,
                enforce_oof_gap=enforce_oof_gap and not is_live,
                allow_live=is_live,
            )
            paths, df_one = model.predict_paths_and_scores(
                run_time=rt,
                score_inputs=sc_in,
                raw_inputs=raw_in,
                fold_id=fold_id,
                trained_through=tt,
                n_paths=n_paths,
                ddim_steps=ddim_steps,
                seed=seed,
            )
            frames.append(df_one)
            if return_paths:
                paths_map[(str(aid), rt)] = paths

    if not frames:
        empty = pd.DataFrame(columns=list(SCORES_COLUMNS))
        empty["value"] = empty["value"].astype("float64")
        empty["missing_flag"] = empty["missing_flag"].astype("int8")
        out = coerce_utc_timestamps(empty, ("run_time", "trained_through"))
    else:
        out = pd.concat(frames, ignore_index=True)[list(SCORES_COLUMNS)]
        out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
        validate_scores(out, enforce_oof_gap=enforce_oof_gap, allow_live=is_live)

    if return_paths:
        return out, paths_map
    return out


def write_o3_scores(df: pd.DataFrame, out_path: Path | str, *, allow_live: bool = False) -> Path:
    """Validate and persist O3 summary scores to Parquet using the frozen SCORES_SCHEMA."""
    validate_scores(df, enforce_oof_gap=True, allow_live=allow_live)
    return write_parquet(df, out_path, "scores")
