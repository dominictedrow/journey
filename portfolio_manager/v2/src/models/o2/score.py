"""Scoring entrypoint for Model O2 (Order book tracker — fill-probability survival model)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from contracts.schemas import SCORES_COLUMNS, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.o2.dataset import O2_UPSTREAM_MODELS, build_o2_batch_from_tables
from src.models.o2.model import O2Model


def score_o2(
    *,
    model: O2Model | Path | str,
    run_times: list[pd.Timestamp] | pd.DatetimeIndex,
    asset_ids: list[str],
    order_book: pd.DataFrame,
    scores: pd.DataFrame | None = None,
    mode: str | None = None,
    sides: list[str] | None = None,
    fold_id: str = "live",
    trained_through: pd.Timestamp | None = None,
    device: str = "cpu",
    out_path: Path | str | None = None,
) -> pd.DataFrame:
    """Score (run_time, asset_id) pairs with a trained O2Model and return SCORES_SCHEMA DataFrame."""
    safe_device = enforce_cpu_when_locked(device)
    o2_model = model if isinstance(model, O2Model) else O2Model.load(model)
    is_live = str(fold_id).lower() == "live"
    sc_df = scores if scores is not None else pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for rt_raw in run_times:
        rt = _to_utc_ts(rt_raw)
        pairs = [(rt, str(aid)) for aid in asset_ids]
        batch = build_o2_batch_from_tables(
            pairs=pairs,
            order_book=order_book,
            scores=sc_df,
            config=o2_model.config,
            mode=mode,
            sides=sides,
            enforce_oof_gap=not is_live,
            allow_live=is_live,
        )
        score_inputs = {mid: batch["score_inputs"].get(mid) for mid in O2_UPSTREAM_MODELS}
        df_rt = o2_model.predict(
            run_time=rt,
            score_inputs=score_inputs,
            raw_inputs=batch["raw_inputs"],
            fold_id=fold_id,
            trained_through=trained_through,
            asset_ids=asset_ids,
            mode=mode,
            sides=sides,
            device=safe_device,
        )
        frames.append(df_rt)

    out_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(SCORES_COLUMNS))
    validate_scores(out_df, enforce_oof_gap=True, allow_live=is_live)
    if out_path is not None:
        write_parquet(out_df, out_path, "scores")
    return out_df
