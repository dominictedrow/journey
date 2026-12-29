"""Scoring entrypoint for Model O2 (Order book tracker — fill-probability survival model)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from contracts.schemas import SCORES_COLUMNS, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.lock import enforce_cpu_when_locked
from src.models.o2.dataset import (
    O2_MODEL_OUTPUTS,
    O2_SCORE_SLOTS,
    O2_UPSTREAM_MODELS,
    extract_o2_score_arrays,
    normalize_o2_order_book_input,
)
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

    rts = [_to_utc_ts(rt_raw) for rt_raw in run_times]
    aids = [str(aid) for aid in asset_ids]
    n_aids = len(aids)
    if not rts or not aids:
        out_df = pd.DataFrame(columns=list(SCORES_COLUMNS))
        if out_path is not None:
            write_parquet(out_df, out_path, "scores")
        return out_df

    raw_score_map: dict[str, Any] = {}
    if not sc_df.empty:
        validate_scores(sc_df, enforce_oof_gap=not is_live, allow_live=is_live)
        for mid in O2_UPSTREAM_MODELS:
            sub = sc_df.loc[sc_df["model_id"] == mid]
            raw_score_map[mid] = sub if not sub.empty else None
    else:
        for mid in O2_UPSTREAM_MODELS:
            raw_score_map[mid] = None

    all_rts = [rt for rt in rts for _ in aids]
    all_aids = [aid for _ in rts for aid in aids]
    sv_all, sf_all = extract_o2_score_arrays(
        raw_score_map,
        batch_size=len(all_rts),
        asset_ids=all_aids,
        run_times=all_rts,
        enforce_oof_gap=not is_live,
        allow_live=is_live,
        skip_validate=True,
    )
    slot_index = {slot: idx for idx, slot in enumerate(O2_SCORE_SLOTS)}

    frames: list[pd.DataFrame] = []
    for r_i, rt in enumerate(rts):
        lo = r_i * n_aids
        hi = lo + n_aids
        ob_dict = normalize_o2_order_book_input(
            order_book,
            config=o2_model.config,
            asset_ids=aids,
            run_times=[rt] * n_aids,
            mode=mode,
            sides=sides,
        )
        score_inputs = {
            mid: {
                "value": sv_all[lo:hi, [slot_index[(mid, out)] for out in O2_MODEL_OUTPUTS[mid]]],
                "missing_flag": sf_all[lo:hi, [slot_index[(mid, out)] for out in O2_MODEL_OUTPUTS[mid]]],
            }
            for mid in O2_UPSTREAM_MODELS
        }
        df_rt = o2_model.predict(
            run_time=rt,
            score_inputs=score_inputs,
            raw_inputs={"recent_order_book": ob_dict},
            fold_id=fold_id,
            trained_through=trained_through,
            asset_ids=aids,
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
