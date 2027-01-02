"""Point-in-time scoring entry points for Model O4 (Combined verdict).

Strictly consumes ONLY O1/O2/O3 upstream scores and ZERO raw inputs.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, write_parquet
from contracts.validators import _to_utc_ts, validate_scores
from src.models.o4.dataset import (
    O4_CHANNEL_SPECS,
    O4_UPSTREAM_MODELS,
    _build_fast_o4_channel_lookup,
)
from src.models.o4.model import O4Model


def score_o4(
    model: O4Model,
    *,
    scores_df: pd.DataFrame | None,
    asset_ids: Iterable[str],
    run_times: Iterable[pd.Timestamp | str],
    direction_map: dict[tuple[pd.Timestamp, str], str] | None = None,
    fold_id: str = "live",
    trained_through: pd.Timestamp | str | None = None,
    enforce_oof_gap: bool = True,
) -> pd.DataFrame:
    """Generate strictly causal SCORES_SCHEMA rows for Model O4 from O1/O2/O3 scores only."""
    is_live = str(fold_id).lower() == "live"
    tt = _to_utc_ts(trained_through) if trained_through is not None else model.trained_through
    aid_list = [str(a) for a in asset_ids]
    rt_list = [_to_utc_ts(r) for r in run_times]
    lookup = _build_fast_o4_channel_lookup(
        scores_df,
        asset_ids=aid_list,
        enforce_oof_gap=enforce_oof_gap and not is_live,
        allow_live=is_live,
    )

    frames: list[pd.DataFrame] = []
    for rt in rt_list:
        q_ns = int(rt.as_unit("ns").value)
        for aid_s in aid_list:
            sc_in: dict[str, dict[str, tuple[float, int]]] = {mid: {} for mid in O4_UPSTREAM_MODELS}
            for mid, out_name in O4_CHANNEL_SPECS:
                ent = lookup.get((mid, out_name, aid_s))
                if ent is None:
                    sc_in[mid][out_name] = (0.0, 1)
                    continue
                rt_arr, v_arr, ok_arr = ent
                pos = int(np.searchsorted(rt_arr, q_ns, side="right")) - 1
                if pos >= 0 and bool(ok_arr[pos]):
                    sc_in[mid][out_name] = (float(v_arr[pos]), 0)
                else:
                    sc_in[mid][out_name] = (0.0, 1)
            explicit_dir = direction_map.get((rt, aid_s)) if direction_map else None
            df_one = model.predict(
                run_time=rt,
                score_inputs=sc_in,
                raw_inputs={},
                fold_id=fold_id,
                trained_through=tt,
                asset_id=aid_s,
                direction=explicit_dir,
            )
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


def write_o4_scores(df: pd.DataFrame, out_path: Path | str, *, allow_live: bool = False) -> Path:
    """Validate and persist O4 verdict scores to Parquet using the frozen SCORES_SCHEMA."""
    validate_scores(df, enforce_oof_gap=True, allow_live=allow_live)
    return write_parquet(df, out_path, "scores")
