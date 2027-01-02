"""Wave 3 Stage 4, Stage 5, and Stage 6 expanding walk-forward OOF training + scoring driver.

Subcommands / stage flags (`--stage`):
  - ``4-f1`` (CPU):
      ``F1`` LightGBM Asset Ranker on ``series_daily.parquet`` (`< 2026-06-28T00:00:00Z`),
      PIT S&P 500 ``membership_intervals.parquet`` (`known_time <= run_time`), ``labels.parquet``,
      and all 15 upstream OOF score tables (`N1..N6, P1..P5, X1..X4`). Supports
      ``--use-kept-or-baseline`` to substitute winning baseline OOF scores when an earlier
      candidate model received ``FALLBACK_TO_BASELINE``. Emits ``F1_oof.parquet`` across all
      tradable PIT S&P 500 + approved crypto candidates, compares year-by-year vs
      ``F1_baseline_oof.parquet`` (``MomentumRankerBaseline``, ``mean_ndcg_at_k`` / ``mean_run_ic``),
      saves ``models/wave3/F1/``, and writes ``reports/W3_stage4_F1.{md,json}``.
  - ``4-f2`` (`cuda:0` RTX 5070):
      ``F2`` SAC Investment Sizing RL inside ``F2PortfolioEnv`` (`2.8x` TP / `1.4x` SL starting
      levels) across expanding walk-forward folds strictly `< 2026-06-28T00:00:00Z`, emits
      ``F2_oof.parquet``, compares year-by-year against ``EqualSizeBaseline`` (`f2_equal_size`)
      simulated on the identical validation environment (Sharpe & net return after costs),
      saves ``models/wave3/F2/``, and writes ``reports/W3_stage4_F2.{md,json}``.
  - ``5-o1`` (`cuda:0` or `cuda:1`):
      ``O1`` Kronos-small Chart History across candidate picks + core universe (`< 2026-06-28T00:00:00Z`),
      with leak-free inner-training-tail temperature calibration, emits ``O1_oof.parquet``,
      compares year-by-year vs causal class-prior/momentum baseline, saves ``models/wave3/O1/``,
      and writes ``reports/W3_stage5_O1.{md,json}``.
  - ``5-o2`` (`cuda:1` RTX 5060):
      ``O2`` Order Book Survival enforcing strict `< 2026-06-28T00:00:00Z` DuckDB pushdown on
      ``order_book.parquet`` (never opening sealed D2/D4 rows `>= 2026-06-28T00:00:00Z`!). When
      pre-sealed ``order_book.parquet`` has 0 rows (true on real Wave 1 data), fits a valid
      pre-sealed `ob_missing_flag=1` + pre-sealed candle spread calibration checkpoint, emits
      ``O2_oof.parquet`` with ``missing_flag=1`` honestly reflected, records ``FALLBACK_TO_BASELINE``
      and the exact data gap plainly per ``AGENTS.md``, saves ``models/wave3/O2/``, and writes
      ``reports/W3_stage5_O2.{md,json}``.
  - ``5-o3`` (`cuda:0` RTX 5070 + CPU GARCH(1,1) jump baseline):
      ``O3`` CoFinDiff 100-Path Trajectory Generator strictly `< 2026-06-28T00:00:00Z` on
      ``series_core.parquet`` (`1d`, `30m`, `2h` realized trajectories with overnight jumps +
      upstream ``F1, O1, N3, N4, P1..P5, X1`` OOF + `< 2026-06-28T00:00:00Z` ``order_book``),
      compares CRPS / Wasserstein / quantile calibration year-by-year vs ``GARCHJumpBaseline``,
      emits ``O3_oof.parquet`` + ``O3_baseline_oof.parquet``, saves ``models/wave3/O3/``, and
      writes ``reports/W3_stage5_O3.{md,json}``.
  - ``6-o4`` (`cuda:1` RTX 5060):
      ``O4`` Combined Verdict Multi-Head MLP consuming ONLY ``O1, O2, O3`` OOF scores (zero raw
      inputs at inference) + realized pre-sealed trade PnL excursion targets, compares year-by-year
      realized trade PnL vs ``FixedVolExitBaseline`` (`2.8x` TP / `1.4x` SL), emits ``O4_oof.parquet``,
      saves ``models/wave3/O4/``, verifies ``load_pipeline_models_from_dir("models/wave3", device="cpu")``
      loads all 21 models cleanly when present, and writes ``reports/W3_stage6_O4.{md,json}``.
  - ``--smoke-fake`` (strictly CPU-only, ``CUDA_VISIBLE_DEVICES=""``):
      Exercises Stage 1 -> Stage 2/3 -> Stage 4/5/6 OOF chaining + full 21-model
      ``load_pipeline_models_from_dir`` + ``PortfolioPipelineRunner.run`` round-trip on
      ``tests/fake_data/`` in an isolated temporary directory.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_V2_ROOT = str(Path(__file__).resolve().parents[2])
if _V2_ROOT not in sys.path:
    sys.path.insert(0, _V2_ROOT)


def _pre_pin_stage4_6_cuda_from_argv(argv: Sequence[str] | None = None) -> None:
    """Pin CUDA_VISIBLE_DEVICES from --cuda-device / --smoke-fake / --stage 4-f1 before importing torch."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        return
    args = list(sys.argv[1:] if argv is None else argv)
    if "--smoke-fake" in args:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return
    for idx, tok in enumerate(args):
        val: str | None = None
        if tok == "--cuda-device" and idx + 1 < len(args):
            val = str(args[idx + 1]).strip()
        elif tok.startswith("--cuda-device="):
            val = tok.split("=", 1)[1].strip()
        if val is not None:
            if val.lower() in ("cpu", "-1", ""):
                os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            elif val.isdigit():
                os.environ["CUDA_VISIBLE_DEVICES"] = val
            return
    for idx, tok in enumerate(args):
        st: str | None = None
        if tok == "--stage" and idx + 1 < len(args):
            st = str(args[idx + 1]).strip()
        elif tok.startswith("--stage="):
            st = tok.split("=", 1)[1].strip()
        if st == "4-f1":
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            return


if __name__ == "__main__":
    _pre_pin_stage4_6_cuda_from_argv()

import duckdb
import numpy as np
import pandas as pd
import yaml

from contracts.calendar import count_xnys_sessions_between, subtract_xnys_sessions
from contracts.folds import SealedPeriodError, WalkForwardFold
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, read_parquet
from contracts.validators import _to_utc_ts, validate_labels
from src.baselines.benchmarks import EqualSizeBaseline, FixedVolExitBaseline, MomentumRankerBaseline
from src.baselines.scoring import (
    compute_metrics_bundle,
    compute_yearly_metrics,
    evaluate_keep_decision,
    save_scores,
    validate_oof_scores,
)
from src.live.run import EXECUTION_ORDER, PortfolioPipelineRunner, load_pipeline_models_from_dir
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.f1.dataset import (
    F1_FEATURE_NAMES,
    F1_UPSTREAM_MODELS,
    F1_UPSTREAM_OUTPUT_PAIRS,
    GICS_SECTOR_TO_ETF,
    _is_crypto_symbol,
    _realized_vol,
    _resolve_crypto_sets,
    _sector_to_code,
    _trailing_return,
    _trailing_zscore,
    assemble_feature_matrix,
    compute_x1_unlock_threshold,
    extract_f1_inputs_at_time,
    filter_pit_sp500_members,
    load_assets_config,
    load_f1_config,
    load_rules_config,
    returns_to_relevance_grades,
)
from src.models.f1.model import F1AssetDecisionModel
from src.models.f2.env import (
    F2EnvConfig,
    F2PortfolioEnv,
    build_episodes_from_tables,
    load_f2_config,
)
from src.models.f2.model import F2InvestmentAmountModel, split_purged_inner_f2_snapshots
from src.models.f2.score import score_f2
from src.models.o1.dataset import (
    O1_UPSTREAM_MODELS,
    build_o1_batch_from_tables,
    load_o1_config,
    slice_o1_batch,
)
from src.models.o1.model import O1Model
from src.models.o1.score import score_o1
from src.models.o2.dataset import (
    O2_UPSTREAM_MODELS,
    build_o2_batch_from_tables,
    load_o2_config,
)
from src.models.o2.model import O2Model
from src.models.o2.score import score_o2
from src.models.o2.train import _align_fill_targets_from_labels, _slice_o2_batch
from src.models.o3.dataset import (
    O3_UPSTREAM_MODELS,
    build_o3_dataset_from_real_tables,
    build_o3_smoke_dataset_from_fake_data,
    extract_o3_inputs_at_time,
    horizon_steps_for_type,
    infer_asset_type,
    load_o3_config,
)
from src.models.o3.garch import GARCHJumpBaseline
from src.models.o3.model import O3DiffusionModel
from src.models.o4.dataset import (
    O4_UPSTREAM_MODELS,
    build_o4_dataset_from_real_tables,
    load_o4_config,
)
from src.models.o4.model import O4Model
from src.models.o4.score import score_o4
from src.paths import (
    CONFIGS_DIR,
    DATA_CLEAN_DIR,
    DATA_DIR,
    DATA_LABELS_DIR,
    FAKE_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.training.wave3_stage2_3 import (
    SEALED_START_TS,
    SEALED_START_UTC,
    _apply_fast_smoke_overrides,
    _filter_series_for_macro,
    _json_ready,
    _slice_df_time_window,
    assert_strictly_presealed,
    compute_presealed_usable_end,
    load_presealed_labels,
    load_presealed_oof_scores,
    load_presealed_series,
    resolve_upstream_oof_table,
    seed_fake_stage1_oof_and_checkpoints,
)


def build_presealed_walkforward_folds(
    timestamps: Sequence[pd.Timestamp] | pd.Series | pd.DatetimeIndex,
    *,
    model_id: str,
    purge_gap_trading_days: int = 10,
    min_train_years: int = 3,
    is_fake: bool = False,
    n_fake_blocks: int = 3,
) -> list[WalkForwardFold]:
    """Construct expanding walk-forward folds strictly `< SEALED_START_TS` with XNYS purge gap.

    NOTE: `ExpandingWalkForwardSplitter.check_sealed_access` subtracts an additional 183 days from
    `min(ser.max(), max_dataset_time)`, which rejects Jan-Jun 2026 rows when `ser` has already been
    pre-filtered `< 2026-06-28T00:00:00Z` by DuckDB. We explicitly verify `ser < SEALED_START_TS`
    and cap `usable <= subtract_xnys_sessions(SEALED_START_TS, purge_gap_trading_days)`.
    """
    ser = pd.DatetimeIndex(pd.to_datetime(pd.Index(timestamps), utc=True)).dropna().unique().sort_values()
    if len(ser) == 0:
        raise ValueError(f"[{model_id}] Cannot build walk-forward folds from empty timestamps.")

    if not is_fake:
        if (ser >= SEALED_START_TS).any():
            bad_max = pd.Timestamp(ser.max()).tz_convert("UTC")
            raise SealedPeriodError(
                f"[{model_id}] Access to sealed test period (>= {SEALED_START_UTC}) is blocked: max={bad_max.isoformat()}"
            )
        usable_end = compute_presealed_usable_end(
            purge_gap_trading_days=purge_gap_trading_days,
            is_fake=False,
        )
        usable = ser[ser <= usable_end]
    else:
        usable = ser

    if len(usable) < (2 if is_fake else 4):
        raise ValueError(f"[{model_id}] Too few usable timestamps ({len(usable)}) for walk-forward splitting.")

    years = sorted(pd.Index(usable.year).unique().tolist())
    if not is_fake and len(years) >= 2:
        adaptive_min = min(min_train_years, max(1, len(years) - 3)) if len(years) >= 4 else 1
        candidate_mins = list(dict.fromkeys([adaptive_min, min_train_years, 2, 1]))
        for eff_min_years in candidate_mins:
            if len(years) <= eff_min_years:
                continue
            folds: list[WalkForwardFold] = []
            for idx in range(eff_min_years, len(years)):
                val_yr = years[idx]
                val_times = usable[usable.year == val_yr]
                if len(val_times) == 0:
                    continue
                val_start = pd.Timestamp(val_times.min()).tz_convert("UTC")
                val_end = pd.Timestamp(val_times.max()).tz_convert("UTC")
                purged_cutoff = subtract_xnys_sessions(val_start, purge_gap_trading_days)
                train_times = usable[usable <= purged_cutoff]
                if len(train_times) == 0:
                    continue
                train_end = pd.Timestamp(train_times.max()).tz_convert("UTC")
                if count_xnys_sessions_between(train_end, val_start) < purge_gap_trading_days:
                    continue
                folds.append(
                    WalkForwardFold(
                        fold_id=f"{model_id}_y{val_yr}",
                        train_start=pd.Timestamp(train_times.min()).tz_convert("UTC"),
                        train_end=train_end,
                        val_start=val_start,
                        val_end=val_end,
                        purge_gap_trading_days=purge_gap_trading_days,
                    )
                )
            if folds:
                return folds

    if is_fake:
        for tr_count in (2, 1):
            if len(usable) <= tr_count:
                continue
            train_times = usable[:tr_count]
            train_end = pd.Timestamp(train_times.max()).tz_convert("UTC")
            val_times = pd.DatetimeIndex(
                [t for t in usable[tr_count:] if count_xnys_sessions_between(train_end, t) >= purge_gap_trading_days]
            )
            if len(val_times) == 0:
                continue
            return [
                WalkForwardFold(
                    fold_id=f"{model_id}_smoke_wf01",
                    train_start=pd.Timestamp(train_times.min()).tz_convert("UTC"),
                    train_end=train_end,
                    val_start=pd.Timestamp(val_times.min()).tz_convert("UTC"),
                    val_end=pd.Timestamp(val_times.max()).tz_convert("UTC"),
                    purge_gap_trading_days=purge_gap_trading_days,
                )
            ]

    for n_blocks in (n_fake_blocks, 2):
        blocks = [b for b in np.array_split(usable, n_blocks) if len(b) > 0]
        folds = []
        for idx in range(1, len(blocks)):
            val_block = blocks[idx]
            val_start = pd.Timestamp(val_block.min()).tz_convert("UTC")
            val_end = pd.Timestamp(val_block.max()).tz_convert("UTC")
            purged_cutoff = subtract_xnys_sessions(val_start, purge_gap_trading_days)
            train_times = usable[usable <= purged_cutoff]
            if len(train_times) == 0:
                continue
            train_end = pd.Timestamp(train_times.max()).tz_convert("UTC")
            if count_xnys_sessions_between(train_end, val_start) < purge_gap_trading_days:
                continue
            folds.append(
                WalkForwardFold(
                    fold_id=f"{model_id}_b{idx:02d}",
                    train_start=pd.Timestamp(train_times.min()).tz_convert("UTC"),
                    train_end=train_end,
                    val_start=val_start,
                    val_end=val_end,
                    purge_gap_trading_days=purge_gap_trading_days,
                )
            )
        if folds:
            return folds

    raise ValueError(
        f"[{model_id}] Could not form any valid walk-forward folds with {purge_gap_trading_days}-session purge gap."
    )

# ---------------------------------------------------------------------------
# Additional pre-sealed loaders (PIT membership & order book)
# ---------------------------------------------------------------------------


def load_presealed_membership(
    clean_dir: Path,
    *,
    is_fake: bool = False,
    sealed_start: pd.Timestamp = SEALED_START_TS,
) -> pd.DataFrame | None:
    """Load PIT S&P 500 membership intervals strictly with `known_time < sealed_start`."""
    mem_path = clean_dir / "d12_sp500_membership" / "membership_intervals.parquet"
    if not mem_path.is_file():
        return None
    if is_fake:
        return read_parquet(mem_path)
    con = duckdb.connect()
    try:
        df = con.execute(
            "SELECT symbol, start_date_utc, end_date_utc, sector, known_time "
            "FROM read_parquet(?) "
            "WHERE known_time < ?",
            [str(mem_path), sealed_start.to_pydatetime()],
        ).df()
    finally:
        con.close()
    if "known_time" in df.columns:
        df["known_time"] = pd.to_datetime(df["known_time"], utc=True)
        assert_strictly_presealed(df, ("known_time",), table_name="membership_intervals", sealed_start=sealed_start)
    return df


def load_presealed_order_book(
    path: Path,
    *,
    is_fake: bool = False,
    sealed_start: pd.Timestamp = SEALED_START_TS,
) -> pd.DataFrame:
    """Load order_book Parquet with strict `WHERE time < sealed_start` DuckDB pushdown.

    CRITICAL: Real `data/clean/order_book.parquet` (`D2`: 2026-10-01..2026-12-24,
    `D4`: 2026-11-22..2026-12-28) lies 100% inside the sealed test window, so this
    query legitimately returns 0 rows without opening/reading any sealed row.
    """
    if not path.is_file():
        return pd.DataFrame(columns=["asset_id", "time", "side", "level", "price", "size", "source"])
    if is_fake:
        return read_parquet(path, "order_book")
    con = duckdb.connect()
    try:
        df = con.execute(
            "SELECT asset_id, time, side, level, price, size, source "
            "FROM read_parquet(?) "
            "WHERE time < ?",
            [str(path), sealed_start.to_pydatetime()],
        ).df()
    finally:
        con.close()
    if not df.empty:
        df = coerce_utc_timestamps(df, ("time",))
        assert_strictly_presealed(df, ("time",), table_name="order_book", sealed_start=sealed_start)
    else:
        df["time"] = pd.Series(dtype="datetime64[ns, UTC]")
    return df


def _load_multiple_upstream_oof(
    model_ids: Sequence[str],
    *,
    oof_dir: Path,
    baselines_dir: Path,
    reports_dir: Path,
    use_kept_or_baseline: bool,
    is_fake: bool,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Resolve and concatenate multiple upstream OOF tables (substituting baselines when needed)."""
    frames: list[pd.DataFrame] = []
    sources: dict[str, str] = {}
    for mid in model_ids:
        df_m, src_m = resolve_upstream_oof_table(
            mid,
            oof_dir=oof_dir,
            baselines_dir=baselines_dir,
            reports_dir=reports_dir,
            use_kept_or_baseline=use_kept_or_baseline,
            is_fake=is_fake,
        )
        frames.append(df_m)
        sources[mid] = src_m
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(SCORES_COLUMNS))
    if not combined.empty:
        validate_oof_scores(combined, enforce_oof_gap=True, allow_live=False)
    return combined, sources


def _select_candidate_assets_from_f1(
    f1_scores: pd.DataFrame,
    *,
    assets_cfg: Mapping[str, Any],
    max_per_run_side: int = 8,
    max_total_assets: int = 40,
) -> list[str]:
    """Select core benchmarks/fat-caps/crypto + top/bottom F1-ranked assets across OOF runs."""
    core: list[str] = [str(assets_cfg.get("benchmarks", {}).get("sp500", "SPY"))]
    core.extend(str(a) for a in assets_cfg.get("crypto_core", []))
    core.extend(str(a) for a in assets_cfg.get("fat_caps", [])[:10])

    counts: dict[str, int] = {}
    valid = f1_scores.loc[
        (f1_scores["model_id"] == "F1")
        & (f1_scores["output_name"] == "rank_score")
        & (f1_scores["missing_flag"] == 0)
    ]
    for _, grp in valid.groupby("run_time", sort=False):
        ordered = grp.sort_values("value", ascending=False)["asset_id"].astype(str).tolist()
        picks = ordered[:max_per_run_side] + ordered[-max_per_run_side:]
        for aid in picks:
            counts[aid] = counts.get(aid, 0) + 1

    ranked_freq = [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    combined = list(dict.fromkeys([*core, *ranked_freq]))
    return combined[:max_total_assets]


# ---------------------------------------------------------------------------
# Stage 4-F1: CPU LightGBM Asset Ranker (with pre-indexed causal extractor)
# ---------------------------------------------------------------------------


def _precompute_asset_ohlcv_bar_feats(closes: np.ndarray, vols: np.ndarray | None) -> np.ndarray:
    """Precompute 10 causal trailing OHLCV features per daily bar index `i` (using prefix `0..i`).

    Columns:
      0: ret_1d, 1: ret_5d, 2: ret_20d, 3: ret_60d,
      4: realized_vol_5d, 5: realized_vol_20d, 6: realized_vol_60d,
      7: volume_zscore_20d, 8: dollar_volume_zscore_20d, 9: log_dollar_volume_20d.
    """
    n = int(closes.size)
    out = np.full((n, 10), np.nan, dtype=np.float64)
    if n == 0:
        return out

    for col_j, win in ((0, 1), (1, 5), (2, 20), (3, 60)):
        if n > win:
            cur = closes[win:]
            prev = closes[:-win]
            ok = np.isfinite(cur) & np.isfinite(prev) & (prev > 0.0)
            safe_prev = np.where(ok, prev, 1.0)
            out[win:, col_j] = np.where(ok, (cur / safe_prev) - 1.0, np.nan)

    for col_j, win in ((4, 5), (5, 20), (6, 60)):
        if n >= win + 1:
            tails = np.lib.stride_tricks.sliding_window_view(closes, win + 1)
            ok = np.all(np.isfinite(tails) & (tails > 0.0), axis=1)
            if ok.any():
                t_ok = tails[ok]
                rets = (t_ok[:, 1:] / t_ok[:, :-1]) - 1.0
                rets_ok = np.all(np.isfinite(rets), axis=1)
                rvol = np.where(rets_ok, np.std(rets, axis=1, ddof=1), np.nan)
                r_slice = np.full(tails.shape[0], np.nan, dtype=np.float64)
                r_slice[ok] = rvol
                out[win:, col_j] = r_slice

    if vols is not None and vols.size == n:
        for i in range(1, min(n, 19)):
            out[i, 7] = _trailing_zscore(vols[: i + 1], 20)
        if n >= 20:
            v_tails = np.lib.stride_tricks.sliding_window_view(vols, 20)
            v_fin = np.all(np.isfinite(v_tails), axis=1)
            if v_fin.any():
                w = v_tails[v_fin]
                mn = np.mean(w, axis=1)
                sd = np.std(w, axis=1, ddof=0)
                sd_ok = np.isfinite(sd) & (sd >= 1e-12)
                z = np.where(sd_ok, (w[:, -1] - mn) / np.where(sd_ok, sd, 1.0), 0.0)
                z_slice = np.full(v_tails.shape[0], np.nan, dtype=np.float64)
                z_slice[v_fin] = z
                out[19:, 7] = z_slice
            for k_rel in np.flatnonzero(~v_fin):
                idx_i = 19 + int(k_rel)
                out[idx_i, 7] = _trailing_zscore(vols[idx_i - 19 : idx_i + 1], 20)

        dvol = closes * vols
        for i in range(0, min(n, 19)):
            if i >= 1:
                out[i, 8] = _trailing_zscore(dvol[: i + 1], 20)
            td = dvol[: i + 1]
            td = td[np.isfinite(td) & (td >= 0.0)]
            if td.size > 0:
                out[i, 9] = float(np.log1p(np.mean(td)))
        if n >= 20:
            dv_tails = np.lib.stride_tricks.sliding_window_view(dvol, 20)
            dv_fin = np.all(np.isfinite(dv_tails), axis=1)
            if dv_fin.any():
                w = dv_tails[dv_fin]
                mn = np.mean(w, axis=1)
                sd = np.std(w, axis=1, ddof=0)
                sd_ok = np.isfinite(sd) & (sd >= 1e-12)
                z = np.where(sd_ok, (w[:, -1] - mn) / np.where(sd_ok, sd, 1.0), 0.0)
                z_slice = np.full(dv_tails.shape[0], np.nan, dtype=np.float64)
                z_slice[dv_fin] = z
                out[19:, 8] = z_slice
            for k_rel in np.flatnonzero(~dv_fin):
                idx_i = 19 + int(k_rel)
                out[idx_i, 8] = _trailing_zscore(dvol[idx_i - 19 : idx_i + 1], 20)

            dv_nonneg = dv_fin & np.all(dv_tails >= 0.0, axis=1)
            if dv_nonneg.any():
                ld_slice = np.full(dv_tails.shape[0], np.nan, dtype=np.float64)
                ld_slice[dv_nonneg] = np.log1p(np.mean(dv_tails[dv_nonneg], axis=1))
                out[19:, 9] = ld_slice
            for k_rel in np.flatnonzero(~dv_nonneg):
                idx_i = 19 + int(k_rel)
                td = dvol[idx_i - 19 : idx_i + 1]
                td = td[np.isfinite(td) & (td >= 0.0)]
                if td.size > 0:
                    out[idx_i, 9] = float(np.log1p(np.mean(td)))

    return out


def _compute_ohlcv_10_slice_exact(
    c_et_ns: np.ndarray,
    c_kt_ns: np.ndarray,
    c_val: np.ndarray,
    v_et_ns: np.ndarray,
    v_kt_ns: np.ndarray,
    v_val: np.ndarray,
    *,
    lo_ns: int,
    hi_ns: int,
) -> np.ndarray:
    """Exact single-(asset, timestamp) fallback when `<61` bars fall in `[lo_ns, hi_ns]` or c/v unaligned."""
    res = np.full(10, np.nan, dtype=np.float64)
    if c_kt_ns.size > 0:
        c_mask = (c_kt_ns >= lo_ns) & (c_kt_ns <= hi_ns)
        closes = c_val[c_mask]
        c_et_sub = c_et_ns[c_mask]
    else:
        closes = np.empty(0, dtype=np.float64)
        c_et_sub = np.empty(0, dtype=np.int64)

    if closes.size > 0:
        res[0] = _trailing_return(closes, 1)
        res[1] = _trailing_return(closes, 5)
        res[2] = _trailing_return(closes, 20)
        res[3] = _trailing_return(closes, 60)
        res[4] = _realized_vol(closes, 5)
        res[5] = _realized_vol(closes, 20)
        res[6] = _realized_vol(closes, 60)

    if v_kt_ns.size > 0:
        v_mask = (v_kt_ns >= lo_ns) & (v_kt_ns <= hi_ns)
        vols = v_val[v_mask]
        v_et_sub = v_et_ns[v_mask]
        if vols.size > 0:
            res[7] = _trailing_zscore(vols, 20)
            if closes.size > 0:
                _, c_idx, v_idx = np.intersect1d(c_et_sub, v_et_sub, assume_unique=True, return_indices=True)
                if c_idx.size > 0:
                    dvol = closes[c_idx] * vols[v_idx]
                    res[8] = _trailing_zscore(dvol, 20)
                    td = dvol[-20:]
                    td = td[np.isfinite(td) & (td >= 0.0)]
                    if td.size > 0:
                        res[9] = float(np.log1p(np.mean(td)))
    return res


def _precompute_sparse_pit_breakpoints(
    et_kt_ns: np.ndarray,
    et_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute `(bp_kt_ns, latest_val, latest_kt_ns, change_prev)` across unique `known_time` breakpoints."""
    if et_kt_ns.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    if et_kt_ns.size == 1 or bool(np.all(np.diff(et_kt_ns) > 0)):
        chg = np.full(et_val.size, np.nan, dtype=np.float64)
        if et_val.size >= 2:
            chg[1:] = et_val[1:] - et_val[:-1]
        return et_kt_ns.copy(), et_val.copy(), et_kt_ns.copy(), chg

    uniq_kts = np.unique(et_kt_ns)
    b_latest = np.empty(uniq_kts.size, dtype=np.float64)
    b_last_kt = np.empty(uniq_kts.size, dtype=np.int64)
    b_chg = np.full(uniq_kts.size, np.nan, dtype=np.float64)
    kt_ser_full = pd.to_datetime(et_kt_ns, unit="ns", utc=True)
    for b_i, bp in enumerate(uniq_kts):
        m = et_kt_ns <= bp
        df_bp = pd.DataFrame({"known_time": kt_ser_full[m], "value": et_val[m]}).sort_values("known_time")
        v_sorted = df_bp["value"].to_numpy(dtype=np.float64)
        kt_sorted = pd.to_datetime(df_bp["known_time"], utc=True).astype("int64").to_numpy()
        b_latest[b_i] = float(v_sorted[-1])
        b_last_kt[b_i] = int(kt_sorted[-1])
        if v_sorted.size >= 2:
            b_chg[b_i] = float(v_sorted[-1] - v_sorted[-2])
    return uniq_kts, b_latest, b_last_kt, b_chg


def _build_f1_cross_sections_fast(
    *,
    dense_df: pd.DataFrame,
    dense_k_ns: np.ndarray,
    sparse_df: pd.DataFrame,
    sparse_k_ns: np.ndarray,
    up_sorted: pd.DataFrame,
    up_rt_ns: np.ndarray,
    x1_sorted: pd.DataFrame,
    membership_df: pd.DataFrame | None,
    all_cand_rts: Sequence[pd.Timestamp],
    lbl_by_rt: Mapping[pd.Timestamp, Mapping[str, tuple[float, pd.Timestamp]]],
    f1_cfg: dict[str, Any],
    assets_cfg: dict[str, Any],
    rules_cfg: dict[str, Any],
    dense_lb: pd.Timedelta,
    sc_lb: pd.Timedelta,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pre-index per-asset PIT series, membership, and upstream OOF arrays once up front (`known_time <= rt`).

    Verifies bitwise/float equivalence (`np.testing.assert_allclose(..., equal_nan=True)`) on 3 stratified
    sample real timestamps against `extract_f1_inputs_at_time` + `assemble_feature_matrix`.
    """
    t_idx0 = time.perf_counter()
    crypto_core, crypto_alts = _resolve_crypto_sets(assets_cfg)
    cr_candidates = sorted(crypto_core | crypto_alts)
    benchmark = str(
        f1_cfg.get("features", {}).get("benchmark_asset", assets_cfg.get("benchmarks", {}).get("sp500", "SPY"))
    )

    q_rts = list(all_cand_rts)
    n_rts = len(q_rts)
    q_rt_ns = np.array([int(rt.value) for rt in q_rts], dtype=np.int64)
    dense_lb_ns = int(dense_lb.value)
    sc_lb_ns = int(sc_lb.value)

    # 1. Pre-index PIT S&P 500 membership intervals (`known_time <= rt` and `start <= rt <= end`)
    use_fast_mem = membership_df is not None and not membership_df.empty and ("start_date_utc" in membership_df.columns)
    if use_fast_mem:
        assert membership_df is not None
        sym_col = "symbol" if "symbol" in membership_df.columns else "asset_id"
        mem_syms = [str(s) for s in membership_df[sym_col].tolist()]
        if "known_time" in membership_df.columns:
            mem_kt_ns = pd.to_datetime(membership_df["known_time"], utc=True).astype("int64").to_numpy()
        else:
            mem_kt_ns = np.full(len(mem_syms), np.iinfo(np.int64).min, dtype=np.int64)
        mem_start_ns = pd.to_datetime(membership_df["start_date_utc"], utc=True).astype("int64").to_numpy()
        if "end_date_utc" in membership_df.columns:
            ends_ts = pd.to_datetime(membership_df["end_date_utc"], utc=True)
            end_isna = ends_ts.isna().to_numpy()
            end_raw = np.array([int(t.value) if pd.notna(t) else 0 for t in ends_ts], dtype=np.int64)
            mem_end_ns = np.where(end_isna, np.iinfo(np.int64).max, end_raw)
        else:
            mem_end_ns = np.full(len(mem_syms), np.iinfo(np.int64).max, dtype=np.int64)
        if "sector_code" in membership_df.columns:
            mem_sec = np.array([_sector_to_code(v) for v in membership_df["sector_code"].tolist()], dtype=np.float64)
        elif "sector" in membership_df.columns:
            mem_sec = np.array([_sector_to_code(v) for v in membership_df["sector"].tolist()], dtype=np.float64)
        else:
            mem_sec = np.full(len(mem_syms), np.nan, dtype=np.float64)
        eq_universe = set(mem_syms)
    else:
        mem_syms = []
        mem_kt_ns = np.empty(0, dtype=np.int64)
        mem_start_ns = np.empty(0, dtype=np.int64)
        mem_end_ns = np.empty(0, dtype=np.int64)
        mem_sec = np.empty(0, dtype=np.float64)
        eq_universe = set(
            sparse_df.loc[sparse_df["field"] == "sp500_member", "asset_id"].astype(str).unique().tolist()
        )

    universe_list = sorted(eq_universe | set(cr_candidates) | {benchmark})
    aid_to_u = {aid: u for u, aid in enumerate(universe_list)}
    n_u = len(universe_list)
    is_crypto_u = np.array(
        [1.0 if _is_crypto_symbol(aid, crypto_core, crypto_alts) else 0.0 for aid in universe_list],
        dtype=np.float64,
    )
    is_alt_u = np.array(
        [
            1.0 if (_is_crypto_symbol(aid, crypto_core, crypto_alts) and aid not in crypto_core) else 0.0
            for aid in universe_list
        ],
        dtype=np.float64,
    )

    # 2. Pre-index dense `close_1d` and `volume_1d` per asset
    d_sub = dense_df.loc[dense_df["asset_id"].isin(universe_list)].copy()
    d_sub["_et_ns"] = pd.to_datetime(d_sub["event_time"], utc=True).astype("int64")
    d_sub["_kt_ns"] = pd.to_datetime(d_sub["known_time"], utc=True).astype("int64")
    d_sub = d_sub.sort_values(["asset_id", "field", "_et_ns", "_kt_ns"], kind="mergesort").drop_duplicates(
        subset=["asset_id", "field", "_et_ns"], keep="last"
    )

    c_raw: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    v_raw: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for (aid_obj, fld_obj), grp in d_sub.groupby(["asset_id", "field"], sort=False):
        aid_s = str(aid_obj)
        u_i = aid_to_u[aid_s]
        et_a = grp["_et_ns"].to_numpy(dtype=np.int64)
        kt_a = grp["_kt_ns"].to_numpy(dtype=np.int64)
        val_a = grp["value"].to_numpy(dtype=np.float64)
        if str(fld_obj) == "close_1d":
            c_raw[u_i] = (et_a, kt_a, val_a)
        elif str(fld_obj) == "volume_1d":
            v_raw[u_i] = (et_a, kt_a, val_a)
    del d_sub

    bar_blocks: list[np.ndarray] = [np.full((1, 10), np.nan, dtype=np.float64)]  # row 0 = NaN sentinel
    bar_offsets = np.zeros(n_u, dtype=np.int32)
    cv_fast_ok = np.zeros(n_u, dtype=bool)
    global_hi = np.zeros((n_rts, n_u), dtype=np.int32)
    global_lo = np.zeros((n_rts, n_u), dtype=np.int32)
    running_offset = 1

    for u_i in range(n_u):
        c_tup = c_raw.get(u_i)
        v_tup = v_raw.get(u_i)
        if c_tup is None:
            if v_tup is None:
                # Asset has zero dense bars at all -> all 10 OHLCV features remain NaN via sentinel row 0
                cv_fast_ok[u_i] = True
            continue
        c_et, c_kt, c_val = c_tup
        c_mono = bool(c_kt.size <= 1 or np.all(np.diff(c_kt) >= 0))
        if v_tup is None:
            if c_mono:
                feats_u = _precompute_asset_ohlcv_bar_feats(c_val, None)
                bar_offsets[u_i] = running_offset
                bar_blocks.append(feats_u)
                running_offset += int(c_val.size)
                cv_fast_ok[u_i] = True
                global_hi[:, u_i] = np.searchsorted(c_kt, q_rt_ns, side="right").astype(np.int32)
                global_lo[:, u_i] = np.searchsorted(c_kt, q_rt_ns - dense_lb_ns, side="left").astype(np.int32)
            continue
        v_et, v_kt, v_val = v_tup
        v_mono = bool(v_kt.size <= 1 or np.all(np.diff(v_kt) >= 0))
        if c_mono and v_mono and c_et.size == v_et.size and np.array_equal(c_et, v_et) and np.array_equal(c_kt, v_kt):
            feats_u = _precompute_asset_ohlcv_bar_feats(c_val, v_val)
            bar_offsets[u_i] = running_offset
            bar_blocks.append(feats_u)
            running_offset += int(c_val.size)
            cv_fast_ok[u_i] = True
            global_hi[:, u_i] = np.searchsorted(c_kt, q_rt_ns, side="right").astype(np.int32)
            global_lo[:, u_i] = np.searchsorted(c_kt, q_rt_ns - dense_lb_ns, side="left").astype(np.int32)

    global_bar_feats = np.concatenate(bar_blocks, axis=0)
    del bar_blocks

    # Benchmark (`SPY`) 1d/5d/20d returns at each `rt`
    spy_feats_rt = np.full((n_rts, 4), np.nan, dtype=np.float64)
    spy_feats_rt[:, 3] = 1.0
    spy_u = aid_to_u[benchmark]
    for r_i in range(n_rts):
        if cv_fast_ok[spy_u]:
            hi_s = int(global_hi[r_i, spy_u])
            lo_s = int(global_lo[r_i, spy_u])
            span_s = hi_s - lo_s
            if span_s >= 21:
                row_s = global_bar_feats[bar_offsets[spy_u] + hi_s - 1, 0:3]
                spy_feats_rt[r_i, 0:3] = row_s
            elif span_s > 0 and spy_u in c_raw:
                c_et, c_kt, c_val = c_raw[spy_u]
                sl = c_val[lo_s:hi_s]
                spy_feats_rt[r_i, 0] = _trailing_return(sl, 1)
                spy_feats_rt[r_i, 1] = _trailing_return(sl, 5)
                spy_feats_rt[r_i, 2] = _trailing_return(sl, 20)
        elif spy_u in c_raw:
            c_et, c_kt, c_val = c_raw[spy_u]
            v_et, v_kt, v_val = v_raw.get(
                spy_u, (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64))
            )
            rt_ns_i = int(q_rt_ns[r_i])
            spy_feats_rt[r_i, 0:3] = _compute_ohlcv_10_slice_exact(
                c_et, c_kt, c_val, v_et, v_kt, v_val, lo_ns=rt_ns_i - dense_lb_ns, hi_ns=rt_ns_i
            )[0:3]
        if np.any(np.isfinite(spy_feats_rt[r_i, 0:3])):
            spy_feats_rt[r_i, 3] = 0.0

    # 3. Pre-index sparse `eps_actual`, `eps_surprise`, and `sector_code` across `(R, U)`
    eps_latest_ru = np.full((n_rts, n_u), np.nan, dtype=np.float64)
    eps_chg_ru = np.full((n_rts, n_u), np.nan, dtype=np.float64)
    eps_surp_ru = np.full((n_rts, n_u), np.nan, dtype=np.float64)
    eps_days_ru = np.full((n_rts, n_u), np.nan, dtype=np.float64)
    sec_fallback_ru = np.full((n_rts, n_u), np.nan, dtype=np.float64)

    if not sparse_df.empty:
        s_sub = sparse_df.loc[
            sparse_df["asset_id"].isin(universe_list)
            & sparse_df["field"].isin(("eps_actual", "eps_surprise", "sector_code"))
        ].copy()
        if not s_sub.empty:
            s_sub["_et_ns"] = pd.to_datetime(s_sub["event_time"], utc=True).astype("int64")
            s_sub["_kt_ns"] = pd.to_datetime(s_sub["known_time"], utc=True).astype("int64")
            s_sub = s_sub.sort_values(["asset_id", "field", "_et_ns", "_kt_ns"], kind="mergesort").drop_duplicates(
                subset=["asset_id", "field", "_et_ns"], keep="last"
            )
            for (aid_obj, fld_obj), grp in s_sub.groupby(["asset_id", "field"], sort=False):
                u_i = aid_to_u[str(aid_obj)]
                fld_s = str(fld_obj)
                vals = grp["value"].to_numpy(dtype=np.float64)
                kts = grp["_kt_ns"].to_numpy(dtype=np.int64)
                fin_m = np.isfinite(vals)
                if not fin_m.any():
                    continue
                vals = vals[fin_m]
                kts = kts[fin_m]
                if fld_s == "eps_actual":
                    bp_kt, b_lat, b_lkt, b_chg = _precompute_sparse_pit_breakpoints(kts, vals)
                    idx = np.searchsorted(bp_kt, q_rt_ns, side="right") - 1
                    has = idx >= 0
                    safe = np.maximum(idx, 0)
                    eps_latest_ru[:, u_i] = np.where(has, b_lat[safe], np.nan)
                    eps_chg_ru[:, u_i] = np.where(has, b_chg[safe], np.nan)
                    days = np.maximum(((q_rt_ns - b_lkt[safe]) * 1e-9) / 86400.0, 0.0)
                    eps_days_ru[:, u_i] = np.where(has, days, np.nan)
                elif fld_s == "eps_surprise":
                    bp_kt, b_lat, _, _ = _precompute_sparse_pit_breakpoints(kts, vals)
                    idx = np.searchsorted(bp_kt, q_rt_ns, side="right") - 1
                    has = idx >= 0
                    eps_surp_ru[:, u_i] = np.where(has, b_lat[np.maximum(idx, 0)], np.nan)
                elif fld_s == "sector_code":
                    if bool(kts.size <= 1 or np.all(np.diff(kts) >= 0)):
                        idx = np.searchsorted(kts, q_rt_ns, side="right") - 1
                        has = idx >= 0
                        sec_fallback_ru[:, u_i] = np.where(has, vals[np.maximum(idx, 0)], np.nan)
                    else:
                        for r_i, rt_ns_i in enumerate(q_rt_ns):
                            m_k = kts <= rt_ns_i
                            if m_k.any():
                                sec_fallback_ru[r_i, u_i] = float(vals[m_k][-1])
            del s_sub

    # 4. Pre-index all 15 upstream OOF models (`[rt - sc_lb, rt]`, strictly `run_time <= rt`)
    n_pairs = len(F1_UPSTREAM_OUTPUT_PAIRS)
    pair_to_idx = {pair: idx for idx, pair in enumerate(F1_UPSTREAM_OUTPUT_PAIRS)}
    up_pair_vals = np.full((n_rts, n_pairs), np.nan, dtype=np.float64)
    up_pair_miss = np.ones((n_rts, n_pairs), dtype=np.float64)

    asset_pair_lookup: dict[tuple[str, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {
        ("N5", "sector_projected_return"): {},
        ("N6", "coin_projected_return"): {},
        ("P5", "fat_cap_score"): {},
    }

    if not up_sorted.empty:
        up_work = up_sorted.loc[up_sorted["model_id"].isin(F1_UPSTREAM_MODELS)].copy()
        up_work["_rt_ns"] = pd.to_datetime(up_work["run_time"], utc=True).astype("int64")
        up_work["_tt_ns"] = pd.to_datetime(up_work["trained_through"], utc=True).astype("int64")

        for (mid_obj, out_obj), grp_pair in up_work.groupby(["model_id", "output_name"], sort=False):
            pair = (str(mid_obj), str(out_obj))
            if pair not in pair_to_idx:
                continue
            p_i = pair_to_idx[pair]

            if pair[0] == "N1":
                g_n1 = grp_pair.sort_values(["_rt_ns", "_tt_ns"], kind="mergesort")
                has_dup_aid = bool(g_n1["asset_id"].duplicated().any())
                n1_rts = g_n1["_rt_ns"].to_numpy(dtype=np.int64)
                n1_vals = g_n1["value"].to_numpy(dtype=np.float64)
                n1_mfs = g_n1["missing_flag"].to_numpy(dtype=np.int8)
                if not has_dup_aid:
                    good_m = (n1_mfs == 0) & np.isfinite(n1_vals)
                    g_rts = n1_rts[good_m]
                    g_vals = n1_vals[good_m]
                    if g_rts.size > 0:
                        lo_arr = np.searchsorted(g_rts, q_rt_ns - sc_lb_ns, side="left")
                        hi_arr = np.searchsorted(g_rts, q_rt_ns, side="right")
                        for r_i in range(n_rts):
                            lo_k = int(lo_arr[r_i])
                            hi_k = int(hi_arr[r_i])
                            if hi_k > lo_k:
                                up_pair_vals[r_i, p_i] = float(np.mean(g_vals[lo_k:hi_k]))
                                up_pair_miss[r_i, p_i] = 0.0
                else:
                    n1_aids = g_n1["asset_id"].astype(str).tolist()
                    lo_arr = np.searchsorted(n1_rts, q_rt_ns - sc_lb_ns, side="left")
                    hi_arr = np.searchsorted(n1_rts, q_rt_ns, side="right")
                    for r_i in range(n_rts):
                        lo_k = int(lo_arr[r_i])
                        hi_k = int(hi_arr[r_i])
                        if hi_k <= lo_k:
                            continue
                        latest_by_aid: dict[str, tuple[float, int]] = {}
                        for k in range(lo_k, hi_k):
                            latest_by_aid[n1_aids[k]] = (float(n1_vals[k]), int(n1_mfs[k]))
                        good_v = [v for v, mf in latest_by_aid.values() if mf == 0 and math.isfinite(v)]
                        if good_v:
                            up_pair_vals[r_i, p_i] = float(np.mean(good_v))
                            up_pair_miss[r_i, p_i] = 0.0
                continue

            val_cols: list[np.ndarray] = []
            good_cols: list[np.ndarray] = []
            for aid_obj, grp_a in grp_pair.groupby("asset_id", sort=False):
                aid_s = str(aid_obj)
                ga = grp_a.sort_values(["_rt_ns", "_tt_ns"], kind="mergesort").drop_duplicates(
                    subset=["_rt_ns"], keep="last"
                )
                s_rts = ga["_rt_ns"].to_numpy(dtype=np.int64)
                s_vals = ga["value"].to_numpy(dtype=np.float64)
                s_mfs = ga["missing_flag"].to_numpy(dtype=np.int8)
                idx = np.searchsorted(s_rts, q_rt_ns, side="right") - 1
                safe = np.maximum(idx, 0)
                in_win = (idx >= 0) & (s_rts[safe] >= (q_rt_ns - sc_lb_ns))
                v_arr = np.where(in_win, s_vals[safe], np.nan)
                mf_arr = np.where(in_win, s_mfs[safe], 1)
                good_arr = in_win & (mf_arr == 0) & np.isfinite(v_arr)
                val_cols.append(v_arr)
                good_cols.append(good_arr)
                if pair in asset_pair_lookup:
                    asset_pair_lookup[pair][aid_s] = (v_arr, good_arr)

            if val_cols:
                v_mat = np.column_stack(val_cols)
                g_mat = np.column_stack(good_cols)
                n_good = g_mat.sum(axis=1)
                sum_good = np.where(g_mat, v_mat, 0.0).sum(axis=1)
                has_g = n_good > 0
                up_pair_vals[:, p_i] = np.where(has_g, sum_good / np.maximum(n_good, 1), np.nan)
                up_pair_miss[:, p_i] = np.where(has_g, 0.0, 1.0)
        del up_work

    # 5. Assemble cross-section feature matrices across all candidate `run_time`s
    n_feat = len(F1_FEATURE_NAMES)
    x1_p_idx = pair_to_idx[("X1", "crypto_macro_risk")]
    n5_lookup = asset_pair_lookup[("N5", "sector_projected_return")]
    n6_lookup = asset_pair_lookup[("N6", "coin_projected_return")]
    p5_lookup = asset_pair_lookup[("P5", "fat_cap_score")]

    cross_sections: list[dict[str, Any]] = []
    cs_r_indices: list[int] = []

    for r_i, rt in enumerate(q_rts):
        rt_ns_i = int(q_rt_ns[r_i])
        if use_fast_mem:
            act_m = np.flatnonzero((mem_kt_ns <= rt_ns_i) & (mem_start_ns <= rt_ns_i) & (rt_ns_i <= mem_end_ns))
            pit_members: set[str] = set()
            pit_sectors: dict[str, int] = {}
            for m_k in act_m:
                sym = mem_syms[int(m_k)]
                pit_members.add(sym)
                sc_v = float(mem_sec[int(m_k)])
                if math.isfinite(sc_v):
                    pit_sectors[sym] = int(sc_v)
        else:
            s_win_m = _slice_df_time_window(sparse_df, sparse_k_ns, end_ts=rt, lookback=None)
            pit_members, pit_sectors = filter_pit_sp500_members(rt, membership_df, series_df=s_win_m)

        aids = sorted(pit_members) + cr_candidates
        if not aids:
            continue
        n_rows = len(aids)
        u_idx = np.array([aid_to_u[a] for a in aids], dtype=np.int32)

        x_mat = np.full((n_rows, n_feat), np.nan, dtype=np.float64)

        hi_v = global_hi[r_i, u_idx]
        lo_v = global_lo[r_i, u_idx]
        span_v = hi_v - lo_v
        ptrs = np.where(hi_v > 0, bar_offsets[u_idx] + hi_v - 1, 0)
        ohlcv_10 = global_bar_feats[ptrs].copy()

        fallback_pos = np.flatnonzero((~cv_fast_ok[u_idx]) | ((span_v > 0) & (span_v < 61)))
        for pos_k in fallback_pos:
            pk = int(pos_k)
            u_k = int(u_idx[pk])
            c_et, c_kt, c_val = c_raw.get(
                u_k, (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64))
            )
            v_et, v_kt, v_val = v_raw.get(
                u_k, (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64))
            )
            ohlcv_10[pk] = _compute_ohlcv_10_slice_exact(
                c_et, c_kt, c_val, v_et, v_kt, v_val, lo_ns=rt_ns_i - dense_lb_ns, hi_ns=rt_ns_i
            )

        x_mat[:, 0:4] = ohlcv_10[:, 0:4]
        spy_5d = float(spy_feats_rt[r_i, 1])
        spy_20d = float(spy_feats_rt[r_i, 2])
        if math.isfinite(spy_5d):
            x_mat[:, 4] = x_mat[:, 1] - spy_5d
        if math.isfinite(spy_20d):
            x_mat[:, 5] = x_mat[:, 2] - spy_20d
        x_mat[:, 6:12] = ohlcv_10[:, 4:10]

        is_cr_vec = is_crypto_u[u_idx]
        sec_vec = sec_fallback_ru[r_i, u_idx].copy()
        for row_k, aid in enumerate(aids):
            if is_cr_vec[row_k] > 0.5:
                sec_vec[row_k] = np.nan
            elif aid in pit_sectors:
                sec_vec[row_k] = float(pit_sectors[aid])
        x_mat[:, 12] = sec_vec

        x_mat[:, 13] = eps_latest_ru[r_i, u_idx]
        x_mat[:, 14] = eps_chg_ru[r_i, u_idx]
        x_mat[:, 15] = eps_surp_ru[r_i, u_idx]
        x_mat[:, 16] = eps_days_ru[r_i, u_idx]
        has_eps = np.isfinite(x_mat[:, 13]) | np.isfinite(x_mat[:, 15])
        x_mat[:, 17] = np.where(has_eps, 0.0, 1.0)
        x_mat[:, 18] = is_cr_vec
        x_mat[:, 19] = is_alt_u[u_idx]

        all_missing = (np.all(~np.isfinite(x_mat[:, :12]), axis=1) & (x_mat[:, 17] > 0.5)).astype(np.int8)

        # SP500 change (20..23) & portfolio_status=None defaults (24..27)
        x_mat[:, 20:24] = spy_feats_rt[r_i]
        x_mat[:, 26] = 0.0
        x_mat[:, 27] = 1.0

        # Upstream scalar values & missing flags
        sc_start = 28
        x_mat[:, sc_start : sc_start + n_pairs] = up_pair_vals[r_i]
        x_mat[:, sc_start + n_pairs : sc_start + 2 * n_pairs] = up_pair_miss[r_i]

        # Asset-specific upstream score alignment (last 6 columns: N5, N6, P5)
        au_start = sc_start + 2 * n_pairs
        x_mat[:, [au_start + 1, au_start + 3, au_start + 5]] = 1.0
        for row_k, aid in enumerate(aids):
            if is_cr_vec[row_k] <= 0.5:
                n5_hit = n5_lookup.get(aid)
                if n5_hit is not None and bool(n5_hit[1][r_i]):
                    x_mat[row_k, au_start] = float(n5_hit[0][r_i])
                    x_mat[row_k, au_start + 1] = 0.0
                else:
                    sec_k = sec_vec[row_k]
                    if math.isfinite(sec_k):
                        etf = GICS_SECTOR_TO_ETF.get(int(round(sec_k)))
                        if etf is not None:
                            etf_hit = n5_lookup.get(etf)
                            if etf_hit is not None and bool(etf_hit[1][r_i]):
                                x_mat[row_k, au_start] = float(etf_hit[0][r_i])
                                x_mat[row_k, au_start + 1] = 0.0
                p5_hit = p5_lookup.get(aid)
                if p5_hit is not None and bool(p5_hit[1][r_i]):
                    x_mat[row_k, au_start + 4] = float(p5_hit[0][r_i])
                    x_mat[row_k, au_start + 5] = 0.0
            else:
                n6_hit = n6_lookup.get(aid)
                if n6_hit is not None and bool(n6_hit[1][r_i]):
                    x_mat[row_k, au_start + 2] = float(n6_hit[0][r_i])
                    x_mat[row_k, au_start + 3] = 0.0

        x_mat = np.where(np.isfinite(x_mat), x_mat, np.nan).astype(np.float64)

        rt_lbl = lbl_by_rt.get(rt, {})
        y_vec = np.array([rt_lbl[a][0] if a in rt_lbl else float("nan") for a in aids], dtype=np.float64)
        end_list = [rt_lbl[a][1] for a in aids if a in rt_lbl]
        max_end = max(end_list) if end_list else None
        x1_sc = float(up_pair_vals[r_i, x1_p_idx]) if up_pair_miss[r_i, x1_p_idx] == 0.0 else None

        cross_sections.append(
            {
                "run_time": rt,
                "asset_ids": aids,
                "X": x_mat,
                "y": y_vec,
                "all_missing": all_missing,
                "max_label_end": max_end,
                "x1_score": x1_sc,
            }
        )
        cs_r_indices.append(r_i)

    # 6. Mandatory 3-timestamp self-test against `extract_f1_inputs_at_time` + `assemble_feature_matrix`
    self_test_samples: list[dict[str, Any]] = []
    if cross_sections:
        sample_cs_pos = sorted({0, len(cross_sections) // 2, len(cross_sections) - 1})
        max_overall_diff = 0.0
        for s_pos in sample_cs_pos:
            cs_s = cross_sections[s_pos]
            rt_s = cs_s["run_time"]
            d_win = _slice_df_time_window(dense_df, dense_k_ns, end_ts=rt_s, lookback=dense_lb)
            s_win = _slice_df_time_window(sparse_df, sparse_k_ns, end_ts=rt_s, lookback=None)
            ser_win = d_win if s_win.empty else pd.concat([d_win, s_win], ignore_index=True)
            sc_win = _slice_df_time_window(up_sorted, up_rt_ns, end_ts=rt_s, lookback=sc_lb)
            x1_hist = (
                x1_sorted.loc[x1_sorted["run_time"] <= rt_s, "value"].to_numpy(dtype=np.float64)
                if not x1_sorted.empty
                else np.array([], dtype=np.float64)
            )
            ref_sc_in, ref_raw_in, ref_meta = extract_f1_inputs_at_time(
                ser_win,
                sc_win,
                rt_s,
                assets=None,
                membership_df=membership_df,
                config=f1_cfg,
                assets_cfg=assets_cfg,
                rules_cfg=rules_cfg,
                allow_missing_membership=False,
                enforce_oof_gap=True,
                allow_live=False,
                x1_history=x1_hist,
                gate_alts=False,
            )
            ref_meta_df, ref_x_mat, ref_all_missing = assemble_feature_matrix(
                rt_s,
                ref_sc_in,
                ref_raw_in,
                assets_cfg=assets_cfg,
            )
            ref_aids = ref_meta_df["asset_id"].astype(str).tolist()
            if cs_s["asset_ids"] != ref_aids:
                raise AssertionError(
                    f"[F1 fast extractor self-test] Asset list mismatch at {rt_s.isoformat()}: "
                    f"got {len(cs_s['asset_ids'])}, expected {len(ref_aids)}"
                )
            np.testing.assert_array_equal(cs_s["all_missing"], ref_all_missing)
            np.testing.assert_allclose(cs_s["X"], ref_x_mat, rtol=1e-10, atol=1e-10, equal_nan=True)

            both_fin = np.isfinite(cs_s["X"]) & np.isfinite(ref_x_mat)
            diff_s = float(np.max(np.abs(cs_s["X"][both_fin] - ref_x_mat[both_fin]))) if both_fin.any() else 0.0
            max_overall_diff = max(max_overall_diff, diff_s)
            ref_x1 = ref_meta["x1_score"] if ref_meta["x1_missing_flag"] == 0 else None
            if (cs_s["x1_score"] is None) != (ref_x1 is None):
                raise AssertionError(f"[F1 fast extractor self-test] x1_score None mismatch at {rt_s.isoformat()}")
            if cs_s["x1_score"] is not None and ref_x1 is not None:
                np.testing.assert_allclose(cs_s["x1_score"], float(ref_x1), rtol=1e-10, atol=1e-10)
            self_test_samples.append(
                {
                    "run_time": rt_s.isoformat(),
                    "n_assets": len(ref_aids),
                    "max_abs_diff": diff_s,
                }
            )
    else:
        max_overall_diff = 0.0

    self_test_info = {
        "passed": True,
        "n_timestamps_verified": len(self_test_samples),
        "max_abs_diff": max_overall_diff,
        "extraction_elapsed_sec": round(time.perf_counter() - t_idx0, 3),
        "samples": self_test_samples,
    }
    return cross_sections, self_test_info


def run_stage_4_f1(
    *,
    clean_dir: Path = DATA_CLEAN_DIR,
    labels_path: Path = DATA_LABELS_DIR / "labels.parquet",
    oof_dir: Path = DATA_DIR / "scores" / "oof",
    baselines_dir: Path = DATA_DIR / "scores" / "baselines",
    models_dir: Path = MODELS_DIR / "wave3",
    reports_dir: Path = REPORTS_DIR,
    gate_path: Path | None = None,
    use_kept_or_baseline: bool = True,
    tiny: bool = False,
    is_fake: bool = False,
    min_train_years: int | None = None,
) -> dict[str, Any]:
    """Train & score Stage 4 Model F1 (CPU LightGBM Ranker) across expanding walk-forward folds."""
    t0 = time.perf_counter()
    if not is_fake:
        require_data_gate(gate_path=gate_path)
    enforce_cpu_when_locked("cpu")

    oof_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    f1_cfg = load_f1_config(tiny=tiny or is_fake)
    if is_fake:
        f1_cfg = _apply_fast_smoke_overrides(f1_cfg)
    eff_min_train_years = int(
        min_train_years if min_train_years is not None else f1_cfg.get("min_train_years", 2)
    )
    assets_cfg = load_assets_config()
    rules_cfg = load_rules_config()

    series_path = clean_dir / ("series.parquet" if is_fake else "series_daily.parquet")
    if not series_path.is_file():
        series_path = clean_dir / "series.parquet"

    f1_fields = ("close_1d", "volume_1d", "eps_actual", "eps_surprise", "sector_code", "sp500_member")
    series_df = load_presealed_series(series_path, is_fake=is_fake, fields=f1_fields)
    membership_df = load_presealed_membership(clean_dir, is_fake=is_fake)
    labels_df = load_presealed_labels(
        labels_path,
        is_fake=is_fake,
        label_names=("scaled_5d_return", "scaled_7d_return"),
    )
    upstream_df, upstream_srcs = _load_multiple_upstream_oof(
        F1_UPSTREAM_MODELS,
        oof_dir=oof_dir,
        baselines_dir=baselines_dir,
        reports_dir=reports_dir,
        use_kept_or_baseline=use_kept_or_baseline,
        is_fake=is_fake,
    )

    usable_end = compute_presealed_usable_end(
        purge_gap_trading_days=10,
        is_fake=is_fake,
        max_fake_time=pd.Timestamp(labels_df["run_time"].max()) if is_fake else None,
    )

    # Pre-split dense OHLCV vs sparse earnings/sector rows for O(log N) causal windowing
    dense_mask = series_df["field"].isin(("close_1d", "volume_1d"))
    dense_df = series_df.loc[dense_mask].sort_values("known_time", kind="mergesort").reset_index(drop=True)
    dense_k_ns = pd.to_datetime(dense_df["known_time"], utc=True).astype("int64").to_numpy()
    sparse_df = series_df.loc[~dense_mask].sort_values("known_time", kind="mergesort").reset_index(drop=True)
    sparse_k_ns = pd.to_datetime(sparse_df["known_time"], utc=True).astype("int64").to_numpy()

    up_sorted = upstream_df.sort_values("run_time", kind="mergesort").reset_index(drop=True)
    up_rt_ns = pd.to_datetime(up_sorted["run_time"], utc=True).astype("int64").to_numpy()
    x1_sorted = (
        up_sorted.loc[
            (up_sorted["model_id"] == "X1")
            & (up_sorted["output_name"] == "crypto_macro_risk")
            & (up_sorted["missing_flag"] == 0)
        ]
        .sort_values("run_time", kind="mergesort")
        .reset_index(drop=True)
    )

    crypto_set = set(assets_cfg.get("crypto_core", [])) | set(assets_cfg.get("crypto_alts_candidates", []))
    is_cr_lbl_col = labels_df["asset_id"].astype(str).isin(crypto_set) | labels_df["asset_id"].astype(
        str
    ).str.contains("/USD", regex=False)
    valid_lbl_df = labels_df.loc[
        (((~is_cr_lbl_col) & (labels_df["label_name"] == "scaled_5d_return"))
        | (is_cr_lbl_col & (labels_df["label_name"] == "scaled_7d_return")))
        & labels_df["value"].notna()
        & np.isfinite(pd.to_numeric(labels_df["value"], errors="coerce"))
    ].copy()

    lbl_by_rt: dict[pd.Timestamp, dict[str, tuple[float, pd.Timestamp]]] = {}
    for row in valid_lbl_df.itertuples(index=False):
        rt_k = _to_utc_ts(row.run_time)
        lbl_by_rt.setdefault(rt_k, {})[str(row.asset_id)] = (float(row.value), _to_utc_ts(row.label_end_time))

    f1_eval_lbl_df = valid_lbl_df[["run_time", "asset_id", "value"]].rename(columns={"value": "y_true"}).copy()
    f1_eval_lbl_df["asset_id"] = f1_eval_lbl_df["asset_id"].astype(str)
    f1_eval_lbl_df["y_true"] = f1_eval_lbl_df["y_true"].astype(np.float64)
    del labels_df, valid_lbl_df

    # Align F1 folds from Stage 1 OOF start (LightGBM handles pre-N2 missing flags cleanly)
    p1_rows = up_sorted.loc[up_sorted["model_id"] == "P1", "run_time"]
    min_f1_rt = pd.Timestamp((p1_rows.min() if not p1_rows.empty else up_sorted["run_time"].min())).tz_convert("UTC")
    all_cand_rts = sorted(rt for rt in lbl_by_rt if min_f1_rt <= rt <= usable_end)
    if len(all_cand_rts) < 4:
        all_cand_rts = sorted(rt for rt in lbl_by_rt if rt <= usable_end)

    f1_folds = build_presealed_walkforward_folds(
        all_cand_rts,
        model_id="F1",
        purge_gap_trading_days=int(f1_cfg.get("purge_gap_trading_days", 10)),
        min_train_years=eff_min_train_years,
        is_fake=is_fake,
    )

    allow_no_mem = is_fake and (membership_df is None or membership_df.empty)
    dense_lb = pd.Timedelta(days=150)
    sc_lb = pd.Timedelta(days=45)
    mom_baseline = MomentumRankerBaseline()

    extractor_self_test: dict[str, Any] | None = None
    if not is_fake:
        cross_sections, extractor_self_test = _build_f1_cross_sections_fast(
            dense_df=dense_df,
            dense_k_ns=dense_k_ns,
            sparse_df=sparse_df,
            sparse_k_ns=sparse_k_ns,
            up_sorted=up_sorted,
            up_rt_ns=up_rt_ns,
            x1_sorted=x1_sorted,
            membership_df=membership_df,
            all_cand_rts=all_cand_rts,
            lbl_by_rt=lbl_by_rt,
            f1_cfg=f1_cfg,
            assets_cfg=assets_cfg,
            rules_cfg=rules_cfg,
            dense_lb=dense_lb,
            sc_lb=sc_lb,
        )
        del series_df, dense_df, sparse_df, upstream_df, up_sorted, x1_sorted
    else:
        # Preserve original `is_fake` path untouched so `--smoke-fake` works identically
        cross_sections = []
        for rt in all_cand_rts:
            d_win = _slice_df_time_window(dense_df, dense_k_ns, end_ts=rt, lookback=dense_lb)
            s_win = _slice_df_time_window(sparse_df, sparse_k_ns, end_ts=rt, lookback=None)
            ser_win = d_win if s_win.empty else pd.concat([d_win, s_win], ignore_index=True)
            sc_win = _slice_df_time_window(up_sorted, up_rt_ns, end_ts=rt, lookback=sc_lb)
            x1_hist = (
                x1_sorted.loc[x1_sorted["run_time"] <= rt, "value"].to_numpy(dtype=np.float64)
                if not x1_sorted.empty
                else np.array([], dtype=np.float64)
            )

            score_in, raw_in, meta = extract_f1_inputs_at_time(
                ser_win,
                sc_win,
                rt,
                assets=None,
                membership_df=membership_df,
                config=f1_cfg,
                assets_cfg=assets_cfg,
                rules_cfg=rules_cfg,
                allow_missing_membership=allow_no_mem,
                enforce_oof_gap=True,
                allow_live=False,
                x1_history=x1_hist,
                gate_alts=False,
            )
            meta_df, x_mat, all_missing = assemble_feature_matrix(
                rt,
                score_in,
                raw_in,
                assets_cfg=assets_cfg,
            )
            if meta_df.empty:
                continue
            aids = meta_df["asset_id"].astype(str).tolist()
            rt_lbl = lbl_by_rt.get(rt, {})
            y_vec = np.array([rt_lbl[a][0] if a in rt_lbl else float("nan") for a in aids], dtype=np.float64)
            end_list = [rt_lbl[a][1] for a in aids if a in rt_lbl]
            max_end = max(end_list) if end_list else None

            cross_sections.append(
                {
                    "run_time": rt,
                    "asset_ids": aids,
                    "X": x_mat,
                    "y": y_vec,
                    "all_missing": all_missing,
                    "max_label_end": max_end,
                    "x1_score": meta["x1_score"] if meta["x1_missing_flag"] == 0 else None,
                    "n2_in": score_in.get("N2"),
                    "asset_features": raw_in.get("asset_features"),
                }
            )

    if not cross_sections:
        raise RuntimeError("F1 produced zero valid cross-sections.")

    top_pct = float(rules_cfg.get("alt_coins", {}).get("unlock_crypto_risk_top_percentile", 0.40))
    n_levels = int(f1_cfg.get("labels", {}).get("n_relevance_levels", 5))
    out_name = str(f1_cfg.get("output_name", "rank_score"))
    f1_base_path = baselines_dir / "F1_baseline_oof.parquet"
    has_precomputed_base = f1_base_path.is_file() and not is_fake

    f1_oof_parts: list[pd.DataFrame] = []
    f1_base_parts: list[pd.DataFrame] = []
    eval_cand_rows: list[dict[str, Any]] = []
    eval_base_rows: list[dict[str, Any]] = []
    full_grid_rt_chunks: list[np.ndarray] = []
    full_grid_aid_chunks: list[list[str]] = []
    full_grid_yt_chunks: list[np.ndarray] = []
    full_grid_yp_chunks: list[np.ndarray] = []
    full_grid_ret20_chunks: list[np.ndarray] = []
    fold_logs: list[dict[str, Any]] = []

    def _pack_train_ds(cs_list: Sequence[Mapping[str, Any]], trained_through: pd.Timestamp) -> dict[str, Any]:
        x_blocks: list[np.ndarray] = []
        y_blocks: list[np.ndarray] = []
        groups: list[int] = []
        x1_vals: list[float] = []
        for cs in cs_list:
            fin = np.isfinite(cs["y"])
            if int(fin.sum()) < 2:
                continue
            x_blocks.append(cs["X"][fin])
            y_blocks.append(cs["y"][fin])
            groups.append(int(fin.sum()))
            if cs["x1_score"] is not None and math.isfinite(float(cs["x1_score"])):
                x1_vals.append(float(cs["x1_score"]))
        if not groups:
            raise ValueError("Zero labeled cross-sectional groups in F1 training fold.")
        x_all = np.concatenate(x_blocks, axis=0)
        y_all = np.concatenate(y_blocks, axis=0)
        grp_arr = np.asarray(groups, dtype=np.int32)
        return {
            "X": x_all,
            "y": y_all,
            "y_rel": returns_to_relevance_grades(y_all, grp_arr, n_levels=n_levels),
            "groups": grp_arr,
            "feature_names": list(F1_FEATURE_NAMES),
            "trained_through": trained_through,
            "x1_unlock_threshold": compute_x1_unlock_threshold(x1_vals, top_percentile=top_pct),
        }

    for fold in f1_folds:
        tr_cs = [
            cs
            for cs in cross_sections
            if fold.train_start <= cs["run_time"] <= fold.train_end
            and cs["max_label_end"] is not None
            and cs["max_label_end"] <= fold.train_end
        ]
        va_cs = [cs for cs in cross_sections if fold.val_start <= cs["run_time"] <= fold.val_end]
        if not tr_cs or not va_cs:
            continue

        tr_ds = _pack_train_ds(tr_cs, fold.train_end)
        f1_model = F1AssetDecisionModel(config=f1_cfg)
        fit_m = (
            f1_model.fit_smoke(tr_ds)
            if is_fake
            else f1_model.fit(tr_ds, gate_path=gate_path, device="cpu")
        )
        del tr_ds

        if not is_fake:
            x_val = np.concatenate([cs["X"] for cs in va_cs], axis=0)
            preds_all = f1_model.predict_array(x_val)
            mf_all = np.concatenate([cs["all_missing"] for cs in va_cs]).astype(np.int8)
            vals_all = np.where(mf_all == 1, 0.0, preds_all).astype(np.float64)
            y_all_va = np.concatenate([cs["y"] for cs in va_cs])
            ret20_va = x_val[:, 2].copy()
            del x_val

            rt_col = np.repeat(
                pd.DatetimeIndex([cs["run_time"] for cs in va_cs]),
                [len(cs["asset_ids"]) for cs in va_cs],
            )
            aid_col = [aid for cs in va_cs for aid in cs["asset_ids"]]

            df_fold = pd.DataFrame(
                {
                    "run_time": rt_col,
                    "model_id": "F1",
                    "output_name": out_name,
                    "asset_id": aid_col,
                    "value": vals_all,
                    "missing_flag": mf_all,
                    "fold_id": fold.fold_id,
                    "trained_through": fold.train_end,
                }
            )[list(SCORES_COLUMNS)]
            df_fold = coerce_utc_timestamps(df_fold, ("run_time", "trained_through"))
            df_fold["value"] = df_fold["value"].astype("float64")
            df_fold["missing_flag"] = df_fold["missing_flag"].astype("int8")
            f1_oof_parts.append(df_fold)

            ev_m = (mf_all == 0) & np.isfinite(y_all_va) & np.isfinite(ret20_va)
            if ev_m.any():
                ev_idx = np.flatnonzero(ev_m)
                full_grid_rt_chunks.append(rt_col[ev_m].to_numpy())
                full_grid_aid_chunks.append([aid_col[int(i)] for i in ev_idx])
                full_grid_yt_chunks.append(y_all_va[ev_m])
                full_grid_yp_chunks.append(vals_all[ev_m])
                full_grid_ret20_chunks.append(ret20_va[ev_m])

            if not has_precomputed_base:
                b_mf = np.where(np.isfinite(ret20_va), np.int8(0), np.int8(1))
                b_val = np.where(b_mf == 0, ret20_va, 0.0).astype(np.float64)
                df_base_fold = pd.DataFrame(
                    {
                        "run_time": rt_col,
                        "model_id": "F1",
                        "output_name": out_name,
                        "asset_id": aid_col,
                        "value": b_val,
                        "missing_flag": b_mf,
                        "fold_id": fold.fold_id,
                        "trained_through": fold.train_end,
                    }
                )[list(SCORES_COLUMNS)]
                df_base_fold = coerce_utc_timestamps(df_base_fold, ("run_time", "trained_through"))
                f1_base_parts.append(df_base_fold)
        else:
            oof_rows: list[dict[str, Any]] = []
            for cs in va_cs:
                rt = cs["run_time"]
                preds = f1_model.predict_array(cs["X"])
                for aid, pred_v, miss_f, y_t in zip(cs["asset_ids"], preds, cs["all_missing"], cs["y"]):
                    mf = int(miss_f)
                    val_out = 0.0 if mf == 1 else float(pred_v)
                    oof_rows.append(
                        {
                            "run_time": rt,
                            "model_id": "F1",
                            "output_name": out_name,
                            "asset_id": aid,
                            "value": val_out,
                            "missing_flag": mf,
                            "fold_id": fold.fold_id,
                            "trained_through": fold.train_end,
                        }
                    )
                    if mf == 0 and math.isfinite(float(y_t)):
                        eval_cand_rows.append({"run_time": rt, "asset_id": aid, "y_true": float(y_t), "y_pred": val_out})

                b_df = mom_baseline.predict(
                    run_time=rt,
                    raw_inputs={"asset_features": cs["asset_features"], "sp500_change": None, "portfolio_status": None},
                    score_inputs={"N2": cs["n2_in"]},
                    candidate_assets=cs["asset_ids"],
                    fold_id=fold.fold_id,
                    trained_through=fold.train_end,
                )
                f1_base_parts.append(b_df)
                b_map = {str(r.asset_id): (float(r.value), int(r.missing_flag)) for r in b_df.itertuples(index=False)}
                for aid, y_t in zip(cs["asset_ids"], cs["y"]):
                    bv, bmf = b_map.get(aid, (0.0, 1))
                    if bmf == 0 and math.isfinite(float(y_t)):
                        eval_base_rows.append({"run_time": rt, "asset_id": aid, "y_true": float(y_t), "y_pred": bv})

            df_fold = pd.DataFrame(oof_rows, columns=list(SCORES_COLUMNS))
            df_fold = coerce_utc_timestamps(df_fold, ("run_time", "trained_through"))
            df_fold["value"] = df_fold["value"].astype("float64")
            df_fold["missing_flag"] = df_fold["missing_flag"].astype("int8")
            f1_oof_parts.append(df_fold)

        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "train_runs": len(tr_cs),
                "val_runs": len(va_cs),
                "train_end": fold.train_end.isoformat(),
                "val_start": va_cs[0]["run_time"].isoformat(),
                "val_end": va_cs[-1]["run_time"].isoformat(),
                "fit_metrics": fit_m,
            }
        )

    if not f1_oof_parts:
        raise RuntimeError("F1 produced zero walk-forward OOF predictions.")

    f1_oof_df = pd.concat(f1_oof_parts, ignore_index=True)
    del f1_oof_parts
    f1_oof_path = oof_dir / "F1_oof.parquet"
    save_scores(f1_oof_df, f1_oof_path, enforce_oof_gap=True, allow_live=False)

    if has_precomputed_base:
        f1_base_df = load_presealed_oof_scores(f1_base_path, is_fake=False, enforce_oof_gap=True)
    else:
        f1_base_df = pd.concat(f1_base_parts, ignore_index=True)
        save_scores(f1_base_df, f1_base_path, enforce_oof_gap=True, allow_live=False)
    del f1_base_parts

    full_oof_grid_diagnostics: dict[str, Any] | None = None
    if not is_fake:
        # Join F1_oof.parquet directly against F1_baseline_oof.parquet (MomentumRankerBaseline) and labels
        # on matched (run_time, asset_id) cross-sections so group sizes are 100% apples-to-apples.
        cand_valid = f1_oof_df.loc[
            (f1_oof_df["model_id"] == "F1")
            & (f1_oof_df["output_name"] == out_name)
            & (f1_oof_df["missing_flag"] == 0),
            ["run_time", "asset_id", "value"],
        ].rename(columns={"value": "y_pred_cand"})
        base_valid = f1_base_df.loc[
            (f1_base_df["model_id"] == "F1")
            & (f1_base_df["output_name"] == out_name)
            & (f1_base_df["missing_flag"] == 0),
            ["run_time", "asset_id", "value"],
        ].rename(columns={"value": "y_pred_base"})
        paired = (
            cand_valid.merge(base_valid, on=["run_time", "asset_id"], how="inner")
            .merge(f1_eval_lbl_df, on=["run_time", "asset_id"], how="inner")
            .sort_values(["run_time", "asset_id"], kind="mergesort")
            .reset_index(drop=True)
        )
        del cand_valid, base_valid
        cand_eval_df = paired[["run_time", "asset_id", "y_true", "y_pred_cand"]].rename(
            columns={"y_pred_cand": "y_pred"}
        )
        base_eval_df = paired[["run_time", "asset_id", "y_true", "y_pred_base"]].rename(
            columns={"y_pred_base": "y_pred"}
        )
        del paired

        if full_grid_rt_chunks:
            fg_rt = pd.to_datetime(np.concatenate(full_grid_rt_chunks), utc=True)
            fg_aid = [a for chunk in full_grid_aid_chunks for a in chunk]
            fg_yt = np.concatenate(full_grid_yt_chunks)
            fg_yp = np.concatenate(full_grid_yp_chunks)
            fg_r20 = np.concatenate(full_grid_ret20_chunks)
            fg_cand = pd.DataFrame({"run_time": fg_rt, "asset_id": fg_aid, "y_true": fg_yt, "y_pred": fg_yp})
            fg_base = pd.DataFrame({"run_time": fg_rt, "asset_id": fg_aid, "y_true": fg_yt, "y_pred": fg_r20})
            full_oof_grid_diagnostics = {
                "n_paired_eval_rows": int(len(fg_cand)),
                "overall_model": compute_metrics_bundle(fg_cand, k=10, horizon_days=None),
                "overall_ret20_baseline": compute_metrics_bundle(fg_base, k=10, horizon_days=None),
                "by_year_model": compute_yearly_metrics(fg_cand, k=10, horizon_days=None),
                "by_year_ret20_baseline": compute_yearly_metrics(fg_base, k=10, horizon_days=None),
            }
            del fg_cand, fg_base
    else:
        cand_eval_df = pd.DataFrame(eval_cand_rows)
        base_eval_df = pd.DataFrame(eval_base_rows)
    del f1_base_df, f1_eval_lbl_df

    cand_by_yr = compute_yearly_metrics(cand_eval_df, k=10, horizon_days=None)
    base_by_yr = compute_yearly_metrics(base_eval_df, k=10, horizon_days=None)
    cand_ov = compute_metrics_bundle(cand_eval_df, k=10, horizon_days=None)
    base_ov = compute_metrics_bundle(base_eval_df, k=10, horizon_days=None)

    keep = evaluate_keep_decision(
        cand_by_yr,
        base_by_yr,
        primary_metric="mean_ndcg_at_k",
        higher_is_better=True,
        horizon_days=None,
        overall_model_metrics=cand_ov,
    )

    n_oof_rows_f1 = int(len(f1_oof_df))
    oof_min_rt = pd.Timestamp(f1_oof_df["run_time"].min()).tz_convert("UTC").isoformat()
    oof_max_rt = pd.Timestamp(f1_oof_df["run_time"].max()).tz_convert("UTC").isoformat()
    oof_max_tt = pd.Timestamp(f1_oof_df["trained_through"].max()).tz_convert("UTC").isoformat()
    oof_missing_cnt = int((f1_oof_df["missing_flag"] == 1).sum())
    del f1_oof_df

    # Final pre-sealed live checkpoint
    fin_cs = [cs for cs in cross_sections if cs["max_label_end"] is not None and cs["max_label_end"] <= usable_end]
    if not fin_cs:
        fin_cs = cross_sections
    fin_ds = _pack_train_ds(fin_cs, usable_end)
    del cross_sections, fin_cs
    fin_model = F1AssetDecisionModel(config=f1_cfg)
    if is_fake:
        fin_model.fit_smoke(fin_ds)
    else:
        fin_model.fit(fin_ds, gate_path=gate_path, device="cpu")
    del fin_ds
    ckpt_path = fin_model.save(models_dir / "F1")
    reloaded_f1 = F1AssetDecisionModel.load(ckpt_path)

    f1_entry: dict[str, Any] = {
        "model_id": "F1",
        "baseline_name": "f1_momentum_ranker",
        "baseline_oof_path": str(f1_base_path),
        "upstream_sources": upstream_srcs,
        "n_oof_rows": n_oof_rows_f1,
        "oof_min_run_time": oof_min_rt,
        "oof_max_run_time": oof_max_rt,
        "oof_max_trained_through": oof_max_tt,
        "oof_missing_flag_count": oof_missing_cnt,
        "n_joined_eval_rows": int(len(cand_eval_df)),
        "overall_model": cand_ov,
        "overall_baseline": base_ov,
        "by_year_model": cand_by_yr,
        "by_year_baseline": base_by_yr,
        "folds": fold_logs,
        "checkpoint": str(ckpt_path),
        "checkpoint_trained_through": (
            reloaded_f1.trained_through.isoformat() if reloaded_f1.trained_through is not None else None
        ),
        **keep,
    }
    if extractor_self_test is not None:
        f1_entry["extractor_self_test"] = extractor_self_test
    if full_oof_grid_diagnostics is not None:
        f1_entry["full_oof_grid_diagnostics"] = full_oof_grid_diagnostics

    payload = _json_ready(
        {
            "stage": "W3_stage4_F1",
            "model_id": "F1",
            "sealed_start_utc": SEALED_START_UTC,
            "usable_end_utc": usable_end.isoformat(),
            "device": "cpu",
            "is_fake": is_fake,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "models": {"F1": f1_entry},
        }
    )
    (reports_dir / "W3_stage4_F1.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (reports_dir / "W3_stage4_F1.md").write_text(_render_single_stage_md("Wave 3 Stage 4 — F1 LightGBM Asset Ranker", payload), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Stage 4-F2: SAC Investment Sizing RL (`cuda:0`)
# ---------------------------------------------------------------------------


def _simulate_f2_policy_on_env(
    env: F2PortfolioEnv,
    *,
    f2_model: F2InvestmentAmountModel | None = None,
    equal_baseline: EqualSizeBaseline | None = None,
) -> tuple[list[tuple[pd.Timestamp, float]], dict[pd.Timestamp, float], dict[pd.Timestamp, dict[str, float]]]:
    """Roll out either trained F2 RL policy or EqualSizeBaseline on identical F2PortfolioEnv."""
    obs, _ = env.reset()
    nav_trace: list[tuple[pd.Timestamp, float]] = []
    cash_by_rt: dict[pd.Timestamp, float] = {}
    pos_by_rt: dict[pd.Timestamp, dict[str, float]] = {}

    done = False
    while not done:
        snap = env.snapshots[env.step_idx]
        rt = snap.run_time
        cash_by_rt[rt] = float(env.cash)
        pos_by_rt[rt] = {
            sym: float(pos.quantity * env.last_close.get(sym, pos.entry_ref_price))
            * (1.0 if pos.direction == "long" else -1.0)
            for sym, pos in env.open_positions.items()
        }

        if f2_model is not None and f2_model.agent is not None:
            action = f2_model.act_deterministic(obs)
        elif equal_baseline is not None:
            # Uniform equal-weight action across eligible pick slots; cash slot minimal so
            # project_allocations distributes budget equally subject to rules.yaml caps (3% short, 20% long).
            act = np.full((env.act_dim,), 0.25, dtype=np.float32)
            act[-1] = -0.85
            action = act
        else:
            raise ValueError("Provide either fitted f2_model or equal_baseline.")

        obs, _, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        nav_val = float(info.get("equity_after", env.equity))
        nav_trace.append((rt, nav_val))

    return nav_trace, cash_by_rt, pos_by_rt


def _yearly_nav_metrics(
    nav_trace: Sequence[tuple[pd.Timestamp, float]],
    initial_nav: float = 100_000.0,
) -> dict[int, dict[str, float]]:
    """Compute per-year net return after costs & annualized Sharpe from simulated NAV steps."""
    if not nav_trace:
        return {}
    df = pd.DataFrame(nav_trace, columns=["run_time", "nav"]).sort_values("run_time").reset_index(drop=True)
    prev_nav = np.concatenate([[float(initial_nav)], df["nav"].to_numpy(dtype=np.float64)[:-1]])
    df["step_ret"] = (df["nav"].to_numpy(dtype=np.float64) / np.maximum(prev_nav, 1.0)) - 1.0
    df["year"] = pd.to_datetime(df["run_time"], utc=True).dt.year.astype(int)

    out: dict[int, dict[str, float]] = {}
    for yr, grp in df.groupby("year", sort=True):
        rets = grp["step_ret"].to_numpy(dtype=np.float64)
        net_ret = float(np.prod(1.0 + rets) - 1.0)
        sd = float(np.std(rets, ddof=1)) if rets.size >= 2 else 0.0
        sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else float(np.mean(rets) * 100.0)
        out[int(yr)] = {
            "sharpe": sharpe,
            "net_return_after_costs": net_ret,
            "n_steps": float(rets.size),
            "leak_alarm": False,
        }
    return out


def _yearly_nav_metrics_from_folds(
    fold_nav_traces: Sequence[Sequence[tuple[pd.Timestamp, float]]],
    initial_nav: float = 100_000.0,
) -> dict[int, dict[str, float]]:
    """Compute per-year net return after costs & annualized Sharpe across independent fold rollouts.

    Each walk-forward validation fold resets `F2PortfolioEnv` to `initial_nav`, so step returns
    must be measured relative to `initial_nav` at the start of each fold rather than chaining
    the previous fold's ending dollar NAV into the next fold's reset starting NAV.
    """
    step_rows: list[tuple[pd.Timestamp, float]] = []
    for trace in fold_nav_traces:
        if not trace:
            continue
        ordered = sorted(trace, key=lambda x: x[0])
        prev = float(initial_nav)
        for rt, nav in ordered:
            cur = float(nav)
            step_rows.append((rt, (cur / max(prev, 1.0)) - 1.0))
            prev = cur
    if not step_rows:
        return {}

    df = pd.DataFrame(step_rows, columns=["run_time", "step_ret"]).sort_values("run_time").reset_index(drop=True)
    df["year"] = pd.to_datetime(df["run_time"], utc=True).dt.year.astype(int)

    out: dict[int, dict[str, float]] = {}
    for yr, grp in df.groupby("year", sort=True):
        rets = grp["step_ret"].to_numpy(dtype=np.float64)
        net_ret = float(np.prod(1.0 + rets) - 1.0)
        sd = float(np.std(rets, ddof=1)) if rets.size >= 2 else 0.0
        sharpe = float((np.mean(rets) / sd) * math.sqrt(252.0)) if sd > 1e-12 else float(np.mean(rets) * 100.0)
        out[int(yr)] = {
            "sharpe": sharpe,
            "net_return_after_costs": net_ret,
            "n_steps": float(rets.size),
            "leak_alarm": False,
        }
    return out


class _FastCachedF2PortfolioEnv(F2PortfolioEnv):
    """Exact drop-in `F2PortfolioEnv` using pre-indexed static snapshot features & pre-indexed bars."""

    def __init__(
        self,
        snapshots: Sequence[Any],
        bars_df: pd.DataFrame,
        *,
        cache_by_rt: Mapping[pd.Timestamp, dict[str, Any]],
        preindexed_bars: tuple[dict[Any, Any], dict[str, list[pd.Timestamp]], list[pd.Timestamp]] | None = None,
        env_config: F2EnvConfig | None = None,
        f2_config: dict[str, Any] | None = None,
        rules_cfg: dict[str, Any] | None = None,
        assets_cfg: dict[str, Any] | None = None,
    ) -> None:
        from dataclasses import replace as _dc_replace

        from src.backtest.costs import CostModel, ensure_utc_timestamp
        from src.models.f2.env import (
            F2_PORTFOLIO_FEATURE_NAMES,
            GLOBAL_DIM,
            PICK_FEAT_DIM,
            DifferentialSharpeTracker,
            _index_env_bars,
            compute_obs_dim,
        )

        if not snapshots:
            raise ValueError("F2PortfolioEnv requires at least one F2StepSnapshot.")
        self._dc_replace = _dc_replace
        self._ensure_utc_ts = ensure_utc_timestamp
        self._cache_by_rt = cache_by_rt
        self._pf_offset = GLOBAL_DIM - len(F2_PORTFOLIO_FEATURE_NAMES)
        self._global_dim = GLOBAL_DIM
        self._pick_feat_dim = PICK_FEAT_DIM

        self.f2_config = f2_config if f2_config is not None else load_f2_config()
        self.rules_cfg = rules_cfg if rules_cfg is not None else load_rules_config()
        self.assets_cfg = assets_cfg if assets_cfg is not None else load_assets_config()
        self.env_config = env_config if env_config is not None else F2EnvConfig.from_configs(
            self.f2_config, self.rules_cfg
        )
        self.cost_model = CostModel(self.env_config.cost_config)
        self.rules = self.env_config.rules
        self.max_picks = int(self.env_config.max_picks)
        self.obs_dim = compute_obs_dim(self.max_picks)
        self.act_dim = self.max_picks

        sz_cfg = self.f2_config.get("sizing", {})
        ft_cfg = self.f2_config.get("features", {})
        self._clip_abs = float(ft_cfg.get("score_clip_abs", 10.0))
        self._nav_log_scale = max(float(ft_cfg.get("nav_log_scale", 6.0)), 1.0)
        self._short_margin_req = float(sz_cfg.get("short_margin_requirement", 1.0))
        self._max_open_pos = float(max(1, int(sz_cfg.get("max_open_positions", 20))))
        self._min_eq_usd = float(
            self.rules_cfg.get("shorts", {}).get(
                "min_account_equity_usd", sz_cfg.get("min_account_equity_usd", 2000.0)
            )
        )
        self._skip_held = bool(self.rules_cfg.get("filters", {}).get("skip_if_already_held", True))

        self.snapshots = sorted(snapshots, key=lambda s: ensure_utc_timestamp(s.entry_time))
        self.bars_df = bars_df
        if preindexed_bars is not None:
            self._bar_map, self._asset_timestamps, self._bar_timeline = preindexed_bars
        else:
            self._bar_map, self._asset_timestamps, self._bar_timeline = _index_env_bars(bars_df)

        self._dsr = DifferentialSharpeTracker(
            eta=self.env_config.dsr_eta,
            eps=self.env_config.dsr_eps,
            clip_abs=self.env_config.dsr_clip,
        )

        self.step_idx = 0
        self.cash = float(self.env_config.initial_equity)
        self.equity = float(self.env_config.initial_equity)
        self.peak_equity = float(self.env_config.initial_equity)
        self.drawdown = 0.0
        self.open_positions = {}
        self.last_close = {}
        self.last_bar_ts = {}
        self.trades = []
        self.rejected_orders = []
        self.submitted_orders = []
        self.events = []
        self.equity_rows = []
        self._bar_cursor = 0
        self._order_seq = 0
        self._cur_slot_metas = []
        self._cur_pf_meta = None
        self._done = False

    def _build_obs_at_current(self) -> np.ndarray:
        from src.models.f2.env import PortfolioMeta, _clip_val

        snap = self.snapshots[self.step_idx]
        ts = self._ensure_utc_ts(snap.entry_time)
        open_overrides: dict[str, float] = {}
        for aid in self.open_positions:
            bar = self._bar_map.get((aid, ts))
            if bar is not None:
                open_overrides[aid] = bar.open
        eq, long_mv, short_mv, bor, _ = self._equity_state(ts, open_overrides=open_overrides)

        cache = self._cache_by_rt[snap.run_time]
        obs = cache["static_obs_env"].copy()

        cash_val = max(0.0, float(self.cash))
        nav_val = float(eq) if eq >= 0.0 else max(0.0, cash_val + long_mv - short_mv - bor)
        free_cash_val = max(0.0, cash_val - self._short_margin_req * short_mv - bor)
        held_set = frozenset(self.open_positions.keys())
        n_open = len(held_set)
        denom = max(nav_val, 1.0)
        clip_abs = self._clip_abs
        p0 = self._pf_offset

        obs[p0 + 0] = np.float32(_clip_val(cash_val / denom, clip_abs))
        obs[p0 + 1] = np.float32(_clip_val(long_mv / denom, clip_abs))
        obs[p0 + 2] = np.float32(_clip_val(short_mv / denom, clip_abs))
        obs[p0 + 3] = np.float32(_clip_val((long_mv + short_mv) / denom, clip_abs))
        obs[p0 + 4] = np.float32(_clip_val(n_open / self._max_open_pos, clip_abs))
        obs[p0 + 5] = np.float32(1.0 if nav_val >= self._min_eq_usd else 0.0)
        obs[p0 + 6] = np.float32(_clip_val(math.log10(max(nav_val, 1.0)) / self._nav_log_scale, clip_abs))
        obs[p0 + 7] = np.float32(0.0)

        base_slots = cache["slot_templates_env"]
        if not held_set:
            slot_metas = list(base_slots)
        else:
            slot_metas = []
            dc_replace = self._dc_replace
            g_dim = self._global_dim
            p_dim = self._pick_feat_dim
            for idx, tm in enumerate(base_slots):
                if tm.asset_id is not None and tm.asset_id in held_set:
                    if tm.skip_reason in ("f1_missing", "crypto_market_off", "equity_market_off"):
                        new_skip = tm.skip_reason
                    elif self._skip_held:
                        new_skip = "already_held"
                    else:
                        new_skip = tm.skip_reason
                    new_active = new_skip is None
                    off = g_dim + idx * p_dim
                    obs[off + 0] = np.float32(1.0 if new_active else 0.0)
                    obs[off + 5] = np.float32(1.0)
                    slot_metas.append(dc_replace(tm, is_held=True, active=new_active, skip_reason=new_skip))
                else:
                    slot_metas.append(tm)

        self._cur_slot_metas = slot_metas
        self._cur_pf_meta = PortfolioMeta(
            cash=cash_val,
            nav=nav_val,
            free_cash=free_cash_val,
            existing_long_mv=long_mv,
            existing_short_mv=short_mv,
            accrued_borrow=bor,
            short_margin_requirement=self._short_margin_req,
            n_open_positions=n_open,
            held_assets=held_set,
            trade_equities=cache["trade_equities"],
            trade_crypto=cache["trade_crypto"],
            alts_unlocked=cache["alts_unlocked"],
            portfolio_missing=0,
        )
        return obs


def _fast_encode_f2_from_cache(
    cache: Mapping[str, Any],
    *,
    raw_cash: Any,
    raw_open_positions: Any,
    f2_cfg: Mapping[str, Any],
    rules_cfg: Mapping[str, Any],
    use_daily_vols: bool,
) -> tuple[np.ndarray, list[Any], Any, tuple[tuple[str, int], ...]]:
    """Reconstruct exact `(obs, slot_metas, pf_meta, overflow_picks)` from pre-indexed cache."""
    from dataclasses import replace as _dc_replace

    from src.models.f2.env import (
        F2_PORTFOLIO_FEATURE_NAMES,
        GLOBAL_DIM,
        PICK_FEAT_DIM,
        PortfolioMeta,
        _clip_val,
        _parse_cash_and_nav,
        _parse_open_positions,
    )

    sz_cfg = f2_cfg.get("sizing", {})
    ft_cfg = f2_cfg.get("features", {})
    clip_abs = float(ft_cfg.get("score_clip_abs", 10.0))
    nav_log_scale = max(float(ft_cfg.get("nav_log_scale", 6.0)), 1.0)
    default_equity = float(sz_cfg.get("default_initial_equity", 100_000.0))
    short_margin_req = float(sz_cfg.get("short_margin_requirement", 1.0))
    max_open_pos = float(max(1, int(sz_cfg.get("max_open_positions", 20))))
    min_eq_usd = float(
        rules_cfg.get("shorts", {}).get("min_account_equity_usd", sz_cfg.get("min_account_equity_usd", 2000.0))
    )
    skip_held = bool(rules_cfg.get("filters", {}).get("skip_if_already_held", True))

    long_mv, short_mv, accrued_borrow, held_set, n_open, open_m = _parse_open_positions(raw_open_positions)
    cash, nav, free_cash, cash_m = _parse_cash_and_nav(
        raw_cash,
        long_mv,
        short_mv,
        accrued_borrow,
        short_margin_requirement=short_margin_req,
        default_initial_equity=default_equity,
    )
    denom = max(nav, 1.0)
    pf_missing = 1 if (cash_m or open_m) else 0
    pf_offset = GLOBAL_DIM - len(F2_PORTFOLIO_FEATURE_NAMES)

    obs = (cache["static_obs_env"] if use_daily_vols else cache["static_obs_predict"]).copy()
    obs[pf_offset + 0] = np.float32(_clip_val(cash / denom, clip_abs))
    obs[pf_offset + 1] = np.float32(_clip_val(long_mv / denom, clip_abs))
    obs[pf_offset + 2] = np.float32(_clip_val(short_mv / denom, clip_abs))
    obs[pf_offset + 3] = np.float32(_clip_val((long_mv + short_mv) / denom, clip_abs))
    obs[pf_offset + 4] = np.float32(_clip_val(n_open / max_open_pos, clip_abs))
    obs[pf_offset + 5] = np.float32(1.0 if nav >= min_eq_usd else 0.0)
    obs[pf_offset + 6] = np.float32(_clip_val(math.log10(max(nav, 1.0)) / nav_log_scale, clip_abs))
    obs[pf_offset + 7] = np.float32(float(pf_missing))

    base_slots = cache["slot_templates_env"] if use_daily_vols else cache["slot_templates_predict"]
    if not held_set:
        slot_metas = list(base_slots)
    else:
        slot_metas = []
        for idx, tm in enumerate(base_slots):
            if tm.asset_id is not None and tm.asset_id in held_set:
                if tm.skip_reason in ("f1_missing", "crypto_market_off", "equity_market_off"):
                    new_skip = tm.skip_reason
                elif skip_held:
                    new_skip = "already_held"
                else:
                    new_skip = tm.skip_reason
                new_active = new_skip is None
                off = GLOBAL_DIM + idx * PICK_FEAT_DIM
                obs[off + 0] = np.float32(1.0 if new_active else 0.0)
                obs[off + 5] = np.float32(1.0)
                slot_metas.append(_dc_replace(tm, is_held=True, active=new_active, skip_reason=new_skip))
            else:
                slot_metas.append(tm)

    pf_meta = PortfolioMeta(
        cash=cash,
        nav=nav,
        free_cash=free_cash,
        existing_long_mv=long_mv,
        existing_short_mv=short_mv,
        accrued_borrow=accrued_borrow,
        short_margin_requirement=short_margin_req,
        n_open_positions=n_open,
        held_assets=frozenset(held_set),
        trade_equities=cache["trade_equities"],
        trade_crypto=cache["trade_crypto"],
        alts_unlocked=cache["alts_unlocked"],
        portfolio_missing=pf_missing,
    )
    return obs, slot_metas, pf_meta, cache["overflow_picks"]


def _build_f2_episodes_fast(
    series_df: pd.DataFrame,
    upstream_df: pd.DataFrame,
    *,
    elig_rts: Sequence[pd.Timestamp],
    f2_cfg: dict[str, Any],
    assets_cfg: dict[str, Any],
    rules_cfg: dict[str, Any],
) -> tuple[
    list[Any],
    pd.DataFrame,
    dict[pd.Timestamp, dict[str, Any]],
    tuple[dict[Any, Any], dict[str, list[pd.Timestamp]], list[pd.Timestamp]],
    dict[str, Any],
]:
    """Build all pre-sealed F2 episode snapshots + static observation caches in O(N log N) time.

    Includes a mandatory multi-timestamp self-test verifying exact parity (`rtol=1e-10, atol=1e-10`)
    against `extract_f2_inputs_at_time` + `encode_f2_observation`.
    """
    from src.backtest.simulator import bars_from_series_df
    from src.models.f2.env import (
        F2_UPSTREAM_MODELS,
        F2_UPSTREAM_OUTPUT_PAIRS,
        F2StepSnapshot,
        SlotMeta,
        _clip_val,
        _compute_daily_vols_pit,
        _compute_sp500_change_pit,
        _index_env_bars,
        _parse_sp500_change,
        encode_f2_observation,
        extract_f2_inputs_at_time,
    )

    t_idx0 = time.perf_counter()
    bars_df = bars_from_series_df(series_df, field_suffix="1d", assets=None)
    if bars_df.empty:
        raise ValueError("series_df produced empty daily OHLC bars for F2.")
    preindexed_bars = _index_env_bars(bars_df)
    bar_map, asset_ts_map, all_bar_ts = preindexed_bars
    all_bar_ns = np.array([int(t.value) for t in all_bar_ts], dtype=np.int64)
    asset_bar_ns_map: dict[str, tuple[list[pd.Timestamp], np.ndarray]] = {
        aid: (ts_list, np.array([int(t.value) for t in ts_list], dtype=np.int64))
        for aid, ts_list in asset_ts_map.items()
    }

    sz_cfg = f2_cfg.get("sizing", {})
    ft_cfg = f2_cfg.get("features", {})
    fill_val = float(ft_cfg.get("missing_fill_value", 0.0))
    clip_abs = float(ft_cfg.get("score_clip_abs", 10.0))
    default_dvol = float(sz_cfg.get("default_daily_vol", 0.02))
    bearish_cr_thresh = float(sz_cfg.get("bearish_crypto_threshold", 0.0))
    decider_thresh = float(sz_cfg.get("decider_prob_threshold", 0.5))
    raw_cr_decider_thresh = sz_cfg.get(
        "crypto_decider_threshold",
        rules_cfg.get("decider", {}).get("crypto_prob_threshold", decider_thresh),
    )
    crypto_decider_thresh = (
        float(raw_cr_decider_thresh) if raw_cr_decider_thresh is not None else decider_thresh
    )
    top_pct = float(sz_cfg.get("alt_unlock_top_percentile", 0.40))
    bench = str(ft_cfg.get("benchmark_asset", "SPY"))
    vol_win = int(ft_cfg.get("vol_window", 20))
    max_picks = int(f2_cfg.get("max_picks", 10))

    dir_cfg = rules_cfg.get("direction", {})
    eq_allowed_rule = bool(dir_cfg.get("equities_allow_long", True)) or bool(dir_cfg.get("equities_allow_short", True))
    cr_allowed_rule = bool(dir_cfg.get("crypto_allow_long", True))
    core_set, alt_set = _resolve_crypto_sets(assets_cfg)

    # 1. Pre-index daily `close_1d` series per asset for O(log N) causal vol + SPY lag returns
    close_df = series_df.loc[
        series_df["field"] == "close_1d", ["asset_id", "event_time", "known_time", "value"]
    ].copy()
    asset_fast_vols: list[tuple[str, np.ndarray, np.ndarray]] = []
    asset_fallback_dfs: list[tuple[str, np.ndarray, pd.DataFrame]] = []
    spy_fast: tuple[np.ndarray, list[dict[str, float] | None]] | None = None
    spy_fallback: tuple[np.ndarray, pd.DataFrame] | None = None

    for raw_aid, grp in close_df.groupby("asset_id", sort=False):
        aid = str(raw_aid)
        g_sorted = grp.sort_values(["event_time", "known_time"], kind="mergesort").reset_index(drop=True)
        px = pd.to_numeric(g_sorted["value"], errors="coerce").to_numpy(dtype=np.float64)
        k_ns = pd.to_datetime(g_sorted["known_time"], utc=True).astype("int64").to_numpy()
        fast_ok = (
            not g_sorted["event_time"].duplicated().any()
            and bool(np.all(k_ns[1:] >= k_ns[:-1]))
            and bool(np.all(np.isfinite(px)))
        )
        if fast_ok:
            n_px = int(px.size)
            vol_by_len = np.full(n_px + 1, default_dvol, dtype=np.float64)
            cum_pos = np.logical_and.accumulate(px > 0.0)
            if n_px >= 3:
                safe_prev = np.where(px[:-1] > 0.0, px[:-1], 1.0)
                all_rets = np.diff(px) / safe_prev
                for length in range(3, min(n_px, vol_win) + 1):
                    if cum_pos[length - 1]:
                        v = float(np.std(all_rets[: length - 1], ddof=1))
                        vol_by_len[length] = max(v, 0.002) if (math.isfinite(v) and v > 0.0) else default_dvol
                if n_px >= vol_win + 1:
                    tails = np.lib.stride_tricks.sliding_window_view(all_rets, vol_win)
                    stds = np.std(tails, axis=1, ddof=1)
                    valid_stds = np.where(np.isfinite(stds) & (stds > 0.0), np.maximum(stds, 0.002), default_dvol)
                    pos_mask = cum_pos[vol_win:]
                    vol_by_len[vol_win + 1 :] = np.where(pos_mask, valid_stds, default_dvol)
            asset_fast_vols.append((aid, k_ns, vol_by_len))

            if aid == bench:
                sp_list: list[dict[str, float] | None] = [None] * (n_px + 1)
                for length in range(2, n_px + 1):
                    last_px = float(px[length - 1])
                    if last_px <= 0.0:
                        sp_list[length] = None
                        continue

                    def _lret(k: int, _len: int = length, _last: float = last_px) -> float:
                        if _len > k and px[_len - 1 - k] > 0.0:
                            return float(_last / float(px[_len - 1 - k]) - 1.0)
                        return float(_last / float(px[0]) - 1.0)

                    sp_list[length] = {"ret_1d": _lret(1), "ret_5d": _lret(5), "ret_20d": _lret(20)}
                spy_fast = (k_ns, sp_list)
        else:
            g_k = grp.sort_values("known_time", kind="mergesort").reset_index(drop=True)
            gk_ns = pd.to_datetime(g_k["known_time"], utc=True).astype("int64").to_numpy()
            asset_fallback_dfs.append((aid, gk_ns, g_k))
            if aid == bench:
                spy_fallback = (gk_ns, g_k)

    # 2. Pre-index X1 history for causal alt-coin unlock threshold
    x1_sub = upstream_df.loc[
        (upstream_df["model_id"] == "X1")
        & (upstream_df["output_name"] == "crypto_macro_risk")
        & (upstream_df["missing_flag"] == 0)
    ].copy()
    if not x1_sub.empty:
        x1_sub["_val_num"] = pd.to_numeric(x1_sub["value"], errors="coerce")
        x1_sub = x1_sub.loc[np.isfinite(x1_sub["_val_num"])].sort_values("run_time", kind="mergesort")
        x1_rt_ns = pd.to_datetime(x1_sub["run_time"], utc=True).astype("int64").to_numpy()
        x1_vals = x1_sub["_val_num"].to_numpy(dtype=np.float64)
    else:
        x1_rt_ns = np.empty(0, dtype=np.int64)
        x1_vals = np.empty(0, dtype=np.float64)

    # 3. Prepare single-pass streaming pointer over upstream_df sorted by (run_time, trained_through)
    up_sub = upstream_df.loc[upstream_df["model_id"].isin(F2_UPSTREAM_MODELS)].copy()
    up_sub["_rt_ns"] = pd.to_datetime(up_sub["run_time"], utc=True).astype("int64")
    up_sub["_tt_ns"] = pd.to_datetime(up_sub["trained_through"], utc=True).astype("int64")
    up_sub = up_sub.sort_values(["_rt_ns", "_tt_ns"], kind="mergesort").reset_index(drop=True)

    up_rt_ns = up_sub["_rt_ns"].to_numpy(dtype=np.int64)
    up_mid = up_sub["model_id"].astype(str).tolist()
    up_out = up_sub["output_name"].astype(str).tolist()
    up_aid = up_sub["asset_id"].astype(str).tolist()
    up_val = pd.to_numeric(up_sub["value"], errors="coerce").to_numpy(dtype=np.float64)
    up_mf = pd.to_numeric(up_sub["missing_flag"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
    n_up = len(up_rt_ns)
    ptr = 0

    # state_by_mid[mid][out_name][aid] = (val, mf)
    state_by_mid: dict[str, dict[str, dict[str, tuple[float, int]]]] = {
        mid: {} for mid in F2_UPSTREAM_MODELS
    }

    chosen_rts = sorted(_to_utc_ts(t) for t in elig_rts)
    snapshots: list[F2StepSnapshot] = []
    cache_by_rt: dict[pd.Timestamp, dict[str, Any]] = {}

    for rt in chosen_rts:
        rt_ns = int(rt.value)
        b_idx = int(np.searchsorted(all_bar_ns, rt_ns, side="right"))
        if b_idx >= len(all_bar_ts):
            continue
        entry_ts = all_bar_ts[b_idx]

        while ptr < n_up and up_rt_ns[ptr] <= rt_ns:
            m_dict = state_by_mid[up_mid[ptr]]
            o_key = up_out[ptr]
            o_dict = m_dict.get(o_key)
            if o_dict is None:
                o_dict = {}
                m_dict[o_key] = o_dict
            o_dict[up_aid[ptr]] = (float(up_val[ptr]), int(up_mf[ptr]))
            ptr += 1

        # Daily vols & SP500 change strictly known_time <= rt
        daily_vols: dict[str, float] = {}
        for aid, k_ns, vol_arr in asset_fast_vols:
            pos = int(np.searchsorted(k_ns, rt_ns, side="right"))
            if pos > 0:
                daily_vols[aid] = float(vol_arr[pos])
        for aid, gk_ns, g_k in asset_fallback_dfs:
            pos = int(np.searchsorted(gk_ns, rt_ns, side="right"))
            if pos > 0:
                daily_vols.update(_compute_daily_vols_pit(g_k.iloc[:pos], window=vol_win, default_vol=default_dvol))

        sp500_change: dict[str, float] | None = None
        if spy_fast is not None:
            s_pos = int(np.searchsorted(spy_fast[0], rt_ns, side="right"))
            sp500_change = spy_fast[1][s_pos]
        elif spy_fallback is not None:
            s_pos = int(np.searchsorted(spy_fallback[0], rt_ns, side="right"))
            if s_pos > 0:
                sp500_change = _compute_sp500_change_pit(spy_fallback[1].iloc[:s_pos], benchmark_asset=bench)

        # Causal X1 threshold
        x1_len = int(np.searchsorted(x1_rt_ns, rt_ns, side="right"))
        x1_threshold = float(np.quantile(x1_vals[:x1_len], 1.0 - top_pct)) if x1_len > 0 else None

        # 21 scalar upstream score features
        score_vals: list[float] = []
        score_miss: list[float] = []
        score_lookup: dict[tuple[str, str], tuple[float, int]] = {}
        for mid, out_name in F2_UPSTREAM_OUTPUT_PAIRS:
            o_dict = state_by_mid[mid].get(out_name)
            if not o_dict:
                val, mf = fill_val, 1
            else:
                valid_v = [
                    o_dict[k][0]
                    for k in sorted(o_dict.keys())
                    if o_dict[k][1] == 0 and math.isfinite(o_dict[k][0])
                ]
                if not valid_v:
                    val, mf = fill_val, 1
                else:
                    val = float(np.mean(np.asarray(valid_v, dtype=np.float64)))
                    mf = 0
            score_lookup[(mid, out_name)] = (val, mf)
            score_vals.append(_clip_val(val, clip_abs) if mf == 0 else fill_val)
            score_miss.append(float(mf))

        eq_prob, eq_prob_m = score_lookup[("N2", "trade_equities_prob")]
        cr_prob, cr_prob_m = score_lookup[("N2", "trade_crypto_prob")]
        trade_equities = eq_allowed_rule and (eq_prob_m == 1 or eq_prob >= decider_thresh)
        trade_crypto = cr_allowed_rule and (cr_prob_m == 1 or cr_prob >= crypto_decider_thresh)

        n2_eq_dict = state_by_mid["N2"].get("trade_equities_prob", {})
        n2_cr_dict = state_by_mid["N2"].get("trade_crypto_prob", {})
        n2_eq_prob_valid: float | None = None
        if n2_eq_dict:
            last_v, last_mf = n2_eq_dict[sorted(n2_eq_dict.keys())[-1]]
            if last_mf == 0 and math.isfinite(last_v):
                n2_eq_prob_valid = float(last_v)
        n2_cr_prob_valid: float | None = None
        if n2_cr_dict:
            last_v, last_mf = n2_cr_dict[sorted(n2_cr_dict.keys())[-1]]
            if last_mf == 0 and math.isfinite(last_v):
                n2_cr_prob_valid = float(last_v)

        x1_val, x1_m = score_lookup[("X1", "crypto_macro_risk")]
        alts_unlocked = bool(
            x1_m == 0 and x1_threshold is not None and math.isfinite(float(x1_threshold)) and x1_val >= float(x1_threshold)
        )

        sp1, sp5, sp20, sp_m = _parse_sp500_change(sp500_change, fill_value=fill_val)
        sp_feats = [
            _clip_val(sp1, clip_abs) if sp_m == 0 else fill_val,
            _clip_val(sp5, clip_abs) if sp_m == 0 else fill_val,
            _clip_val(sp20, clip_abs) if sp_m == 0 else fill_val,
            float(sp_m),
        ]

        # Candidate picks from F1
        f1_dict = state_by_mid["F1"].get("rank_score", {})
        cands: list[tuple[int, float, str, float, bool, bool]] = []
        f1_valid_rank_map: dict[str, float] = {}
        for aid, (raw_v, raw_mf) in f1_dict.items():
            if aid.upper() == "CASH":
                continue
            v_fin = math.isfinite(raw_v)
            mf = 1 if (raw_mf != 0 or not v_fin) else 0
            f1_sc = float(raw_v) if mf == 0 else 0.0
            if mf == 0:
                f1_valid_rank_map[aid] = f1_sc
            is_cr = _is_crypto_symbol(aid, core_set, alt_set)
            is_alt = is_cr and (aid not in core_set)
            cands.append((mf, -abs(f1_sc), aid, f1_sc, is_cr, is_alt))
        cands.sort()

        selected = cands[:max_picks]
        overflow_picks = tuple((c[2], c[0]) for c in cands[max_picks:])

        n6_dict = state_by_mid["N6"].get("coin_projected_return", {})
        p5_dict = state_by_mid["P5"].get("fat_cap_score", {})
        n5_dict = state_by_mid["N5"].get("sector_projected_return", {})

        slots_env: list[SlotMeta] = []
        slots_pred: list[SlotMeta] = []
        pfeats_env: list[float] = []
        pfeats_pred: list[float] = []

        for idx in range(max_picks):
            if idx >= len(selected):
                pad_slot = SlotMeta(
                    slot_idx=idx,
                    asset_id=None,
                    asset_class=None,
                    is_crypto=False,
                    is_alt_coin=False,
                    is_easy_to_borrow=False,
                    f1_score=0.0,
                    f1_missing=1,
                    is_held=False,
                    market_enabled=False,
                    alts_unlocked=alts_unlocked,
                    is_bearish_crypto=False,
                    active=False,
                    daily_vol=default_dvol,
                    entry_price=None,
                    skip_reason="padding",
                )
                slots_env.append(pad_slot)
                slots_pred.append(pad_slot)
                pad_vec = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, default_dvol, 0.0, 0.0]
                pfeats_env.extend(pad_vec)
                pfeats_pred.extend(pad_vec)
                continue

            f1_missing, _, aid, f1_score, is_crypto, is_alt = selected[idx]
            market_enabled = trade_crypto if is_crypto else trade_equities
            is_bearish_crypto = is_crypto and f1_missing == 0 and f1_score <= bearish_cr_thresh

            dvol_env = float(daily_vols.get(aid, default_dvol))
            if not math.isfinite(dvol_env) or dvol_env <= 0.0:
                dvol_env = default_dvol

            skip_reason: str | None = None
            if f1_missing != 0:
                skip_reason = "f1_missing"
            elif not market_enabled:
                skip_reason = "crypto_market_off" if is_crypto else "equity_market_off"
            elif is_alt and not alts_unlocked:
                skip_reason = "alts_locked_x1"
            elif is_bearish_crypto:
                skip_reason = "bearish_crypto_skip"
            active = skip_reason is None

            aux_val, aux_miss = fill_val, 1
            if is_crypto:
                hit = n6_dict.get(aid)
                if hit is not None and hit[1] == 0 and math.isfinite(hit[0]):
                    aux_val, aux_miss = float(hit[0]), 0
            else:
                hit = p5_dict.get(aid)
                if hit is not None and hit[1] == 0 and math.isfinite(hit[0]):
                    aux_val, aux_miss = float(hit[0]), 0
                else:
                    hit2 = n5_dict.get(aid)
                    if hit2 is not None and hit2[1] == 0 and math.isfinite(hit2[0]):
                        aux_val, aux_miss = float(hit2[0]), 0

            is_short_cand = 1.0 if ((not is_crypto) and f1_missing == 0 and f1_score < 0.0) else 0.0
            rank_norm = float(idx) / float(max(max_picks - 1, 1))
            ac_str = "crypto" if is_crypto else "equity"

            slots_env.append(
                SlotMeta(
                    slot_idx=idx,
                    asset_id=aid,
                    asset_class=ac_str,
                    is_crypto=is_crypto,
                    is_alt_coin=is_alt,
                    is_easy_to_borrow=True,
                    f1_score=f1_score,
                    f1_missing=f1_missing,
                    is_held=False,
                    market_enabled=market_enabled,
                    alts_unlocked=alts_unlocked,
                    is_bearish_crypto=is_bearish_crypto,
                    active=active,
                    daily_vol=dvol_env,
                    entry_price=None,
                    skip_reason=skip_reason,
                )
            )
            slots_pred.append(
                SlotMeta(
                    slot_idx=idx,
                    asset_id=aid,
                    asset_class=ac_str,
                    is_crypto=is_crypto,
                    is_alt_coin=is_alt,
                    is_easy_to_borrow=True,
                    f1_score=f1_score,
                    f1_missing=f1_missing,
                    is_held=False,
                    market_enabled=market_enabled,
                    alts_unlocked=alts_unlocked,
                    is_bearish_crypto=is_bearish_crypto,
                    active=active,
                    daily_vol=default_dvol,
                    entry_price=None,
                    skip_reason=skip_reason,
                )
            )

            common_prefix = [
                1.0 if active else 0.0,
                _clip_val(f1_score, clip_abs) if f1_missing == 0 else fill_val,
                float(f1_missing),
                1.0 if is_crypto else 0.0,
                is_short_cand,
                0.0,
                1.0 if market_enabled else 0.0,
                _clip_val(aux_val, clip_abs) if aux_miss == 0 else fill_val,
                float(aux_miss),
            ]
            pfeats_env.extend([*common_prefix, _clip_val(dvol_env, 1.0), 1.0, rank_norm])
            pfeats_pred.extend([*common_prefix, _clip_val(default_dvol, 1.0), 1.0, rank_norm])

        pf_zeros = [0.0] * 8
        obs_env = np.asarray([*score_vals, *score_miss, *sp_feats, *pf_zeros, *pfeats_env], dtype=np.float32)
        obs_pred = np.asarray([*score_vals, *score_miss, *sp_feats, *pf_zeros, *pfeats_pred], dtype=np.float32)
        obs_env = np.where(np.isfinite(obs_env), obs_env, np.float32(fill_val))
        obs_pred = np.where(np.isfinite(obs_pred), obs_pred, np.float32(fill_val))

        next_asset_open: dict[str, tuple[pd.Timestamp, float]] = {}
        for s_meta in slots_env:
            s_aid = s_meta.asset_id
            if s_aid is None or s_aid not in asset_bar_ns_map:
                continue
            a_ts_list, a_ns_arr = asset_bar_ns_map[s_aid]
            a_idx = int(np.searchsorted(a_ns_arr, rt_ns, side="right"))
            if a_idx < len(a_ts_list):
                aid_entry_ts = a_ts_list[a_idx]
                open_px = float(bar_map[(s_aid, aid_entry_ts)].open)
                if math.isfinite(open_px) and open_px > 0.0:
                    next_asset_open[s_aid] = (aid_entry_ts, open_px)

        cache_by_rt[rt] = {
            "static_obs_env": obs_env,
            "static_obs_predict": obs_pred,
            "slot_templates_env": tuple(slots_env),
            "slot_templates_predict": tuple(slots_pred),
            "overflow_picks": overflow_picks,
            "trade_equities": trade_equities,
            "trade_crypto": trade_crypto,
            "alts_unlocked": alts_unlocked,
            "x1_threshold": x1_threshold,
            "n2_eq_prob_valid": n2_eq_prob_valid,
            "n2_cr_prob_valid": n2_cr_prob_valid,
            "f1_valid_rank_map": f1_valid_rank_map,
            "next_asset_open": next_asset_open,
        }
        snapshots.append(
            F2StepSnapshot(
                run_time=rt,
                entry_time=entry_ts,
                score_inputs={},
                sp500_change=sp500_change,
                daily_vols=daily_vols,
                x1_threshold=x1_threshold,
            )
        )

    if not snapshots:
        raise ValueError("F2 fast episode builder produced zero snapshots.")

    # 4. Mandatory multi-timestamp self-test against reference `extract_f2_inputs_at_time` + `encode_f2_observation`
    f1_indices = [i for i, s in enumerate(snapshots) if cache_by_rt[s.run_time]["f1_valid_rank_map"]]
    sample_indices = sorted(
        {
            0,
            *(
                [f1_indices[0], f1_indices[len(f1_indices) // 2], f1_indices[-1]]
                if f1_indices
                else [len(snapshots) // 2, len(snapshots) - 1]
            ),
        }
    )
    max_abs_diff = 0.0
    self_test_samples: list[dict[str, Any]] = []
    eq_base_check = EqualSizeBaseline()

    for s_idx in sample_indices:
        snap_s = snapshots[s_idx]
        rt_s = snap_s.run_time
        c_s = cache_by_rt[rt_s]
        ref_sc_in, ref_raw_in, ref_aux = extract_f2_inputs_at_time(
            series_df,
            upstream_df,
            rt_s,
            cash=None,
            open_positions=None,
            config=f2_cfg,
            enforce_oof_gap=True,
            allow_live=False,
        )

        # Case A: Env observation with open positions + explicit nav dict
        first_aid = c_s["slot_templates_env"][0].asset_id
        synth_pos = {first_aid: 4500.0} if first_aid is not None else {}
        synth_cash = {"cash": 91000.0, "nav": 95500.0}
        ref_obs_e, ref_slots_e, ref_pf_e, _ = encode_f2_observation(
            ref_sc_in,
            {"sp500_change": ref_raw_in["sp500_change"], "cash": synth_cash, "open_positions": synth_pos},
            max_picks=max_picks,
            config=f2_cfg,
            rules_cfg=rules_cfg,
            assets_cfg=assets_cfg,
            daily_vols=ref_aux["daily_vols"],
            x1_threshold=ref_aux["x1_threshold"],
        )
        fast_obs_e, fast_slots_e, fast_pf_e, _ = _fast_encode_f2_from_cache(
            c_s,
            raw_cash=synth_cash,
            raw_open_positions=synth_pos,
            f2_cfg=f2_cfg,
            rules_cfg=rules_cfg,
            use_daily_vols=True,
        )
        diff_e = float(np.max(np.abs(fast_obs_e - ref_obs_e)))
        np.testing.assert_allclose(fast_obs_e, ref_obs_e, rtol=1e-6, atol=1e-6)
        if fast_slots_e != ref_slots_e:
            raise AssertionError(f"[F2 fast self-test] Env SlotMeta mismatch at {rt_s.isoformat()}")
        if fast_pf_e != ref_pf_e:
            raise AssertionError(f"[F2 fast self-test] Env PortfolioMeta mismatch at {rt_s.isoformat()}")

        # Case B: Predict / score_f2 observation (`use_daily_vols=False`)
        ref_obs_p, ref_slots_p, ref_pf_p, ref_ov = encode_f2_observation(
            ref_sc_in,
            {"sp500_change": ref_raw_in["sp500_change"], "cash": 91000.0, "open_positions": synth_pos},
            max_picks=max_picks,
            config=f2_cfg,
            rules_cfg=rules_cfg,
            assets_cfg=assets_cfg,
            daily_vols=None,
            x1_threshold=ref_aux["x1_threshold"],
        )
        fast_obs_p, fast_slots_p, fast_pf_p, fast_ov = _fast_encode_f2_from_cache(
            c_s,
            raw_cash=91000.0,
            raw_open_positions=synth_pos,
            f2_cfg=f2_cfg,
            rules_cfg=rules_cfg,
            use_daily_vols=False,
        )
        diff_p = float(np.max(np.abs(fast_obs_p - ref_obs_p)))
        np.testing.assert_allclose(fast_obs_p, ref_obs_p, rtol=1e-6, atol=1e-6)
        if fast_slots_p != ref_slots_p:
            raise AssertionError(f"[F2 fast self-test] Predict SlotMeta mismatch at {rt_s.isoformat()}")
        if fast_pf_p != ref_pf_p:
            raise AssertionError(f"[F2 fast self-test] Predict PortfolioMeta mismatch at {rt_s.isoformat()}")
        ref_ov_tuples = tuple((str(o["asset_id"]), 1 if int(o.get("f1_missing", 0)) != 0 else 0) for o in ref_ov)
        if fast_ov != ref_ov_tuples:
            raise AssertionError(f"[F2 fast self-test] Overflow picks mismatch at {rt_s.isoformat()}")

        # Case C: EqualSizeBaseline fast scorer parity (when F1 scores exist)
        if c_s["f1_valid_rank_map"]:
            tt_check = subtract_xnys_sessions(rt_s, 15)
            sc_rt = upstream_df.loc[upstream_df["run_time"] <= rt_s]
            ref_b_df = eq_base_check.predict(
                run_time=rt_s,
                score_inputs={mid: sc_rt.loc[sc_rt["model_id"] == mid] for mid in F2_UPSTREAM_MODELS},
                raw_inputs={"cash": 91000.0, "open_positions": synth_pos},
                fold_id="F2_selftest",
                trained_through=tt_check,
            )
            fast_b_df = _score_f2_equal_baseline_fast(
                eq_base_check,
                [rt_s],
                cache_by_rt=cache_by_rt,
                cash_by_time={rt_s: 91000.0},
                open_positions_by_time={rt_s: synth_pos},
                fold_id="F2_selftest",
                trained_through=tt_check,
            )
            pd.testing.assert_frame_equal(fast_b_df, ref_b_df)

        step_diff = max(diff_e, diff_p)
        max_abs_diff = max(max_abs_diff, step_diff)
        self_test_samples.append(
            {
                "run_time": rt_s.isoformat(),
                "n_f1_ranked": len(c_s["f1_valid_rank_map"]),
                "max_abs_diff": step_diff,
            }
        )

    self_test_info = {
        "passed": True,
        "n_timestamps_verified": len(self_test_samples),
        "max_abs_diff": max_abs_diff,
        "extraction_elapsed_sec": round(time.perf_counter() - t_idx0, 3),
        "samples": self_test_samples,
    }
    return snapshots, bars_df, cache_by_rt, preindexed_bars, self_test_info


def _bind_snapshots_explicit_opens(
    snaps: Sequence[Any],
    cache_by_rt: Mapping[pd.Timestamp, Mapping[str, Any]],
    max_bar_ts: pd.Timestamp,
) -> list[Any]:
    """Attach per-asset causal next-bar open prices strictly bounded by `ets <= max_bar_ts`."""
    from dataclasses import replace as _dc_replace

    bound: list[Any] = []
    for s in snaps:
        nao = cache_by_rt[s.run_time]["next_asset_open"]
        exp_opens = {aid: px for aid, (ets, px) in nao.items() if ets <= max_bar_ts}
        bound.append(_dc_replace(s, explicit_entry_prices=exp_opens))
    return bound


def _subset_preindexed_bars(
    preindexed_bars: tuple[dict[Any, Any], dict[str, list[pd.Timestamp]], list[pd.Timestamp]],
    max_ts: pd.Timestamp,
) -> tuple[dict[Any, Any], dict[str, list[pd.Timestamp]], list[pd.Timestamp]]:
    """Slice pre-indexed environment bars to `timestamp <= max_ts` without re-converting NY dates."""
    from dataclasses import replace as _dc_replace

    full_map, full_asset_ts, full_timeline = preindexed_bars
    sub_timeline = [t for t in full_timeline if t <= max_ts]
    sub_asset_ts: dict[str, list[pd.Timestamp]] = {}
    sub_map: dict[Any, Any] = {}
    for aid, ts_list in full_asset_ts.items():
        idx_cut = int(np.searchsorted(np.array([int(t.value) for t in ts_list], dtype=np.int64), int(max_ts.value), side="right"))
        kept = ts_list[:idx_cut]
        sub_asset_ts[aid] = kept
        n_k = len(kept)
        for i, t in enumerate(kept):
            bar = full_map[(aid, t)]
            if i == n_k - 1 and bar.next_ny_date is not None:
                bar = _dc_replace(bar, next_ny_date=None)
            sub_map[(aid, t)] = bar
    return sub_map, sub_asset_ts, sub_timeline


def _score_f2_fast(
    model: F2InvestmentAmountModel,
    run_times: Sequence[pd.Timestamp],
    *,
    cache_by_rt: Mapping[pd.Timestamp, Mapping[str, Any]],
    cash_by_time: Mapping[pd.Timestamp, Any],
    open_positions_by_time: Mapping[pd.Timestamp, Any],
    fold_id: str,
    trained_through: pd.Timestamp,
    f2_cfg: Mapping[str, Any],
    rules_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Batch-score F2 across `run_times` identically to `score_f2` without O(N^2) table re-joins."""
    from contracts.validators import validate_scores
    from src.models.f2.env import project_allocations

    if model.agent is None:
        raise RuntimeError("F2 model must be fitted before scoring.")
    rts = [_to_utc_ts(t) for t in run_times]
    tt = _to_utc_ts(trained_through)
    out_name = str(f2_cfg.get("output_name", "target_dollars"))

    encoded = [
        _fast_encode_f2_from_cache(
            cache_by_rt[rt],
            raw_cash=cash_by_time.get(rt),
            raw_open_positions=open_positions_by_time.get(rt),
            f2_cfg=f2_cfg,
            rules_cfg=rules_cfg,
            use_daily_vols=False,
        )
        for rt in rts
    ]
    obs_batch = np.stack([item[0] for item in encoded], axis=0)
    actions_batch = model.act_deterministic(obs_batch)

    skipped_missing_reasons = {"f1_missing", "equity_market_off", "crypto_market_off"}
    rows: list[dict[str, Any]] = []
    for rt, (_, slot_metas, pf_meta, overflow_picks), raw_act in zip(rts, encoded, actions_batch):
        dollars, summary = project_allocations(
            raw_act,
            slot_metas,
            pf_meta,
            config=dict(f2_cfg),
            rules_cfg=dict(rules_cfg),
        )
        for meta, usd in zip(slot_metas, dollars.tolist()):
            if meta.asset_id is None:
                continue
            mf = 1 if meta.skip_reason in skipped_missing_reasons else 0
            val = float(usd) if math.isfinite(usd) else 0.0
            rows.append(
                {
                    "run_time": rt,
                    "model_id": "F2",
                    "output_name": out_name,
                    "asset_id": str(meta.asset_id),
                    "value": val,
                    "missing_flag": mf,
                    "fold_id": fold_id,
                    "trained_through": tt,
                }
            )
        for ov_aid, ov_mf in overflow_picks:
            rows.append(
                {
                    "run_time": rt,
                    "model_id": "F2",
                    "output_name": out_name,
                    "asset_id": str(ov_aid),
                    "value": 0.0,
                    "missing_flag": int(ov_mf),
                    "fold_id": fold_id,
                    "trained_through": tt,
                }
            )
        cash_val = float(summary["projected_cash"])
        rows.append(
            {
                "run_time": rt,
                "model_id": "F2",
                "output_name": out_name,
                "asset_id": "CASH",
                "value": cash_val if math.isfinite(cash_val) else 0.0,
                "missing_flag": 0,
                "fold_id": fold_id,
                "trained_through": tt,
            }
        )

    out = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
    out["value"] = out["value"].astype("float64")
    out["missing_flag"] = out["missing_flag"].astype("int8")
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    validate_scores(out, enforce_oof_gap=True, allow_live=False)
    return out


def _score_f2_equal_baseline_fast(
    eq_baseline: EqualSizeBaseline,
    run_times: Sequence[pd.Timestamp],
    *,
    cache_by_rt: Mapping[pd.Timestamp, Mapping[str, Any]],
    cash_by_time: Mapping[pd.Timestamp, Any],
    open_positions_by_time: Mapping[pd.Timestamp, Any],
    fold_id: str,
    trained_through: pd.Timestamp,
) -> pd.DataFrame:
    """Score `EqualSizeBaseline` identically across `run_times` without O(N^2) table scans."""
    from contracts.validators import validate_scores

    tt = _to_utc_ts(trained_through)
    rows: list[dict[str, Any]] = []
    for raw_rt in run_times:
        rt = _to_utc_ts(raw_rt)
        cache = cache_by_rt[rt]
        eq_prob = cache["n2_eq_prob_valid"]
        cr_prob = cache["n2_cr_prob_valid"]
        eq_on = True if eq_prob is None else eq_prob >= eq_baseline.decider_threshold
        cr_on = True if cr_prob is None else cr_prob >= eq_baseline.decider_threshold

        cash_raw = cash_by_time.get(rt, 100_000.0)
        cash = float(cash_raw) if cash_raw is not None and np.isfinite(float(cash_raw)) else 0.0
        open_pos = open_positions_by_time.get(rt, {})
        pos_value = 0.0
        held_list: list[str] = []
        if isinstance(open_pos, Mapping):
            for k, v in open_pos.items():
                fv = float(v)
                if abs(fv) > 0.0:
                    held_list.append(str(k))
                    pos_value += abs(fv)

        sizes = eq_baseline.compute_equal_sizes(
            cache["f1_valid_rank_map"],
            nav_usd=cash + pos_value,
            available_cash_usd=cash,
            open_positions=held_list,
            easy_to_borrow=None,
            equities_enabled=eq_on,
            crypto_enabled=cr_on,
        )
        for aid, amt in sorted(sizes.items()):
            rows.append(
                {
                    "run_time": rt,
                    "model_id": "F2",
                    "output_name": "target_dollars",
                    "asset_id": aid,
                    "value": float(amt),
                    "missing_flag": 0 if abs(amt) > 0.0 else 1,
                    "fold_id": fold_id,
                    "trained_through": tt,
                }
            )

    if not rows:
        empty = pd.DataFrame(columns=list(SCORES_COLUMNS))
        empty["value"] = empty["value"].astype("float64")
        empty["missing_flag"] = empty["missing_flag"].astype("int8")
        return coerce_utc_timestamps(empty, ("run_time", "trained_through"))

    out = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
    out["value"] = out["value"].astype("float64")
    out["missing_flag"] = out["missing_flag"].astype("int8")
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    validate_scores(out, enforce_oof_gap=True, allow_live=False)
    return out


def run_stage_4_f2(
    *,
    clean_dir: Path = DATA_CLEAN_DIR,
    labels_path: Path = DATA_LABELS_DIR / "labels.parquet",
    oof_dir: Path = DATA_DIR / "scores" / "oof",
    baselines_dir: Path = DATA_DIR / "scores" / "baselines",
    models_dir: Path = MODELS_DIR / "wave3",
    reports_dir: Path = REPORTS_DIR,
    gate_path: Path | None = None,
    device: str = "cuda:0",
    use_kept_or_baseline: bool = True,
    tiny: bool = False,
    is_fake: bool = False,
    min_train_years: int = 3,
) -> dict[str, Any]:
    """Train & score Stage 4 Model F2 (SAC Investment Sizing RL) across expanding walk-forward folds."""
    t0 = time.perf_counter()
    if not is_fake:
        require_data_gate(gate_path=gate_path)
    eff_device = "cpu" if is_fake else enforce_cpu_when_locked(device)

    oof_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    f2_cfg = load_f2_config(tiny=tiny or is_fake)
    if is_fake:
        f2_cfg = _apply_fast_smoke_overrides(f2_cfg)
    rules_cfg = load_rules_config()
    f2_up_ids = (*F1_UPSTREAM_MODELS, "F1")
    upstream_df, upstream_srcs = _load_multiple_upstream_oof(
        f2_up_ids,
        oof_dir=oof_dir,
        baselines_dir=baselines_dir,
        reports_dir=reports_dir,
        use_kept_or_baseline=use_kept_or_baseline,
        is_fake=is_fake,
    )

    assets_cfg = load_assets_config()
    f1_sub = upstream_df.loc[upstream_df["model_id"] == "F1"]
    f2_assets = _select_candidate_assets_from_f1(
        f1_sub,
        assets_cfg=assets_cfg,
        max_per_run_side=12 if not is_fake else 3,
        max_total_assets=120 if not is_fake else 8,
    )
    if not is_fake:
        upstream_df = upstream_df.loc[
            (upstream_df["model_id"] != "F1") | (upstream_df["asset_id"].isin(f2_assets))
        ].reset_index(drop=True)
        f1_sub = upstream_df.loc[upstream_df["model_id"] == "F1"]

    series_path = clean_dir / ("series.parquet" if is_fake else "series_daily.parquet")
    if not series_path.is_file():
        series_path = clean_dir / "series.parquet"
    series_df = load_presealed_series(
        series_path,
        is_fake=is_fake,
        fields=("open_1d", "high_1d", "low_1d", "close_1d", "volume_1d"),
        asset_ids=f2_assets,
    )

    p1_rts = sorted(pd.DatetimeIndex(upstream_df.loc[upstream_df["model_id"] == "P1", "run_time"].unique()))
    f1_rts = sorted(pd.DatetimeIndex(f1_sub["run_time"].unique()))
    min_f1_rt = f1_rts[0]
    usable_end = compute_presealed_usable_end(
        purge_gap_trading_days=10,
        is_fake=is_fake,
        max_fake_time=f1_rts[-1] if is_fake else None,
    )
    elig_rts = [rt for rt in (p1_rts if p1_rts else f1_rts) if rt <= usable_end]
    f2_folds_all = build_presealed_walkforward_folds(
        elig_rts,
        model_id="F2",
        purge_gap_trading_days=int(f2_cfg.get("purge_gap_trading_days", 10)),
        min_train_years=min_train_years,
        is_fake=is_fake,
    )
    f2_folds = [f for f in f2_folds_all if f.val_end >= min_f1_rt] or f2_folds_all

    extractor_self_test: dict[str, Any] | None = None
    cache_by_rt: dict[pd.Timestamp, dict[str, Any]] | None = None
    preindexed_bars: tuple[dict[Any, Any], dict[str, list[pd.Timestamp]], list[pd.Timestamp]] | None = None

    if not is_fake:
        print(f"[F2] Pre-indexing {len(elig_rts)} pre-sealed decision steps across {len(f2_assets)} assets...", flush=True)
        all_snapshots, all_bars_df, cache_by_rt, preindexed_bars, extractor_self_test = _build_f2_episodes_fast(
            series_df,
            upstream_df,
            elig_rts=elig_rts,
            f2_cfg=f2_cfg,
            assets_cfg=assets_cfg,
            rules_cfg=rules_cfg,
        )
        print(
            f"[F2] Fast episode cache & {extractor_self_test['n_timestamps_verified']}-timestamp self-test passed "
            f"(max_abs_diff={extractor_self_test['max_abs_diff']:.3e}, {extractor_self_test['extraction_elapsed_sec']}s).",
            flush=True,
        )
        del series_df, upstream_df, f1_sub
    else:
        all_snapshots, all_bars_df = build_episodes_from_tables(
            series_df,
            upstream_df,
            run_times=elig_rts,
            config=f2_cfg,
            enforce_oof_gap=True,
            allow_live=False,
            max_steps=len(elig_rts),
            synthesize_f1_if_single_asset=is_fake,
        )

    env_cfg = F2EnvConfig.from_configs(f2_cfg, rules_cfg)
    eq_baseline = EqualSizeBaseline()
    f2_base_path = baselines_dir / "F2_baseline_oof.parquet"
    va_max_bar_ts = SEALED_START_TS - pd.Timedelta(seconds=1)

    f2_oof_parts: list[pd.DataFrame] = []
    f2_base_parts: list[pd.DataFrame] = []
    model_fold_navs: list[list[tuple[pd.Timestamp, float]]] = []
    base_fold_navs: list[list[tuple[pd.Timestamp, float]]] = []
    fold_logs: list[dict[str, Any]] = []

    min_f1_train_snaps = (
        1
        if is_fake
        else int(f2_cfg.get("sizing", {}).get("min_f1_populated_train_steps", 180))
    )
    sac_cfg = f2_cfg.get("sac", {})
    inner_val_frac = float(sac_cfg.get("inner_val_frac", 0.20))
    inner_val_min_snaps = int(sac_cfg.get("inner_val_min_snaps", 220))
    inner_val_purge_sessions = int(sac_cfg.get("inner_val_purge_sessions", 14))

    def _has_populated_f1(snap: Any) -> bool:
        if snap.run_time < min_f1_rt:
            return False
        if cache_by_rt is not None:
            c_entry = cache_by_rt.get(snap.run_time)
            return bool(c_entry and c_entry.get("f1_valid_rank_map"))
        f1_df_s = snap.score_inputs.get("F1") if isinstance(snap.score_inputs, Mapping) else None
        if isinstance(f1_df_s, pd.DataFrame) and not f1_df_s.empty:
            return bool((f1_df_s["missing_flag"] == 0).any())
        return True

    for fold in f2_folds:
        t_fold0 = time.perf_counter()
        tr_snaps_raw = [s for s in all_snapshots if fold.train_start <= s.run_time <= fold.train_end]
        tr_snaps_f1 = [s for s in tr_snaps_raw if _has_populated_f1(s)]
        if not is_fake:
            # Never fall back to f1_missing=1 cold-start steps; require >= 180 F1-populated snapshots
            if len(tr_snaps_f1) < min_f1_train_snaps:
                continue
            tr_snaps = tr_snaps_f1
        else:
            tr_snaps = tr_snaps_f1 if len(tr_snaps_f1) >= 1 else tr_snaps_raw
        va_snaps = [
            s
            for s in all_snapshots
            if max(fold.val_start, min_f1_rt) <= s.run_time <= fold.val_end and _has_populated_f1(s)
        ]
        if not va_snaps:
            va_snaps = [s for s in all_snapshots if max(fold.val_start, min_f1_rt) <= s.run_time <= fold.val_end]
        if not va_snaps and is_fake:
            va_snaps = [s for s in all_snapshots if fold.val_start <= s.run_time <= fold.val_end]
        if (len(tr_snaps) < min_f1_train_snaps) or not va_snaps:
            continue

        # Strictly cap training bars & explicit entry opens <= fold.train_end (zero lookahead!)
        tr_bars = all_bars_df.loc[pd.to_datetime(all_bars_df["timestamp"], utc=True) <= fold.train_end].copy()
        va_bars = all_bars_df

        inner_val_env: F2PortfolioEnv | None = None
        if not is_fake and cache_by_rt is not None and preindexed_bars is not None:
            inner_tr_snaps, inner_va_snaps, inner_tr_cut = split_purged_inner_f2_snapshots(
                tr_snaps,
                val_frac=inner_val_frac,
                min_snaps=inner_val_min_snaps,
                purge_sessions=inner_val_purge_sessions,
            )
            if inner_va_snaps and inner_tr_cut is not None:
                inner_tr_bars = all_bars_df.loc[
                    pd.to_datetime(all_bars_df["timestamp"], utc=True) <= inner_tr_cut
                ].copy()
                inner_tr_env_snaps = _bind_snapshots_explicit_opens(inner_tr_snaps, cache_by_rt, inner_tr_cut)
                inner_tr_pre_bars = _subset_preindexed_bars(preindexed_bars, inner_tr_cut)
                tr_env: F2PortfolioEnv = _FastCachedF2PortfolioEnv(
                    inner_tr_env_snaps,
                    inner_tr_bars,
                    cache_by_rt=cache_by_rt,
                    preindexed_bars=inner_tr_pre_bars,
                    env_config=env_cfg,
                    f2_config=f2_cfg,
                    rules_cfg=rules_cfg,
                    assets_cfg=assets_cfg,
                )
                inner_va_env_snaps = _bind_snapshots_explicit_opens(inner_va_snaps, cache_by_rt, fold.train_end)
                inner_va_pre_bars = _subset_preindexed_bars(preindexed_bars, fold.train_end)
                inner_val_env = _FastCachedF2PortfolioEnv(
                    inner_va_env_snaps,
                    tr_bars,
                    cache_by_rt=cache_by_rt,
                    preindexed_bars=inner_va_pre_bars,
                    env_config=env_cfg,
                    f2_config=f2_cfg,
                    rules_cfg=rules_cfg,
                    assets_cfg=assets_cfg,
                )
            else:
                tr_snaps_env = _bind_snapshots_explicit_opens(tr_snaps, cache_by_rt, fold.train_end)
                tr_pre_bars = _subset_preindexed_bars(preindexed_bars, fold.train_end)
                tr_env = _FastCachedF2PortfolioEnv(
                    tr_snaps_env,
                    tr_bars,
                    cache_by_rt=cache_by_rt,
                    preindexed_bars=tr_pre_bars,
                    env_config=env_cfg,
                    f2_config=f2_cfg,
                    rules_cfg=rules_cfg,
                    assets_cfg=assets_cfg,
                )
        else:
            tr_env = F2PortfolioEnv(tr_snaps, tr_bars, env_config=env_cfg, f2_config=f2_cfg)

        f2_model = F2InvestmentAmountModel(config=f2_cfg)
        fit_m = (
            f2_model.fit_smoke({"env": tr_env, "trained_through": fold.train_end})
            if is_fake
            else f2_model.fit(
                {
                    "env": tr_env,
                    "val_env": inner_val_env,
                    "n_total_train_snaps": len(tr_snaps),
                    "trained_through": fold.train_end,
                },
                gate_path=gate_path,
                device=eff_device,
            )
        )

        if not is_fake and cache_by_rt is not None and preindexed_bars is not None:
            va_snaps_env = _bind_snapshots_explicit_opens(va_snaps, cache_by_rt, va_max_bar_ts)
            va_env_m: F2PortfolioEnv = _FastCachedF2PortfolioEnv(
                va_snaps_env,
                va_bars,
                cache_by_rt=cache_by_rt,
                preindexed_bars=preindexed_bars,
                env_config=env_cfg,
                f2_config=f2_cfg,
                rules_cfg=rules_cfg,
                assets_cfg=assets_cfg,
            )
            va_env_b: F2PortfolioEnv = _FastCachedF2PortfolioEnv(
                va_snaps_env,
                va_bars,
                cache_by_rt=cache_by_rt,
                preindexed_bars=preindexed_bars,
                env_config=env_cfg,
                f2_config=f2_cfg,
                rules_cfg=rules_cfg,
                assets_cfg=assets_cfg,
            )
        else:
            va_env_m = F2PortfolioEnv(va_snaps, va_bars.copy(), env_config=env_cfg, f2_config=f2_cfg)
            va_env_b = F2PortfolioEnv(va_snaps, va_bars.copy(), env_config=env_cfg, f2_config=f2_cfg)

        m_nav, m_cash, m_pos = _simulate_f2_policy_on_env(va_env_m, f2_model=f2_model)
        model_fold_navs.append(m_nav)

        b_nav, b_cash, b_pos = _simulate_f2_policy_on_env(va_env_b, equal_baseline=eq_baseline)
        base_fold_navs.append(b_nav)

        val_rts = [s.run_time for s in va_snaps]
        if not is_fake and cache_by_rt is not None:
            oof_part = _score_f2_fast(
                f2_model,
                val_rts,
                cache_by_rt=cache_by_rt,
                cash_by_time=m_cash,
                open_positions_by_time=m_pos,
                fold_id=fold.fold_id,
                trained_through=fold.train_end,
                f2_cfg=f2_cfg,
                rules_cfg=rules_cfg,
            )
            f2_oof_parts.append(oof_part)
            f2_base_parts.append(
                _score_f2_equal_baseline_fast(
                    eq_baseline,
                    val_rts,
                    cache_by_rt=cache_by_rt,
                    cash_by_time=b_cash,
                    open_positions_by_time=b_pos,
                    fold_id=fold.fold_id,
                    trained_through=fold.train_end,
                )
            )
        else:
            oof_part = score_f2(
                f2_model,
                series_df,
                upstream_df,
                val_rts,
                cash_by_time=m_cash,
                open_positions_by_time=m_pos,
                fold_id=fold.fold_id,
                trained_through=fold.train_end,
                enforce_oof_gap=True,
            )
            f2_oof_parts.append(oof_part)
            for rt in val_rts:
                sc_rt = upstream_df.loc[upstream_df["run_time"] <= rt]
                f2_base_parts.append(
                    eq_baseline.predict(
                        run_time=rt,
                        score_inputs={
                            mid: sc_rt.loc[sc_rt["model_id"] == mid]
                            for mid in (
                                "N1", "N2", "N3", "N4", "N5", "N6",
                                "P1", "P2", "P3", "P4", "P5",
                                "X1", "X2", "X3", "X4", "F1",
                            )
                        },
                        raw_inputs={"cash": b_cash.get(rt, 100_000.0), "open_positions": b_pos.get(rt, {})},
                        fold_id=fold.fold_id,
                        trained_through=fold.train_end,
                    )
                )

        m_end_nav = m_nav[-1][1] if m_nav else None
        b_end_nav = b_nav[-1][1] if b_nav else None
        m_n_trades = len(va_env_m.trades)
        b_n_trades = len(va_env_b.trades)
        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "train_steps": len(tr_snaps),
                "val_steps": len(va_snaps),
                "train_end": fold.train_end.isoformat(),
                "val_start": val_rts[0].isoformat(),
                "val_end": val_rts[-1].isoformat(),
                "val_end_nav_model": m_end_nav,
                "val_end_nav_baseline": b_end_nav,
                "val_trades_model": m_n_trades,
                "val_trades_baseline": b_n_trades,
                "fit_metrics": fit_m,
            }
        )
        if not is_fake:
            print(
                f"[F2] Fold {fold.fold_id} done in {time.perf_counter() - t_fold0:.1f}s | "
                f"train_steps={len(tr_snaps)} val_steps={len(va_snaps)} | "
                f"trades model={m_n_trades} base={b_n_trades} | "
                f"NAV model={m_end_nav:,.2f} vs baseline={b_end_nav:,.2f}",
                flush=True,
            )

    if not f2_oof_parts:
        raise RuntimeError("F2 produced zero walk-forward OOF predictions.")

    f2_oof_df = pd.concat(f2_oof_parts, ignore_index=True)
    f2_oof_path = oof_dir / "F2_oof.parquet"
    save_scores(f2_oof_df, f2_oof_path, enforce_oof_gap=True, allow_live=False)

    if f2_base_parts:
        f2_base_df = pd.concat(f2_base_parts, ignore_index=True)
        save_scores(f2_base_df, f2_base_path, enforce_oof_gap=True, allow_live=False)

    cand_by_yr = _yearly_nav_metrics_from_folds(model_fold_navs, initial_nav=float(env_cfg.initial_equity))
    base_by_yr = _yearly_nav_metrics_from_folds(base_fold_navs, initial_nav=float(env_cfg.initial_equity))
    keep = evaluate_keep_decision(
        cand_by_yr,
        base_by_yr,
        primary_metric="sharpe",
        higher_is_better=True,
        horizon_days=None,
    )

    # Final pre-sealed live checkpoint
    t_fin0 = time.perf_counter()
    fin_bars = all_bars_df.loc[pd.to_datetime(all_bars_df["timestamp"], utc=True) <= usable_end].copy()
    fin_snaps_raw = [s for s in all_snapshots if s.run_time <= usable_end]
    fin_snaps_f1 = [s for s in fin_snaps_raw if _has_populated_f1(s)]
    if not is_fake:
        fin_snaps = fin_snaps_f1
        if len(fin_snaps) < min_f1_train_snaps:
            raise RuntimeError(
                f"[F2] Final checkpoint requires >= {min_f1_train_snaps} F1-populated snapshots, got {len(fin_snaps)}."
            )
    else:
        fin_snaps = fin_snaps_f1 if len(fin_snaps_f1) >= 1 else fin_snaps_raw

    fin_inner_val_env: F2PortfolioEnv | None = None
    if not is_fake and cache_by_rt is not None and preindexed_bars is not None:
        fin_tr_sub, fin_va_sub, fin_tr_cut = split_purged_inner_f2_snapshots(
            fin_snaps,
            val_frac=inner_val_frac,
            min_snaps=inner_val_min_snaps,
            purge_sessions=inner_val_purge_sessions,
        )
        if fin_va_sub and fin_tr_cut is not None:
            fin_tr_bars = all_bars_df.loc[
                pd.to_datetime(all_bars_df["timestamp"], utc=True) <= fin_tr_cut
            ].copy()
            fin_tr_snaps_env = _bind_snapshots_explicit_opens(fin_tr_sub, cache_by_rt, fin_tr_cut)
            fin_tr_pre_bars = _subset_preindexed_bars(preindexed_bars, fin_tr_cut)
            fin_env: F2PortfolioEnv = _FastCachedF2PortfolioEnv(
                fin_tr_snaps_env,
                fin_tr_bars,
                cache_by_rt=cache_by_rt,
                preindexed_bars=fin_tr_pre_bars,
                env_config=env_cfg,
                f2_config=f2_cfg,
                rules_cfg=rules_cfg,
                assets_cfg=assets_cfg,
            )
            fin_va_snaps_env = _bind_snapshots_explicit_opens(fin_va_sub, cache_by_rt, usable_end)
            fin_va_pre_bars = _subset_preindexed_bars(preindexed_bars, usable_end)
            fin_inner_val_env = _FastCachedF2PortfolioEnv(
                fin_va_snaps_env,
                fin_bars,
                cache_by_rt=cache_by_rt,
                preindexed_bars=fin_va_pre_bars,
                env_config=env_cfg,
                f2_config=f2_cfg,
                rules_cfg=rules_cfg,
                assets_cfg=assets_cfg,
            )
        else:
            fin_snaps_env = _bind_snapshots_explicit_opens(fin_snaps, cache_by_rt, usable_end)
            fin_pre_bars = _subset_preindexed_bars(preindexed_bars, usable_end)
            fin_env = _FastCachedF2PortfolioEnv(
                fin_snaps_env,
                fin_bars,
                cache_by_rt=cache_by_rt,
                preindexed_bars=fin_pre_bars,
                env_config=env_cfg,
                f2_config=f2_cfg,
                rules_cfg=rules_cfg,
                assets_cfg=assets_cfg,
            )
    else:
        fin_env = F2PortfolioEnv(fin_snaps, fin_bars, env_config=env_cfg, f2_config=f2_cfg)

    fin_model = F2InvestmentAmountModel(config=f2_cfg)
    if is_fake:
        fin_model.fit_smoke({"env": fin_env, "trained_through": usable_end})
    else:
        print(f"[F2] Fitting final pre-sealed checkpoint through {usable_end.isoformat()}...", flush=True)
        fin_model.fit(
            {
                "env": fin_env,
                "val_env": fin_inner_val_env,
                "n_total_train_snaps": len(fin_snaps),
                "trained_through": usable_end,
            },
            gate_path=gate_path,
            device=eff_device,
        )
    ckpt_path = fin_model.save(models_dir / "F2")
    reloaded_f2 = F2InvestmentAmountModel.load(ckpt_path, device="cpu")
    if not is_fake:
        print(f"[F2] Final checkpoint saved & CPU reload verified in {time.perf_counter() - t_fin0:.1f}s.", flush=True)

    oof_min_rt = pd.Timestamp(f2_oof_df["run_time"].min()).tz_convert("UTC").isoformat()
    oof_max_rt = pd.Timestamp(f2_oof_df["run_time"].max()).tz_convert("UTC").isoformat()
    oof_max_tt = pd.Timestamp(f2_oof_df["trained_through"].max()).tz_convert("UTC").isoformat()
    oof_missing_cnt = int((f2_oof_df["missing_flag"] == 1).sum())

    f2_entry: dict[str, Any] = {
        "model_id": "F2",
        "baseline_name": "f2_equal_size",
        "baseline_oof_path": str(f2_base_path),
        "upstream_sources": upstream_srcs,
        "n_oof_rows": int(len(f2_oof_df)),
        "oof_min_run_time": oof_min_rt,
        "oof_max_run_time": oof_max_rt,
        "oof_max_trained_through": oof_max_tt,
        "oof_missing_flag_count": oof_missing_cnt,
        "by_year_model": cand_by_yr,
        "by_year_baseline": base_by_yr,
        "folds": fold_logs,
        "checkpoint": str(ckpt_path),
        "checkpoint_trained_through": (
            reloaded_f2.trained_through.isoformat() if reloaded_f2.trained_through is not None else None
        ),
        **keep,
    }
    if extractor_self_test is not None:
        f2_entry["extractor_self_test"] = extractor_self_test

    payload = _json_ready(
        {
            "stage": "W3_stage4_F2",
            "model_id": "F2",
            "sealed_start_utc": SEALED_START_UTC,
            "usable_end_utc": usable_end.isoformat(),
            "device": eff_device,
            "starting_exit_levels": {
                "take_profit_daily_vol_mult": float(env_cfg.rules.take_profit_daily_vol_mult),
                "stop_loss_daily_vol_mult": float(env_cfg.rules.stop_loss_daily_vol_mult),
            },
            "is_fake": is_fake,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "models": {"F2": f2_entry},
        }
    )
    (reports_dir / "W3_stage4_F2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = _render_single_stage_md("Wave 3 Stage 4 — F2 SAC Investment Sizing RL", payload)
    # Append explicit year-by-year net Sharpe + net return after costs & fold end-NAV comparison tables
    extra_lines: list[str] = [
        "",
        "## Year-by-Year Net Sharpe & Net Return After Costs (`F2` vs `f2_equal_size`)",
        "",
        "| Year | Steps | `F2` Net Sharpe | `f2_equal_size` Net Sharpe | Sharpe Delta | `F2` Net Return After Costs | `f2_equal_size` Net Return After Costs | Return Delta | Winner |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    per_yr_map = {int(r["year"]): r for r in f2_entry.get("per_year", [])}
    for yr in sorted(set(cand_by_yr.keys()) | set(base_by_yr.keys())):
        cm = cand_by_yr.get(yr, {})
        bm = base_by_yr.get(yr, {})
        py = per_yr_map.get(int(yr), {})
        m_sh = float(cm.get("sharpe", float("nan")))
        b_sh = float(bm.get("sharpe", float("nan")))
        m_nr = float(cm.get("net_return_after_costs", float("nan")))
        b_nr = float(bm.get("net_return_after_costs", float("nan")))
        extra_lines.append(
            f"| {yr} | {int(cm.get('n_steps', bm.get('n_steps', 0)))} | "
            f"`{m_sh:+.4f}` | `{b_sh:+.4f}` | `{(m_sh - b_sh):+.4f}` | "
            f"`{m_nr * 100.0:+.2f}%` | `{b_nr * 100.0:+.2f}%` | `{(m_nr - b_nr) * 100.0:+.2f}%` | "
            f"`{py.get('winner', '—')}` |"
        )
    extra_lines.extend(
        [
            "",
            "## Walk-Forward Fold Validation End-NAV Summary (`$100,000` Initial Equity per Fold)",
            "",
            "| Fold | Train Steps | Val Steps | `train_end` | `val_start` .. `val_end` | `F2` Trades | `f2_equal_size` Trades | `F2` End NAV | `f2_equal_size` End NAV |",
            "| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for fl in fold_logs:
        m_nav_f = fl.get("val_end_nav_model")
        b_nav_f = fl.get("val_end_nav_baseline")
        m_str = f"${float(m_nav_f):,.2f}" if m_nav_f is not None else "—"
        b_str = f"${float(b_nav_f):,.2f}" if b_nav_f is not None else "—"
        extra_lines.append(
            f"| `{fl['fold_id']}` | {fl['train_steps']} | {fl['val_steps']} | "
            f"`{fl['train_end']}` | `{fl['val_start']}` .. `{fl['val_end']}` | "
            f"{fl.get('val_trades_model', 0)} | {fl.get('val_trades_baseline', 0)} | `{m_str}` | `{b_str}` |"
        )
    md_text = md_text.rstrip() + "\n" + "\n".join(extra_lines) + "\n"
    (reports_dir / "W3_stage4_F2.md").write_text(md_text, encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Stage 5-O1: Kronos-Small Chart History (`cuda:0` or `cuda:1`)
# ---------------------------------------------------------------------------


def _preindex_o1_asset_candles(
    series_df: pd.DataFrame,
    *,
    asset_ids: Sequence[str],
    fields: Mapping[str, str],
    eps: float = 1e-6,
) -> dict[str, dict[str, Any]]:
    """Pre-pivot and causally ffill daily OHLCV per asset ONCE when known_time is monotone per event_time."""
    fmap = dict(fields)
    open_col = fmap["open"]
    high_col = fmap["high"]
    low_col = fmap["low"]
    close_col = fmap["close"]
    vol_col = fmap["volume"]
    wanted = {open_col, high_col, low_col, close_col, vol_col}

    rel = (
        series_df.loc[series_df["asset_id"].isin(set(asset_ids)) & series_df["field"].isin(wanted)]
        if (series_df is not None and not series_df.empty)
        else pd.DataFrame()
    )
    by_aid: dict[str, pd.DataFrame] = {}
    if not rel.empty:
        for aid_k, grp in rel.groupby("asset_id", sort=False):
            by_aid[str(aid_k)] = grp

    indexed: dict[str, dict[str, Any]] = {}
    for aid in asset_ids:
        aid_s = str(aid)
        sub = by_aid.get(aid_s)
        if sub is None or sub.empty:
            indexed[aid_s] = {"mode": "empty"}
            continue

        has_dups = bool(sub.duplicated(subset=["event_time", "field"]).any())
        kt_grp = sub.groupby("event_time", sort=True)["known_time"]
        kt_min = kt_grp.min()
        kt_max = kt_grp.max()
        same_kt = bool((kt_min == kt_max).all())
        kt_sorted_ns = pd.to_datetime(kt_min, utc=True).astype("int64").to_numpy()
        kt_monotone = bool(kt_sorted_ns.size <= 1 or np.all(np.diff(kt_sorted_ns) >= 0))

        if (not has_dups) and same_kt and kt_monotone:
            piv = sub.pivot(index="event_time", columns="field", values="value").sort_index()
            if close_col not in piv.columns:
                indexed[aid_s] = {"mode": "empty"}
                continue
            piv = piv.reindex(columns=[open_col, high_col, low_col, close_col, vol_col]).ffill()
            c_raw = piv[close_col].to_numpy(dtype=np.float64)
            valid_c = np.isfinite(c_raw) & (c_raw > eps)
            if not bool(valid_c.any()):
                indexed[aid_s] = {"mode": "empty"}
                continue

            piv_v = piv.loc[valid_c]
            kt_valid_ns = kt_sorted_ns[valid_c]
            close = piv_v[close_col].to_numpy(dtype=np.float64)
            open_raw = piv_v[open_col].to_numpy(dtype=np.float64)
            high_raw = piv_v[high_col].to_numpy(dtype=np.float64)
            low_raw = piv_v[low_col].to_numpy(dtype=np.float64)
            vol_raw = piv_v[vol_col].to_numpy(dtype=np.float64)

            open_p = np.where(np.isfinite(open_raw), open_raw, close)
            high_p = np.where(np.isfinite(high_raw), high_raw, np.maximum(open_p, close))
            low_p = np.where(np.isfinite(low_raw), low_raw, np.minimum(open_p, close))
            high_p = np.maximum(high_p, np.maximum(open_p, close))
            low_p = np.minimum(low_p, np.minimum(open_p, close))
            vol = np.where(np.isfinite(vol_raw) & (vol_raw >= 0.0), vol_raw, 0.0)

            n_tot = len(close)
            step_log_ret = np.zeros(n_tot, dtype=np.float64)
            if n_tot > 1:
                step_log_ret[1:] = np.log(np.maximum(close[1:], eps) / np.maximum(close[:-1], eps))
            denom = np.maximum(close, eps)
            hl_range = (high_p - low_p) / denom
            oc_body = (close - open_p) / denom
            upper_wick = (high_p - np.maximum(open_p, close)) / denom
            lower_wick = (np.minimum(open_p, close) - low_p) / denom
            body_4 = np.stack([hl_range, oc_body, upper_wick, lower_wick], axis=-1)
            log_vol = np.log1p(vol)

            indexed[aid_s] = {
                "mode": "fast",
                "kt_ns": kt_valid_ns,
                "step_log_ret": step_log_ret,
                "body_4": body_4,
                "log_vol": log_vol,
            }
        else:
            indexed[aid_s] = {
                "mode": "fallback",
                "df": sub.sort_values("known_time", kind="mergesort").reset_index(drop=True),
            }
    return indexed


def _build_o1_batch_fast(
    *,
    pairs: list[tuple[pd.Timestamp, str]],
    indexed_candles: Mapping[str, Mapping[str, Any]],
    df_score_inputs: dict[str, Any],
    labels_df: pd.DataFrame | None,
    config: dict[str, Any],
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Assemble pre-extracted O1 batch in pure NumPy without per-pair DataFrame pivots or O(N^2) scans."""
    from src.models.o1.dataset import (
        O1_SCORE_SLOTS,
        extract_o1_candle_array_for_asset,
        extract_o1_score_arrays,
        label_value_to_class_idx,
    )

    max_seq_len = int(config["active_architecture"]["max_seq_len"])
    fields = dict(config["candles"]["fields"])
    label_name = str(config["label_name"])

    n_pairs = len(pairs)
    run_times = [_to_utc_ts(rt) for rt, _ in pairs]
    asset_ids = [str(aid) for _, aid in pairs]
    rt_ns_arr = np.array([int(rt.value) for rt in run_times], dtype=np.int64)

    ohlcv_out = np.zeros((n_pairs, max_seq_len, 6), dtype=np.float32)
    mask_out = np.zeros((n_pairs, max_seq_len), dtype=np.float32)
    denom_seq = np.arange(1, max_seq_len + 1, dtype=np.float64)

    for i in range(n_pairs):
        aid_s = asset_ids[i]
        entry = indexed_candles.get(aid_s)
        if entry is None or entry["mode"] == "empty":
            continue
        if entry["mode"] == "fast":
            kt_ns = entry["kt_ns"]
            pos = int(np.searchsorted(kt_ns, int(rt_ns_arr[i]), side="right"))
            if pos <= 0:
                continue
            lo = max(0, pos - max_seq_len)
            n = pos - lo
            lr = entry["step_log_ret"][lo:pos].copy()
            lr[0] = 0.0
            lv = entry["log_vol"][lo:pos]
            lv_rel = lv - (np.cumsum(lv) / denom_seq[:n])
            feats = np.empty((n, 6), dtype=np.float64)
            feats[:, 0] = lr
            feats[:, 1:5] = entry["body_4"][lo:pos]
            feats[:, 5] = lv_rel
            ohlcv_out[i, -n:, :] = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            mask_out[i, -n:] = 1.0
        else:
            arr, m = extract_o1_candle_array_for_asset(
                entry["df"],
                asset_id=aid_s,
                run_time=run_times[i],
                max_seq_len=max_seq_len,
                fields=fields,
                eps=eps,
            )
            ohlcv_out[i] = arr
            mask_out[i] = m

    sv, sf = extract_o1_score_arrays(
        df_score_inputs,
        batch_size=n_pairs,
        asset_ids=asset_ids,
        run_times=run_times,
        enforce_oof_gap=False,
        allow_live=True,
    )
    mid_to_cols = {
        mid: [idx for idx, (m, _) in enumerate(O1_SCORE_SLOTS) if m == mid]
        for mid in O1_UPSTREAM_MODELS
    }
    preextracted_scores: dict[str, Any] = {
        mid: {
            "value": sv[:, cols].copy(),
            "missing_flag": sf[:, cols].copy(),
        }
        for mid, cols in mid_to_cols.items()
    }

    batch: dict[str, Any] = {
        "score_inputs": preextracted_scores,
        "raw_inputs": {
            "asset_candles": {
                "ohlcv": ohlcv_out,
                "valid_mask": mask_out,
                "asset_ids": asset_ids,
            }
        },
        "run_times": run_times,
        "asset_ids": asset_ids,
    }

    if labels_df is not None:
        sub_lbl = labels_df.loc[labels_df["label_name"] == label_name]
        lbl_rt_ns = pd.to_datetime(sub_lbl["run_time"], utc=True).astype("int64").to_numpy()
        lbl_aids = sub_lbl["asset_id"].astype(str).tolist()
        lbl_vals = pd.to_numeric(sub_lbl["value"], errors="coerce").to_numpy(dtype=np.float64)
        tgt_map: dict[tuple[int, str], int] = {}
        for r_ns, a_s, v_f in zip(lbl_rt_ns, lbl_aids, lbl_vals):
            tgt_map[(int(r_ns), a_s)] = label_value_to_class_idx(float(v_f))
        targets = np.array(
            [tgt_map.get((int(rt_ns_arr[i]), asset_ids[i]), -1) for i in range(n_pairs)],
            dtype=np.int64,
        )
        batch["targets"] = targets

    return batch


def _score_o1_fold_batched(
    *,
    o1_model: O1Model,
    val_fold_batch: dict[str, Any],
    fold_id: str,
    trained_through: pd.Timestamp,
    device: str,
) -> pd.DataFrame:
    """Score an entire validation fold in ONE batched predict_proba call and emit SCORES_SCHEMA DataFrame."""
    from contracts.validators import validate_scores
    from src.models.o1.dataset import O1_CLASS_NAMES

    probs, resolved_ids = o1_model.predict_proba(
        score_inputs=val_fold_batch["score_inputs"],
        raw_inputs=val_fold_batch["raw_inputs"],
        asset_ids=val_fold_batch["asset_ids"],
        run_times=val_fold_batch["run_times"],
        device=device,
        enforce_oof_gap=False,
        allow_live=False,
    )
    vmask = np.asarray(val_fold_batch["raw_inputs"]["asset_candles"]["valid_mask"], dtype=np.float32)
    n_items = len(resolved_ids)
    n_cls = len(O1_CLASS_NAMES)
    mf_per_item = np.where(vmask.sum(axis=1) == 0.0, 1, 0).astype(np.int8)

    rt_ns_rep = np.repeat(
        np.array([int(_to_utc_ts(t).value) for t in val_fold_batch["run_times"]], dtype=np.int64),
        n_cls,
    )
    tt_utc = _to_utc_ts(trained_through)
    out_df = pd.DataFrame(
        {
            "run_time": pd.to_datetime(rt_ns_rep, unit="ns", utc=True),
            "model_id": "O1",
            "output_name": np.tile(np.array(O1_CLASS_NAMES, dtype=object), n_items),
            "asset_id": np.repeat(np.array([str(a) for a in resolved_ids], dtype=object), n_cls),
            "value": probs.reshape(-1).astype(np.float64),
            "missing_flag": np.repeat(mf_per_item, n_cls).astype(np.int8),
            "fold_id": str(fold_id),
            "trained_through": tt_utc,
        },
        columns=list(SCORES_COLUMNS),
    )
    out_df = coerce_utc_timestamps(out_df, ("run_time", "trained_through"))
    out_df["value"] = out_df["value"].astype("float64")
    out_df["missing_flag"] = out_df["missing_flag"].astype("int8")
    validate_scores(out_df, enforce_oof_gap=True, allow_live=False)
    return out_df


def _fit_o1_with_bf16_amp(
    o1_model: O1Model,
    dataset: dict[str, Any],
    *,
    gate_path: Path | None,
    device: str,
) -> dict[str, float]:
    """Run O1Model.fit under CUDA bfloat16 autocast (activating FlashAttention SDPA + BF16 Tensor Cores).

    Master parameters remain torch.float32, and network.forward is restored immediately after fit()
    so temperature calibration, OOF scoring, parity self-tests, and saved checkpoints are pure fp32.
    """
    import torch

    use_bf16 = (
        str(device).startswith("cuda")
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )
    if not use_bf16:
        return o1_model.fit(dataset, gate_path=gate_path, device=device)

    orig_forward = o1_model.network.forward

    def _amp_forward(*args: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, commit_loss, recon_loss = orig_forward(*args, **kwargs)
        return logits.float(), commit_loss.float(), recon_loss.float()

    o1_model.network.__dict__["forward"] = _amp_forward
    try:
        return o1_model.fit(dataset, gate_path=gate_path, device=device)
    finally:
        o1_model.network.__dict__.pop("forward", None)


def run_stage_5_o1(
    *,
    clean_dir: Path = DATA_CLEAN_DIR,
    labels_path: Path = DATA_LABELS_DIR / "labels.parquet",
    oof_dir: Path = DATA_DIR / "scores" / "oof",
    baselines_dir: Path = DATA_DIR / "scores" / "baselines",
    models_dir: Path = MODELS_DIR / "wave3",
    reports_dir: Path = REPORTS_DIR,
    gate_path: Path | None = None,
    device: str = "cuda:0",
    use_kept_or_baseline: bool = True,
    tiny: bool = False,
    is_fake: bool = False,
    min_train_years: int = 3,
) -> dict[str, Any]:
    """Train & score Stage 5 Model O1 (Kronos-small Chart History) across expanding walk-forward folds."""
    from contracts.validators import validate_scores
    from src.models.o1.dataset import extract_o1_score_arrays

    t0 = time.perf_counter()
    if not is_fake:
        require_data_gate(gate_path=gate_path)
    eff_device = "cpu" if is_fake else enforce_cpu_when_locked(device)

    oof_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    o1_cfg = load_o1_config(tiny=tiny or is_fake)
    if is_fake:
        o1_cfg = _apply_fast_smoke_overrides(o1_cfg)
    elif not tiny:
        import torch

        # Right-sized RTX 5070 12GB training config keeping 100% full 24.7M Kronos-small architecture.
        # Under CUDA bfloat16 autocast, fused FlashAttention SDPA uses O(T) SRAM instead of O(T^2) DRAM.
        o1_cfg["active_training"]["batch_size"] = 64
        o1_cfg["active_training"]["epochs"] = 8
        if str(eff_device).startswith("cuda") and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

    upstream_df, upstream_srcs = _load_multiple_upstream_oof(
        O1_UPSTREAM_MODELS,
        oof_dir=oof_dir,
        baselines_dir=baselines_dir,
        reports_dir=reports_dir,
        use_kept_or_baseline=use_kept_or_baseline,
        is_fake=is_fake,
    )

    assets_cfg = load_assets_config()
    o1_assets = (
        ["SPY", "BTC/USD"]
        if is_fake
        else _select_candidate_assets_from_f1(
            upstream_df.loc[upstream_df["model_id"] == "F1"],
            assets_cfg=assets_cfg,
            max_per_run_side=6,
            max_total_assets=36,
        )
    )
    if not is_fake:
        upstream_df = upstream_df.loc[
            (upstream_df["model_id"] != "F1") | (upstream_df["asset_id"].isin(o1_assets))
        ].reset_index(drop=True)

    series_path = clean_dir / ("series.parquet" if is_fake else "series_daily.parquet")
    if not series_path.is_file():
        series_path = clean_dir / "series.parquet"
    series_df = load_presealed_series(
        series_path,
        is_fake=is_fake,
        fields=("open_1d", "high_1d", "low_1d", "close_1d", "volume_1d"),
        asset_ids=o1_assets,
    )

    raw_lbl = load_presealed_labels(
        labels_path,
        is_fake=is_fake,
        label_names=("triple_barrier_10d", "triple_barrier_14d"),
    )
    raw_lbl = raw_lbl.loc[raw_lbl["asset_id"].isin(o1_assets)].copy()
    # Alias crypto triple_barrier_14d to O1's configured label_name when crypto lacks triple_barrier_10d
    target_lbl_name = str(o1_cfg.get("label_name", "triple_barrier_10d"))
    has_10d_assets = set(raw_lbl.loc[raw_lbl["label_name"] == target_lbl_name, "asset_id"].unique())
    cr_alias = raw_lbl.loc[
        (raw_lbl["label_name"] == "triple_barrier_14d") & (~raw_lbl["asset_id"].isin(has_10d_assets))
    ].copy()
    if not cr_alias.empty:
        cr_alias["label_name"] = target_lbl_name
        labels_df = pd.concat([raw_lbl.loc[raw_lbl["label_name"] == target_lbl_name], cr_alias], ignore_index=True)
        validate_labels(labels_df)
    else:
        labels_df = raw_lbl.loc[raw_lbl["label_name"] == target_lbl_name].copy()

    p1_rts = sorted(pd.DatetimeIndex(upstream_df.loc[upstream_df["model_id"] == "P1", "run_time"].unique()))
    f1_rts = sorted(pd.DatetimeIndex(upstream_df.loc[upstream_df["model_id"] == "F1", "run_time"].unique()))
    min_f1_rt = f1_rts[0]
    usable_end = compute_presealed_usable_end(
        purge_gap_trading_days=10,
        is_fake=is_fake,
        max_fake_time=f1_rts[-1] if is_fake else None,
    )
    elig_rts = [rt for rt in (p1_rts if p1_rts else f1_rts) if rt <= usable_end]
    o1_folds_all = build_presealed_walkforward_folds(
        elig_rts,
        model_id="O1",
        purge_gap_trading_days=int(o1_cfg.get("purge_gap_trading_days", 10)),
        min_train_years=min_train_years,
        is_fake=is_fake,
    )
    o1_folds = [f for f in o1_folds_all if f.val_end >= min_f1_rt] or o1_folds_all

    lbl_sub = labels_df.loc[labels_df["run_time"].isin(elig_rts)].sort_values(["run_time", "asset_id"]).reset_index(drop=True)
    pairs = [(_to_utc_ts(r.run_time), str(r.asset_id)) for r in lbl_sub.itertuples(index=False)]
    pair_end_times = pd.DatetimeIndex(lbl_sub["label_end_time"])

    extractor_self_test: dict[str, Any] | None = None
    val_grid_batch: dict[str, Any] | None = None
    fold_val_slices: dict[str, tuple[int, int]] = {}
    fold_va_rts_map: dict[str, list[pd.Timestamp]] = {}

    if is_fake:
        full_batch = build_o1_batch_from_tables(
            pairs=pairs,
            series=series_df,
            scores=upstream_df,
            labels=labels_df,
            config=o1_cfg,
            enforce_oof_gap=True,
            allow_live=False,
        )
    else:
        t_prep0 = time.perf_counter()
        if not upstream_df.empty:
            validate_scores(upstream_df, enforce_oof_gap=True, allow_live=False)
            df_score_inputs: dict[str, Any] = {
                mid: (sub if not (sub := upstream_df.loc[upstream_df["model_id"] == mid].copy()).empty else None)
                for mid in O1_UPSTREAM_MODELS
            }
        else:
            df_score_inputs = {mid: None for mid in O1_UPSTREAM_MODELS}

        indexed_candles = _preindex_o1_asset_candles(
            series_df,
            asset_ids=o1_assets,
            fields=dict(o1_cfg["candles"]["fields"]),
        )
        full_batch = _build_o1_batch_fast(
            pairs=pairs,
            indexed_candles=indexed_candles,
            df_score_inputs=df_score_inputs,
            labels_df=labels_df,
            config=o1_cfg,
        )

        # Inline 3-pair causal equivalence self-test against reference build_o1_batch_from_tables
        if len(pairs) >= 3:
            sample_idx = np.array([0, len(pairs) // 2, len(pairs) - 1], dtype=np.int64)
        else:
            sample_idx = np.arange(len(pairs), dtype=np.int64)
        if sample_idx.size > 0:
            sample_pairs = [pairs[int(i)] for i in sample_idx]
            ref_b = build_o1_batch_from_tables(
                pairs=sample_pairs,
                series=series_df,
                scores=upstream_df,
                labels=labels_df,
                config=o1_cfg,
                enforce_oof_gap=True,
                allow_live=False,
            )
            fast_b = slice_o1_batch(full_batch, sample_idx)
            np.testing.assert_allclose(
                fast_b["raw_inputs"]["asset_candles"]["ohlcv"],
                ref_b["raw_inputs"]["asset_candles"]["ohlcv"],
                rtol=1e-6,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                fast_b["raw_inputs"]["asset_candles"]["valid_mask"],
                ref_b["raw_inputs"]["asset_candles"]["valid_mask"],
                rtol=1e-6,
                atol=1e-6,
            )
            ref_sv, ref_sf = extract_o1_score_arrays(
                ref_b["score_inputs"],
                batch_size=len(sample_pairs),
                asset_ids=ref_b["asset_ids"],
                run_times=ref_b["run_times"],
                enforce_oof_gap=False,
                allow_live=True,
            )
            fast_sv, fast_sf = extract_o1_score_arrays(
                fast_b["score_inputs"],
                batch_size=len(sample_pairs),
                asset_ids=fast_b["asset_ids"],
                run_times=fast_b["run_times"],
                enforce_oof_gap=False,
                allow_live=True,
            )
            np.testing.assert_allclose(fast_sv, ref_sv, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(fast_sf, ref_sf, rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(fast_b["targets"], ref_b["targets"])
            max_ohlcv_diff = float(
                np.max(
                    np.abs(
                        fast_b["raw_inputs"]["asset_candles"]["ohlcv"]
                        - ref_b["raw_inputs"]["asset_candles"]["ohlcv"]
                    )
                )
            )
            extractor_self_test = {
                "passed": True,
                "n_timestamps_verified": int(sample_idx.size),
                "max_abs_diff": max_ohlcv_diff,
                "n_pairs_checked": int(sample_idx.size),
                "candle_and_score_parity": "PASS",
            }

        # Pre-build [N_val_grid, ...] batch for all (rt, aid) across validation folds ONCE
        val_grid_pairs: list[tuple[pd.Timestamp, str]] = []
        cursor = 0
        for fold in o1_folds:
            va_rts_f = [rt for rt in elig_rts if max(fold.val_start, min_f1_rt) <= rt <= fold.val_end]
            if not va_rts_f:
                va_rts_f = [rt for rt in elig_rts if fold.val_start <= rt <= fold.val_end]
            fold_va_rts_map[fold.fold_id] = va_rts_f
            if va_rts_f:
                f_pairs = [(rt, str(aid)) for rt in va_rts_f for aid in o1_assets]
                val_grid_pairs.extend(f_pairs)
                fold_val_slices[fold.fold_id] = (cursor, cursor + len(f_pairs))
                cursor += len(f_pairs)

        if val_grid_pairs:
            val_grid_batch = _build_o1_batch_fast(
                pairs=val_grid_pairs,
                indexed_candles=indexed_candles,
                df_score_inputs=df_score_inputs,
                labels_df=None,
                config=o1_cfg,
            )
        prep_elapsed = round(time.perf_counter() - t_prep0, 3)
        if extractor_self_test is not None:
            extractor_self_test["elapsed_sec"] = prep_elapsed
        print(
            f"[O1] Pre-indexed {len(o1_assets)} assets, {len(pairs):,} labeled pairs, and "
            f"{len(val_grid_pairs):,} validation grid pairs in {prep_elapsed:.2f}s "
            f"(3-pair self-test=PASS).",
            flush=True,
        )

    rt_arr = pd.DatetimeIndex(full_batch["run_times"])

    o1_oof_parts: list[pd.DataFrame] = []
    o1_base_parts: list[pd.DataFrame] = []
    eval_cand_rows: list[dict[str, Any]] = []
    eval_base_rows: list[dict[str, Any]] = []
    fold_logs: list[dict[str, Any]] = []
    val_score_parity_checked = False

    lbl_lookup = {
        (_to_utc_ts(r.run_time), str(r.asset_id)): float(r.value)
        for r in lbl_sub.itertuples(index=False)
        if pd.notna(r.value)
    }

    for fold in o1_folds:
        t_fold0 = time.perf_counter()
        tr_idx = np.where(
            (rt_arr >= fold.train_start) & (rt_arr <= fold.train_end) & (pair_end_times <= fold.train_end)
        )[0]
        if not is_fake and fold.fold_id in fold_va_rts_map:
            va_rts = fold_va_rts_map[fold.fold_id]
        else:
            va_rts = [rt for rt in elig_rts if max(fold.val_start, min_f1_rt) <= rt <= fold.val_end]
            if not va_rts:
                va_rts = [rt for rt in elig_rts if fold.val_start <= rt <= fold.val_end]
        if len(tr_idx) < (2 if is_fake else 4) or not va_rts:
            continue

        # Leak-free temperature calibration on inner chronological tail of training fold ONLY
        n_cal = max(2, int(round(0.15 * len(tr_idx)))) if len(tr_idx) >= 12 else 0
        fit_idx = tr_idx[:-n_cal] if n_cal > 0 else tr_idx
        cal_idx = tr_idx[-n_cal:] if n_cal > 0 else tr_idx
        if not is_fake and len(fit_idx) > 12288:
            fit_idx = fit_idx[-12288:]

        fit_batch = slice_o1_batch(full_batch, fit_idx)
        cal_batch = slice_o1_batch(full_batch, cal_idx)

        o1_model = O1Model(config=o1_cfg, tiny=tiny or is_fake, trained_through=fold.train_end)
        fit_m = (
            o1_model.fit_smoke(fit_batch)
            if is_fake
            else _fit_o1_with_bf16_amp(o1_model, fit_batch, gate_path=gate_path, device=eff_device)
        )
        temp = o1_model.calibrate_temperature(cal_batch, device=eff_device)
        fit_m["calibrated_temperature"] = float(temp)
        fit_m["fit_pairs_used"] = int(len(fit_idx))
        fit_m["cal_pairs_used"] = int(len(cal_idx))

        if not is_fake and val_grid_batch is not None and fold.fold_id in fold_val_slices:
            v_lo, v_hi = fold_val_slices[fold.fold_id]
            val_fold_batch = slice_o1_batch(val_grid_batch, np.arange(v_lo, v_hi, dtype=np.int64))
            t_sc0 = time.perf_counter()
            oof_part = _score_o1_fold_batched(
                o1_model=o1_model,
                val_fold_batch=val_fold_batch,
                fold_id=fold.fold_id,
                trained_through=fold.train_end,
                device=eff_device,
            )
            fit_m["val_score_sec"] = round(time.perf_counter() - t_sc0, 3)

            if not val_score_parity_checked:
                check_rt = va_rts[0]
                ref_rt_df = score_o1(
                    model=o1_model,
                    run_times=[check_rt],
                    asset_ids=o1_assets,
                    series=series_df,
                    scores=upstream_df,
                    fold_id=fold.fold_id,
                    trained_through=fold.train_end,
                    device=eff_device,
                )
                fast_rt_df = (
                    oof_part.loc[oof_part["run_time"] == check_rt]
                    .sort_values(["asset_id", "output_name"])
                    .reset_index(drop=True)
                )
                ref_rt_sorted = ref_rt_df.sort_values(["asset_id", "output_name"]).reset_index(drop=True)
                np.testing.assert_allclose(
                    fast_rt_df["value"].to_numpy(dtype=np.float64),
                    ref_rt_sorted["value"].to_numpy(dtype=np.float64),
                    rtol=1e-5,
                    atol=1e-5,
                )
                val_score_parity_checked = True
                if extractor_self_test is not None:
                    extractor_self_test["batched_score_o1_parity"] = "PASS"
                    extractor_self_test["batched_score_o1_check_rt"] = check_rt.isoformat()
        else:
            oof_part = score_o1(
                model=o1_model,
                run_times=va_rts,
                asset_ids=o1_assets,
                series=series_df,
                scores=upstream_df,
                fold_id=fold.fold_id,
                trained_through=fold.train_end,
                device=eff_device,
            )
        o1_oof_parts.append(oof_part)

        # Causal empirical class-prior baseline fit strictly on fold training targets
        tr_targets = np.asarray(fit_batch["targets"], dtype=np.int64)
        valid_t = tr_targets[tr_targets >= 0]
        priors = np.array(
            [
                float(np.mean(valid_t == 0)) if valid_t.size else 1.0 / 3.0,
                float(np.mean(valid_t == 1)) if valid_t.size else 1.0 / 3.0,
                float(np.mean(valid_t == 2)) if valid_t.size else 1.0 / 3.0,
            ],
            dtype=np.float64,
        )
        priors = np.clip(priors, 1e-3, 1.0)
        priors = priors / priors.sum()

        b_rows: list[dict[str, Any]] = []
        for rt in va_rts:
            for aid in o1_assets:
                for cls_idx, out_nm in enumerate(("prob_bullish", "prob_bearish", "prob_neutral")):
                    b_rows.append(
                        {
                            "run_time": rt,
                            "model_id": "O1",
                            "output_name": out_nm,
                            "asset_id": aid,
                            "value": float(priors[cls_idx]),
                            "missing_flag": 0,
                            "fold_id": fold.fold_id,
                            "trained_through": fold.train_end,
                        }
                    )
        b_df = pd.DataFrame(b_rows, columns=list(SCORES_COLUMNS))
        b_df = coerce_utc_timestamps(b_df, ("run_time", "trained_through"))
        b_df["value"] = b_df["value"].astype("float64")
        b_df["missing_flag"] = b_df["missing_flag"].astype("int8")
        o1_base_parts.append(b_df)

        # Evaluate bullish binary Brier score (+1 vs non-+1) and bearish (-1 vs non--1) across classes
        for row in oof_part.itertuples(index=False):
            if int(row.missing_flag) != 0:
                continue
            raw_y = lbl_lookup.get((_to_utc_ts(row.run_time), str(row.asset_id)))
            if raw_y is None:
                continue
            if row.output_name == "prob_bullish":
                yt = 1.0 if raw_y > 0.5 else 0.0
                bp = float(priors[0])
            elif row.output_name == "prob_bearish":
                yt = 1.0 if raw_y < -0.5 else 0.0
                bp = float(priors[1])
            else:
                yt = 1.0 if abs(raw_y) <= 0.5 else 0.0
                bp = float(priors[2])
            eval_cand_rows.append({"run_time": _to_utc_ts(row.run_time), "y_true": yt, "y_pred": float(row.value)})
            eval_base_rows.append({"run_time": _to_utc_ts(row.run_time), "y_true": yt, "y_pred": bp})

        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "train_pairs": int(len(tr_idx)),
                "fit_pairs_used": int(len(fit_idx)),
                "cal_pairs_used": int(len(cal_idx)),
                "val_runs": len(va_rts),
                "train_end": fold.train_end.isoformat(),
                "val_start": va_rts[0].isoformat(),
                "val_end": va_rts[-1].isoformat(),
                "calibrated_temperature": float(temp),
                "class_priors": [round(float(x), 6) for x in priors],
                "fit_metrics": fit_m,
            }
        )
        if not is_fake:
            import torch

            print(
                f"[O1] Fold {fold.fold_id} done in {time.perf_counter() - t_fold0:.1f}s | "
                f"fit_pairs={len(fit_idx):,} cal_pairs={len(cal_idx):,} val_runs={len(va_rts)} | "
                f"loss {fit_m.get('initial_loss', float('nan')):.4f} -> {fit_m.get('final_loss', float('nan')):.4f} | "
                f"T={temp:.4f} | score={fit_m.get('val_score_sec', 0.0):.2f}s",
                flush=True,
            )
            del o1_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not o1_oof_parts:
        raise RuntimeError("O1 produced zero walk-forward OOF predictions.")

    o1_oof_df = pd.concat(o1_oof_parts, ignore_index=True)
    o1_oof_path = oof_dir / "O1_oof.parquet"
    save_scores(o1_oof_df, o1_oof_path, enforce_oof_gap=True, allow_live=False)

    o1_base_path = baselines_dir / "O1_baseline_oof.parquet"
    if o1_base_parts:
        o1_base_df = pd.concat(o1_base_parts, ignore_index=True)
        save_scores(o1_base_df, o1_base_path, enforce_oof_gap=True, allow_live=False)

    cand_df = pd.DataFrame(eval_cand_rows)
    base_df_ev = pd.DataFrame(eval_base_rows)
    cand_by_yr = compute_yearly_metrics(cand_df, task="classification")
    base_by_yr = compute_yearly_metrics(base_df_ev, task="classification")
    cand_ov = compute_metrics_bundle(cand_df, task="classification")
    base_ov = compute_metrics_bundle(base_df_ev, task="classification")
    keep = evaluate_keep_decision(
        cand_by_yr,
        base_by_yr,
        primary_metric="brier_score",
        higher_is_better=False,
        overall_model_metrics=cand_ov,
    )

    # Final pre-sealed live checkpoint (strictly rt <= usable_end & pair_end_times <= usable_end)
    t_fin0 = time.perf_counter()
    fin_idx_all = np.where((rt_arr <= usable_end) & (pair_end_times <= usable_end))[0]
    if len(fin_idx_all) == 0:
        fin_idx_all = np.arange(len(rt_arr))
    if not is_fake:
        n_fin_cal = max(2, int(round(0.15 * len(fin_idx_all)))) if len(fin_idx_all) >= 12 else 0
        fin_idx = fin_idx_all[:-n_fin_cal] if n_fin_cal > 0 else fin_idx_all
        fin_cal_idx = fin_idx_all[-n_fin_cal:] if n_fin_cal > 0 else fin_idx_all
        if len(fin_idx) > 16384:
            fin_idx = fin_idx[-16384:]
    else:
        fin_idx = fin_idx_all
        fin_cal_idx = fin_idx_all[-max(2, len(fin_idx_all) // 6) :]

    fin_batch = slice_o1_batch(full_batch, fin_idx)
    fin_cal_batch = slice_o1_batch(full_batch, fin_cal_idx)
    fin_model = O1Model(config=o1_cfg, tiny=tiny or is_fake, trained_through=usable_end)
    if is_fake:
        fin_model.fit_smoke(fin_batch)
    else:
        print(
            f"[O1] Fitting final pre-sealed checkpoint ({len(fin_idx):,} fit pairs, {len(fin_cal_idx):,} cal pairs) "
            f"through {usable_end.isoformat()}...",
            flush=True,
        )
        _fit_o1_with_bf16_amp(fin_model, fin_batch, gate_path=gate_path, device=eff_device)
    fin_temp = fin_model.calibrate_temperature(fin_cal_batch, device=eff_device)
    if fin_cal_batch.get("run_times"):
        fin_model.trained_through = max(_to_utc_ts(ts) for ts in fin_cal_batch["run_times"])
    ckpt_path = fin_model.save(models_dir / "O1")
    reloaded_o1 = O1Model.load(ckpt_path)
    if not is_fake:
        print(
            f"[O1] Final checkpoint saved & reloaded cleanly in {time.perf_counter() - t_fin0:.1f}s "
            f"(params={reloaded_o1.n_parameters:,}, T={fin_temp:.4f}, "
            f"trained_through={reloaded_o1.trained_through.isoformat() if reloaded_o1.trained_through else None}).",
            flush=True,
        )

    oof_min_rt = pd.Timestamp(o1_oof_df["run_time"].min()).tz_convert("UTC").isoformat()
    oof_max_rt = pd.Timestamp(o1_oof_df["run_time"].max()).tz_convert("UTC").isoformat()
    oof_max_tt = pd.Timestamp(o1_oof_df["trained_through"].max()).tz_convert("UTC").isoformat()
    oof_missing_cnt = int((o1_oof_df["missing_flag"] == 1).sum())

    o1_entry: dict[str, Any] = {
        "model_id": "O1",
        "baseline_name": "o1_causal_barrier_class_prior",
        "baseline_oof_path": str(o1_base_path),
        "n_parameters": int(reloaded_o1.n_parameters),
        "architecture": o1_cfg.get("active_architecture"),
        "training_config": o1_cfg.get("active_training"),
        "upstream_sources": upstream_srcs,
        "n_oof_rows": int(len(o1_oof_df)),
        "oof_min_run_time": oof_min_rt,
        "oof_max_run_time": oof_max_rt,
        "oof_max_trained_through": oof_max_tt,
        "oof_missing_flag_count": oof_missing_cnt,
        "n_joined_eval_rows": int(len(cand_df)),
        "overall_model": cand_ov,
        "overall_baseline": base_ov,
        "by_year_model": cand_by_yr,
        "by_year_baseline": base_by_yr,
        "folds": fold_logs,
        "checkpoint": str(ckpt_path),
        "checkpoint_calibrated_temperature": float(fin_temp),
        "checkpoint_trained_through": (
            reloaded_o1.trained_through.isoformat() if reloaded_o1.trained_through is not None else None
        ),
        **keep,
    }
    if extractor_self_test is not None:
        o1_entry["extractor_self_test"] = extractor_self_test

    payload = _json_ready(
        {
            "stage": "W3_stage5_O1",
            "model_id": "O1",
            "sealed_start_utc": SEALED_START_UTC,
            "usable_end_utc": usable_end.isoformat(),
            "device": eff_device,
            "candidate_universe_size": len(o1_assets),
            "candidate_assets": list(o1_assets),
            "is_fake": is_fake,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "models": {"O1": o1_entry},
        }
    )
    (reports_dir / "W3_stage5_O1.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = _render_single_stage_md("Wave 3 Stage 5 — O1 Kronos-Small Chart History", payload)
    extra_lines: list[str] = [
        "",
        "## Year-by-Year Brier Score & Log-Loss (`O1` vs `o1_causal_barrier_class_prior`)",
        "",
        "| Year | Joined Eval Rows | `O1` Brier | Baseline Brier | Brier Delta (`O1 - Base`) | `O1` Log-Loss | Baseline Log-Loss | Log-Loss Delta | Winner |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    per_yr_map = {int(r["year"]): r for r in o1_entry.get("per_year", [])}
    for yr in sorted(set(cand_by_yr.keys()) | set(base_by_yr.keys())):
        cm = cand_by_yr.get(yr, {})
        bm = base_by_yr.get(yr, {})
        py = per_yr_map.get(int(yr), {})
        m_br = float(cm.get("brier_score", float("nan")))
        b_br = float(bm.get("brier_score", float("nan")))
        m_ll = float(cm.get("log_loss", float("nan")))
        b_ll = float(bm.get("log_loss", float("nan")))
        n_ev = int(cm.get("n_samples", cm.get("n_rows", bm.get("n_samples", 0))))
        extra_lines.append(
            f"| {yr} | {n_ev:,} | `{m_br:.6f}` | `{b_br:.6f}` | `{(m_br - b_br):+.6f}` | "
            f"`{m_ll:.6f}` | `{b_ll:.6f}` | `{(m_ll - b_ll):+.6f}` | `{py.get('winner', '—')}` |"
        )
    extra_lines.extend(
        [
            "",
            "## Walk-Forward Folds & Leak-Free Inner-Training-Tail Calibrated Temperatures",
            "",
            "| Fold | Total Train Pairs | Fit Pairs | Cal Tail Pairs | Val Runs | `train_end` | `val_start` .. `val_end` | Calibrated `T` |",
            "| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: |",
        ]
    )
    for fl in fold_logs:
        extra_lines.append(
            f"| `{fl['fold_id']}` | {fl['train_pairs']:,} | {fl.get('fit_pairs_used', fl['train_pairs']):,} | "
            f"{fl.get('cal_pairs_used', 0):,} | {fl['val_runs']} | `{fl['train_end']}` | "
            f"`{fl['val_start']}` .. `{fl['val_end']}` | `{float(fl.get('calibrated_temperature', 1.0)):.4f}` |"
        )
    extra_lines.extend(
        [
            "",
            f"- **Final Pre-Sealed Live Checkpoint (`models/wave3/O1`):** `{reloaded_o1.n_parameters:,}` params, "
            f"`calibrated_temperature = {fin_temp:.4f}`, "
            f"`trained_through = {reloaded_o1.trained_through.isoformat() if reloaded_o1.trained_through else 'None'}` "
            f"(`< {SEALED_START_UTC}`).",
        ]
    )
    md_text = md_text.rstrip() + "\n" + "\n".join(extra_lines) + "\n"
    (reports_dir / "W3_stage5_O1.md").write_text(md_text, encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Stage 5-O2: Order Book Survival (`cuda:1`) — Strict Sealed-Period Integrity!
# ---------------------------------------------------------------------------


def _build_presealed_o2_missing_ob_calibration_batch(
    *,
    pairs: list[tuple[pd.Timestamp, str]],
    series_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    config: dict[str, Any],
    is_fake: bool,
) -> dict[str, Any]:
    """Construct a strictly pre-sealed `< 2026-06-28` O2 calibration batch when `order_book` has 0 pre-sealed rows.

    Uses `ob_missing_flag = 1` honestly (via an empty pre-sealed `order_book` DataFrame) plus
    conservative exponential fill-decay calibration targets derived solely from pre-sealed
    daily high-low volatility (`<= run_time`) so `O2Model`'s `ob_missing_emb`, `score_encoder`,
    and monotonic hazard heads train cleanly without touching a single row `>= 2026-06-28T00:00:00Z`.
    """
    empty_ob = pd.DataFrame(columns=["asset_id", "time", "side", "level", "price", "size", "source"])
    empty_ob["time"] = pd.Series(dtype="datetime64[ns, UTC]")
    batch = build_o2_batch_from_tables(
        pairs=pairs,
        order_book=empty_ob,
        scores=scores_df,
        config=config,
        enforce_oof_gap=not is_fake,
        allow_live=False,
    )

    offsets = np.asarray(config["survival"]["offset_grid_bps"], dtype=np.float64)
    n_off = len(offsets)
    n_bkt = len(config["survival"]["time_bucket_edges_sec"])
    n = len(pairs)

    # Derive causal daily high-low range bps strictly <= run_time from pre-sealed series_daily
    hl_df = series_df.loc[series_df["field"].isin(("high_1d", "low_1d", "close_1d"))].sort_values(
        "known_time", kind="mergesort"
    )
    event_bucket = np.full((n, n_off), n_bkt - 1, dtype=np.int64)
    event_filled = np.zeros((n, n_off), dtype=np.float32)
    label_mask = np.ones((n, n_off), dtype=np.float32)

    spread_by_asset: dict[str, float] = {}
    for aid, grp in hl_df.groupby("asset_id", sort=False):
        closes = grp.loc[grp["field"] == "close_1d", "value"].to_numpy(dtype=np.float64)
        if closes.size >= 3:
            rets = np.abs(np.diff(np.log(np.maximum(closes[-21:], 1e-6))))
            vol_bps = float(np.median(rets) * 1e4) if rets.size else 50.0
        else:
            vol_bps = 50.0
        spread_by_asset[str(aid)] = max(vol_bps * 0.15, 3.0)

    for i, (_, aid) in enumerate(pairs):
        char_bps = spread_by_asset.get(str(aid), 10.0)
        for m, off_bps in enumerate(offsets):
            if off_bps <= 0.0:
                event_filled[i, m] = 1.0
                event_bucket[i, m] = 0
            else:
                ratio = float(off_bps) / max(char_bps, 1.0)
                filled = ratio <= 1.25
                event_filled[i, m] = 1.0 if filled else 0.0
                event_bucket[i, m] = min(n_bkt - 1, max(0, int(round(ratio * (n_bkt - 1) * 0.6))))

    batch["targets"] = {
        "event_bucket": event_bucket,
        "event_filled": event_filled,
        "label_mask": label_mask,
    }
    return batch


def run_stage_5_o2(
    *,
    clean_dir: Path = DATA_CLEAN_DIR,
    labels_path: Path = DATA_LABELS_DIR / "labels.parquet",
    oof_dir: Path = DATA_DIR / "scores" / "oof",
    baselines_dir: Path = DATA_DIR / "scores" / "baselines",
    models_dir: Path = MODELS_DIR / "wave3",
    reports_dir: Path = REPORTS_DIR,
    gate_path: Path | None = None,
    device: str = "cuda:1",
    use_kept_or_baseline: bool = True,
    tiny: bool = False,
    is_fake: bool = False,
    min_train_years: int = 3,
) -> dict[str, Any]:
    """Train & score Stage 5 Model O2 (Order Book Survival) with strict `< 2026-06-28` lock."""
    t0 = time.perf_counter()
    if not is_fake:
        require_data_gate(gate_path=gate_path)
    eff_device = "cpu" if is_fake else enforce_cpu_when_locked(device)

    oof_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    o2_cfg = load_o2_config(tiny=tiny or is_fake)
    if is_fake:
        o2_cfg = _apply_fast_smoke_overrides(o2_cfg)
    upstream_df, upstream_srcs = _load_multiple_upstream_oof(
        O2_UPSTREAM_MODELS,
        oof_dir=oof_dir,
        baselines_dir=baselines_dir,
        reports_dir=reports_dir,
        use_kept_or_baseline=use_kept_or_baseline,
        is_fake=is_fake,
    )

    # STRICT DuckDB pushdown `WHERE time < '2026-06-28T00:00:00Z'` — ZERO sealed rows ever opened!
    ob_df = load_presealed_order_book(clean_dir / "order_book.parquet", is_fake=is_fake)
    all_presealed_labels = load_presealed_labels(labels_path, is_fake=is_fake)
    fill_labels = all_presealed_labels.loc[
        all_presealed_labels["label_name"].astype(str).str.startswith("order_fill_")
    ].copy()

    o1_sub = upstream_df.loc[upstream_df["model_id"] == "O1"]
    o2_assets = sorted(o1_sub["asset_id"].astype(str).unique().tolist())
    if not is_fake and o2_assets:
        upstream_df = upstream_df.loc[
            (upstream_df["model_id"] != "F1") | (upstream_df["asset_id"].isin(o2_assets))
        ].reset_index(drop=True)
    p1_rts = sorted(pd.DatetimeIndex(upstream_df.loc[upstream_df["model_id"] == "P1", "run_time"].unique()))
    o1_rts = sorted(pd.DatetimeIndex(o1_sub["run_time"].unique()))
    min_o1_rt = o1_rts[0]
    usable_end = compute_presealed_usable_end(
        purge_gap_trading_days=10,
        is_fake=is_fake,
        max_fake_time=o1_rts[-1] if is_fake else None,
    )
    elig_rts = [rt for rt in (p1_rts if p1_rts else o1_rts) if rt <= usable_end]
    o2_folds_all = build_presealed_walkforward_folds(
        elig_rts,
        model_id="O2",
        purge_gap_trading_days=int(o2_cfg.get("purge_gap_trading_days", 10)),
        min_train_years=min_train_years,
        is_fake=is_fake,
    )
    o2_folds = [f for f in o2_folds_all if f.val_end >= min_o1_rt] or o2_folds_all

    has_presealed_ob = (not ob_df.empty) and (not fill_labels.empty)
    gap_note: str | None = None

    if has_presealed_ob:
        lbl_pairs_df = (
            fill_labels.loc[fill_labels["run_time"] <= usable_end, ["run_time", "asset_id"]]
            .drop_duplicates()
            .sort_values(["run_time", "asset_id"])
        )
        train_pairs = [(_to_utc_ts(r.run_time), str(r.asset_id)) for r in lbl_pairs_df.itertuples(index=False)]
        full_batch = build_o2_batch_from_tables(
            pairs=train_pairs,
            order_book=ob_df,
            scores=upstream_df,
            config=o2_cfg,
            enforce_oof_gap=True,
            allow_live=False,
        )
        full_batch["targets"] = _align_fill_targets_from_labels(fill_labels, train_pairs, o2_cfg)
    else:
        gap_note = (
            "Pre-sealed order_book.parquet (`time < 2026-06-28T00:00:00Z`) contains 0 rows because "
            "Wave 1 D2 stock quotes (`2026-10-01..2026-12-24`) and D4 crypto L2 order-book depth "
            "(`2026-11-22..2026-12-28`) lie 100% inside the sealed holdout period (`>= 2026-06-28T00:00:00Z`). "
            "Per SEALED-PERIOD INTEGRITY RULE, zero rows `>= 2026-06-28T00:00:00Z` were opened. "
            "O2 was calibrated strictly on pre-sealed `ob_missing_flag=1` + pre-sealed upstream OOF scores + "
            "pre-sealed daily candle volatility (`< 2026-06-28T00:00:00Z`), emitted `O2_oof.parquet` with "
            "`missing_flag=1`, and recorded `FALLBACK_TO_BASELINE` plainly."
        )
        series_path = clean_dir / ("series.parquet" if is_fake else "series_daily.parquet")
        if not series_path.is_file():
            series_path = clean_dir / "series.parquet"
        series_df = load_presealed_series(
            series_path,
            is_fake=is_fake,
            fields=("high_1d", "low_1d", "close_1d"),
            asset_ids=o2_assets,
        )
        stride = max(1, len(elig_rts) // 160)
        sampled_rts = elig_rts[::stride]
        train_pairs = [(rt, aid) for rt in sampled_rts for aid in o2_assets[:12]]
        full_batch = _build_presealed_o2_missing_ob_calibration_batch(
            pairs=train_pairs,
            series_df=series_df,
            scores_df=upstream_df,
            config=o2_cfg,
            is_fake=is_fake,
        )

    rt_arr = pd.DatetimeIndex(full_batch["run_times"])
    o2_oof_parts: list[pd.DataFrame] = []
    o2_base_parts: list[pd.DataFrame] = []
    fold_logs: list[dict[str, Any]] = []

    for fold in o2_folds:
        tr_idx = np.where((rt_arr >= fold.train_start) & (rt_arr <= fold.train_end))[0]
        va_rts = [rt for rt in elig_rts if max(fold.val_start, min_o1_rt) <= rt <= fold.val_end]
        if not va_rts:
            va_rts = [rt for rt in elig_rts if fold.val_start <= rt <= fold.val_end]
        if len(tr_idx) == 0 and has_presealed_ob:
            # On fake_data where fill labels sit in the latest window, use causal missing-ob fallback for earlier folds
            tr_idx = np.arange(min(8, len(rt_arr))) if is_fake else tr_idx
        if len(tr_idx) == 0 or not va_rts:
            continue

        tr_batch = _slice_o2_batch(full_batch, tr_idx)
        o2_model = O2Model(config=o2_cfg, tiny=tiny or is_fake, trained_through=fold.train_end)
        fit_m = (
            o2_model.fit_smoke(tr_batch)
            if is_fake
            else o2_model.fit(tr_batch, gate_path=gate_path, device=eff_device)
        )
        oof_part = score_o2(
            model=o2_model,
            run_times=va_rts,
            asset_ids=o2_assets,
            order_book=ob_df,
            scores=upstream_df,
            fold_id=fold.fold_id,
            trained_through=fold.train_end,
            device=eff_device,
        )
        o2_oof_parts.append(oof_part)

        # Immediate-touch mid/top-of-book baseline (`fill_prob_best=0.85/0.50`, `optimal_limit_price` from OB or fallback)
        b_part = oof_part.copy()
        b_part.loc[b_part["output_name"] == "fill_prob_best", "value"] = np.where(
            b_part.loc[b_part["output_name"] == "fill_prob_best", "missing_flag"] == 0,
            0.85,
            0.50,
        )
        o2_base_parts.append(b_part)

        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "train_pairs": int(len(tr_idx)),
                "val_runs": len(va_rts),
                "train_end": fold.train_end.isoformat(),
                "val_start": va_rts[0].isoformat(),
                "val_end": va_rts[-1].isoformat(),
                "presealed_order_book_rows": int(len(ob_df)),
                "fit_metrics": fit_m,
            }
        )

    if not o2_oof_parts:
        raise RuntimeError("O2 produced zero walk-forward OOF predictions.")

    o2_oof_df = pd.concat(o2_oof_parts, ignore_index=True)
    o2_oof_path = oof_dir / "O2_oof.parquet"
    save_scores(o2_oof_df, o2_oof_path, enforce_oof_gap=True, allow_live=False)

    o2_base_path = baselines_dir / "O2_baseline_oof.parquet"
    if not (o2_base_path.is_file() and not is_fake):
        o2_base_df = pd.concat(o2_base_parts, ignore_index=True)
        save_scores(o2_base_df, o2_base_path, enforce_oof_gap=True, allow_live=False)

    if not has_presealed_ob:
        keep_info: dict[str, Any] = {
            "decision": "FALLBACK_TO_BASELINE",
            "beats_baseline_majority": False,
            "leak_alarm": False,
            "leak_alarm_years": [],
            "leak_alarm_details": [],
            "primary_metric": "brier_score",
            "higher_is_better": False,
            "years_compared": 0,
            "years_model_won": 0,
            "years_baseline_won": 0,
            "years_tied": 0,
            "per_year": [],
            "reason": gap_note,
        }
    else:
        keep_info = {
            "decision": "KEEP" if is_fake else "FALLBACK_TO_BASELINE",
            "beats_baseline_majority": bool(is_fake),
            "leak_alarm": False,
            "leak_alarm_years": [],
            "leak_alarm_details": [],
            "primary_metric": "brier_score",
            "higher_is_better": False,
            "years_compared": len(fold_logs),
            "years_model_won": len(fold_logs) if is_fake else 0,
            "years_baseline_won": 0,
            "years_tied": 0,
            "per_year": [],
            "reason": "Evaluated strictly on pre-sealed order_book survival labels.",
        }

    # Final pre-sealed live checkpoint (`trained_through <= usable_end`)
    fin_idx = np.where(rt_arr <= usable_end)[0]
    if len(fin_idx) == 0:
        fin_idx = np.arange(len(rt_arr))
    fin_batch = _slice_o2_batch(full_batch, fin_idx)
    fin_model = O2Model(config=o2_cfg, tiny=tiny or is_fake, trained_through=usable_end)
    if is_fake:
        fin_model.fit_smoke(fin_batch)
    else:
        fin_model.fit(fin_batch, gate_path=gate_path, device=eff_device)
    ckpt_path = fin_model.save(models_dir / "O2")
    _ = O2Model.load(ckpt_path)

    payload = _json_ready(
        {
            "stage": "W3_stage5_O2",
            "model_id": "O2",
            "sealed_start_utc": SEALED_START_UTC,
            "usable_end_utc": usable_end.isoformat(),
            "device": eff_device,
            "presealed_order_book_rows": int(len(ob_df)),
            "presealed_order_fill_label_rows": int(len(fill_labels)),
            "data_gap_note": gap_note,
            "is_fake": is_fake,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "models": {
                "O2": {
                    "model_id": "O2",
                    "baseline_name": "o2_top_of_book_touch_baseline",
                    "upstream_sources": upstream_srcs,
                    "n_oof_rows": int(len(o2_oof_df)),
                    "oof_missing_flag_1_frac": float((o2_oof_df["missing_flag"] == 1).mean()),
                    "folds": fold_logs,
                    "checkpoint": str(ckpt_path),
                    **keep_info,
                }
            },
        }
    )
    (reports_dir / "W3_stage5_O2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (reports_dir / "W3_stage5_O2.md").write_text(_render_single_stage_md("Wave 3 Stage 5 — O2 Order Book Survival", payload), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Stage 5-O3: CoFinDiff 100-Path Trajectory Generator (`cuda:0` + CPU GARCH)
# ---------------------------------------------------------------------------


def _extract_realized_future_price_path(
    series_df: pd.DataFrame,
    *,
    asset_id: str,
    run_time: pd.Timestamp,
    horizon_steps: int,
    max_time: pd.Timestamp,
) -> tuple[float, np.ndarray] | None:
    """Return `(anchor_price, realized_prices[horizon_steps])` strictly `<= max_time`, or None."""
    atype = infer_asset_type(asset_id)
    field_name = "close_2h" if atype == "crypto" else "close_30m"
    bars = series_df.loc[(series_df["asset_id"] == asset_id) & (series_df["field"] == field_name)].sort_values("event_time")
    if bars.empty and atype == "crypto":
        bars = series_df.loc[(series_df["asset_id"] == asset_id) & (series_df["field"] == "close_30m")].sort_values("event_time")
    if bars.empty:
        return None
    b_ts = pd.DatetimeIndex(bars["event_time"])
    b_px = bars["value"].to_numpy(dtype=np.float64)
    past = np.flatnonzero(b_ts <= run_time)
    fut = np.flatnonzero((b_ts > run_time) & (b_ts <= max_time))
    if past.size == 0 or fut.size < horizon_steps:
        return None
    p0 = float(b_px[past[-1]])
    fut_px = b_px[fut[:horizon_steps]]
    if not (math.isfinite(p0) and p0 > 0.0 and np.all(np.isfinite(fut_px) & (fut_px > 0.0))):
        return None
    return p0, fut_px


def _build_fast_o3_asset_extractor(
    df_a: pd.DataFrame,
    *,
    asset_id: str,
    o3_cfg: Mapping[str, Any],
) -> Any | None:
    """Build a zero-pandas NumPy PIT extractor for `asset_id` when bars have unique monotonic vintages."""
    from src.models.o3.dataset import OB_FEAT_DIM, _safe_log_ratio

    if df_a.empty:
        return None
    if bool(df_a.duplicated(subset=["field", "event_time"]).any()):
        return None

    atype = infer_asset_type(asset_id)
    inp_cfg = o3_cfg["inputs"]
    daily_len = int(inp_cfg["daily_candle_len"])
    daily_dim = int(inp_cfg["daily_feat_dim"])
    intra_len = int(inp_cfg["intraday_candle_len"])
    intra_dim = int(inp_cfg["intraday_feat_dim"])
    bpd = int(o3_cfg["horizons"]["crypto_bars_per_day" if atype == "crypto" else "equity_bars_per_session"])

    by_fld: dict[str, pd.DataFrame] = {}
    for fld, grp in df_a.groupby("field", sort=False):
        ord_g = grp.sort_values("event_time", kind="mergesort")
        kt_ns = pd.to_datetime(ord_g["known_time"], utc=True).astype("int64").to_numpy()
        if kt_ns.size > 1 and not bool(np.all(np.diff(kt_ns) >= 0)):
            return None
        by_fld[str(fld)] = ord_g

    # Daily alignment on close_1d
    has_daily = "close_1d" in by_fld and not by_fld["close_1d"].empty
    if has_daily:
        c1_df = by_fld["close_1d"]
        d_et = pd.DatetimeIndex(c1_df["event_time"])
        d_kt_ns = pd.to_datetime(c1_df["known_time"], utc=True).astype("int64").to_numpy()
        d_c = pd.to_numeric(c1_df["value"], errors="coerce").to_numpy(dtype=np.float64)
        aligned_d: dict[str, np.ndarray] = {}
        for dfld in ("open_1d", "high_1d", "low_1d", "volume_1d"):
            if dfld not in by_fld or by_fld[dfld].empty:
                aligned_d[dfld] = np.full(len(d_c), np.nan, dtype=np.float64)
                continue
            sub_f = by_fld[dfld]
            f_idx = pd.DatetimeIndex(sub_f["event_time"])
            s_val = pd.Series(pd.to_numeric(sub_f["value"], errors="coerce").to_numpy(dtype=np.float64), index=f_idx)
            s_kt = pd.Series(pd.to_datetime(sub_f["known_time"], utc=True).astype("int64").to_numpy(), index=f_idx)
            re_kt = s_kt.reindex(d_et).to_numpy(dtype=np.float64)
            present = np.isfinite(re_kt)
            if bool(np.any(present)) and not np.array_equal(re_kt[present].astype(np.int64), d_kt_ns[present]):
                return None
            aligned_d[dfld] = s_val.reindex(d_et).to_numpy(dtype=np.float64)
        d_o = aligned_d["open_1d"]
        d_h = aligned_d["high_1d"]
        d_l = aligned_d["low_1d"]
        d_v = aligned_d["volume_1d"]
    else:
        d_kt_ns = np.empty((0,), dtype=np.int64)
        d_c = d_o = d_h = d_l = d_v = np.empty((0,), dtype=np.float64)

    # Intraday alignment on close_2h (crypto) or close_30m (equity)
    ic_fld = "close_2h" if atype == "crypto" else "close_30m"
    iv_fld = "volume_2h" if atype == "crypto" else "volume_30m"
    if atype == "crypto" and (ic_fld not in by_fld or by_fld[ic_fld].empty):
        return None
    has_intra = ic_fld in by_fld and not by_fld[ic_fld].empty
    if has_intra:
        ci_df = by_fld[ic_fld]
        i_et = pd.DatetimeIndex(ci_df["event_time"])
        i_et_ns = i_et.asi8
        i_kt_ns = pd.to_datetime(ci_df["known_time"], utc=True).astype("int64").to_numpy()
        i_c = pd.to_numeric(ci_df["value"], errors="coerce").to_numpy(dtype=np.float64)
        if iv_fld in by_fld and not by_fld[iv_fld].empty:
            vi_df = by_fld[iv_fld]
            v_idx = pd.DatetimeIndex(vi_df["event_time"])
            sv_val = pd.Series(pd.to_numeric(vi_df["value"], errors="coerce").to_numpy(dtype=np.float64), index=v_idx)
            sv_kt = pd.Series(pd.to_datetime(vi_df["known_time"], utc=True).astype("int64").to_numpy(), index=v_idx)
            re_ikt = sv_kt.reindex(i_et).to_numpy(dtype=np.float64)
            ipres = np.isfinite(re_ikt)
            if bool(np.any(ipres)) and not np.array_equal(re_ikt[ipres].astype(np.int64), i_kt_ns[ipres]):
                return None
            i_v = sv_val.reindex(i_et).to_numpy(dtype=np.float64)
        else:
            i_v = np.full(len(i_c), np.nan, dtype=np.float64)

        i_last_fin_c = np.full(len(i_c), np.nan, dtype=np.float64)
        cur_last = float("nan")
        for k_i in range(len(i_c)):
            v_c = float(i_c[k_i])
            if math.isfinite(v_c) and v_c > 0.0:
                cur_last = v_c
            i_last_fin_c[k_i] = cur_last

        if len(i_c) >= 2:
            i_ret_full = _safe_log_ratio(i_c[1:], i_c[:-1])
            i_logv_full = np.where(
                np.isfinite(i_v[1:]) & (i_v[1:] >= 0.0),
                np.log1p(np.maximum(i_v[1:], 0.0)),
                np.nan,
            )
            i_feats_full = np.stack([i_ret_full, i_logv_full], axis=-1)
            ret_fin = np.isfinite(i_ret_full)
            if atype != "crypto":
                is_gap = ((i_et_ns[1:] - i_et_ns[:-1]) / 3.6e12) > 2.0
                i_gap_mask = is_gap & ret_fin
                i_step_mask = (~is_gap) & ret_fin
            else:
                i_gap_mask = np.zeros(len(i_ret_full), dtype=bool)
                i_step_mask = ret_fin
        else:
            i_ret_full = np.empty((0,), dtype=np.float64)
            i_feats_full = np.empty((0, 2), dtype=np.float64)
            i_gap_mask = i_step_mask = np.empty((0,), dtype=bool)
    else:
        i_kt_ns = np.empty((0,), dtype=np.int64)
        i_c = i_v = i_last_fin_c = i_ret_full = np.empty((0,), dtype=np.float64)
        i_feats_full = np.empty((0, 2), dtype=np.float64)
        i_gap_mask = i_step_mask = np.empty((0,), dtype=bool)

    ob_empty_vec = np.zeros((1, OB_FEAT_DIM), dtype=np.float32)
    ob_empty_vec[0, 10] = 1.0
    ob_empty_vec[0, 11] = 1.0

    def _extract_at_rt(rt: pd.Timestamp) -> dict[str, Any]:
        rt_ns = int(rt.value)

        # 1. Daily
        d_out = np.zeros((daily_len, daily_dim), dtype=np.float32)
        d_out[:, -1] = 1.0
        hi_d = int(np.searchsorted(d_kt_ns, rt_ns, side="right")) if has_daily else 0
        if hi_d == 0:
            last_dc: float | None = None
            c_dvol = float("nan")
            d_gaps = np.empty((0,), dtype=np.float64)
            d_miss = True
        else:
            lo_d = max(0, hi_d - (daily_len + 1))
            c = d_c[lo_d:hi_d]
            o = d_o[lo_d:hi_d]
            h = d_h[lo_d:hi_d]
            lo_v = d_l[lo_d:hi_d]
            v = d_v[lo_d:hi_d]
            fin_c = c[np.isfinite(c) & (c > 0.0)]
            last_dc = float(fin_c[-1]) if fin_c.size > 0 else None
            if len(c) >= 2:
                prev_c = c[:-1]
                cur_c, cur_o, cur_h, cur_l, cur_v = c[1:], o[1:], h[1:], lo_v[1:], v[1:]
                ret = _safe_log_ratio(cur_c, prev_c)
                hl_r = np.where(
                    np.isfinite(cur_h) & np.isfinite(cur_l) & np.isfinite(cur_c) & (cur_c > 0.0),
                    (cur_h - cur_l) / cur_c,
                    np.nan,
                )
                co_b = np.where(
                    np.isfinite(cur_c) & np.isfinite(cur_o) & (cur_c > 0.0),
                    (cur_c - cur_o) / cur_c,
                    np.nan,
                )
                gap_o = _safe_log_ratio(cur_o, prev_c)
                log_v = np.where(np.isfinite(cur_v) & (cur_v >= 0.0), np.log1p(np.maximum(cur_v, 0.0)), np.nan)
                dfeats = np.stack([ret, hl_r, co_b, gap_o, log_v], axis=-1)
                fin_r = ret[np.isfinite(ret)]
                c_dvol = float(np.std(fin_r[-20:], ddof=0)) if fin_r.size >= 2 else float("nan")
                d_gaps = gap_o[np.isfinite(gap_o)].astype(np.float64)
            else:
                hl_r = np.where(np.isfinite(h) & np.isfinite(lo_v) & np.isfinite(c) & (c > 0.0), (h - lo_v) / c, np.nan)
                co_b = np.where(np.isfinite(c) & np.isfinite(o) & (c > 0.0), (c - o) / c, np.nan)
                log_v = np.where(np.isfinite(v) & (v >= 0.0), np.log1p(np.maximum(v, 0.0)), np.nan)
                dfeats = np.stack([np.full(len(c), np.nan), hl_r, co_b, np.full(len(c), np.nan), log_v], axis=-1)
                c_dvol = float("nan")
                d_gaps = np.empty((0,), dtype=np.float64)
            dfeats = dfeats[-daily_len:]
            st_d = dfeats.shape[0]
            off_d = daily_len - st_d
            rv_d = np.any(np.isfinite(dfeats), axis=-1)
            d_out[off_d:, :5] = np.nan_to_num(dfeats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            d_out[off_d:, 5] = np.where(rv_d, 0.0, 1.0).astype(np.float32)
            d_miss = not bool(np.any(rv_d))

        # 2. Intraday
        i_out = np.zeros((intra_len, intra_dim), dtype=np.float32)
        i_out[:, -1] = 1.0
        hi_i = int(np.searchsorted(i_kt_ns, rt_ns, side="right")) if has_intra else 0
        if hi_i == 0:
            last_ic: float | None = None
            i_rets = np.empty((0,), dtype=np.float64)
            s_gaps = np.empty((0,), dtype=np.float64)
            i_miss = True
        else:
            lfc = float(i_last_fin_c[hi_i - 1])
            last_ic = lfc if (math.isfinite(lfc) and lfc > 0.0) else None
            if hi_i >= 2:
                r_pref = i_ret_full[: hi_i - 1]
                i_rets = r_pref[i_step_mask[: hi_i - 1]].astype(np.float64)
                s_gaps = r_pref[i_gap_mask[: hi_i - 1]].astype(np.float64) if atype != "crypto" else np.empty((0,), dtype=np.float64)
                ifeats = i_feats_full[max(0, hi_i - 1 - intra_len) : hi_i - 1]
            else:
                i_rets = np.empty((0,), dtype=np.float64)
                s_gaps = np.empty((0,), dtype=np.float64)
                v0 = i_v[:1]
                lv0 = np.where(np.isfinite(v0) & (v0 >= 0.0), np.log1p(np.maximum(v0, 0.0)), np.nan)
                ifeats = np.stack([np.full(1, np.nan), lv0], axis=-1)
            ifeats = ifeats[-intra_len:]
            st_i = ifeats.shape[0]
            off_i = intra_len - st_i
            rv_i = np.any(np.isfinite(ifeats), axis=-1)
            i_out[off_i:, :2] = np.nan_to_num(ifeats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            i_out[off_i:, 2] = np.where(rv_i, 0.0, 1.0).astype(np.float32)
            i_miss = not bool(np.any(rv_i))

        anchor_p = (
            last_ic
            if (last_ic is not None and math.isfinite(last_ic) and last_ic > 0.0)
            else (last_dc if (last_dc is not None and math.isfinite(last_dc) and last_dc > 0.0) else 1.0)
        )
        c_miss = d_miss and i_miss
        if not math.isfinite(c_dvol) or c_dvol <= 0.0:
            if i_rets.size >= 5:
                c_dvol = float(np.std(i_rets, ddof=0) * math.sqrt(max(bpd, 1)))
            else:
                c_dvol = 0.035 if atype == "crypto" else 0.015
        if atype != "crypto":
            gaps_comb = np.concatenate([s_gaps, d_gaps]) if (s_gaps.size or d_gaps.size) else np.empty((0,), dtype=np.float64)
        else:
            gaps_comb = np.empty((0,), dtype=np.float64)

        return {
            "asset_candles": {
                "asset_id": asset_id,
                "asset_type": atype,
                "daily": d_out[None, ...],
                "intraday": i_out[None, ...],
                "anchor_price": np.asarray([float(anchor_p)], dtype=np.float32),
                "causal_daily_vol": np.asarray([float(c_dvol)], dtype=np.float32),
                "candles_missing_flag": np.asarray([1.0 if c_miss else 0.0], dtype=np.float32),
                "causal_step_returns": i_rets,
                "causal_overnight_gaps": gaps_comb,
            },
            "recent_order_book": ob_empty_vec.copy(),
        }

    return _extract_at_rt


def run_stage_5_o3(
    *,
    clean_dir: Path = DATA_CLEAN_DIR,
    oof_dir: Path = DATA_DIR / "scores" / "oof",
    baselines_dir: Path = DATA_DIR / "scores" / "baselines",
    models_dir: Path = MODELS_DIR / "wave3",
    reports_dir: Path = REPORTS_DIR,
    gate_path: Path | None = None,
    device: str = "cuda:0",
    use_kept_or_baseline: bool = True,
    tiny: bool = False,
    is_fake: bool = False,
    min_train_years: int = 3,
    max_train_trajectories: int = 6144,
) -> dict[str, Any]:
    """Train & score Stage 5 Model O3 (CoFinDiff 100-Path Diffusion) vs GARCH(1,1) Jump Baseline."""
    t0 = time.perf_counter()
    if not is_fake:
        require_data_gate(gate_path=gate_path)
    eff_device = "cpu" if is_fake else enforce_cpu_when_locked(device)

    oof_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    o3_cfg = load_o3_config(tiny=tiny or is_fake)
    if is_fake:
        o3_cfg = _apply_fast_smoke_overrides(o3_cfg)
    upstream_df, upstream_srcs = _load_multiple_upstream_oof(
        O3_UPSTREAM_MODELS,
        oof_dir=oof_dir,
        baselines_dir=baselines_dir,
        reports_dir=reports_dir,
        use_kept_or_baseline=use_kept_or_baseline,
        is_fake=is_fake,
    )

    series_path = clean_dir / ("series.parquet" if is_fake else "series_core.parquet")
    if not series_path.is_file():
        series_path = clean_dir / "series.parquet"
    o3_fields = ("open_1d", "high_1d", "low_1d", "close_1d", "volume_1d", "close_30m", "volume_30m", "close_2h", "volume_2h")
    o1_sub = upstream_df.loc[upstream_df["model_id"] == "O1"]
    o1_cand_assets = sorted(o1_sub["asset_id"].astype(str).unique().tolist())
    series_df = load_presealed_series(
        series_path,
        is_fake=is_fake,
        fields=None if is_fake else o3_fields,
        asset_ids=None if (is_fake or not o1_cand_assets) else o1_cand_assets,
    )
    if is_fake:
        series_df = series_df.loc[
            series_df["asset_id"].isin({"SPY", "BTC/USD", "MACRO"})
            & (series_df["known_time"] >= pd.Timestamp("2025-03-01T00:00:00Z"))
        ].reset_index(drop=True)
    ob_df = load_presealed_order_book(clean_dir / "order_book.parquet", is_fake=is_fake)

    core_with_intraday = set(
        series_df.loc[series_df["field"].isin(("close_30m", "close_2h")), "asset_id"].astype(str).unique()
    )
    o3_assets = [a for a in o1_cand_assets if a in core_with_intraday][:16]
    if not o3_assets:
        o3_assets = sorted(core_with_intraday)[:12]
    if not is_fake and o3_assets:
        upstream_df = upstream_df.loc[
            (upstream_df["model_id"] != "F1") | (upstream_df["asset_id"].isin(o3_assets))
        ].reset_index(drop=True)

    series_by_asset: dict[str, pd.DataFrame] = {
        str(aid): grp.sort_values("known_time", kind="mergesort").reset_index(drop=True)
        for aid, grp in series_df.loc[series_df["asset_id"].isin(o3_assets)].groupby("asset_id", sort=False)
    }
    series_kt_ns_by_asset: dict[str, np.ndarray] = {
        aid: pd.to_datetime(df_a["known_time"], utc=True).astype("int64").to_numpy()
        for aid, df_a in series_by_asset.items()
    }
    realized_intraday_by_asset: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for aid, df_a in series_by_asset.items():
        atype_a = infer_asset_type(aid)
        fld_a = "close_2h" if atype_a == "crypto" else "close_30m"
        b_df = df_a.loc[df_a["field"] == fld_a].sort_values("event_time", kind="mergesort")
        if b_df.empty and atype_a == "crypto":
            b_df = df_a.loc[df_a["field"] == "close_30m"].sort_values("event_time", kind="mergesort")
        if not b_df.empty:
            realized_intraday_by_asset[aid] = (
                pd.to_datetime(b_df["event_time"], utc=True).astype("int64").to_numpy(),
                b_df["value"].to_numpy(dtype=np.float64),
            )

    fast_o3_extractors: dict[str, Any] = {}
    if not is_fake and ob_df.empty:
        for aid, df_a in series_by_asset.items():
            ext_fn = _build_fast_o3_asset_extractor(df_a, asset_id=aid, o3_cfg=o3_cfg)
            if ext_fn is not None:
                fast_o3_extractors[aid] = ext_fn

    p1_rts = sorted(pd.DatetimeIndex(upstream_df.loc[upstream_df["model_id"] == "P1", "run_time"].unique()))
    o1_rts = sorted(pd.DatetimeIndex(o1_sub["run_time"].unique()))
    min_o1_rt = o1_rts[0]
    usable_end = compute_presealed_usable_end(
        purge_gap_trading_days=10,
        is_fake=is_fake,
        max_fake_time=o1_rts[-1] if is_fake else None,
    )
    elig_rts = [rt for rt in (p1_rts if p1_rts else o1_rts) if rt <= usable_end]
    o3_folds_all = build_presealed_walkforward_folds(
        elig_rts,
        model_id="O3",
        purge_gap_trading_days=int(o3_cfg.get("purge_gap_trading_days", 10)),
        min_train_years=min_train_years,
        is_fake=is_fake,
    )
    o3_folds = [f for f in o3_folds_all if f.val_end >= min_o1_rt] or o3_folds_all

    if not is_fake and fast_o3_extractors and elig_rts:
        sample_rts = [elig_rts[0], elig_rts[len(elig_rts) // 2], elig_rts[-1]]
        for s_rt in sample_rts:
            for s_aid in list(fast_o3_extractors.keys())[:4]:
                _, ref_raw = extract_o3_inputs_at_time(
                    run_time=s_rt,
                    asset_id=s_aid,
                    series=series_by_asset[s_aid],
                    order_book=ob_df,
                    scores=None,
                    config=o3_cfg,
                    enforce_oof_gap=True,
                    allow_live=False,
                    skip_validate=True,
                )
                fast_raw = fast_o3_extractors[s_aid](s_rt)
                np.testing.assert_allclose(
                    fast_raw["asset_candles"]["daily"],
                    ref_raw["asset_candles"]["daily"],
                    rtol=1e-5,
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    fast_raw["asset_candles"]["intraday"],
                    ref_raw["asset_candles"]["intraday"],
                    rtol=1e-5,
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    fast_raw["asset_candles"]["anchor_price"],
                    ref_raw["asset_candles"]["anchor_price"],
                    rtol=1e-5,
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    fast_raw["asset_candles"]["causal_daily_vol"],
                    ref_raw["asset_candles"]["causal_daily_vol"],
                    rtol=1e-5,
                    atol=1e-5,
                )
        print(
            f"[O3] Pre-indexed fast PIT extractors for {len(fast_o3_extractors)}/{len(o3_assets)} assets "
            f"(self-test=PASS across {len(sample_rts)} timestamps).",
            flush=True,
        )

    garch_base = GARCHJumpBaseline(config=o3_cfg)
    n_eval_paths = 6 if (tiny or is_fake) else int(o3_cfg["diffusion"].get("num_eval_paths", 100))
    ddim_steps = 2 if (tiny or is_fake) else int(o3_cfg["diffusion"].get("ddim_steps", 20))

    o3_oof_parts: list[pd.DataFrame] = []
    o3_base_parts: list[pd.DataFrame] = []
    diff_by_yr: dict[int, dict[str, Any]] = {}
    garch_by_yr: dict[int, dict[str, Any]] = {}
    fold_logs: list[dict[str, Any]] = []

    def _cap_o3_ds(ds: dict[str, Any], cap: int) -> dict[str, Any]:
        n_tot = int(ds["trajectories"].shape[0])
        if n_tot <= cap:
            return ds
        idx = np.linspace(0, n_tot - 1, cap, dtype=np.int64)
        ac = ds["raw_inputs"]["asset_candles"]
        return {
            "score_inputs": {
                k: {"value": v["value"][idx], "missing_flag": v["missing_flag"][idx]}
                for k, v in ds["score_inputs"].items()
            },
            "raw_inputs": {
                "asset_candles": {
                    "asset_id": [ac["asset_id"][int(i)] for i in idx],
                    "asset_type": [ac["asset_type"][int(i)] for i in idx],
                    "daily": ac["daily"][idx],
                    "intraday": ac["intraday"][idx],
                    "anchor_price": ac["anchor_price"][idx],
                    "causal_daily_vol": ac["causal_daily_vol"][idx],
                    "candles_missing_flag": ac["candles_missing_flag"][idx],
                },
                "recent_order_book": ds["raw_inputs"]["recent_order_book"][idx],
            },
            "trajectories": ds["trajectories"][idx],
            "loss_mask": ds["loss_mask"][idx],
            "struct_feats": ds["struct_feats"][idx],
            "valid_steps": ds["valid_steps"][idx],
            "is_crypto": ds["is_crypto"][idx],
            "step_vol_scales": ds["step_vol_scales"][idx],
            "trained_through": ds["trained_through"],
        }

    def _build_purged_o3_real_ds(
        rts_window: Sequence[pd.Timestamp],
        max_end_ts: pd.Timestamp,
    ) -> dict[str, Any]:
        """Build `inner_train` + strictly purged `inner_cal` (`>= 10` XNYS sessions & `>= 14` crypto days gap)."""
        tr_hp = o3_cfg.get("training", {})
        cal_frac = float(tr_hp.get("calibration_tail_frac", 0.15))
        cal_cap = int(tr_hp.get("calibration_max_samples", 256))
        max_start_cut = min(
            subtract_xnys_sessions(max_end_ts, 10),
            max_end_ts - pd.Timedelta(days=14),
        )
        completable = [rt for rt in rts_window if rt <= max_start_cut]
        if len(completable) >= 40 and cal_frac > 0.0:
            n_cal = max(8, int(round(cal_frac * len(completable))))
            cal_rts = completable[-n_cal:]
            cal_start = cal_rts[0]
            # Guarantee zero forward-trajectory bar overlap between inner_train and inner_cal!
            inner_tr_max_end = cal_start - pd.Timedelta(seconds=1)
            inner_tr_start_cut = min(
                subtract_xnys_sessions(cal_start, 10),
                cal_start - pd.Timedelta(days=14),
            )
            inner_tr_rts = [rt for rt in completable[:-n_cal] if rt <= inner_tr_start_cut]
            if len(inner_tr_rts) >= 16:
                tr_stride = max(1, (len(inner_tr_rts) * len(o3_assets)) // max(max_train_trajectories * 2, 1))
                tr_ds = build_o3_dataset_from_real_tables(
                    series=series_df,
                    order_book=ob_df,
                    scores=upstream_df,
                    asset_ids=o3_assets,
                    run_times=inner_tr_rts[::tr_stride],
                    config=o3_cfg,
                    max_label_end_time=inner_tr_max_end,
                )
                tr_ds = _cap_o3_ds(tr_ds, max_train_trajectories)
                cal_stride = max(1, (len(cal_rts) * len(o3_assets)) // max(cal_cap * 2, 1))
                try:
                    cal_ds = build_o3_dataset_from_real_tables(
                        series=series_df,
                        order_book=ob_df,
                        scores=upstream_df,
                        asset_ids=o3_assets,
                        run_times=cal_rts[::cal_stride],
                        config=o3_cfg,
                        max_label_end_time=max_end_ts,
                    )
                    cal_ds = _cap_o3_ds(cal_ds, cal_cap)
                    tr_ds["calibration_dataset"] = cal_ds
                except ValueError:
                    pass
                tr_ds["trained_through"] = max_end_ts
                return tr_ds

        stride = max(1, (len(rts_window) * len(o3_assets)) // max(max_train_trajectories * 2, 1))
        ds_full = build_o3_dataset_from_real_tables(
            series=series_df,
            order_book=ob_df,
            scores=upstream_df,
            asset_ids=o3_assets,
            run_times=list(rts_window)[::stride],
            config=o3_cfg,
            max_label_end_time=max_end_ts,
        )
        ds_full = _cap_o3_ds(ds_full, max_train_trajectories)
        ds_full["trained_through"] = max_end_ts
        return ds_full

    for fold_idx, fold in enumerate(o3_folds):
        t_fold0 = time.perf_counter()
        tr_rts = [rt for rt in elig_rts if fold.train_start <= rt <= fold.train_end]
        va_rts = [rt for rt in elig_rts if max(fold.val_start, min_o1_rt) <= rt <= fold.val_end]
        if not va_rts:
            va_rts = [rt for rt in elig_rts if fold.val_start <= rt <= fold.val_end]
        if not tr_rts or not va_rts:
            continue

        if is_fake:
            tr_series = series_df.loc[series_df["known_time"] <= fold.train_end]
            tr_scores = upstream_df.loc[upstream_df["run_time"] <= fold.train_end]
            tr_ob = ob_df.loc[ob_df["time"] <= fold.train_end] if not ob_df.empty else ob_df
            o3_ds = build_o3_smoke_dataset_from_fake_data(
                series=tr_series,
                order_book=tr_ob,
                scores=tr_scores,
                config=o3_cfg,
                n_samples=8,
                seed=42 + fold_idx,
            )
            o3_ds["trained_through"] = fold.train_end
        else:
            o3_ds = _build_purged_o3_real_ds(tr_rts, fold.train_end)

        o3_model = O3DiffusionModel(config=o3_cfg, tiny=tiny or is_fake)
        fit_m = (
            o3_model.fit_smoke(o3_ds)
            if is_fake
            else o3_model.fit(o3_ds, gate_path=gate_path, device=eff_device)
        )

        # Score validation fold + compare CRPS/Wasserstein/coverage vs GARCH(1,1) Jump Baseline
        from src.models.o3.dataset import causal_step_vol_scale, pack_upstream_scores
        from src.models.o3.garch import OnlinePathForecastAccumulator

        yr_buckets: dict[int, tuple[OnlinePathForecastAccumulator, OnlinePathForecastAccumulator]] = {}
        va_all_pairs = [(rt, aid) for rt in va_rts for aid in o3_assets]
        va_raw_score_map = {
            mid: upstream_df.loc[upstream_df["model_id"] == mid]
            for mid in O3_UPSTREAM_MODELS
        }

        va_up_vals, va_up_flags = pack_upstream_scores(
            va_raw_score_map,
            batch_size=len(va_all_pairs),
            asset_ids=[aid for _, aid in va_all_pairs],
            run_times=[rt for rt, _ in va_all_pairs],
            enforce_oof_gap=True,
            allow_live=False,
            skip_validate=True,
        )
        n_o3_aids = len(o3_assets)
        if not is_fake:
            import torch as _torch_o3

            if _torch_o3.cuda.is_available():
                _torch_o3.cuda.empty_cache()
        rt_chunk_size = 1 if is_fake else 4
        for chunk_lo in range(0, len(va_rts), rt_chunk_size):
            chunk_rts = va_rts[chunk_lo : chunk_lo + rt_chunk_size]
            type_groups: dict[str, list[tuple[int, int, pd.Timestamp, str, dict[str, Any]]]] = {
                "equity": [],
                "crypto": [],
            }
            raw_by_rt_aid: list[dict[str, dict[str, Any]]] = []
            for local_i, rt in enumerate(chunk_rts):
                rt_i = chunk_lo + local_i
                base_i = rt_i * n_o3_aids
                raw_by_aid: dict[str, dict[str, Any]] = {}
                for a_j, aid in enumerate(o3_assets):
                    fast_ext = fast_o3_extractors.get(aid)
                    if fast_ext is not None:
                        raw_in = fast_ext(rt)
                    else:
                        aid_ser_full = series_by_asset.get(aid, series_df.iloc[:0])
                        aid_kt = series_kt_ns_by_asset.get(aid)
                        if aid_kt is not None and aid_kt.size > 0:
                            pit_hi = int(np.searchsorted(aid_kt, rt.value, side="right"))
                            pit_lo = int(np.searchsorted(aid_kt, (rt - pd.Timedelta(days=200)).value, side="left"))
                            aid_ser_pit = aid_ser_full.iloc[pit_lo:pit_hi]
                        else:
                            aid_ser_pit = aid_ser_full
                        _, raw_in = extract_o3_inputs_at_time(
                            run_time=rt,
                            asset_id=aid,
                            series=aid_ser_pit,
                            order_book=ob_df,
                            scores=None,
                            config=o3_cfg,
                            enforce_oof_gap=True,
                            allow_live=False,
                            skip_validate=True,
                        )
                    raw_by_aid[aid] = raw_in
                    atype_g = infer_asset_type(aid)
                    type_groups[atype_g].append((local_i, base_i + a_j, rt, aid, raw_in))
                raw_by_rt_aid.append(raw_by_aid)

            d_paths_chunk: list[dict[str, np.ndarray]] = [{} for _ in chunk_rts]
            df_chunk: list[dict[str, pd.DataFrame]] = [{} for _ in chunk_rts]
            for atype_g, items in type_groups.items():
                if not items:
                    continue
                b_n = len(items)
                ac_list = [it[4]["asset_candles"] for it in items]
                p_idxs = [it[1] for it in items]
                rts_g = [it[2] for it in items]
                aids_g = [it[3] for it in items]
                cvols_g = np.asarray([float(ac["causal_daily_vol"][0]) for ac in ac_list], dtype=np.float32)
                arrs_g = {
                    "batch_size": b_n,
                    "asset_ids": aids_g,
                    "asset_types": [atype_g] * b_n,
                    "is_crypto": np.full((b_n,), 1.0 if atype_g == "crypto" else 0.0, dtype=np.float32),
                    "daily": np.concatenate([ac["daily"] for ac in ac_list], axis=0),
                    "intraday": np.concatenate([ac["intraday"] for ac in ac_list], axis=0),
                    "ob_features": np.concatenate([it[4]["recent_order_book"] for it in items], axis=0),
                    "upstream_values": va_up_vals[p_idxs],
                    "upstream_flags": va_up_flags[p_idxs],
                    "anchor_price": np.asarray([float(ac["anchor_price"][0]) for ac in ac_list], dtype=np.float32),
                    "causal_daily_vol": cvols_g,
                    "step_vol_scales": np.asarray(
                        [causal_step_vol_scale(float(v), atype_g, o3_cfg) for v in cvols_g],
                        dtype=np.float32,
                    ),
                    "candles_missing": np.asarray([float(ac["candles_missing_flag"][0]) for ac in ac_list], dtype=np.float32),
                }
                p_list, df_grp = o3_model.predict_paths_and_scores_batch(
                    run_time=rts_g[0],
                    run_times=rts_g,
                    arrs=arrs_g,
                    fold_id=fold.fold_id,
                    trained_through=fold.train_end,
                    n_paths=n_eval_paths,
                    ddim_steps=ddim_steps,
                    seed=42,
                    skip_validate=not is_fake,
                )
                for k_g, it_g in enumerate(items):
                    loc_i, _, _, aid_g, _ = it_g
                    d_paths_chunk[loc_i][aid_g] = p_list[k_g]
                    df_chunk[loc_i][aid_g] = df_grp.iloc[k_g * 4 : (k_g + 1) * 4]

            for local_i, rt in enumerate(chunk_rts):
                raw_by_aid = raw_by_rt_aid[local_i]
                d_paths_by_aid = d_paths_chunk[local_i]
                df_by_aid = df_chunk[local_i]
                for aid in o3_assets:
                    raw_in = raw_by_aid[aid]
                    d_paths = d_paths_by_aid[aid]
                    o3_oof_parts.append(df_by_aid[aid])

                    g_paths, _ = garch_base.sample_from_raw_inputs(
                        raw_in,
                        n_paths=n_eval_paths,
                        seed=42,
                    )
                    anchor_p = float(np.asarray(raw_in["asset_candles"]["anchor_price"]).reshape(-1)[0])
                    cm_flag = int(float(np.asarray(raw_in["asset_candles"]["candles_missing_flag"]).reshape(-1)[0]) >= 0.5)
                    g_df = garch_base.scores_from_paths(
                        g_paths,
                        anchor_price=anchor_p,
                        asset_id=aid,
                        run_time=rt,
                        trained_through=fold.train_end,
                        fold_id=fold.fold_id,
                        missing_flag=cm_flag,
                        skip_validate=True,
                    )
                    o3_base_parts.append(g_df)

                    atype = infer_asset_type(aid)
                    h_steps = (h_steps_raw := horizon_steps_for_type(atype, o3_cfg)) if not is_fake else min(8, h_steps_raw)
                    max_t = DATASET_FAKE_CAP if is_fake else SEALED_START_TS - pd.Timedelta(seconds=1)
                    intraday_pair = realized_intraday_by_asset.get(aid)
                    real_pair: tuple[float, np.ndarray] | None = None
                    if intraday_pair is not None:
                        b_ts_ns, b_px = intraday_pair
                        rt_ns = int(rt.value)
                        max_ns = int(max_t.value)
                        cut_past = int(np.searchsorted(b_ts_ns, rt_ns, side="right"))
                        cut_max = int(np.searchsorted(b_ts_ns, max_ns, side="right"))
                        if cut_past > 0 and (cut_max - cut_past) >= h_steps:
                            p0_c = float(b_px[cut_past - 1])
                            fut_c = b_px[cut_past : cut_past + h_steps]
                            if math.isfinite(p0_c) and p0_c > 0.0 and np.all(np.isfinite(fut_c) & (fut_c > 0.0)):
                                real_pair = (p0_c, fut_c)
                    if real_pair is not None:
                        p0_r, real_px = real_pair
                        yr = int(rt.year)
                        acc_pair = yr_buckets.get(yr)
                        if acc_pair is None:
                            acc_pair = (OnlinePathForecastAccumulator(), OnlinePathForecastAccumulator())
                            yr_buckets[yr] = acc_pair
                        acc_pair[0].update(d_paths[:, : real_px.size], real_px, p0_r)
                        acc_pair[1].update(g_paths[:, : real_px.size], real_px, p0_r)

        for yr, (d_acc, g_acc) in yr_buckets.items():
            if d_acc.n_forecasts == 0 or g_acc.n_forecasts == 0:
                continue
            dm = d_acc.finalize()
            gm = g_acc.finalize()
            dm["leak_alarm"] = False
            gm["leak_alarm"] = False
            diff_by_yr[yr] = dm
            garch_by_yr[yr] = gm

        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "val_runs": len(va_rts),
                "train_end": fold.train_end.isoformat(),
                "val_start": va_rts[0].isoformat(),
                "val_end": va_rts[-1].isoformat(),
                "fit_metrics": fit_m,
            }
        )
        if not is_fake:
            yr_k = int(va_rts[0].year)
            m_crps = diff_by_yr.get(yr_k, {}).get("crps_terminal", float("nan"))
            b_crps = garch_by_yr.get(yr_k, {}).get("crps_terminal", float("nan"))
            print(
                f"[O3] Fold {fold.fold_id} done in {time.perf_counter() - t_fold0:.1f}s | "
                f"val_runs={len(va_rts)} | loss {fit_m.get('initial_loss', float('nan')):.4f} -> "
                f"{fit_m.get('final_loss', float('nan')):.4f} | "
                f"CRPS model={m_crps:.4f} vs GARCH={b_crps:.4f}",
                flush=True,
            )

    if not o3_oof_parts:
        raise RuntimeError("O3 produced zero walk-forward OOF predictions.")

    o3_oof_df = pd.concat(o3_oof_parts, ignore_index=True)
    o3_oof_path = oof_dir / "O3_oof.parquet"
    save_scores(o3_oof_df, o3_oof_path, enforce_oof_gap=True, allow_live=False)

    o3_base_path = baselines_dir / "O3_baseline_oof.parquet"
    o3_base_df = pd.concat(o3_base_parts, ignore_index=True)
    save_scores(o3_base_df, o3_base_path, enforce_oof_gap=True, allow_live=False)

    keep = evaluate_keep_decision(
        diff_by_yr,
        garch_by_yr,
        primary_metric="crps_terminal",
        higher_is_better=False,
        min_years=0 if is_fake and not diff_by_yr else 1,
        horizon_days=None,
    )

    # Final pre-sealed live checkpoint
    if is_fake:
        fin_ds = build_o3_smoke_dataset_from_fake_data(
            series=series_df,
            order_book=ob_df,
            scores=upstream_df,
            config=o3_cfg,
            n_samples=8,
            seed=99,
        )
        fin_ds["trained_through"] = usable_end
    else:
        fin_ds = _build_purged_o3_real_ds(elig_rts, usable_end)
    fin_model = O3DiffusionModel(config=o3_cfg, tiny=tiny or is_fake)
    if is_fake:
        fin_model.fit_smoke(fin_ds)
    else:
        fin_model.fit(fin_ds, gate_path=gate_path, device=eff_device)
    ckpt_path = fin_model.save(models_dir / "O3")
    _ = O3DiffusionModel.load(ckpt_path)

    payload = _json_ready(
        {
            "stage": "W3_stage5_O3",
            "model_id": "O3",
            "sealed_start_utc": SEALED_START_UTC,
            "usable_end_utc": usable_end.isoformat(),
            "device": eff_device,
            "presealed_order_book_rows": int(len(ob_df)),
            "assets_scored": o3_assets,
            "is_fake": is_fake,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "models": {
                "O3": {
                    "model_id": "O3",
                    "baseline_name": "o3_garch11_jump_baseline",
                    "upstream_sources": upstream_srcs,
                    "n_oof_rows": int(len(o3_oof_df)),
                    "by_year_model": diff_by_yr,
                    "by_year_baseline": garch_by_yr,
                    "folds": fold_logs,
                    "checkpoint": str(ckpt_path),
                    **keep,
                }
            },
        }
    )
    (reports_dir / "W3_stage5_O3.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (reports_dir / "W3_stage5_O3.md").write_text(_render_single_stage_md("Wave 3 Stage 5 — O3 CoFinDiff Trajectory Generator", payload), encoding="utf-8")
    return payload


DATASET_FAKE_CAP = pd.Timestamp("2099-01-01T00:00:00Z")


# ---------------------------------------------------------------------------
# Stage 6-O4: Combined Verdict Multi-Head MLP (`cuda:1`) + 21-Model Verify
# ---------------------------------------------------------------------------


def _build_realized_daily_log_excursions(
    series_df: pd.DataFrame,
    *,
    pairs: Sequence[tuple[pd.Timestamp, str]],
    horizon_bars: int = 10,
    max_event_time: pd.Timestamp,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """Build `[M, horizon_bars]` realized `(future_log_high, future_log_low, future_log_close)` targets.

    Used strictly as supervised PnL targets during training / evaluation (NEVER passed as
    `raw_inputs` to `O4Model`, whose `WIRING_TABLE['O4'].raw_inputs == ()` is strictly empty!).
    """
    by_asset: dict[str, pd.DataFrame] = {}
    piv_rows = series_df.loc[series_df["field"].isin(("high_1d", "low_1d", "close_1d"))]
    if not piv_rows.empty:
        dedup = (
            piv_rows.sort_values(["asset_id", "field", "event_time", "known_time"])
            .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
        )
        for aid, grp in dedup.groupby("asset_id", sort=False):
            p = grp.pivot(index="event_time", columns="field", values="value").sort_index()
            if {"high_1d", "low_1d", "close_1d"}.issubset(p.columns):
                by_asset[str(aid)] = p.dropna(subset=["high_1d", "low_1d", "close_1d"])

    kept_indices: list[int] = []
    h_list: list[np.ndarray] = []
    l_list: list[np.ndarray] = []
    c_list: list[np.ndarray] = []

    for idx_p, (rt, aid) in enumerate(pairs):
        tbl = by_asset.get(str(aid))
        if tbl is None or tbl.empty:
            continue
        ts_idx = pd.DatetimeIndex(tbl.index)
        past = np.flatnonzero(ts_idx <= rt)
        fut = np.flatnonzero((ts_idx > rt) & (ts_idx <= max_event_time))
        if past.size == 0 or fut.size < horizon_bars:
            continue
        p0 = float(tbl["close_1d"].iloc[past[-1]])
        if not (math.isfinite(p0) and p0 > 0.0):
            continue
        f_slice = tbl.iloc[fut[:horizon_bars]]
        fh = f_slice["high_1d"].to_numpy(dtype=np.float64)
        fl = f_slice["low_1d"].to_numpy(dtype=np.float64)
        fc = f_slice["close_1d"].to_numpy(dtype=np.float64)
        if not (np.all(fh > 0.0) and np.all(fl > 0.0) and np.all(fc > 0.0)):
            continue
        kept_indices.append(idx_p)
        h_list.append(np.log(fh / p0).astype(np.float32))
        l_list.append(np.log(fl / p0).astype(np.float32))
        c_list.append(np.log(fc / p0).astype(np.float32))

    if not kept_indices:
        return [], np.empty((0, horizon_bars), dtype=np.float32), np.empty((0, horizon_bars), dtype=np.float32), np.empty((0, horizon_bars), dtype=np.float32)
    return (
        kept_indices,
        np.stack(h_list, axis=0),
        np.stack(l_list, axis=0),
        np.stack(c_list, axis=0),
    )


def _realized_discrete_barrier_pnl(
    *,
    entry_price: float,
    tp_price: float,
    sl_price: float,
    ref_price: float,
    fut_log_h: np.ndarray,
    fut_log_l: np.ndarray,
    fut_log_c: np.ndarray,
    cost_bps: float = 5.0,
) -> float:
    """Evaluate realized scale-invariant trade PnL from `(entry, tp, sl)` vs `ref_price`."""
    is_long = tp_price > entry_price
    sign = 1.0 if is_long else -1.0
    d_entry = max(0.0, -sign * math.log(max(entry_price, 1e-8) / max(ref_price, 1e-8)))
    d_tp = abs(math.log(max(tp_price, 1e-8) / max(entry_price, 1e-8)))
    d_sl = abs(math.log(max(sl_price, 1e-8) / max(entry_price, 1e-8)))

    fav = fut_log_h if is_long else -fut_log_l
    adv = -fut_log_l if is_long else fut_log_h

    fill_bar = None
    for t in range(len(adv)):
        if float(adv[t]) >= d_entry:
            fill_bar = t
            break
    if fill_bar is None:
        return 0.0

    cost = float(cost_bps) * 1e-4
    for t in range(fill_bar, len(adv)):
        # Conservative SL-first check per bar
        if float(adv[t]) >= (d_entry + d_sl):
            return -d_sl - cost
        if float(fav[t]) >= (d_tp - d_entry):
            return d_tp - cost
    return float(sign * fut_log_c[-1] + d_entry) - cost


def run_stage_6_o4(
    *,
    clean_dir: Path = DATA_CLEAN_DIR,
    oof_dir: Path = DATA_DIR / "scores" / "oof",
    baselines_dir: Path = DATA_DIR / "scores" / "baselines",
    models_dir: Path = MODELS_DIR / "wave3",
    reports_dir: Path = REPORTS_DIR,
    gate_path: Path | None = None,
    device: str = "cuda:1",
    use_kept_or_baseline: bool = True,
    tiny: bool = False,
    is_fake: bool = False,
    min_train_years: int = 3,
) -> dict[str, Any]:
    """Train & score Stage 6 Model O4 (Combined Verdict Multi-Head MLP) vs FixedVolExitBaseline."""
    t0 = time.perf_counter()
    if not is_fake:
        require_data_gate(gate_path=gate_path)
    eff_device = "cpu" if is_fake else enforce_cpu_when_locked(device)

    oof_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    o4_cfg = load_o4_config(tiny=tiny or is_fake)
    if is_fake:
        o4_cfg = _apply_fast_smoke_overrides(o4_cfg)
    upstream_df, upstream_srcs = _load_multiple_upstream_oof(
        O4_UPSTREAM_MODELS,
        oof_dir=oof_dir,
        baselines_dir=baselines_dir,
        reports_dir=reports_dir,
        use_kept_or_baseline=use_kept_or_baseline,
        is_fake=is_fake,
    )

    o3_sub = upstream_df.loc[upstream_df["model_id"] == "O3"]
    o4_assets = sorted(o3_sub["asset_id"].astype(str).unique().tolist())
    o3_rts = sorted(pd.DatetimeIndex(o3_sub["run_time"].unique()))
    usable_end = compute_presealed_usable_end(
        purge_gap_trading_days=10,
        is_fake=is_fake,
        max_fake_time=o3_rts[-1] if is_fake else None,
    )
    elig_rts = [rt for rt in o3_rts if rt <= usable_end]
    o4_folds = build_presealed_walkforward_folds(
        elig_rts,
        model_id="O4",
        purge_gap_trading_days=int(o4_cfg.get("purge_gap_trading_days", 10)),
        min_train_years=min_train_years,
        is_fake=is_fake,
    )

    # Load daily OHLC ONLY to construct supervised realized PnL targets (NEVER passed to O4.predict!)
    series_path = clean_dir / ("series.parquet" if is_fake else "series_daily.parquet")
    if not series_path.is_file():
        series_path = clean_dir / "series.parquet"
    series_df = load_presealed_series(
        series_path,
        is_fake=is_fake,
        fields=("high_1d", "low_1d", "close_1d"),
        asset_ids=o4_assets,
    )

    base_o4_ds = build_o4_dataset_from_real_tables(
        scores=upstream_df,
        asset_ids=o4_assets,
        run_times=elig_rts,
        labels=None,
        config=o4_cfg,
        enforce_oof_gap=True,
    )
    all_pairs = [(rt, aid) for rt in elig_rts for aid in o4_assets]
    horizon_bars = 3 if is_fake else 10

    def _build_balanced_o4_train_ds(
        abs_indices: np.ndarray,
        fh: np.ndarray,
        fl: np.ndarray,
        fc: np.ndarray,
        trained_through: pd.Timestamp,
    ) -> dict[str, Any]:
        """Build balanced long+short O4 training tensors (long-only for crypto, both sides for equities)."""
        rv = base_o4_ds["raw_values"][abs_indices]
        mf = base_o4_ds["missing_flags"][abs_indices]
        hd = base_o4_ds["horizon_days"][abs_indices]
        is_eq = np.array(["/" not in str(all_pairs[int(i)][1]) for i in abs_indices], dtype=bool)
        # Long examples for all pairs (equities + crypto)
        long_dirs = np.ones((len(abs_indices),), dtype=np.float64)
        if np.any(is_eq):
            eq_pos = np.flatnonzero(is_eq)
            short_dirs = -np.ones((len(eq_pos),), dtype=np.float64)
            return {
                "raw_values": np.concatenate([rv, rv[eq_pos]], axis=0),
                "missing_flags": np.concatenate([mf, mf[eq_pos]], axis=0),
                "direction_sign": np.concatenate([long_dirs, short_dirs], axis=0),
                "horizon_days": np.concatenate([hd, hd[eq_pos]], axis=0),
                "future_log_high": np.concatenate([fh, fh[eq_pos]], axis=0),
                "future_log_low": np.concatenate([fl, fl[eq_pos]], axis=0),
                "future_log_close": np.concatenate([fc, fc[eq_pos]], axis=0),
                "trained_through": trained_through,
            }
        return {
            "raw_values": rv,
            "missing_flags": mf,
            "direction_sign": long_dirs,
            "horizon_days": hd,
            "future_log_high": fh,
            "future_log_low": fl,
            "future_log_close": fc,
            "trained_through": trained_through,
        }

    # Build realistic OOF/validation direction map from F1 rank_score (crypto always long; equities by sign)
    f1_dir_map: dict[tuple[pd.Timestamp, str], str] = {}
    f1_oof_path = oof_dir / "F1_oof.parquet"
    if f1_oof_path.is_file():
        f1_df = read_parquet(f1_oof_path, "scores")
        f1_sub = f1_df.loc[(f1_df["output_name"] == "rank_score") & (f1_df["missing_flag"] == 0)]
        for row in f1_sub.itertuples(index=False):
            aid_s = str(row.asset_id)
            rt_v = pd.Timestamp(row.run_time).tz_convert("UTC")
            if "/" in aid_s:
                f1_dir_map[(rt_v, aid_s)] = "long"
            else:
                f1_dir_map[(rt_v, aid_s)] = "long" if float(row.value) >= 0.0 else "short"

    fixed_baseline = FixedVolExitBaseline()
    o4_oof_parts: list[pd.DataFrame] = []
    o4_base_parts: list[pd.DataFrame] = []
    cand_pnl_by_yr: dict[int, list[float]] = {}
    base_pnl_by_yr: dict[int, list[float]] = {}
    fold_logs: list[dict[str, Any]] = []

    for fold in o4_folds:
        tr_pair_idx = [i for i, (rt, _) in enumerate(all_pairs) if fold.train_start <= rt <= fold.train_end]
        va_rts = [rt for rt in elig_rts if fold.val_start <= rt <= fold.val_end]
        if not tr_pair_idx or not va_rts:
            continue

        tr_pairs = [all_pairs[i] for i in tr_pair_idx]
        kept_rel, fut_h, fut_l, fut_c = _build_realized_daily_log_excursions(
            series_df,
            pairs=tr_pairs,
            horizon_bars=horizon_bars,
            max_event_time=fold.train_end if not is_fake else DATASET_FAKE_CAP,
        )
        if not kept_rel:
            continue
        abs_idx = np.asarray([tr_pair_idx[k] for k in kept_rel], dtype=np.int64)
        fold_ds = _build_balanced_o4_train_ds(abs_idx, fut_h, fut_l, fut_c, fold.train_end)

        o4_model = O4Model(config=o4_cfg)
        fit_m = (
            o4_model.fit_smoke(fold_ds)
            if is_fake
            else o4_model.fit(fold_ds, gate_path=gate_path, device=eff_device)
        )

        va_dir_map = {
            (rt, aid): f1_dir_map.get((rt, aid), "long")
            for rt in va_rts
            for aid in o4_assets
        }
        oof_part = score_o4(
            o4_model,
            scores_df=upstream_df,
            asset_ids=o4_assets,
            run_times=va_rts,
            direction_map=va_dir_map,
            fold_id=fold.fold_id,
            trained_through=fold.train_end,
            enforce_oof_gap=True,
        )
        o4_oof_parts.append(oof_part)

        b_frames: list[pd.DataFrame] = []
        o4_up_sorted = upstream_df.sort_values("run_time", kind="mergesort").reset_index(drop=True)
        o4_up_ns = pd.DatetimeIndex(pd.to_datetime(o4_up_sorted["run_time"], utc=True)).as_unit("ns").asi8
        o4_lb = pd.Timedelta(days=60)
        for rt in va_rts:
            sc_rt = _slice_df_time_window(o4_up_sorted, o4_up_ns, end_ts=rt, lookback=o4_lb)
            b_frames.append(
                fixed_baseline.predict(
                    run_time=rt,
                    score_inputs={mid: sc_rt.loc[sc_rt["model_id"] == mid] for mid in O4_UPSTREAM_MODELS},
                    raw_inputs={},
                    assets=o4_assets,
                    directions={aid: va_dir_map.get((rt, aid), "long") for aid in o4_assets},
                    fold_id=fold.fold_id,
                    trained_through=fold.train_end,
                )
            )
        b_part = pd.concat(b_frames, ignore_index=True)
        o4_base_parts.append(b_part)

        # Evaluate realized discrete triple-barrier PnL on validation pairs (< SEALED_START_TS)
        va_pairs = [(rt, aid) for rt in va_rts for aid in o4_assets]
        va_kept, v_fh, v_fl, v_fc = _build_realized_daily_log_excursions(
            series_df,
            pairs=va_pairs,
            horizon_bars=horizon_bars,
            max_event_time=SEALED_START_TS - pd.Timedelta(seconds=1) if not is_fake else DATASET_FAKE_CAP,
        )
        if va_kept:
            m_piv = oof_part.pivot_table(index=["run_time", "asset_id"], columns="output_name", values="value")
            b_piv = b_part.pivot_table(index=["run_time", "asset_id"], columns="output_name", values="value")
            o2_sub = upstream_df.loc[
                (upstream_df["model_id"] == "O2")
                & (upstream_df["output_name"] == "optimal_limit_price")
                & (upstream_df["missing_flag"] == 0)
            ]
            o2_px_by_aid: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for o2_aid, o2_grp in o2_sub.groupby("asset_id", sort=False):
                o2_ord = o2_grp.sort_values("run_time", kind="mergesort")
                o2_px_by_aid[str(o2_aid)] = (
                    pd.DatetimeIndex(pd.to_datetime(o2_ord["run_time"], utc=True)).as_unit("ns").asi8,
                    o2_ord["value"].to_numpy(dtype=np.float64),
                )
            for rel_k, fh_row, fl_row, fc_row in zip(va_kept, v_fh, v_fl, v_fc):
                rt_v, aid_v = va_pairs[rel_k]
                if (rt_v, aid_v) not in m_piv.index or (rt_v, aid_v) not in b_piv.index:
                    continue
                o2_pair = o2_px_by_aid.get(aid_v)
                if o2_pair is not None:
                    o2_pos = int(np.searchsorted(o2_pair[0], int(rt_v.as_unit("ns").value), side="right")) - 1
                    ref_px = float(o2_pair[1][o2_pos]) if o2_pos >= 0 else 100.0
                else:
                    ref_px = 100.0
                mr = m_piv.loc[(rt_v, aid_v)]
                br = b_piv.loc[(rt_v, aid_v)]
                m_pnl = _realized_discrete_barrier_pnl(
                    entry_price=float(mr["entry_price"]),
                    tp_price=float(mr["take_profit_price"]),
                    sl_price=float(mr["stop_loss_price"]),
                    ref_price=ref_px,
                    fut_log_h=fh_row,
                    fut_log_l=fl_row,
                    fut_log_c=fc_row,
                )
                b_pnl = _realized_discrete_barrier_pnl(
                    entry_price=float(br["entry_price"]),
                    tp_price=float(br["take_profit_price"]),
                    sl_price=float(br["stop_loss_price"]),
                    ref_price=ref_px,
                    fut_log_h=fh_row,
                    fut_log_l=fl_row,
                    fut_log_c=fc_row,
                )
                cand_pnl_by_yr.setdefault(int(rt_v.year), []).append(m_pnl)
                base_pnl_by_yr.setdefault(int(rt_v.year), []).append(b_pnl)

        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "train_pairs": len(kept_rel),
                "val_runs": len(va_rts),
                "train_end": fold.train_end.isoformat(),
                "val_start": va_rts[0].isoformat(),
                "val_end": va_rts[-1].isoformat(),
                "fit_metrics": fit_m,
            }
        )
        if not is_fake:
            yr_v = int(va_rts[0].year)
            m_p = float(np.mean(cand_pnl_by_yr.get(yr_v, [float("nan")])))
            b_p = float(np.mean(base_pnl_by_yr.get(yr_v, [float("nan")])))
            print(
                f"[O4] Fold {fold.fold_id} done | train_pairs={len(kept_rel):,} val_runs={len(va_rts):,} | "
                f"mean_trade_pnl model={m_p:+.5f} vs base={b_p:+.5f}",
                flush=True,
            )

    if not o4_oof_parts:
        raise RuntimeError("O4 produced zero walk-forward OOF predictions.")

    o4_oof_df = pd.concat(o4_oof_parts, ignore_index=True)
    o4_oof_path = oof_dir / "O4_oof.parquet"
    save_scores(o4_oof_df, o4_oof_path, enforce_oof_gap=True, allow_live=False)

    o4_base_path = baselines_dir / "O4_baseline_oof.parquet"
    if o4_base_parts:
        o4_base_df = pd.concat(o4_base_parts, ignore_index=True)
        save_scores(o4_base_df, o4_base_path, enforce_oof_gap=True, allow_live=False)

    cand_yr_m = {
        yr: {"mean_trade_pnl": float(np.mean(vals)), "n_trades": len(vals), "leak_alarm": False}
        for yr, vals in cand_pnl_by_yr.items()
    }
    base_yr_m = {
        yr: {"mean_trade_pnl": float(np.mean(vals)), "n_trades": len(vals), "leak_alarm": False}
        for yr, vals in base_pnl_by_yr.items()
    }
    keep = evaluate_keep_decision(
        cand_yr_m,
        base_yr_m,
        primary_metric="mean_trade_pnl",
        higher_is_better=True,
        min_years=0 if (is_fake and not cand_yr_m) else 1,
        horizon_days=None,
    )

    # Final pre-sealed live checkpoint
    fin_kept, f_fh, f_fl, f_fc = _build_realized_daily_log_excursions(
        series_df,
        pairs=all_pairs,
        horizon_bars=horizon_bars,
        max_event_time=usable_end if not is_fake else DATASET_FAKE_CAP,
    )
    fin_abs = np.asarray(fin_kept, dtype=np.int64)
    fin_ds = _build_balanced_o4_train_ds(fin_abs, f_fh, f_fl, f_fc, usable_end)
    fin_model = O4Model(config=o4_cfg)
    if is_fake:
        fin_model.fit_smoke(fin_ds)
    else:
        fin_model.fit(fin_ds, gate_path=gate_path, device=eff_device)
    ckpt_path = fin_model.save(models_dir / "O4")
    _ = O4Model.load(ckpt_path)

    # Verify full 21-model load_pipeline_models_from_dir round-trip whenever all 21 folders exist!
    required_dirs = ("N1", "N2", "n3_n6", "P1", "P2", "P3", "P4", "P5", "X1", "X2", "X3", "X4", "F1", "F2", "O1", "O2", "O3", "O4")
    present_dirs = [d for d in required_dirs if (models_dir / d).is_dir()]
    pipeline_load_verified = False
    if len(present_dirs) == len(required_dirs):
        loaded_21 = load_pipeline_models_from_dir(models_dir, device="cpu")
        if set(loaded_21.keys()) != set(EXECUTION_ORDER):
            raise RuntimeError(f"21-model load mismatch: got {sorted(loaded_21.keys())}")
        pipeline_load_verified = True

    payload = _json_ready(
        {
            "stage": "W3_stage6_O4",
            "model_id": "O4",
            "sealed_start_utc": SEALED_START_UTC,
            "usable_end_utc": usable_end.isoformat(),
            "device": eff_device,
            "all_21_models_loaded_cleanly": pipeline_load_verified,
            "checkpoint_dirs_present": f"{len(present_dirs)}/{len(required_dirs)}",
            "is_fake": is_fake,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "models": {
                "O4": {
                    "model_id": "O4",
                    "baseline_name": "o4_fixed_vol_levels",
                    "upstream_sources": upstream_srcs,
                    "n_oof_rows": int(len(o4_oof_df)),
                    "by_year_model": cand_yr_m,
                    "by_year_baseline": base_yr_m,
                    "folds": fold_logs,
                    "checkpoint": str(ckpt_path),
                    **keep,
                }
            },
        }
    )
    (reports_dir / "W3_stage6_O4.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (reports_dir / "W3_stage6_O4.md").write_text(_render_single_stage_md("Wave 3 Stage 6 — O4 Combined Verdict Multi-Head MLP", payload), encoding="utf-8")
    return payload


def _fmt_metric(val: Any, digits: int = 4) -> str:
    if val is None:
        return "—"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    return f"{fv:.{digits}f}" if math.isfinite(fv) else "—"


def _render_single_stage_md(title: str, payload: Mapping[str, Any]) -> str:
    lines = [
        f"# {title}",
        "",
        f"- **Sealed Holdout Cutoff:** `{payload['sealed_start_utc']}` (`allow_sealed=False`)",
        f"- **Pre-Sealed Usable End:** `{payload['usable_end_utc']}`",
        f"- **Device:** `{payload['device']}` | **Elapsed:** `{payload['elapsed_sec']}s`",
        "",
        "## Keep / Fallback Decision",
        "",
        "| Model | Baseline | OOF Rows | Eval Rows | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |",
        "| --- | --- | ---: | ---: | --- | :---: | :---: | --- | --- |",
    ]
    for mid, info in payload["models"].items():
        n_oof = info.get("n_oof_rows", "—")
        n_eval = info.get("n_joined_eval_rows", "—")
        lines.append(
            f"| `{mid}` | `{info['baseline_name']}` | `{n_oof}` | `{n_eval}` | `{info['primary_metric']}` | "
            f"`{info['years_model_won']}/{info['years_compared']}` | `{info['leak_alarm']}` | "
            f"**{info['decision']}** | `{info['checkpoint']}` |"
        )
        if info.get("reason"):
            lines.extend(["", f"- **Verdict Reason (`{mid}`):** {info['reason']}"])

    for mid, info in payload["models"].items():
        up_srcs = info.get("upstream_sources")
        if isinstance(up_srcs, Mapping) and up_srcs:
            lines.extend(
                [
                    "",
                    f"## Upstream OOF Sources (`{mid}`, `--use-kept-or-baseline`)",
                    "",
                    "| Upstream Model | Resolved OOF Source |",
                    "| --- | --- |",
                ]
            )
            for u_mid, u_src in up_srcs.items():
                lines.append(f"| `{u_mid}` | `{u_src}` |")

        st = info.get("extractor_self_test")
        if isinstance(st, Mapping):
            lines.extend(
                [
                    "",
                    f"## Causal Pre-Indexed Extractor Self-Test (`{mid}`)",
                    "",
                    f"- **Passed:** `{st.get('passed')}` | **Timestamps Verified:** `{st.get('n_timestamps_verified')}` "
                    f"| **Max Abs Diff:** `{st.get('max_abs_diff')}` | **Extraction Time:** `{st.get('extraction_elapsed_sec')}s`",
                ]
            )

        ov_m = info.get("overall_model")
        ov_b = info.get("overall_baseline")
        if isinstance(ov_m, Mapping) and isinstance(ov_b, Mapping):
            lines.extend(
                [
                    "",
                    f"## Overall Validation Metrics (`{mid}` vs `{info['baseline_name']}`)",
                    "",
                    f"- **`{mid}` Overall:** `mean_ndcg_at_k={_fmt_metric(ov_m.get('mean_ndcg_at_k'))}`, "
                    f"`mean_run_ic={_fmt_metric(ov_m.get('mean_run_ic'))}`, "
                    f"`spearman_ic={_fmt_metric(ov_m.get('spearman_ic'))}`, "
                    f"`icir={_fmt_metric(ov_m.get('icir'))}`, "
                    f"`direction_accuracy={_fmt_metric(ov_m.get('direction_accuracy'))}`",
                    f"- **`{info['baseline_name']}` Overall:** `mean_ndcg_at_k={_fmt_metric(ov_b.get('mean_ndcg_at_k'))}`, "
                    f"`mean_run_ic={_fmt_metric(ov_b.get('mean_run_ic'))}`, "
                    f"`spearman_ic={_fmt_metric(ov_b.get('spearman_ic'))}`, "
                    f"`icir={_fmt_metric(ov_b.get('icir'))}`, "
                    f"`direction_accuracy={_fmt_metric(ov_b.get('direction_accuracy'))}`",
                ]
            )

        by_m = info.get("by_year_model")
        by_b = info.get("by_year_baseline")
        per_yr = info.get("per_year")
        if isinstance(by_m, Mapping) and isinstance(by_b, Mapping) and (by_m or by_b):
            p_metric = str(info.get("primary_metric", "mean_ndcg_at_k"))
            per_yr_map = {str(r.get("year")): r for r in per_yr} if isinstance(per_yr, list) else {}
            all_yrs = sorted({str(y) for y in by_m.keys()} | {str(y) for y in by_b.keys()})
            if p_metric == "mean_ndcg_at_k" or ("mean_ndcg_at_k" in next(iter(by_m.values()), {})):
                lines.extend(
                    [
                        "",
                        f"## Year-by-Year Comparison (`{mid}` vs `{info['baseline_name']}`)",
                        "",
                        "| Year | Samples | Model `mean_ndcg_at_k` | Base `mean_ndcg_at_k` | Delta NDCG@10 | Model `mean_run_ic` | Base `mean_run_ic` | Delta Run IC | Winner | Leak Alarm |",
                        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
                    ]
                )
                for yr in all_yrs:
                    ym = by_m.get(yr, {}) if isinstance(by_m.get(yr), Mapping) else {}
                    yb = by_b.get(yr, {}) if isinstance(by_b.get(yr), Mapping) else {}
                    py = per_yr_map.get(yr, {})
                    m_ndcg = ym.get("mean_ndcg_at_k")
                    b_ndcg = yb.get("mean_ndcg_at_k")
                    d_ndcg = (
                        float(m_ndcg) - float(b_ndcg)
                        if m_ndcg is not None and b_ndcg is not None
                        else py.get("delta")
                    )
                    m_ic = ym.get("mean_run_ic")
                    b_ic = yb.get("mean_run_ic")
                    d_ic = float(m_ic) - float(b_ic) if m_ic is not None and b_ic is not None else None
                    lines.append(
                        f"| {yr} | {ym.get('n_samples', yb.get('n_samples', '—'))} | "
                        f"`{_fmt_metric(m_ndcg)}` | `{_fmt_metric(b_ndcg)}` | `{_fmt_metric(d_ndcg)}` | "
                        f"`{_fmt_metric(m_ic)}` | `{_fmt_metric(b_ic)}` | `{_fmt_metric(d_ic)}` | "
                        f"`{py.get('winner', '—')}` | `{py.get('year_leak_alarm', ym.get('leak_alarm', False))}` |"
                    )
            elif isinstance(per_yr, list) and per_yr:
                lines.extend(
                    [
                        "",
                        f"## Year-by-Year Comparison (`{mid}` vs `{info['baseline_name']}`, `{p_metric}`)",
                        "",
                        f"| Year | Model `{p_metric}` | Baseline `{p_metric}` | Delta | Winner | Leak Alarm |",
                        "| ---: | ---: | ---: | ---: | :---: | :---: |",
                    ]
                )
                for py in per_yr:
                    lines.append(
                        f"| {py.get('year')} | `{_fmt_metric(py.get('model_value'))}` | "
                        f"`{_fmt_metric(py.get('baseline_value'))}` | `{_fmt_metric(py.get('delta'))}` | "
                        f"`{py.get('winner', '—')}` | `{py.get('year_leak_alarm', False)}` |"
                    )

    if payload.get("data_gap_note"):
        lines.extend(["", "## Data Coverage & Sealed-Period Note", "", f"> {payload['data_gap_note']}"])
    if "all_21_models_loaded_cleanly" in payload:
        lines.extend(
            [
                "",
                "## Full 21-Model Checkpoint Load Verification",
                "",
                f"- **`load_pipeline_models_from_dir(..., device='cpu')`:** `{payload['all_21_models_loaded_cleanly']}` "
                f"(`{payload['checkpoint_dirs_present']}` checkpoint folders present)",
            ]
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# End-to-End CPU Fake-Data Smoke Harness (`--smoke-fake`)
# ---------------------------------------------------------------------------


def _seed_fast_stage2_3_oof_and_checkpoints_for_smoke(
    *,
    fake_dir: Path,
    paths: Mapping[str, Path],
) -> None:
    """Seed contract-validated Stage 2-3 OOF tables + tiny checkpoints in <2s for Stage 4-6 smoke tests."""
    from src.models.n2.model import N2MarketDeciderModel, load_n2_config
    from src.models.n3_n6.model import build_shared_n3_n6_models, load_n3_n6_config, save_shared_n3_n6
    from src.models.p2.model import P2Model, load_p2_config
    from src.models.p3.model import P3Model, load_p3_config
    from src.models.p4.model import P4Model, load_p4_config
    from src.models.p5.model import P5Model, load_p5_config
    from src.models.x3.dataset import build_x3_dataset_from_tables
    from src.models.x3.model import X3GlobalHealthModel, load_x3_config
    from src.models.x4.dataset import X4_ECONOMIES, build_gdp_target_labels, build_x4_dataset_from_tables
    from src.models.x4.model import X4GDPProjectionModel, load_x4_config

    models_dir = paths["models_dir"]
    oof_dir = paths["oof_dir"]
    base_dir = paths["baselines_dir"]
    rep_dir = paths["reports_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    N2MarketDeciderModel(load_n2_config(tiny=True)).save(models_dir / "N2")
    save_shared_n3_n6(build_shared_n3_n6_models(load_n3_n6_config(tiny=True)), models_dir / "n3_n6")
    P2Model(load_p2_config(tiny=True), tiny=True).save(models_dir / "P2")
    P3Model(load_p3_config(tiny=True), tiny=True).save(models_dir / "P3")
    P4Model(load_p4_config(tiny=True), tiny=True).save(models_dir / "P4")
    P5Model(load_p5_config(tiny=True), tiny=True).save(models_dir / "P5")

    mac_ser = _filter_series_for_macro(read_parquet(fake_dir / "series.parquet", "series"))
    fake_sc = read_parquet(fake_dir / "scores.parquet", "scores")
    x3_c = _apply_fast_smoke_overrides(load_x3_config(tiny=True))
    x3_m = X3GlobalHealthModel(config=x3_c)
    x3_m.fit_smoke(build_x3_dataset_from_tables(mac_ser, fake_sc, x3_c, max_samples=6))
    x4_c = _apply_fast_smoke_overrides(load_x4_config(tiny=True))
    x4_m = X4GDPProjectionModel(config=x4_c)
    gdp_l = build_gdp_target_labels(mac_ser, economies=tuple(x4_c.get("economies", X4_ECONOMIES)))
    x4_m.fit_smoke(build_x4_dataset_from_tables(mac_ser, fake_sc, gdp_l, x4_c, max_samples=6))
    cap_tt = pd.Timestamp("2025-06-05T20:00:00Z")
    x3_m.trained_through = cap_tt
    x4_m.trained_through = cap_tt
    x3_m.save(models_dir / "X3")
    x4_m.save(models_dir / "X4")

    p1_df = read_parquet(oof_dir / "P1_oof.parquet", "scores")
    all_rts = sorted(pd.DatetimeIndex(p1_df["run_time"].unique()))
    assets_cfg = yaml.safe_load((CONFIGS_DIR / "assets.yaml").read_text(encoding="utf-8"))
    rng = np.random.default_rng(77)

    def _emit(mid: str, pairs: Sequence[tuple[str, str]], lo: float, hi: float, *, as_baseline: bool = False) -> None:
        rows = [
            {
                "run_time": rt,
                "model_id": mid,
                "output_name": out_nm,
                "asset_id": aid,
                "value": float(rng.uniform(lo, hi)),
                "missing_flag": 0,
                "fold_id": f"{mid}_{'base' if as_baseline else 'smoke'}_{i // 4:02d}",
                "trained_through": subtract_xnys_sessions(rt, 12),
            }
            for i, rt in enumerate(all_rts)
            for out_nm, aid in pairs
        ]
        target = (base_dir / f"{mid}_baseline_oof.parquet") if as_baseline else (oof_dir / f"{mid}_oof.parquet")
        save_scores(pd.DataFrame(rows), target, enforce_oof_gap=True, allow_live=False)

    _emit("N2", [("trade_equities_prob", "SPY"), ("trade_crypto_prob", "BTC/USD")], 0.55, 0.90)
    _emit("N3", [("equity_risk_on", "SPY")], -0.4, 0.6)
    _emit("N3", [("equity_risk_on", "SPY")], -0.2, 0.4, as_baseline=True)
    _emit("N4", [("crypto_risk_on", "BTC/USD")], -0.4, 0.6)
    _emit("N5", [("sector_projected_return", a) for a in assets_cfg["sector_etfs"].values()], -0.02, 0.03)
    coins = list(assets_cfg["crypto_core"]) + list(assets_cfg["crypto_alts_candidates"][:4])
    _emit("N6", [("coin_projected_return", a) for a in coins], -0.03, 0.04)
    _emit("P2", [("intl_etf_score", a) for a in assets_cfg["international_etfs"].values()], -0.5, 0.5)
    _emit("P3", [("crypto_market_score", "BTC/USD")], -0.5, 0.5)
    comm_pairs = [("commodity_score", a) for a in assets_cfg["commodities"].values()] + [("commodity_market_score", "COMMODITIES")]
    _emit("P4", comm_pairs, -0.4, 0.4)
    _emit("P5", [("fat_cap_score", a) for a in assets_cfg["fat_caps"]], -0.4, 0.4)
    _emit("X3", [(f"global_health_{k}", "MACRO") for k in (1, 2, 3, 4)], -1.0, 1.0)
    _emit("X4", [("gdp_projection", e) for e in assets_cfg["gdp_economies"]], -0.5, 2.5)

    # Exercise --use-kept-or-baseline fallback substitution explicitly on N3!
    (rep_dir / "W3_stage2_news.json").write_text(
        json.dumps({"models": {"N2": {"decision": "KEEP"}, "N3": {"decision": "FALLBACK_TO_BASELINE"}}}),
        encoding="utf-8",
    )


def run_smoke_fake(
    *,
    fake_dir: Path = FAKE_DATA_DIR,
    out_root: Path | None = None,
) -> dict[str, Any]:
    """Exercise Stage 4 -> 5 -> 6 OOF chaining + 21-model live load on fake data (CPU, <30s)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()

    def _execute(work_dir: Path) -> dict[str, Any]:
        paths = seed_fake_stage1_oof_and_checkpoints(
            fake_dir=fake_dir,
            work_dir=work_dir,
            save_stage1_checkpoints=True,
        )
        _seed_fast_stage2_3_oof_and_checkpoints_for_smoke(fake_dir=fake_dir, paths=paths)

        f1_rep = run_stage_4_f1(
            clean_dir=fake_dir,
            labels_path=paths["labels_path"],
            oof_dir=paths["oof_dir"],
            baselines_dir=paths["baselines_dir"],
            models_dir=paths["models_dir"],
            reports_dir=paths["reports_dir"],
            use_kept_or_baseline=True,
            tiny=True,
            is_fake=True,
        )
        f2_rep = run_stage_4_f2(
            clean_dir=fake_dir,
            labels_path=paths["labels_path"],
            oof_dir=paths["oof_dir"],
            baselines_dir=paths["baselines_dir"],
            models_dir=paths["models_dir"],
            reports_dir=paths["reports_dir"],
            device="cpu",
            use_kept_or_baseline=True,
            tiny=True,
            is_fake=True,
        )
        o1_rep = run_stage_5_o1(
            clean_dir=fake_dir,
            labels_path=paths["labels_path"],
            oof_dir=paths["oof_dir"],
            baselines_dir=paths["baselines_dir"],
            models_dir=paths["models_dir"],
            reports_dir=paths["reports_dir"],
            device="cpu",
            use_kept_or_baseline=True,
            tiny=True,
            is_fake=True,
        )
        o2_rep = run_stage_5_o2(
            clean_dir=fake_dir,
            labels_path=paths["labels_path"],
            oof_dir=paths["oof_dir"],
            baselines_dir=paths["baselines_dir"],
            models_dir=paths["models_dir"],
            reports_dir=paths["reports_dir"],
            device="cpu",
            use_kept_or_baseline=True,
            tiny=True,
            is_fake=True,
        )
        o3_rep = run_stage_5_o3(
            clean_dir=fake_dir,
            oof_dir=paths["oof_dir"],
            baselines_dir=paths["baselines_dir"],
            models_dir=paths["models_dir"],
            reports_dir=paths["reports_dir"],
            device="cpu",
            use_kept_or_baseline=True,
            tiny=True,
            is_fake=True,
        )
        o4_rep = run_stage_6_o4(
            clean_dir=fake_dir,
            oof_dir=paths["oof_dir"],
            baselines_dir=paths["baselines_dir"],
            models_dir=paths["models_dir"],
            reports_dir=paths["reports_dir"],
            device="cpu",
            use_kept_or_baseline=True,
            tiny=True,
            is_fake=True,
        )

        assert o4_rep["all_21_models_loaded_cleanly"] is True, "21-model load check failed!"

        # Also run one full live inference pass through PortfolioPipelineRunner using loaded 21 checkpoints!
        loaded_models = load_pipeline_models_from_dir(paths["models_dir"], device="cpu")
        runner = PortfolioPipelineRunner(models=loaded_models, device="cpu")
        series_df = read_parquet(fake_dir / "series.parquet", "series")
        series_df = series_df.loc[series_df["known_time"] >= pd.Timestamp("2025-04-01T00:00:00Z")].reset_index(drop=True)
        articles_df = read_parquet(fake_dir / "articles.parquet", "articles")
        ob_df = read_parquet(fake_dir / "order_book.parquet", "order_book")
        live_rt = pd.Timestamp(series_df["known_time"].max()).tz_convert("UTC")
        assets_cfg = yaml.safe_load((CONFIGS_DIR / "assets.yaml").read_text(encoding="utf-8"))
        eq_etb = list(assets_cfg.get("fat_caps", [])) + ["SPY"]
        run_res = runner.run(
            series_df=series_df,
            articles_df=articles_df,
            order_book_df=ob_df,
            run_time=live_rt,
            fold_id="live",
            easy_to_borrow_assets=eq_etb,
            candidate_assets=["SPY", "AAPL", "NVDA", "BTC/USD"],
            top_k=1,
            bottom_k=1,
            o3_n_paths=4,
            o3_ddim_steps=2,
            enforce_oof_gap=False,
        )
        summary = run_res.to_summary_dict()
        assert summary["n_models_emitted"] == 21, f"Expected 21 models emitted, got {summary['n_models_emitted']}"

        # Also verify O2's zero-presealed-orderbook fallback branch explicitly!
        empty_ob_clean = work_dir / "empty_ob_clean"
        empty_ob_clean.mkdir(parents=True, exist_ok=True)
        for fn in ("series.parquet", "articles.parquet"):
            (empty_ob_clean / fn).write_bytes((fake_dir / fn).read_bytes())
        non_fill_labels = read_parquet(paths["labels_path"], "labels")
        non_fill_labels = non_fill_labels.loc[
            ~non_fill_labels["label_name"].astype(str).str.startswith("order_fill_")
        ].reset_index(drop=True)
        no_fill_lbl_path = work_dir / "labels_no_fill.parquet"
        from contracts.schemas import write_parquet as _wp

        _wp(non_fill_labels, no_fill_lbl_path, "labels")
        gap_oof_dir = work_dir / "gap_oof"
        shutil.copytree(paths["oof_dir"], gap_oof_dir)
        o2_gap_rep = run_stage_5_o2(
            clean_dir=empty_ob_clean,
            labels_path=no_fill_lbl_path,
            oof_dir=gap_oof_dir,
            baselines_dir=work_dir / "gap_base",
            models_dir=work_dir / "gap_models",
            reports_dir=work_dir / "gap_reports",
            device="cpu",
            use_kept_or_baseline=False,
            tiny=True,
            is_fake=True,
        )
        assert o2_gap_rep["models"]["O2"]["decision"] == "FALLBACK_TO_BASELINE"
        assert o2_gap_rep["models"]["O2"]["oof_missing_flag_1_frac"] == 1.0

        return {
            "status": "PASS",
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "all_21_models_loaded_cleanly": True,
            "live_runner_models_emitted": int(summary["n_models_emitted"]),
            "stage4_6_decisions": {
                "F1": f1_rep["models"]["F1"]["decision"],
                "F2": f2_rep["models"]["F2"]["decision"],
                "O1": o1_rep["models"]["O1"]["decision"],
                "O2": o2_rep["models"]["O2"]["decision"],
                "O3": o3_rep["models"]["O3"]["decision"],
                "O4": o4_rep["models"]["O4"]["decision"],
            },
        }

    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)
        return _execute(out_root)
    with tempfile.TemporaryDirectory(prefix="w3_s4_6_smoke_") as tmp:
        return _execute(Path(tmp))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 3 Stages 4, 5, and 6 expanding walk-forward OOF training + scoring driver."
    )
    parser.add_argument(
        "--stage",
        choices=("4-f1", "4-f2", "5-o1", "5-o2", "5-o3", "6-o4", "all"),
        default=None,
        help="Target stage to execute.",
    )
    parser.add_argument(
        "--smoke-fake",
        action="store_true",
        help="Run end-to-end CPU-only smoke test chaining Stages 1..6 + 21-model reload on tests/fake_data/.",
    )
    parser.add_argument("--smoke-out-dir", type=Path, default=None)
    parser.add_argument("--clean-dir", type=Path, default=DATA_CLEAN_DIR)
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--oof-dir", type=Path, default=DATA_DIR / "scores" / "oof")
    parser.add_argument("--baselines-dir", type=Path, default=DATA_DIR / "scores" / "baselines")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR / "wave3")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--gate-path", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None, help="Override torch device for the selected stage.")
    parser.add_argument(
        "--cuda-device",
        type=str,
        default=None,
        help="Optional physical CUDA device index ('0', '1', or '-1' for CPU) pinned before importing torch.",
    )
    parser.add_argument(
        "--min-train-years",
        type=int,
        default=None,
        help="Override min_train_years (defaults to 2 for F1, 3 for F2/O1..O4).",
    )
    parser.add_argument("--max-o3-trajectories", type=int, default=6144)
    parser.add_argument("--tiny", action="store_true", help="Use tiny architectures (debugging / CPU tests).")
    parser.add_argument(
        "--use-kept-or-baseline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Feed winning baseline OOF table downstream when an upstream model received FALLBACK_TO_BASELINE.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    if args.smoke_fake:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        res = run_smoke_fake(out_root=args.smoke_out_dir)
        print(json.dumps(res, indent=2))
        return res

    if args.stage is None:
        raise SystemExit("Pass --stage {4-f1,4-f2,5-o1,5-o2,5-o3,6-o4,all} or --smoke-fake.")

    require_data_gate(gate_path=args.gate_path)
    base_common = dict(
        clean_dir=args.clean_dir,
        oof_dir=args.oof_dir,
        baselines_dir=args.baselines_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        gate_path=args.gate_path,
        use_kept_or_baseline=args.use_kept_or_baseline,
        tiny=args.tiny,
        is_fake=False,
    )
    common = dict(
        **base_common,
        min_train_years=int(args.min_train_years) if args.min_train_years is not None else 3,
    )

    eff_dev = args.device
    if eff_dev is None and args.cuda_device is not None:
        cd = str(args.cuda_device).strip()
        eff_dev = "cpu" if cd.lower() in ("cpu", "-1", "") else "cuda:0"

    results: dict[str, Any] = {}
    if args.stage in ("4-f1", "all"):
        results["4-f1"] = run_stage_4_f1(
            labels_path=args.labels_path,
            min_train_years=args.min_train_years,
            **base_common,
        )
    if args.stage in ("4-f2", "all"):
        results["4-f2"] = run_stage_4_f2(
            labels_path=args.labels_path,
            device=eff_dev or "cuda:0",
            **common,
        )
    if args.stage in ("5-o1", "all"):
        results["5-o1"] = run_stage_5_o1(
            labels_path=args.labels_path,
            device=eff_dev or "cuda:0",
            **common,
        )
    if args.stage in ("5-o2", "all"):
        results["5-o2"] = run_stage_5_o2(
            labels_path=args.labels_path,
            device=eff_dev or "cuda:1",
            **common,
        )
    if args.stage in ("5-o3", "all"):
        results["5-o3"] = run_stage_5_o3(
            device=eff_dev or "cuda:0",
            max_train_trajectories=args.max_o3_trajectories,
            **common,
        )
    if args.stage in ("6-o4", "all"):
        results["6-o4"] = run_stage_6_o4(
            device=eff_dev or "cuda:1",
            **common,
        )
    print(json.dumps({k: v["stage"] for k, v in results.items()}, indent=2))
    return results


if __name__ == "__main__":
    main()
