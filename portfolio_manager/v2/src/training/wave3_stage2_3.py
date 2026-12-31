"""Wave 3 Stage 2 & Stage 3 expanding walk-forward OOF training + scoring driver.

Provides two independent GPU/CPU execution lanes that can run in parallel as soon as
Stage 1 (`N1` on `cuda:0` and `P1, X1, X2` on `cuda:1`) finishes and is audited:

1. ``--lane news`` (`cuda:0` RTX 5070 12GB):
   - ``N2`` (Market decider) expanding walk-forward OOF on ``N1_oof.parquet`` -> ``N2_oof.parquet``
     + comparison vs ``N2_baseline_oof.parquet`` (``AlwaysBothDeciderBaseline``, Brier / log-loss)
     + final pre-sealed live checkpoint ``models/wave3/N2/``.
   - ``N3, N4, N5, N6`` (Shared 4-bit NF4 LLM + 4 LoRA adapters):
     loads ONE shared ``HF4BitLoRABackbone`` (``device_map={"": 0}`` so weights stay strictly on
     the visible card) and resets ONLY the small LoRA adapter + task head weights per fold;
     streams mini-batches with gradient accumulation so 8B 4-bit forward passes never OOM;
     runs the ``docs/PLAN.md`` pretrained-cutoff memorization check (redacted company/ticker &
     date prompts vs unredacted on a validation fold); emits ``{N3,N4,N5,N6}_oof.parquet``;
     compares year-by-year vs ``{N3..N6}_baseline_oof.parquet`` (``LexiconSentimentBaseline``);
     saves final pre-sealed ``models/wave3/n3_n6/`` and writes ``reports/W3_stage2_news.{md,json}``.

2. ``--lane trackers-macro`` (`cuda:1` RTX 5060 8GB + CPU):
   - ``P2 -> P3 -> P4 -> P5 -> X3 -> X4`` chained expanding walk-forward OOF training + scoring
     strictly on upstream OOF scores with a 10-XNYS-session purge gap and strict
     ``< 2026-06-28T00:00:00Z`` DuckDB pushdown.
   - Logs ``P4`` MoE expert utilization frequencies and ``X3`` ``world_industrial_production``
     direction-anchoring correlations per fold & final checkpoint.
   - Compares ``P2..P5`` against ``CatBoostTrackerBaseline`` and ``X4`` against a causal
     trailing-mean GDP baseline year-by-year, saves ``models/wave3/{P2,P3,P4,P5,X3,X4}/``,
     and writes ``reports/W3_stage2_3_trackers_macro.{md,json}``.

3. ``--smoke-fake`` (strictly CPU-only, ``CUDA_VISIBLE_DEVICES=""``):
   - Exercises both lanes end-to-end on ``tests/fake_data/`` in an isolated temporary directory,
     verifying OOF purge gaps, schema invariants, scorecard generation, and checkpoint reloads.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_V2_ROOT = str(Path(__file__).resolve().parents[2])
if _V2_ROOT not in sys.path:
    sys.path.insert(0, _V2_ROOT)


def _pre_pin_cuda_from_argv(argv: Sequence[str] | None = None) -> None:
    """Pin CUDA_VISIBLE_DEVICES from --cuda-device / --smoke-fake before importing torch."""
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


if __name__ == "__main__":
    _pre_pin_cuda_from_argv()

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from contracts.calendar import count_xnys_sessions_between, subtract_xnys_sessions
from contracts.folds import ExpandingWalkForwardSplitter, SealedPeriodError, WalkForwardFold
from contracts.schemas import (
    LABELS_COLUMNS,
    SCORES_COLUMNS,
    coerce_utc_timestamps,
    read_parquet,
    write_parquet,
)
from contracts.validators import _to_utc_ts, validate_labels
from contracts.wiring import WIRING_TABLE
from src.baselines.benchmarks import AlwaysBothDeciderBaseline, LexiconSentimentBaseline
from src.baselines.catboost_trackers import build_tracker_baseline, build_tracker_dataset_from_tables
from src.baselines.scoring import (
    SCORE_KEY_COLUMNS,
    aggregate_scores,
    compute_metrics_bundle,
    compute_yearly_metrics,
    evaluate_keep_decision,
    save_scores,
    score_tracker_predictions,
    validate_oof_scores,
)
from src.labels.barrier_labels import build_barrier_labels
from src.labels.fill_labels import build_fill_labels
from src.labels.price_labels import build_price_labels
from src.lock import enforce_cpu_when_locked, require_data_gate
from src.models.n2.dataset import (
    align_articles_and_n1_scores,
    build_decider_labels,
)
from src.models.n2.model import N2MarketDeciderModel, load_n2_config
from src.models.n2.score import score_n2
from src.models.n3_n6.dataset import (
    collate_packed_samples,
    filter_market_articles,
    get_flat_macro_fields,
    pack_sample_for_llm,
    resolve_decider_threshold,
    resolve_model_assets,
)
from src.models.n3_n6.model import (
    NewsTaskAdapterHead,
    _BaseNewsLoRAModel,
    _fit_causal_inner_val_shrinkage,
    _fit_target_scaler_and_winsorize,
    _masked_huber_loss,
    _masked_mse_loss,
    _split_purged_inner_train_val,
    build_shared_n3_n6_models,
    load_n3_n6_config,
    load_shared_n3_n6,
    save_shared_n3_n6,
)
from src.models.p2.dataset import _slice_dataset_indices as slice_p2_dataset
from src.models.p2.dataset import build_p2_batch_from_tables, load_p2_config
from src.models.p2.model import P2Model
from src.models.p2.score import score_p2
from src.models.p3.dataset import _slice_dataset_indices as slice_p3_dataset
from src.models.p3.dataset import build_p3_batch_from_tables, load_p3_config
from src.models.p3.model import P3Model
from src.models.p3.score import score_p3
from src.models.p4.dataset import build_p4_batch_from_tables, load_p4_config, slice_p4_dataset
from src.models.p4.model import P4Model
from src.models.p4.score import score_p4
from src.models.p5.dataset import build_p5_batch_from_tables, load_p5_config, slice_p5_dataset
from src.models.p5.model import P5Model
from src.models.p5.score import score_p5
from src.models.x3.dataset import build_x3_dataset_from_tables
from src.models.x3.model import X3GlobalHealthModel, load_x3_config
from src.models.x3.score import score_x3
from src.models.x4.dataset import X4_ECONOMIES, build_gdp_target_labels, build_x4_dataset_from_tables
from src.models.x4.model import X4GDPProjectionModel, load_x4_config
from src.models.x4.score import score_x4
from src.paths import DATA_CLEAN_DIR, DATA_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR, MODELS_DIR, REPORTS_DIR

SEALED_START_UTC = "2026-06-28T00:00:00Z"
N3_N6_IDS: tuple[str, ...] = ("N3", "N4", "N5", "N6")
NEWS_LANE_MODELS: tuple[str, ...] = ("N2", "N3", "N4", "N5", "N6")
TRACKERS_MACRO_LANE_MODELS: tuple[str, ...] = ("P2", "P3", "P4", "P5", "X3", "X4")
SEALED_START_TS = pd.Timestamp(SEALED_START_UTC)
DATASET_UPPER_BOUND_TS = pd.Timestamp("2026-12-28T00:00:00Z")
PRETRAIN_CUTOFF_TS = pd.Timestamp("2024-12-31T23:59:59Z")


def _parse_lane_models(
    models_arg: str | Sequence[str] | None,
    lane_models: Sequence[str],
    *,
    allow_other_lane: bool = False,
) -> tuple[set[str], bool]:
    """Parse optional comma-separated `--models` argument for a specific execution lane."""
    lane_set = {str(m).upper() for m in lane_models}
    if models_arg is None:
        return set(lane_set), False
    if isinstance(models_arg, str):
        tokens = [tok.strip().upper() for tok in models_arg.split(",") if tok.strip()]
    else:
        tokens = [str(tok).strip().upper() for tok in models_arg if str(tok).strip()]
    if not tokens:
        return set(lane_set), False
    all_valid = set(NEWS_LANE_MODELS) | set(TRACKERS_MACRO_LANE_MODELS)
    valid_pool = all_valid if allow_other_lane else lane_set
    unknown = sorted(set(tokens) - valid_pool)
    if unknown:
        raise ValueError(
            f"Unsupported model ID(s) {unknown} for lane models {list(lane_models)}."
        )
    return set(tokens) & lane_set, True


def _resolve_lane_device(
    lane: str,
    *,
    device_arg: str | None = None,
    cuda_device_arg: str | None = None,
) -> str:
    """Resolve PyTorch device respecting `--device`, `--cuda-device`, and `CUDA_VISIBLE_DEVICES`."""
    env_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env_cvd is not None and env_cvd.strip() in ("", "-1"):
        return "cpu"

    if device_arg is not None and str(device_arg).strip():
        raw = str(device_arg).strip()
    elif cuda_device_arg is not None and str(cuda_device_arg).strip():
        cd = str(cuda_device_arg).strip()
        if cd.lower() in ("cpu", "-1"):
            return "cpu"
        raw = cd if cd.lower().startswith("cuda") else f"cuda:{cd}"
    else:
        raw = "cuda:0" if lane == "news" else "cuda:1"

    if raw.lower().startswith("cuda"):
        if env_cvd is not None:
            vis_cards = [tok.strip() for tok in env_cvd.split(",") if tok.strip() and tok.strip() != "-1"]
            if len(vis_cards) == 1:
                return "cuda:0"
        if torch.cuda.is_available() and torch.cuda.device_count() == 1:
            return "cuda:0"
    return raw


# ---------------------------------------------------------------------------
# Pre-sealed DuckDB loaders & walk-forward fold utilities
# ---------------------------------------------------------------------------


def assert_strictly_presealed(
    df: pd.DataFrame,
    time_cols: Sequence[str],
    *,
    table_name: str,
    sealed_start: pd.Timestamp = SEALED_START_TS,
) -> None:
    """Raise SealedPeriodError if any row touches or crosses sealed_start."""
    if df.empty:
        return
    for col in time_cols:
        if col not in df.columns:
            continue
        ts = pd.to_datetime(df[col], utc=True)
        mx = ts.max()
        if pd.notna(mx) and mx >= sealed_start:
            raise SealedPeriodError(
                f"[{table_name}] Sealed holdout violation on '{col}': max={mx.isoformat()} >= {sealed_start.isoformat()}"
            )


def load_presealed_articles(
    path: Path,
    *,
    is_fake: bool = False,
    sealed_start: pd.Timestamp = SEALED_START_TS,
) -> pd.DataFrame:
    """Load articles Parquet with strict `< sealed_start` DuckDB filter on real data."""
    if is_fake:
        return read_parquet(path, "articles")
    con = duckdb.connect()
    try:
        df = con.execute(
            "SELECT article_id, published_time, known_time, symbols, headline, body, source "
            "FROM read_parquet(?) "
            "WHERE known_time < ? AND published_time < ?",
            [str(path), sealed_start.to_pydatetime(), sealed_start.to_pydatetime()],
        ).df()
    finally:
        con.close()
    df = coerce_utc_timestamps(df, ("published_time", "known_time"))
    assert_strictly_presealed(df, ("published_time", "known_time"), table_name="articles", sealed_start=sealed_start)
    return df.sort_values("known_time", kind="mergesort").reset_index(drop=True)


def load_presealed_series(
    path: Path,
    *,
    is_fake: bool = False,
    sealed_start: pd.Timestamp = SEALED_START_TS,
    fields: Sequence[str] | None = None,
    asset_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load series Parquet with strict `< sealed_start` DuckDB pushdown on real data."""
    if is_fake:
        df = read_parquet(path, "series")
        if fields is not None:
            df = df.loc[df["field"].isin(list(fields))].copy()
        if asset_ids is not None:
            df = df.loc[df["asset_id"].isin(list(asset_ids))].copy()
        return df.sort_values("known_time", kind="mergesort").reset_index(drop=True)

    clauses = ["known_time < ?", "event_time < ?"]
    params: list[Any] = [str(path), sealed_start.to_pydatetime(), sealed_start.to_pydatetime()]
    if fields is not None:
        placeholders = ", ".join(["?"] * len(fields))
        clauses.append(f"field IN ({placeholders})")
        params.extend(str(f) for f in fields)
    if asset_ids is not None:
        placeholders = ", ".join(["?"] * len(asset_ids))
        clauses.append(f"asset_id IN ({placeholders})")
        params.extend(str(a) for a in asset_ids)
    where_sql = " AND ".join(clauses)
    con = duckdb.connect()
    try:
        df = con.execute(
            f"SELECT asset_id, event_time, known_time, field, value, source "
            f"FROM read_parquet(?) WHERE {where_sql}",
            params,
        ).df()
    finally:
        con.close()
    df = coerce_utc_timestamps(df, ("event_time", "known_time"))
    assert_strictly_presealed(df, ("event_time", "known_time"), table_name="series", sealed_start=sealed_start)
    return df.sort_values("known_time", kind="mergesort").reset_index(drop=True)


def load_presealed_labels(
    path: Path,
    *,
    is_fake: bool = False,
    sealed_start: pd.Timestamp = SEALED_START_TS,
    label_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load labels Parquet requiring BOTH `run_time < sealed_start` AND `label_end_time < sealed_start`."""
    if is_fake:
        df = read_parquet(path, "labels")
        if label_names is not None:
            df = df.loc[df["label_name"].isin(list(label_names))].copy()
        return df.sort_values("run_time", kind="mergesort").reset_index(drop=True)

    clauses = ["run_time < ?", "label_end_time < ?"]
    params: list[Any] = [str(path), sealed_start.to_pydatetime(), sealed_start.to_pydatetime()]
    if label_names is not None:
        placeholders = ", ".join(["?"] * len(label_names))
        clauses.append(f"label_name IN ({placeholders})")
        params.extend(str(n) for n in label_names)
    where_sql = " AND ".join(clauses)
    con = duckdb.connect()
    try:
        df = con.execute(
            f"SELECT asset_id, run_time, label_name, value, label_end_time "
            f"FROM read_parquet(?) WHERE {where_sql}",
            params,
        ).df()
    finally:
        con.close()
    df = coerce_utc_timestamps(df, ("run_time", "label_end_time"))
    assert_strictly_presealed(df, ("run_time", "label_end_time"), table_name="labels", sealed_start=sealed_start)
    return df.sort_values("run_time", kind="mergesort").reset_index(drop=True)


def load_presealed_oof_scores(
    path: Path,
    *,
    is_fake: bool = False,
    sealed_start: pd.Timestamp = SEALED_START_TS,
    enforce_oof_gap: bool = True,
) -> pd.DataFrame:
    """Load and validate an upstream OOF score Parquet table strictly `< sealed_start`."""
    if not path.is_file():
        raise FileNotFoundError(f"Required upstream OOF score file not found: {path}")
    if is_fake:
        df = read_parquet(path, "scores")
    else:
        con = duckdb.connect()
        try:
            df = con.execute(
                "SELECT run_time, model_id, output_name, asset_id, value, missing_flag, fold_id, trained_through "
                "FROM read_parquet(?) "
                "WHERE run_time < ? AND trained_through < ?",
                [str(path), sealed_start.to_pydatetime(), sealed_start.to_pydatetime()],
            ).df()
        finally:
            con.close()
        df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
        df["value"] = df["value"].astype("float64")
        df["missing_flag"] = df["missing_flag"].astype("int8")
        assert_strictly_presealed(
            df,
            ("run_time", "trained_through"),
            table_name=f"scores:{path.name}",
            sealed_start=sealed_start,
        )
    validate_oof_scores(df, enforce_oof_gap=enforce_oof_gap, allow_live=False)
    return df.sort_values(list(SCORE_KEY_COLUMNS), kind="mergesort").reset_index(drop=True)


def collect_keep_decisions(reports_dir: Path) -> dict[str, str]:
    """Scan existing Wave 3 stage scorecard JSON files for KEEP / FALLBACK_TO_BASELINE verdicts."""
    decisions: dict[str, str] = {}
    if not reports_dir.is_dir():
        return decisions
    for fp in sorted(reports_dir.glob("W3_*.json")):
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        models_sec = payload.get("models", {})
        if isinstance(models_sec, Mapping):
            for mid, info in models_sec.items():
                if isinstance(info, Mapping) and "decision" in info:
                    decisions[str(mid)] = str(info["decision"])
        if "model_id" in payload and "decision" in payload:
            decisions[str(payload["model_id"])] = str(payload["decision"])
    return decisions


def resolve_upstream_oof_table(
    model_id: str,
    *,
    oof_dir: Path,
    baselines_dir: Path,
    reports_dir: Path,
    use_kept_or_baseline: bool = False,
    is_fake: bool = False,
    in_memory_decisions: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, str]:
    """Return `(scores_df, source_tag)` for an upstream model, substituting baseline if it lost."""
    cand_path = oof_dir / f"{model_id}_oof.parquet"
    base_path = baselines_dir / f"{model_id}_baseline_oof.parquet"

    verdict = None
    if in_memory_decisions and model_id in in_memory_decisions:
        verdict = in_memory_decisions[model_id]
    elif use_kept_or_baseline:
        verdict = collect_keep_decisions(reports_dir).get(model_id)

    if use_kept_or_baseline and verdict == "FALLBACK_TO_BASELINE" and base_path.is_file():
        df = load_presealed_oof_scores(base_path, is_fake=is_fake, enforce_oof_gap=True)
        return df, f"baseline:{base_path.name}"

    if cand_path.is_file():
        df = load_presealed_oof_scores(cand_path, is_fake=is_fake, enforce_oof_gap=True)
        return df, f"oof:{cand_path.name}"

    if use_kept_or_baseline and base_path.is_file():
        df = load_presealed_oof_scores(base_path, is_fake=is_fake, enforce_oof_gap=True)
        return df, f"baseline_fallback_missing_oof:{base_path.name}"

    raise FileNotFoundError(
        f"Upstream OOF table missing for {model_id}: checked {cand_path} (and baseline {base_path})."
    )


def compute_presealed_usable_end(
    *,
    purge_gap_trading_days: int = 10,
    is_fake: bool = False,
    max_fake_time: pd.Timestamp | None = None,
) -> pd.Timestamp:
    """Return latest timestamp eligible for walk-forward validation / training labels."""
    if is_fake:
        if max_fake_time is None:
            raise ValueError("max_fake_time required when is_fake=True.")
        return _to_utc_ts(max_fake_time)
    return subtract_xnys_sessions(SEALED_START_TS, purge_gap_trading_days)


def build_presealed_walkforward_folds(
    timestamps: Sequence[pd.Timestamp] | pd.Series | pd.DatetimeIndex,
    *,
    model_id: str,
    purge_gap_trading_days: int = 10,
    min_train_years: int = 3,
    is_fake: bool = False,
    n_fake_blocks: int = 3,
) -> list[WalkForwardFold]:
    """Construct expanding walk-forward folds strictly before `usable_end` with 10-session XNYS purge gap.

    Avoids `ExpandingWalkForwardSplitter.resolve_sealed_start`'s extra 183-day subtraction when
    input timestamps were already pre-filtered `< 2026-06-28T00:00:00Z`, preserving Jan-Jun 2026
    validation runs up to `usable_end` while still verifying `check_sealed_access(..., allow_sealed=False)`
    against `DATASET_UPPER_BOUND_TS`.
    """
    ser = pd.DatetimeIndex(pd.to_datetime(pd.Index(timestamps), utc=True)).dropna().unique().sort_values()
    if len(ser) == 0:
        raise ValueError(f"[{model_id}] Cannot build walk-forward folds from empty timestamps.")

    if not is_fake:
        splitter = ExpandingWalkForwardSplitter(
            purge_gap_trading_days=purge_gap_trading_days,
            sealed_start=SEALED_START_UTC,
            model_id=model_id,
        )
        splitter.check_sealed_access(
            pd.Series(ser),
            max_dataset_time=DATASET_UPPER_BOUND_TS,
            allow_sealed=False,
        )
        usable_end = compute_presealed_usable_end(
            purge_gap_trading_days=purge_gap_trading_days,
            is_fake=False,
        )
        usable = ser[ser <= usable_end]
    else:
        usable = ser

    if len(usable) < 4:
        raise ValueError(f"[{model_id}] Too few usable timestamps ({len(usable)}) for walk-forward splitting.")

    years = sorted(pd.Index(usable.year).unique().tolist())
    if not is_fake and len(years) >= 2:
        # Adaptive burn-in cap prevents 6 chained stages from consuming >10.5 years of burn-in:
        # preserve at least 3 validation calendar years whenever >=4 pre-sealed years exist.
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
        # Single expanding walk-forward fold using earliest 2 anchors as train and all >=10-session-purged
        # subsequent anchors as OOF validation — preserves enough downstream OOF dates across 4+ chained stages
        # within fake_data's 78-session window while strictly enforcing the 10-XNYS-session purge gap.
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

    # Block fallback (for narrow post-OOF spans within <=1 calendar year)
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


def _json_ready(obj: Any) -> Any:
    """Recursively convert numpy / pandas scalars and timestamps into clean JSON types."""
    if isinstance(obj, Mapping):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def _apply_fast_smoke_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Cap CPU epoch/step counts strictly in `--smoke-fake` mode (real-data configs untouched)."""
    out = copy.deepcopy(cfg)
    for sec in ("smoke_training", "active_training", "training"):
        if isinstance(out.get(sec), dict):
            if "epochs" in out[sec]:
                out[sec]["epochs"] = 1
            if "max_epochs" in out[sec]:
                out[sec]["max_epochs"] = 1
    if isinstance(out.get("ranker"), dict):
        out["ranker"]["n_estimators"] = min(int(out["ranker"].get("n_estimators", 12)), 6)
    if isinstance(out.get("sac"), dict):
        out["sac"]["total_env_steps"] = 12
        out["sac"]["warmup_steps"] = 4
        out["sac"]["batch_size"] = 4
        out["sac"]["updates_per_step"] = 1
    return out


def _slice_df_time_window(
    df: pd.DataFrame,
    k_ns: np.ndarray,
    *,
    end_ts: pd.Timestamp,
    lookback: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """O(log N) binary-search slice over a DataFrame pre-sorted ascending by `k_ns`."""
    if df.empty:
        return df
    hi = int(np.searchsorted(k_ns, int(end_ts.value), side="right"))
    if hi <= 0:
        return df.iloc[0:0]
    if lookback is None:
        return df.iloc[:hi]
    start_ns = int((end_ts - lookback).value)
    lo = int(np.searchsorted(k_ns, start_ns, side="left"))
    return df.iloc[lo:hi]


# ---------------------------------------------------------------------------
# Lane 1 (`--lane news`): N2 -> N3, N4, N5, N6 + LLM Redaction Leak Check
# ---------------------------------------------------------------------------


def _build_news_walkforward_folds(
    timestamps: Sequence[pd.Timestamp] | pd.Series | pd.DatetimeIndex,
    *,
    model_id: str,
    purge_gap_trading_days: int = 10,
    min_train_years: int = 3,
    is_fake: bool = False,
    n_fake_blocks: int = 3,
) -> list[WalkForwardFold]:
    """Build expanding walk-forward folds strictly `< SEALED_START_TS` and `<= usable_end`."""
    ser = pd.DatetimeIndex(pd.to_datetime(pd.Index(timestamps), utc=True)).dropna().unique().sort_values()
    if len(ser) == 0:
        raise ValueError(f"[{model_id}] Cannot build walk-forward folds from empty timestamps.")

    if not is_fake:
        if (ser >= SEALED_START_TS).any():
            raise SealedPeriodError(
                f"[{model_id}] Timestamps touch or cross sealed holdout ({ser.max().isoformat()} >= {SEALED_START_UTC})."
            )
        wiring_mid = model_id if model_id in WIRING_TABLE else None
        splitter = ExpandingWalkForwardSplitter(
            purge_gap_trading_days=purge_gap_trading_days,
            sealed_start=SEALED_START_UTC,
            model_id=wiring_mid,
        )
        resolved_sealed = splitter.resolve_sealed_start(DATASET_UPPER_BOUND_TS)
        if resolved_sealed != SEALED_START_TS:
            raise SealedPeriodError(
                f"[{model_id}] Resolved sealed_start mismatch: {resolved_sealed.isoformat()} != {SEALED_START_UTC}"
            )
        usable_end = compute_presealed_usable_end(
            purge_gap_trading_days=purge_gap_trading_days,
            is_fake=False,
        )
        usable = ser[ser <= usable_end]
    else:
        usable = ser

    if len(usable) < 4:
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


def _index_n1_oof(n1_scores_df: pd.DataFrame) -> dict[str, list[tuple[int, int, float, int]]]:
    """Pre-index N1 relevance scores by `article_id` sorted ascending by `run_time` for O(1) PIT lookup."""
    out: dict[str, list[tuple[int, int, float, int]]] = {}
    if n1_scores_df is None or n1_scores_df.empty:
        return out
    sub = n1_scores_df.loc[
        (n1_scores_df["model_id"].astype(str) == "N1") & (n1_scores_df["output_name"].astype(str) == "relevance")
    ].sort_values("run_time", kind="mergesort")
    if sub.empty:
        return out
    rt_ns_arr = pd.to_datetime(sub["run_time"], utc=True).astype("int64").to_numpy()
    tt_ns_arr = pd.to_datetime(sub["trained_through"], utc=True).astype("int64").to_numpy()
    aids = sub["asset_id"].astype(str).tolist()
    vals = sub["value"].to_numpy(dtype=np.float64)
    mfs = sub["missing_flag"].to_numpy()
    for i, aid in enumerate(aids):
        raw_mf = mfs[i]
        mf_int = 1 if (pd.notna(raw_mf) and int(raw_mf) != 0) else 0
        fval = float(vals[i])
        if not math.isfinite(fval):
            entry = (int(rt_ns_arr[i]), int(tt_ns_arr[i]), 0.0, 1)
        else:
            entry = (int(rt_ns_arr[i]), int(tt_ns_arr[i]), float(np.clip(fval, 0.0, 1.0)), mf_int)
        out.setdefault(aid, []).append(entry)
    return out


def _lookup_n1_fast(
    n1_map: Mapping[str, list[tuple[int, int, float, int]]],
    article_id: str,
    rt_ns: int,
) -> tuple[float, int] | None:
    """Return latest `(relevance, missing_flag)` strictly satisfying `run_time <= rt` and `trained_through <= rt`."""
    entries = n1_map.get(article_id)
    if not entries:
        return None
    for r_ns, t_ns, val, mf in reversed(entries):
        if r_ns <= rt_ns and t_ns <= rt_ns:
            return val, mf
    return None


def _news_clean_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


def _news_clean_symbols(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [s.strip() for s in (_news_clean_text(v) for v in val) if s.strip()]
    if hasattr(val, "tolist") and not isinstance(val, (str, bytes)):
        seq = val.tolist()
        if isinstance(seq, list):
            return [s.strip() for s in (_news_clean_text(v) for v in seq) if s.strip()]
    txt = _news_clean_text(val)
    if not txt:
        return []
    return [tok.strip() for tok in txt.split(",") if tok.strip()]


def _preformat_articles_table(
    articles_df: pd.DataFrame,
    *,
    include_date: bool,
    include_symbols: bool,
    max_symbols: int,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str], np.ndarray]:
    """Sort articles ascending by `(known_time, published_time, article_id)` and pre-build formatted texts."""
    sort_cols = [c for c in ("known_time", "published_time", "article_id") if c in articles_df.columns]
    art_sorted = articles_df.sort_values(sort_cols, ascending=True, kind="mergesort").reset_index(drop=True)
    k_ns = pd.to_datetime(art_sorted["known_time"], utc=True).astype("int64").to_numpy()
    pub_dates = (
        pd.to_datetime(art_sorted["published_time"], utc=True).dt.strftime("%Y-%m-%d").fillna("").tolist()
        if include_date and "published_time" in art_sorted.columns
        else [""] * len(art_sorted)
    )
    raw_aids = art_sorted["article_id"].tolist()
    raw_syms = art_sorted["symbols"].tolist() if "symbols" in art_sorted.columns else [None] * len(art_sorted)
    raw_hl = art_sorted["headline"].tolist() if "headline" in art_sorted.columns else [""] * len(art_sorted)
    raw_bd = art_sorted["body"].tolist() if "body" in art_sorted.columns else [""] * len(art_sorted)
    has_mf_col = "missing_flag" in art_sorted.columns
    raw_mf = art_sorted["missing_flag"].tolist() if has_mf_col else [0] * len(art_sorted)

    aids: list[str] = []
    texts: list[str] = []
    content_missing = np.zeros(len(art_sorted), dtype=np.int8)

    for idx in range(len(art_sorted)):
        aid = _news_clean_text(raw_aids[idx]) or f"__missing_id_{idx}"
        hl = _news_clean_text(raw_hl[idx])
        bd = _news_clean_text(raw_bd[idx])
        is_empty = (not hl) and (not bd)
        row_mf = 0
        if has_mf_col:
            try:
                rv = raw_mf[idx]
                row_mf = 1 if (pd.notna(rv) and int(rv) != 0) else 0
            except (TypeError, ValueError):
                row_mf = 1
        parts: list[str] = []
        if include_date and pub_dates[idx]:
            parts.append(pub_dates[idx])
        if include_symbols:
            syms = _news_clean_symbols(raw_syms[idx])
            if syms:
                parts.append(" ".join(syms[:max_symbols]))
        if hl:
            parts.append(hl)
        if bd:
            parts.append(bd)
        aids.append(aid)
        texts.append(" | ".join(parts))
        content_missing[idx] = 1 if (is_empty or row_mf == 1) else 0

    return art_sorted, k_ns, aids, texts, content_missing


def _build_n2_aligned_table(
    articles_df: pd.DataFrame,
    n1_scores_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    usable_end: pd.Timestamp,
) -> pd.DataFrame:
    """Pre-align N2 windows & masked binary decider targets across the union of equity & crypto `run_time`s."""
    eq_asset = str(cfg.get("equities_asset_id", "SPY"))
    cr_asset = str(cfg.get("crypto_asset_id", "BTC/USD"))
    eq_label = str(cfg.get("equities_label_name", "scaled_5d_return"))
    cr_label = str(cfg.get("crypto_label_name", "scaled_7d_return"))
    cutoff = float(cfg.get("decider_cutoff_vol_units", 0.25))

    inp = cfg.get("inputs", {})
    include_date = bool(inp.get("include_date", True))
    include_symbols = bool(inp.get("include_symbols", True))
    max_articles = int(inp.get("max_articles", 64))
    lookback_days = float(inp.get("lookback_days", 2.0))

    n1_sub = n1_scores_df.loc[
        (n1_scores_df["model_id"] == "N1") & (n1_scores_df["output_name"] == "relevance")
    ].sort_values("run_time", kind="mergesort").reset_index(drop=True)
    if n1_sub.empty:
        raise ValueError("N1_oof contains zero 'relevance' rows for N2.")

    eq_df = (
        labels_df.loc[
            (labels_df["asset_id"] == eq_asset)
            & (labels_df["label_name"] == eq_label)
            & (labels_df["run_time"] <= usable_end)
        ]
        .dropna(subset=["value"])
        .sort_values("run_time", kind="mergesort")
        .drop_duplicates(subset=["run_time"], keep="last")
        .rename(columns={"value": "eq_val", "label_end_time": "eq_end"})[["run_time", "eq_val", "eq_end"]]
    )
    cr_df = (
        labels_df.loc[
            (labels_df["asset_id"] == cr_asset)
            & (labels_df["label_name"] == cr_label)
            & (labels_df["run_time"] <= usable_end)
        ]
        .dropna(subset=["value"])
        .sort_values("run_time", kind="mergesort")
        .drop_duplicates(subset=["run_time"], keep="last")
        .rename(columns={"value": "cr_val", "label_end_time": "cr_end"})[["run_time", "cr_val", "cr_end"]]
    )

    joined = eq_df.merge(cr_df, on="run_time", how="outer")
    joined = joined.loc[joined["eq_val"].notna() | joined["cr_val"].notna()].copy()
    joined = joined.sort_values("run_time", kind="mergesort").drop_duplicates(subset=["run_time"]).reset_index(drop=True)
    if joined.empty:
        raise ValueError("No eligible pre-sealed equity or crypto N2 labels found.")

    eq_mask = joined["eq_val"].notna().to_numpy(dtype=np.float32)
    cr_mask = joined["cr_val"].notna().to_numpy(dtype=np.float32)
    eq_vals_clean = np.nan_to_num(joined["eq_val"].to_numpy(dtype=np.float64), nan=0.0)
    cr_vals_clean = np.nan_to_num(joined["cr_val"].to_numpy(dtype=np.float64), nan=0.0)
    eq_t, cr_t = build_decider_labels(eq_vals_clean, cr_vals_clean, cutoff=cutoff)
    joined["eq_target"] = (eq_t * eq_mask).astype(np.float32)
    joined["cr_target"] = (cr_t * cr_mask).astype(np.float32)
    joined["eq_mask"] = eq_mask
    joined["cr_mask"] = cr_mask
    joined["max_end"] = joined[["eq_end", "cr_end"]].max(axis=1)

    art_sorted, art_k_ns, art_ids, art_texts, art_cmiss = _preformat_articles_table(
        articles_df,
        include_date=include_date,
        include_symbols=include_symbols,
        max_symbols=8,
    )
    n1_map = _index_n1_oof(n1_sub)
    lookback_ns = int(pd.Timedelta(days=lookback_days).value)
    norm_days = max(float(lookback_days), 1.0)

    windows: list[dict[str, Any]] = []
    for rt_raw in joined["run_time"].tolist():
        rt = _to_utc_ts(rt_raw)
        rt_ns = int(rt.value)
        lo = int(np.searchsorted(art_k_ns, rt_ns - lookback_ns, side="left"))
        hi = int(np.searchsorted(art_k_ns, rt_ns, side="right"))
        if hi <= lo:
            windows.append(
                {
                    "article_ids": [],
                    "texts": [],
                    "rel_weights": np.zeros((0,), dtype=np.float32),
                    "n1_missing_flags": np.zeros((0,), dtype=np.float32),
                    "time_deltas": np.zeros((0,), dtype=np.float32),
                    "window_missing": True,
                    "all_n1_missing": True,
                }
            )
            continue
        if max_articles > 0 and (hi - lo) > max_articles:
            lo = hi - max_articles
        n_w = hi - lo
        w_aids = art_ids[lo:hi]
        w_texts = art_texts[lo:hi]
        rel_w = np.zeros((n_w,), dtype=np.float32)
        n1_mf = np.ones((n_w,), dtype=np.float32)
        td = np.clip((rt_ns - art_k_ns[lo:hi]).astype(np.float64) / (86400.0 * 1e9 * norm_days), 0.0, 1.0).astype(
            np.float32
        )
        for j, aid in enumerate(w_aids):
            hit = _lookup_n1_fast(n1_map, aid, rt_ns)
            if hit is not None:
                val, mf = hit
                rel_w[j] = val
                n1_mf[j] = 0.0 if (mf == 0 and int(art_cmiss[lo + j]) == 0) else 1.0
        all_n1_miss = bool((n1_mf > 0.5).all())
        all_c_miss = bool((art_cmiss[lo:hi] == 1).all())
        windows.append(
            {
                "article_ids": w_aids,
                "texts": w_texts,
                "rel_weights": rel_w,
                "n1_missing_flags": n1_mf,
                "time_deltas": td,
                "window_missing": bool(all_n1_miss or all_c_miss),
                "all_n1_missing": all_n1_miss,
            }
        )

    # Exact equivalence self-test on 2 sample timestamps against align_articles_and_n1_scores
    n1_rt_ns = pd.to_datetime(n1_sub["run_time"], utc=True).astype("int64").to_numpy()
    check_indices = sorted({0, len(joined) - 1})
    for c_idx in check_indices:
        crt = _to_utc_ts(joined["run_time"].iloc[c_idx])
        art_w = _slice_df_time_window(art_sorted, art_k_ns, end_ts=crt, lookback=pd.Timedelta(days=lookback_days))
        n1_w = _slice_df_time_window(n1_sub, n1_rt_ns, end_ts=crt, lookback=pd.Timedelta(days=max(lookback_days + 30.0, 30.0)))
        ref_w = align_articles_and_n1_scores(
            art_w,
            n1_w,
            crt,
            include_date=include_date,
            include_symbols=include_symbols,
            max_articles=max_articles,
            lookback_days=lookback_days,
            reject_future_articles=False,
        )
        fast_w = windows[c_idx]
        assert fast_w["article_ids"] == ref_w["article_ids"], f"N2 article_ids mismatch at {crt}"
        assert fast_w["texts"] == ref_w["texts"], f"N2 texts mismatch at {crt}"
        np.testing.assert_allclose(fast_w["rel_weights"], ref_w["rel_weights"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(fast_w["n1_missing_flags"], ref_w["n1_missing_flags"], rtol=1e-6, atol=1e-6)
        assert fast_w["window_missing"] == ref_w["window_missing"]

    joined["window"] = windows
    return joined


def _precollate_n2_all_windows(
    windows: Sequence[Mapping[str, Any]],
    *,
    max_articles: int,
    max_seq_len: int,
    vocab_size: int,
    tokenizer: Any = None,
) -> dict[str, np.ndarray]:
    """Tokenize each unique N2 article text once and build contiguous CPU arrays across all windows."""
    from src.models.n1.dataset import tokenize_hashed_texts

    n_win = len(windows)
    m_cap = max(1, int(max_articles))
    seq_len = max(2, int(max_seq_len))

    token_ids = np.zeros((n_win, m_cap, seq_len), dtype=np.int64)
    attn_mask = np.zeros((n_win, m_cap, seq_len), dtype=bool)
    attn_mask[:, :, 0] = True
    article_mask = np.zeros((n_win, m_cap), dtype=bool)
    rel_weights = np.zeros((n_win, m_cap), dtype=np.float32)
    n1_missing = np.ones((n_win, m_cap), dtype=np.float32)
    time_deltas = np.zeros((n_win, m_cap), dtype=np.float32)

    unique_texts: list[str] = []
    text_to_uid: dict[str, int] = {}
    placements: list[tuple[int, int, int]] = []

    for b, win in enumerate(windows):
        texts = list(win.get("texts", []))[:m_cap]
        k = len(texts)
        if k == 0:
            continue
        rw = np.asarray(win.get("rel_weights", np.zeros((k,))), dtype=np.float32)[:k]
        mf = np.asarray(win.get("n1_missing_flags", np.ones((k,))), dtype=np.float32)[:k]
        td = np.asarray(win.get("time_deltas", np.zeros((k,))), dtype=np.float32)[:k]
        article_mask[b, :k] = True
        rel_weights[b, :k] = np.clip(np.nan_to_num(rw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        n1_missing[b, :k] = np.clip(np.nan_to_num(mf, nan=1.0, posinf=1.0, neginf=1.0), 0.0, 1.0)
        time_deltas[b, :k] = np.clip(np.nan_to_num(td, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        for j, txt in enumerate(texts):
            uid = text_to_uid.get(txt)
            if uid is None:
                uid = len(unique_texts)
                text_to_uid[txt] = uid
                unique_texts.append(txt)
            placements.append((b, j, uid))

    if unique_texts:
        if tokenizer is not None:
            ids_parts: list[np.ndarray] = []
            mask_parts: list[np.ndarray] = []
            for s in range(0, len(unique_texts), 2048):
                enc = tokenizer(
                    unique_texts[s : s + 2048],
                    padding="max_length",
                    truncation=True,
                    max_length=seq_len,
                    return_tensors="np",
                )
                ids_parts.append(np.asarray(enc["input_ids"], dtype=np.int64))
                mask_parts.append(np.asarray(enc["attention_mask"], dtype=bool))
            u_ids = np.concatenate(ids_parts, axis=0)
            u_mask = np.concatenate(mask_parts, axis=0)
        else:
            u_ids, u_mask = tokenize_hashed_texts(unique_texts, vocab_size=vocab_size, max_seq_len=seq_len)
        for b, j, uid in placements:
            token_ids[b, j] = u_ids[uid]
            attn_mask[b, j] = u_mask[uid]

    return {
        "input_ids": token_ids,
        "attention_mask": attn_mask,
        "article_mask": article_mask,
        "rel_weights": rel_weights,
        "n1_missing": n1_missing,
        "time_deltas": time_deltas,
    }


def _fit_n2_minibatched(
    model: N2MarketDeciderModel,
    collated_all: Mapping[str, np.ndarray],
    row_indices: np.ndarray,
    targets: np.ndarray,
    target_mask: np.ndarray,
    *,
    trained_through: pd.Timestamp,
    device: str,
    smoke: bool,
    gate_path: Path | None = None,
) -> dict[str, float]:
    """VRAM-safe mini-batched + bf16 AMP masked-BCE trainer for Model N2."""
    if not smoke:
        require_data_gate(gate_path=gate_path)
    resolved_device = "cpu" if smoke else enforce_cpu_when_locked(device)
    torch_dev = torch.device(resolved_device)
    use_amp = (not smoke) and (torch_dev.type == "cuda")

    idx_arr = np.asarray(row_indices, dtype=np.int64)
    n_samples = int(len(idx_arr))
    if n_samples == 0:
        raise ValueError("N2 training slice has zero samples.")
    y_np = np.clip(np.nan_to_num(np.asarray(targets, dtype=np.float32).reshape(n_samples, 2), nan=0.0), 0.0, 1.0)
    m_np = (np.asarray(target_mask, dtype=np.float32).reshape(n_samples, 2) > 0.5).astype(np.float32)

    t_cfg = model.config.get("smoke_training" if smoke else "training", {})
    lr = float(t_cfg.get("lr", 0.006 if smoke else 3e-5))
    weight_decay = float(t_cfg.get("weight_decay", 0.0 if smoke else 0.01))
    batch_size = max(1, int(t_cfg.get("batch_size", 16)))
    max_epochs = int(t_cfg.get("max_epochs", 1 if smoke else 3))
    max_train_samples = int(t_cfg.get("max_train_samples", 0))
    grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))
    seed = int(t_cfg.get("seed", 42))
    pw_eq = float(t_cfg.get("pos_weight_equities", 1.0))
    pw_cr = float(t_cfg.get("pos_weight_crypto", 1.0))

    if not smoke and max_train_samples > 0 and n_samples > max_train_samples:
        idx_arr = idx_arr[-max_train_samples:]
        y_np = y_np[-max_train_samples:]
        m_np = m_np[-max_train_samples:]
        n_samples = len(idx_arr)

    torch.manual_seed(seed)
    model.net.float().to(torch_dev)
    model.net.train()
    pos_weight = torch.tensor([pw_eq, pw_cr], dtype=torch.float32, device=torch_dev)
    optimizer = torch.optim.AdamW(model.net.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    batch_losses: list[float] = []
    for _ in range(max_epochs):
        perm = torch.randperm(n_samples, generator=gen).numpy()
        for start in range(0, n_samples, batch_size):
            loc = perm[start : start + batch_size]
            g_idx = idx_arr[loc]
            art_m_sub = collated_all["article_mask"][g_idx]
            attn_sub = collated_all["attention_mask"][g_idx]
            valid_tok_cols = np.nonzero(attn_sub & art_m_sub[:, :, None])[2] if art_m_sub.any() else np.array([], dtype=np.int64)
            max_l = max(2, int(valid_tok_cols.max()) + 1) if valid_tok_cols.size > 0 else 2

            sub_batch = {
                "input_ids": torch.from_numpy(collated_all["input_ids"][g_idx, :, :max_l]).to(torch_dev),
                "attention_mask": torch.from_numpy(attn_sub[:, :, :max_l]).to(torch_dev),
                "article_mask": torch.from_numpy(art_m_sub).to(torch_dev),
                "rel_weights": torch.from_numpy(collated_all["rel_weights"][g_idx]).to(torch_dev),
                "n1_missing": torch.from_numpy(collated_all["n1_missing"][g_idx]).to(torch_dev),
                "time_deltas": torch.from_numpy(collated_all["time_deltas"][g_idx]).to(torch_dev),
            }
            yb = torch.from_numpy(y_np[loc]).to(torch_dev)
            mb = torch.from_numpy(m_np[loc]).to(torch_dev)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model.net.encode_logits(**sub_batch)
            raw_bce = nn.functional.binary_cross_entropy_with_logits(
                logits.to(torch.float32),
                yb,
                pos_weight=pos_weight,
                reduction="none",
            )
            loss = (raw_bce * mb).sum() / mb.sum().clamp(min=1.0)
            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.net.parameters(), max_norm=grad_clip)
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu().item()))

    model.net.eval()
    model.trained_through = _to_utc_ts(trained_through)
    head_k = min(8, len(batch_losses))
    tail_k = min(16, len(batch_losses))
    init_l = float(np.mean(batch_losses[:head_k])) if head_k > 0 else 0.0
    fin_l = float(np.mean(batch_losses[-tail_k:])) if tail_k > 0 else init_l
    return {
        "initial_loss": init_l,
        "final_loss": fin_l,
        "final_batch_loss": float(batch_losses[-1]) if batch_losses else 0.0,
        "loss_reduction_frac": float((init_l - fin_l) / max(init_l, 1e-12)),
        "epochs": float(max_epochs),
        "n_samples": float(n_samples),
        "n_observed_targets": float(m_np.sum()),
        "n_params": float(model.count_parameters()),
    }


def _score_n2_fast(
    model: N2MarketDeciderModel,
    collated_all: Mapping[str, np.ndarray],
    val_indices: np.ndarray,
    aligned_rows: pd.DataFrame,
    *,
    fold_id: str,
    trained_through: pd.Timestamp,
    eval_batch_size: int = 32,
) -> pd.DataFrame:
    """Batched OOF scoring over pre-collated N2 windows emitting exact SCORES_SCHEMA rows."""
    tt = _to_utc_ts(trained_through)
    idx_arr = np.asarray(val_indices, dtype=np.int64)
    n_val = int(len(idx_arr))
    device = next(model.net.parameters()).device
    use_amp = device.type == "cuda"
    model.net.eval()

    probs_all = np.zeros((n_val, 2), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, n_val, eval_batch_size):
            g_idx = idx_arr[start : start + eval_batch_size]
            art_m_sub = collated_all["article_mask"][g_idx]
            attn_sub = collated_all["attention_mask"][g_idx]
            valid_tok_cols = np.nonzero(attn_sub & art_m_sub[:, :, None])[2] if art_m_sub.any() else np.array([], dtype=np.int64)
            max_l = max(2, int(valid_tok_cols.max()) + 1) if valid_tok_cols.size > 0 else 2
            sub_batch = {
                "input_ids": torch.from_numpy(collated_all["input_ids"][g_idx, :, :max_l]).to(device),
                "attention_mask": torch.from_numpy(attn_sub[:, :, :max_l]).to(device),
                "article_mask": torch.from_numpy(art_m_sub).to(device),
                "rel_weights": torch.from_numpy(collated_all["rel_weights"][g_idx]).to(device),
                "n1_missing": torch.from_numpy(collated_all["n1_missing"][g_idx]).to(device),
                "time_deltas": torch.from_numpy(collated_all["time_deltas"][g_idx]).to(device),
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model.net.encode_logits(**sub_batch)
            probs = torch.sigmoid(logits.to(torch.float32)).detach().cpu().to(torch.float64).numpy()
            if not np.isfinite(probs).all():
                raise RuntimeError("N2 produced non-finite probability output(s).")
            probs_all[start : start + len(g_idx)] = np.clip(probs, 0.0, 1.0)

    rows: list[dict[str, Any]] = []
    for loc_i, rec in enumerate(aligned_rows.itertuples(index=False)):
        rt = _to_utc_ts(rec.run_time)
        mf = 1 if bool(rec.window.get("window_missing", True)) else 0
        rows.append(
            {
                "run_time": rt,
                "model_id": "N2",
                "output_name": "trade_equities_prob",
                "asset_id": model.equities_asset_id,
                "value": float(probs_all[loc_i, 0]),
                "missing_flag": mf,
                "fold_id": fold_id,
                "trained_through": tt,
            }
        )
        rows.append(
            {
                "run_time": rt,
                "model_id": "N2",
                "output_name": "trade_crypto_prob",
                "asset_id": model.crypto_asset_id,
                "value": float(probs_all[loc_i, 1]),
                "missing_flag": mf,
                "fold_id": fold_id,
                "trained_through": tt,
            }
        )
    df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
    df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
    df["value"] = df["value"].astype("float64")
    df["missing_flag"] = df["missing_flag"].astype("int8")
    validate_oof_scores(df, enforce_oof_gap=True, allow_live=False)
    return df


def _evaluate_n2_against_baseline(
    n2_oof: pd.DataFrame,
    n2_base_oof: pd.DataFrame,
    aligned_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compare N2 OOF probabilities vs AlwaysBothDeciderBaseline on Brier score & log-loss by year."""
    eq_obs = aligned_df.loc[aligned_df["eq_mask"] > 0.5, ["run_time", "eq_target"]].rename(
        columns={"eq_target": "y_true"}
    ).copy()
    eq_obs["output_name"] = "trade_equities_prob"
    cr_obs = aligned_df.loc[aligned_df["cr_mask"] > 0.5, ["run_time", "cr_target"]].rename(
        columns={"cr_target": "y_true"}
    ).copy()
    cr_obs["output_name"] = "trade_crypto_prob"
    targets = pd.concat([eq_obs, cr_obs], ignore_index=True)

    cand_m = (
        n2_oof.loc[n2_oof["model_id"] == "N2", ["run_time", "output_name", "value"]]
        .rename(columns={"value": "y_pred"})
        .merge(targets, on=["run_time", "output_name"], how="inner")
    )
    base_m = (
        n2_base_oof.loc[n2_base_oof["model_id"] == "N2", ["run_time", "output_name", "value"]]
        .rename(columns={"value": "y_pred"})
        .merge(targets, on=["run_time", "output_name"], how="inner")
    )

    cand_by_year = compute_yearly_metrics(cand_m, task="classification")
    base_by_year = compute_yearly_metrics(base_m, task="classification")
    cand_overall = compute_metrics_bundle(cand_m, task="classification")
    base_overall = compute_metrics_bundle(base_m, task="classification")

    keep = evaluate_keep_decision(
        cand_by_year,
        base_by_year,
        primary_metric="brier_score",
        higher_is_better=False,
        overall_model_metrics=cand_overall,
    )
    return {
        "model_id": "N2",
        "baseline_name": "n2_always_both",
        "label_name": "n2_equities_switch+n2_crypto_switch",
        "n_oof_rows": int(len(n2_oof)),
        "n_joined_eval_rows": int(len(cand_m)),
        "overall_model": cand_overall,
        "overall_baseline": base_overall,
        "by_year_model": cand_by_year,
        "by_year_baseline": base_by_year,
        **keep,
    }


def _snapshot_initial_adapter_states(
    models: Mapping[str, _BaseNewsLoRAModel],
) -> dict[str, list[torch.Tensor]]:
    """Capture CPU snapshots of initial untrained LoRA adapter parameter tensors (~16M params max)."""
    snaps: dict[str, list[torch.Tensor]] = {}
    for mid, model in models.items():
        params = list(model.backbone.get_adapter_parameters(model.adapter_name))
        snaps[mid] = [p.detach().cpu().clone() for p in params]
    return snaps


def _reset_n3_n6_adapter_and_head(
    model: _BaseNewsLoRAModel,
    *,
    init_snapshots: Mapping[str, Sequence[torch.Tensor]],
    seed: int = 42,
) -> None:
    """Re-initialize ONLY the small LoRA adapter + head weights without reloading 8B 4-bit base LLM."""
    torch.manual_seed(seed)
    backbone = model.backbone
    params = list(backbone.get_adapter_parameters(model.adapter_name))
    snap = init_snapshots.get(model.model_id)
    if snap is not None and len(snap) == len(params):
        with torch.no_grad():
            for param, init_t in zip(params, snap):
                param.copy_(init_t.to(device=param.device, dtype=param.dtype))
    else:
        with torch.no_grad():
            for idx_p, param in enumerate(params):
                if idx_p % 2 == 0 and param.ndim >= 2:
                    nn.init.kaiming_uniform_(param, a=math.sqrt(5.0))
                else:
                    nn.init.zeros_(param)

    arch = model.config.get("architecture", {})
    head_dev = next(model.head.parameters()).device
    model.head = NewsTaskAdapterHead(
        d_model=int(backbone.hidden_size),
        n_macro=len(model.macro_fields),
        n_outputs=len(model.asset_ids),
        head_hidden=int(arch.get("head_hidden", 32)),
        head_dropout=float(arch.get("head_dropout", 0.0)),
    ).to(head_dev)


_N36_SEQ_KEYS: tuple[str, ...] = (
    "input_ids",
    "attention_mask",
    "article_token_mask",
    "token_weights",
    "token_n1_missing",
)


def _slice_n36_minibatch(
    arrs_cpu: Mapping[str, np.ndarray],
    idx: np.ndarray | slice,
    exec_dev: torch.device,
) -> dict[str, torch.Tensor]:
    """Slice a mini-batch from CPU arrays and trim trailing right-padding beyond max active token."""
    attn_sub = arrs_cpu["attention_mask"][idx]
    nz_cols = np.nonzero(attn_sub)[1]
    max_len = max(2, int(nz_cols.max()) + 1) if nz_cols.size > 0 else 2
    out: dict[str, torch.Tensor] = {}
    for k, v in arrs_cpu.items():
        sub = v[idx, :max_len] if k in _N36_SEQ_KEYS else v[idx]
        out[k] = torch.from_numpy(sub).to(exec_dev)
    return out


def _fit_n3_n6_minibatched(
    model: _BaseNewsLoRAModel,
    dataset: Mapping[str, Any],
    *,
    device: str,
    smoke: bool,
    gate_path: Path | None = None,
) -> dict[str, float]:
    """VRAM-safe mini-batched + gradient-accumulated LoRA + head trainer for N3..N6."""
    if not smoke:
        require_data_gate(gate_path=gate_path)
    resolved_device = "cpu" if smoke else enforce_cpu_when_locked(device)
    torch_dev = torch.device(resolved_device)

    samples = list(dataset.get("samples", []))
    raw_targets = dataset.get("targets")
    if not samples or raw_targets is None:
        raise ValueError(f"{model.model_id} dataset must contain non-empty 'samples' and 'targets'.")

    n_samples = len(samples)
    n_out = len(model.asset_ids)
    y_np = np.asarray(raw_targets, dtype=np.float32).reshape(n_samples, n_out)
    raw_mask = dataset.get("target_mask")
    if raw_mask is None:
        m_np = np.isfinite(y_np).astype(np.float32)
    else:
        m_np = np.asarray(raw_mask, dtype=np.float32).reshape(n_samples, n_out)
        m_np = (m_np > 0.5).astype(np.float32) * np.isfinite(y_np).astype(np.float32)
    y_np = np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0)

    t_cfg = model.config.get("smoke_training" if smoke else "training", {})
    lr = float(t_cfg.get("lr", 0.015 if smoke else 1.5e-4))
    weight_decay = float(t_cfg.get("weight_decay", 0.0 if smoke else 0.05))
    batch_size = max(1, int(t_cfg.get("batch_size", 16 if smoke else 2)))
    grad_accum = max(1, int(t_cfg.get("grad_accum_steps", 1 if smoke else 2)))
    max_epochs = int(t_cfg.get("max_epochs", 1 if smoke else 2))
    max_train_samples = int(t_cfg.get("max_train_samples", 0))
    grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))
    seed = int(t_cfg.get("seed", 42))

    torch.manual_seed(seed)
    adapter_params = list(model.backbone.get_adapter_parameters(model.adapter_name))
    if model.backbone_cfg.mode == "tiny_cpu":
        model.backbone.to(torch_dev)
        exec_dev = torch_dev
    else:
        exec_dev = adapter_params[0].device if adapter_params else torch_dev
    use_amp = (not smoke) and (exec_dev.type == "cuda")
    model.head.to(exec_dev)
    model.backbone.activate_adapter(model.adapter_name)

    if smoke:
        arrs_cpu = collate_packed_samples(samples)
        model._fit_macro_scaler(arrs_cpu["macro_vec"], arrs_cpu["macro_missing"])
        trainable_params = adapter_params + list(model.head.parameters())
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

        def _eval_smoke_loss() -> float:
            model.backbone.eval()
            model.head.eval()
            sq_sum = 0.0
            obs_sum = 0.0
            with torch.no_grad():
                for start in range(0, n_samples, batch_size):
                    end = min(n_samples, start + batch_size)
                    sl = slice(start, end)
                    sub = _slice_n36_minibatch(arrs_cpu, sl, exec_dev)
                    yb = torch.from_numpy(y_np[sl]).to(exec_dev)
                    mb = torch.from_numpy(m_np[sl]).to(exec_dev)
                    preds = model._forward_batch(sub)
                    diff_sq = ((preds.to(torch.float32) - yb) ** 2) * mb
                    sq_sum += float(diff_sq.sum().item())
                    obs_sum += float(mb.sum().item())
            return sq_sum / max(obs_sum, 1.0)

        initial_loss = _eval_smoke_loss()
        model.backbone.train()
        model.head.train()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        final_batch_loss = initial_loss
        optimizer.zero_grad(set_to_none=True)
        for _ in range(max_epochs):
            perm = torch.randperm(n_samples, generator=gen).numpy()
            n_steps = math.ceil(n_samples / batch_size)
            for step_idx, start in enumerate(range(0, n_samples, batch_size)):
                idx = perm[start : start + batch_size]
                sub = _slice_n36_minibatch(arrs_cpu, idx, exec_dev)
                yb = torch.from_numpy(y_np[idx]).to(exec_dev)
                mb = torch.from_numpy(m_np[idx]).to(exec_dev)
                preds = model._forward_batch(sub)
                raw_loss = _masked_mse_loss(preds.to(torch.float32), yb, mb)
                final_batch_loss = float(raw_loss.item())
                (raw_loss / float(grad_accum)).backward()
                is_step = ((step_idx + 1) % grad_accum == 0) or ((step_idx + 1) == n_steps)
                if is_step:
                    if grad_clip > 0.0:
                        nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

        final_loss = _eval_smoke_loss()
        if dataset.get("trained_through") is not None:
            model.trained_through = _to_utc_ts(dataset["trained_through"])
        mse_red = (initial_loss - final_loss) / max(initial_loss, 1e-12)
        return {
            "initial_loss": float(initial_loss),
            "final_loss": float(final_loss),
            "final_batch_loss": float(final_batch_loss),
            "mse_reduction_frac": float(mse_red),
            "epochs": float(max_epochs),
            "n_samples": float(n_samples),
            "n_observed_targets": float(m_np.sum()),
            "n_trainable_params": float(model.count_trainable_parameters()),
        }

    # Real training: chronological purged inner_train / inner_val split, standardized Huber loss,
    # best-epoch raw-unit RMSE checkpointing, and per-output causal linear shrinkage.
    huber_delta = float(t_cfg.get("huber_delta", 1.0))
    winsor_z = float(t_cfg.get("target_winsor_z", 4.0))
    ridge_l2 = float(t_cfg.get("shrinkage_ridge_l2", 0.50))
    eval_bs = max(1, int(t_cfg.get("eval_batch_size", 8)))
    prior_w = 0.35 if n_out == 1 else 0.0

    inner_tr_idx, inner_va_idx = _split_purged_inner_train_val(
        samples,
        m_np,
        run_times=dataset.get("run_times"),
        label_end_times=dataset.get("label_end_times"),
        inner_train_frac=float(t_cfg.get("inner_train_frac", 0.82)),
        inner_val_frac=float(t_cfg.get("inner_val_frac", 0.15)),
        min_active_rows=int(t_cfg.get("inner_val_min_active_rows", 80)),
        purge_trading_days=int(t_cfg.get("inner_purge_trading_days", 10)),
        purge_calendar_days=int(t_cfg.get("inner_purge_calendar_days", 14)),
    )

    arrs_tr_all = collate_packed_samples([samples[int(i)] for i in inner_tr_idx])
    model._fit_macro_scaler(arrs_tr_all["macro_vec"], arrs_tr_all["macro_missing"])
    t_mean, t_std, y_tr_all_norm = _fit_target_scaler_and_winsorize(
        y_np[inner_tr_idx],
        m_np[inner_tr_idx],
        winsor_z=winsor_z,
    )
    model.head.set_target_scaler(t_mean, t_std)
    model.head.set_output_shrinkage(np.ones(n_out, dtype=np.float32), np.zeros(n_out, dtype=np.float32))
    with torch.no_grad():
        last_linear = model.head.head[-1]
        if isinstance(last_linear, nn.Linear):
            last_linear.weight.mul_(0.1)
            if last_linear.bias is not None:
                last_linear.bias.zero_()
        model.head.learned_missing_value.copy_(
            torch.as_tensor(
                prior_w * t_mean,
                dtype=model.head.learned_missing_value.dtype,
                device=model.head.learned_missing_value.device,
            )
        )

    if max_train_samples > 0 and len(inner_tr_idx) > max_train_samples:
        sgd_idx = inner_tr_idx[-max_train_samples:]
        y_sgd_norm = y_tr_all_norm[-max_train_samples:]
    else:
        sgd_idx = inner_tr_idx
        y_sgd_norm = y_tr_all_norm

    n_sgd = len(sgd_idx)
    arrs_sgd = collate_packed_samples([samples[int(i)] for i in sgd_idx])
    m_sgd = m_np[sgd_idx]

    has_val = len(inner_va_idx) > 0
    arrs_val: dict[str, np.ndarray] | None = None
    y_va_raw = np.empty((0, n_out), dtype=np.float32)
    m_va = np.empty((0, n_out), dtype=np.float32)
    if has_val:
        arrs_val = collate_packed_samples([samples[int(i)] for i in inner_va_idx])
        y_va_raw = y_np[inner_va_idx]
        m_va = m_np[inner_va_idx]

    def _eval_inner_val_raw() -> tuple[np.ndarray, float]:
        assert arrs_val is not None
        model.backbone.eval()
        model.head.eval()
        n_v = len(inner_va_idx)
        preds_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for st in range(0, n_v, eval_bs):
                en = min(n_v, st + eval_bs)
                sub_v = _slice_n36_minibatch(arrs_val, slice(st, en), exec_dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out_v = model._forward_batch(sub_v, normalized=False)
                preds_chunks.append(out_v.to(torch.float32).detach().cpu().numpy())
        u_np = np.concatenate(preds_chunks, axis=0).reshape(n_v, n_out)
        sq = ((u_np - y_va_raw) ** 2) * m_va
        rmse_v = float(math.sqrt(float(sq.sum()) / max(float(m_va.sum()), 1.0)))
        return u_np, rmse_v

    trainable_params = adapter_params + list(model.head.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    batch_losses: list[float] = []
    final_batch_loss = 0.0
    best_val_rmse = float("inf")
    best_epoch = max_epochs
    best_adapter_state: dict[str, torch.Tensor] | None = None
    best_head_state: dict[str, torch.Tensor] | None = None
    best_u_val: np.ndarray | None = None

    for ep in range(max_epochs):
        model.backbone.train()
        model.head.train()
        optimizer.zero_grad(set_to_none=True)
        perm = torch.randperm(n_sgd, generator=gen).numpy()
        n_steps = math.ceil(n_sgd / batch_size)
        for step_idx, start in enumerate(range(0, n_sgd, batch_size)):
            idx = perm[start : start + batch_size]
            sub = _slice_n36_minibatch(arrs_sgd, idx, exec_dev)
            yb_norm = torch.from_numpy(y_sgd_norm[idx]).to(exec_dev)
            mb = torch.from_numpy(m_sgd[idx]).to(exec_dev)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                preds_norm = model._forward_batch(sub, normalized=True)
            raw_loss = _masked_huber_loss(preds_norm.to(torch.float32), yb_norm, mb, delta=huber_delta)
            final_batch_loss = float(raw_loss.item())
            batch_losses.append(final_batch_loss)
            (raw_loss / float(grad_accum)).backward()

            is_step = ((step_idx + 1) % grad_accum == 0) or ((step_idx + 1) == n_steps)
            if is_step:
                if grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        if has_val:
            u_val_np, val_rmse = _eval_inner_val_raw()
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_epoch = ep + 1
                best_adapter_state = model.backbone.get_adapter_state_dict(model.adapter_name)
                best_head_state = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}
                best_u_val = u_val_np

    if has_val and best_adapter_state is not None and best_head_state is not None and best_u_val is not None:
        model.backbone.load_adapter_state_dict(model.adapter_name, best_adapter_state)
        model.head.load_state_dict(best_head_state)
        model.head.to(exec_dev)
        alpha_vec, bias_vec = _fit_causal_inner_val_shrinkage(
            best_u_val,
            y_va_raw,
            m_va,
            target_mean=t_mean,
            target_std=t_std,
            ridge_l2=ridge_l2,
            prior_mean_weight=prior_w,
        )
        model.head.set_output_shrinkage(alpha_vec, bias_vec)
    elif len(inner_tr_idx) >= 40:
        a_def = np.full((n_out,), 0.25, dtype=np.float32)
        b_def = (prior_w * t_mean * (1.0 - a_def)).astype(np.float32)
        model.head.set_output_shrinkage(a_def, b_def)

    model.backbone.eval()
    model.head.eval()
    head_k = min(8, len(batch_losses))
    tail_k = min(16, len(batch_losses))
    initial_loss = float(np.mean(batch_losses[:head_k])) if head_k > 0 else 0.0
    final_loss = float(np.mean(batch_losses[-tail_k:])) if tail_k > 0 else initial_loss
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if dataset.get("trained_through") is not None:
        model.trained_through = _to_utc_ts(dataset["trained_through"])

    mse_red = (initial_loss - final_loss) / max(initial_loss, 1e-12)
    return {
        "initial_loss": float(initial_loss),
        "final_loss": float(final_loss),
        "final_batch_loss": float(final_batch_loss),
        "inner_val_rmse": float(best_val_rmse) if math.isfinite(best_val_rmse) else float("nan"),
        "best_epoch": float(best_epoch),
        "mean_output_alpha": float(model.head.output_alpha.detach().cpu().mean().item()),
        "mse_reduction_frac": float(mse_red),
        "epochs": float(max_epochs),
        "n_samples": float(n_sgd),
        "n_inner_train_total": float(len(inner_tr_idx)),
        "n_inner_val_samples": float(len(inner_va_idx)),
        "n_observed_targets": float(m_sgd.sum()),
        "n_trainable_params": float(model.count_trainable_parameters()),
    }


_DATE_REDACT_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|20[12]\d|19\d\d|"
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?|"
    r"Q[1-4])\b",
    flags=re.IGNORECASE,
)
_TICKER_REDACT_RE = re.compile(r"\b(?:[A-Z]{2,5}(?:/USD)?|S&P\s*500|Nasdaq|Dow|Bitcoin|Ethereum|Solana)\b")


def redact_articles_for_memorization_check(articles_df: pd.DataFrame) -> pd.DataFrame:
    """Mask company/ticker identifiers and calendar dates in articles for PLAN.md memorization check."""
    if articles_df.empty:
        return articles_df.copy()
    out = articles_df.copy()

    all_syms: set[str] = set()
    for val in out["symbols"]:
        if isinstance(val, (list, tuple, set)):
            all_syms.update(str(s).strip() for s in val if str(s).strip())
        elif hasattr(val, "tolist") and not isinstance(val, (str, bytes)):
            seq = val.tolist()
            if isinstance(seq, list):
                all_syms.update(str(s).strip() for s in seq if str(s).strip())
        elif val is not None and str(val).strip():
            all_syms.add(str(val).strip())

    sym_bases = sorted({s.split("/")[0] for s in all_syms if len(s.split("/")[0]) >= 2}, key=len, reverse=True)
    sym_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(s) for s in sym_bases[:500]) + r")\b", flags=re.IGNORECASE)
        if sym_bases
        else None
    )

    def _mask_text(txt: Any) -> str:
        if txt is None or (isinstance(txt, float) and math.isnan(txt)):
            return ""
        s = _DATE_REDACT_RE.sub("[DATE]", str(txt))
        if sym_re is not None:
            s = sym_re.sub("[ENTITY]", s)
        s = _TICKER_REDACT_RE.sub("[ENTITY]", s)
        return s

    out["headline"] = [_mask_text(x) for x in out["headline"].tolist()]
    out["body"] = [_mask_text(x) for x in out["body"].tolist()]
    out["symbols"] = [["REDACTED"] for _ in range(len(out))]
    return out


def _resolve_n3_n6_label_spec(model_id: str, avail_label_names: set[str]) -> tuple[str, int]:
    """Return `(label_name, horizon_days)` matching Stage 0 baselines & docs/PLAN.md."""
    if model_id == "N3":
        return ("equity_risk_10d_sharpe" if "equity_risk_10d_sharpe" in avail_label_names else "scaled_5d_return", 10)
    if model_id == "N4":
        return ("crypto_alt_rel_14d" if "crypto_alt_rel_14d" in avail_label_names else "scaled_7d_return", 14)
    if model_id == "N5":
        return ("raw_5d_return" if "raw_5d_return" in avail_label_names else "scaled_5d_return", 5)
    if model_id == "N6":
        return ("raw_7d_return" if "raw_7d_return" in avail_label_names else "scaled_7d_return", 7)
    raise ValueError(f"Unknown N3..N6 model_id '{model_id}'.")


def _precompute_macro_states_batch(
    run_times: Sequence[pd.Timestamp],
    series_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    redact_dates: bool = False,
) -> dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, str]]:
    """Batch PIT first-published join across all `run_times` via ONE DuckDB query (`asof_join_series`)."""
    from contracts.asof import asof_join_series
    from src.models.n3_n6.dataset import get_macro_groups

    rts = sorted({_to_utc_ts(t) for t in run_times})
    groups = get_macro_groups(config)
    ordered_fields: list[str] = []
    for g in ("fomc", "cpi", "sentiment_positioning"):
        ordered_fields.extend(groups[g])
    n_f = len(ordered_fields)

    resolved_by_rt: dict[pd.Timestamp, dict[str, float]] = {rt: {} for rt in rts}
    if series_df is not None and not series_df.empty and rts and n_f > 0:
        sub = series_df.loc[series_df["field"].isin(ordered_fields)].copy()
        if not sub.empty:
            if not (sub["asset_id"] == "MACRO").any():
                sub["asset_id"] = "MACRO"
            queries = pd.DataFrame(
                {
                    "asset_id": ["MACRO"] * (len(rts) * n_f),
                    "field": ordered_fields * len(rts),
                    "run_time": [rt for rt in rts for _ in range(n_f)],
                }
            )
            joined = asof_join_series(
                queries,
                sub,
                reject_future_rows=False,
                first_published_only=True,
            )
            for row in joined.itertuples(index=False):
                if row.value is not None and pd.notna(row.value):
                    fv = float(row.value)
                    if math.isfinite(fv):
                        resolved_by_rt[_to_utc_ts(row.run_time)][str(row.field)] = fv

    out: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, str]] = {}
    for rt in rts:
        res = resolved_by_rt[rt]
        vals = np.zeros((n_f,), dtype=np.float32)
        miss = np.ones((n_f,), dtype=np.float32)
        parts: list[str] = []
        for j, fld in enumerate(ordered_fields):
            if fld in res:
                vals[j] = np.float32(res[fld])
                miss[j] = 0.0
                parts.append(f"{fld}={res[fld]:.3g}")
            else:
                parts.append(f"{fld}=NA")
        date_tag = "[DATE]" if redact_dates else rt.strftime("%Y-%m-%d")
        out[rt] = (vals, miss, f"MACRO {date_tag} " + " ".join(parts))
    return out


def _prepack_n3_n6_market_stream(
    market: str,
    *,
    run_times: Sequence[pd.Timestamp],
    market_articles_df: pd.DataFrame,
    series_df: pd.DataFrame,
    n1_scores_df: pd.DataFrame,
    n2_scores_df: pd.DataFrame,
    config: dict[str, Any],
    tokenizer: Any,
    redact_prompt_dates_and_symbols: bool = False,
    need_baseline_windows: bool = False,
) -> pd.DataFrame:
    """Fast O(log N) pre-packing of one market stream (`equities` for N3/N5, `crypto` for N4/N6)."""
    from src.models.n3_n6.dataset import (
        ART_TOKEN_ID,
        BOS_TOKEN_ID,
        EMPTY_TOKEN_ID,
        EOS_TOKEN_ID,
        MACRO_TOKEN_ID,
        PAD_TOKEN_ID,
        encode_text_tokens,
    )

    eff_cfg = copy.deepcopy(config)
    inp = eff_cfg.setdefault("inputs", {})
    if redact_prompt_dates_and_symbols:
        inp["include_date"] = False
        inp["include_symbols"] = False
    include_date = bool(inp.get("include_date", True))
    include_symbols = bool(inp.get("include_symbols", True))
    lookback_days = float(inp.get("lookback_days", 2.0))
    arch = eff_cfg.get("architecture", {})
    max_ctx = max(8, int(inp.get("max_context_tokens", arch.get("max_seq_len", 96))))
    max_macro_toks = max(2, min(int(inp.get("max_macro_tokens", 20)), max_ctx // 2))
    min_art_toks = max(2, int(inp.get("min_article_tokens", 8)))
    max_articles = max(1, int(inp.get("max_articles", 12)))
    vocab_size = int(arch.get("vocab_size", 1024))
    threshold = resolve_decider_threshold(eff_cfg, market)

    rts = sorted({_to_utc_ts(t) for t in run_times})
    macro_by_rt = _precompute_macro_states_batch(
        rts,
        series_df,
        eff_cfg,
        redact_dates=redact_prompt_dates_and_symbols,
    )

    art_sorted, art_k_ns, art_ids, art_texts, art_cmiss = _preformat_articles_table(
        market_articles_df,
        include_date=include_date,
        include_symbols=include_symbols,
        max_symbols=6,
    )
    n1_sub = n1_scores_df.loc[n1_scores_df["model_id"] == "N1"].sort_values("run_time", kind="mergesort").reset_index(drop=True)
    n1_map = _index_n1_oof(n1_sub)

    target_n2_out = "trade_equities_prob" if market == "equities" else "trade_crypto_prob"
    n2_sub = (
        n2_scores_df.loc[(n2_scores_df["model_id"] == "N2") & (n2_scores_df["output_name"] == target_n2_out)]
        .sort_values("run_time", kind="mergesort")
        .reset_index(drop=True)
    )
    n2_rt_ns = pd.to_datetime(n2_sub["run_time"], utc=True).astype("int64").to_numpy()
    n2_tt_ns = pd.to_datetime(n2_sub["trained_through"], utc=True).astype("int64").to_numpy()
    n2_vals = n2_sub["value"].to_numpy(dtype=np.float64)
    n2_mfs = n2_sub["missing_flag"].to_numpy()

    def _lookup_n2_fast(rt_ns: int) -> tuple[float, int, int]:
        pos = int(np.searchsorted(n2_rt_ns, rt_ns, side="right")) - 1
        while pos >= 0 and int(n2_tt_ns[pos]) > rt_ns:
            pos -= 1
        if pos < 0:
            return 0.0, 1, 0
        raw_mf = n2_mfs[pos]
        mf_int = 1 if (pd.notna(raw_mf) and int(raw_mf) != 0) else 0
        prob = float(n2_vals[pos])
        if not math.isfinite(prob) or mf_int == 1:
            return 0.0, 1, 0
        prob_c = float(np.clip(prob, 0.0, 1.0))
        return prob_c, 0, (1 if prob_c < threshold else 0)

    lookback_ns = int(pd.Timedelta(days=lookback_days).value)
    selected_by_rt: list[list[tuple[str, str, float, int, int]]] = []
    unique_texts_set: set[str] = set()
    for rt in rts:
        unique_texts_set.add(macro_by_rt[rt][2])
        rt_ns = int(rt.value)
        lo = int(np.searchsorted(art_k_ns, rt_ns - lookback_ns, side="left"))
        hi = int(np.searchsorted(art_k_ns, rt_ns, side="right"))
        recs: list[tuple[int, float, int, str, str, int, int]] = []
        for idx in range(lo, hi):
            aid = art_ids[idx]
            cm = int(art_cmiss[idx])
            hit = _lookup_n1_fast(n1_map, aid, rt_ns)
            if hit is not None:
                r_val, n1_mf = hit
            else:
                r_val, n1_mf = 0.0, 1
            eff_miss = 1 if (cm == 1 or n1_mf == 1) else 0
            rel_w = float(r_val) if eff_miss == 0 else 0.0
            has_v = 0 if n1_mf == 1 else 1
            recs.append((-has_v, -rel_w, -int(art_k_ns[idx]), aid, art_texts[idx], int(n1_mf), cm))
        recs.sort()
        top_recs = recs[:max_articles]
        chosen: list[tuple[str, str, float, int, int]] = []
        for neg_hv, neg_rw, _neg_kn, aid, txt, n1_mf, cm in top_recs:
            chosen.append((aid, txt, -neg_rw, n1_mf, cm))
            if cm == 0 and txt:
                unique_texts_set.add(txt)
        selected_by_rt.append(chosen)

    # Batch-tokenize all unique macro prefixes + top-ranked article texts once
    tok_cache: dict[str, list[int]] = {}
    unique_texts = sorted(unique_texts_set)
    if unique_texts:
        if tokenizer is not None:
            for s in range(0, len(unique_texts), 2048):
                chunk = unique_texts[s : s + 2048]
                enc = tokenizer(chunk, add_special_tokens=False)["input_ids"]
                for txt, ids in zip(chunk, enc):
                    tok_cache[txt] = [int(i) for i in ids]
        else:
            for txt in unique_texts:
                tok_cache[txt] = encode_text_tokens(txt, vocab_size=vocab_size, tokenizer=None)

    n1_rt_ns = pd.to_datetime(n1_sub["run_time"], utc=True).astype("int64").to_numpy()
    n2_all_sub = n2_scores_df.loc[n2_scores_df["model_id"] == "N2"].sort_values("run_time", kind="mergesort").reset_index(drop=True)
    n2_all_rt_ns = pd.to_datetime(n2_all_sub["run_time"], utc=True).astype("int64").to_numpy()
    art_lb = pd.Timedelta(days=lookback_days)
    sc_lb = pd.Timedelta(days=max(lookback_days + 30.0, 30.0))

    records: list[dict[str, Any]] = []
    for idx_rt, rt in enumerate(rts):
        macro_vec, macro_missing, macro_text = macro_by_rt[rt]
        n2_prob, n2_missing, market_skipped = _lookup_n2_fast(int(rt.value))
        chosen = selected_by_rt[idx_rt]

        input_ids = np.full((max_ctx,), PAD_TOKEN_ID, dtype=np.int64)
        attn_mask = np.zeros((max_ctx,), dtype=bool)
        article_token_mask = np.zeros((max_ctx,), dtype=bool)
        token_weights = np.zeros((max_ctx,), dtype=np.float32)
        token_n1_missing = np.zeros((max_ctx,), dtype=np.float32)

        cursor = 0
        if tokenizer is None:
            input_ids[cursor] = BOS_TOKEN_ID
            attn_mask[cursor] = True
            cursor += 1
            input_ids[cursor] = MACRO_TOKEN_ID
            attn_mask[cursor] = True
            cursor += 1

        macro_toks = tok_cache.get(macro_text, [])
        macro_room = max(0, max_macro_toks - cursor)
        if macro_room > 0 and macro_toks:
            take = macro_toks[:macro_room]
            input_ids[cursor : cursor + len(take)] = np.asarray(take, dtype=np.int64)
            attn_mask[cursor : cursor + len(take)] = True
            cursor += len(take)

        content_end = max_ctx - (1 if tokenizer is None else 0)
        kept_ids: list[str] = []
        kept_count = 0
        dropped_count = 0

        for aid, txt, rel_w, n1_mf, cm in chosen:
            remaining = content_end - cursor
            if remaining < min_art_toks or cm == 1:
                dropped_count += 1
                continue
            art_toks = tok_cache.get(txt, [])
            if not art_toks:
                dropped_count += 1
                continue
            start_pos = cursor
            if tokenizer is None:
                input_ids[cursor] = ART_TOKEN_ID
                attn_mask[cursor] = True
                cursor += 1
                remaining -= 1
            take_n = min(len(art_toks), remaining)
            if take_n <= 0:
                cursor = start_pos
                dropped_count += 1
                continue
            input_ids[cursor : cursor + take_n] = np.asarray(art_toks[:take_n], dtype=np.int64)
            attn_mask[cursor : cursor + take_n] = True
            cursor += take_n
            article_token_mask[start_pos:cursor] = True
            token_weights[start_pos:cursor] = float(rel_w)
            token_n1_missing[start_pos:cursor] = float(n1_mf)
            kept_ids.append(aid)
            kept_count += 1

        if kept_count == 0 and tokenizer is None and cursor < content_end:
            input_ids[cursor] = EMPTY_TOKEN_ID
            attn_mask[cursor] = True
            cursor += 1
        if tokenizer is None and cursor < max_ctx:
            input_ids[cursor] = EOS_TOKEN_ID
            attn_mask[cursor] = True

        packed = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "article_token_mask": article_token_mask,
            "token_weights": token_weights,
            "token_n1_missing": token_n1_missing,
            "macro_vec": macro_vec,
            "macro_missing": macro_missing,
            "n2_prob": float(n2_prob),
            "n2_missing": float(n2_missing),
            "market_skipped": float(market_skipped),
            "kept_article_ids": kept_ids,
            "n_articles_kept": int(kept_count),
            "n_articles_dropped": int(dropped_count),
            "all_articles_missing": bool(kept_count == 0),
        }
        rec_row: dict[str, Any] = {"run_time": rt, "packed": packed}
        if need_baseline_windows:
            rec_row["art_win"] = _slice_df_time_window(art_sorted, art_k_ns, end_ts=rt, lookback=art_lb)
            rec_row["n1_win"] = _slice_df_time_window(n1_sub, n1_rt_ns, end_ts=rt, lookback=sc_lb)
            rec_row["n2_win"] = _slice_df_time_window(n2_all_sub, n2_all_rt_ns, end_ts=rt, lookback=sc_lb)
        records.append(rec_row)

    # Exact equivalence self-test on 2 sample timestamps against pack_sample_for_llm (unredacted mode)
    if not redact_prompt_dates_and_symbols and rts:
        macro_fields = set(get_flat_macro_fields(eff_cfg))
        mac_ser = series_df.loc[series_df["field"].isin(macro_fields)].sort_values("known_time", kind="mergesort").reset_index(drop=True)
        mac_k_ns = pd.to_datetime(mac_ser["known_time"], utc=True).astype("int64").to_numpy()
        for c_idx in sorted({0, len(rts) - 1}):
            crt = rts[c_idx]
            art_w = _slice_df_time_window(art_sorted, art_k_ns, end_ts=crt, lookback=art_lb)
            n1_w = _slice_df_time_window(n1_sub, n1_rt_ns, end_ts=crt, lookback=sc_lb)
            n2_w = _slice_df_time_window(n2_all_sub, n2_all_rt_ns, end_ts=crt, lookback=sc_lb)
            mac_w = _slice_df_time_window(mac_ser, mac_k_ns, end_ts=crt, lookback=pd.Timedelta(days=2000))
            ref_p = pack_sample_for_llm(
                articles_df=art_w,
                n1_scores_df=n1_w,
                n2_scores_df=n2_w,
                raw_macro_inputs={"fomc": mac_w, "cpi": mac_w, "sentiment_positioning": mac_w},
                run_time=crt,
                market=market,
                config=eff_cfg,
                tokenizer=tokenizer,
                reject_future_articles=False,
                reject_future_macro=False,
            )
            fast_p = records[c_idx]["packed"]
            np.testing.assert_array_equal(fast_p["input_ids"], ref_p["input_ids"])
            np.testing.assert_array_equal(fast_p["attention_mask"], ref_p["attention_mask"])
            np.testing.assert_array_equal(fast_p["article_token_mask"], ref_p["article_token_mask"])
            np.testing.assert_allclose(fast_p["token_weights"], ref_p["token_weights"], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(fast_p["macro_vec"], ref_p["macro_vec"], rtol=1e-5, atol=1e-5)
            assert fast_p["market_skipped"] == ref_p["market_skipped"]

    return pd.DataFrame(records)


def _attach_n3_n6_targets(
    stream_df: pd.DataFrame,
    model_id: str,
    *,
    labels_df: pd.DataFrame,
    config: dict[str, Any],
    label_name: str,
) -> pd.DataFrame:
    """Attach strictly causal per-asset target arrays and `max_label_end` onto a pre-packed market stream."""
    asset_ids = resolve_model_assets(model_id, config)
    lbl_sub = labels_df.loc[
        (labels_df["label_name"] == label_name) & (labels_df["asset_id"].isin(asset_ids))
    ]
    lbl_by_rt: dict[pd.Timestamp, dict[str, tuple[float, pd.Timestamp]]] = {}
    for row in lbl_sub.itertuples(index=False):
        rt_k = _to_utc_ts(row.run_time)
        fv = float(row.value) if pd.notna(row.value) else float("nan")
        if math.isfinite(fv):
            lbl_by_rt.setdefault(rt_k, {})[str(row.asset_id)] = (fv, _to_utc_ts(row.label_end_time))

    out = stream_df.copy()
    targets_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    has_lbl_list: list[bool] = []
    max_end_list: list[pd.Timestamp | None] = []

    for rt_raw in out["run_time"].tolist():
        rt = _to_utc_ts(rt_raw)
        y_row = np.zeros((len(asset_ids),), dtype=np.float32)
        m_row = np.zeros((len(asset_ids),), dtype=np.float32)
        max_end: pd.Timestamp | None = None
        rt_lbls = lbl_by_rt.get(rt, {})
        for j, aid in enumerate(asset_ids):
            if aid in rt_lbls:
                val, end_ts = rt_lbls[aid]
                y_row[j] = np.float32(val)
                m_row[j] = 1.0
                max_end = end_ts if (max_end is None or end_ts > max_end) else max_end
        targets_list.append(y_row)
        masks_list.append(m_row)
        has_lbl_list.append(bool(m_row.sum() > 0.0))
        max_end_list.append(max_end)

    out["target"] = targets_list
    out["target_mask"] = masks_list
    out["has_label"] = has_lbl_list
    out["max_label_end"] = max_end_list
    return out


def _score_n3_n6_from_packed(
    model: _BaseNewsLoRAModel,
    packed_rows: pd.DataFrame,
    *,
    fold_id: str,
    trained_through: pd.Timestamp,
) -> pd.DataFrame:
    """Emit SCORES_SCHEMA OOF predictions for N3..N6 from pre-packed validation rows (batched + right-pad trimmed)."""
    rows: list[dict[str, Any]] = []
    tt = _to_utc_ts(trained_through)
    recs = list(packed_rows.itertuples(index=False))
    if not recs:
        df_empty = pd.DataFrame(columns=list(SCORES_COLUMNS))
        return coerce_utc_timestamps(df_empty, ("run_time", "trained_through"))

    eval_bs = max(1, int(model.config.get("training", {}).get("eval_batch_size", 8)))
    missing_vals = model.head.learned_missing_value.detach().cpu().to(torch.float64).numpy().copy()
    if not np.isfinite(missing_vals).all():
        raise RuntimeError(f"{model.model_id} learned_missing_value contains non-finite entries.")

    dev = next(model.head.parameters()).device
    model.backbone.activate_adapter(model.adapter_name)
    model.backbone.eval()
    model.head.eval()

    n_recs = len(recs)
    preds_by_idx: list[tuple[np.ndarray, int] | None] = [None] * n_recs
    active_indices: list[int] = []

    for i, rec in enumerate(recs):
        packed = rec.packed
        market_skipped = int(float(packed.get("market_skipped", 0.0)) > 0.5)
        if market_skipped == 1:
            preds_by_idx[i] = (missing_vals, 1)
        else:
            active_indices.append(i)

    with torch.inference_mode():
        for start in range(0, len(active_indices), eval_bs):
            chunk_idx = active_indices[start : start + eval_bs]
            arrs = collate_packed_samples([recs[i].packed for i in chunk_idx])
            batch = _slice_n36_minibatch(arrs, slice(0, len(chunk_idx)), dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                out = model._forward_batch(batch).detach().cpu().to(torch.float64).numpy()
            if not np.isfinite(out).all():
                raise RuntimeError(f"{model.model_id} produced non-finite output value(s).")
            for local_j, rec_i in enumerate(chunk_idx):
                packed = recs[rec_i].packed
                all_art_missing = bool(packed.get("all_articles_missing", True))
                n2_missing = int(float(packed.get("n2_missing", 1.0)) > 0.5)
                mf = 1 if (all_art_missing or n2_missing == 1) else 0
                preds_by_idx[rec_i] = (out[local_j].reshape(len(model.asset_ids)), mf)

    for i, rec in enumerate(recs):
        rt = _to_utc_ts(rec.run_time)
        pair = preds_by_idx[i]
        assert pair is not None
        vals, mf = pair
        for aid, v in zip(model.asset_ids, vals):
            rows.append(
                {
                    "run_time": rt,
                    "model_id": model.model_id,
                    "output_name": model.output_name,
                    "asset_id": str(aid),
                    "value": float(v),
                    "missing_flag": int(mf),
                    "fold_id": fold_id,
                    "trained_through": tt,
                }
            )
    df = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
    df = coerce_utc_timestamps(df, ("run_time", "trained_through"))
    df["value"] = df["value"].astype("float64")
    df["missing_flag"] = df["missing_flag"].astype("int8")
    validate_oof_scores(df, enforce_oof_gap=True, allow_live=False)
    return df


def run_news_lane(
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
    selected_models: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute Stage 2 News lane (`N2 -> N3, N4, N5, N6` + LLM redaction memorization audit)."""
    t0 = time.perf_counter()
    if not is_fake:
        require_data_gate(gate_path=gate_path)
    eff_device = "cpu" if is_fake else enforce_cpu_when_locked(device)
    sel_models, explicit_sel = _parse_lane_models(selected_models, NEWS_LANE_MODELS)

    oof_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    prior_news_json: dict[str, Any] = {}
    prior_json_path = reports_dir / "W3_stage2_news.json"
    if not is_fake and prior_json_path.is_file():
        try:
            prior_news_json = json.loads(prior_json_path.read_text(encoding="utf-8"))
        except Exception:
            prior_news_json = {}

    articles_path = clean_dir / "articles.parquet"
    series_path = clean_dir / ("series.parquet" if is_fake else "series_core.parquet")
    if not series_path.is_file():
        series_path = clean_dir / "series.parquet"

    print(
        f"[News Lane] Loading strictly pre-sealed articles, macro series, and labels (< {SEALED_START_UTC}) "
        f"for models={sorted(sel_models)} on device={eff_device}...",
        flush=True,
    )
    articles_df = load_presealed_articles(articles_path, is_fake=is_fake)
    n36_cfg = load_n3_n6_config(tiny=tiny or is_fake)
    if is_fake:
        n36_cfg = _apply_fast_smoke_overrides(n36_cfg)
    else:
        # Per W3_vram_cuda0.md: batch_size=2 + grad_accum_steps=2 with max_context_tokens=512
        # + dynamic right-padding trimming keeps 4-bit NF4 Qwen3-8B strictly inside 11.94 GB VRAM
        # (~8.2 GB peak, 0 WDDM spillover) across all walk-forward folds + redaction audit + live fits.
        inp_sec = n36_cfg.setdefault("inputs", {})
        inp_sec["max_context_tokens"] = 512
        inp_sec["max_articles"] = 24
        tr_sec = n36_cfg.setdefault("training", {})
        tr_sec["batch_size"] = 2
        tr_sec["grad_accum_steps"] = 2
        tr_sec["eval_batch_size"] = 8
        tr_sec["max_epochs"] = int(tr_sec.get("max_epochs", 2))
        tr_sec["max_train_samples"] = int(tr_sec.get("max_train_samples", 192))
        tr_sec["lr"] = float(tr_sec.get("lr", 0.00015))
        tr_sec["weight_decay"] = float(tr_sec.get("weight_decay", 0.05))

    macro_fields = list(get_flat_macro_fields(n36_cfg))
    series_df = load_presealed_series(series_path, is_fake=is_fake, fields=macro_fields)
    labels_df = load_presealed_labels(
        labels_path,
        is_fake=is_fake,
        label_names=(
            "n2_equities_switch",
            "n2_crypto_switch",
            "scaled_5d_return",
            "scaled_7d_return",
            "equity_risk_10d_sharpe",
            "crypto_alt_rel_14d",
            "raw_5d_return",
            "raw_7d_return",
        ),
    )
    avail_label_names = set(labels_df["label_name"].astype(str).unique())

    in_mem_decisions: dict[str, str] = {}
    n1_oof, n1_src = resolve_upstream_oof_table(
        "N1",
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

    # -------------------------
    # Step 1: Model N2
    # -------------------------
    t_n2_start = time.perf_counter()
    n2_cfg = load_n2_config(tiny=tiny or is_fake)
    if is_fake:
        n2_cfg = _apply_fast_smoke_overrides(n2_cfg)
    else:
        # Use ModernBERT-base (configs/models/n2.yaml hf_alternatives[0], Apache-2.0, fp32 master
        # weights + native bf16 AMP + fast Rust tokenizer); deberta-v3-small ships fp16 safetensors
        # weights that overflow unscaled AdamW into NaN.
        n2_arch = n2_cfg.setdefault("architecture", {})
        n2_arch["hf_backbone"] = "answerdotai/ModernBERT-base"
        n2_inp = n2_cfg.setdefault("inputs", {})
        n2_inp["max_seq_len"] = 128
        n2_inp["max_articles"] = 24
        n2_tr = n2_cfg.setdefault("training", {})
        n2_tr["batch_size"] = 8
        n2_tr["max_epochs"] = 2
        n2_tr["max_train_samples"] = 512

    print("[News Lane] Aligning and pre-collating Model N2 windows...", flush=True)
    n2_aligned = _build_n2_aligned_table(articles_df, n1_oof, labels_df, n2_cfg, usable_end=usable_end)
    n2_folds = _build_news_walkforward_folds(
        n2_aligned["run_time"],
        model_id="N2",
        purge_gap_trading_days=int(n2_cfg.get("purge_gap_trading_days", 10)),
        min_train_years=min_train_years,
        is_fake=is_fake,
    )

    n2_oof_path = oof_dir / "N2_oof.parquet"
    n2_base_path = baselines_dir / "N2_baseline_oof.parquet"
    n2_ckpt_dir = models_dir / "N2"
    n2_rt_ser = n2_aligned["run_time"]
    expected_n2_oof_rows = 2 * sum(
        int(((n2_rt_ser >= f.val_start) & (n2_rt_ser <= f.val_end)).sum()) for f in n2_folds
    )

    force_retrain_n2 = bool(explicit_sel and ("N2" in sel_models))
    allow_reuse_n2 = (not is_fake) and (not force_retrain_n2) and ((not tiny) or ("N2" not in sel_models))
    reused_n2 = False
    if (
        allow_reuse_n2
        and n2_oof_path.is_file()
        and (n2_ckpt_dir / "weights.pt").is_file()
        and n2_base_path.is_file()
    ):
        try:
            cand_n2_oof = load_presealed_oof_scores(n2_oof_path, is_fake=False, enforce_oof_gap=True)
            if len(cand_n2_oof) == expected_n2_oof_rows:
                _ = score_n2(
                    N2MarketDeciderModel.load(n2_ckpt_dir),
                    articles_df.iloc[:0],
                    None,
                    [usable_end],
                    fold_id="live",
                    trained_through=usable_end,
                    enforce_oof_gap=False,
                )
                n2_oof_df = cand_n2_oof
                n2_base_df = load_presealed_oof_scores(n2_base_path, is_fake=False, enforce_oof_gap=True)
                n2_fold_summaries = [
                    {
                        "fold_id": f.fold_id,
                        "val_rows": int(((n2_rt_ser >= f.val_start) & (n2_rt_ser <= f.val_end)).sum()),
                        "train_end": f.train_end.isoformat(),
                        "val_start": f.val_start.isoformat(),
                        "val_end": f.val_end.isoformat(),
                        "reused_completed_oof": True,
                    }
                    for f in n2_folds
                ]
                n2_eval = _evaluate_n2_against_baseline(n2_oof_df, n2_base_df, n2_aligned)
                n2_eval["upstream_sources"] = {"N1": n1_src}
                n2_eval["folds"] = n2_fold_summaries
                n2_eval["checkpoint"] = str(n2_ckpt_dir)
                in_mem_decisions["N2"] = str(n2_eval["decision"])
                reused_n2 = True
                print(
                    f"[News Lane][N2] Reusing verified pre-sealed N2_oof.parquet ({len(n2_oof_df)} rows) "
                    f"& models/wave3/N2 checkpoint: brier={n2_eval['overall_model'].get('brier_score'):.4f} "
                    f"vs base={n2_eval['overall_baseline'].get('brier_score'):.4f} -> {n2_eval['decision']}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[News Lane][N2] Existing N2 artifact check failed ({exc}); retraining N2...", flush=True)
            reused_n2 = False

    if not reused_n2:
        n2_proto = N2MarketDeciderModel(config=n2_cfg)
        n2_vocab = n2_proto.arch_cfg.vocab_size
        if n2_proto.arch_cfg.mode == "hf" and n2_proto.tokenizer is None:
            n2_vocab = int((n2_proto.arch_cfg.hf_config_dict or {}).get("vocab_size", 1024))
        n2_collated_all = _precollate_n2_all_windows(
            n2_aligned["window"].tolist(),
            max_articles=n2_proto.arch_cfg.max_articles,
            max_seq_len=n2_proto.arch_cfg.max_seq_len,
            vocab_size=n2_vocab,
            tokenizer=n2_proto.tokenizer,
        )
        n2_shared_tok = n2_proto.tokenizer
        del n2_proto

        n2_oof_parts: list[pd.DataFrame] = []
        n2_base_parts: list[pd.DataFrame] = []
        n2_base_model = AlwaysBothDeciderBaseline()
        need_n2_base_gen = is_fake or (not n2_base_path.is_file())
        n2_fold_summaries = []

        n2_eq_end = pd.to_datetime(n2_aligned["eq_end"], utc=True)
        n2_cr_end = pd.to_datetime(n2_aligned["cr_end"], utc=True)
        n2_eq_mask_all = n2_aligned["eq_mask"].to_numpy(dtype=np.float32) > 0.5
        n2_cr_mask_all = n2_aligned["cr_mask"].to_numpy(dtype=np.float32) > 0.5
        n2_targets_all = np.column_stack(
            [n2_aligned["eq_target"].to_numpy(dtype=np.float32), n2_aligned["cr_target"].to_numpy(dtype=np.float32)]
        )

        for fold_i, fold in enumerate(n2_folds):
            in_tr_time = ((n2_rt_ser >= fold.train_start) & (n2_rt_ser <= fold.train_end)).to_numpy()
            eq_ok = in_tr_time & n2_eq_mask_all & (n2_eq_end <= fold.train_end).to_numpy()
            cr_ok = in_tr_time & n2_cr_mask_all & (n2_cr_end <= fold.train_end).to_numpy()
            tr_idx = np.nonzero(eq_ok | cr_ok)[0]
            va_mask = ((n2_rt_ser >= fold.val_start) & (n2_rt_ser <= fold.val_end)).to_numpy()
            va_idx = np.nonzero(va_mask)[0]
            if len(tr_idx) == 0 or len(va_idx) == 0:
                continue

            tr_tmask = np.column_stack([eq_ok[tr_idx], cr_ok[tr_idx]]).astype(np.float32)
            va_rows = n2_aligned.iloc[va_idx]

            n2_model = N2MarketDeciderModel(config=n2_cfg)
            if n2_shared_tok is not None:
                n2_model.tokenizer = n2_shared_tok
            if not is_fake and hasattr(n2_model.net.article_encoder, "backbone"):
                n2_model.net.article_encoder.backbone.gradient_checkpointing_enable()
            fit_m = _fit_n2_minibatched(
                n2_model,
                n2_collated_all,
                tr_idx,
                n2_targets_all[tr_idx],
                tr_tmask,
                trained_through=fold.train_end,
                device=eff_device,
                smoke=is_fake,
                gate_path=gate_path,
            )
            oof_part = _score_n2_fast(
                n2_model,
                n2_collated_all,
                va_idx,
                va_rows,
                fold_id=fold.fold_id,
                trained_through=fold.train_end,
            )
            n2_oof_parts.append(oof_part)
            del n2_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if need_n2_base_gen:
                for rt in va_rows["run_time"].tolist():
                    n2_base_parts.append(
                        n2_base_model.predict(
                            run_time=rt,
                            score_inputs={"N1": None},
                            raw_inputs={"filtered_articles": None},
                            fold_id=fold.fold_id,
                            trained_through=fold.train_end,
                        )
                    )
            n2_fold_summaries.append(
                {
                    "fold_id": fold.fold_id,
                    "train_rows": int(len(tr_idx)),
                    "val_rows": int(len(va_idx)),
                    "train_end": fold.train_end.isoformat(),
                    "val_start": fold.val_start.isoformat(),
                    "val_end": fold.val_end.isoformat(),
                    "fit_metrics": fit_m,
                }
            )
            print(
                f"[News Lane][N2] Fold {fold_i + 1}/{len(n2_folds)} ({fold.fold_id}): "
                f"train={len(tr_idx)}, val={len(va_idx)}, loss={fit_m['initial_loss']:.4f}->{fit_m['final_loss']:.4f}",
                flush=True,
            )

        if not n2_oof_parts:
            raise RuntimeError("N2 produced zero walk-forward OOF predictions.")

        n2_oof_df = pd.concat(n2_oof_parts, ignore_index=True)
        save_scores(n2_oof_df, n2_oof_path, enforce_oof_gap=True, allow_live=False)

        if not need_n2_base_gen:
            n2_base_df = load_presealed_oof_scores(n2_base_path, is_fake=False, enforce_oof_gap=True)
        else:
            n2_base_df = pd.concat(n2_base_parts, ignore_index=True)
            save_scores(n2_base_df, n2_base_path, enforce_oof_gap=True, allow_live=False)

        n2_eval = _evaluate_n2_against_baseline(n2_oof_df, n2_base_df, n2_aligned)
        n2_eval["upstream_sources"] = {"N1": n1_src}
        n2_eval["folds"] = n2_fold_summaries
        in_mem_decisions["N2"] = str(n2_eval["decision"])
        print(
            f"[News Lane][N2] OOF complete in {time.perf_counter() - t_n2_start:.1f}s: "
            f"rows={len(n2_oof_df)}, brier={n2_eval['overall_model'].get('brier_score'):.4f} "
            f"vs base={n2_eval['overall_baseline'].get('brier_score'):.4f} -> {n2_eval['decision']}",
            flush=True,
        )

        # Final pre-sealed live N2 checkpoint
        fin_eq_ok = n2_eq_mask_all & (n2_eq_end <= usable_end).to_numpy()
        fin_cr_ok = n2_cr_mask_all & (n2_cr_end <= usable_end).to_numpy()
        fin_idx = np.nonzero(fin_eq_ok | fin_cr_ok)[0]
        if len(fin_idx) == 0:
            fin_idx = np.arange(len(n2_aligned), dtype=np.int64)
            fin_tmask = np.column_stack([n2_eq_mask_all, n2_cr_mask_all]).astype(np.float32)
        else:
            fin_tmask = np.column_stack([fin_eq_ok[fin_idx], fin_cr_ok[fin_idx]]).astype(np.float32)

        final_n2_model = N2MarketDeciderModel(config=n2_cfg)
        if n2_shared_tok is not None:
            final_n2_model.tokenizer = n2_shared_tok
        if not is_fake and hasattr(final_n2_model.net.article_encoder, "backbone"):
            final_n2_model.net.article_encoder.backbone.gradient_checkpointing_enable()
        _fit_n2_minibatched(
            final_n2_model,
            n2_collated_all,
            fin_idx,
            n2_targets_all[fin_idx],
            fin_tmask,
            trained_through=usable_end,
            device=eff_device,
            smoke=is_fake,
            gate_path=gate_path,
        )
        final_n2_ckpt = final_n2_model.save(models_dir / "N2")
        del final_n2_model, n2_collated_all
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _ = score_n2(
            N2MarketDeciderModel.load(final_n2_ckpt),
            articles_df.iloc[:0],
            None,
            [usable_end],
            fold_id="live",
            trained_through=usable_end,
            enforce_oof_gap=False,
        )
        n2_eval["checkpoint"] = str(final_n2_ckpt)

    # -------------------------
    # Step 2: Shared N3, N4, N5, N6 + LLM Redaction Check
    # -------------------------
    selected_n36 = [m for m in N3_N6_IDS if m in sel_models]
    prior_models_rep = dict(prior_news_json.get("models", {})) if isinstance(prior_news_json.get("models"), Mapping) else {}
    prior_mem_audit = dict(prior_news_json.get("memorization_audit", {})) if isinstance(prior_news_json.get("memorization_audit"), Mapping) else {}

    if not selected_n36:
        preserved_n36 = {mid: prior_models_rep[mid] for mid in N3_N6_IDS if mid in prior_models_rep}
        elapsed = time.perf_counter() - t0
        report_payload = _json_ready(
            {
                "stage": "W3_stage2_news",
                "lane": "news",
                "sealed_start_utc": SEALED_START_UTC,
                "usable_end_utc": usable_end.isoformat(),
                "device": eff_device,
                "is_fake": is_fake,
                "selected_models": sorted(sel_models),
                "elapsed_sec": round(elapsed, 3),
                "models": {"N2": n2_eval, **preserved_n36},
                "memorization_audit": prior_mem_audit,
            }
        )
        json_path = reports_dir / "W3_stage2_news.json"
        md_path = reports_dir / "W3_stage2_news.md"
        json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        md_path.write_text(_render_news_markdown(report_payload), encoding="utf-8")
        print(f"[News Lane] Complete (N2-only) in {elapsed:.1f}s. Reports written to {md_path} & {json_path}.", flush=True)
        return report_payload

    n2_for_n36, n2_src = resolve_upstream_oof_table(
        "N2",
        oof_dir=oof_dir,
        baselines_dir=baselines_dir,
        reports_dir=reports_dir,
        use_kept_or_baseline=use_kept_or_baseline,
        is_fake=is_fake,
        in_memory_decisions=in_mem_decisions,
    )
    _ = aggregate_scores([oof_dir / "N1_oof.parquet", n2_oof_path], enforce_oof_gap=True, allow_live=False)

    if tiny or is_fake or not eff_device.lower().startswith("cuda"):
        n36_dev_map: Any = "auto"
    else:
        dev_idx = int(eff_device.split(":")[1]) if ":" in eff_device else 0
        n36_dev_map = {"": dev_idx}
    print(f"[News Lane] Loading shared 4-bit NF4 Qwen/Qwen3-8B + 4 LoRA adapters onto {eff_device}...", flush=True)
    shared_models = build_shared_n3_n6_models(
        n36_cfg,
        gate_path=None if is_fake else gate_path,
        device_map=n36_dev_map,
    )
    init_adapter_snaps = _snapshot_initial_adapter_states(shared_models)
    existing_adapters_dir = models_dir / "n3_n6" / "adapters"
    for mid in N3_N6_IDS:
        if mid not in selected_n36 and (existing_adapters_dir / f"{mid}.pt").is_file():
            try:
                saved_payload = torch.load(existing_adapters_dir / f"{mid}.pt", map_location="cpu", weights_only=True)
                shared_models[mid].load_adapter_payload(saved_payload)
            except Exception:
                pass
    shared_tokenizer = shared_models["N3"].get_tokenizer()

    # Market-specific run_time grids matching Stage 0 baselines (`SPY` for N3/N5, `BTC/USD` for N4/N6)
    eq_bench = str(n2_cfg.get("equities_asset_id", "SPY"))
    cr_bench = str(n2_cfg.get("crypto_asset_id", "BTC/USD"))
    eq_rts = sorted(
        pd.DatetimeIndex(
            labels_df.loc[
                (labels_df["asset_id"] == eq_bench)
                & (labels_df["label_name"] == "scaled_5d_return")
                & (labels_df["run_time"] <= usable_end),
                "run_time",
            ].unique()
        )
    )
    cr_rts = sorted(
        pd.DatetimeIndex(
            labels_df.loc[
                (labels_df["asset_id"] == cr_bench)
                & (labels_df["label_name"] == "scaled_7d_return")
                & (labels_df["run_time"] <= usable_end),
                "run_time",
            ].unique()
        )
    )
    if not eq_rts:
        eq_rts = sorted(pd.DatetimeIndex(n2_aligned["run_time"].unique()))
    if not cr_rts:
        cr_rts = sorted(pd.DatetimeIndex(n2_aligned["run_time"].unique()))

    purge_n36 = int(n36_cfg.get("purge_gap_trading_days", 10))
    eq_folds = _build_news_walkforward_folds(
        eq_rts,
        model_id="N3",
        purge_gap_trading_days=purge_n36,
        min_train_years=min_train_years,
        is_fake=is_fake,
    )
    # Use union-anchored yearly folds for crypto (`N4`, `N6`) so 2019..2026 validation years match Stage 0
    cr_folds = n2_folds if not is_fake else _build_news_walkforward_folds(
        cr_rts,
        model_id="N4",
        purge_gap_trading_days=purge_n36,
        min_train_years=min_train_years,
        is_fake=True,
    )
    folds_by_mid: dict[str, list[WalkForwardFold]] = {
        "N3": eq_folds,
        "N4": cr_folds,
        "N5": eq_folds,
        "N6": cr_folds,
    }

    # Always score LexiconSentimentBaseline under the identical N2_oof switch, market-specific
    # decider_threshold (0.50 equities / 0.35 crypto), and filter_market_articles stream!
    need_lex_gen = True
    need_eq_stream = any(m in selected_n36 for m in ("N3", "N5"))
    need_cr_stream = any(m in selected_n36 for m in ("N4", "N6"))
    print("[News Lane] Filtering market article streams and pre-packing N3..N6 LLM contexts...", flush=True)
    t_pack0 = time.perf_counter()
    eq_articles_df = filter_market_articles(articles_df, market="equities", config=n36_cfg)
    cr_articles_df = filter_market_articles(articles_df, market="crypto", config=n36_cfg)

    eq_stream_df = (
        _prepack_n3_n6_market_stream(
            "equities",
            run_times=eq_rts,
            market_articles_df=eq_articles_df,
            series_df=series_df,
            n1_scores_df=n1_oof,
            n2_scores_df=n2_for_n36,
            config=n36_cfg,
            tokenizer=shared_tokenizer,
            redact_prompt_dates_and_symbols=False,
            need_baseline_windows=need_lex_gen,
        )
        if need_eq_stream
        else pd.DataFrame()
    )
    cr_stream_df = (
        _prepack_n3_n6_market_stream(
            "crypto",
            run_times=cr_rts,
            market_articles_df=cr_articles_df,
            series_df=series_df,
            n1_scores_df=n1_oof,
            n2_scores_df=n2_for_n36,
            config=n36_cfg,
            tokenizer=shared_tokenizer,
            redact_prompt_dates_and_symbols=False,
            need_baseline_windows=need_lex_gen,
        )
        if need_cr_stream
        else pd.DataFrame()
    )
    print(
        f"[News Lane] Pre-packed equities ({len(eq_stream_df)}) & crypto ({len(cr_stream_df)}) in {time.perf_counter() - t_pack0:.1f}s.",
        flush=True,
    )

    packed_by_mid: dict[str, pd.DataFrame] = {}
    label_spec_by_mid: dict[str, tuple[str, int]] = {}
    for mid in N3_N6_IDS:
        lbl_name, horizon = _resolve_n3_n6_label_spec(mid, avail_label_names)
        label_spec_by_mid[mid] = (lbl_name, horizon)
        if mid in selected_n36:
            base_stream = eq_stream_df if mid in ("N3", "N5") else cr_stream_df
            packed_by_mid[mid] = _attach_n3_n6_targets(
                base_stream,
                mid,
                labels_df=labels_df,
                config=n36_cfg,
                label_name=lbl_name,
            )

    lex_cfg_override = {
        "decider_threshold_equities": resolve_decider_threshold(n36_cfg, "equities"),
        "decider_threshold_crypto": resolve_decider_threshold(n36_cfg, "crypto"),
        "macro_sources": list(
            ((n36_cfg.get("inputs") or {}).get("macro_article_sources") or ("fed", "fed_fomc", "gdelt"))
        ),
    }
    oof_by_mid: dict[str, list[pd.DataFrame]] = {mid: [] for mid in selected_n36}
    base_by_mid: dict[str, list[pd.DataFrame]] = {mid: [] for mid in selected_n36}
    lex_baselines = {mid: LexiconSentimentBaseline(model_id=mid, config=lex_cfg_override) for mid in selected_n36}
    fold_stats_by_mid: dict[str, list[dict[str, Any]]] = {mid: [] for mid in selected_n36}

    for mid in selected_n36:
        m_folds = folds_by_mid[mid]
        model = shared_models[mid]
        p_df = packed_by_mid[mid]
        for fold_idx, fold in enumerate(m_folds):
            t_f0 = time.perf_counter()
            tr_df = p_df.loc[
                (p_df["run_time"] >= fold.train_start)
                & (p_df["run_time"] <= fold.train_end)
                & p_df["has_label"]
                & (p_df["max_label_end"].notna())
                & (p_df["max_label_end"] <= fold.train_end)
            ]
            va_df = p_df.loc[(p_df["run_time"] >= fold.val_start) & (p_df["run_time"] <= fold.val_end)]
            if tr_df.empty or va_df.empty:
                continue

            _reset_n3_n6_adapter_and_head(model, init_snapshots=init_adapter_snaps, seed=42 + fold_idx)
            ds = {
                "samples": tr_df["packed"].tolist(),
                "targets": np.stack(tr_df["target"].tolist(), axis=0),
                "target_mask": np.stack(tr_df["target_mask"].tolist(), axis=0),
                "run_times": tr_df["run_time"].tolist(),
                "label_end_times": tr_df["max_label_end"].tolist(),
                "trained_through": fold.train_end,
            }
            fit_m = _fit_n3_n6_minibatched(
                model,
                ds,
                device=eff_device,
                smoke=is_fake,
                gate_path=gate_path,
            )
            yr_suffix = fold.fold_id.split("_", 1)[1] if "_" in fold.fold_id else fold.fold_id
            fold_id_m = f"{mid}_{yr_suffix}"
            oof_part = _score_n3_n6_from_packed(
                model,
                va_df,
                fold_id=fold_id_m,
                trained_through=fold.train_end,
            )
            oof_by_mid[mid].append(oof_part)

            art_key = "equity_articles" if mid in ("N3", "N5") else "crypto_articles"
            for rec in va_df.itertuples(index=False):
                base_by_mid[mid].append(
                    lex_baselines[mid].predict(
                        run_time=rec.run_time,
                        score_inputs={"N1": rec.n1_win, "N2": rec.n2_win},
                        raw_inputs={art_key: rec.art_win},
                        fold_id=fold_id_m,
                        trained_through=fold.train_end,
                    )
                )
            fold_stats_by_mid[mid].append(
                {
                    "fold_id": fold_id_m,
                    "train_rows": int(len(tr_df)),
                    "val_rows": int(len(va_df)),
                    "train_end": fold.train_end.isoformat(),
                    "val_start": fold.val_start.isoformat(),
                    "val_end": fold.val_end.isoformat(),
                    "fit_metrics": fit_m,
                }
            )
            alpha_msg = (
                f", alpha={fit_m['mean_output_alpha']:.3f}"
                if "mean_output_alpha" in fit_m
                else ""
            )
            print(
                f"[News Lane][{mid}] Fold {fold_idx + 1}/{len(m_folds)} ({fold_id_m}) in {time.perf_counter() - t_f0:.1f}s: "
                f"train={len(tr_df)}, val={len(va_df)}, loss={fit_m['initial_loss']:.5f}->{fit_m['final_loss']:.5f}{alpha_msg}",
                flush=True,
            )

    # Pretrained-cutoff LLM memorization check (redacted company/ticker & date prompt vs unredacted)
    print("[News Lane] Running pretrained-cutoff redacted vs unredacted LLM memorization audit...", flush=True)
    eq_precutoff = [f for f in eq_folds if f.val_start <= PRETRAIN_CUTOFF_TS]
    cr_precutoff = [f for f in cr_folds if f.val_start <= PRETRAIN_CUTOFF_TS]
    eq_audit_fold = eq_precutoff[-1] if eq_precutoff else eq_folds[-1]
    cr_audit_fold = cr_precutoff[-1] if cr_precutoff else cr_folds[-1]

    redacted_articles = redact_articles_for_memorization_check(articles_df)
    red_eq_articles = filter_market_articles(redacted_articles, market="equities", config=n36_cfg)
    red_cr_articles = filter_market_articles(redacted_articles, market="crypto", config=n36_cfg)
    eq_audit_rts = [
        rt
        for rt in eq_rts
        if (eq_audit_fold.train_start <= rt <= eq_audit_fold.train_end)
        or (eq_audit_fold.val_start <= rt <= eq_audit_fold.val_end)
    ]
    cr_audit_rts = [
        rt
        for rt in cr_rts
        if (cr_audit_fold.train_start <= rt <= cr_audit_fold.train_end)
        or (cr_audit_fold.val_start <= rt <= cr_audit_fold.val_end)
    ]

    audit_mids = tuple(m for m in (("N3",) if is_fake else N3_N6_IDS) if m in selected_n36)
    red_eq_stream = (
        _prepack_n3_n6_market_stream(
            "equities",
            run_times=eq_audit_rts,
            market_articles_df=red_eq_articles,
            series_df=series_df,
            n1_scores_df=n1_oof,
            n2_scores_df=n2_for_n36,
            config=n36_cfg,
            tokenizer=shared_tokenizer,
            redact_prompt_dates_and_symbols=True,
            need_baseline_windows=False,
        )
        if any(m in audit_mids for m in ("N3", "N5"))
        else pd.DataFrame()
    )
    red_cr_stream = (
        red_eq_stream
        if is_fake
        else (
            _prepack_n3_n6_market_stream(
                "crypto",
                run_times=cr_audit_rts,
                market_articles_df=red_cr_articles,
                series_df=series_df,
                n1_scores_df=n1_oof,
                n2_scores_df=n2_for_n36,
                config=n36_cfg,
                tokenizer=shared_tokenizer,
                redact_prompt_dates_and_symbols=True,
                need_baseline_windows=False,
            )
            if any(m in audit_mids for m in ("N4", "N6"))
            else pd.DataFrame()
        )
    )

    prior_mem_models = (
        dict(prior_mem_audit.get("models", {}))
        if isinstance(prior_mem_audit.get("models"), Mapping)
        else {}
    )
    memorization_audit: dict[str, Any] = {
        "pretrained_cutoff_utc": PRETRAIN_CUTOFF_TS.isoformat(),
        "audit_fold_id": eq_audit_fold.fold_id,
        "equities_audit_fold": {
            "fold_id": eq_audit_fold.fold_id,
            "train_end": eq_audit_fold.train_end.isoformat(),
            "val_start": eq_audit_fold.val_start.isoformat(),
            "val_end": eq_audit_fold.val_end.isoformat(),
        },
        "crypto_audit_fold": {
            "fold_id": cr_audit_fold.fold_id,
            "train_end": cr_audit_fold.train_end.isoformat(),
            "val_start": cr_audit_fold.val_start.isoformat(),
            "val_end": cr_audit_fold.val_end.isoformat(),
        },
        "train_end": eq_audit_fold.train_end.isoformat(),
        "val_start": eq_audit_fold.val_start.isoformat(),
        "val_end": eq_audit_fold.val_end.isoformat(),
        "models": {
            mid: prior_mem_models[mid]
            for mid in N3_N6_IDS
            if (mid not in selected_n36) and (mid in prior_mem_models)
        },
    }
    for mid in audit_mids:
        lbl_name, horizon = label_spec_by_mid[mid]
        a_fold = eq_audit_fold if mid in ("N3", "N5") else cr_audit_fold
        r_stream = red_eq_stream if mid in ("N3", "N5") else red_cr_stream
        red_packed = _attach_n3_n6_targets(
            r_stream,
            mid,
            labels_df=labels_df,
            config=n36_cfg,
            label_name=lbl_name,
        )
        tr_r = red_packed.loc[
            (red_packed["run_time"] >= a_fold.train_start)
            & (red_packed["run_time"] <= a_fold.train_end)
            & red_packed["has_label"]
            & (red_packed["max_label_end"].notna())
            & (red_packed["max_label_end"] <= a_fold.train_end)
        ]
        va_r = red_packed.loc[
            (red_packed["run_time"] >= a_fold.val_start) & (red_packed["run_time"] <= a_fold.val_end)
        ]
        if not tr_r.empty and not va_r.empty:
            model = shared_models[mid]
            _reset_n3_n6_adapter_and_head(model, init_snapshots=init_adapter_snaps, seed=777 + N3_N6_IDS.index(mid))
            _fit_n3_n6_minibatched(
                model,
                {
                    "samples": tr_r["packed"].tolist(),
                    "targets": np.stack(tr_r["target"].tolist(), axis=0),
                    "target_mask": np.stack(tr_r["target_mask"].tolist(), axis=0),
                    "run_times": tr_r["run_time"].tolist(),
                    "label_end_times": tr_r["max_label_end"].tolist(),
                    "trained_through": a_fold.train_end,
                },
                device=eff_device,
                smoke=is_fake,
                gate_path=gate_path,
            )
            red_scores = _score_n3_n6_from_packed(
                model,
                va_r,
                fold_id=f"{mid}_redacted_audit",
                trained_through=a_fold.train_end,
            )
            red_sc = score_tracker_predictions(
                red_scores,
                labels_df,
                model_id=mid,
                output_name=model.output_name,
                label_name=lbl_name,
                horizon_days=horizon,
            )["overall"]
            unred_fold_df = pd.concat(oof_by_mid[mid], ignore_index=True)
            unred_fold_df = unred_fold_df.loc[
                (unred_fold_df["run_time"] >= a_fold.val_start) & (unred_fold_df["run_time"] <= a_fold.val_end)
            ]
            unred_sc = score_tracker_predictions(
                unred_fold_df,
                labels_df,
                model_id=mid,
                output_name=model.output_name,
                label_name=lbl_name,
                horizon_days=horizon,
            )["overall"]
            rmse_u = float(unred_sc.get("rmse", float("nan")))
            rmse_r = float(red_sc.get("rmse", float("nan")))
            acc_u = float(unred_sc.get("direction_accuracy", float("nan")))
            acc_r = float(red_sc.get("direction_accuracy", float("nan")))
            ic_u = float(unred_sc.get("spearman_ic", float("nan")))
            ic_r = float(red_sc.get("spearman_ic", float("nan")))
            memorization_audit["models"][mid] = {
                "audit_fold_id": a_fold.fold_id,
                "label_name": lbl_name,
                "unredacted_val": unred_sc,
                "redacted_val": red_sc,
                "rmse_gap_redacted_minus_unredacted": (
                    rmse_r - rmse_u if (math.isfinite(rmse_u) and math.isfinite(rmse_r)) else None
                ),
                "ic_gap_unredacted_minus_redacted": (
                    ic_u - ic_r if (math.isfinite(ic_u) and math.isfinite(ic_r)) else None
                ),
                "direction_acc_gap_unredacted_minus_redacted": (
                    acc_u - acc_r if (math.isfinite(acc_u) and math.isfinite(acc_r)) else None
                ),
                "memorization_suspect": bool(
                    math.isfinite(acc_u) and math.isfinite(acc_r) and (acc_u - acc_r) > 0.08
                ),
            }

    # Evaluate N3..N6 OOF vs LexiconSentimentBaseline & fit final live shared checkpoint
    n36_evals: dict[str, Any] = {}
    for mid in N3_N6_IDS:
        if mid not in selected_n36:
            if mid in prior_models_rep:
                n36_evals[mid] = prior_models_rep[mid]
            continue

        model = shared_models[mid]
        if not oof_by_mid[mid]:
            raise RuntimeError(f"{mid} produced zero walk-forward OOF predictions.")
        oof_df = pd.concat(oof_by_mid[mid], ignore_index=True)
        oof_path = oof_dir / f"{mid}_oof.parquet"
        save_scores(oof_df, oof_path, enforce_oof_gap=True, allow_live=False)

        base_path = baselines_dir / f"{mid}_baseline_oof.parquet"
        base_df = pd.concat(base_by_mid[mid], ignore_index=True)
        save_scores(base_df, base_path, enforce_oof_gap=True, allow_live=False)

        lbl_name, horizon = label_spec_by_mid[mid]
        cand_res = score_tracker_predictions(
            oof_df,
            labels_df,
            model_id=mid,
            output_name=model.output_name,
            label_name=lbl_name,
            horizon_days=horizon,
        )
        base_res = score_tracker_predictions(
            base_df,
            labels_df,
            model_id=mid,
            output_name=model.output_name,
            label_name=lbl_name,
            horizon_days=horizon,
        )
        keep = evaluate_keep_decision(
            cand_res["by_year"],
            base_res["by_year"],
            primary_metric="rmse",
            higher_is_better=False,
            horizon_days=horizon,
            overall_model_metrics=cand_res["overall"],
        )
        n36_evals[mid] = {
            "model_id": mid,
            "baseline_name": "n3_n6_lexicon_sentiment",
            "label_name": lbl_name,
            "horizon_days": horizon,
            "upstream_sources": {"N1": n1_src, "N2": n2_src},
            "n_oof_rows": int(len(oof_df)),
            "n_joined_eval_rows": cand_res["n_joined"],
            "n_baseline_joined_eval_rows": base_res["n_joined"],
            "overall_model": cand_res["overall"],
            "overall_baseline": base_res["overall"],
            "by_year_model": cand_res["by_year"],
            "by_year_baseline": base_res["by_year"],
            "folds": fold_stats_by_mid[mid],
            **keep,
        }
        print(
            f"[News Lane][{mid}] OOF vs baseline ({lbl_name}): rows={len(oof_df)}, "
            f"eval_rows={cand_res['n_joined']} (base={base_res['n_joined']}), "
            f"rmse={cand_res['overall'].get('rmse'):.4f} vs base={base_res['overall'].get('rmse'):.4f} "
            f"({keep['years_model_won']}/{keep['years_compared']} yrs) -> {keep['decision']}",
            flush=True,
        )

        # Final pre-sealed live fit for each selected adapter on shared backbone
        p_df = packed_by_mid[mid]
        fin_df = p_df.loc[p_df["has_label"] & p_df["max_label_end"].notna() & (p_df["max_label_end"] <= usable_end)]
        if fin_df.empty:
            fin_df = p_df.loc[p_df["has_label"]]
        _reset_n3_n6_adapter_and_head(model, init_snapshots=init_adapter_snaps, seed=100 + N3_N6_IDS.index(mid))
        _fit_n3_n6_minibatched(
            model,
            {
                "samples": fin_df["packed"].tolist(),
                "targets": np.stack(fin_df["target"].tolist(), axis=0),
                "target_mask": np.stack(fin_df["target_mask"].tolist(), axis=0),
                "run_times": fin_df["run_time"].tolist(),
                "label_end_times": fin_df["max_label_end"].tolist(),
                "trained_through": usable_end,
            },
            device=eff_device,
            smoke=is_fake,
            gate_path=gate_path,
        )

    shared_ckpt_dir = save_shared_n3_n6(shared_models, models_dir / "n3_n6")
    if is_fake or tiny:
        reloaded = load_shared_n3_n6(shared_ckpt_dir, gate_path=None if is_fake else gate_path)
        assert set(reloaded.keys()) == set(N3_N6_IDS)
    for mid in selected_n36:
        n36_evals[mid]["checkpoint"] = str(shared_ckpt_dir)

    elapsed = time.perf_counter() - t0
    report_payload = _json_ready(
        {
            "stage": "W3_stage2_news",
            "lane": "news",
            "sealed_start_utc": SEALED_START_UTC,
            "usable_end_utc": usable_end.isoformat(),
            "device": eff_device,
            "is_fake": is_fake,
            "selected_models": sorted(sel_models),
            "elapsed_sec": round(elapsed, 3),
            "models": {"N2": n2_eval, **n36_evals},
            "memorization_audit": memorization_audit,
        }
    )

    json_path = reports_dir / "W3_stage2_news.json"
    md_path = reports_dir / "W3_stage2_news.md"
    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_news_markdown(report_payload), encoding="utf-8")
    print(f"[News Lane] Complete in {elapsed:.1f}s. Reports written to {md_path} & {json_path}.", flush=True)
    return report_payload


def _fmt_news_cell(val: Any, digits: int = 4) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "YES" if val else "no"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    return f"{fv:.{digits}f}" if math.isfinite(fv) else "—"


def _render_news_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Wave 3 Stage 2 News Lane Report (`N2`, `N3`, `N4`, `N5`, `N6`)",
        "",
        f"- **Sealed Holdout Cutoff:** `{payload['sealed_start_utc']}` (`allow_sealed=False`)",
        f"- **Pre-Sealed Usable End:** `{payload['usable_end_utc']}`",
        f"- **Device:** `{payload['device']}` | **Elapsed:** `{payload['elapsed_sec']}s`",
        "",
        "## 1. Overall Scorecard & Keep / Fallback Decisions",
        "",
        "| Model | Target Label | Baseline | OOF Rows | Eval Rows | Primary Metric | Model Overall | Baseline Overall | Years Won / Total | Leak Alarm | Decision | Checkpoint |",
        "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | :---: | :---: | --- | --- |",
    ]
    for mid, info in payload["models"].items():
        pm = str(info["primary_metric"])
        ov_m = info.get("overall_model", {})
        ov_b = info.get("overall_baseline", {})
        lines.append(
            f"| `{mid}` | `{info.get('label_name', '—')}` | `{info['baseline_name']}` | "
            f"{int(info.get('n_oof_rows', 0)):,} | {int(info.get('n_joined_eval_rows', 0)):,} | `{pm}` | "
            f"{_fmt_news_cell(ov_m.get(pm))} | {_fmt_news_cell(ov_b.get(pm))} | "
            f"`{info['years_model_won']}/{info['years_compared']}` | `{info['leak_alarm']}` | "
            f"**{info['decision']}** | `{info['checkpoint']}` |"
        )

    lines.extend(["", "## 2. Year-by-Year Model vs Baseline Comparisons", ""])
    for mid, info in payload["models"].items():
        pm = str(info["primary_metric"])
        lines.extend(
            [
                f"### `{mid}` vs `{info['baseline_name']}` (`{pm}`, higher_is_better=`{info['higher_is_better']}`)",
                f"- **Reason:** {info.get('reason', '')}",
                "",
                f"| Year | Model `{pm}` | Baseline `{pm}` | Delta (Model - Base) | Model IC / LogLoss | Base IC / LogLoss | Model DirAcc | Winner | Leak Alarm |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
            ]
        )
        ym_map = info.get("by_year_model", {})
        yb_map = info.get("by_year_baseline", {})
        for row in info.get("per_year", []):
            yr_k = str(row["year"])
            ym = ym_map.get(yr_k, ym_map.get(row["year"], {}))
            yb = yb_map.get(yr_k, yb_map.get(row["year"], {}))
            sec_m = ym.get("log_loss") if mid == "N2" else ym.get("spearman_ic")
            sec_b = yb.get("log_loss") if mid == "N2" else yb.get("spearman_ic")
            lines.append(
                f"| {row['year']} | {_fmt_news_cell(row.get('model_value'))} | "
                f"{_fmt_news_cell(row.get('baseline_value'))} | {_fmt_news_cell(row.get('delta'))} | "
                f"{_fmt_news_cell(sec_m)} | {_fmt_news_cell(sec_b)} | "
                f"{_fmt_news_cell(ym.get('direction_accuracy'))} | `{row.get('winner')}` | "
                f"{_fmt_news_cell(row.get('year_leak_alarm'))} |"
            )
        lines.append("")

    lines.extend(["## 3. Pretrained-Cutoff Anonymized / Redacted LLM Memorization Audit", ""])
    mem = payload.get("memorization_audit", {})
    lines.append(
        f"- **Pretrained Cutoff Reference:** `{mem.get('pretrained_cutoff_utc', PRETRAIN_CUTOFF_TS.isoformat())}`"
    )
    lines.extend(
        [
            "",
            "| Model | Audit Fold | Target Label | Unredacted RMSE | Redacted RMSE | RMSE Gap (Red - Unred) | Unredacted IC | Redacted IC | Unredacted DirAcc | Redacted DirAcc | DirAcc Gap (Unred - Red) | Memorization Suspect |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for mid, minfo in mem.get("models", {}).items():
        uv = minfo.get("unredacted_val", {})
        rv = minfo.get("redacted_val", {})
        lines.append(
            f"| `{mid}` | `{minfo.get('audit_fold_id', mem.get('audit_fold_id'))}` | `{minfo.get('label_name', '—')}` | "
            f"{_fmt_news_cell(uv.get('rmse'))} | {_fmt_news_cell(rv.get('rmse'))} | "
            f"{_fmt_news_cell(minfo.get('rmse_gap_redacted_minus_unredacted'))} | "
            f"{_fmt_news_cell(uv.get('spearman_ic'))} | {_fmt_news_cell(rv.get('spearman_ic'))} | "
            f"{_fmt_news_cell(uv.get('direction_accuracy'))} | {_fmt_news_cell(rv.get('direction_accuracy'))} | "
            f"{_fmt_news_cell(minfo.get('direction_acc_gap_unredacted_minus_redacted'))} | "
            f"**{_fmt_news_cell(minfo.get('memorization_suspect'))}** |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Lane 2 (`--lane trackers-macro`): P2 -> P3 -> P4 -> P5 -> X3 -> X4
# ---------------------------------------------------------------------------


def _ensure_p5_excess_labels(labels_df: pd.DataFrame, fat_caps: Sequence[str]) -> pd.DataFrame:
    """Ensure `scaled_5d_excess_return` exists in `labels_df`, deriving `stock - SPY` causally if absent."""
    has_direct = not labels_df.loc[
        (labels_df["label_name"] == "scaled_5d_excess_return") & (labels_df["asset_id"].isin(list(fat_caps)))
    ].empty
    if has_direct:
        return labels_df

    stocks = labels_df.loc[
        (labels_df["label_name"] == "scaled_5d_return") & (labels_df["asset_id"].isin(list(fat_caps)))
    ].dropna(subset=["value"])
    bench = labels_df.loc[
        (labels_df["label_name"] == "scaled_5d_return") & (labels_df["asset_id"] == "SPY")
    ].dropna(subset=["value"])
    if stocks.empty or bench.empty:
        return labels_df

    merged = stocks.merge(
        bench[["run_time", "value", "label_end_time"]].rename(
            columns={"value": "spy_val", "label_end_time": "spy_end"}
        ),
        on="run_time",
        how="inner",
    )
    if merged.empty:
        return labels_df

    synth = pd.DataFrame(
        {
            "asset_id": merged["asset_id"].astype(str),
            "run_time": merged["run_time"],
            "label_name": "scaled_5d_excess_return",
            "value": (merged["value"] - merged["spy_val"]).astype("float64"),
            "label_end_time": merged[["label_end_time", "spy_end"]].max(axis=1),
        },
        columns=list(LABELS_COLUMNS),
    )
    out = pd.concat([labels_df, synth], ignore_index=True)
    out = coerce_utc_timestamps(out, ("run_time", "label_end_time"))
    validate_labels(out)
    return out


def _generate_catboost_baseline_oof(
    model_id: str,
    *,
    folds: Sequence[WalkForwardFold],
    val_rts_by_fold: Mapping[str, Sequence[pd.Timestamp]],
    series_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    upstream_scores_df: pd.DataFrame,
    is_fake: bool,
    gate_path: Path | None,
) -> pd.DataFrame:
    """Fit & score deterministic CPU CatBoostTrackerBaseline across identical walk-forward folds."""
    parts: list[pd.DataFrame] = []
    spec = WIRING_TABLE[model_id]
    for fold in folds:
        val_rts = list(val_rts_by_fold.get(fold.fold_id, ()))
        if not val_rts:
            continue
        cb_model = build_tracker_baseline(model_id)
        if is_fake:
            cb_p = cb_model.config.setdefault("smoke_catboost_params", {})
            cb_p["iterations"] = 3
            cb_p["depth"] = 3
        tr_lbl = labels_df.loc[
            (labels_df["run_time"] >= fold.train_start)
            & (labels_df["run_time"] <= fold.train_end)
            & (labels_df["label_end_time"] <= fold.train_end)
        ]
        ds = build_tracker_dataset_from_tables(
            model_id,
            series_df,
            tr_lbl,
            scores_df=upstream_scores_df if spec.upstream_scores else None,
            config=cb_model.config,
            max_label_end_time=fold.train_end,
            max_samples=48 if is_fake else None,
            enforce_oof_gap=True,
        )
        ds["trained_through"] = fold.train_end
        if is_fake:
            cb_model.fit_smoke(ds)
        else:
            cb_model.fit(ds, gate_path=gate_path, device="cpu")

        from src.baselines.catboost_trackers import extract_tracker_raw_inputs_from_series

        for rt in val_rts:
            raw_inp = extract_tracker_raw_inputs_from_series(model_id, series_df, rt, cb_model.config)
            score_inp = {
                up_id: upstream_scores_df.loc[
                    (upstream_scores_df["model_id"] == up_id) & (upstream_scores_df["run_time"] <= rt)
                ]
                for up_id in spec.upstream_scores
            }
            parts.append(
                cb_model.predict(
                    run_time=rt,
                    score_inputs=score_inp,
                    raw_inputs=raw_inp,
                    fold_id=fold.fold_id,
                    trained_through=fold.train_end,
                )
            )
    if not parts:
        raise RuntimeError(f"CatBoost baseline OOF generation produced 0 rows for {model_id}.")
    out = pd.concat(parts, ignore_index=True)
    validate_oof_scores(out, enforce_oof_gap=True, allow_live=False)
    return out


def _generate_x4_trailing_mean_baseline_oof(
    *,
    folds: Sequence[WalkForwardFold],
    val_rts_by_fold: Mapping[str, Sequence[pd.Timestamp]],
    series_df: pd.DataFrame,
    economies: Sequence[str],
    gdp_field: str = "gdp_first_pub",
) -> pd.DataFrame:
    """Causal trailing first-published GDP persistence/mean baseline per economy for X4."""
    gdp = series_df.loc[(series_df["asset_id"].isin(list(economies))) & (series_df["field"] == gdp_field)].copy()
    gdp = (
        gdp.sort_values(["asset_id", "event_time", "known_time", "source", "value"])
        .drop_duplicates(subset=["asset_id", "event_time"], keep="first")
        .sort_values("known_time", kind="mergesort")
        .reset_index(drop=True)
    )
    rows: list[dict[str, Any]] = []
    for fold in folds:
        val_rts = list(val_rts_by_fold.get(fold.fold_id, ()))
        for raw_rt in val_rts:
            rt = _to_utc_ts(raw_rt)
            pit = gdp.loc[gdp["known_time"] <= rt]
            for econ in economies:
                sub = pit.loc[pit["asset_id"] == econ, "value"].dropna()
                if sub.empty:
                    val, mf = 0.0, 1
                else:
                    val = float(sub.tail(4).mean())
                    mf = 0 if math.isfinite(val) else 1
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": "X4",
                        "output_name": "gdp_projection",
                        "asset_id": str(econ),
                        "value": val if mf == 0 else 0.0,
                        "missing_flag": mf,
                        "fold_id": fold.fold_id,
                        "trained_through": fold.train_end,
                    }
                )
    out = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    out["value"] = out["value"].astype("float64")
    out["missing_flag"] = out["missing_flag"].astype("int8")
    validate_oof_scores(out, enforce_oof_gap=True, allow_live=False)
    return out


TRACKER_SERIES_FIELDS: tuple[str, ...] = (
    "open_1d",
    "high_1d",
    "low_1d",
    "close_1d",
    "volume_1d",
    "close_30m",
    "volume_30m",
    "us_10y_yield",
    "us_2y_yield",
    "fed_funds_rate",
    "sofr",
    "global_liquidity",
    "policy_rate",
    "eps_actual",
)

TRACKERS_MACRO_SERIES_FIELDS: tuple[str, ...] = (
    *TRACKER_SERIES_FIELDS,
    "dxy",
    "move_index",
    "crypto_etf_net_flow",
    "us_cpi_yoy",
    "us_unemployment",
    "us_real_estate",
    "aaii_bull_bear",
    "fear_greed_index",
    "cftc_sp500_net_pos",
    "cftc_btc_net_pos",
    "consumer_sentiment_umich",
    "fomc_tone",
    "foreign_cb_rate",
    "foreign_cb_sentiment",
    "us_gdp_qoq",
    "gdp_first_pub",
    "world_industrial_production",
)


def _load_trackers_macro_presealed_series(
    path: Path,
    *,
    core_assets: Sequence[str],
    is_fake: bool = False,
    sealed_start: pd.Timestamp = SEALED_START_TS,
) -> pd.DataFrame:
    """Load strictly pre-sealed series rows needed by P2..P5, X3, X4 via DuckDB pushdown."""
    if is_fake:
        return load_presealed_series(path, is_fake=True, sealed_start=sealed_start)

    field_ph = ", ".join(["?"] * len(TRACKERS_MACRO_SERIES_FIELDS))
    asset_ph = ", ".join(["?"] * len(core_assets))
    sql = (
        f"SELECT asset_id, event_time, known_time, field, value, source "
        f"FROM read_parquet(?) "
        f"WHERE known_time < ? AND event_time < ? "
        f"AND field IN ({field_ph}) "
        f"AND (field = 'eps_actual' OR asset_id IN ({asset_ph}))"
    )
    params: list[Any] = [
        str(path),
        sealed_start.to_pydatetime(),
        sealed_start.to_pydatetime(),
        *[str(f) for f in TRACKERS_MACRO_SERIES_FIELDS],
        *[str(a) for a in core_assets],
    ]
    con = duckdb.connect()
    try:
        df = con.execute(sql, params).df()
    finally:
        con.close()
    df = coerce_utc_timestamps(df, ("event_time", "known_time"))
    assert_strictly_presealed(df, ("event_time", "known_time"), table_name="series", sealed_start=sealed_start)
    return df.sort_values("known_time", kind="mergesort").reset_index(drop=True)


def _filter_series_for_tracker(
    model_id: str,
    series_df: pd.DataFrame,
    cfg: Mapping[str, Any],
    *,
    is_fake: bool = False,
) -> pd.DataFrame:
    """Restrict series_df to the exact asset universe & 15 fields consumed by tracker `model_id`."""
    keep_assets: set[str] = {"SPY", "MACRO", "BTC/USD", "ETH/USD", "SOL/USD"}
    assets_sec = cfg.get("assets", {})
    if isinstance(assets_sec, Mapping):
        for val in assets_sec.values():
            if isinstance(val, str):
                keep_assets.add(val)
            elif isinstance(val, (list, tuple, set)):
                keep_assets.update(str(x) for x in val)
    keep_assets.update(X4_ECONOMIES)
    mask = series_df["asset_id"].isin(keep_assets) & series_df["field"].isin(TRACKER_SERIES_FIELDS)
    if is_fake:
        cutoff_fake = pd.Timestamp("2025-03-10T00:00:00Z")
        mask = mask & (series_df["known_time"] >= cutoff_fake)
    return series_df.loc[mask].reset_index(drop=True)


def _filter_series_for_macro(series_df: pd.DataFrame, *, is_fake: bool = False) -> pd.DataFrame:
    """Drop unused OHLCV/intraday bars and pre-collapse first-published vintages for X3/X4."""
    drop_fields = ("close_30m", "volume_30m", "close_2h", "open_1d", "high_1d", "low_1d", "volume_1d")
    sub = series_df.loc[~series_df["field"].isin(drop_fields)]
    if not is_fake:
        macro_close_assets = {
            "SPY",
            "BTC/USD",
            "ETH/USD",
            "SOL/USD",
            "MSTR",
            "COIN",
            "MARA",
            "RIOT",
            "CLSK",
        }
        keep_mask = (sub["field"] != "close_1d") | sub["asset_id"].isin(macro_close_assets)
        sub = sub.loc[keep_mask]
        is_close = sub["field"] == "close_1d"
        close_part = (
            sub.loc[is_close]
            .sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"], kind="mergesort")
            .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="last")
        )
        fp_part = (
            sub.loc[~is_close]
            .sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"], kind="mergesort")
            .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
        )
        sub = pd.concat([fp_part, close_part], ignore_index=True).sort_values("known_time", kind="mergesort")
    return sub.reset_index(drop=True)


def _build_trackers_macro_walkforward_folds(
    timestamps: Sequence[pd.Timestamp] | pd.Series | pd.DatetimeIndex,
    *,
    model_id: str,
    purge_gap_trading_days: int = 10,
    min_train_years: int = 3,
    is_fake: bool = False,
    n_fake_blocks: int = 3,
) -> list[WalkForwardFold]:
    """Construct expanding walk-forward folds strictly `< SEALED_START_TS` with XNYS purge gap.

    Enforces `SEALED_START_TS` (`2026-06-28T00:00:00Z`) and `splitter.resolve_usable_end(DATASET_UPPER_BOUND_TS)`
    without triggering `contracts/folds.py::check_sealed_access`'s extra 183-day subtraction when passed
    timestamps already pre-filtered `< 2026-06-28T00:00:00Z`.
    """
    ser = pd.DatetimeIndex(pd.to_datetime(pd.Index(timestamps), utc=True)).dropna().unique().sort_values()
    if len(ser) == 0:
        raise ValueError(f"[{model_id}] Cannot build walk-forward folds from empty timestamps.")

    if not is_fake:
        if (ser >= SEALED_START_TS).any():
            bad_max = pd.Timestamp(ser.max()).tz_convert("UTC")
            raise SealedPeriodError(
                f"[{model_id}] Sealed holdout violation in walk-forward timestamps: "
                f"max={bad_max.isoformat()} >= {SEALED_START_TS.isoformat()}"
            )
        splitter = ExpandingWalkForwardSplitter(
            purge_gap_trading_days=purge_gap_trading_days,
            sealed_start=SEALED_START_UTC,
            model_id=model_id,
        )
        resolved_sealed = splitter.resolve_sealed_start(DATASET_UPPER_BOUND_TS)
        if resolved_sealed != SEALED_START_TS:
            raise SealedPeriodError(
                f"[{model_id}] Expected resolved sealed_start={SEALED_START_TS.isoformat()}, "
                f"got {resolved_sealed.isoformat()}."
            )
        usable_end = splitter.resolve_usable_end(DATASET_UPPER_BOUND_TS)
        usable = ser[ser <= usable_end]
    else:
        usable = ser

    if len(usable) < 4:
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
                if val_end >= SEALED_START_TS or train_end >= SEALED_START_TS:
                    raise SealedPeriodError(f"[{model_id}] Fold {val_yr} touched sealed holdout.")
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


def _concat_batch_dicts(chunks: Sequence[Any]) -> Any:
    """Recursively concatenate chunked tracker dataset dicts along sample axis 0."""
    first = chunks[0]
    if isinstance(first, Mapping):
        return {k: _concat_batch_dicts([c[k] for c in chunks]) for k in first}
    if isinstance(first, list):
        out: list[Any] = []
        for c in chunks:
            out.extend(c)
        return out
    if isinstance(first, np.ndarray):
        return np.concatenate([np.asarray(c) for c in chunks], axis=0)
    return first


class _CausalTrackerSeriesWindow:
    """O(log N) causal series windowing with exact pre-collapsed first-published macro vintages."""

    _INTRA_FIELDS = ("close_30m", "volume_30m")
    _DAILY_FIELDS = ("open_1d", "high_1d", "low_1d", "close_1d", "volume_1d")
    _DENSE_MACRO_FIELDS = ("us_10y_yield", "us_2y_yield", "fed_funds_rate", "sofr", "global_liquidity")

    def __init__(
        self,
        series_df: pd.DataFrame,
        *,
        intra_lookback: pd.Timedelta = pd.Timedelta(days=12),
        daily_lookback: pd.Timedelta = pd.Timedelta(days=145),
        dense_macro_lookback: pd.Timedelta = pd.Timedelta(days=365),
    ) -> None:
        intra_mask = series_df["field"].isin(self._INTRA_FIELDS)
        daily_mask = series_df["field"].isin(self._DAILY_FIELDS)
        sparse_raw = series_df.loc[~(intra_mask | daily_mask)]

        # Theorem: deduping first-published (`keep="first"`) prior to `known_time <= rt` is set-theoretically
        # identical to filtering `known_time <= rt` first and then deduping `keep="first"`.
        fp_sparse = (
            sparse_raw.sort_values(["asset_id", "field", "event_time", "known_time", "source", "value"], kind="mergesort")
            .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
            .sort_values("known_time", kind="mergesort")
            .reset_index(drop=True)
        )
        dense_m_mask = fp_sparse["field"].isin(self._DENSE_MACRO_FIELDS)

        self.intra_df = series_df.loc[intra_mask].sort_values("known_time", kind="mergesort").reset_index(drop=True)
        self.intra_ns = pd.to_datetime(self.intra_df["known_time"], utc=True).astype("int64").to_numpy()
        self.daily_df = series_df.loc[daily_mask].sort_values("known_time", kind="mergesort").reset_index(drop=True)
        self.daily_ns = pd.to_datetime(self.daily_df["known_time"], utc=True).astype("int64").to_numpy()

        self.dense_macro_df = fp_sparse.loc[dense_m_mask].reset_index(drop=True)
        self.dense_macro_ns = pd.to_datetime(self.dense_macro_df["known_time"], utc=True).astype("int64").to_numpy()
        self.infreq_macro_df = fp_sparse.loc[~dense_m_mask].reset_index(drop=True)
        self.infreq_macro_ns = pd.to_datetime(self.infreq_macro_df["known_time"], utc=True).astype("int64").to_numpy()

        self.intra_lookback = intra_lookback
        self.daily_lookback = daily_lookback
        self.dense_macro_lookback = dense_macro_lookback

    def slice_for_span(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        end_ns = int(end_ts.value)
        im_hi = int(np.searchsorted(self.infreq_macro_ns, end_ns, side="right"))
        im_win = self.infreq_macro_df.iloc[:im_hi]

        dm_lo = int(np.searchsorted(self.dense_macro_ns, int((start_ts - self.dense_macro_lookback).value), side="left"))
        dm_hi = int(np.searchsorted(self.dense_macro_ns, end_ns, side="right"))
        dm_win = self.dense_macro_df.iloc[dm_lo:dm_hi]

        d_lo = int(np.searchsorted(self.daily_ns, int((start_ts - self.daily_lookback).value), side="left"))
        d_hi = int(np.searchsorted(self.daily_ns, end_ns, side="right"))
        d_win = self.daily_df.iloc[d_lo:d_hi]

        i_lo = int(np.searchsorted(self.intra_ns, int((start_ts - self.intra_lookback).value), side="left"))
        i_hi = int(np.searchsorted(self.intra_ns, end_ns, side="right"))
        i_win = self.intra_df.iloc[i_lo:i_hi]

        return pd.concat([im_win, dm_win, d_win, i_win], ignore_index=True)


def _index_scores_by_runtime(scores_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    if scores_df.empty:
        return scores_df, np.array([], dtype=np.int64)
    s_sorted = scores_df.sort_values("run_time", kind="mergesort").reset_index(drop=True)
    rt_ns = pd.to_datetime(s_sorted["run_time"], utc=True).astype("int64").to_numpy()
    return s_sorted, rt_ns


def _slice_scores_for_span(
    s_sorted: pd.DataFrame,
    rt_ns: np.ndarray,
    *,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    lookback: pd.Timedelta = pd.Timedelta(days=45),
) -> pd.DataFrame:
    if s_sorted.empty:
        return s_sorted
    hi = int(np.searchsorted(rt_ns, int(end_ts.value), side="right"))
    if hi <= 0:
        return s_sorted.iloc[0:0]
    lo = int(np.searchsorted(rt_ns, int((start_ts - lookback).value), side="left"))
    if lo >= hi:
        lo = max(0, hi - 32)
    return s_sorted.iloc[lo:hi]


def _score_tracker_from_va_batch(
    mid: str,
    model: Any,
    va_batch: Mapping[str, Any],
    val_rts: Sequence[pd.Timestamp],
    *,
    fold_id: str,
    trained_through: pd.Timestamp,
    device: str,
) -> pd.DataFrame:
    """Emit SCORES_SCHEMA OOF predictions from pre-validated `va_batch` in one batched GPU forward pass."""
    rt_list = [_to_utc_ts(t) for t in val_rts]
    tt = _to_utc_ts(trained_through)
    rows: list[dict[str, Any]] = []

    if mid == "P2":
        preds = model.predict_tensor(
            score_inputs=va_batch["score_inputs"],
            raw_inputs=va_batch["raw_inputs"],
            run_times=rt_list,
            device=device,
            enforce_oof_gap=True,
            allow_live=False,
        )
        etf_miss = np.asarray(va_batch["raw_inputs"]["intl_etf_candles"]["etf_missing_flag"], dtype=np.float32)
        for b, rt in enumerate(rt_list):
            for idx, etf in enumerate(model.intl_etfs):
                mf = 1 if (np.isfinite(etf_miss[b, idx]) and etf_miss[b, idx] > 0.5) else 0
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": "P2",
                        "output_name": model.output_name,
                        "asset_id": etf,
                        "value": float(preds[b, idx]),
                        "missing_flag": np.int8(mf),
                        "fold_id": str(fold_id),
                        "trained_through": tt,
                    }
                )
    elif mid == "P3":
        preds = model.predict_tensor(
            score_inputs=va_batch["score_inputs"],
            raw_inputs=va_batch["raw_inputs"],
            run_times=rt_list,
            device=device,
            enforce_oof_gap=True,
            allow_live=False,
        )
        coin_miss = np.asarray(va_batch["raw_inputs"]["crypto_core_candles"]["coin_missing_flag"], dtype=np.float32)
        for b, rt in enumerate(rt_list):
            all_miss = bool(np.all((~np.isfinite(coin_miss[b])) | (coin_miss[b] > 0.5)))
            rows.append(
                {
                    "run_time": rt,
                    "model_id": "P3",
                    "output_name": model.output_name,
                    "asset_id": model.asset_id,
                    "value": float(preds[b]),
                    "missing_flag": np.int8(1 if all_miss else 0),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            )
    elif mid == "P4":
        preds = model.predict_tensor(
            score_inputs=va_batch["score_inputs"],
            raw_inputs=va_batch["raw_inputs"],
            run_times=rt_list,
            device=device,
            enforce_oof_gap=True,
            allow_live=False,
            track_usage=True,
        )
        comm_miss = np.asarray(
            va_batch["raw_inputs"]["commodity_candles"]["commodity_missing_flag"],
            dtype=np.float32,
        )
        for b, rt in enumerate(rt_list):
            c_vals: list[float] = []
            c_flags: list[int] = []
            for idx, comm in enumerate(model.commodities):
                val = float(preds[b, idx])
                mf = 1 if (np.isfinite(comm_miss[b, idx]) and comm_miss[b, idx] > 0.5) else 0
                c_vals.append(val)
                c_flags.append(mf)
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": "P4",
                        "output_name": model.commodity_output_name,
                        "asset_id": comm,
                        "value": val,
                        "missing_flag": np.int8(mf),
                        "fold_id": str(fold_id),
                        "trained_through": tt,
                    }
                )
            rows.append(
                {
                    "run_time": rt,
                    "model_id": "P4",
                    "output_name": model.market_output_name,
                    "asset_id": model.market_asset_id,
                    "value": float(np.mean(np.asarray(c_vals, dtype=np.float64))),
                    "missing_flag": np.int8(1 if all(f == 1 for f in c_flags) else 0),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            )
    else:
        preds = model.predict_tensor(
            score_inputs=va_batch["score_inputs"],
            raw_inputs=va_batch["raw_inputs"],
            run_times=rt_list,
            device=device,
            enforce_oof_gap=True,
            allow_live=False,
        )
        st_miss = np.asarray(va_batch["raw_inputs"]["fat_cap_candles"]["stock_missing_flag"], dtype=np.float32)
        for b, rt in enumerate(rt_list):
            for idx, sym in enumerate(model.fat_caps):
                mf = 1 if (np.isfinite(st_miss[b, idx]) and st_miss[b, idx] > 0.5) else 0
                rows.append(
                    {
                        "run_time": rt,
                        "model_id": "P5",
                        "output_name": model.output_name,
                        "asset_id": sym,
                        "value": float(preds[b, idx]),
                        "missing_flag": np.int8(mf),
                        "fold_id": str(fold_id),
                        "trained_through": tt,
                    }
                )

    out = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    out["missing_flag"] = out["missing_flag"].astype("int8")
    out["value"] = out["value"].astype("float64")
    validate_oof_scores(out, enforce_oof_gap=True, allow_live=False)
    return out


def _slice_x3_dataset_for_cutoff(full_ds: Mapping[str, Any], cutoff: pd.Timestamp) -> dict[str, Any]:
    rts = full_ds["run_times"]
    keep_idx = np.asarray([i for i, t in enumerate(rts) if t <= cutoff], dtype=np.int64)
    if keep_idx.size == 0:
        raise ValueError(f"Empty X3 training slice at cutoff {cutoff.isoformat()}.")
    kept_rts = [rts[int(i)] for i in keep_idx]
    return {
        "x": np.asarray(full_ds["x"])[keep_idx],
        "m": np.asarray(full_ds["m"])[keep_idx],
        "ref_values": np.asarray(full_ds["ref_values"])[keep_idx],
        "ref_mask": np.asarray(full_ds["ref_mask"])[keep_idx],
        "run_times": kept_rts,
        "trained_through": cutoff,
    }


def _score_x3_from_full_ds(
    model: X3GlobalHealthModel,
    full_ds: Mapping[str, Any],
    rt_to_idx: Mapping[pd.Timestamp, int],
    val_rts: Sequence[pd.Timestamp],
    *,
    fold_id: str,
    trained_through: pd.Timestamp,
) -> pd.DataFrame:
    """Emit batched SCORES_SCHEMA OOF rows for X3 directly from pre-extracted `full_ds`."""
    rt_list = [_to_utc_ts(t) for t in val_rts]
    tt = _to_utc_ts(trained_through)
    idx_arr = np.asarray([rt_to_idx[rt] for rt in rt_list], dtype=np.int64)
    x_val = np.asarray(full_ds["x"], dtype=np.float32)[idx_arr]
    m_val = np.asarray(full_ds["m"], dtype=np.float32)[idx_arr]
    scores_mat = model.transform_health_scores(x_val, m_val)
    scores_mat = np.where(np.isfinite(scores_mat), scores_mat, 0.0)
    all_miss = np.all(m_val > 0.5, axis=1)
    asset_id = str(model.config.get("asset_id", "MACRO"))

    rows: list[dict[str, Any]] = []
    for b, rt in enumerate(rt_list):
        mf = np.int8(1 if bool(all_miss[b]) else 0)
        for j, out_name in enumerate(model.output_names):
            rows.append(
                {
                    "run_time": rt,
                    "model_id": "X3",
                    "output_name": str(out_name),
                    "asset_id": asset_id,
                    "value": float(scores_mat[b, j]),
                    "missing_flag": mf,
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            )
    out = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    out["value"] = out["value"].astype("float64")
    out["missing_flag"] = out["missing_flag"].astype("int8")
    validate_oof_scores(out, enforce_oof_gap=True, allow_live=False)
    return out


def _slice_x4_dataset_for_fold(
    full_ds: Mapping[str, Any],
    *,
    train_start: pd.Timestamp | None,
    train_end: pd.Timestamp,
) -> dict[str, Any]:
    rts = full_ds["run_times"]
    ends = full_ds["label_end_times"]
    keep_idx = np.asarray(
        [
            i
            for i, (rt, et) in enumerate(zip(rts, ends))
            if (train_start is None or rt >= train_start) and rt <= train_end and et <= train_end
        ],
        dtype=np.int64,
    )
    if keep_idx.size == 0:
        raise ValueError(f"Empty X4 training slice at train_end={train_end.isoformat()}.")
    return {
        "daily_x": np.asarray(full_ds["daily_x"])[keep_idx],
        "daily_m": np.asarray(full_ds["daily_m"])[keep_idx],
        "monthly_x": np.asarray(full_ds["monthly_x"])[keep_idx],
        "monthly_m": np.asarray(full_ds["monthly_m"])[keep_idx],
        "quarterly_x": np.asarray(full_ds["quarterly_x"])[keep_idx],
        "quarterly_m": np.asarray(full_ds["quarterly_m"])[keep_idx],
        "x3_x": np.asarray(full_ds["x3_x"])[keep_idx],
        "x3_m": np.asarray(full_ds["x3_m"])[keep_idx],
        "econ_idx": np.asarray(full_ds["econ_idx"])[keep_idx],
        "y": np.asarray(full_ds["y"])[keep_idx],
        "run_times": [rts[int(i)] for i in keep_idx],
        "label_end_times": [ends[int(i)] for i in keep_idx],
        "trained_through": train_end,
    }


def _build_x4_pack_cache_and_dataset(
    macro_sorted: pd.DataFrame,
    macro_k_ns: np.ndarray,
    x3_sorted: pd.DataFrame,
    x3_rt_ns: np.ndarray,
    gdp_labels: pd.DataFrame,
    x4_cfg: dict[str, Any],
) -> tuple[dict[pd.Timestamp, dict[str, np.ndarray]], dict[str, Any]]:
    """Pre-extract per-`run_time` X4 MIDAS packs once and assemble `full_x4_ds`."""
    from src.models.x4.dataset import extract_x4_inputs_from_tables, inputs_to_x4_tensors

    if not x3_sorted.empty:
        validate_oof_scores(x3_sorted, enforce_oof_gap=True, allow_live=False)

    economies = tuple(x4_cfg.get("economies", X4_ECONOMIES))
    econ_to_idx = {e: i for i, e in enumerate(economies)}
    unique_rts = sorted(pd.DatetimeIndex(gdp_labels["run_time"].unique()))
    pack_cache: dict[pd.Timestamp, dict[str, np.ndarray]] = {}
    for rt_raw in unique_rts:
        rt = _to_utc_ts(rt_raw)
        m_win = _slice_df_time_window(macro_sorted, macro_k_ns, end_ts=rt, lookback=None)
        x3_win = _slice_scores_for_span(x3_sorted, x3_rt_ns, start_ts=rt, end_ts=rt)
        s_in, r_in = extract_x4_inputs_from_tables(m_win, x3_win, rt, x4_cfg)
        pack_cache[rt] = inputs_to_x4_tensors(s_in, r_in, rt, x4_cfg, strict_required=True)

    sub_labels = (
        gdp_labels.loc[gdp_labels["asset_id"].isin(economies)]
        .dropna(subset=["value"])
        .sort_values(["run_time", "asset_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    daily_x, daily_m = [], []
    monthly_x, monthly_m = [], []
    quarterly_x, quarterly_m = [], []
    x3_x, x3_m = [], []
    econ_idx_list, y_list, rt_list, end_list = [], [], [], []
    for row in sub_labels.itertuples(index=False):
        econ = str(row.asset_id)
        y_val = float(row.value)
        if econ not in econ_to_idx or not math.isfinite(y_val):
            continue
        rt = _to_utc_ts(row.run_time)
        end_t = _to_utc_ts(row.label_end_time)
        pack = pack_cache[rt]
        i = econ_to_idx[econ]
        daily_x.append(pack["daily_x"][i])
        daily_m.append(pack["daily_m"][i])
        monthly_x.append(pack["monthly_x"][i])
        monthly_m.append(pack["monthly_m"][i])
        quarterly_x.append(pack["quarterly_x"][i])
        quarterly_m.append(pack["quarterly_m"][i])
        x3_x.append(pack["x3_x"][i])
        x3_m.append(pack["x3_m"][i])
        econ_idx_list.append(i)
        y_list.append(y_val)
        rt_list.append(rt)
        end_list.append(end_t)

    full_ds = {
        "daily_x": np.stack(daily_x, axis=0),
        "daily_m": np.stack(daily_m, axis=0),
        "monthly_x": np.stack(monthly_x, axis=0),
        "monthly_m": np.stack(monthly_m, axis=0),
        "quarterly_x": np.stack(quarterly_x, axis=0),
        "quarterly_m": np.stack(quarterly_m, axis=0),
        "x3_x": np.stack(x3_x, axis=0),
        "x3_m": np.stack(x3_m, axis=0),
        "econ_idx": np.asarray(econ_idx_list, dtype=np.int64),
        "y": np.asarray(y_list, dtype=np.float32),
        "run_times": rt_list,
        "label_end_times": end_list,
        "trained_through": max(end_list),
    }
    return pack_cache, full_ds


def _score_x4_from_pack_cache(
    model: X4GDPProjectionModel,
    pack_cache: Mapping[pd.Timestamp, Mapping[str, np.ndarray]],
    val_rts: Sequence[pd.Timestamp],
    *,
    fold_id: str,
    trained_through: pd.Timestamp,
) -> pd.DataFrame:
    """Emit batched 10-economy SCORES_SCHEMA OOF rows for X4 directly from `pack_cache`."""
    if model.scaler is None:
        raise RuntimeError("X4 model must be fitted before scoring.")
    rt_list = [_to_utc_ts(t) for t in val_rts]
    tt = _to_utc_ts(trained_through)
    packs = [pack_cache[rt] for rt in rt_list]
    stacked = {
        k: np.concatenate([np.asarray(p[k]) for p in packs], axis=0)
        for k in (
            "daily_x",
            "daily_m",
            "monthly_x",
            "monthly_m",
            "quarterly_x",
            "quarterly_m",
            "x3_x",
            "x3_m",
            "econ_idx",
            "all_missing",
        )
    }
    tx = model.scaler.transform(stacked)
    dev = next(model.net.parameters()).device
    tensors = model._to_tensors(tx, stacked["econ_idx"], dev)
    model.net.eval()
    with torch.no_grad():
        preds = model.net(*tensors).cpu().numpy().astype(np.float64)
    preds = np.where(np.isfinite(preds), preds, 0.0).reshape(len(rt_list), len(model.economies))
    miss_mat = stacked["all_missing"].reshape(len(rt_list), len(model.economies))
    out_name = str(model.config.get("output_name", "gdp_projection"))

    rows: list[dict[str, Any]] = []
    for b, rt in enumerate(rt_list):
        for idx, econ in enumerate(model.economies):
            rows.append(
                {
                    "run_time": rt,
                    "model_id": "X4",
                    "output_name": out_name,
                    "asset_id": econ,
                    "value": float(preds[b, idx]),
                    "missing_flag": np.int8(1 if bool(miss_mat[b, idx]) else 0),
                    "fold_id": str(fold_id),
                    "trained_through": tt,
                }
            )
    out = pd.DataFrame(rows, columns=list(SCORES_COLUMNS))
    out = coerce_utc_timestamps(out, ("run_time", "trained_through"))
    out["value"] = out["value"].astype("float64")
    out["missing_flag"] = out["missing_flag"].astype("int8")
    validate_oof_scores(out, enforce_oof_gap=True, allow_live=False)
    return out


def run_trackers_macro_lane(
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
    selected_models: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute Stage 2 & 3 Trackers + Macro lane (`P2 -> P3 -> P4 -> P5 -> X3 -> X4`)."""
    t0 = time.perf_counter()
    if not is_fake:
        require_data_gate(gate_path=gate_path)
    eff_device = "cpu" if is_fake else enforce_cpu_when_locked(device)
    sel_models, _ = _parse_lane_models(selected_models, TRACKERS_MACRO_LANE_MODELS)

    oof_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    prior_tm_models: dict[str, Any] = {}
    prior_tm_path = reports_dir / "W3_stage2_3_trackers_macro.json"
    if not is_fake and prior_tm_path.is_file():
        try:
            raw_tm = json.loads(prior_tm_path.read_text(encoding="utf-8"))
            if isinstance(raw_tm.get("models"), Mapping):
                prior_tm_models = dict(raw_tm["models"])
        except Exception:
            prior_tm_models = {}

    series_path = clean_dir / ("series.parquet" if is_fake else "series_core.parquet")
    if not series_path.is_file():
        series_path = clean_dir / "series.parquet"

    p2_c = load_p2_config(tiny=tiny or is_fake)
    p3_c = load_p3_config(tiny=tiny or is_fake)
    p4_c = load_p4_config(tiny=tiny or is_fake)
    p5_cfg = load_p5_config(tiny=tiny or is_fake)
    x3_c = load_x3_config(tiny=tiny or is_fake)
    x4_c = load_x4_config(tiny=tiny or is_fake)

    core_assets: set[str] = {
        "SPY",
        "MACRO",
        "BTC/USD",
        "ETH/USD",
        "SOL/USD",
        "MSTR",
        "COIN",
        "MARA",
        "RIOT",
        "CLSK",
        *X4_ECONOMIES,
    }
    for c_dict in (p2_c, p3_c, p4_c, p5_cfg, x3_c, x4_c):
        for sec_k in ("assets", "inputs"):
            sec_v = c_dict.get(sec_k, {})
            if isinstance(sec_v, Mapping):
                for k_sub, v_sub in sec_v.items():
                    if "field" in str(k_sub) or "horizon" in str(k_sub) or "lag" in str(k_sub) or "step" in str(k_sub):
                        continue
                    if isinstance(v_sub, str):
                        core_assets.add(v_sub)
                    elif isinstance(v_sub, (list, tuple, set)):
                        core_assets.update(str(x) for x in v_sub if isinstance(x, str))

    print(
        f"[Trackers-Macro] Loading strictly pre-sealed series & labels (< {SEALED_START_UTC}) on device={eff_device}...",
        flush=True,
    )
    series_df = _load_trackers_macro_presealed_series(
        series_path,
        core_assets=sorted(core_assets),
        is_fake=is_fake,
    )
    labels_df = load_presealed_labels(
        labels_path,
        is_fake=is_fake,
        label_names=("scaled_5d_return", "scaled_7d_return", "scaled_5d_excess_return"),
    )

    labels_df = _ensure_p5_excess_labels(labels_df, p5_cfg["assets"]["fat_caps"])

    usable_end = compute_presealed_usable_end(
        purge_gap_trading_days=10,
        is_fake=is_fake,
        max_fake_time=pd.Timestamp(labels_df["run_time"].max()) if is_fake else None,
    )

    in_mem_decisions: dict[str, str] = {}
    p1_oof, p1_src = resolve_upstream_oof_table(
        "P1",
        oof_dir=oof_dir,
        baselines_dir=baselines_dir,
        reports_dir=reports_dir,
        use_kept_or_baseline=use_kept_or_baseline,
        is_fake=is_fake,
    )
    active_tables: dict[str, tuple[pd.DataFrame, str]] = {"P1": (p1_oof, p1_src)}
    model_reports: dict[str, Any] = {}
    print(
        f"[Trackers-Macro] Loaded pre-sealed series ({len(series_df):,} rows), labels ({len(labels_df):,} rows), "
        f"upstream P1={p1_src} in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )

    def _active_concat(upstream_ids: Sequence[str]) -> tuple[pd.DataFrame, dict[str, str]]:
        frames = [active_tables[u][0] for u in upstream_ids]
        srcs = {u: active_tables[u][1] for u in upstream_ids}
        return pd.concat(frames, ignore_index=True), srcs

    # Helper for P2..P5 chained walk-forward OOF training + baseline comparison + final save
    tracker_specs: list[tuple[str, Any, Any, Any, Any, Sequence[str]]] = [
        ("P2", load_p2_config, build_p2_batch_from_tables, slice_p2_dataset, P2Model, ("P1",)),
        ("P3", load_p3_config, build_p3_batch_from_tables, slice_p3_dataset, P3Model, ("P1", "P2")),
        ("P4", load_p4_config, build_p4_batch_from_tables, slice_p4_dataset, P4Model, ("P1", "P3")),
        ("P5", load_p5_config, build_p5_batch_from_tables, slice_p5_dataset, P5Model, ("P1", "P2", "P4")),
    ]

    rt_chunk_size = 16
    for mid, load_cfg_fn, build_batch_fn, slice_fn, model_cls, up_ids in tracker_specs:
        t_m0 = time.perf_counter()
        cfg = load_cfg_fn(tiny=tiny or is_fake)
        if is_fake:
            cfg = _apply_fast_smoke_overrides(cfg)
        tr_series_df = _filter_series_for_tracker(mid, series_df, cfg, is_fake=is_fake)
        up_df, up_srcs = _active_concat(up_ids)
        lbl_name = str(cfg["label_name"])
        if mid == "P2":
            target_assets = set(cfg["assets"]["intl_etfs"])
            horizon = 5
            out_name = "intl_etf_score"
            avg_assets = None
        elif mid == "P3":
            target_assets = set(cfg["assets"]["crypto_core"]) | {str(cfg.get("asset_id", "BTC/USD"))}
            horizon = 7
            out_name = "crypto_market_score"
            avg_assets = list(cfg["assets"]["crypto_core"])
        elif mid == "P4":
            target_assets = set(cfg["assets"]["commodities"])
            horizon = 5
            out_name = "commodity_score"
            avg_assets = None
        else:
            target_assets = set(cfg["assets"]["fat_caps"])
            horizon = 5
            out_name = "fat_cap_score"
            avg_assets = None

        sub_lbl = labels_df.loc[
            (labels_df["label_name"] == lbl_name)
            & (labels_df["asset_id"].isin(target_assets))
            & (labels_df["run_time"] <= usable_end)
        ]
        max_end_by_rt = sub_lbl.groupby("run_time")["label_end_time"].max()
        cand_rts = sorted(pd.DatetimeIndex(max_end_by_rt.index))

        # Note: P2..P5 all have learned upstream missing-score embeddings (`p1_missing_value`, etc.),
        # so pre-2019 training dates before P1_oof starts train cleanly with missing_flag=1 while
        # validation folds cover the upstream OOF window.
        min_up_rt = max(pd.Timestamp(active_tables[u][0]["run_time"].min()).tz_convert("UTC") for u in up_ids)
        folds_all = _build_trackers_macro_walkforward_folds(
            cand_rts,
            model_id=mid,
            purge_gap_trading_days=int(cfg.get("purge_gap_trading_days", 10)),
            min_train_years=min_train_years,
            is_fake=is_fake,
        )
        folds = [f for f in folds_all if f.val_end >= min_up_rt]
        if not folds:
            folds = folds_all

        oof_path = oof_dir / f"{mid}_oof.parquet"
        base_path = baselines_dir / f"{mid}_baseline_oof.parquet"
        ckpt_dir = models_dir / mid

        allow_reuse_tracker = (not is_fake) and (mid not in sel_models)
        resumed_oof_df: pd.DataFrame | None = None
        resumed_ckpt_model: Any | None = None
        if allow_reuse_tracker and oof_path.is_file():
            try:
                cand_oof = load_presealed_oof_scores(oof_path, is_fake=False, enforce_oof_gap=True)
                expected_fold_ids = {f.fold_id for f in folds}
                present_fold_ids = set(cand_oof["fold_id"].astype(str).unique())
                if expected_fold_ids and expected_fold_ids.issubset(present_fold_ids):
                    resumed_oof_df = cand_oof
            except Exception:
                resumed_oof_df = None

        if allow_reuse_tracker and resumed_oof_df is not None and (ckpt_dir / "weights.pt").is_file():
            try:
                resumed_ckpt_model = model_cls.load(ckpt_dir)
            except Exception:
                resumed_ckpt_model = None

        if allow_reuse_tracker and resumed_oof_df is not None and resumed_ckpt_model is not None and base_path.is_file():
            oof_df = resumed_oof_df
            base_df = load_presealed_oof_scores(base_path, is_fake=False, enforce_oof_gap=True)
            fold_logs = []
            for fold in folds:
                f_sub = oof_df.loc[oof_df["fold_id"].astype(str) == fold.fold_id]
                if f_sub.empty:
                    continue
                f_rts = sorted(pd.DatetimeIndex(f_sub["run_time"].unique()))
                n_tr = int(
                    np.sum(
                        (pd.DatetimeIndex(cand_rts) >= fold.train_start)
                        & (pd.DatetimeIndex(cand_rts) <= fold.train_end)
                        & (pd.DatetimeIndex([max_end_by_rt.loc[t] for t in cand_rts]) <= fold.train_end)
                    )
                )
                f_entry_r: dict[str, Any] = {
                    "fold_id": fold.fold_id,
                    "train_rows": n_tr,
                    "val_rows": int(len(f_rts)),
                    "train_end": fold.train_end.isoformat(),
                    "val_start": f_rts[0].isoformat(),
                    "val_end": f_rts[-1].isoformat(),
                    "fit_metrics": {"resumed_from_validated_oof": True},
                }
                if mid == "P4":
                    f_entry_r["moe_expert_usage"] = resumed_ckpt_model.expert_usage_stats()
                fold_logs.append(f_entry_r)

            cand_sc = score_tracker_predictions(
                oof_df,
                labels_df,
                model_id=mid,
                output_name=out_name,
                label_name=lbl_name,
                horizon_days=horizon,
                average_label_assets=avg_assets,
            )
            base_sc = score_tracker_predictions(
                base_df,
                labels_df,
                model_id=mid,
                output_name=out_name,
                label_name=lbl_name,
                horizon_days=horizon,
                average_label_assets=avg_assets,
            )
            keep = evaluate_keep_decision(
                cand_sc["by_year"],
                base_sc["by_year"],
                primary_metric="rmse",
                higher_is_better=False,
                horizon_days=horizon,
                overall_model_metrics=cand_sc["overall"],
            )
            rep_entry_r: dict[str, Any] = {
                "model_id": mid,
                "baseline_name": f"{mid.lower()}_catboost_tracker",
                "upstream_sources": up_srcs,
                "n_oof_rows": int(len(oof_df)),
                "n_joined_eval_rows": cand_sc["n_joined"],
                "overall_model": cand_sc["overall"],
                "overall_baseline": base_sc["overall"],
                "by_year_model": cand_sc["by_year"],
                "by_year_baseline": base_sc["by_year"],
                "folds": fold_logs,
                "checkpoint": str(ckpt_dir),
                **keep,
            }
            if mid == "P4":
                rep_entry_r["final_moe_expert_usage"] = resumed_ckpt_model.expert_usage_stats()

            model_reports[mid] = rep_entry_r
            in_mem_decisions[mid] = str(keep["decision"])
            if use_kept_or_baseline and keep["decision"] == "FALLBACK_TO_BASELINE":
                active_tables[mid] = (base_df, f"baseline:{base_path.name}")
            else:
                active_tables[mid] = (oof_df, f"oof:{oof_path.name}")
            print(
                f"[Trackers-Macro] {mid} RESUMED from validated OOF + checkpoint in {time.perf_counter() - t_m0:.1f}s: "
                f"oof_rows={len(oof_df)}, decision={keep['decision']} "
                f"({keep['years_model_won']}/{keep['years_compared']} yrs), "
                f"upstreams={up_srcs}",
                flush=True,
            )
            continue

        print(
            f"[Trackers-Macro] {mid}: extracting {len(cand_rts):,} PIT windows ({len(tr_series_df):,} series rows, {len(folds)} folds)...",
            flush=True,
        )
        t_ext = time.perf_counter()
        if is_fake:
            full_batch = build_batch_fn(
                run_times=cand_rts,
                series=tr_series_df,
                scores=up_df,
                labels=labels_df,
                config=cfg,
                enforce_oof_gap=True,
                allow_live=False,
            )
        else:
            win_idx = _CausalTrackerSeriesWindow(tr_series_df)
            up_sorted, up_rt_ns = _index_scores_by_runtime(up_df)
            lbl_sorted = sub_lbl.sort_values("run_time", kind="mergesort").reset_index(drop=True)
            lbl_rt_ns = pd.to_datetime(lbl_sorted["run_time"], utc=True).astype("int64").to_numpy()
            batch_chunks: list[dict[str, Any]] = []
            for start_i in range(0, len(cand_rts), rt_chunk_size):
                rt_chunk = cand_rts[start_i : start_i + rt_chunk_size]
                c_lo, c_hi = rt_chunk[0], rt_chunk[-1]
                ser_win = win_idx.slice_for_span(c_lo, c_hi)
                up_win = _slice_scores_for_span(up_sorted, up_rt_ns, start_ts=c_lo, end_ts=c_hi)
                l_lo = int(np.searchsorted(lbl_rt_ns, int(c_lo.value), side="left"))
                l_hi = int(np.searchsorted(lbl_rt_ns, int(c_hi.value), side="right"))
                lbl_win = lbl_sorted.iloc[l_lo:l_hi]
                batch_chunks.append(
                    build_batch_fn(
                        run_times=rt_chunk,
                        series=ser_win,
                        scores=up_win,
                        labels=lbl_win,
                        config=cfg,
                        enforce_oof_gap=True,
                        allow_live=False,
                    )
                )
            full_batch = _concat_batch_dicts(batch_chunks)

        batch_rts = pd.DatetimeIndex(full_batch["run_times"])
        batch_max_end = pd.DatetimeIndex([max_end_by_rt.loc[rt] for rt in batch_rts])

        val_rts_by_fold: dict[str, list[pd.Timestamp]] = {}
        fold_logs: list[dict[str, Any]] = []

        if not is_fake and resumed_oof_df is not None:
            oof_df = resumed_oof_df
            print(
                f"[Trackers-Macro] {mid}: PIT batch ready in {time.perf_counter() - t_ext:.1f}s; "
                f"reusing validated {oof_path.name} ({len(oof_df):,} rows) and fitting final live checkpoint...",
                flush=True,
            )
            for fold in folds:
                tr_idx = np.where(
                    (batch_rts >= fold.train_start)
                    & (batch_rts <= fold.train_end)
                    & (batch_max_end <= fold.train_end)
                )[0]
                f_sub = oof_df.loc[oof_df["fold_id"].astype(str) == fold.fold_id]
                if f_sub.empty:
                    continue
                val_rts = sorted(pd.DatetimeIndex(f_sub["run_time"].unique()))
                val_rts_by_fold[fold.fold_id] = [pd.Timestamp(t).tz_convert("UTC") for t in val_rts]
                fold_logs.append(
                    {
                        "fold_id": fold.fold_id,
                        "train_rows": int(len(tr_idx)),
                        "val_rows": int(len(val_rts)),
                        "train_end": fold.train_end.isoformat(),
                        "val_start": val_rts[0].isoformat(),
                        "val_end": val_rts[-1].isoformat(),
                        "fit_metrics": {"resumed_from_validated_oof": True},
                    }
                )
        else:
            print(
                f"[Trackers-Macro] {mid}: PIT batch ready in {time.perf_counter() - t_ext:.1f}s; training {len(folds)} GPU folds + live checkpoint...",
                flush=True,
            )
            oof_parts: list[pd.DataFrame] = []
            for fold in folds:
                tr_idx = np.where(
                    (batch_rts >= fold.train_start)
                    & (batch_rts <= fold.train_end)
                    & (batch_max_end <= fold.train_end)
                )[0]
                va_mask = (batch_rts >= max(fold.val_start, min_up_rt)) & (batch_rts <= fold.val_end)
                if not np.any(va_mask):
                    va_mask = (batch_rts >= fold.val_start) & (batch_rts <= fold.val_end)
                va_idx = np.where(va_mask)[0]
                if len(tr_idx) == 0 or len(va_idx) == 0:
                    continue

                tr_batch = slice_fn(full_batch, tr_idx)
                model = model_cls(config=cfg, tiny=tiny or is_fake, trained_through=fold.train_end)
                fit_m = (
                    model.fit_smoke(tr_batch)
                    if is_fake
                    else model.fit(tr_batch, gate_path=gate_path, device=eff_device)
                )
                val_rts = [pd.Timestamp(t).tz_convert("UTC") for t in batch_rts[va_idx]]
                val_rts_by_fold[fold.fold_id] = val_rts

                if is_fake:
                    if mid == "P2":
                        sc_df = score_p2(
                            model=model,
                            run_times=val_rts,
                            series=tr_series_df,
                            p1_scores=active_tables["P1"][0],
                            fold_id=fold.fold_id,
                            trained_through=fold.train_end,
                            device=eff_device,
                        )
                    elif mid == "P3":
                        sc_df = score_p3(
                            model=model,
                            run_times=val_rts,
                            series=tr_series_df,
                            p1_scores=active_tables["P1"][0],
                            p2_scores=active_tables["P2"][0],
                            fold_id=fold.fold_id,
                            trained_through=fold.train_end,
                            device=eff_device,
                        )
                    elif mid == "P4":
                        sc_df = score_p4(
                            model=model,
                            run_times=val_rts,
                            series=tr_series_df,
                            p1_scores=active_tables["P1"][0],
                            p3_scores=active_tables["P3"][0],
                            fold_id=fold.fold_id,
                            trained_through=fold.train_end,
                            device=eff_device,
                        )
                    else:
                        sc_df = score_p5(
                            model=model,
                            run_times=val_rts,
                            series=tr_series_df,
                            p1_scores=active_tables["P1"][0],
                            p2_scores=active_tables["P2"][0],
                            p4_scores=active_tables["P4"][0],
                            fold_id=fold.fold_id,
                            trained_through=fold.train_end,
                            device=eff_device,
                        )
                else:
                    va_batch = slice_fn(full_batch, va_idx)
                    sc_df = _score_tracker_from_va_batch(
                        mid,
                        model,
                        va_batch,
                        val_rts,
                        fold_id=fold.fold_id,
                        trained_through=fold.train_end,
                        device=eff_device,
                    )

                oof_parts.append(sc_df)
                f_entry: dict[str, Any] = {
                    "fold_id": fold.fold_id,
                    "train_rows": int(len(tr_idx)),
                    "val_rows": int(len(va_idx)),
                    "train_end": fold.train_end.isoformat(),
                    "val_start": val_rts[0].isoformat(),
                    "val_end": val_rts[-1].isoformat(),
                    "fit_metrics": fit_m,
                }
                if mid == "P4":
                    f_entry["moe_expert_usage"] = model.expert_usage_stats()
                fold_logs.append(f_entry)

            if not oof_parts:
                raise RuntimeError(f"{mid} produced zero walk-forward OOF predictions.")

            oof_df = pd.concat(oof_parts, ignore_index=True)
            save_scores(oof_df, oof_path, enforce_oof_gap=True, allow_live=False)

        base_path = baselines_dir / f"{mid}_baseline_oof.parquet"
        if base_path.is_file() and not is_fake:
            base_df = load_presealed_oof_scores(base_path, is_fake=False, enforce_oof_gap=True)
        else:
            base_df = _generate_catboost_baseline_oof(
                mid,
                folds=folds,
                val_rts_by_fold=val_rts_by_fold,
                series_df=tr_series_df,
                labels_df=labels_df,
                upstream_scores_df=up_df,
                is_fake=is_fake,
                gate_path=gate_path,
            )
            save_scores(base_df, base_path, enforce_oof_gap=True, allow_live=False)

        cand_sc = score_tracker_predictions(
            oof_df,
            labels_df,
            model_id=mid,
            output_name=out_name,
            label_name=lbl_name,
            horizon_days=horizon,
            average_label_assets=avg_assets,
        )
        base_sc = score_tracker_predictions(
            base_df,
            labels_df,
            model_id=mid,
            output_name=out_name,
            label_name=lbl_name,
            horizon_days=horizon,
            average_label_assets=avg_assets,
        )
        keep = evaluate_keep_decision(
            cand_sc["by_year"],
            base_sc["by_year"],
            primary_metric="rmse",
            higher_is_better=False,
            horizon_days=horizon,
            overall_model_metrics=cand_sc["overall"],
        )

        # Final pre-sealed live checkpoint
        fin_idx = np.where(batch_max_end <= usable_end)[0]
        if len(fin_idx) == 0:
            fin_idx = np.arange(len(batch_rts))
        fin_batch = slice_fn(full_batch, fin_idx)
        fin_model = model_cls(config=cfg, tiny=tiny or is_fake, trained_through=usable_end)
        if is_fake:
            fin_model.fit_smoke(fin_batch)
        else:
            fin_model.fit(fin_batch, gate_path=gate_path, device=eff_device)
        ckpt_path = fin_model.save(models_dir / mid)
        _ = model_cls.load(ckpt_path)

        rep_entry: dict[str, Any] = {
            "model_id": mid,
            "baseline_name": f"{mid.lower()}_catboost_tracker",
            "upstream_sources": up_srcs,
            "n_oof_rows": int(len(oof_df)),
            "n_joined_eval_rows": cand_sc["n_joined"],
            "overall_model": cand_sc["overall"],
            "overall_baseline": base_sc["overall"],
            "by_year_model": cand_sc["by_year"],
            "by_year_baseline": base_sc["by_year"],
            "folds": fold_logs,
            "checkpoint": str(ckpt_path),
            **keep,
        }
        if mid == "P4":
            rep_entry["final_moe_expert_usage"] = fin_model.expert_usage_stats()

        model_reports[mid] = rep_entry
        in_mem_decisions[mid] = str(keep["decision"])
        if use_kept_or_baseline and keep["decision"] == "FALLBACK_TO_BASELINE":
            active_tables[mid] = (base_df, f"baseline:{base_path.name}")
        else:
            active_tables[mid] = (oof_df, f"oof:{oof_path.name}")
        print(
            f"[Trackers-Macro] {mid} complete in {time.perf_counter() - t_m0:.1f}s: "
            f"oof_rows={len(oof_df)}, decision={keep['decision']} "
            f"({keep['years_model_won']}/{keep['years_compared']} yrs), "
            f"upstreams={up_srcs}",
            flush=True,
        )

    # -------------------------
    # Step 5: Model X3 (Unsupervised Global Health MAE, anchored to world_industrial_production)
    # -------------------------
    t_x3 = time.perf_counter()
    macro_series_df = _filter_series_for_macro(series_df, is_fake=is_fake)
    macro_sorted = macro_series_df.sort_values("known_time", kind="mergesort").reset_index(drop=True)
    macro_k_ns = pd.to_datetime(macro_sorted["known_time"], utc=True).astype("int64").to_numpy()
    x3_cfg = load_x3_config(tiny=tiny or is_fake)
    if is_fake:
        x3_cfg = _apply_fast_smoke_overrides(x3_cfg)
    p2_active_df, p2_active_src = active_tables["P2"]
    p2_sorted, _ = _index_scores_by_runtime(p2_active_df)

    if is_fake:
        x3_grid_rts = sorted(pd.DatetimeIndex(labels_df.loc[labels_df["run_time"] <= usable_end, "run_time"].unique()))
    else:
        spy_lbl_rts = sorted(
            pd.DatetimeIndex(
                labels_df.loc[
                    (labels_df["asset_id"] == "SPY")
                    & (labels_df["label_name"] == "scaled_5d_return")
                    & (labels_df["run_time"] <= usable_end),
                    "run_time",
                ].unique()
            )
        )
        if spy_lbl_rts:
            x3_grid_rts = spy_lbl_rts
        else:
            x3_grid_rts = sorted(
                pd.DatetimeIndex(
                    macro_sorted.loc[
                        (macro_sorted["asset_id"] == "SPY")
                        & (macro_sorted["field"] == "close_1d")
                        & (macro_sorted["known_time"] <= usable_end),
                        "known_time",
                    ].unique()
                )
            )
        if len(x3_grid_rts) == 0:
            x3_grid_rts = sorted(
                pd.DatetimeIndex(
                    macro_sorted.loc[macro_sorted["known_time"] <= usable_end, "known_time"].unique()
                )
            )

    x3_folds = _build_trackers_macro_walkforward_folds(
        x3_grid_rts,
        model_id="X3",
        purge_gap_trading_days=int(x3_cfg.get("purge_gap_trading_days", 10)),
        min_train_years=min_train_years,
        is_fake=is_fake,
    )

    x3_oof_path = oof_dir / "X3_oof.parquet"
    if ("X3" not in sel_models) and (not is_fake) and x3_oof_path.is_file():
        x3_oof_df = load_presealed_oof_scores(x3_oof_path, is_fake=False, enforce_oof_gap=True)
        if "X3" in prior_tm_models:
            model_reports["X3"] = prior_tm_models["X3"]
        else:
            model_reports["X3"] = {
                "model_id": "X3",
                "baseline_name": "unsupervised_mae_indpro_anchored",
                "upstream_sources": {"P2": p2_active_src},
                "n_oof_rows": int(len(x3_oof_df)),
                "decision": "KEEP",
                "primary_metric": "final_masked_mse",
                "years_compared": len(x3_folds),
                "years_model_won": len(x3_folds),
                "leak_alarm": False,
                "checkpoint": str(models_dir / "X3"),
            }
        print(
            f"[Trackers-Macro] X3 reused from validated {x3_oof_path.name} ({len(x3_oof_df):,} rows).",
            flush=True,
        )
    else:
        print(
            f"[Trackers-Macro] X3: extracting {len(x3_grid_rts):,} PIT macro windows ({len(macro_sorted):,} rows)...",
            flush=True,
        )
        full_x3_ds: dict[str, Any] | None = None
        x3_rt_to_idx: dict[pd.Timestamp, int] = {}
        if not is_fake:
            full_x3_ds = build_x3_dataset_from_tables(
                macro_sorted,
                p2_sorted,
                x3_cfg,
                run_times=x3_grid_rts,
                max_run_time=usable_end,
                max_samples=None,
                enforce_p2_oof_gap=True,
            )
            x3_rt_to_idx = {_to_utc_ts(rt): idx for idx, rt in enumerate(full_x3_ds["run_times"])}

        x3_oof_parts: list[pd.DataFrame] = []
        x3_fold_logs: list[dict[str, Any]] = []
        for fold in x3_folds:
            val_rts = [rt for rt in x3_grid_rts if fold.val_start <= rt <= fold.val_end]
            if not val_rts:
                continue
            if is_fake or full_x3_ds is None:
                x3_ds = build_x3_dataset_from_tables(
                    macro_sorted,
                    p2_sorted,
                    x3_cfg,
                    max_run_time=fold.train_end,
                    max_samples=16 if is_fake else None,
                    enforce_p2_oof_gap=True,
                )
                x3_ds["trained_through"] = fold.train_end
            else:
                x3_ds = _slice_x3_dataset_for_cutoff(full_x3_ds, fold.train_end)

            x3_model = X3GlobalHealthModel(config=x3_cfg)
            fit_m = (
                x3_model.fit_smoke(x3_ds)
                if is_fake
                else x3_model.fit(x3_ds, gate_path=gate_path, device=eff_device)
            )
            if is_fake or full_x3_ds is None:
                sc_df = score_x3(
                    x3_model,
                    macro_sorted,
                    p2_sorted,
                    val_rts,
                    fold_id=fold.fold_id,
                    trained_through=fold.train_end,
                    enforce_oof_gap=True,
                )
            else:
                sc_df = _score_x3_from_full_ds(
                    x3_model,
                    full_x3_ds,
                    x3_rt_to_idx,
                    val_rts,
                    fold_id=fold.fold_id,
                    trained_through=fold.train_end,
                )
            x3_oof_parts.append(sc_df)
            x3_fold_logs.append(
                {
                    "fold_id": fold.fold_id,
                    "val_runs": len(val_rts),
                    "train_end": fold.train_end.isoformat(),
                    "val_start": val_rts[0].isoformat(),
                    "val_end": val_rts[-1].isoformat(),
                    "direction_anchor_field": "world_industrial_production",
                    "sign_multiplier_1": int(x3_model.shrink.sign_vector[0]) if x3_model.shrink is not None else 1,
                    "train_ref_corr": float(fit_m.get("train_ref_corr", 0.0)),
                    "pc1_explained_var_ratio": float(fit_m.get("pc1_explained_var_ratio", 0.0)),
                    "fit_metrics": fit_m,
                }
            )

        if not x3_oof_parts:
            raise RuntimeError("X3 produced zero walk-forward OOF predictions.")

        x3_oof_df = pd.concat(x3_oof_parts, ignore_index=True)
        save_scores(x3_oof_df, x3_oof_path, enforce_oof_gap=True, allow_live=False)

        if is_fake or full_x3_ds is None:
            fin_x3_ds = build_x3_dataset_from_tables(
                macro_sorted,
                p2_sorted,
                x3_cfg,
                max_run_time=usable_end,
                max_samples=16 if is_fake else None,
                enforce_p2_oof_gap=True,
            )
            fin_x3_ds["trained_through"] = usable_end
        else:
            fin_x3_ds = _slice_x3_dataset_for_cutoff(full_x3_ds, usable_end)

        fin_x3_model = X3GlobalHealthModel(config=x3_cfg)
        fin_x3_metrics = (
            fin_x3_model.fit_smoke(fin_x3_ds)
            if is_fake
            else fin_x3_model.fit(fin_x3_ds, gate_path=gate_path, device=eff_device)
        )
        x3_ckpt = fin_x3_model.save(models_dir / "X3")
        _ = X3GlobalHealthModel.load(x3_ckpt)

        model_reports["X3"] = {
            "model_id": "X3",
            "baseline_name": "unsupervised_mae_indpro_anchored",
            "upstream_sources": {"P2": p2_active_src},
            "n_oof_rows": int(len(x3_oof_df)),
            "decision": "KEEP",
            "primary_metric": "final_masked_mse",
            "years_compared": len(x3_fold_logs),
            "years_model_won": len(x3_fold_logs),
            "leak_alarm": False,
            "final_sign_multiplier_1": int(fin_x3_model.shrink.sign_vector[0]) if fin_x3_model.shrink is not None else 1,
            "final_train_ref_corr": float(fin_x3_metrics.get("train_ref_corr", 0.0)),
            "final_pc1_explained_var_ratio": float(fin_x3_metrics.get("pc1_explained_var_ratio", 0.0)),
            "folds": x3_fold_logs,
            "checkpoint": str(x3_ckpt),
        }
        print(
            f"[Trackers-Macro] X3 complete in {time.perf_counter() - t_x3:.1f}s: "
            f"oof_rows={len(x3_oof_df)}, final_train_ref_corr={model_reports['X3']['final_train_ref_corr']:.4f}, "
            f"sign_mult={model_reports['X3']['final_sign_multiplier_1']}",
            flush=True,
        )

    # -------------------------
    # Step 6: Model X4 (GDP Projection MIDAS on CPU)
    # -------------------------
    x4_oof_path = oof_dir / "X4_oof.parquet"
    if ("X4" not in sel_models) and (not is_fake):
        if "X4" in prior_tm_models:
            model_reports["X4"] = prior_tm_models["X4"]
            print("[Trackers-Macro] X4 unselected; preserved existing report entry.", flush=True)
    else:
        t_x4 = time.perf_counter()
        x4_cfg = load_x4_config(tiny=tiny or is_fake)
        if is_fake:
            x4_cfg = _apply_fast_smoke_overrides(x4_cfg)
        economies = tuple(x4_cfg.get("economies", X4_ECONOMIES))
        gdp_lbl_name = str(x4_cfg.get("label_name", "gdp_first_pub"))
        gdp_labels = build_gdp_target_labels(
            macro_sorted,
            economies=economies,
            gdp_field=gdp_lbl_name,
            run_times=x3_grid_rts,
        )
        if not is_fake:
            gdp_labels = gdp_labels.loc[
                (gdp_labels["run_time"] <= usable_end) & (gdp_labels["label_end_time"] < SEALED_START_TS)
            ].reset_index(drop=True)
        if gdp_labels.empty:
            raise RuntimeError("Zero causal `gdp_first_pub` labels constructed for X4.")

        min_x3_rt = pd.Timestamp(x3_oof_df["run_time"].min()).tz_convert("UTC")
        x4_cand_rts = sorted(pd.DatetimeIndex(gdp_labels["run_time"].unique()))
        x4_folds_all = _build_trackers_macro_walkforward_folds(
            x4_cand_rts,
            model_id="X4",
            purge_gap_trading_days=int(x4_cfg.get("purge_gap_trading_days", 10)),
            min_train_years=min_train_years,
            is_fake=is_fake,
        )
        x4_folds = [f for f in x4_folds_all if f.val_end >= min_x3_rt] or x4_folds_all

        x3_sorted, x3_rt_ns = _index_scores_by_runtime(x3_oof_df)
        x4_pack_cache: dict[pd.Timestamp, dict[str, np.ndarray]] = {}
        full_x4_ds: dict[str, Any] | None = None
        if not is_fake:
            print(
                f"[Trackers-Macro] X4: extracting {len(x4_cand_rts):,} PIT MIDAS windows on CPU...",
                flush=True,
            )
            x4_pack_cache, full_x4_ds = _build_x4_pack_cache_and_dataset(
                macro_sorted,
                macro_k_ns,
                x3_sorted,
                x3_rt_ns,
                gdp_labels,
                x4_cfg,
            )

        x4_oof_parts: list[pd.DataFrame] = []
        x4_val_rts_by_fold: dict[str, list[pd.Timestamp]] = {}
        x4_fold_logs: list[dict[str, Any]] = []

        for fold in x4_folds:
            tr_gdp = gdp_labels.loc[
                (gdp_labels["run_time"] >= fold.train_start)
                & (gdp_labels["run_time"] <= fold.train_end)
                & (gdp_labels["label_end_time"] <= fold.train_end)
            ]
            if tr_gdp.empty:
                # Early fold fallback when quarterly next-print release crosses fold.train_end on short fake spans
                tr_gdp = gdp_labels.loc[
                    (gdp_labels["run_time"] >= fold.train_start) & (gdp_labels["run_time"] <= fold.train_end)
                ]
                if not is_fake:
                    continue
            val_rts = [
                rt
                for rt in x4_cand_rts
                if max(fold.val_start, min_x3_rt) <= rt <= fold.val_end
            ]
            if not val_rts:
                val_rts = [rt for rt in x4_cand_rts if fold.val_start <= rt <= fold.val_end]
            if tr_gdp.empty or not val_rts:
                continue

            if is_fake or full_x4_ds is None:
                x4_ds = build_x4_dataset_from_tables(
                    macro_sorted,
                    x3_sorted,
                    tr_gdp,
                    x4_cfg,
                    max_samples=16 if is_fake else None,
                    max_label_end_time=None if is_fake else fold.train_end,
                    allow_synthetic_gdp_labels=False,
                    enforce_x3_oof_gap=True,
                )
                x4_ds["trained_through"] = fold.train_end
            else:
                x4_ds = _slice_x4_dataset_for_fold(
                    full_x4_ds,
                    train_start=fold.train_start,
                    train_end=fold.train_end,
                )

            x4_model = X4GDPProjectionModel(config=x4_cfg)
            fit_m = (
                x4_model.fit_smoke(x4_ds)
                if is_fake
                else x4_model.fit(x4_ds, gate_path=gate_path, device="cpu")
            )
            if is_fake or not x4_pack_cache:
                sc_df = score_x4(
                    x4_model,
                    macro_sorted,
                    x3_sorted,
                    val_rts,
                    fold_id=fold.fold_id,
                    trained_through=fold.train_end,
                    enforce_oof_gap=True,
                )
            else:
                sc_df = _score_x4_from_pack_cache(
                    x4_model,
                    x4_pack_cache,
                    val_rts,
                    fold_id=fold.fold_id,
                    trained_through=fold.train_end,
                )
            x4_oof_parts.append(sc_df)
            x4_val_rts_by_fold[fold.fold_id] = val_rts
            x4_fold_logs.append(
                {
                    "fold_id": fold.fold_id,
                    "train_rows": int(len(tr_gdp)),
                    "val_runs": len(val_rts),
                    "train_end": fold.train_end.isoformat(),
                    "val_start": val_rts[0].isoformat(),
                    "val_end": val_rts[-1].isoformat(),
                    "fit_metrics": fit_m,
                }
            )

        if not x4_oof_parts:
            raise RuntimeError("X4 produced zero walk-forward OOF predictions.")

        x4_oof_df = pd.concat(x4_oof_parts, ignore_index=True)
        save_scores(x4_oof_df, x4_oof_path, enforce_oof_gap=True, allow_live=False)

        x4_base_path = baselines_dir / "X4_baseline_oof.parquet"
        if x4_base_path.is_file() and not is_fake:
            x4_base_df = load_presealed_oof_scores(x4_base_path, is_fake=False, enforce_oof_gap=True)
        else:
            x4_base_df = _generate_x4_trailing_mean_baseline_oof(
                folds=x4_folds,
                val_rts_by_fold=x4_val_rts_by_fold,
                series_df=macro_sorted,
                economies=economies,
                gdp_field=gdp_lbl_name,
            )
            save_scores(x4_base_df, x4_base_path, enforce_oof_gap=True, allow_live=False)

        x4_cand_sc = score_tracker_predictions(
            x4_oof_df,
            gdp_labels,
            model_id="X4",
            output_name="gdp_projection",
            label_name=gdp_lbl_name,
            horizon_days=90,
        )
        x4_base_sc = score_tracker_predictions(
            x4_base_df,
            gdp_labels,
            model_id="X4",
            output_name="gdp_projection",
            label_name=gdp_lbl_name,
            horizon_days=90,
        )
        x4_keep = evaluate_keep_decision(
            x4_cand_sc["by_year"],
            x4_base_sc["by_year"],
            primary_metric="rmse",
            higher_is_better=False,
            horizon_days=90,
            overall_model_metrics=x4_cand_sc["overall"],
        )

        fin_gdp = gdp_labels.loc[gdp_labels["label_end_time"] <= usable_end]
        if fin_gdp.empty:
            fin_gdp = gdp_labels
        if is_fake or full_x4_ds is None:
            fin_x4_ds = build_x4_dataset_from_tables(
                macro_sorted,
                x3_sorted,
                fin_gdp,
                x4_cfg,
                max_samples=16 if is_fake else None,
                max_label_end_time=None if is_fake else usable_end,
                allow_synthetic_gdp_labels=False,
                enforce_x3_oof_gap=True,
            )
            fin_x4_ds["trained_through"] = usable_end
        else:
            fin_x4_ds = _slice_x4_dataset_for_fold(
                full_x4_ds,
                train_start=None,
                train_end=usable_end,
            )

        fin_x4_model = X4GDPProjectionModel(config=x4_cfg)
        if is_fake:
            fin_x4_model.fit_smoke(fin_x4_ds)
        else:
            fin_x4_model.fit(fin_x4_ds, gate_path=gate_path, device="cpu")
        x4_ckpt = fin_x4_model.save(models_dir / "X4")
        _ = X4GDPProjectionModel.load(x4_ckpt)

        model_reports["X4"] = {
            "model_id": "X4",
            "baseline_name": "x4_trailing_4q_gdp_mean",
            "upstream_sources": {"X3": f"oof:{x3_oof_path.name}"},
            "n_oof_rows": int(len(x4_oof_df)),
            "n_joined_eval_rows": x4_cand_sc["n_joined"],
            "overall_model": x4_cand_sc["overall"],
            "overall_baseline": x4_base_sc["overall"],
            "by_year_model": x4_cand_sc["by_year"],
            "by_year_baseline": x4_base_sc["by_year"],
            "folds": x4_fold_logs,
            "checkpoint": str(x4_ckpt),
            **x4_keep,
        }
        print(
            f"[Trackers-Macro] X4 complete in {time.perf_counter() - t_x4:.1f}s: "
            f"oof_rows={len(x4_oof_df)}, joined={x4_cand_sc['n_joined']}, "
            f"decision={x4_keep['decision']} ({x4_keep['years_model_won']}/{x4_keep['years_compared']} yrs)",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    report_payload = _json_ready(
        {
            "stage": "W3_stage2_3_trackers_macro",
            "lane": "trackers-macro",
            "sealed_start_utc": SEALED_START_UTC,
            "usable_end_utc": usable_end.isoformat(),
            "device": eff_device,
            "x4_device": "cpu",
            "is_fake": is_fake,
            "selected_models": sorted(sel_models),
            "elapsed_sec": round(elapsed, 3),
            "models": model_reports,
        }
    )

    json_path = reports_dir / "W3_stage2_3_trackers_macro.json"
    md_path = reports_dir / "W3_stage2_3_trackers_macro.md"
    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_trackers_macro_markdown(report_payload), encoding="utf-8")
    return report_payload


def _render_trackers_macro_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Wave 3 Stage 2 & 3 Trackers + Macro Lane Report (`P2..P5`, `X3`, `X4`)",
        "",
        f"- **Sealed Holdout Cutoff:** `{payload['sealed_start_utc']}` (`allow_sealed=False`)",
        f"- **Pre-Sealed Usable End:** `{payload['usable_end_utc']}`",
        f"- **Tracker/MAE Device:** `{payload['device']}` | **X4 Device:** `{payload['x4_device']}` | **Elapsed:** `{payload['elapsed_sec']}s`",
        "",
        "## Keep / Fallback Decisions",
        "",
        "| Model | Baseline | Primary Metric | Years Won / Total | Leak Alarm | Decision | Checkpoint |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for mid, info in payload["models"].items():
        lines.append(
            f"| `{mid}` | `{info['baseline_name']}` | `{info['primary_metric']}` | "
            f"`{info['years_model_won']}/{info['years_compared']}` | `{info['leak_alarm']}` | "
            f"**{info['decision']}** | `{info['checkpoint']}` |"
        )
    p4_info = payload["models"].get("P4", {})
    if "final_moe_expert_usage" in p4_info:
        lines.extend(
            [
                "",
                "## P4 MoE Expert Utilization",
                "",
                f"- **Final Checkpoint Expert Usage:** `{json.dumps(p4_info['final_moe_expert_usage'])}`",
            ]
        )
    x3_info = payload["models"].get("X3", {})
    if x3_info:
        lines.extend(
            [
                "",
                "## X3 Global Health Direction Anchoring (`world_industrial_production`)",
                "",
                f"- **Sign Multiplier:** `{x3_info.get('final_sign_multiplier_1')}` | "
                f"**Train Ref Corr:** `{x3_info.get('final_train_ref_corr')}` | "
                f"**PC1 Explained Var Ratio:** `{x3_info.get('final_pc1_explained_var_ratio')}`",
            ]
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CPU Fake-Data Smoke Harness (`--smoke-fake`)
# ---------------------------------------------------------------------------


def seed_fake_stage1_oof_and_checkpoints(
    *,
    fake_dir: Path,
    work_dir: Path,
    save_stage1_checkpoints: bool = False,
) -> dict[str, Path]:
    """Build full contract-validated fake labels + Stage 1 OOF tables (`N1, P1, X1, X2`) on CPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    series_df = read_parquet(fake_dir / "series.parquet", "series")
    articles_df = read_parquet(fake_dir / "articles.parquet", "articles")
    ob_df = read_parquet(fake_dir / "order_book.parquet", "order_book")

    # Trim fake_data series to post-Feb-15 window (~55 sessions) so label build runs in <1.5s while keeping 20d vol warmup
    trimmed_series = series_df.loc[
        (series_df["known_time"] >= pd.Timestamp("2025-02-15T00:00:00Z"))
        & (series_df["field"].isin(("open_1d", "high_1d", "low_1d", "close_1d", "volume_1d")))
    ].reset_index(drop=True)
    price_lbl = build_price_labels(trimmed_series)
    barrier_lbl = build_barrier_labels(trimmed_series, side="long")
    daily_lbl = pd.concat([price_lbl, barrier_lbl], ignore_index=True)
    # Index strictly on SPY XNYS sessions where post-vol-warmup labels (scaled_5d + triple_barrier_10d) exist (~55 sessions)
    spy_rts = sorted(
        pd.DatetimeIndex(
            daily_lbl.loc[
                (daily_lbl["asset_id"] == "SPY") & (daily_lbl["label_name"] == "triple_barrier_10d"),
                "run_time",
            ].unique()
        )
    )
    n_r = len(spy_rts)
    # 6 post-warmup anchor dates inside [0..n_r-1]:
    # - [0, 11]: 5d & 10d labels on idx 0 finish <= idx 11; 11-session purge gap -> 22
    # - [22, 27]: O4 3-bar PnL train pair (22+3<=27); 11-session purge gap -> 38
    # - [38, 43]: O4 validation pair with >=10 future daily bars left in series.parquet
    desired_idx = [0, 11, 22, 27, 38, min(41, n_r - 1)]
    all_rts = sorted({spy_rts[i] for i in desired_idx if 0 <= i < n_r})
    daily_lbl = daily_lbl.loc[daily_lbl["run_time"].isin(all_rts)].reset_index(drop=True)

    fill_lbl = build_fill_labels(ob_df.iloc[:120], None, side="buy", require_full_horizon=False)
    full_labels = (
        pd.concat([daily_lbl, fill_lbl], ignore_index=True)
        .drop_duplicates(subset=["asset_id", "run_time", "label_name"], keep="first")
        .reset_index(drop=True)
    )
    full_labels = coerce_utc_timestamps(full_labels, ("run_time", "label_end_time"))
    full_labels["value"] = full_labels["value"].astype("float64")
    validate_labels(full_labels)
    labels_out = work_dir / "labels.parquet"
    write_parquet(full_labels, labels_out, "labels")

    oof_dir = work_dir / "scores" / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    # Stage 1 OOF covers blocks 1 & 2 (plus early block 0 with 10-session backward trained_through)
    rng = np.random.default_rng(123)

    # N1 OOF: article_id relevance scores across all fake run_times
    n1_rows: list[dict[str, Any]] = []
    art_sorted = articles_df.sort_values("known_time", kind="mergesort")
    for idx_rt, rt in enumerate(all_rts):
        tt = subtract_xnys_sessions(rt, 12)
        fid = f"N1_smoke_{idx_rt // 25:02d}"
        pit_a = art_sorted.loc[
            (art_sorted["known_time"] <= rt) & (art_sorted["known_time"] >= rt - pd.Timedelta(days=3))
        ]
        for aid in pit_a["article_id"].astype(str).tolist()[:12]:
            n1_rows.append(
                {
                    "run_time": rt,
                    "model_id": "N1",
                    "output_name": "relevance",
                    "asset_id": aid,
                    "value": float(rng.uniform(0.15, 0.95)),
                    "missing_flag": 0,
                    "fold_id": fid,
                    "trained_through": tt,
                }
            )
    if not n1_rows:
        tt0 = subtract_xnys_sessions(all_rts[0], 12)
        n1_rows.append(
            {
                "run_time": all_rts[0],
                "model_id": "N1",
                "output_name": "relevance",
                "asset_id": str(articles_df["article_id"].iloc[0]),
                "value": 0.5,
                "missing_flag": 0,
                "fold_id": "N1_smoke_00",
                "trained_through": tt0,
            }
        )
    save_scores(pd.DataFrame(n1_rows), oof_dir / "N1_oof.parquet", enforce_oof_gap=True, allow_live=False)

    for mid, out_name, aid, lo, hi, gap_days in (
        ("P1", "sp500_score", "SPY", -0.5, 0.5, 12),
        ("X1", "crypto_macro_risk", "BTC/USD", 0.05, 0.95, 22),
        ("X2", "consumer_wellbeing", "SPY", -1.0, 1.0, 12),
    ):
        rows = [
            {
                "run_time": rt,
                "model_id": mid,
                "output_name": out_name,
                "asset_id": aid,
                "value": float(rng.uniform(lo, hi)),
                "missing_flag": 0,
                "fold_id": f"{mid}_smoke_{i // 25:02d}",
                "trained_through": subtract_xnys_sessions(rt, gap_days),
            }
            for i, rt in enumerate(all_rts)
        ]
        save_scores(pd.DataFrame(rows), oof_dir / f"{mid}_oof.parquet", enforce_oof_gap=True, allow_live=False)

    if save_stage1_checkpoints:
        models_dir = work_dir / "models" / "wave3"
        models_dir.mkdir(parents=True, exist_ok=True)
        from src.models.n1.model import N1NewsFilterModel, load_n1_config
        from src.models.p1.model import P1TimeXerModel, load_p1_config
        from src.models.x1.train import train_smoke as train_x1_smoke
        from src.models.x2.dataset import build_x2_dataset_from_tables
        from src.models.x2.model import X2ConsumerWellbeingModel, load_x2_config

        N1NewsFilterModel(load_n1_config(tiny=True)).save(models_dir / "N1")
        P1TimeXerModel(load_p1_config(tiny=True), tiny=True).save(models_dir / "P1")
        train_x1_smoke(fake_data_dir=fake_dir, out_dir=models_dir / "X1", n_samples=6, use_tiny=True)
        x2_cfg = _apply_fast_smoke_overrides(load_x2_config(tiny=True))
        x2_m = X2ConsumerWellbeingModel(config=x2_cfg)
        x2_m.fit_smoke(build_x2_dataset_from_tables(_filter_series_for_macro(series_df), x2_cfg, max_samples=6))
        x2_m.save(models_dir / "X2")

    return {
        "labels_path": labels_out,
        "oof_dir": oof_dir,
        "baselines_dir": work_dir / "scores" / "baselines",
        "models_dir": work_dir / "models" / "wave3",
        "reports_dir": work_dir / "reports",
    }


def run_smoke_fake(
    *,
    fake_dir: Path = FAKE_DATA_DIR,
    out_root: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 2 & 3 (`--lane news` and `--lane trackers-macro`) end-to-end on fake data on CPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()

    def _execute(work_dir: Path) -> dict[str, Any]:
        paths = seed_fake_stage1_oof_and_checkpoints(
            fake_dir=fake_dir,
            work_dir=work_dir,
            save_stage1_checkpoints=False,
        )
        news_rep = run_news_lane(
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
        tm_rep = run_trackers_macro_lane(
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
        for mid in ("N2", "N3", "N4", "N5", "N6", "P2", "P3", "P4", "P5", "X3", "X4"):
            p = paths["oof_dir"] / f"{mid}_oof.parquet"
            df = read_parquet(p, "scores")
            assert not df.empty, f"{mid}_oof.parquet is empty!"
            validate_oof_scores(df, enforce_oof_gap=True, allow_live=False)

        for ckpt in ("N2", "n3_n6", "P2", "P3", "P4", "P5", "X3", "X4"):
            assert (paths["models_dir"] / ckpt).is_dir(), f"Missing checkpoint dir {ckpt}"

        return {
            "status": "PASS",
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "news_decisions": {k: v["decision"] for k, v in news_rep["models"].items()},
            "trackers_macro_decisions": {k: v["decision"] for k, v in tm_rep["models"].items()},
        }

    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)
        return _execute(out_root)
    with tempfile.TemporaryDirectory(prefix="w3_s2_3_smoke_") as tmp:
        return _execute(Path(tmp))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 3 Stage 2 & 3 expanding walk-forward OOF training + scoring driver."
    )
    parser.add_argument(
        "--lane",
        choices=("news", "trackers-macro", "both"),
        default=None,
        help="Execution lane: 'news' (cuda:0: N2 -> N3..N6), 'trackers-macro' (cuda:1+CPU: P2..P5 -> X3 -> X4), or 'both'.",
    )
    parser.add_argument(
        "--smoke-fake",
        action="store_true",
        help="Run end-to-end CPU-only smoke test on tests/fake_data/ (sets CUDA_VISIBLE_DEVICES='').",
    )
    parser.add_argument("--smoke-out-dir", type=Path, default=None, help="Optional persistent output dir for --smoke-fake.")
    parser.add_argument("--clean-dir", type=Path, default=DATA_CLEAN_DIR)
    parser.add_argument("--labels-path", type=Path, default=DATA_LABELS_DIR / "labels.parquet")
    parser.add_argument("--oof-dir", type=Path, default=DATA_DIR / "scores" / "oof")
    parser.add_argument("--baselines-dir", type=Path, default=DATA_DIR / "scores" / "baselines")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR / "wave3")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--gate-path", type=Path, default=None)
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated model IDs to train/score in the lane (e.g. 'N3,N4,N5,N6' or 'P2,P3,P4,P5,X3,X4').",
    )
    parser.add_argument("--device", type=str, default=None, help="Override torch device (defaults: cuda:0 for news, cuda:1 for trackers-macro).")
    parser.add_argument("--cuda-device", type=str, default=None, help="Optional CUDA device index or name (e.g. '0', '1', 'cuda:0'); respects CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--min-train-years", type=int, default=3)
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

    if args.lane is None:
        raise SystemExit("Pass --lane {news,trackers-macro,both} or --smoke-fake.")

    require_data_gate(gate_path=args.gate_path)
    results: dict[str, Any] = {}
    if args.lane in ("news", "both"):
        news_sel, news_exp = _parse_lane_models(
            args.models,
            NEWS_LANE_MODELS,
            allow_other_lane=(args.lane == "both"),
        )
        if (not news_exp) or news_sel:
            dev = _resolve_lane_device("news", device_arg=args.device, cuda_device_arg=args.cuda_device)
            results["news"] = run_news_lane(
                clean_dir=args.clean_dir,
                labels_path=args.labels_path,
                oof_dir=args.oof_dir,
                baselines_dir=args.baselines_dir,
                models_dir=args.models_dir,
                reports_dir=args.reports_dir,
                gate_path=args.gate_path,
                device=dev,
                use_kept_or_baseline=args.use_kept_or_baseline,
                tiny=args.tiny,
                is_fake=False,
                min_train_years=args.min_train_years,
                selected_models=sorted(news_sel) if news_exp else None,
            )
    if args.lane in ("trackers-macro", "both"):
        tm_sel, tm_exp = _parse_lane_models(
            args.models,
            TRACKERS_MACRO_LANE_MODELS,
            allow_other_lane=(args.lane == "both"),
        )
        if (not tm_exp) or tm_sel:
            dev = _resolve_lane_device("trackers-macro", device_arg=args.device, cuda_device_arg=args.cuda_device)
            results["trackers-macro"] = run_trackers_macro_lane(
                clean_dir=args.clean_dir,
                labels_path=args.labels_path,
                oof_dir=args.oof_dir,
                baselines_dir=args.baselines_dir,
                models_dir=args.models_dir,
                reports_dir=args.reports_dir,
                gate_path=args.gate_path,
                device=dev,
                use_kept_or_baseline=args.use_kept_or_baseline,
                tiny=args.tiny,
                is_fake=False,
                min_train_years=args.min_train_years,
                selected_models=sorted(tm_sel) if tm_exp else None,
            )
    print(json.dumps({k: v["stage"] for k, v in results.items()}, indent=2))
    return results


if __name__ == "__main__":
    main()
