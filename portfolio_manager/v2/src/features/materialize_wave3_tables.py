"""Materialize unified Wave 3 clean Parquet tables via DuckDB behind the signed data gate.

Creates strictly point-in-time unified tables in ``data/clean/`` without altering raw files or
``contracts/``:
  - ``series.parquet``: all clean D1..D12 series rows (<= 2026-12-28T00:00:00Z) + strictly
    causal 1-to-1 field aliases matching ``configs/models/*.yaml`` (``dxy``, ``global_liquidity``,
    ``eps_actual``, ``foreign_cb_rate``, and vintage-causal ``us_cpi_yoy``).
  - ``series_core.parquet``: 36 core equities/ETFs + 13 crypto + 6 commodities (all timeframes)
    + all macro/foreign/core-earnings rows for fast tracker & macro training (P1..P5, X1..X4, N3..N6, O3).
  - ``series_daily.parquet``: all 798 equities/ETFs + 13 crypto + 6 commodities daily candles
    + all macro/foreign/earnings/membership rows for cross-sectional asset models (F1, F2, O1, O4).
  - ``order_book.parquet``: unified ORDER_BOOK_SCHEMA table combining D2 stock L1 and D4 crypto L2.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import yaml

from contracts.schemas import ORDER_BOOK_SCHEMA, SERIES_SCHEMA, coerce_utc_timestamps
from src.lock import require_data_gate
from src.paths import CONFIGS_DIR, DATA_CLEAN_DIR, DATA_DIR, MODELS_DIR

DATASET_UPPER_BOUND_UTC = "2026-12-28T00:00:00Z"
SEALED_START_UTC = "2026-06-28T00:00:00Z"


def _build_causal_cpi_yoy_df(d8_path: Path) -> pd.DataFrame:
    """Compute strictly causal YoY % CPI inflation at each first-published ALFRED known_time."""
    con = duckdb.connect()
    try:
        cpi = con.execute(
            """
            SELECT asset_id, event_time, known_time, value, source
            FROM read_parquet(?)
            WHERE field = 'us_cpi_index' AND value IS NOT NULL AND value > 0
            ORDER BY known_time ASC, event_time ASC
            """,
            [str(d8_path)],
        ).df()
    finally:
        con.close()

    if cpi.empty:
        return pd.DataFrame(columns=["asset_id", "event_time", "known_time", "field", "value", "source"])

    cpi = coerce_utc_timestamps(cpi, ("event_time", "known_time"))
    # Keep strictly first-published observations as they arrive chronologically by known_time
    seen_events: dict[pd.Timestamp, tuple[pd.Timestamp, float]] = {}
    out_rows: list[dict[str, Any]] = []

    for row in cpi.itertuples(index=False):
        ev_t = pd.Timestamp(row.event_time).tz_convert("UTC")
        kn_t = pd.Timestamp(row.known_time).tz_convert("UTC")
        val = float(row.value)
        if not np.isfinite(val) or val <= 0.0:
            continue
        if ev_t not in seen_events:
            seen_events[ev_t] = (kn_t, val)

        # Look for an already-known observation ~1 year earlier (330..400 days prior event_time)
        target_prev = ev_t - pd.Timedelta(days=365)
        best_prev_val: float | None = None
        best_gap_days = 9999.0
        for prev_ev, (prev_kn, prev_val) in seen_events.items():
            if prev_kn > kn_t or prev_ev >= ev_t:
                continue
            diff_days = abs((prev_ev - target_prev).total_seconds()) / 86400.0
            if diff_days <= 35.0 and diff_days < best_gap_days:
                best_gap_days = diff_days
                best_prev_val = prev_val

        if best_prev_val is not None and best_prev_val > 0.0:
            yoy_pct = 100.0 * (val / best_prev_val - 1.0)
            out_rows.append(
                {
                    "asset_id": "MACRO",
                    "event_time": ev_t,
                    "known_time": kn_t,
                    "field": "us_cpi_yoy",
                    "value": float(yoy_pct),
                    "source": str(row.source),
                }
            )

    if not out_rows:
        return pd.DataFrame(columns=["asset_id", "event_time", "known_time", "field", "value", "source"])
    df = pd.DataFrame(out_rows)
    df = (
        df.sort_values(["event_time", "known_time"])
        .drop_duplicates(subset=["asset_id", "field", "event_time"], keep="first")
        .reset_index(drop=True)
    )
    return coerce_utc_timestamps(df, ("event_time", "known_time"))


def _resolve_core_assets() -> list[str]:
    assets_cfg = yaml.safe_load((CONFIGS_DIR / "assets.yaml").read_text(encoding="utf-8")) or {}
    base_cfg = yaml.safe_load((CONFIGS_DIR / "models" / "baselines.yaml").read_text(encoding="utf-8")) or {}
    ref = base_cfg.get("catboost", {}).get("reference_assets", {})

    core: set[str] = {"SPY", "MACRO"}
    for key in ("intl_etfs", "crypto_core", "commodities", "fat_caps", "gdp_economies_intl"):
        for item in ref.get(key, []):
            core.add(str(item))
    core.add("US")

    for key in ("sector_etfs", "country_etfs", "fat_cap_stocks", "dat_stocks", "crypto_core", "crypto_alts_candidates", "gdp_economies"):
        val = assets_cfg.get(key, [])
        if isinstance(val, list):
            for item in val:
                core.add(str(item))
        elif isinstance(val, dict):
            for item in val.values():
                core.add(str(item))
    comms = assets_cfg.get("commodities", {})
    if isinstance(comms, dict):
        for item in comms.values():
            core.add(str(item))
    elif isinstance(comms, list):
        for item in comms:
            core.add(str(item))

    # Also include every ticker that has a 30Min file in d1_alpaca_bars
    d1_dir = DATA_CLEAN_DIR / "d1_alpaca_bars"
    if d1_dir.is_dir():
        for p in d1_dir.glob("*_30Min.parquet"):
            core.add(p.name[: -len("_30Min.parquet")])
    return sorted(core)


def materialize_all(clean_dir: Path | None = None) -> dict[str, Any]:
    require_data_gate()
    t0 = time.monotonic()
    root = Path(clean_dir) if clean_dir is not None else DATA_CLEAN_DIR

    for d in (
        DATA_DIR / "scores" / "oof",
        DATA_DIR / "scores" / "baselines",
        MODELS_DIR / "wave3",
        MODELS_DIR / "wave3_baselines",
    ):
        d.mkdir(parents=True, exist_ok=True)

    d8_path = root / "d8_alfred_macro" / "series.parquet"
    cpi_yoy_df = _build_causal_cpi_yoy_df(d8_path)
    cpi_tmp_path = root / "_derived_cpi_yoy.parquet"
    pa_tbl = pa.Table.from_pandas(cpi_yoy_df, schema=SERIES_SCHEMA, preserve_index=False)
    import pyarrow.parquet as pq

    pq.write_table(pa_tbl, cpi_tmp_path, compression="zstd")

    series_globs = [
        str(root / "d1_alpaca_bars" / "*.parquet"),
        str(root / "d3_crypto_bars" / "*.parquet"),
        str(root / "d5_commodities" / "*.parquet"),
        str(root / "d7_gdelt_fed" / "series.parquet"),
        str(root / "d8_alfred_macro" / "series.parquet"),
        str(root / "d9_foreign_macro" / "series.parquet"),
        str(root / "d10_sentiment_flows" / "series.parquet"),
        str(root / "d11_earnings" / "series.parquet"),
        str(root / "d12_sp500_membership" / "series.parquet"),
        str(cpi_tmp_path),
    ]

    series_out = root / "series.parquet"
    series_core_out = root / "series_core.parquet"
    series_daily_out = root / "series_daily.parquet"
    ob_out = root / "order_book.parquet"

    con = duckdb.connect()
    try:
        con.execute("SET threads TO 8")
        # Build unified view capped at DATASET_UPPER_BOUND_UTC (excludes 2027 forward calendar rows)
        # plus strictly causal 1-to-1 field aliases with identical event_time & known_time.
        globs_sql = "[" + ", ".join(f"'{Path(g).as_posix()}'" for g in series_globs) + "]"
        con.execute(
            f"""
            CREATE TEMP VIEW base_series AS
            SELECT
                CAST(asset_id AS VARCHAR) AS asset_id,
                CAST(event_time AS TIMESTAMPTZ) AS event_time,
                CAST(known_time AS TIMESTAMPTZ) AS known_time,
                CAST(field AS VARCHAR) AS field,
                CAST(value AS DOUBLE) AS value,
                CAST(source AS VARCHAR) AS source
            FROM read_parquet({globs_sql})
            WHERE known_time <= CAST('{DATASET_UPPER_BOUND_UTC}' AS TIMESTAMPTZ)
              AND value IS NOT NULL
            """
        )

        con.execute(
            """
            CREATE TEMP VIEW unified_series AS
            SELECT * FROM base_series
            UNION ALL
            SELECT asset_id, event_time, known_time, 'dxy' AS field, value, source
            FROM base_series
            WHERE asset_id = 'MACRO' AND field = 'us_broad_dollar'
            UNION ALL
            SELECT asset_id, event_time, known_time, 'global_liquidity' AS field, value, source
            FROM base_series
            WHERE asset_id = 'MACRO' AND field = 'us_fed_assets'
            UNION ALL
            SELECT asset_id, event_time, known_time, 'foreign_cb_rate' AS field, value, source
            FROM base_series
            WHERE field = 'policy_rate'
            UNION ALL
            SELECT asset_id, event_time, known_time, 'eps_actual' AS field, value, source
            FROM (
                SELECT
                    asset_id, event_time, known_time, value, source,
                    ROW_NUMBER() OVER (
                        PARTITION BY asset_id, event_time
                        ORDER BY known_time ASC
                    ) AS rn
                FROM base_series
                WHERE field = 'eps_diluted_q'
            ) t
            WHERE rn = 1
            """
        )

        con.execute(
            f"COPY (SELECT * FROM unified_series) TO '{series_out.as_posix()}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )

        core_assets = _resolve_core_assets()
        con.register("core_assets_tbl", pd.DataFrame({"asset_id": core_assets}))
        con.execute(
            f"""
            COPY (
                SELECT u.*
                FROM unified_series u
                INNER JOIN core_assets_tbl c ON u.asset_id = c.asset_id
            ) TO '{series_core_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        con.execute(
            f"""
            COPY (
                SELECT *
                FROM unified_series
                WHERE field NOT LIKE '%_30m' AND field NOT LIKE '%_2h'
            ) TO '{series_daily_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        ob_sources = [
            str(root / "d2_alpaca_quotes" / "order_book.parquet"),
            str(root / "d4_crypto_orderbook" / "*_orderbook.parquet"),
        ]
        ob_sql = "[" + ", ".join(f"'{Path(g).as_posix()}'" for g in ob_sources) + "]"
        con.execute(
            f"""
            COPY (
                SELECT
                    CAST(asset_id AS VARCHAR) AS asset_id,
                    CAST(time AS TIMESTAMPTZ) AS time,
                    CAST(side AS VARCHAR) AS side,
                    CAST(level AS INTEGER) AS level,
                    CAST(price AS DOUBLE) AS price,
                    CAST(size AS DOUBLE) AS size,
                    CAST(source AS VARCHAR) AS source
                FROM read_parquet({ob_sql})
                WHERE time <= CAST('{DATASET_UPPER_BOUND_UTC}' AS TIMESTAMPTZ)
            ) TO '{ob_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        summary: dict[str, Any] = {
            "sealed_start_utc": SEALED_START_UTC,
            "dataset_upper_bound_utc": DATASET_UPPER_BOUND_UTC,
            "cpi_yoy_rows": int(len(cpi_yoy_df)),
            "core_assets_count": len(core_assets),
            "tables": {},
        }
        for label, path in (
            ("series", series_out),
            ("series_core", series_core_out),
            ("series_daily", series_daily_out),
            ("order_book", ob_out),
        ):
            tcol = "time" if label == "order_book" else "known_time"
            cnt, mn, mx = con.execute(
                f"SELECT count(*), min({tcol}), max({tcol}) FROM read_parquet(?)",
                [str(path)],
            ).fetchone()
            summary["tables"][label] = {
                "path": str(path),
                "rows": int(cnt),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "min_time": str(mn),
                "max_time": str(mx),
            }
    finally:
        con.close()
        if cpi_tmp_path.exists():
            cpi_tmp_path.unlink()

    # Verify Arrow schema compatibility on header sample
    sample_s = pq.read_table(series_core_out).slice(0, 16).to_pandas()
    sample_s = coerce_utc_timestamps(sample_s, ("event_time", "known_time"))
    _ = pa.Table.from_pandas(sample_s, schema=SERIES_SCHEMA, preserve_index=False)

    sample_ob = pq.read_table(ob_out).slice(0, 16).to_pandas()
    sample_ob = coerce_utc_timestamps(sample_ob, ("time",))
    _ = pa.Table.from_pandas(sample_ob, schema=ORDER_BOOK_SCHEMA, preserve_index=False)

    summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
    return summary


if __name__ == "__main__":
    res = materialize_all()
    print(json.dumps(res, indent=2))
