"""Frozen Parquet & DuckDB schemas for all five Portfolio Manager v2 tables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TableName = Literal["series", "articles", "order_book", "labels", "scores"]

SERIES_COLUMNS: tuple[str, ...] = (
    "asset_id",
    "event_time",
    "known_time",
    "field",
    "value",
    "source",
)

ARTICLES_COLUMNS: tuple[str, ...] = (
    "article_id",
    "published_time",
    "known_time",
    "symbols",
    "headline",
    "body",
    "source",
)

ORDER_BOOK_COLUMNS: tuple[str, ...] = (
    "asset_id",
    "time",
    "side",
    "level",
    "price",
    "size",
    "source",
)

LABELS_COLUMNS: tuple[str, ...] = (
    "asset_id",
    "run_time",
    "label_name",
    "value",
    "label_end_time",
)

SCORES_COLUMNS: tuple[str, ...] = (
    "run_time",
    "model_id",
    "output_name",
    "asset_id",
    "value",
    "missing_flag",
    "fold_id",
    "trained_through",
)

UTC_TS = pa.timestamp("ns", tz="UTC")

SERIES_SCHEMA = pa.schema(
    [
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("event_time", UTC_TS, nullable=False),
        pa.field("known_time", UTC_TS, nullable=False),
        pa.field("field", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("source", pa.string(), nullable=False),
    ]
)

ARTICLES_SCHEMA = pa.schema(
    [
        pa.field("article_id", pa.string(), nullable=False),
        pa.field("published_time", UTC_TS, nullable=False),
        pa.field("known_time", UTC_TS, nullable=False),
        pa.field("symbols", pa.list_(pa.string()), nullable=False),
        pa.field("headline", pa.string(), nullable=False),
        pa.field("body", pa.string(), nullable=True),
        pa.field("source", pa.string(), nullable=False),
    ]
)

ORDER_BOOK_SCHEMA = pa.schema(
    [
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("time", UTC_TS, nullable=False),
        pa.field("side", pa.string(), nullable=False),
        pa.field("level", pa.int32(), nullable=False),
        pa.field("price", pa.float64(), nullable=False),
        pa.field("size", pa.float64(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
    ]
)

LABELS_SCHEMA = pa.schema(
    [
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("run_time", UTC_TS, nullable=False),
        pa.field("label_name", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("label_end_time", UTC_TS, nullable=False),
    ]
)

SCORES_SCHEMA = pa.schema(
    [
        pa.field("run_time", UTC_TS, nullable=False),
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("output_name", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=False),
        pa.field("missing_flag", pa.int8(), nullable=False),
        pa.field("fold_id", pa.string(), nullable=False),
        pa.field("trained_through", UTC_TS, nullable=False),
    ]
)

TABLE_COLUMNS: dict[TableName, tuple[str, ...]] = {
    "series": SERIES_COLUMNS,
    "articles": ARTICLES_COLUMNS,
    "order_book": ORDER_BOOK_COLUMNS,
    "labels": LABELS_COLUMNS,
    "scores": SCORES_COLUMNS,
}

TABLE_SCHEMAS: dict[TableName, pa.Schema] = {
    "series": SERIES_SCHEMA,
    "articles": ARTICLES_SCHEMA,
    "order_book": ORDER_BOOK_SCHEMA,
    "labels": LABELS_SCHEMA,
    "scores": SCORES_SCHEMA,
}

TIMESTAMP_COLUMNS: dict[TableName, tuple[str, ...]] = {
    "series": ("event_time", "known_time"),
    "articles": ("published_time", "known_time"),
    "order_book": ("time",),
    "labels": ("run_time", "label_end_time"),
    "scores": ("run_time", "trained_through"),
}


def coerce_utc_timestamps(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    """Return a copy with specified columns coerced to timezone-aware UTC nanosecond timestamps."""
    out = df.copy()
    for col in cols:
        if col in out.columns:
            ser = pd.to_datetime(out[col], utc=True)
            out[col] = ser.astype("datetime64[ns, UTC]")
    return out


def _normalize_symbols(val: object) -> list[str]:
    if isinstance(val, (list, tuple)):
        return [str(v) for v in val]
    if hasattr(val, "tolist") and not isinstance(val, (str, bytes)):
        seq = val.tolist()
        if isinstance(seq, list):
            return [str(v) for v in seq]
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    return [str(val)]


def write_parquet(df: pd.DataFrame, path: Path | str, table_name: TableName) -> Path:
    """Write a DataFrame to Parquet enforcing the exact frozen PyArrow schema (ns UTC, zero truncation)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = TABLE_COLUMNS[table_name]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for '{table_name}': {missing}")
    ordered = coerce_utc_timestamps(df.loc[:, list(cols)], TIMESTAMP_COLUMNS[table_name])
    if table_name == "articles":
        ordered["symbols"] = ordered["symbols"].apply(_normalize_symbols)
    table = pa.Table.from_pandas(ordered, schema=TABLE_SCHEMAS[table_name], preserve_index=False)
    pq.write_table(table, out_path, compression="zstd")
    return out_path


def read_parquet(path: Path | str, table_name: TableName | None = None) -> pd.DataFrame:
    """Read a single Parquet file or directory/glob via DuckDB or PyArrow with UTC timestamps."""
    p = Path(path)
    if p.is_file():
        df = pq.read_table(p).to_pandas()
    else:
        pattern = str(p / "*.parquet") if p.is_dir() else str(p)
        con = duckdb.connect()
        try:
            df = con.execute("SELECT * FROM read_parquet(?)", [pattern]).df()
        finally:
            con.close()
    if table_name is not None:
        df = coerce_utc_timestamps(df, TIMESTAMP_COLUMNS[table_name])
    return df
