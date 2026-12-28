"""Build validated LABELS_SCHEMA Parquet table from clean Wave 1 data (or fake data).

CPU-only label generation — never trains any model, never touches GPUs, and never
evaluates sealed-test performance.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from contracts.schemas import LABELS_COLUMNS, coerce_utc_timestamps, read_parquet, write_parquet
from contracts.validators import validate_labels
from src.labels.barrier_labels import build_barrier_labels
from src.labels.fill_labels import build_fill_labels
from src.labels.price_labels import build_price_labels
from src.paths import DATA_CLEAN_DIR, DATA_LABELS_DIR, FAKE_DATA_DIR


def load_daily_series_from_clean(clean_dir: Path | str | None = None) -> pd.DataFrame:
    """Load daily OHLCV series across D1 (alpaca), D3 (crypto), and D5 (commodities)."""
    root = Path(clean_dir) if clean_dir is not None else DATA_CLEAN_DIR
    patterns = [
        root / "d1_alpaca_bars" / "*_1Day.parquet",
        root / "d3_crypto_bars" / "*_1d.parquet",
        root / "d5_commodities" / "*_1d.parquet",
    ]
    frames: list[pd.DataFrame] = []
    con = duckdb.connect()
    try:
        for pat in patterns:
            files = sorted(pat.parent.glob(pat.name))
            if not files:
                continue
            df = con.execute(
                "SELECT asset_id, event_time, known_time, field, value, source "
                "FROM read_parquet(?) "
                "WHERE field IN ('open_1d', 'high_1d', 'low_1d', 'close_1d', 'volume_1d')",
                [[str(f) for f in files]],
            ).df()
            frames.append(coerce_utc_timestamps(df, ("event_time", "known_time")))
    finally:
        con.close()

    if not frames:
        return pd.DataFrame(columns=["asset_id", "event_time", "known_time", "field", "value", "source"])
    return pd.concat(frames, ignore_index=True)


def load_quotes_and_trades_from_clean(
    clean_dir: Path | str | None = None,
    *,
    max_d4_snapshots_per_asset: int = 7200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load D2 stock L1 quotes/trades and D4 crypto L0 top-of-book quotes from clean Parquet."""
    root = Path(clean_dir) if clean_dir is not None else DATA_CLEAN_DIR
    ob_parts: list[pd.DataFrame] = []

    ob_path = root / "d2_alpaca_quotes" / "order_book.parquet"
    if ob_path.is_file():
        ob_parts.append(read_parquet(ob_path, "order_book"))

    d4_dir = root / "d4_crypto_orderbook"
    if d4_dir.is_dir():
        for p in sorted(d4_dir.glob("*_orderbook.parquet")):
            df_d4 = read_parquet(p, "order_book")
            l0_d4 = df_d4.loc[df_d4["level"] == 0].copy()
            if l0_d4.empty:
                continue
            if max_d4_snapshots_per_asset > 0:
                uniq_times = np.sort(l0_d4["time"].unique())
                if len(uniq_times) > max_d4_snapshots_per_asset:
                    stride = max(1, len(uniq_times) // max_d4_snapshots_per_asset)
                    keep_times = set(uniq_times[::stride])
                    l0_d4 = l0_d4.loc[l0_d4["time"].isin(keep_times)].copy()
            ob_parts.append(l0_d4)

    ob_df = pd.concat(ob_parts, ignore_index=True) if ob_parts else pd.DataFrame()
    tr_path = root / "d2_alpaca_quotes" / "trades_series.parquet"
    tr_df = read_parquet(tr_path, "series") if tr_path.is_file() else pd.DataFrame()
    return ob_df, tr_df


def _load_article_relevance_for_labels(
    clean_dir: Path | str | None = None,
    labels_dir: Path | str | None = None,
    *,
    edgar_8k_sample_n: int = 3000,
) -> pd.DataFrame:
    """Merge C7 relevance_labels.parquet (filtered to unified articles) + stratified 2016-2025 8-K labels."""
    from src.labels.relevance_labeler import label_articles_df, to_labels_schema_df

    c_root = Path(clean_dir) if clean_dir is not None else DATA_CLEAN_DIR
    l_root = Path(labels_dir) if labels_dir is not None else DATA_LABELS_DIR
    unified_articles_path = c_root / "articles.parquet"
    valid_ids: set[str] | None = None
    if unified_articles_path.is_file():
        con = duckdb.connect()
        try:
            valid_ids = set(
                con.execute(
                    "SELECT article_id FROM read_parquet(?)",
                    [str(unified_articles_path)],
                ).df()["article_id"].astype(str)
            )
        finally:
            con.close()

    parts: list[pd.DataFrame] = []
    rel_path = l_root / "relevance_labels.parquet"
    if rel_path.is_file():
        rel_df = read_parquet(rel_path, "labels")
        if valid_ids is not None:
            rel_df = rel_df.loc[rel_df["asset_id"].astype(str).isin(valid_ids)].copy()
        if not rel_df.empty:
            parts.append(rel_df)

    edgar_8k_path = c_root / "d11_earnings" / "articles_8k.parquet"
    if edgar_8k_path.is_file() and edgar_8k_sample_n > 0:
        a8k = read_parquet(edgar_8k_path, "articles")
        if valid_ids is not None:
            a8k = a8k.loc[a8k["article_id"].astype(str).isin(valid_ids)].copy()
        if not a8k.empty:
            a8k = a8k.sort_values(["known_time", "article_id"]).reset_index(drop=True)
            # Stratified deterministic sample across calendar years so every 2016-2026 year is covered
            a8k["_yr"] = a8k["known_time"].dt.year
            years = sorted(a8k["_yr"].unique())
            per_yr = max(1, edgar_8k_sample_n // max(1, len(years)))
            rng = np.random.default_rng(42)
            picked_idx: list[int] = []
            for yr in years:
                yr_idx = a8k.index[a8k["_yr"] == yr].to_numpy()
                take = min(len(yr_idx), per_yr)
                chosen = rng.choice(yr_idx, size=take, replace=False)
                picked_idx.extend(int(i) for i in np.sort(chosen))
            sampled_8k = a8k.loc[picked_idx].drop(columns=["_yr"]).reset_index(drop=True)
            labeled_8k = to_labels_schema_df(label_articles_df(sampled_8k))
            parts.append(labeled_8k)

    if not parts:
        return pd.DataFrame(columns=list(LABELS_COLUMNS))
    merged = pd.concat(parts, ignore_index=True)
    merged = merged.drop_duplicates(subset=["asset_id", "run_time", "label_name"], keep="first")
    return coerce_utc_timestamps(merged, ("run_time", "label_end_time"))


def build_all_labels(
    *,
    series_df: pd.DataFrame,
    order_book_df: pd.DataFrame | None = None,
    trades_df: pd.DataFrame | None = None,
    fill_require_full_horizon: bool = True,
    vol_window: int = 20,
    min_daily_vol: float = 0.005,
) -> pd.DataFrame:
    """Build price, triple-barrier, and fill-survival labels and validate strictly."""
    price_df = build_price_labels(
        series_df,
        vol_window=vol_window,
        min_daily_vol=min_daily_vol,
    )
    barrier_df = build_barrier_labels(
        series_df,
        side="long",
        vol_window=vol_window,
        min_daily_vol=min_daily_vol,
    )
    if order_book_df is not None and not order_book_df.empty:
        fill_df = build_fill_labels(
            order_book_df,
            trades_df,
            side="buy",
            require_full_horizon=fill_require_full_horizon,
        )
    else:
        fill_df = pd.DataFrame(columns=list(LABELS_COLUMNS))

    parts = [df for df in (price_df, barrier_df, fill_df) if not df.empty]
    if not parts:
        return pd.DataFrame(columns=list(LABELS_COLUMNS))

    out = pd.concat(parts, ignore_index=True)
    out = coerce_utc_timestamps(out, ("run_time", "label_end_time"))
    out["value"] = out["value"].astype("float64")
    out = out.sort_values(["label_name", "asset_id", "run_time"]).reset_index(drop=True)

    dups = int(out.duplicated(subset=["asset_id", "run_time", "label_name"]).sum())
    if dups > 0:
        raise ValueError(f"Duplicate (asset_id, run_time, label_name) rows detected: {dups}")

    validate_labels(out)
    return out


def summarize_labels(df: pd.DataFrame) -> dict[str, Any]:
    """Return non-sensitive mechanical summary stats (counts & date bounds only)."""
    if df.empty:
        return {"total_rows": 0, "n_assets": 0, "by_label": {}}
    by_label: dict[str, dict[str, Any]] = {}
    for name, grp in df.groupby("label_name", sort=True):
        by_label[str(name)] = {
            "rows": int(len(grp)),
            "assets": int(grp["asset_id"].nunique()),
            "min_run_time": grp["run_time"].min().isoformat(),
            "max_run_time": grp["run_time"].max().isoformat(),
            "max_label_end_time": grp["label_end_time"].max().isoformat(),
            "null_values": int(grp["value"].isna().sum()),
        }
    return {
        "total_rows": int(len(df)),
        "n_assets": int(df["asset_id"].nunique()),
        "min_run_time": df["run_time"].min().isoformat(),
        "max_run_time": df["run_time"].max().isoformat(),
        "max_label_end_time": df["label_end_time"].max().isoformat(),
        "by_label": by_label,
    }


def build_from_clean_data(
    *,
    clean_dir: Path | str | None = None,
    out_path: Path | str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build and persist ``data/labels/labels.parquet`` from clean Wave 1 Parquet files."""
    series_df = load_daily_series_from_clean(clean_dir)
    ob_df, tr_df = load_quotes_and_trades_from_clean(clean_dir)
    labels_df = build_all_labels(series_df=series_df, order_book_df=ob_df, trades_df=tr_df)
    rel_df = _load_article_relevance_for_labels(clean_dir=clean_dir)
    if not rel_df.empty:
        labels_df = pd.concat([labels_df, rel_df], ignore_index=True)
        labels_df = coerce_utc_timestamps(labels_df, ("run_time", "label_end_time"))
        labels_df["value"] = labels_df["value"].astype("float64")
        labels_df = labels_df.drop_duplicates(
            subset=["asset_id", "run_time", "label_name"], keep="first"
        )
        labels_df = labels_df.sort_values(["label_name", "asset_id", "run_time"]).reset_index(
            drop=True
        )
        validate_labels(labels_df)
    target = Path(out_path) if out_path is not None else (DATA_LABELS_DIR / "labels.parquet")
    write_parquet(labels_df, target, "labels")
    return target, summarize_labels(labels_df)


def build_from_fake_data(
    *,
    fake_dir: Path | str | None = None,
    out_path: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify label builders on ``tests/fake_data/`` without overwriting frozen fake fixtures."""
    root = Path(fake_dir) if fake_dir is not None else FAKE_DATA_DIR
    series_df = read_parquet(root / "series.parquet", "series")
    ob_df = read_parquet(root / "order_book.parquet", "order_book")
    labels_df = build_all_labels(series_df=series_df, order_book_df=ob_df, trades_df=None)
    if out_path is not None:
        write_parquet(labels_df, out_path, "labels")
    return labels_df, summarize_labels(labels_df)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build validated Portfolio Manager v2 labels table (CPU-only).")
    parser.add_argument("--clean-dir", type=str, default=None, help="Override data/clean directory.")
    parser.add_argument("--out", type=str, default=None, help="Output Parquet path (default: data/labels/labels.parquet).")
    parser.add_argument("--fake", action="store_true", help="Run verification on tests/fake_data/ instead of clean data.")
    args = parser.parse_args(argv)

    if args.fake:
        _, stats = build_from_fake_data(out_path=args.out)
        print(f"Fake-data label build complete: {stats['total_rows']} rows across {stats['n_assets']} assets.")
    else:
        target, stats = build_from_clean_data(clean_dir=args.clean_dir, out_path=args.out)
        print(f"Wrote {target}: {stats['total_rows']} rows across {stats['n_assets']} assets.")
    for name, info in stats["by_label"].items():
        print(
            f"  {name}: rows={info['rows']}, assets={info['assets']}, "
            f"range=[{info['min_run_time']} .. {info['max_run_time']}], "
            f"max_end={info['max_label_end_time']}"
        )


if __name__ == "__main__":
    main()
