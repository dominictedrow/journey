"""Dukascopy (with Yahoo Finance futures fallback) commodity candle downloader (Task D5)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "COMMODITY_SPECS",
    "CommoditySpec",
    "DUKASCOPY_SOURCE_TAG",
    "YAHOO_SOURCE_TAG",
    "bars_to_series_df",
    "decode_candles_bi5",
    "decode_ticks_bi5",
    "download_commodities",
    "estimate_full_size",
    "load_commodity_universe",
    "parse_yahoo_chart_json",
    "resample_candles_to_bars",
    "resample_ticks_to_bars",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        mod = import_module("src.ingest.d5_commodities.downloader")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
