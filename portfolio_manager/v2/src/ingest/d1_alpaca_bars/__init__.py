"""Wave 1 Task D1: Alpaca 1Day & 30Min stock/ETF bar downloader."""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "AlpacaBarsClient",
    "DEFAULT_ADJUSTMENT",
    "DEFAULT_FEED",
    "DEFAULT_RPS",
    "DEFAULT_START_DATE",
    "DownloadSummary",
    "SERIES_SOURCE",
    "SOURCE_NAME",
    "SizeEstimate",
    "estimate_full_history_size",
    "load_alpaca_credentials",
    "load_core_symbols",
    "load_symbols_from_file",
    "normalize_bars_to_series",
    "run_download",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        from src.ingest.d1_alpaca_bars import downloader

        return getattr(downloader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
