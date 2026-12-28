"""Wave 1 Task D2: Alpaca SIP L1 quotes (best bid/ask) & trades downloader."""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "ALPACA_DATA_URL",
    "AlpacaQuotesClient",
    "DEFAULT_FEED",
    "DEFAULT_RPS",
    "DownloadSummary",
    "ORDER_BOOK_SOURCE",
    "QuoteSizeEstimate",
    "SOURCE_NAME",
    "TRADES_SOURCE",
    "build_rth_snapshot_windows",
    "estimate_quotes_footprint",
    "filter_quotes",
    "load_alpaca_credentials",
    "load_sample_symbols",
    "load_symbols_from_file",
    "normalize_quotes_to_order_book",
    "normalize_trades_to_series",
    "run_density_probe",
    "run_download",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        from src.ingest.d2_alpaca_quotes import downloader

        return getattr(downloader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
