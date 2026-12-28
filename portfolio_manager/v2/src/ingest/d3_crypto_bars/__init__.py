"""Task D3: Crypto 30m, 2h, and 1d candle downloader (Binance Vision + Alpaca fallback)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "AlpacaCryptoClient",
    "BinanceVisionClient",
    "DownloadSummary",
    "SizeEstimate",
    "estimate_full_history_size",
    "load_crypto_universe",
    "normalize_alpaca_bars_to_series",
    "normalize_asset_id",
    "parse_binance_kline_csv",
    "run_download",
    "to_binance_symbol",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import downloader

        return getattr(downloader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
