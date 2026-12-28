"""Task D4: Crypto L2 order book depth downloader (OKX + CryptoHFTData)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "CryptoHFTDataClient",
    "DownloadSummary",
    "OkxOrderBookClient",
    "OrderBookSizeEstimate",
    "OrderBookState",
    "estimate_full_history_size",
    "load_core_crypto_universe",
    "normalize_asset_id",
    "parse_cryptohftdata_parquet",
    "parse_okx_books_response",
    "parse_okx_history_stream",
    "parse_okx_history_tar_gz",
    "run_download",
    "to_binance_symbol",
    "to_okx_inst_id",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        mod = import_module(".downloader", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
