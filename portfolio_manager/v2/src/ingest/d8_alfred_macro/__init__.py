"""Wave 1 Task D8: ALFRED first-published US macro vintages downloader."""

from __future__ import annotations

from typing import Any

__all__ = [
    "AlfredDownloader",
    "AlfredSeriesSpec",
    "D8_SERIES_SPECS",
    "at_et_utc",
    "build_vintage_windows",
    "normalize_observations_to_series",
    "parse_fred_value",
    "run_d8_download",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.ingest.d8_alfred_macro import downloader

        return getattr(downloader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
