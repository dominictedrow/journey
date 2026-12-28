"""Wave 1 Task D10: MOVE index, CFTC TFF positioning, sentiment, and crypto ETF flows."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_CLEAN_PATH",
    "DEFAULT_RAW_DIR",
    "DownloadSummary",
    "cftc_release_known_time",
    "import_aaii_file",
    "parse_aaii_dataframe",
    "parse_cftc_tff_csv",
    "parse_farside_html",
    "parse_fear_greed_json",
    "parse_sosovalue_json",
    "parse_yahoo_move_json",
    "run_download",
    "sosovalue_known_time",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.ingest.d10_sentiment_flows import downloader

        return getattr(downloader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
