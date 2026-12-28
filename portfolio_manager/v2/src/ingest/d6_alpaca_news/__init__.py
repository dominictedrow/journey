"""Wave 1 Task D6: Alpaca News API stock & crypto news downloader."""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "ALPACA_NEWS_URL",
    "ARTICLES_SOURCE",
    "AlpacaNewsClient",
    "BodyTextStats",
    "DEFAULT_RPS",
    "DEFAULT_START_DATE",
    "DownloadSummary",
    "PAGE_LIMIT",
    "SOURCE_NAME",
    "SizeEstimate",
    "build_date_windows",
    "compute_body_stats",
    "consolidate_raw_to_clean",
    "estimate_full_history_size",
    "flag_missing_body",
    "load_alpaca_credentials",
    "normalize_news_to_articles",
    "run_download",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        from src.ingest.d6_alpaca_news import downloader

        return getattr(downloader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
