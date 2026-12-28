"""Wave 1 Task D7: Geopolitical news (GDELT 2.0 Doc API) + Federal Reserve FOMC downloader."""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "ARTICLES_SOURCE_FED",
    "ARTICLES_SOURCE_GDELT",
    "DEFAULT_FED_RPS",
    "DEFAULT_GDELT_QUERY",
    "DEFAULT_GDELT_RPS",
    "DownloadSummary",
    "FED_CALENDARS_URL",
    "FED_HISTORICAL_URL_TEMPLATE",
    "FED_RSS_URL",
    "FomcClient",
    "GDELT_DOC_URL",
    "GDELT_MAX_RECORDS",
    "GdeltDocClient",
    "SOURCE_NAME",
    "SizeEstimate",
    "build_gdelt_windows",
    "compute_fomc_tone",
    "consolidate_raw_to_clean",
    "estimate_full_history_size",
    "extract_fomc_statement_links_from_calendars",
    "extract_fomc_statement_links_from_historical",
    "normalize_fomc_statements",
    "normalize_gdelt_articles",
    "parse_fed_release_datetime_utc",
    "parse_fomc_statement_html",
    "parse_rss_items",
    "run_download",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        from src.ingest.d7_gdelt_fed import downloader

        return getattr(downloader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
