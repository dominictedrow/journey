"""Wave 1 Task D12: S&P 500 historical membership, GICS sectors, Alpaca metadata & XNYS calendar."""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "D12Config",
    "DownloadSummary",
    "GICS_SECTOR_CODES",
    "INTERVALS_SCHEMA",
    "build_membership_intervals",
    "build_xnys_calendar_rows",
    "download_all",
    "get_sp500_members_as_of",
    "is_sp500_member_as_of",
    "load_alpaca_credentials",
    "parse_fja_historical",
    "parse_fja_intervals",
    "parse_wikipedia_changes",
    "parse_wikipedia_constituents",
    "resolve_sector_map",
    "validate_membership_intervals",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        from src.ingest.d12_sp500_membership import downloader

        return getattr(downloader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
