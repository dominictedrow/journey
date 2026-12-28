"""Wave 1 Task D9: Foreign policy rates and first-published GDP downloader."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ECONOMIES",
    "D9Downloader",
    "build_d9_dataframe",
    "main",
    "run_download",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.ingest.d9_foreign_macro import downloader

        return getattr(downloader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
