"""CLI runner for EXP-032 7-year (2020-2026) historical 1-minute SIP + Yahoo backfill."""

from __future__ import annotations

import argparse
import json
import sys

from dt.collect.backfill_exp032 import run_exp032_backfill
from dt.common.config import load_settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run EXP-032 7-year historical 1m SIP backfill.")
    ap.add_argument("--skip-core", action="store_true", help="Skip 7-year core+sector ETF backfill")
    ap.add_argument("--skip-yahoo", action="store_true", help="Skip Yahoo 1m futures/VIX refresh")
    ap.add_argument("--skip-sp500", action="store_true", help="Skip 2020-2025 S&P 500 1m panel")
    ap.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=[2020, 2021, 2022, 2023, 2024, 2025],
        help="Historical S&P 500 years to backfill (default: 2020..2025)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Concurrent worker threads sharing the global max_rps limiter (default: 2)",
    )
    ap.add_argument("--no-db", action="store_true", help="Skip PostgreSQL inserts")
    args = ap.parse_args(argv)

    settings = load_settings()
    summary = run_exp032_backfill(
        settings,
        skip_core=args.skip_core,
        skip_yahoo=args.skip_yahoo,
        skip_sp500=args.skip_sp500,
        years=args.years,
        num_workers=args.workers,
        insert_db=not args.no_db,
    )
    print("[backfill_exp032] COMPLETE:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
