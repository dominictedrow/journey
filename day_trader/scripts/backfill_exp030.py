"""CLI runner for Option B EXP-030 historical 1-minute backfill."""

from __future__ import annotations

import argparse
import json
import sys

from dt.collect.backfill_exp030 import run_exp030_backfill
from dt.common.config import load_settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Option B EXP-030 historical 1m backfill.")
    ap.add_argument("--skip-core", action="store_true", help="Skip 5-year core ETF backfill")
    ap.add_argument("--skip-yahoo", action="store_true", help="Skip Yahoo 1m futures/VIX poll")
    ap.add_argument("--skip-sp500", action="store_true", help="Skip 2026 500-stock S&P 500 panel")
    args = ap.parse_args(argv)

    settings = load_settings()
    summary = run_exp030_backfill(
        settings,
        skip_core=args.skip_core,
        skip_yahoo=args.skip_yahoo,
        skip_sp500=args.skip_sp500,
    )
    print("[backfill_exp030] COMPLETE:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
