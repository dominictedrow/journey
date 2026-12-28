"""Unit tests for Wave 1 Task D11 (SEC EDGAR + Alpha Vantage earnings downloader)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from contracts.schemas import read_parquet
from contracts.validators import validate_series
from src.ingest.d11_earnings.downloader import (
    D11Config,
    av_earnings_to_rows,
    download_all,
    download_alpha_vantage_earnings,
    download_sec_edgar,
    estimate_full_universe_gb,
    normalize_companyfacts,
    validate_sec_user_agent,
)


class FakeResponse:
    """Minimal httpx.Response stub for mocked HTTP downloads."""

    def __init__(self, payload: dict[str, Any] | list[Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.content = json.dumps(payload).encode("utf-8")
        self.headers: dict[str, str] = {}

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request("GET", "https://example.test")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=req, response=resp)


class FakeClient:
    """Mocked RateLimitedClient recording URLs and returning canned responses."""

    def __init__(self, routes: dict[str, FakeResponse | Exception]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> FakeResponse:
        self.calls.append((url, params))
        key = url
        if params and "symbol" in params:
            key = f"{url}?symbol={params['symbol']}"
        res = self.routes.get(key)
        if res is None:
            return FakeResponse({}, status_code=404)
        if isinstance(res, Exception):
            raise res
        return res

    def close(self) -> None:
        return None


def _sample_sec_routes(fail_second: bool = False) -> dict[str, FakeResponse | Exception]:
    tickers_payload = {
        "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
        "1": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
    }
    aapl_sub = {
        "cik": "0000320193",
        "filings": {
            "recent": {
                "accessionNumber": ["0000320193-24-000123"],
                "acceptanceDateTime": ["2024-05-03T20:30:15.000Z"],
            },
            "files": [{"name": "CIK0000320193-submissions-001.json"}],
        },
    }
    aapl_sub_page = {
        "accessionNumber": ["0000320193-23-000106"],
        "acceptanceDateTime": ["2023-11-03T22:04:10.000Z"],
    }
    aapl_facts = {
        "cik": 320193,
        "facts": {
            "us-gaap": {
                "EarningsPerShareDiluted": {
                    "units": {
                        "USD/shares": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-03-30",
                                "val": 1.53,
                                "accn": "0000320193-24-000123",
                                "filed": "2024-05-03",
                                "form": "10-Q",
                            },
                            # 9-month YTD duration (~270d) should be ignored to avoid collision
                            {
                                "start": "2023-10-01",
                                "end": "2024-06-29",
                                "val": 4.95,
                                "accn": "0000320193-24-000123",
                                "filed": "2024-05-03",
                                "form": "10-Q",
                            },
                            # Malformed future period end (known_time <= event_time) must be dropped
                            {
                                "start": "2029-01-01",
                                "end": "2029-03-30",
                                "val": 9.99,
                                "accn": "0000320193-24-000123",
                                "filed": "2024-05-03",
                                "form": "10-Q",
                            },
                        ]
                    }
                },
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-09-25",
                                "end": "2023-09-30",
                                "val": 383285000000.0,
                                "accn": "0000320193-23-000106",
                                "filed": "2023-11-03",
                                "form": "10-K",
                            },
                            # Missing acceptanceDateTime -> uses filed + 1d 00:00 ET fallback
                            {
                                "start": "2021-09-26",
                                "end": "2022-09-24",
                                "val": 394328000000.0,
                                "accn": "0000320193-22-000108",
                                "filed": "2022-10-28",
                                "form": "10-K",
                            },
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "end": "2024-03-30",
                                "val": 337411000000.0,
                                "accn": "0000320193-24-000123",
                                "filed": "2024-05-03",
                                "form": "10-Q",
                            }
                        ]
                    }
                },
            }
        },
    }
    nvda_sub = {
        "cik": "0001045810",
        "filings": {
            "recent": {
                "accessionNumber": ["0001045810-24-000029"],
                "acceptanceDateTime": ["2024-02-21T21:20:00.000Z"],
            },
            "files": [],
        },
    }
    nvda_facts = {
        "cik": 1045810,
        "facts": {
            "us-gaap": {
                "EarningsPerShareDiluted": {
                    "units": {
                        "USD/shares": [
                            {
                                "start": "2023-10-30",
                                "end": "2024-01-28",
                                "val": 4.93,
                                "accn": "0001045810-24-000029",
                                "filed": "2024-02-21",
                                "form": "10-K",
                            }
                        ]
                    }
                }
            }
        },
    }

    routes: dict[str, FakeResponse | Exception] = {
        "https://www.sec.gov/files/company_tickers.json": FakeResponse(tickers_payload),
        "https://data.sec.gov/submissions/CIK0000320193.json": FakeResponse(aapl_sub),
        "https://data.sec.gov/submissions/CIK0000320193-submissions-001.json": FakeResponse(aapl_sub_page),
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json": FakeResponse(aapl_facts),
        "https://data.sec.gov/submissions/CIK0001045810.json": (
            RuntimeError("simulated drop") if fail_second else FakeResponse(nvda_sub)
        ),
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json": FakeResponse(nvda_facts),
    }
    return routes


def test_user_agent_and_rate_limit_guards() -> None:
    with pytest.raises(RuntimeError, match="@"):
        validate_sec_user_agent("InvalidUserAgent")
    with pytest.raises(RuntimeError, match="@"):
        validate_sec_user_agent(None)
    assert validate_sec_user_agent("QuantPipeline user@example.com") == "QuantPipeline user@example.com"

    with pytest.raises(ValueError, match="8.0"):
        D11Config(sec_rps=10.0)


def test_normalize_companyfacts_pit_and_causality() -> None:
    facts = _sample_sec_routes()["https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"].json()
    import pandas as pd

    accepted = {
        "0000320193-24-000123": pd.Timestamp("2024-05-03T20:30:15Z"),
        "0000320193-23-000106": pd.Timestamp("2023-11-03T22:04:10Z"),
    }
    rows, stats = normalize_companyfacts("AAPL", facts, accepted)
    assert stats["accepted_rows"] == 3  # eps_diluted_q, revenue_fy (2023), total_assets
    assert stats["fallback_known_time"] == 1  # revenue_fy (2022)
    assert stats["dropped_causality"] == 1  # malformed 2029-03-30 row
    fields = {r["field"] for r in rows}
    assert fields == {"eps_diluted_q", "revenue_fy", "total_assets"}
    for row in rows:
        assert row["known_time"] > row["event_time"]


def test_sec_download_resume_and_parquet_validation(tmp_path: Path) -> None:
    cfg = D11Config(raw_dir=tmp_path / "raw", clean_dir=tmp_path / "clean", sec_rps=8.0)

    # 1) Simulated interruption on 2nd CIK (NVDA fails after AAPL finishes)
    failing_client = FakeClient(_sample_sec_routes(fail_second=True))
    ticker_map = {"AAPL": "0000320193", "NVDA": "0001045810"}
    rows_partial, stats_partial = download_sec_edgar(
        ticker_map,
        cfg,
        user_agent="QuantTest test@example.com",
        client=failing_client,  # type: ignore[arg-type]
    )
    assert stats_partial["ciks_downloaded"] == 1
    assert len(stats_partial["ciks_failed"]) == 1
    assert (cfg.raw_dir / "sec" / "companyfacts" / "CIK0000320193.json").is_file()
    assert len(rows_partial) == 4

    # 2) Resume with healthy client: AAPL is skipped from disk, only NVDA is fetched
    healthy_client = FakeClient(_sample_sec_routes(fail_second=False))
    rows_full, stats_resumed = download_sec_edgar(
        ticker_map,
        cfg,
        user_agent="QuantTest test@example.com",
        client=healthy_client,  # type: ignore[arg-type]
    )
    assert stats_resumed["ciks_resumed_from_disk"] == 1
    assert stats_resumed["ciks_downloaded"] == 1
    assert stats_resumed["ciks_failed"] == []
    fetched_urls = [u for u, _ in healthy_client.calls]
    assert all("0000320193" not in u for u in fetched_urls)
    assert any("0001045810" in u for u in fetched_urls)
    assert len(rows_full) == 5

    # 3) Full end-to-end download_all with already cached SEC data (0 SEC requests needed)
    e2e_client = FakeClient(_sample_sec_routes(fail_second=False))
    summary = download_all(
        tickers=["AAPL", "NVDA"],
        cfg=cfg,
        sec_user_agent="QuantTest test@example.com",
        av_api_key=None,
        sec_client=e2e_client,  # type: ignore[arg-type]
        notify_dom=False,
    )
    assert summary["total_rows"] == 5
    assert summary["av_stats"]["status"] == "skipped_missing_key"
    parquet_df = read_parquet(cfg.clean_dir / "series.parquet", table_name="series")
    validate_series(parquet_df, allow_nan_values=False)
    assert set(parquet_df["asset_id"]) == {"AAPL", "NVDA"}

    est = estimate_full_universe_gb(cfg.raw_dir, sample_ciks_count=2)
    assert est["estimated_total_gb"] > 0


def test_alpha_vantage_hook_and_daily_quota(tmp_path: Path) -> None:
    cfg = D11Config(raw_dir=tmp_path / "raw", clean_dir=tmp_path / "clean", av_daily_limit=2)
    routes = {
        "https://www.alphavantage.co/query?symbol=AAPL": FakeResponse(
            {
                "symbol": "AAPL",
                "quarterlyEarnings": [
                    {
                        "fiscalDateEnding": "2024-03-30",
                        "reportedDate": "2024-05-02",
                        "reportTime": "amc",
                        "reportedEPS": "1.53",
                        "estimatedEPS": "1.50",
                        "surprise": "0.03",
                        "surprisePercentage": "2.0",
                    }
                ],
            }
        ),
        "https://www.alphavantage.co/query?symbol=NVDA": FakeResponse(
            {
                "symbol": "NVDA",
                "quarterlyEarnings": [
                    {
                        "fiscalDateEnding": "2024-01-28",
                        "reportedDate": "2024-02-21",
                        "reportTime": "bmo",
                        "reportedEPS": "4.93",
                        "estimatedEPS": "4.60",
                        "surprise": "0.33",
                        "surprisePercentage": "7.17",
                    }
                ],
            }
        ),
        "https://www.alphavantage.co/query?symbol=MSFT": FakeResponse(
            {
                "symbol": "MSFT",
                "quarterlyEarnings": [
                    {
                        "fiscalDateEnding": "2024-03-31",
                        "reportedDate": "2024-04-25",
                        "reportTime": "",
                        "reportedEPS": "2.94",
                        "estimatedEPS": "2.82",
                        "surprise": "0.12",
                        "surprisePercentage": "4.25",
                    }
                ],
            }
        ),
    }
    client = FakeClient(routes)
    day1 = date(2026, 12, 27)
    rows1, st1 = download_alpha_vantage_earnings(
        ["AAPL", "NVDA", "MSFT"],
        cfg,
        api_key="TEST_KEY_NOT_REAL",
        client=client,  # type: ignore[arg-type]
        today_utc=day1,
    )
    # Stops at 2 req/day quota before MSFT
    assert st1["downloaded"] == 2
    assert st1["rate_limit_stopped"] is True
    assert st1["status"] == "daily_quota_reached"
    assert len(rows1) == 8  # 4 fields * 2 tickers

    # Next UTC day resumes: AAPL/NVDA skipped from disk, MSFT fetched
    day2 = date(2026, 12, 28)
    rows2, st2 = download_alpha_vantage_earnings(
        ["AAPL", "NVDA", "MSFT"],
        cfg,
        api_key="TEST_KEY_NOT_REAL",
        client=client,  # type: ignore[arg-type]
        today_utc=day2,
    )
    assert st2["resumed_from_disk"] == 2
    assert st2["downloaded"] == 1
    assert len(rows2) == 12  # all 3 tickers normalized

    # Verify unknown reportTime moves known_time to next day 00:00 ET and amc is 20:00 ET
    msft_rows = av_earnings_to_rows("MSFT", routes["https://www.alphavantage.co/query?symbol=MSFT"].json())
    assert msft_rows[0]["known_time"].isoformat() == "2024-04-26T04:00:00+00:00"
    aapl_rows = av_earnings_to_rows("AAPL", routes["https://www.alphavantage.co/query?symbol=AAPL"].json())
    assert aapl_rows[0]["known_time"].isoformat() == "2024-05-03T00:00:00+00:00"  # 20:00 EDT = 00:00 UTC next day


def test_alpha_vantage_http200_rate_limit_notice(tmp_path: Path) -> None:
    cfg = D11Config(raw_dir=tmp_path / "raw", clean_dir=tmp_path / "clean")
    client = FakeClient(
        {
            "https://www.alphavantage.co/query?symbol=AAPL": FakeResponse(
                {"Information": "Our standard API rate limit is 25 requests per day."}
            )
        }
    )
    rows, st = download_alpha_vantage_earnings(
        ["AAPL"],
        cfg,
        api_key="TEST_KEY_NOT_REAL",
        client=client,  # type: ignore[arg-type]
    )
    assert st["rate_limit_stopped"] is True
    assert st["status"] == "api_notice_rate_limited"
    assert st["downloaded"] == 0
    assert rows == []
    assert not (cfg.raw_dir / "alphavantage" / "AAPL.json").exists()


def test_sec_predecessor_cik_cutoff(tmp_path: Path) -> None:
    cfg = D11Config(raw_dir=tmp_path / "raw", clean_dir=tmp_path / "clean")
    routes = {
        "https://data.sec.gov/submissions/CIK0002115436.json": FakeResponse(
            {
                "cik": "0002115436",
                "filings": {
                    "recent": {
                        "accessionNumber": ["0002115436-26-000010"],
                        "acceptanceDateTime": ["2026-08-03T18:55:38.000Z"],
                    },
                    "files": [],
                },
            }
        ),
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0002115436.json": FakeResponse(
            {
                "cik": 2115436,
                "facts": {
                    "us-gaap": {
                        "Revenues": {
                            "units": {
                                "USD": [
                                    {
                                        "start": "2026-04-01",
                                        "end": "2026-06-30",
                                        "val": 100.0,
                                        "accn": "0002115436-26-000010",
                                        "filed": "2026-08-03",
                                        "form": "10-Q",
                                    }
                                ]
                            }
                        }
                    }
                },
            }
        ),
        "https://data.sec.gov/submissions/CIK0000034088.json": FakeResponse(
            {
                "cik": "0000034088",
                "filings": {
                    "recent": {
                        "accessionNumber": ["0000034088-20-000010"],
                        "acceptanceDateTime": ["2020-05-01T20:00:00.000Z"],
                    },
                    "files": [],
                },
            }
        ),
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0000034088.json": FakeResponse(
            {
                "cik": 34088,
                "facts": {
                    "us-gaap": {
                        "Revenues": {
                            "units": {
                                "USD": [
                                    {
                                        "start": "2020-01-01",
                                        "end": "2020-03-31",
                                        "val": 50.0,
                                        "accn": "0000034088-20-000010",
                                        "filed": "2020-05-01",
                                        "form": "10-Q",
                                    },
                                    # Past cutoff (2026-04-01): must be filtered out from predecessor
                                    {
                                        "start": "2026-01-01",
                                        "end": "2026-03-31",
                                        "val": 99.0,
                                        "accn": "0000034088-20-000010",
                                        "filed": "2026-05-01",
                                        "form": "10-Q",
                                    },
                                ]
                            }
                        }
                    }
                },
            }
        ),
    }
    client = FakeClient(routes)
    rows, stats = download_sec_edgar(
        {"XOM": "0002115436"},
        cfg,
        user_agent="QuantTest test@example.com",
        client=client,  # type: ignore[arg-type]
        predecessor_ciks={"XOM": (("0000034088", "2026-01-01"),)},
    )
    assert stats["ciks_downloaded"] == 2
    assert len(rows) == 2
    assert sorted(r["value"] for r in rows) == [50.0, 100.0]


def test_xbrl_outlier_and_scale_guards() -> None:
    import pandas as pd

    accepted = {
        "acc-2010q1": pd.Timestamp("2010-05-20T20:00:00Z"),
        "acc-2011q1": pd.Timestamp("2011-05-20T20:00:00Z"),
        "acc-2012q1": pd.Timestamp("2012-05-20T20:00:00Z"),
        "acc-2013q1": pd.Timestamp("2013-05-20T20:00:00Z"),
        "acc-2014q1": pd.Timestamp("2014-05-20T20:00:00Z"),
    }
    facts = {
        "cik": 1045810,
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            # Zero shares (BRK-B/NEE bug) -> dropped
                            {"end": "2010-03-31", "val": 0, "accn": "acc-2010q1", "filed": "2010-05-20", "form": "10-Q"},
                            # Corrupted > 1e12 shares (AMD 7.076e14 typo) -> dropped
                            {"end": "2011-03-31", "val": 7.075551e14, "accn": "acc-2011q1", "filed": "2011-05-20", "form": "10-Q"},
                            # Normal ~600M shares
                            {"end": "2012-03-31", "val": 600_000_000, "accn": "acc-2012q1", "filed": "2012-05-20", "form": "10-Q"},
                            {"end": "2013-03-31", "val": 610_000_000, "accn": "acc-2013q1", "filed": "2013-05-20", "form": "10-Q"},
                            {"end": "2014-03-31", "val": 590_000_000, "accn": "acc-2014q1", "filed": "2014-05-20", "form": "10-Q"},
                        ]
                    }
                }
            },
            "us-gaap": {
                "WeightedAverageNumberOfDilutedSharesOutstanding": {
                    "units": {
                        "shares": [
                            # 1,000x omitted scale=-3 typo (NVDA 2010 572k vs 600M) -> dropped
                            {"start": "2010-01-01", "end": "2010-03-31", "val": 572_764, "accn": "acc-2010q1", "filed": "2010-05-20", "form": "10-Q"},
                            {"start": "2012-01-01", "end": "2012-03-31", "val": 605_000_000, "accn": "acc-2012q1", "filed": "2012-05-20", "form": "10-Q"},
                            {"start": "2013-01-01", "end": "2013-03-31", "val": 612_000_000, "accn": "acc-2013q1", "filed": "2013-05-20", "form": "10-Q"},
                            {"start": "2014-01-01", "end": "2014-03-31", "val": 595_000_000, "accn": "acc-2014q1", "filed": "2014-05-20", "form": "10-Q"},
                        ]
                    }
                },
                "ShortTermBorrowings": {
                    "units": {
                        "USD": [
                            # Negative short-term debt (LLY error) -> dropped
                            {"end": "2010-03-31", "val": -18_200_000.0, "accn": "acc-2010q1", "filed": "2010-05-20", "form": "10-Q"},
                            {"end": "2012-03-31", "val": 500_000_000.0, "accn": "acc-2012q1", "filed": "2012-05-20", "form": "10-Q"},
                        ]
                    }
                },
                "LongTermDebt": {
                    "units": {
                        "USD": [
                            {"end": "2010-03-31", "val": -100.0, "accn": "acc-2010q1", "filed": "2010-05-20", "form": "10-Q"},
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {"end": "2010-03-31", "val": 0.0, "accn": "acc-2010q1", "filed": "2010-05-20", "form": "10-Q"},
                            {"end": "2012-03-31", "val": 5_000_000_000.0, "accn": "acc-2012q1", "filed": "2012-05-20", "form": "10-Q"},
                        ]
                    }
                },
                "EarningsPerShareBasic": {
                    "units": {
                        "USD/shares": [
                            # Class-A BRK-B $3,074 EPS anomaly -> dropped
                            {"start": "2010-01-01", "end": "2010-03-31", "val": 3074.0, "accn": "acc-2010q1", "filed": "2010-05-20", "form": "10-Q"},
                            {"start": "2012-01-01", "end": "2012-03-31", "val": 1.25, "accn": "acc-2012q1", "filed": "2012-05-20", "form": "10-Q"},
                        ]
                    }
                },
            },
        },
    }

    rows, stats = normalize_companyfacts("NVDA", facts, accepted)
    assert stats["dropped_outlier_shares"] == 2
    assert stats["dropped_outlier_share_scale"] == 1
    assert stats["dropped_outlier_balance_sheet"] == 3
    assert stats["dropped_outlier_eps"] == 1

    by_field: dict[str, list[float]] = {}
    for r in rows:
        by_field.setdefault(r["field"], []).append(r["value"])

    assert all(0 < v <= 1e12 for v in by_field["shares_outstanding"])
    assert len(by_field["shares_diluted_q"]) == 3
    assert min(by_field["shares_diluted_q"]) > 500_000_000
    assert by_field["short_term_debt"] == [500_000_000.0]
    assert "long_term_debt" not in by_field
    assert by_field["total_assets"] == [5_000_000_000.0]
    assert by_field["eps_basic_q"] == [1.25]


def test_extract_sec_8k_articles_pit_and_dual_class_merge(tmp_path: Path) -> None:
    import pandas as pd

    from contracts.validators import validate_articles
    from src.ingest.d11_earnings.edgar_8k import extract_sec_8k_articles

    sub_dir = tmp_path / "raw" / "sec" / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_payload = {
        "cik": "0001652044",
        "name": "Alphabet Inc.",
        "tickers": ["GOOGL", "GOOG"],
        "filings": {
            "recent": {
                "accessionNumber": [
                    "0001652044-24-000010",
                    "0001652044-23-000005",
                    "0001652044-15-000001",
                    "0001652044-24-000011",
                ],
                "form": ["8-K", "8-K/A", "8-K", "10-Q"],
                "acceptanceDateTime": [
                    "2024-04-25T20:05:12.000Z",
                    "",  # missing acceptanceDateTime -> filed + 1d 00:00 ET
                    "2015-10-22T20:01:00.000Z",  # pre-2016 -> filtered out
                    "2024-04-26T20:00:00.000Z",  # non-8-K -> ignored
                ],
                "filingDate": ["2024-04-25", "2023-07-25", "2015-10-22", "2024-04-26"],
                "reportDate": ["2024-04-25", "2023-07-25", "2015-10-22", "2024-03-31"],
                "items": [["2.02", "9.01"], ["5.02"], ["8.01"], []],
                "primaryDocDescription": ["FORM 8-K", "FORM 8-K/A", "OLD 8-K", "10-Q"],
                "primaryDocument": ["goog-8k.htm", "goog-8ka.htm", "old.htm", "q.htm"],
            },
            "files": [],
        },
    }
    (sub_dir / "CIK0001652044.json").write_text(json.dumps(sub_payload), encoding="utf-8")

    df, stats = extract_sec_8k_articles(
        raw_dir=tmp_path / "raw",
        clean_dir=tmp_path / "clean",
        ticker_to_cik={"GOOGL": "0001652044", "GOOG": "0001652044"},
        now_utc=pd.Timestamp("2026-12-28T00:00:00Z"),
        write_output=True,
    )
    validate_articles(df)
    assert len(df) == 2
    assert stats["accepted_ts"] == 1
    assert stats["fallback_ts"] == 1
    assert (df["source"] == "sec_edgar_8k").all()
    assert (df["known_time"] == df["published_time"] + pd.Timedelta(seconds=1)).all()
    # Check fallback timestamp: 2023-07-25 + 1d = 2023-07-26 00:00 EDT = 04:00:00Z (never 00:00Z on filed date)
    row_fb = df[df["article_id"] == "sec_8k:0001652044-23-000005"].iloc[0]
    assert row_fb["published_time"] == pd.Timestamp("2023-07-26T04:00:00Z")
    assert list(row_fb["symbols"]) == ["GOOG", "GOOGL"]
    assert "Departure of Directors or Certain Officers" in row_fb["headline"]
    assert "Item 5.02" in row_fb["body"]

    row_acc = df[df["article_id"] == "sec_8k:0001652044-24-000010"].iloc[0]
    assert row_acc["published_time"] == pd.Timestamp("2024-04-25T20:05:12Z")
    assert list(row_acc["symbols"]) == ["GOOG", "GOOGL"]
    assert "Results of Operations and Financial Condition (Earnings)" in row_acc["headline"]
    assert (tmp_path / "clean" / "articles_8k.parquet").is_file()

