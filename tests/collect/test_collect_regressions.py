"""Non-DB regression tests for collect/base.py and collect/bars.py."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from qt.collect import bars as bars_mod
from qt.collect.bars import BarsEquityCollector
from qt.collect.base import RunCtx, exceeds_failure_budget
from qt.common.calendar import TradingCalendar


def test_exceeds_failure_budget_scales_small_universe_floor() -> None:
    assert exceeds_failure_budget(0, 0) is False
    assert exceeds_failure_budget(0, 10) is False
    assert exceeds_failure_budget(1, 0) is True
    assert exceeds_failure_budget(1, 1) is True
    assert exceeds_failure_budget(2, 2) is True
    # Small universes (2-6 items): floor scales with n_total // 4 instead of flat min_abs=5
    assert exceeds_failure_budget(1, 2) is True
    assert exceeds_failure_budget(1, 3) is True
    assert exceeds_failure_budget(2, 3) is True
    assert exceeds_failure_budget(1, 4) is False
    assert exceeds_failure_budget(2, 4) is True
    assert exceeds_failure_budget(1, 6) is False
    assert exceeds_failure_budget(2, 6) is True
    assert exceeds_failure_budget(5, 6) is True
    # Larger universes preserve min_abs=5 and max_frac=0.05
    assert exceeds_failure_budget(5, 20) is False
    assert exceeds_failure_budget(6, 20) is True
    assert exceeds_failure_budget(5, 100) is False
    assert exceeds_failure_budget(6, 100) is True
    assert exceeds_failure_budget(10, 200) is False
    assert exceeds_failure_budget(11, 200) is True


class _FakeResult:
    def __init__(self, rows: list[tuple]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple]:
        return list(self._rows)


class _FakeBarsConn:
    def __init__(self, assets: list[tuple[int, str, object]]) -> None:
        self._assets = assets
        self.commits = 0
        self.rollbacks = 0

    def execute(self, sql: str, params=()):
        if "FROM assets" in sql:
            return _FakeResult(self._assets)
        raise AssertionError(f"Unexpected SQL: {sql!r}")

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


def _make_ctx(settings, conn, now: datetime) -> RunCtx:
    alpaca = settings.config.collect.alpaca.model_copy(
        update={"adjustments": {"raw": "alpaca_raw", "split": "alpaca_split"}}
    )
    collect_cfg = settings.config.collect.model_copy(update={"alpaca": alpaca})
    s = replace(settings, config=settings.config.model_copy(update={"collect": collect_cfg}))
    return RunCtx(
        settings=s,
        conn=conn,
        http=None,  # type: ignore[arg-type]
        cal=TradingCalendar(s.config.calendar),
        cursor={},
        run_id="r-test",
        started_at=now,
    )


def test_bars_equity_collector_keys_failed_by_adjustment_and_ticker_far_path(
    settings, monkeypatch
) -> None:
    now = datetime(2026, 6, 15, 21, 0, tzinfo=UTC)
    # 4 assets x 2 adjustments = 8 requests; 2 failures (AAA on both) <= allowed(2)
    assets = [(1, "AAA", None), (2, "BBB", None), (3, "CCC", None), (4, "DDD", None)]
    conn = _FakeBarsConn(assets)
    monkeypatch.setattr(bars_mod, "last_bars", lambda c, src, cls: {})

    class FakeApi:
        def stock_bars(self, ticker, start, end, adjustment):
            if ticker == "AAA":
                raise RuntimeError(f"boom-{adjustment}")
            return []

    collector = BarsEquityCollector(clock=lambda: now, alpaca=lambda ctx: FakeApi())
    res = collector.collect(_make_ctx(settings, conn, now), since=None, until=now)
    assert set(res.cursor["failed"].keys()) == {"raw:AAA", "split:AAA"}
    assert "boom-raw" in res.cursor["failed"]["raw:AAA"]
    assert "boom-split" in res.cursor["failed"]["split:AAA"]


def test_bars_equity_collector_keys_failed_across_adjustments_trips_budget(
    settings, monkeypatch
) -> None:
    now = datetime(2026, 6, 15, 21, 0, tzinfo=UTC)
    # 1 asset x 2 adjustments = 2 total_requested; failing both adjustments must count as 2/2
    conn = _FakeBarsConn([(1, "AAA", None)])
    monkeypatch.setattr(bars_mod, "last_bars", lambda c, src, cls: {})

    class FakeApi:
        def stock_bars(self, ticker, start, end, adjustment):
            raise RuntimeError(f"fail-{adjustment}")

    collector = BarsEquityCollector(clock=lambda: now, alpaca=lambda ctx: FakeApi())
    with pytest.raises(RuntimeError, match="2/2 bar requests failed"):
        collector.collect(_make_ctx(settings, conn, now), since=None, until=now)


def test_bars_equity_collector_keys_failed_by_adjustment_in_batch_fallback(
    settings, monkeypatch
) -> None:
    now = datetime(2026, 6, 15, 21, 0, tzinfo=UTC)
    yesterday = now - timedelta(days=2)
    assets = [(1, "AAA", None), (2, "BBB", None), (3, "CCC", None), (4, "DDD", None)]
    conn = _FakeBarsConn(assets)
    # Existing recent bars -> puts all 4 assets into the `near` batch path
    monkeypatch.setattr(
        bars_mod,
        "last_bars",
        lambda c, src, cls: {aid: yesterday for aid, _, _ in assets},
    )

    class FakeApi:
        def stock_bars_multi(self, tickers, start, end, adjustment):
            raise RuntimeError("batch-down")

        def stock_bars(self, ticker, start, end, adjustment):
            if ticker == "AAA":
                raise RuntimeError(f"single-{adjustment}")
            return []

    collector = BarsEquityCollector(clock=lambda: now, alpaca=lambda ctx: FakeApi())
    res = collector.collect(_make_ctx(settings, conn, now), since=None, until=now)
    assert set(res.cursor["failed"].keys()) == {"raw:AAA", "split:AAA"}
    assert "single-raw" in res.cursor["failed"]["raw:AAA"]
    assert "single-split" in res.cursor["failed"]["split:AAA"]
