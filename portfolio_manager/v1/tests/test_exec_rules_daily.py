"""rules_daily pieces (Phase 6 step 3a): live flag, proposals, stale feeds, non-session skip."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from tests.fakes_broker import FakeBroker

from qt.common.calendar import TradingCalendar
from qt.execution import cycle
from qt.rules import inputs
from qt.rules.inputs import InputBuilder
from qt.rules.reasons import Reason
from qt.rules.types import CycleResult, ProposedOrder


def _noop_builder(monkeypatch, cfg, live):
    for m in ("_load_features", "_load_bars", "_load_membership", "_load_fundamentals",
              "_derive"):  # fmt: skip
        monkeypatch.setattr(InputBuilder, m, lambda *a, **k: None)
    monkeypatch.setattr(InputBuilder, "_tradable", lambda self, conn: None)

    class _A(dict):
        def set_index(self, _):
            return {}

    monkeypatch.setattr(inputs.finputs, "load_assets", lambda conn: _A())
    return InputBuilder(None, cfg, date(2026, 3, 2), date(2026, 3, 2), live=live)


def test_live_flag_lifts_holdout_clip(monkeypatch, settings):
    cfg = settings.config
    assert cfg.validation.holdout.unlock is False
    assert _noop_builder(monkeypatch, cfg, live=True)._cap is None
    assert _noop_builder(monkeypatch, cfg, live=False)._cap is not None


def _result(c) -> CycleResult:
    o = ProposedOrder(asset_id=1, ticker="AAA", side="buy", current_weight=0.0,
                      target_weight=0.05, notional=5000.0, reason=Reason.ENTRY_CORE,
                      priority=5, c=c)  # fmt: skip
    return CycleResult([o], [], None, None, None, {}, {"tiers": {1: "core"}})


@pytest.mark.db
def test_write_proposals_nan_c_and_supersede(db_conn):
    db_conn.execute("INSERT INTO assets (ticker, asset_class) VALUES ('AAA', 'equity')")
    assert cycle.write_proposals(db_conn, "run-1", _result(0.7)) == 1
    assert cycle.write_proposals(db_conn, "run-2", _result(float("nan"))) == 1
    rows = dict(db_conn.execute("SELECT run_id, status FROM proposed_orders").fetchall())
    assert rows == {"run-1": "superseded", "run-2": "proposed"}
    c, tier = db_conn.execute(
        "SELECT rule_checks->>'c', tier FROM proposed_orders WHERE run_id = 'run-2'"
    ).fetchone()
    assert c is None and tier == "core"


@pytest.mark.db
def test_stale_critical_counts_never_run_feeds(db_conn, settings):
    fc = settings.config.collect.freshness
    crit = {n for n in fc.collectors if fc.rule(n).critical}
    assert crit and crit != set(fc.collectors)  # config has both kinds
    now = datetime(2026, 3, 2, 23, 30, tzinfo=UTC)
    got = cycle.stale_critical(db_conn, settings, now, TradingCalendar(settings.config.calendar))
    assert set(got) == crit and list(got) == sorted(got)


def test_non_session_day_skips_without_db(settings):
    def boom():
        raise AssertionError("DB touched on a non-session day")

    sat = datetime(2026, 3, 7, 23, 30, tzinfo=UTC)
    assert cycle.run_rules_daily(settings, boom, FakeBroker(), now=sat) == "skipped"
