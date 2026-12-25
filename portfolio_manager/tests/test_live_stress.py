"""Pre-open live VIX fetch and the live stress score (no DB writes, decision-time only)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from qt.collect.http import HttpError
from qt.db.conn import connect
from qt.execution.live_stress import fetch_live_vix, live_stress_score
from test_features_build import MID, _t, built, cfg_settings  # noqa: F401  (fixtures)

URL = "https://example.test/v8/finance/chart/{symbol}?interval=1m&range=1d"
NOW = datetime(2023, 7, 7, 13, 0, tzinfo=UTC)


class FakeHttp:
    def __init__(self, body=None, exc=None):
        self.body, self.exc, self.urls = body, exc, []

    def get(self, url, **kw):
        self.urls.append(url)
        if self.exc:
            raise self.exc
        return httpx.Response(200, content=self.body if isinstance(self.body, bytes)
                              else json.dumps(self.body))


def _chart(ts, close):
    return {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [{"close": close}]}}]}}


def _epoch(dt):
    return int(dt.timestamp())


def test_fetch_last_non_null_and_encoded_symbol():
    t0 = NOW - timedelta(minutes=5)
    http = FakeHttp(_chart([_epoch(t0 - timedelta(minutes=1)), _epoch(t0), _epoch(NOW)],
                           [17.0, 18.5, None]))
    assert fetch_live_vix(http, URL, "^VIX", NOW, 30) == (18.5, t0)
    assert "%5EVIX" in http.urls[0]


@pytest.mark.parametrize("http", [
    FakeHttp(_chart([_epoch(NOW - timedelta(minutes=90))], [18.0])),  # stale
    FakeHttp(_chart([_epoch(NOW)], [None])),  # no bar
    FakeHttp(_chart([_epoch(NOW)], [0.0])),  # non-positive
    FakeHttp(exc=HttpError("boom", 500)),  # HTTP error
    FakeHttp(body=b"not json"),  # malformed
    FakeHttp(body={"chart": {"result": None}}),  # malformed shape
])
def test_fetch_returns_none(http):
    assert fetch_live_vix(http, URL, "^VIX", NOW, 30) is None


def _stored(settings, built):  # noqa: F811
    with connect(settings, "primary", built["a"]) as c:
        score = c.execute("SELECT value FROM features WHERE feature_name = 'stress_score' "
                          "AND asof = %s AND asset_id IS NULL", (_t(MID),)).fetchone()[0]
        vix = c.execute("SELECT close FROM raw_prices WHERE asset_id = %s AND "
                        "(ts AT TIME ZONE 'America/New_York')::date = %s",
                        (built["ids"]["^VIX"], MID)).fetchone()[0]
    return float(score), float(vix)


@pytest.mark.db
def test_live_score_matches_stored_and_is_monotone(built, cfg_settings):  # noqa: F811
    stored, vix = _stored(cfg_settings, built)
    with connect(cfg_settings, "primary", built["a"]) as c:
        same = live_stress_score(c, cfg_settings, MID, vix)
        hi = live_stress_score(c, cfg_settings, MID, vix * 1.5)
        lo = live_stress_score(c, cfg_settings, MID, vix * 0.7)
    assert math.isclose(same, stored, abs_tol=1e-9)
    assert lo < same < hi


@pytest.mark.db
def test_live_score_ignores_rows_released_after_the_build(built, cfg_settings):  # noqa: F811
    with connect(cfg_settings, "primary", built["a"]) as c:
        before = live_stress_score(c, cfg_settings, MID, 20.0)
        late = _t(MID) + timedelta(hours=1)
        c.execute("INSERT INTO raw_macro (series_id, period, value, vintage, released_at, source) "
                  "VALUES ('BAA10Y', %s, 50.0, %s, %s, 'alfred')",
                  (MID, MID + timedelta(days=5), late))  # fmt: skip
        after = live_stress_score(c, cfg_settings, MID, 20.0)
        c.rollback()  # the fixture DB is module-scoped
    assert math.isclose(before, after, abs_tol=1e-12)
