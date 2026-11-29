"""Live scoring (D-063): the live c is fit on pre-holdout labels only, PIT; s from features."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from qt.rules.baseline import fit_live_c, live_scores

HS = date(2025, 12, 1)
ASOF = datetime(2026, 3, 2, 23, 30, tzinfo=UTC)


def _panel(n=200, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = rng.uniform(0, 1, n)
    label = np.where(rng.uniform(size=n) < s, 1, -1)  # high s -> mostly +1
    dec = pd.date_range("2024-01-01", periods=n, freq="D").values.astype("datetime64[D]")
    return pd.DataFrame({"decision": dec, "known": dec + np.timedelta64(5, "D"),
                         "asset_id": np.arange(n), "asset_class": "equity", "s": s,
                         "label": label})  # fmt: skip


def _grid(fit):
    return fit.predict(np.linspace(0, 1, 11))


def test_holdout_rows_never_reach_the_fit():
    pre = _panel()
    assert pre["decision"].max() < np.datetime64(HS)
    planted = _panel(60, seed=1)
    planted["decision"] = np.datetime64("2026-01-05") + np.arange(60).astype("timedelta64[D]")
    planted["known"] = planted["decision"] + np.timedelta64(5, "D")
    planted["label"] = np.where(planted["s"] < 0.5, 1, -1)  # the opposite pattern
    planted["asset_id"] += 1000
    both = pd.concat([pre, planted], ignore_index=True)
    a = fit_live_c(both, HS, ASOF, 50)["equity"]
    b = fit_live_c(pre, HS, ASOF, 50)["equity"]
    np.testing.assert_array_equal(_grid(a), _grid(b))
    assert _grid(b)[-1] > _grid(b)[0]  # sanity: the real pattern is increasing


def test_pit_label_zero_and_min_rows():
    base = _panel()
    ref = _grid(fit_live_c(base, HS, ASOF, 50)["equity"])
    late = base.iloc[:5].copy()  # known after asof, extreme opposite labels
    late["known"] = np.datetime64("2026-06-01")
    late["label"] = np.where(late["s"] < 0.5, 1, -1)
    late["asset_id"] += 5000
    zero = base.iloc[:5].copy()
    zero["label"] = 0
    zero["asset_id"] += 6000
    got = fit_live_c(pd.concat([base, late, zero], ignore_index=True), HS, ASOF, 50)
    np.testing.assert_array_equal(_grid(got["equity"]), ref)
    assert fit_live_c(base, HS, ASOF, 10_000) == {}
    # decisive count, not raw rows: all-zero labels leave nothing to fit
    assert fit_live_c(base.assign(label=0), HS, ASOF, 1) == {}


# ---------------------------------------------------------------- live_scores (db)
def _asset(conn, ticker, cls) -> int:
    return conn.execute(
        "INSERT INTO assets (ticker, asset_class) VALUES (%s, %s) RETURNING asset_id",
        (ticker, cls),
    ).fetchone()[0]


def _feat(conn, asof, aid, name, v):
    conn.execute(
        "INSERT INTO features (asof, asset_id, feature_name, feature_version, value) "
        "VALUES (%s, %s, %s, 1, %s)",
        (asof, aid, name, v),
    )


@pytest.mark.db
def test_live_scores(db_conn):
    eq = _asset(db_conn, "AAA", "equity")
    c1, c2, c3 = (_asset(db_conn, t, "crypto") for t in ("X1", "X2", "X3"))
    etf = _asset(db_conn, "ETF", "etf")
    other = datetime(2026, 3, 1, 23, 30, tzinfo=UTC)
    _feat(db_conn, ASOF, eq, "comp_momentum", 0.7)
    _feat(db_conn, other, eq, "comp_momentum", 0.1)  # other asof: ignored
    for a, r in ((c1, 0.1), (c2, 0.5), (c3, 0.9)):
        _feat(db_conn, ASOF, a, "ret_63d", r)
    _feat(db_conn, ASOF, etf, "comp_momentum", 0.3)

    class Fit:  # constant c for equity only; etf and crypto have no fit
        def predict(self, x):
            return np.full(len(x), 0.8)

    out = live_scores(db_conn, ASOF, {"equity": Fit()})
    assert out.loc[eq, "s"] == pytest.approx(0.7)
    assert out.loc[eq, "c"] == pytest.approx(0.8)
    assert [out.loc[a, "s"] for a in (c1, c2, c3)] == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert out.loc[[c1, c2, c3, etf], "c"].isna().all()
    assert out.loc[etf, "s"] == pytest.approx(0.3)
    assert set(out.index) == {eq, c1, c2, c3, etf}

    empty = live_scores(db_conn, datetime(2026, 3, 9, tzinfo=UTC), {})
    assert empty.empty and list(empty.columns) == ["s", "c"]
