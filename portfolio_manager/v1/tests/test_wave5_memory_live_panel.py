"""Wave 5 tests: live compact VotePanel, DB memory pushdowns, and cache/rerun fixes."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from qt.common.config import load as load_settings
from qt.db.pit import frame_asof
from qt.execution import cycle
from qt.features import build as feat_build
from qt.features import inputs as finputs
from qt.features.polymarket import compute_polymarket_features
from qt.models import slots
from qt.models.market_transformer import job as mt_job
from qt.models.meta import job as meta_job
from qt.models.votes import clear_vote_runners, register_vote_runner
from qt.models.votes import job as vote_job
from qt.models.votes.data import (
    VotePanel,
    build_live_vote_panel_from_db,
    export_vote_panel,
    panel_is_fresh_for,
)
from qt.rules.inputs import InputBuilder


# ---------------------------------------------------------------- helpers
class _CaptureConn:
    """Minimal psycopg-like stub that records SQL text + params and returns canned rows."""

    def __init__(self, responses: list[list[tuple]] | None = None, description=None) -> None:
        self.calls: list[tuple[str, tuple | list | None]] = []
        self._responses = list(responses or [])
        self._description = description

    def execute(self, query, params=None):
        q_str = query.as_string(None) if hasattr(query, "as_string") else str(query)
        self.calls.append((q_str, params))
        rows = self._responses.pop(0) if self._responses else []
        desc = self._description

        class _Cur:
            def __init__(self, r, d):
                self._r = r
                self.description = d
                self._pos = 0

            def fetchall(self):
                return list(self._r)

            def fetchone(self):
                return self._r[0] if self._r else None

            def fetchmany(self, n: int):
                chunk = self._r[self._pos : self._pos + n]
                self._pos += len(chunk)
                return chunk

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return _Cur(rows, desc)

    def cursor(self):
        parent = self

        class _CtxCur:
            def __init__(self):
                self._inner = None

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, query, params=None):
                self._inner = parent.execute(query, params)
                return self._inner

            def fetchmany(self, n: int):
                return self._inner.fetchmany(n) if self._inner is not None else []

            def fetchall(self):
                return self._inner.fetchall() if self._inner is not None else []

        return _CtxCur()


def _make_panel(
    dates: list[datetime],
    asset_ids: list[int] | None = None,
    asset_classes: list[str] | None = None,
) -> VotePanel:
    aids = asset_ids or [1, 2]
    acls = asset_classes or ["equity", "crypto"]
    n_t = len(dates)
    n_a = len(aids)
    d_arr = (
        pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
        .as_unit("ns")
        .tz_localize(None)
        .to_numpy()
    )
    raw_a = np.ones((n_t, n_a, 2), dtype=np.float32)
    adj_a = np.ones((n_t, n_a, 2), dtype=np.float32)
    # Simulate weekend NaN on equity asset (index 0)
    for i, d in enumerate(dates):
        if d.weekday() >= 5:
            raw_a[i, 0, :] = np.nan
            adj_a[i, 0, :] = np.nan
    return VotePanel(
        dates=d_arr,
        asset_ids=np.asarray(aids, dtype=np.int64),
        asset_features=["f0", "f1"],
        market_features=["m0"],
        feature_families={"f0": "price", "f1": "price", "m0": "macro"},
        raw_asset=raw_a,
        adj_asset=adj_a,
        raw_market=np.ones((n_t, 1), dtype=np.float32),
        adj_market=np.ones((n_t, 1), dtype=np.float32),
        news_meta=np.zeros((n_t, n_a, 3), dtype=np.float32),
        asset_classes=acls,
    )


# ---------------------------------------------------------------- 1. frame_asof & load_bars
def test_frame_asof_where_gte_generates_sql_pushdown() -> None:
    cols = [SimpleNamespace(name=c) for c in ("asset_id", "ts", "released_at")]
    conn = _CaptureConn(responses=[[]], description=cols)
    asof = datetime(2026, 5, 1, 22, 0, tzinfo=UTC)
    since = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)

    df = frame_asof(
        conn,  # type: ignore[arg-type]
        "raw_prices",
        asof,
        where={"timeframe": "1d"},
        where_in={"asset_id": [1, 2]},
        where_gte={"ts": since},
        columns=["asset_id", "ts", "released_at"],
    )
    assert df.empty
    assert len(conn.calls) == 1
    q, params = conn.calls[0]
    assert '"ts" >= %s' in q
    assert '"released_at" <= %s' in q or "released_at <= %s" in q
    assert since in params
    assert asof in params


def test_load_bars_pushes_since_to_sql_and_reuses_assets(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def _fake_frame_asof(conn, table, asof, *, where=None, where_in=None, where_gte=None, **_kw):
        captured["table"] = table
        captured["where_gte"] = where_gte
        return pd.DataFrame(
            {
                "asset_id": [1],
                "ts": [datetime(2026, 4, 30, 20, 0, tzinfo=UTC)],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
                "volume": [1000.0],
                "source": ["alpaca"],
                "released_at": [datetime(2026, 4, 30, 20, 5, tzinfo=UTC)],
            }
        )

    load_assets_calls = []
    monkeypatch.setattr(finputs, "frame_asof", _fake_frame_asof)
    monkeypatch.setattr(finputs, "load_assets", lambda c: load_assets_calls.append(1))

    cfg = load_settings().config.features.bars
    assets = pd.DataFrame({"asset_id": [1], "asset_class": ["equity"]})
    since = datetime(2026, 4, 1, 0, 0, tzinfo=UTC)
    asof = datetime(2026, 5, 1, 22, 0, tzinfo=UTC)

    out = finputs.load_bars(
        MagicMock(),
        asof,
        cfg,
        asset_ids=[1],
        since=since,
        assets=assets,
    )
    assert captured["table"] == "raw_prices"
    assert captured["where_gte"] == {"ts": since}
    assert load_assets_calls == []  # did not re-query assets
    assert len(out) == 1
    assert out["asset_class"].iloc[0] == "equity"


# ---------------------------------------------------------------- 2. VotePanel caching
def test_vote_panel_caches_equity_session_indices() -> None:
    dates = [
        datetime(2026, 5, 1, 22, 0, tzinfo=UTC),  # Fri
        datetime(2026, 5, 2, 22, 0, tzinfo=UTC),  # Sat
        datetime(2026, 5, 3, 22, 0, tzinfo=UTC),  # Sun
        datetime(2026, 5, 4, 22, 0, tzinfo=UTC),  # Mon
    ]
    panel = _make_panel(dates)

    class _CountingArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.slices = 0

        @property
        def shape(self):
            return self._arr.shape

        def __getitem__(self, item):
            self.slices += 1
            return self._arr[item]

    counter = _CountingArray(panel.adj_asset)
    panel.adj_asset = counter  # type: ignore[assignment]

    idx1 = panel.equity_session_indices()
    first_slices = counter.slices
    assert first_slices > 0
    np.testing.assert_array_equal(idx1, np.array([0, 3], dtype=np.int64))

    idx2 = panel.equity_session_indices()
    idx3 = panel.equity_session_indices()
    assert counter.slices == first_slices  # no additional scans
    assert idx2 is idx1 and idx3 is idx1


# ---------------------------------------------------------------- 3. build_live_vote_panel_from_db
def test_build_live_vote_panel_from_db_alignment_and_freshness(tmp_path: Path) -> None:
    settings = load_settings()
    ref_dir = tmp_path / "ref_panel"
    ref_dates = [datetime(2026, 4, 1, 22, 0, tzinfo=UTC)]
    export_vote_panel(
        ref_dir,
        dates=ref_dates,
        asset_ids=[10, 20],
        asset_features=["ret_1d", "rvol_63d"],
        market_features=["vix_level"],
        feature_families={"ret_1d": "price", "rvol_63d": "price", "vix_level": "market"},
        raw_asset=np.zeros((1, 2, 2), dtype=np.float32),
        adj_asset=np.zeros((1, 2, 2), dtype=np.float32),
        raw_market=np.zeros((1, 1), dtype=np.float32),
        adj_market=np.zeros((1, 1), dtype=np.float32),
        news_meta=np.zeros((1, 2, 3), dtype=np.float32),
        asset_classes=["equity", "crypto"],
    )

    offset = int(settings.config.models.llm.infer.news_feature_version_offset)
    d1 = datetime(2026, 5, 1, 22, 0, tzinfo=UTC)
    d2 = datetime(2026, 5, 4, 22, 0, tzinfo=UTC)
    feat_rows = [
        # day 0: raw only -> adj should fall back to raw
        (d1, 10, "ret_1d", 1, 0.02),
        (d1, 20, "rvol_63d", 1, 0.50),
        (d1, None, "vix_level", 1, 18.5),
        # day 1: raw + adj + news_meta
        (d2, 10, "ret_1d", 1, 0.03),
        (d2, 10, "ret_1d", 1 + offset, 0.08),
        (d2, 10, "news_shock", 1 + offset, 0.9),
        (d2, None, "vix_level", 1, 20.0),
        (d2, None, "vix_level", 1 + offset, 21.5),
    ]
    conn = _CaptureConn(responses=[[(d1,), (d2,)], feat_rows])

    live = build_live_vote_panel_from_db(
        conn,  # type: ignore[arg-type]
        settings,
        d2,
        lookback_days=160,
        reference_dir=ref_dir,
    )
    assert list(live.asset_ids) == [10, 20]
    assert live.asset_features == ["ret_1d", "rvol_63d"]
    assert live.market_features == ["vix_level"]
    assert live.asset_classes == ["equity", "crypto"]
    assert live.n_days == 2
    assert panel_is_fresh_for(live, d2)

    # Day 0: fallback adj == raw
    assert live.raw_asset[0, 0, 0] == pytest.approx(0.02)
    assert live.adj_asset[0, 0, 0] == pytest.approx(0.02)
    assert live.raw_market[0, 0] == pytest.approx(18.5)
    assert live.adj_market[0, 0] == pytest.approx(18.5)
    # Day 1: adj differs from raw, news_meta populated
    assert live.raw_asset[1, 0, 0] == pytest.approx(0.03)
    assert live.adj_asset[1, 0, 0] == pytest.approx(0.08)
    assert live.news_meta[1, 0, 0] == pytest.approx(0.9)
    assert live.raw_market[1, 0] == pytest.approx(20.0)
    assert live.adj_market[1, 0] == pytest.approx(21.5)


def test_build_live_vote_panel_raises_when_stale_or_empty(tmp_path: Path) -> None:
    settings = load_settings()
    ref_dir = tmp_path / "ref_panel"
    ref_dir.mkdir(parents=True)
    (ref_dir / "meta.json").write_text(
        json.dumps(
            {
                "dates": ["2026-04-01T22:00:00+00:00"],
                "asset_ids": [1],
                "asset_features": ["ret_1d"],
                "market_features": ["vix_level"],
                "feature_families": {},
                "asset_classes": ["equity"],
            }
        ),
        encoding="utf-8",
    )

    asof = datetime(2026, 5, 10, 22, 0, tzinfo=UTC)
    stale_dt = datetime(2026, 5, 1, 22, 0, tzinfo=UTC)

    # Stale latest feature date -> RuntimeError
    stale_conn = _CaptureConn(responses=[[(stale_dt,)]])
    with pytest.raises(RuntimeError, match="stale"):
        build_live_vote_panel_from_db(
            stale_conn,  # type: ignore[arg-type]
            settings,
            asof,
            reference_dir=ref_dir,
        )

    # Empty features -> RuntimeError
    empty_conn = _CaptureConn(responses=[[]])
    with pytest.raises(RuntimeError, match="no rows"):
        build_live_vote_panel_from_db(
            empty_conn,  # type: ignore[arg-type]
            settings,
            asof,
            reference_dir=ref_dir,
        )


# ---------------------------------------------------------------- 4. votes/job & slots sharing
def test_score_slot_falls_back_to_live_panel_when_disk_stale(tmp_path: Path, monkeypatch) -> None:
    settings = load_settings()
    disk_dir = tmp_path / "disk_panel"
    stale_dt = datetime(2026, 4, 1, 22, 0, tzinfo=UTC)
    asof = datetime(2026, 5, 4, 22, 0, tzinfo=UTC)
    export_vote_panel(
        disk_dir,
        dates=[stale_dt],
        asset_ids=[1, 2],
        asset_features=["f0", "f1"],
        market_features=["m0"],
        feature_families={"f0": "price", "f1": "price", "m0": "macro"},
        raw_asset=np.ones((1, 2, 2), dtype=np.float32),
        adj_asset=np.ones((1, 2, 2), dtype=np.float32),
        raw_market=np.ones((1, 1), dtype=np.float32),
        adj_market=np.ones((1, 1), dtype=np.float32),
        news_meta=np.zeros((1, 2, 3), dtype=np.float32),
        asset_classes=["equity", "crypto"],
    )

    model_root = tmp_path / "models"
    model_dir = model_root / "vote_mlp" / "1"
    model_dir.mkdir(parents=True)
    (model_dir / "artifact_meta.json").write_text(
        json.dumps({"window_days": 1, "input_mode": "full", "n_seeds": 1}),
        encoding="utf-8",
    )

    live_panel = _make_panel([asof])
    built_live = []

    def _fake_build_live(conn, st, ts, *, lookback_days=160, reference_dir=None):
        built_live.append((ts, reference_dir))
        return live_panel

    monkeypatch.setattr(vote_job, "build_live_vote_panel_from_db", _fake_build_live)
    monkeypatch.setattr(vote_job, "_load_ensemble", lambda *a, **k: [])
    monkeypatch.setattr(
        vote_job,
        "predict_streaming_ensemble",
        lambda *a, **k: np.array([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]], dtype=np.float32),
    )
    monkeypatch.setattr(vote_job, "write_live_votes", lambda *a, **k: 2)

    n = vote_job.score_slot(
        MagicMock(),
        settings,
        "mlp",
        "vote_mlp",
        1,
        "run_1",
        asof,
        root=model_root,
        panel_dir=disk_dir,
    )
    assert n == 2
    assert built_live == [(asof, disk_dir)]


def test_run_chain_builds_one_shared_live_panel_for_votes_and_meta(monkeypatch) -> None:
    asof = datetime(2026, 5, 4, 22, 0, tzinfo=UTC)
    shared_panel = _make_panel([asof])
    expected_meta = pd.DataFrame(
        {"s": [0.4], "c": [0.7]},
        index=pd.Index([1], name="asset_id", dtype="int64"),
    )

    active_map = {s: (slots.stub_name(s), slots.STUB_VERSION) for s in slots.SLOT_NAMES}
    active_map["mlp"] = ("vote_mlp", 1)
    active_map["cnn1"] = ("vote_cnn1", 1)
    active_map["meta"] = ("meta_learner", 1)

    monkeypatch.setattr(slots, "ensure_stubs", lambda conn: None)
    monkeypatch.setattr(slots.registry, "active", lambda conn, slot: active_map[slot])
    monkeypatch.setattr(
        slots, "active_versions", lambda conn: {k: f"{v[0]}@{v[1]}" for k, v in active_map.items()}
    )
    monkeypatch.setattr(slots, "svm_stub", lambda conn, ids: 0)
    monkeypatch.setattr(slots, "market_labels", lambda conn, settings, t, hs: {})
    monkeypatch.setattr(slots, "vote_stub_slot", lambda conn, slot, labs, rid, t: [])

    from qt.news import quota

    monkeypatch.setattr(quota, "candidates", lambda conn, t, wh: [])
    monkeypatch.setattr(quota, "select", lambda conn, t, wh, q, m, v: [])

    import qt.models.votes.data as vdata

    build_calls: list[datetime] = []

    def _fake_build_live(conn, st, ts, **_kw):
        build_calls.append(ts)
        return shared_panel

    monkeypatch.setattr(vdata, "build_live_vote_panel_from_db", _fake_build_live)

    seen_panels: list[tuple[str, object]] = []

    def _make_panel_runner(slot_name: str):
        def _run(conn, st, m, v, rid, ts, *, panel=None):
            seen_panels.append((slot_name, panel))
            return 2

        return _run

    clear_vote_runners()
    register_vote_runner("mlp", _make_panel_runner("mlp"))
    register_vote_runner("cnn1", _make_panel_runner("cnn1"))

    def _fake_meta_score(conn, st, m, v, rid, ts, *, panel=None):
        seen_panels.append(("meta", panel))
        return expected_meta

    monkeypatch.setattr(meta_job, "score_day", _fake_meta_score)

    fake_conn = MagicMock()
    fake_settings = MagicMock()
    fake_settings.config.models.news.window_hours = 24
    fake_settings.config.models.news.quota_per_day = 150
    fake_settings.config.validation.holdout.start = date(2025, 12, 1)

    try:
        out = slots.run_chain(fake_conn, fake_settings, "run_shared", asof, expected_meta.iloc[:0])
        pd.testing.assert_frame_equal(out, expected_meta)
        assert build_calls == [asof]  # built exactly ONCE
        assert [name for name, _ in seen_panels] == ["mlp", "cnn1", "meta"]
        assert all(p is shared_panel for _, p in seen_panels)
    finally:
        clear_vote_runners()


# ---------------------------------------------------------------- 5. meta bounded SQL helpers
def test_meta_bounded_universe_and_regime_queries() -> None:
    wk = date(2026, 5, 4)
    conn = _CaptureConn(responses=[[(wk,)], [(10,), (20,)]])
    uni = meta_job._load_latest_universe_weekly(conn, date(2026, 5, 5))  # type: ignore[arg-type]
    assert uni == {wk: {10, 20}}
    assert "ORDER BY week DESC LIMIT 1" in conn.calls[0][0]
    assert "week = %s" in conn.calls[1][0]

    ts = datetime(2026, 5, 4, 22, 0, tzinfo=UTC)
    rconn = _CaptureConn(responses=[[(ts, 0.7, 0.2, 0.1, "goldilocks")]])
    reg = meta_job._load_latest_regime_row(rconn, ts)  # type: ignore[arg-type]
    assert reg is not None
    assert reg.quadrant == "goldilocks"
    assert reg.hmm_calm == pytest.approx(0.7)
    assert "ORDER BY asof DESC, regime_version DESC LIMIT 1" in rconn.calls[0][0]


# ---------------------------------------------------------------- 6. load_hmm_inputs
def test_load_hmm_inputs_loads_only_hmm_tickers_and_baa10y(monkeypatch) -> None:
    settings = load_settings()
    f = settings.config.features
    tk = f.market.tickers
    assets = pd.DataFrame(
        {
            "asset_id": [1, 2, 3, 4],
            "ticker": [tk["spy"], tk["vix"], tk["vix3m"], "AAPL"],
            "asset_class": ["etf", "index", "index", "equity"],
            "name": ["SPY", "VIX", "VIX3M", "Apple"],
            "cik": [None, None, None, "0000320193"],
            "gics_sector": [None, None, None, "Technology"],
            "sector_source": [None, None, None, "test"],
            "sic": [None, None, None, None],
            "security_key": ["k1", "k2", "k3", "k4"],
            "listed_until": [None, None, None, None],
        }
    )
    seen: dict[str, object] = {}

    monkeypatch.setattr(finputs, "load_assets", lambda conn: assets)
    monkeypatch.setattr(finputs, "bar_exclusions", lambda conn, ov: [])

    def _fake_load_bars(conn, until, cfg, *, asset_ids=None, exclude=(), assets=None, **_kw):
        seen["bar_asset_ids"] = list(asset_ids or [])
        return pd.DataFrame(
            columns=["asset_id", "date", "open", "high", "low", "close", "volume",
                     "source", "released_at", "asset_class"]
        )

    def _fake_load_macro(conn, series, until, fixes=None):
        seen["macro_series"] = list(series)
        return pd.DataFrame(columns=["series_id", "period", "value", "vintage", "released_at"])

    monkeypatch.setattr(finputs, "load_bars", _fake_load_bars)
    monkeypatch.setattr(finputs, "mapped_corp_actions", lambda conn, u, b, m: pd.DataFrame())
    monkeypatch.setattr(finputs, "load_macro", _fake_load_macro)

    inp = feat_build.load_hmm_inputs(
        MagicMock(), settings, datetime(2026, 5, 4, 22, 0, tzinfo=UTC)
    )
    assert seen["bar_asset_ids"] == [1, 2, 3]  # excludes AAPL (4)
    assert seen["macro_series"] == ["BAA10Y"]
    assert inp.facts.empty
    assert inp.earnings.empty
    assert inp.membership.empty


# ---------------------------------------------------------------- 7. InputBuilder lean live loads
def test_input_builder_live_membership_and_fundamentals_bounded(monkeypatch) -> None:
    cfg = load_settings().config
    b = InputBuilder.__new__(InputBuilder)
    b.cfg = cfg
    b.rc = cfg.rules
    b.run_et = cfg.features.build.run_et
    b._live = True
    b._start = date(2026, 5, 4)
    b._end = date(2026, 5, 4)
    b._cap = None
    b.assets = pd.DataFrame(
        {"asset_class": ["equity", "equity", "equity", "etf"]},
        index=pd.Index([1, 2, 3, 4], name="asset_id"),
    )

    snap_ts = datetime(2026, 5, 1, 22, 0, tzinfo=UTC)
    conn = _CaptureConn(
        responses=[
            # _load_membership single latest snapshot query (member = 1)
            [(snap_ts, "AAA", "sp500", 1, snap_ts)],
            # _held_asset_ids (held = 2)
            [(2,)],
        ]
    )
    b._load_membership(conn, date(2026, 5, 4))
    assert "max(snapshot_at)" in conn.calls[0][0]

    captured_fund: dict[str, object] = {}

    def _fake_load_fund(c, asof, metrics, asset_ids=None, *, since=None):
        captured_fund["asset_ids"] = sorted(asset_ids or [])
        captured_fund["since"] = since
        return pd.DataFrame(
            columns=["asset_id", "fiscal_period", "metric", "value", "unit", "accession",
                     "released_at"]
        )

    monkeypatch.setattr(finputs, "load_fundamentals", _fake_load_fund)
    b._load_fundamentals(conn, date(2026, 5, 4), date(2026, 5, 4))
    # Equity 3 is neither an SPX member (1) nor held (2), so excluded!
    assert captured_fund["asset_ids"] == [1, 2]
    assert captured_fund["since"] is not None
    assert captured_fund["since"] < datetime(2026, 5, 4, tzinfo=UTC) - timedelta(days=4 * 365)


# ---------------------------------------------------------------- 8. Polymarket bounded SQL
def test_compute_polymarket_features_filters_resolved_markets_in_sql() -> None:
    d1 = datetime(2026, 5, 1, 22, 0, tzinfo=UTC)
    d2 = datetime(2026, 5, 4, 22, 0, tzinfo=UTC)
    conn = _CaptureConn(responses=[[]])

    df = compute_polymarket_features(conn, [d1, d2], ["fed_policy"])
    assert len(df) == 2
    assert len(conn.calls) == 1  # no tick query when no active markets returned
    sql_text, params = conn.calls[0]
    assert "resolved_at IS NULL OR resolved_at > %s" in sql_text
    assert params[1] == d1  # min_asof


# ---------------------------------------------------------------- 9. clear_artifact_cache & rerun
def test_clear_artifact_cache_and_exec_place_finally(monkeypatch) -> None:
    mt_job._ARTIFACT_CACHE[Path("dummy")] = (MagicMock(), MagicMock(), MagicMock())
    assert len(mt_job._ARTIFACT_CACHE) == 1
    mt_job.clear_artifact_cache()
    assert len(mt_job._ARTIFACT_CACHE) == 0

    # Verify exec_place clears cache even if _run_exec raises
    mt_job._ARTIFACT_CACHE[Path("dummy2")] = (MagicMock(), MagicMock(), MagicMock())
    def _boom(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(cycle, "_run_exec", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        cycle.exec_place(load_settings(), MagicMock(), MagicMock())
    assert len(mt_job._ARTIFACT_CACHE) == 0


def test_preopen_rerun_raises_when_meta_scores_empty_even_with_empty_baseline_scores(
    monkeypatch,
) -> None:
    settings = load_settings()
    asof = datetime(2026, 5, 4, 22, 0, tzinfo=UTC)
    empty_scores = pd.DataFrame(
        {"s": pd.Series(dtype=float), "c": pd.Series(dtype=float)},
        index=pd.Index([], name="asset_id", dtype="int64"),
    )

    from qt.models import registry

    monkeypatch.setattr(registry, "active", lambda conn, slot: ("meta_learner", 1))
    monkeypatch.setattr(slots, "load_meta_scores_asof", lambda *a, **k: empty_scores)

    sent: list[tuple] = []
    monkeypatch.setattr(cycle.alerts, "alert", lambda *a, **k: sent.append(a) or True)

    got, stale = cycle._slot_scores(
        MagicMock(), settings, "run_0900", asof, empty_scores, rerun=True
    )
    assert got.empty
    assert stale == ("slot:chain",)
    assert len(sent) == 1
    assert sent[0][0] == "critical"
    assert sent[0][1] == "slot_failed"
