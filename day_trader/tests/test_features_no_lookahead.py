"""Automated future-perturbation NO-LOOKAHEAD test suite covering EVERY feature module."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import torch

from dt.collect.alpaca_sip_iex import L1_EVENT_CODES, IexL1Event
from dt.common.calendar import ET, IntradaySessionCalendar
from dt.features.book_adapter import from_databento_l3, from_tier_c_l1_vp
from dt.features.geometry_entropy import (
    causal_bures_manifold_features,
    causal_fdispen,
    causal_hayashi_yoshida_series,
    causal_levy_area_rsig,
)
from dt.features.pipeline import FeaturePipeline
from dt.features.sp_complex import (
    compute_abdi_ranaldo_edge_spread,
    compute_countdown_clocks,
    compute_es_spy_basis_zscore,
    compute_fcix_dispersion,
    compute_letf_rebalance_flow,
    compute_vix1d_term_structure,
)
from dt.features.stationarity import (
    apply_tffd_causal,
    causal_modwt_db4,
    causal_modwt_db4_torch,
    diurnal_bipower_normalize,
    select_min_d_expanding,
)


def _make_synthetic_market(n_bars: int = 160, seed: int = 42) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    start_et = datetime(2026, 3, 10, 9, 31, tzinfo=ET)
    timestamps = [(start_et + timedelta(minutes=i)).astimezone(UTC) for i in range(n_bars)]

    rets = rng.normal(0.0, 0.0008, size=n_bars)
    close = 6000.0 * np.exp(np.cumsum(rets))
    open_px = np.concatenate([[6000.0], close[:-1]])
    high = np.maximum(open_px, close) + rng.uniform(0.25, 1.5, size=n_bars)
    low = np.minimum(open_px, close) - rng.uniform(0.25, 1.5, size=n_bars)
    vol = rng.uniform(500.0, 5000.0, size=n_bars)

    es_bars = pd.DataFrame(
        {
            "ts": [t - timedelta(minutes=1) for t in timestamps],
            "released_at": timestamps,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
        }
    )

    spy_close = close / 10.0 + rng.normal(0.0, 0.05, size=n_bars)
    zn_close = 110.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0004, size=n_bars)))
    jpy_close = 0.0065 * np.exp(np.cumsum(rng.normal(0.0, 0.0005, size=n_bars)))
    vix = 16.0 + np.cumsum(rng.normal(0.0, 0.05, size=n_bars))
    vix1d = 14.0 + np.cumsum(rng.normal(0.0, 0.08, size=n_bars))
    vix9d = 15.0 + np.cumsum(rng.normal(0.0, 0.06, size=n_bars))
    sector_rets = rng.normal(0.0, 0.001, size=(n_bars, 11))
    stock_rets = rng.normal(0.0, 0.0015, size=(n_bars, 30))
    stock_panel = rng.normal(0.0, 1.0, size=(n_bars, 30, 10))

    return {
        "timestamps": timestamps,
        "es_bars": es_bars,
        "spy_close": spy_close,
        "zn_close": zn_close,
        "jpy_close": jpy_close,
        "vix": vix,
        "vix1d": vix1d,
        "vix9d": vix9d,
        "sector_rets": sector_rets,
        "stock_rets": stock_rets,
        "stock_panel": stock_panel,
    }


def test_book_adapter_tier_b_and_tier_c_parity_and_no_lookahead() -> None:
    rng = np.random.default_rng(7)
    t0 = datetime(2026, 3, 10, 14, 30, tzinfo=UTC)
    t_cut = t0 + timedelta(seconds=150)

    # Synthetic Tier B MBO + MBP-10 spanning 200 seconds (before and after t_cut)
    mbo_rows = []
    mbp_rows = []
    l1_events: list[IexL1Event] = []
    actions = ["A", "C", "T", "M"]
    sides = ["B", "A"]

    for i in range(200):
        ts = t0 + timedelta(seconds=i)
        mid = 6000.0 + 0.25 * math.sin(i / 10.0)
        act = actions[i % len(actions)]
        sd = sides[i % 2]
        px = mid + (0.25 if sd == "A" else -0.25)
        sz = float(5 + (i % 20))
        mbo_rows.append(
            {
                "symbol": "ES",
                "ts_event": ts,
                "released_at": ts,
                "order_id": i + 1,
                "action": act,
                "side": sd,
                "price": px,
                "size": sz,
            }
        )
        row_mbp: dict[str, object] = {"symbol": "ES", "ts_event": ts, "released_at": ts}
        for lvl in range(10):
            row_mbp[f"ask_px_{lvl:02d}"] = mid + 0.25 * (lvl + 1)
            row_mbp[f"ask_sz_{lvl:02d}"] = 20.0 + float(rng.integers(1, 15))
            row_mbp[f"bid_px_{lvl:02d}"] = mid - 0.25 * (lvl + 1)
            row_mbp[f"bid_sz_{lvl:02d}"] = 20.0 + float(rng.integers(1, 15))
        mbp_rows.append(row_mbp)

        # Tier C SPY L1 event (SPY ~ ES / 10)
        spy_mid = mid / 10.0
        is_trade = (i % 3 == 0)
        label = "Buy_Trade" if (is_trade and sd == "B") else (
            "Sell_Trade" if is_trade else ("Bid_Add" if sd == "B" else "Ask_Add")
        )
        l1_events.append(
            IexL1Event(
                symbol="SPY",
                ts_utc=ts,
                released_at=ts,
                kind="trade" if is_trade else "quote",
                event_label=label,
                event_code=L1_EVENT_CODES[label],
                side=1 if sd == "B" else -1,
                price=spy_mid + (0.01 if sd == "A" else -0.01),
                size=sz * 10.0,
                bid_px=spy_mid - 0.01,
                bid_sz=100.0 + (i % 30),
                ask_px=spy_mid + 0.01,
                ask_sz=90.0 + (i % 25),
                trade_px=spy_mid if is_trade else None,
                trade_sz=sz * 10.0 if is_trade else None,
                aggressor_side=(1 if sd == "B" else -1) if is_trade else 0,
            )
        )

    mbo_df = pd.DataFrame(mbo_rows)
    mbp_df = pd.DataFrame(mbp_rows)

    snap_b = from_databento_l3(mbo_df, mbp_df, as_of_utc=t_cut)
    snap_c = from_tier_c_l1_vp(l1_events, as_of_utc=t_cut, spy_to_es_basis=0.0, basis_ratio=10.0)

    # Exact shape parity between Tier B and Tier C
    assert snap_b.tier == "databento_l3"
    assert snap_c.tier == "free_live_l1_vp"
    assert snap_b.event_types.shape == snap_c.event_types.shape == (128,)
    assert snap_b.event_cont.shape == snap_c.event_cont.shape == (128, 5)
    assert snap_b.slow_stats.shape == snap_c.slow_stats.shape == (12,)
    assert snap_b.lob_seq.shape == snap_c.lob_seq.shape == (128, 40)
    assert snap_b.bid_walls.shape == snap_c.bid_walls.shape == (5, 8)
    assert snap_b.ask_walls.shape == snap_c.ask_walls.shape == (5, 8)

    # Future-perturbation test: wildly mutate everything with released_at > t_cut
    mbo_pert = mbo_df.copy()
    mbo_pert.loc[mbo_pert["released_at"] > t_cut, ["price", "size"]] *= 50.0
    mbp_pert = mbp_df.copy()
    fut_mbp = mbp_pert["released_at"] > t_cut
    for lvl in range(10):
        mbp_pert.loc[fut_mbp, f"ask_px_{lvl:02d}"] *= 2.0
        mbp_pert.loc[fut_mbp, f"bid_sz_{lvl:02d}"] *= 100.0

    l1_pert = [
        ev
        if ev.released_at <= t_cut
        else IexL1Event(
            symbol=ev.symbol,
            ts_utc=ev.ts_utc,
            released_at=ev.released_at,
            kind=ev.kind,
            event_label=ev.event_label,
            event_code=ev.event_code,
            side=ev.side,
            price=ev.price * 2.5,
            size=ev.size * 100.0,
            bid_px=(ev.bid_px * 2.5) if ev.bid_px else None,
            bid_sz=(ev.bid_sz * 100.0) if ev.bid_sz else None,
            ask_px=(ev.ask_px * 2.5) if ev.ask_px else None,
            ask_sz=(ev.ask_sz * 100.0) if ev.ask_sz else None,
            trade_px=(ev.trade_px * 2.5) if ev.trade_px else None,
            trade_sz=(ev.trade_sz * 100.0) if ev.trade_sz else None,
            aggressor_side=ev.aggressor_side,
        )
        for ev in l1_events
    ]

    snap_b_pert = from_databento_l3(mbo_pert, mbp_pert, as_of_utc=t_cut)
    snap_c_pert = from_tier_c_l1_vp(l1_pert, as_of_utc=t_cut, spy_to_es_basis=0.0, basis_ratio=10.0)

    for a, b in [(snap_b, snap_b_pert), (snap_c, snap_c_pert)]:
        assert a.mid_price == pytest.approx(b.mid_price, abs=1e-6)
        assert a.micro_price == pytest.approx(b.micro_price, abs=1e-6)
        np.testing.assert_array_equal(a.event_types, b.event_types)
        np.testing.assert_allclose(a.event_cont, b.event_cont, atol=1e-6)
        np.testing.assert_allclose(a.slow_stats, b.slow_stats, atol=1e-6)
        np.testing.assert_allclose(a.lob_seq, b.lob_seq, atol=1e-6)
        np.testing.assert_allclose(a.bid_walls, b.bid_walls, atol=1e-6)
        np.testing.assert_allclose(a.ask_walls, b.ask_walls, atol=1e-6)


import math  # noqa: E402


def test_stationarity_transforms_no_lookahead() -> None:
    rng = np.random.default_rng(11)
    T = 140
    t_cut = 90
    prices = 6000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=T)))
    log_p = np.log(prices)
    log_p_pert = log_p.copy()
    log_p_pert[t_cut + 1 :] += 0.5  # +50% log jump in the future

    # 1) T-FFD fixed d
    f1 = apply_tffd_causal(log_p, d=0.35)
    f2 = apply_tffd_causal(log_p_pert, d=0.35)
    np.testing.assert_allclose(f1[: t_cut + 1], f2[: t_cut + 1], atol=1e-6)

    # 2) T-FFD expanding min-d selection
    v1, d1 = select_min_d_expanding(log_p, min_samples=32)
    v2, d2 = select_min_d_expanding(log_p_pert, min_samples=32)
    np.testing.assert_allclose(v1[: t_cut + 1], v2[: t_cut + 1], atol=1e-6)
    np.testing.assert_allclose(d1[: t_cut + 1], d2[: t_cut + 1], atol=1e-6)

    # 3) Diurnal Bipower U-Shape (sessions x slots)
    rets_2d = rng.normal(0.0, 0.001, size=(10, 60))
    rets_2d_pert = rets_2d.copy()
    # Mutate session 6 later slots (slot > 30) and sessions 7..9 by +10 sigma
    rets_2d_pert[6, 31:] += 0.05
    rets_2d_pert[7:, :] += 0.05
    n1, s1 = diurnal_bipower_normalize(rets_2d, sessions_window=5)
    n2, s2 = diurnal_bipower_normalize(rets_2d_pert, sessions_window=5)
    np.testing.assert_allclose(n1[:6, :], n2[:6, :], atol=1e-6)
    np.testing.assert_allclose(s1[:7, :], s2[:7, :], atol=1e-6)
    np.testing.assert_allclose(n1[6, :31], n2[6, :31], atol=1e-6)

    # 4) Causal db4 MODWT (NumPy + PyTorch parity & zero lookahead)
    dets1, app1 = causal_modwt_db4(log_p, levels=4)
    dets2, app2 = causal_modwt_db4(log_p_pert, levels=4)
    for k in range(4):
        np.testing.assert_allclose(dets1[k][: t_cut + 1], dets2[k][: t_cut + 1], atol=1e-6)
    np.testing.assert_allclose(app1[: t_cut + 1], app2[: t_cut + 1], atol=1e-6)

    t_in = torch.tensor(log_p, dtype=torch.float64).unsqueeze(0)
    t_dets, t_app = causal_modwt_db4_torch(t_in, levels=4)
    for k in range(4):
        np.testing.assert_allclose(t_dets[k][0].numpy(), dets1[k], atol=1e-6)
    np.testing.assert_allclose(t_app[0].numpy(), app1, atol=1e-6)


def test_geometry_and_entropy_no_lookahead() -> None:
    rng = np.random.default_rng(23)
    T = 120
    t_cut = 80

    rets = rng.normal(0.0, 0.001, size=T)
    rets_pert = rets.copy()
    rets_pert[t_cut + 1 :] += 0.15

    # 1) FDispEn
    e1 = causal_fdispen(rets)
    e2 = causal_fdispen(rets_pert)
    np.testing.assert_allclose(e1[: t_cut + 1], e2[: t_cut + 1], atol=1e-6)

    # 2) Depth-2 rSig Lévy Area
    paths = rng.normal(0.0, 0.001, size=(T, 4))
    paths_pert = paths.copy()
    paths_pert[t_cut + 1 :, :] *= 50.0
    r1 = causal_levy_area_rsig(paths)
    r2 = causal_levy_area_rsig(paths_pert)
    assert r1.shape == (T, 6)
    np.testing.assert_allclose(r1[: t_cut + 1], r2[: t_cut + 1], atol=1e-6)

    # 3) Hayashi-Yoshida asynchronous covariance
    ts_a = np.cumsum(rng.uniform(1.0, 5.0, size=100))
    ts_b = np.cumsum(rng.uniform(1.0, 5.0, size=110))
    val_a = np.cumsum(rng.normal(0.0, 0.1, size=100))
    val_b = np.cumsum(rng.normal(0.0, 0.1, size=110))
    eval_grid = np.linspace(20.0, 200.0, 20)
    cut_sec = float(eval_grid[12])

    val_a_pert = val_a.copy()
    val_b_pert = val_b.copy()
    val_a_pert[ts_a > cut_sec] += 100.0
    val_b_pert[ts_b > cut_sec] -= 100.0

    cov1, corr1 = causal_hayashi_yoshida_series(
        eval_grid, ts_a, val_a, ts_b, val_b, window_sec=60.0
    )
    cov2, corr2 = causal_hayashi_yoshida_series(
        eval_grid, ts_a, val_a_pert, ts_b, val_b_pert, window_sec=60.0
    )
    np.testing.assert_allclose(cov1[:13], cov2[:13], atol=1e-6)
    np.testing.assert_allclose(corr1[:13], corr2[:13], atol=1e-6)

    # 4) 11-sector Bures-Wasserstein velocity + Absorption Ratio
    sec = rng.normal(0.0, 0.001, size=(T, 11))
    sec_pert = sec.copy()
    sec_pert[t_cut + 1 :, :] += 0.25
    b1 = causal_bures_manifold_features(sec)
    b2 = causal_bures_manifold_features(sec_pert)
    for k in ("bures_velocity", "absorption_ratio", "top_eig_share"):
        np.testing.assert_allclose(b1[k][: t_cut + 1], b2[k][: t_cut + 1], atol=1e-6)


def test_sp_complex_no_lookahead_and_vix1d_freeze_and_early_close() -> None:
    mkt = _make_synthetic_market(n_bars=120, seed=31)
    t_cut = 80
    es_bars: pd.DataFrame = mkt["es_bars"]  # type: ignore[assignment]
    timestamps: list[datetime] = mkt["timestamps"]  # type: ignore[assignment]
    es_c = es_bars["close"].to_numpy()
    es_o = es_bars["open"].to_numpy()
    es_h = es_bars["high"].to_numpy()
    es_l = es_bars["low"].to_numpy()
    spy_c: np.ndarray = mkt["spy_close"]  # type: ignore[assignment]
    vix: np.ndarray = mkt["vix"]  # type: ignore[assignment]
    vix1d: np.ndarray = mkt["vix1d"]  # type: ignore[assignment]
    vix9d: np.ndarray = mkt["vix9d"]  # type: ignore[assignment]
    stock_rets: np.ndarray = mkt["stock_rets"]  # type: ignore[assignment]

    es_c_p = es_c.copy()
    es_h_p = es_h.copy()
    es_l_p = es_l.copy()
    spy_c_p = spy_c.copy()
    vix_p = vix.copy()
    vix1d_p = vix1d.copy()
    vix9d_p = vix9d.copy()
    stock_rets_p = stock_rets.copy()

    es_c_p[t_cut + 1 :] *= 1.5
    es_h_p[t_cut + 1 :] *= 1.6
    es_l_p[t_cut + 1 :] *= 1.4
    spy_c_p[t_cut + 1 :] *= 1.5
    vix_p[t_cut + 1 :] *= 2.0
    vix1d_p[t_cut + 1 :] *= 2.5
    vix9d_p[t_cut + 1 :] *= 2.0
    stock_rets_p[t_cut + 1 :] += 0.1

    # 1) ES-SPY basis
    ba1 = compute_es_spy_basis_zscore(es_c, spy_c)
    ba2 = compute_es_spy_basis_zscore(es_c_p, spy_c_p)
    for k in ba1:
        np.testing.assert_allclose(ba1[k][: t_cut + 1], ba2[k][: t_cut + 1], atol=1e-6)

    # 2) VIX1D term structure + freeze flag (stale identical bars AND >=15:00 ET)
    v1 = compute_vix1d_term_structure(vix1d, vix, vix9d, timestamps)
    v2 = compute_vix1d_term_structure(vix1d_p, vix_p, vix9d_p, timestamps)
    for k in v1:
        np.testing.assert_allclose(v1[k][: t_cut + 1], v2[k][: t_cut + 1], atol=1e-6)

    # Explicit freeze flag test: 3 identical bars at 10:00 ET + timestamp at 15:00 ET
    ts_freeze = [
        datetime(2026, 3, 10, 10, 0, tzinfo=ET).astimezone(UTC),
        datetime(2026, 3, 10, 10, 1, tzinfo=ET).astimezone(UTC),
        datetime(2026, 3, 10, 10, 2, tzinfo=ET).astimezone(UTC),
        datetime(2026, 3, 10, 14, 59, tzinfo=ET).astimezone(UTC),
        datetime(2026, 3, 10, 15, 0, tzinfo=ET).astimezone(UTC),
    ]
    v_test = compute_vix1d_term_structure(
        np.array([14.0, 14.0, 14.0, 14.5, 14.8]),
        np.array([16.0, 16.0, 16.0, 16.0, 16.0]),
        np.array([15.0, 15.0, 15.0, 15.0, 15.0]),
        ts_freeze,
    )
    assert list(v_test["vix1d_frozen_flag"]) == [0.0, 0.0, 1.0, 0.0, 1.0]

    # 3) FCIX dispersion
    fc1 = compute_fcix_dispersion(stock_rets)
    fc2 = compute_fcix_dispersion(stock_rets_p)
    for k in fc1:
        np.testing.assert_allclose(fc1[k][: t_cut + 1], fc2[k][: t_cut + 1], atol=1e-6)

    # 4) Abdi-Ranaldo EDGE spread
    ed1 = compute_abdi_ranaldo_edge_spread(es_o, es_h, es_l, es_c)
    ed2 = compute_abdi_ranaldo_edge_spread(es_o, es_h_p, es_l_p, es_c_p)
    np.testing.assert_allclose(ed1[: t_cut + 1], ed2[: t_cut + 1], atol=1e-6)

    # 5) LETF flow + countdown clocks (including early-close 2025-11-28 -> 12:55 ET flat)
    clocks = compute_countdown_clocks(timestamps)
    cum_r = np.log(es_c / es_o[0])
    cum_r_p = np.log(es_c_p / es_o[0])
    lf1 = compute_letf_rebalance_flow(cum_r, clocks["minutes_to_1550_moc"])
    lf2 = compute_letf_rebalance_flow(cum_r_p, clocks["minutes_to_1550_moc"])
    np.testing.assert_allclose(lf1[: t_cut + 1], lf2[: t_cut + 1], atol=1e-6)

    # Verify early-close calendar handling (Black Friday 2025-11-28 closes 13:00 ET, flat 12:55 ET)
    cal = IntradaySessionCalendar()
    assert cal.is_early_close(date(2025, 11, 28))
    ec_ts = [datetime(2025, 11, 28, 12, 45, tzinfo=ET).astimezone(UTC)]
    ec_clocks = compute_countdown_clocks(ec_ts, calendar=cal)
    assert ec_clocks["minutes_to_1555_flat"][0] == pytest.approx(10.0)
    assert ec_clocks["minutes_to_1550_moc"][0] == pytest.approx(5.0)


def test_feature_pipeline_shapes_and_no_lookahead() -> None:
    mkt = _make_synthetic_market(n_bars=150, seed=99)
    t_cut = 110
    pipe = FeaturePipeline()

    es_bars: pd.DataFrame = mkt["es_bars"]  # type: ignore[assignment]
    spy_c: np.ndarray = mkt["spy_close"]  # type: ignore[assignment]
    zn_c: np.ndarray = mkt["zn_close"]  # type: ignore[assignment]
    jpy_c: np.ndarray = mkt["jpy_close"]  # type: ignore[assignment]
    vix: np.ndarray = mkt["vix"]  # type: ignore[assignment]
    vix1d: np.ndarray = mkt["vix1d"]  # type: ignore[assignment]
    vix9d: np.ndarray = mkt["vix9d"]  # type: ignore[assignment]
    sec_r: np.ndarray = mkt["sector_rets"]  # type: ignore[assignment]
    stk_r: np.ndarray = mkt["stock_rets"]  # type: ignore[assignment]
    stk_p: np.ndarray = mkt["stock_panel"]  # type: ignore[assignment]

    # Full-matrix causality check
    mat1, _ = pipe.compute_feature_matrix(
        es_bars,
        spy_close=spy_c,
        zn_close=zn_c,
        jpy_close=jpy_c,
        vix=vix,
        vix1d=vix1d,
        vix9d=vix9d,
        sector_returns=sec_r,
        stock_returns=stk_r,
    )
    es_pert = es_bars.copy()
    es_pert.loc[t_cut + 1 :, ["open", "high", "low", "close"]] *= 1.5
    es_pert.loc[t_cut + 1 :, "volume"] *= 20.0
    spy_p = spy_c.copy()
    spy_p[t_cut + 1 :] *= 1.5
    zn_p = zn_c.copy()
    zn_p[t_cut + 1 :] *= 1.3
    jpy_p = jpy_c.copy()
    jpy_p[t_cut + 1 :] *= 1.4
    vix_p = vix.copy()
    vix_p[t_cut + 1 :] *= 3.0
    v1d_p = vix1d.copy()
    v1d_p[t_cut + 1 :] *= 3.0
    v9d_p = vix9d.copy()
    v9d_p[t_cut + 1 :] *= 3.0
    sec_p = sec_r.copy()
    sec_p[t_cut + 1 :] += 0.2
    stk_r_p = stk_r.copy()
    stk_r_p[t_cut + 1 :] += 0.2
    stk_p_p = stk_p.copy()
    stk_p_p[t_cut + 1 :] += 10.0

    mat2, _ = pipe.compute_feature_matrix(
        es_pert,
        spy_close=spy_p,
        zn_close=zn_p,
        jpy_close=jpy_p,
        vix=vix_p,
        vix1d=v1d_p,
        vix9d=v9d_p,
        sector_returns=sec_p,
        stock_returns=stk_r_p,
    )
    assert mat1.shape == (150, 48)
    np.testing.assert_allclose(mat1[: t_cut + 1], mat2[: t_cut + 1], atol=1e-6)

    # End-to-end FeatureBundle assembly + exact downstream tensor shapes
    b1 = pipe.assemble_at(
        es_bars,
        t_cut,
        spy_close=spy_c,
        zn_close=zn_c,
        jpy_close=jpy_c,
        vix=vix,
        vix1d=vix1d,
        vix9d=vix9d,
        sector_returns=sec_r,
        stock_returns=stk_r,
        stock_panel_raw=stk_p,
    )
    b2 = pipe.assemble_at(
        es_pert,
        t_cut,
        spy_close=spy_p,
        zn_close=zn_p,
        jpy_close=jpy_p,
        vix=vix_p,
        vix1d=v1d_p,
        vix9d=v9d_p,
        sector_returns=sec_p,
        stock_returns=stk_r_p,
        stock_panel_raw=stk_p_p,
    )

    assert b1.fredformer_input.shape == (128, 36)
    assert b1.sundial_input.shape == (128, 16)
    assert b1.cgcma_bars.shape == (32, 24)
    assert b1.macro_regime_state.shape == (24,)
    assert b1.deltalag_panel.shape == (30, 24, 10)
    assert b1.graphormer_candles.shape == (61, 48)

    np.testing.assert_allclose(b1.fredformer_input, b2.fredformer_input, atol=1e-6)
    np.testing.assert_allclose(b1.sundial_input, b2.sundial_input, atol=1e-6)
    np.testing.assert_allclose(b1.cgcma_bars, b2.cgcma_bars, atol=1e-6)
    np.testing.assert_allclose(b1.macro_regime_state, b2.macro_regime_state, atol=1e-6)
    np.testing.assert_allclose(b1.deltalag_panel, b2.deltalag_panel, atol=1e-6)
    np.testing.assert_allclose(b1.graphormer_candles, b2.graphormer_candles, atol=1e-6)
