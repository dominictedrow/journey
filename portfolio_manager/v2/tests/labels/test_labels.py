"""Unit, causality, and 24 hand-worked label tests for src/labels/ (Wave 2 Task C6)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from contracts.calendar import get_xnys
from contracts.schemas import read_parquet
from contracts.validators import validate_labels
from src.labels.barrier_labels import build_barrier_labels, evaluate_triple_barrier_path
from src.labels.build import build_all_labels, build_from_fake_data
from src.labels.fill_labels import build_fill_labels
from src.labels.price_labels import (
    build_price_labels,
    compute_causal_daily_vol_at_run_time,
    compute_single_equity_20d_label,
)
from src.paths import DATA_LABELS_DIR


def _make_daily_series_rows(
    asset_id: str,
    event_times: list[pd.Timestamp],
    closes: list[float],
    *,
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    known_lag: pd.Timedelta = pd.Timedelta(seconds=1),
    source: str = "test",
) -> list[dict]:
    rows: list[dict] = []
    for i, (ts, c) in enumerate(zip(event_times, closes)):
        kt = ts + known_lag
        o = opens[i] if opens is not None else c
        h = highs[i] if highs is not None else max(o, c)
        lo = lows[i] if lows is not None else min(o, c)
        for fld, val in (("open_1d", o), ("high_1d", h), ("low_1d", lo), ("close_1d", c), ("volume_1d", 1e6)):
            rows.append(
                {
                    "asset_id": asset_id,
                    "event_time": ts,
                    "known_time": kt,
                    "field": fld,
                    "value": float(val),
                    "source": source,
                }
            )
    return rows


def _prices_from_returns(start_price: float, rets: list[float]) -> list[float]:
    prices = [float(start_price)]
    for r in rets:
        prices.append(prices[-1] * (1.0 + r))
    return prices


def _xnys_closes(start_date: str, n: int) -> list[pd.Timestamp]:
    cal = get_xnys()
    sessions = cal.sessions_in_range(start_date, "2025-06-30")[:n]
    return [pd.Timestamp(cal.session_close(s).tz_convert("UTC")) for s in sessions]


def _lookup(df: pd.DataFrame, asset_id: str, run_time: pd.Timestamp, label_name: str) -> pd.Series:
    hit = df.loc[
        (df["asset_id"] == asset_id) & (df["run_time"] == run_time) & (df["label_name"] == label_name)
    ]
    assert len(hit) == 1, f"Expected 1 row for ({asset_id}, {run_time}, {label_name}), got {len(hit)}"
    return hit.iloc[0]


# ---------------------------------------------------------------------------
# Hand-worked PRICE labels (HW-01 through HW-10)
# ---------------------------------------------------------------------------
def test_hand_worked_price_labels_01_to_10() -> None:
    """Verify 10 exact hand-worked price labels across P1, P3, P5, N2, N3, N4, N5/N6/F1, and X1."""
    # 21 XNYS sessions prior to entry (returns r_1..r_20) starting 2024-12-11 -> index 20 is Mon 2025-01-13
    # (skipping Dec 25, Jan 1, and Jan 9 2025 National Day of Mourning).
    # 5 sessions after 2025-01-13 skips MLK Day (Mon 2025-01-20) -> Tue 2025-01-21 (index 25).
    # 10 sessions after 2025-01-13 -> Tue 2025-01-28 (index 30).
    eq_dates = _xnys_closes("2024-12-11", 31)
    assert eq_dates[20].strftime("%Y-%m-%d") == "2025-01-13"
    assert eq_dates[25].strftime("%Y-%m-%d") == "2025-01-21"  # skips MLK Day 2025-01-20
    assert eq_dates[30].strftime("%Y-%m-%d") == "2025-01-28"

    # SPY: 20 prior daily returns alternating +0.01 / -0.01 => mean = 0, std(ddof=1) = 0.01 * sqrt(20/19)
    spy_prior_rets = [0.01 if i % 2 == 0 else -0.01 for i in range(20)]
    spy_sigma = 0.01 * math.sqrt(20.0 / 19.0)
    # Next 10 daily returns: first 5 drop by -0.01 each; next 5 rise by +0.02 each.
    spy_fut_rets = [-0.01] * 5 + [0.02] * 5
    spy_closes = _prices_from_returns(100.0, spy_prior_rets + spy_fut_rets)
    spy_p20 = spy_closes[20]
    spy_p25 = spy_closes[25]
    spy_p30 = spy_closes[30]
    spy_ret5 = (spy_p25 / spy_p20) - 1.0  # (0.99)^5 - 1 = -0.0490099501
    spy_scaled5 = spy_ret5 / (spy_sigma * math.sqrt(5.0))
    # N3 future 10d Sharpe: ret_10d / (std(spy_fut_rets, ddof=1) * sqrt(10))
    # Mean of 5x(-0.01) + 5x(+0.02) = +0.005; sum sq dev = 10 * (0.015)^2 = 0.00225; var = 0.00225 / 9 = 0.00025
    spy_fut_std = math.sqrt(0.00025)
    spy_ret10 = (spy_p30 / spy_p20) - 1.0
    spy_sharpe10 = spy_ret10 / (spy_fut_std * math.sqrt(10.0))

    # NVDA: 20 prior daily returns alternating +0.02 / -0.02 => std(ddof=1) = 0.02 * sqrt(20/19)
    nvda_prior_rets = [0.02 if i % 2 == 0 else -0.02 for i in range(20)]
    nvda_sigma = 0.02 * math.sqrt(20.0 / 19.0)
    nvda_fut_rets = [0.01] * 5 + [0.0] * 5
    nvda_closes = _prices_from_returns(200.0, nvda_prior_rets + nvda_fut_rets)
    nvda_ret5 = (nvda_closes[25] / nvda_closes[20]) - 1.0
    nvda_scaled5 = nvda_ret5 / (nvda_sigma * math.sqrt(5.0))
    nvda_excess5 = nvda_scaled5 - spy_scaled5

    # XLK: flat prior (sigma floored at min_daily_vol=0.005), +3% over 5td
    xlk_closes = _prices_from_returns(50.0, [0.0] * 20 + [0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    xlk_raw5 = 0.03

    # Crypto calendar dates: 21 prior days + 28 future days = 49 total dates (entry at idx 20: 2025-01-21)
    cr_dates = list(pd.date_range("2025-01-01T00:00:00Z", periods=49, freq="1D", tz="UTC"))
    # BTC/USD: alternating +0.02/-0.02 (sigma = 0.02*sqrt(20/19)), drops -0.05 in 7cd, flat to day 14, +0.20 at day 28
    btc_prior = [0.02 if i % 2 == 0 else -0.02 for i in range(20)]
    btc_sigma = 0.02 * math.sqrt(20.0 / 19.0)
    btc_closes = _prices_from_returns(40000.0, btc_prior)
    p0_btc = btc_closes[20]
    btc_path = [p0_btc] * 28
    btc_path[6] = p0_btc * 0.95  # day +7 (idx 27): -5%
    btc_path[13] = p0_btc * 1.10  # day +14 (idx 34): +10%
    btc_path[27] = p0_btc * 1.20  # day +28 (idx 48): +20%
    btc_closes.extend(btc_path)
    btc_scaled7 = (-0.05) / (btc_sigma * math.sqrt(7.0))
    btc_scaled28 = 0.20 / (btc_sigma * math.sqrt(28.0))

    # ETH/USD: flat prior (vol floored at 0.005), +0.07 at day +7
    eth_closes = [2000.0] * 21 + [2000.0] * 28
    eth_closes[27] = 2000.0 * 1.07
    eth_scaled7 = 0.07 / (0.005 * math.sqrt(7.0))

    # SOL/USD: flat prior (vol floored at 0.005), +0.014 at day +7
    sol_closes = [100.0] * 21 + [100.0] * 28
    sol_closes[27] = 100.0 * 1.014
    sol_scaled7 = 0.014 / (0.005 * math.sqrt(7.0))
    core_mean_scaled7 = (btc_scaled7 + eth_scaled7 + sol_scaled7) / 3.0

    # Alts for N4: AVAX/USD (+22% at 14cd) and LINK/USD (+18% at 14cd, +6% at 7cd)
    avax_closes = [30.0] * 21 + [30.0] * 28
    avax_closes[34] = 30.0 * 1.22
    link_closes = [20.0] * 21 + [20.0] * 28
    link_closes[27] = 20.0 * 1.06
    link_closes[34] = 20.0 * 1.18
    # N4 = mean(0.22, 0.18) - 0.10 = 0.20 - 0.10 = 0.10
    alt_rel_14d = 0.10

    rows = (
        _make_daily_series_rows("SPY", eq_dates, spy_closes)
        + _make_daily_series_rows("NVDA", eq_dates, nvda_closes)
        + _make_daily_series_rows("XLK", eq_dates, xlk_closes)
        + _make_daily_series_rows("BTC/USD", cr_dates, btc_closes)
        + _make_daily_series_rows("ETH/USD", cr_dates, eth_closes)
        + _make_daily_series_rows("SOL/USD", cr_dates, sol_closes)
        + _make_daily_series_rows("AVAX/USD", cr_dates, avax_closes)
        + _make_daily_series_rows("LINK/USD", cr_dates, link_closes)
    )
    series_df = pd.DataFrame(rows)
    labels = build_price_labels(series_df, vol_window=20, min_daily_vol=0.005)
    validate_labels(labels)

    eq_rt = eq_dates[20] + pd.Timedelta(seconds=1)
    cr_rt = cr_dates[20] + pd.Timedelta(seconds=1)

    # HW-01: SPY scaled_5d_return (skips MLK Day!)
    r01 = _lookup(labels, "SPY", eq_rt, "scaled_5d_return")
    assert np.isclose(r01["value"], spy_scaled5, atol=1e-6)
    assert r01["label_end_time"] == eq_dates[25]

    # HW-02: SPY n2_equities_switch (|spy_scaled5| = |-2.135...| > 0.25 -> 1.0 even though negative!)
    r02 = _lookup(labels, "SPY", eq_rt, "n2_equities_switch")
    assert abs(spy_scaled5) > 0.25
    assert r02["value"] == 1.0
    assert r02["label_end_time"] == eq_dates[25]

    # HW-03: NVDA scaled_5d_excess_return (NVDA scaled 5d - SPY scaled 5d)
    r03 = _lookup(labels, "NVDA", eq_rt, "scaled_5d_excess_return")
    assert np.isclose(r03["value"], nvda_excess5, atol=1e-6)
    assert r03["label_end_time"] == eq_dates[25]

    # HW-04: BTC/USD scaled_7d_return (7 calendar days)
    r04 = _lookup(labels, "BTC/USD", cr_rt, "scaled_7d_return")
    assert np.isclose(r04["value"], btc_scaled7, atol=1e-6)
    assert r04["label_end_time"] == cr_dates[27]

    # HW-05: CRYPTO_CORE mean scaled_7d_return (BTC, ETH, SOL average)
    r05 = _lookup(labels, "CRYPTO_CORE", cr_rt, "scaled_7d_return")
    assert np.isclose(r05["value"], core_mean_scaled7, atol=1e-6)
    assert r05["label_end_time"] == cr_dates[27]

    # HW-06: BTC/USD n2_crypto_switch (negative big move -0.92 < 0.25 -> 0.0, upside only!)
    r06 = _lookup(labels, "BTC/USD", cr_rt, "n2_crypto_switch")
    assert btc_scaled7 < 0.25
    assert r06["value"] == 0.0
    assert r06["label_end_time"] == cr_dates[27]

    # HW-07: BTC/USD scaled_20d_return == scaled_28d_return (X1: 20td == 28cd)
    r07a = _lookup(labels, "BTC/USD", cr_rt, "scaled_28d_return")
    r07b = _lookup(labels, "BTC/USD", cr_rt, "scaled_20d_return")
    assert np.isclose(r07a["value"], btc_scaled28, atol=1e-6)
    assert np.isclose(r07b["value"], btc_scaled28, atol=1e-6)
    assert r07a["label_end_time"] == cr_dates[48]
    assert r07b["label_end_time"] == cr_dates[48]

    # HW-08: SPY equity_risk_10d_sharpe (N3)
    r08 = _lookup(labels, "SPY", eq_rt, "equity_risk_10d_sharpe")
    assert np.isclose(r08["value"], spy_sharpe10, atol=1e-6)
    assert r08["label_end_time"] == eq_dates[30]

    # HW-09: BTC/USD crypto_alt_rel_14d (N4: alt basket mean - BTC 14cd)
    r09 = _lookup(labels, "BTC/USD", cr_rt, "crypto_alt_rel_14d")
    assert np.isclose(r09["value"], alt_rel_14d, atol=1e-6)
    assert r09["label_end_time"] == cr_dates[34]

    # HW-10: Raw returns (XLK raw_5d_return for N5/F1 and LINK/USD raw_7d_return for N6/F1)
    r10a = _lookup(labels, "XLK", eq_rt, "raw_5d_return")
    assert np.isclose(r10a["value"], xlk_raw5, atol=1e-6)
    assert r10a["label_end_time"] == eq_dates[25]
    r10b = _lookup(labels, "LINK/USD", cr_rt, "raw_7d_return")
    assert np.isclose(r10b["value"], 0.06, atol=1e-6)
    assert r10b["label_end_time"] == cr_dates[27]

    # Also verify single equity 20td helper uses XNYS sessions
    eq_20_dates = _xnys_closes("2024-12-13", 41)
    eq_20_closes = [100.0] * 21 + [100.0] * 19 + [105.0]
    eq_20_df = pd.DataFrame(_make_daily_series_rows("IBM", eq_20_dates, eq_20_closes))
    val_20, end_20 = compute_single_equity_20d_label(
        eq_20_df, asset_id="IBM", run_time=eq_20_dates[20] + pd.Timedelta(seconds=1)
    )
    assert np.isclose(val_20, 0.05 / (0.005 * math.sqrt(20.0)), atol=1e-6)
    assert end_20 == eq_20_dates[40]


# ---------------------------------------------------------------------------
# Hand-worked TRIPLE-BARRIER labels (HW-11 through HW-18)
# ---------------------------------------------------------------------------
def test_hand_worked_barrier_labels_11_to_18() -> None:
    """Verify 8 hand-worked triple-barrier labels (long/short TP, SL, timeout, ambiguous, gaps, crypto)."""
    # All assets start with 21 flat bars at 100.0 => causal daily_vol = max(0, 0.005) = 0.005.
    # Long  TP = 100 * (1 + 2.8 * 0.005) = 101.40, SL = 100 * (1 - 1.4 * 0.005) = 99.30
    # Short TP = 100 * (1 - 2.8 * 0.005) =  98.60, SL = 100 * (1 + 1.4 * 0.005) = 100.70
    eq_dates = _xnys_closes("2025-01-02", 31)  # idx 20 entry, idx 21..30 = 10 future XNYS sessions
    cr_dates = list(pd.date_range("2025-01-01T00:00:00Z", periods=35, freq="1D", tz="UTC"))  # idx 20..34 = 14cd
    eq_rt = eq_dates[20] + pd.Timedelta(seconds=1)
    cr_rt = cr_dates[20] + pd.Timedelta(seconds=1)

    def _flat_eq(asset: str, fut_o: list[float], fut_h: list[float], fut_l: list[float]) -> list[dict]:
        c = [100.0] * 31
        o = [100.0] * 21 + fut_o
        h = [100.0] * 21 + fut_h
        lo = [100.0] * 21 + fut_l
        return _make_daily_series_rows(asset, eq_dates, c, opens=o, highs=h, lows=lo)

    # HW-11: Long TP hit on future day 3 (idx 23)
    tp_o, tp_h, tp_l = [100.0] * 10, [100.8] * 10, [99.6] * 10
    tp_h[2] = 101.40
    # HW-12: Long SL hit on future day 2 (idx 22)
    sl_o, sl_h, sl_l = [100.0] * 10, [100.5] * 10, [99.5] * 10
    sl_l[1] = 99.25
    # HW-13: Long Timeout (all stay strictly inside [99.40, 101.30])
    to_o, to_h, to_l = [100.0] * 10, [101.30] * 10, [99.40] * 10
    # HW-14: Long Ambiguous intrabar on day 4 (idx 24): BOTH low <= 99.30 and high >= 101.40 -> SL-first (-1.0)
    am_o, am_h, am_l = [100.0] * 10, [100.5] * 10, [99.5] * 10
    am_l[3] = 99.10
    am_h[3] = 101.80
    # HW-15: Long Gap-down through SL at open on day 2 (idx 22) even though intrabar high hits TP -> SL (-1.0)
    gd_o, gd_h, gd_l = [100.0] * 10, [100.5] * 10, [99.5] * 10
    gd_o[1] = 99.00
    gd_l[1] = 98.90
    gd_h[1] = 102.00
    # Also gap-up through TP at open even though intrabar low hits SL -> TP (+1.0)
    gu_o, gu_h, gu_l = [100.0] * 10, [100.5] * 10, [99.5] * 10
    gu_o[1] = 101.50
    gu_h[1] = 101.80
    gu_l[1] = 99.00

    long_df = pd.DataFrame(
        _flat_eq("HW_TP", tp_o, tp_h, tp_l)
        + _flat_eq("HW_SL", sl_o, sl_h, sl_l)
        + _flat_eq("HW_TO", to_o, to_h, to_l)
        + _flat_eq("HW_AMB", am_o, am_h, am_l)
        + _flat_eq("HW_GAPDN", gd_o, gd_h, gd_l)
        + _flat_eq("HW_GAPUP", gu_o, gu_h, gu_l)
        + _make_daily_series_rows(
            "BTC/USD",
            cr_dates,
            [100.0] * 35,
            opens=[100.0] * 35,
            highs=[101.2] * 35,
            lows=[99.5] * 35,
        )
    )
    long_lbl = build_barrier_labels(long_df, side="long", vol_window=20, min_daily_vol=0.005)
    validate_labels(long_lbl)

    r11 = _lookup(long_lbl, "HW_TP", eq_rt, "triple_barrier_10d")
    assert r11["value"] == 1.0 and r11["label_end_time"] == eq_dates[23]

    r12 = _lookup(long_lbl, "HW_SL", eq_rt, "triple_barrier_10d")
    assert r12["value"] == -1.0 and r12["label_end_time"] == eq_dates[22]

    r13 = _lookup(long_lbl, "HW_TO", eq_rt, "triple_barrier_10d")
    assert r13["value"] == 0.0 and r13["label_end_time"] == eq_dates[30]

    r14 = _lookup(long_lbl, "HW_AMB", eq_rt, "triple_barrier_10d")
    assert r14["value"] == -1.0 and r14["label_end_time"] == eq_dates[24]

    r15 = _lookup(long_lbl, "HW_GAPDN", eq_rt, "triple_barrier_10d")
    assert r15["value"] == -1.0 and r15["label_end_time"] == eq_dates[22]

    r15b = _lookup(long_lbl, "HW_GAPUP", eq_rt, "triple_barrier_10d")
    assert r15b["value"] == 1.0 and r15b["label_end_time"] == eq_dates[22]

    # HW-18: Crypto BTC/USD triple_barrier_14d timeout across 14 calendar days
    r18 = _lookup(long_lbl, "BTC/USD", cr_rt, "triple_barrier_14d")
    assert r18["value"] == 0.0 and r18["label_end_time"] == cr_dates[34]

    # Short barrier hand-worked cases (HW-16 and HW-17)
    sh_tp_o, sh_tp_h, sh_tp_l = [100.0] * 10, [100.3] * 10, [99.0] * 10
    sh_tp_l[4] = 98.60  # day 5 hits short TP
    sh_gap_o, sh_gap_h, sh_gap_l = [100.0] * 10, [100.3] * 10, [99.5] * 10
    sh_gap_o[1] = 100.80  # day 2 gaps up through short SL (100.70) even though low hits TP
    sh_gap_h[1] = 101.00
    sh_gap_l[1] = 98.00
    short_df = pd.DataFrame(
        _flat_eq("SH_TP", sh_tp_o, sh_tp_h, sh_tp_l) + _flat_eq("SH_GAPSL", sh_gap_o, sh_gap_h, sh_gap_l)
    )
    short_lbl = build_barrier_labels(short_df, side="short", vol_window=20, min_daily_vol=0.005)
    validate_labels(short_lbl)

    r16 = _lookup(short_lbl, "SH_TP", eq_rt, "triple_barrier_10d_short")
    assert r16["value"] == 1.0 and r16["label_end_time"] == eq_dates[25]

    r17 = _lookup(short_lbl, "SH_GAPSL", eq_rt, "triple_barrier_10d_short")
    assert r17["value"] == -1.0 and r17["label_end_time"] == eq_dates[22]

    # Direct evaluator sanity: short ambiguous intrabar (open=100, high=100.70, low=98.60) -> SL-first (-1.0)
    ev_ns = np.array([int(eq_dates[21].value)], dtype=np.int64)
    val_amb, ts_amb = evaluate_triple_barrier_path(
        entry_price=100.0,
        daily_vol=0.005,
        future_open=np.array([100.0]),
        future_high=np.array([100.70]),
        future_low=np.array([98.60]),
        future_event_ns=ev_ns,
        side="short",
    )
    assert val_amb == -1.0 and ts_amb == eq_dates[21]


# ---------------------------------------------------------------------------
# Hand-worked FILL-SURVIVAL labels (HW-19 through HW-24)
# ---------------------------------------------------------------------------
def test_hand_worked_fill_labels_19_to_24() -> None:
    """Verify 6 exact hand-worked O2 fill-survival labels (buy/sell, trades/quotes, buckets, censoring)."""
    t0 = pd.Timestamp("2025-05-01T14:30:00Z")
    # offsets = [-5.0, -2.0, 0.0, 2.0, 5.0, 10.0, 15.0, 25.0]
    # edges   = [15.0, 60.0, 300.0, 900.0, 3600.0, 14400.0]
    # mid = 100.0 (bid 99.98, ask 100.02)
    # Buy limits: m0=100.05, m3=99.98, m4=99.95, m5=99.90, m7=99.75
    ob_rows = [
        {"asset_id": "SPY", "time": t0, "side": "bid", "level": 0, "price": 99.98, "size": 100.0, "source": "test"},
        {"asset_id": "SPY", "time": t0, "side": "ask", "level": 0, "price": 100.02, "size": 100.0, "source": "test"},
        # Future quote at +1200s (bucket 4: 900 < 1200 <= 3600) with bid=100.12 (fills sell m5=100.10!)
        {
            "asset_id": "SPY",
            "time": t0 + pd.Timedelta(seconds=1200),
            "side": "bid",
            "level": 0,
            "price": 100.12,
            "size": 100.0,
            "source": "test",
        },
        {
            "asset_id": "SPY",
            "time": t0 + pd.Timedelta(seconds=1200),
            "side": "ask",
            "level": 0,
            "price": 100.14,
            "size": 100.0,
            "source": "test",
        },
        # Future quote past horizon (+14401s) satisfies require_full_horizon=True and must NOT fill inside 14400s
        {
            "asset_id": "SPY",
            "time": t0 + pd.Timedelta(seconds=14401),
            "side": "bid",
            "level": 0,
            "price": 101.00,
            "size": 100.0,
            "source": "test",
        },
        {
            "asset_id": "SPY",
            "time": t0 + pd.Timedelta(seconds=14401),
            "side": "ask",
            "level": 0,
            "price": 101.02,
            "size": 100.0,
            "source": "test",
        },
    ]
    tr_rows = [
        # +10s: trade 100.02 -> fills buy m0 (100.05), bucket 0 (10 <= 15)
        {
            "asset_id": "SPY",
            "event_time": t0 + pd.Timedelta(seconds=10),
            "known_time": t0 + pd.Timedelta(seconds=11),
            "field": "trade_price",
            "value": 100.02,
            "source": "test",
        },
        # +60s: trade 99.98 -> exact boundary fills buy m3 (99.98), bucket 1 (60 <= 60)
        {
            "asset_id": "SPY",
            "event_time": t0 + pd.Timedelta(seconds=60),
            "known_time": t0 + pd.Timedelta(seconds=61),
            "field": "trade_price",
            "value": 99.98,
            "source": "test",
        },
        # +301s: trade 99.90 -> fills buy m5 (99.90), bucket 3 (300 < 301 <= 900)
        {
            "asset_id": "SPY",
            "event_time": t0 + pd.Timedelta(seconds=301),
            "known_time": t0 + pd.Timedelta(seconds=302),
            "field": "trade_price",
            "value": 99.90,
            "source": "test",
        },
        # +14400s: trade 99.80 -> never touches buy m7 (99.75)
        {
            "asset_id": "SPY",
            "event_time": t0 + pd.Timedelta(seconds=14400),
            "known_time": t0 + pd.Timedelta(seconds=14401),
            "field": "trade_price",
            "value": 99.80,
            "source": "test",
        },
    ]
    ob_df = pd.DataFrame(ob_rows)
    tr_df = pd.DataFrame(tr_rows)

    buy_lbl = build_fill_labels(ob_df, tr_df, side="buy", require_full_horizon=True)
    validate_labels(buy_lbl)

    # HW-19: Buy m=0 (-5 bps, limit 100.05) filled at +10s (bucket 0)
    assert _lookup(buy_lbl, "SPY", t0, "order_fill_m0_filled")["value"] == 1.0
    r19 = _lookup(buy_lbl, "SPY", t0, "order_fill_m0_bucket")
    assert r19["value"] == 0.0 and r19["label_end_time"] == t0 + pd.Timedelta(seconds=10)

    # HW-20: Buy m=3 (+2 bps, limit 99.98) filled at +60s exact edge (bucket 1)
    assert _lookup(buy_lbl, "SPY", t0, "order_fill_m3_filled")["value"] == 1.0
    r20 = _lookup(buy_lbl, "SPY", t0, "order_fill_m3_bucket")
    assert r20["value"] == 1.0 and r20["label_end_time"] == t0 + pd.Timedelta(seconds=60)

    # HW-21: Buy m=5 (+10 bps, limit 99.90) filled at +301s (bucket 3)
    assert _lookup(buy_lbl, "SPY", t0, "order_fill_m5_filled")["value"] == 1.0
    r21 = _lookup(buy_lbl, "SPY", t0, "order_fill_m5_bucket")
    assert r21["value"] == 3.0 and r21["label_end_time"] == t0 + pd.Timedelta(seconds=301)

    # HW-22: Buy m=7 (+25 bps, limit 99.75) unfilled within 14400s -> right-censored bucket 5
    assert _lookup(buy_lbl, "SPY", t0, "order_fill_m7_filled")["value"] == 0.0
    r22 = _lookup(buy_lbl, "SPY", t0, "order_fill_m7_bucket")
    assert r22["value"] == 5.0 and r22["label_end_time"] == t0 + pd.Timedelta(seconds=14400)

    # Sell side (HW-23 and HW-24)
    sell_lbl = build_fill_labels(ob_df, tr_df, side="sell", require_full_horizon=True)
    validate_labels(sell_lbl)

    # HW-23: Sell m=5 (+10 bps, limit 100.10) filled by future L0 bid=100.12 at +1200s (bucket 4)
    assert _lookup(sell_lbl, "SPY", t0, "order_fill_m5_filled")["value"] == 1.0
    r23 = _lookup(sell_lbl, "SPY", t0, "order_fill_m5_bucket")
    assert r23["value"] == 4.0 and r23["label_end_time"] == t0 + pd.Timedelta(seconds=1200)

    # HW-24: Sell m=7 (+25 bps, limit 100.25) NOT filled by trade at +14401s (strict <= horizon)
    assert _lookup(sell_lbl, "SPY", t0, "order_fill_m7_filled")["value"] == 0.0
    r24 = _lookup(sell_lbl, "SPY", t0, "order_fill_m7_bucket")
    assert r24["value"] == 5.0 and r24["label_end_time"] == t0 + pd.Timedelta(seconds=14400)


# ---------------------------------------------------------------------------
# Strict causality & future-perturbation invariance tests
# ---------------------------------------------------------------------------
def test_causal_vol_and_labels_invariant_to_future_perturbation_and_revisions() -> None:
    """Perturbing future prices OR injecting future revisions must NEVER change causal vol or earlier labels."""
    eq_dates = _xnys_closes("2025-01-02", 45)
    base_rets = [0.015 if i % 2 == 0 else -0.012 for i in range(44)]
    base_closes = _prices_from_returns(100.0, base_rets)
    base_df = pd.DataFrame(_make_daily_series_rows("SPY", eq_dates, base_closes))

    rt_check = eq_dates[25] + pd.Timedelta(seconds=1)
    vol_base = compute_causal_daily_vol_at_run_time(base_df, rt_check, vol_window=20, min_daily_vol=0.005)
    lbl_base = build_price_labels(base_df, vol_window=20, min_daily_vol=0.005)
    bar_base = build_barrier_labels(base_df, side="long", vol_window=20, min_daily_vol=0.005)

    # 1. Perturb ALL bars strictly AFTER label_end_time of idx 25 (idx 36..44) by 10x!
    pert_closes = list(base_closes)
    for i in range(36, len(pert_closes)):
        pert_closes[i] *= 10.0
    pert_df = pd.DataFrame(_make_daily_series_rows("SPY", eq_dates, pert_closes))

    vol_pert = compute_causal_daily_vol_at_run_time(pert_df, rt_check, vol_window=20, min_daily_vol=0.005)
    lbl_pert = build_price_labels(pert_df, vol_window=20, min_daily_vol=0.005)
    bar_pert = build_barrier_labels(pert_df, side="long", vol_window=20, min_daily_vol=0.005)

    assert vol_pert == vol_base
    # Exact scaled_5d_return at idx 25 (ends at idx 30 < 36) is bit-for-bit identical.
    assert (
        _lookup(lbl_pert, "SPY", rt_check, "scaled_5d_return")["value"]
        == _lookup(lbl_base, "SPY", rt_check, "scaled_5d_return")["value"]
    )
    # Exact triple_barrier_10d at idx 25 (ends <= idx 35 < 36) is bit-for-bit identical.
    assert (
        _lookup(bar_pert, "SPY", rt_check, "triple_barrier_10d")["value"]
        == _lookup(bar_base, "SPY", rt_check, "triple_barrier_10d")["value"]
    )

    # 2. Inject a FUTURE revision of an earlier bar (event_time=eq_dates[15], known_time=rt_check + 30 days)
    #    with a wildly distorted price 9999.0. Causal vol and earlier labels MUST NOT budge.
    rev_row = pd.DataFrame(
        [
            {
                "asset_id": "SPY",
                "event_time": eq_dates[15],
                "known_time": rt_check + pd.Timedelta(days=30),
                "field": "close_1d",
                "value": 9999.0,
                "source": "late_revision",
            }
        ]
    )
    rev_df = pd.concat([base_df, rev_row], ignore_index=True)
    vol_rev = compute_causal_daily_vol_at_run_time(rev_df, rt_check, vol_window=20, min_daily_vol=0.005)
    lbl_rev = build_price_labels(rev_df, vol_window=20, min_daily_vol=0.005)
    bar_rev = build_barrier_labels(rev_df, side="long", vol_window=20, min_daily_vol=0.005)
    assert vol_rev == vol_base
    assert (
        _lookup(lbl_rev, "SPY", rt_check, "scaled_5d_return")["value"]
        == _lookup(lbl_base, "SPY", rt_check, "scaled_5d_return")["value"]
    )
    assert (
        _lookup(bar_rev, "SPY", rt_check, "triple_barrier_10d")["value"]
        == _lookup(bar_base, "SPY", rt_check, "triple_barrier_10d")["value"]
    )

    # 3. Verify NO bfill(): with only 15 bars (< vol_window+1 = 21), scaled labels are NOT emitted.
    short_df = pd.DataFrame(_make_daily_series_rows("SPY", eq_dates[:15], base_closes[:15]))
    short_lbl = build_price_labels(short_df, vol_window=20, min_daily_vol=0.005)
    assert "scaled_5d_return" not in set(short_lbl["label_name"])
    assert "raw_5d_return" in set(short_lbl["label_name"])
    assert build_barrier_labels(short_df, side="long", vol_window=20, min_daily_vol=0.005).empty


def test_empty_inputs_and_fake_data_and_built_labels_validate() -> None:
    """Empty inputs return valid empty schemas; fake_data and real data/labels/labels.parquet pass."""
    empty_series = pd.DataFrame(columns=["asset_id", "event_time", "known_time", "field", "value", "source"])
    empty_ob = pd.DataFrame(columns=["asset_id", "time", "side", "level", "price", "size", "source"])
    out_empty = build_all_labels(series_df=empty_series, order_book_df=empty_ob)
    validate_labels(out_empty)
    assert out_empty.empty

    fake_lbl, fake_stats = build_from_fake_data()
    validate_labels(fake_lbl)
    assert fake_stats["total_rows"] > 0
    for expected in (
        "scaled_5d_return",
        "scaled_7d_return",
        "scaled_5d_excess_return",
        "scaled_20d_return",
        "scaled_28d_return",
        "equity_risk_10d_sharpe",
        "crypto_alt_rel_14d",
        "n2_equities_switch",
        "n2_crypto_switch",
        "raw_5d_return",
        "raw_7d_return",
        "triple_barrier_10d",
        "triple_barrier_14d",
    ):
        assert expected in fake_stats["by_label"], f"Missing label '{expected}' on fake_data"

    real_path = DATA_LABELS_DIR / "labels.parquet"
    if real_path.is_file():
        real_df = read_parquet(real_path, "labels")
        validate_labels(real_df)
        assert not real_df.empty
        assert int(real_df.duplicated(subset=["asset_id", "run_time", "label_name"]).sum()) == 0
        assert (real_df["label_end_time"] > real_df["run_time"]).all()
        assert not np.isinf(real_df["value"].dropna().to_numpy(dtype=np.float64)).any()
