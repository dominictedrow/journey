"""Tests for Tier B Databento loader/roll adjuster and Tier C Alpaca SIP/IEX + Yahoo collectors."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dt.collect.alpaca_sip_iex import AlpacaSipCollector, IexL1StreamParser
from dt.collect.databento_loader import (
    build_continuous_front_month_causal,
    load_databento_1m,
    load_databento_mbo,
    load_databento_mbp10,
)
from dt.collect.yahoo_intraday import YahooIntradayPoller, parse_yahoo_chart_bars


def test_databento_mbo_mbp10_and_1m_loaders(tmp_path: Path) -> None:
    t0 = datetime(2026, 3, 10, 14, 30, tzinfo=UTC)

    # 1) MBO Parquet
    mbo_df = pd.DataFrame(
        {
            "ts_event": [t0, t0 + timedelta(milliseconds=10)],
            "order_id": [1001, 1002],
            "action": ["A", "T"],
            "side": ["B", "A"],
            "price": [6000.0, 6000.25],
            "size": [10.0, 4.0],
        }
    )
    mbo_path = tmp_path / "es_mbo.parquet"
    pq.write_table(pa.Table.from_pandas(mbo_df), mbo_path)
    loaded_mbo = load_databento_mbo(mbo_path, symbol="ES")
    assert len(loaded_mbo) == 2
    assert loaded_mbo["symbol"].iloc[0] == "ES"
    assert (loaded_mbo["released_at"] == loaded_mbo["ts_event"]).all()

    # 2) MBP-10 CSV
    mbp_row: dict[str, object] = {"ts_event": t0.isoformat(), "symbol": "ES"}
    for lvl in range(10):
        mbp_row[f"ask_px_{lvl:02d}"] = 6000.25 + lvl * 0.25
        mbp_row[f"ask_sz_{lvl:02d}"] = 20.0 + lvl
        mbp_row[f"bid_px_{lvl:02d}"] = 6000.00 - lvl * 0.25
        mbp_row[f"bid_sz_{lvl:02d}"] = 18.0 + lvl
    mbp_path = tmp_path / "es_mbp10.csv"
    pd.DataFrame([mbp_row]).to_csv(mbp_path, index=False)
    loaded_mbp = load_databento_mbp10(mbp_path)
    assert len(loaded_mbp) == 1
    assert "ask_px_09" in loaded_mbp.columns
    assert "bid_sz_00" in loaded_mbp.columns

    # 3) 1m bars Parquet -> released_at == bar close (+1m)
    bars_df = pd.DataFrame(
        {
            "ts": [t0, t0 + timedelta(minutes=1)],
            "open": [6000.0, 6001.0],
            "high": [6001.5, 6002.0],
            "low": [5999.5, 6000.5],
            "close": [6001.0, 6001.5],
            "volume": [1200.0, 1500.0],
        }
    )
    bars_path = tmp_path / "es_1m.parquet"
    pq.write_table(pa.Table.from_pandas(bars_df), bars_path)
    loaded_1m = load_databento_1m(bars_path, symbol="ES")
    assert (loaded_1m["released_at"] - loaded_1m["ts"] == pd.Timedelta(minutes=1)).all()


def test_causal_volume_crossover_roll_has_zero_lookahead() -> None:
    # Build 5 sessions with ESH26 vs ESM26:
    # Session 0: ESH26 leads volume
    # Session 1: ESM26 leads volume (streak 1) -> still ESH26 during Session 1 & Session 2!
    # Session 2: ESM26 leads (streak 2) -> switch confirmed at end of Session 2 -> ESM26 Day 3+
    rows: list[dict[str, object]] = []
    base_dates = [
        datetime(2026, 3, 9, 14, 30, tzinfo=UTC),
        datetime(2026, 3, 10, 14, 30, tzinfo=UTC),
        datetime(2026, 3, 11, 14, 30, tzinfo=UTC),
        datetime(2026, 3, 12, 14, 30, tzinfo=UTC),
        datetime(2026, 3, 13, 14, 30, tzinfo=UTC),
    ]
    vol_schedule = [
        (1000.0, 200.0),   # day 0: H leads
        (400.0, 1200.0),   # day 1: M leads (streak 1)
        (300.0, 1500.0),   # day 2: M leads (streak 2 -> triggers roll for day 3)
        (100.0, 2000.0),   # day 3: M active
        (50.0, 2500.0),    # day 4: M active
    ]
    for d_idx, day_start in enumerate(base_dates):
        vh, vm = vol_schedule[d_idx]
        for m in range(5):
            ts = day_start + timedelta(minutes=m)
            base_h = 6000.0 + d_idx * 10.0 + m * 0.25
            base_m = base_h + 25.0  # +25 pt contango spread
            rows.append(
                {
                    "symbol": "ESH26",
                    "ts": ts,
                    "open": base_h,
                    "high": base_h + 0.5,
                    "low": base_h - 0.5,
                    "close": base_h,
                    "volume": vh,
                }
            )
            rows.append(
                {
                    "symbol": "ESM26",
                    "ts": ts,
                    "open": base_m,
                    "high": base_m + 0.5,
                    "low": base_m - 0.5,
                    "close": base_m,
                    "volume": vm,
                }
            )

    raw_df = pd.DataFrame(rows)
    cont = build_continuous_front_month_causal(raw_df, root_symbol="ES", crossover_sessions=2)
    assert len(cont) == 25
    assert (cont["symbol"] == "ES").all()
    assert (cont["is_roll_adjusted"]).all()
    # Days 0, 1, 2 use ESH26; days 3, 4 use ESM26 with -25.0 Panama additive offset
    assert list(cont["raw_contract"].iloc[:15]) == ["ESH26"] * 15
    assert list(cont["raw_contract"].iloc[15:]) == ["ESM26"] * 10
    assert cont["roll_offset"].iloc[15] == pytest.approx(-25.0)
    # Check smooth adjusted close across roll (6030 instead of 6055)
    assert cont["close"].iloc[15] == pytest.approx(6030.0)

    # Future-perturbation causality check: mutate days 3 & 4 wildly -> days 0..2 MUST be unchanged
    pert_df = raw_df.copy()
    future_mask = pert_df["ts"] >= base_dates[3]
    pert_df.loc[future_mask, ["open", "high", "low", "close"]] *= 2.5
    pert_df.loc[future_mask, "volume"] *= 10.0
    cont_pert = build_continuous_front_month_causal(pert_df, root_symbol="ES", crossover_sessions=2)
    np.testing.assert_allclose(
        cont["close"].iloc[:15].to_numpy(),
        cont_pert["close"].iloc[:15].to_numpy(),
        atol=1e-9,
    )


def test_alpaca_sip_recent_guard_and_pagination() -> None:
    now_utc = datetime(2026, 3, 10, 15, 30, tzinfo=UTC)
    seen_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(dict(request.url.params))
        if "page_token" not in request.url.params:
            body = {
                "bars": {
                    "SPY": [
                        {
                            "t": "2026-03-10T15:10:00Z",
                            "o": 600.0,
                            "h": 600.5,
                            "l": 599.8,
                            "c": 600.2,
                            "v": 10000,
                            "vw": 600.1,
                            "n": 150,
                        },
                        # This bar closes at 15:15 > clamped 15:14 -> MUST be filtered out!
                        {
                            "t": "2026-03-10T15:14:00Z",
                            "o": 600.2,
                            "h": 600.6,
                            "l": 600.1,
                            "c": 600.4,
                            "v": 9000,
                            "vw": 600.3,
                            "n": 120,
                        },
                    ]
                },
                "next_page_token": "PAGE2",
            }
        else:
            body = {
                "bars": {
                    "SPY": [
                        {
                            "t": "2026-03-10T15:11:00Z",
                            "o": 600.2,
                            "h": 600.4,
                            "l": 600.0,
                            "c": 600.3,
                            "v": 8000,
                            "vw": 600.25,
                            "n": 110,
                        }
                    ]
                },
                "next_page_token": None,
            }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handler)
    with AlpacaSipCollector(transport=transport) as collector:
        df = collector.fetch_bars_1m(
            ["SPY"],
            start_utc=now_utc - timedelta(minutes=30),
            end_utc=now_utc,  # requests right up to now -> must clamp to now - 16m = 15:14!
            now_utc=now_utc,
        )

    assert len(seen_params) == 2
    assert seen_params[0]["feed"] == "sip"
    assert seen_params[0]["end"] == "2026-03-10T15:14:00Z"
    assert len(df) == 2
    assert (df["released_at"] <= now_utc - timedelta(minutes=16)).all()
    assert (df["released_at"] - df["ts"] == pd.Timedelta(minutes=1)).all()


def test_iex_l1_stream_parser_quote_and_lee_ready_classification() -> None:
    parser = IexL1StreamParser()
    t0 = datetime(2026, 3, 10, 14, 31, 0, tzinfo=UTC)

    # Initial quote -> Bid_Add + Ask_Add
    evs1 = parser.parse_message(
        {
            "T": "q",
            "S": "SPY",
            "bp": 600.00,
            "bs": 100,
            "ap": 600.02,
            "as": 120,
            "t": t0.isoformat(),
        },
        receipt_utc=t0 + timedelta(milliseconds=5),
    )
    assert [e.event_label for e in evs1] == ["Bid_Add", "Ask_Add"]
    assert evs1[0].released_at == t0 + timedelta(milliseconds=5)

    # Bid size drops & ask improves -> Bid_Pull + Ask_Add
    evs2 = parser.parse_message(
        {"T": "q", "S": "SPY", "bp": 600.00, "bs": 40, "ap": 600.01, "as": 80, "t": t0.isoformat()},
        receipt_utc=t0 + timedelta(milliseconds=15),
    )
    assert [e.event_label for e in evs2] == ["Bid_Pull", "Ask_Add"]

    # Ask moves higher (less aggressive) -> Ask_Pull
    evs3 = parser.parse_message(
        {"T": "q", "S": "SPY", "bp": 600.00, "bs": 40, "ap": 600.04, "as": 80, "t": t0.isoformat()},
        receipt_utc=t0 + timedelta(milliseconds=25),
    )
    assert [e.event_label for e in evs3] == ["Ask_Pull"]

    # Trade above mid (600.02) -> Buy_Trade (+1)
    evs_buy = parser.parse_frame(
        json.dumps([{"T": "t", "S": "SPY", "p": 600.04, "s": 50, "t": t0.isoformat()}]),
        receipt_utc=t0 + timedelta(milliseconds=35),
    )
    assert len(evs_buy) == 1
    assert evs_buy[0].event_label == "Buy_Trade"
    assert evs_buy[0].aggressor_side == 1

    # Trade at exact midpoint (600.02) below previous trade (600.04) -> Lee-Ready Sell_Trade (-1)
    evs_mid_sell = parser.parse_message(
        {"T": "t", "S": "SPY", "p": 600.02, "s": 25, "t": t0.isoformat()},
        receipt_utc=t0 + timedelta(milliseconds=45),
    )
    assert evs_mid_sell[0].event_label == "Sell_Trade"
    assert evs_mid_sell[0].aggressor_side == -1


def test_yahoo_intraday_poller_drops_incomplete_and_null_bars() -> None:
    t0 = datetime(2026, 3, 10, 14, 30, 0, tzinfo=UTC)
    as_of = t0 + timedelta(minutes=2, seconds=30)  # bar starting at 14:32 is STILL IN PROGRESS!

    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [
                        int(t0.timestamp()),
                        int((t0 + timedelta(minutes=1)).timestamp()),
                        int((t0 + timedelta(minutes=2)).timestamp()),  # incomplete!
                    ],
                    "indicators": {
                        "quote": [
                            {
                                "open": [6000.0, None, 6002.0],
                                "high": [6001.0, 6002.0, 6003.0],
                                "low": [5999.5, 6000.0, 6001.5],
                                "close": [6000.5, 6001.5, 6002.5],
                                "volume": [500, 600, 100],
                            }
                        ]
                    },
                }
            ]
        }
    }

    parsed = parse_yahoo_chart_bars(payload, symbol="ES=F", as_of_utc=as_of)
    # Only bar 0 is closed and non-null
    assert len(parsed) == 1
    assert parsed["ts"].iloc[0] == pd.Timestamp(t0)
    assert parsed["released_at"].iloc[0] == pd.Timestamp(t0 + timedelta(minutes=1))

    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
    with YahooIntradayPoller(transport=transport) as poller:
        res = poller.poll_all(["ES=F", "^VIX1D"], as_of_utc=as_of)
    assert set(res.keys()) == {"ES=F", "^VIX1D"}
    assert len(res["ES=F"]) == 1
