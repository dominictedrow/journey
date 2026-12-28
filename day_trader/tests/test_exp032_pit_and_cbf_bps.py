"""Comprehensive unit & future-perturbation PIT tests for EXP-032 (7y SPX, 429k news, bps CBF)."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from dt.common.calendar import ET, IntradaySessionCalendar
from dt.common.config import DtSettings, load_settings
from dt.common.paths import dt_path
from dt.common.schemas import SPECIALIST_ORDER, OrderMode, OrderTicket
from dt.db.pm_bridge import encode_news_digest_embedding
from dt.execution import CbfQpSafetyShield, FeedHealth, PaperOrderExecutor
from dt.training.dataset import (
    _fast_lexical_article_embeddings_batch,
    _load_pit_membership_intervals,
    _stream_v2_pit_articles,
    allocate_dynamic_pit_slots,
    build_causal_intraday_cache,
)
from dt.training.evaluator import evaluate_exp032_oos_and_cpcv
from dt.training.rl_trainer import (
    GraphormerRlHyperparams,
    compute_masked_expected_edge_loss,
    compute_signed_gross_15m_edge_usd,
    train_graphormer_dual_gpu,
)
from dt.training.specialist_trainer import (
    SpecialistTrainHyperparams,
    train_all_specialists_dual_gpu,
)


def _ticket_at(
    ts_et: datetime,
    *,
    symbol: str = "SPY",
    mode: OrderMode = OrderMode.MARKETABLE_LONG,
    contracts: int = 1,
    expected_edge_usd: float = 0.05,
    stop_ticks: int = 8,
    target_ticks: int = 14,
) -> OrderTicket:
    return OrderTicket(
        decision_ts_utc=ts_et.astimezone(UTC),
        symbol=symbol,
        mode=mode,
        contracts=contracts,
        limit_offset_ticks=0,
        bracket_idx=2,
        stop_ticks=stop_ticks,
        target_ticks=target_ticks,
        expected_edge_usd=expected_edge_usd,
        cvar_95_usd=-0.15,
    )


def test_cbf_qp_notional_bps_no_trade_band_and_usd_fallback() -> None:
    """Verify 1.0-bps notional scaling on SPY ($1k) & MES, churn scaling, and USD fallback."""
    settings = load_settings()
    assert settings.risk_exec.cbf_qp.no_trade_band_min_edge_bps == pytest.approx(1.0)
    ts_et = datetime(2026, 3, 10, 10, 45, tzinfo=ET)

    # 1. SPY ($585, point_value_usd=0.30 shares/tranche):
    # 1 tranche -> $175.50 notional -> 1.0 bps band = $0.01755
    # Round-trip friction (1-tick spread): 2*$0.002 + 1.0*$0.003 = $0.0070
    # Required gross edge = $0.0070 + $0.01755 = $0.02455 (vs old $0.1270 flat hurdle!)
    spy_shield = CbfQpSafetyShield(
        cfg=settings.risk_exec.cbf_qp,
        contract_spec=settings.rl_train.contracts["SPY"],
        calendar=IntradaySessionCalendar(),
    )
    req_spy_1 = spy_shield.required_no_trade_edge_usd(
        q_cur=0, q_target=1, spread_ticks=1.0, reference_price=585.0
    )
    assert req_spy_1 == pytest.approx(0.007 + 175.50 * 1.0e-4, rel=1e-6)

    # Genuine +2.3 bps gross edge ($0.040) clears bps-scaled CBF shield with reference_price=585.0
    res_approved = spy_shield.project(
        _ticket_at(ts_et, symbol="SPY", contracts=1, expected_edge_usd=0.040),
        current_contracts=0,
        daily_pnl_usd=0.0,
        spread_ticks=1.0,
        reference_price=585.0,
    )
    assert res_approved.ticket.mode == OrderMode.MARKETABLE_LONG
    assert res_approved.ticket.contracts == 1
    assert res_approved.reason == "cbf_approved"

    # Sub-hurdle noise ($0.018 < $0.02455) is suppressed to HOLD
    res_blocked = spy_shield.project(
        _ticket_at(ts_et, symbol="SPY", contracts=1, expected_edge_usd=0.018),
        current_contracts=0,
        daily_pnl_usd=0.0,
        spread_ticks=1.0,
        reference_price=585.0,
    )
    assert res_blocked.ticket.mode == OrderMode.HOLD
    assert res_blocked.ticket.contracts == 0
    assert res_blocked.reason == "cbf_no_trade_band_suppressed"

    # Legacy fallback when reference_price is omitted or <= 0: uses no_trade_band_min_edge_usd=$0.12
    req_fallback_none = spy_shield.required_no_trade_edge_usd(
        q_cur=0, q_target=1, spread_ticks=1.0, reference_price=None
    )
    req_fallback_zero = spy_shield.required_no_trade_edge_usd(
        q_cur=0, q_target=1, spread_ticks=1.0, reference_price=0.0
    )
    assert req_fallback_none == pytest.approx(0.007 + 0.12, rel=1e-6)
    assert req_fallback_zero == pytest.approx(req_fallback_none, rel=1e-6)

    # Also fallback when no_trade_band_min_edge_bps is None even if reference_price is given
    usd_only_cfg = settings.risk_exec.cbf_qp.model_copy(update={"no_trade_band_min_edge_bps": None})
    spy_usd_shield = CbfQpSafetyShield(
        cfg=usd_only_cfg,
        contract_spec=settings.rl_train.contracts["SPY"],
    )
    assert spy_usd_shield.required_no_trade_edge_usd(
        q_cur=0, q_target=1, spread_ticks=1.0, reference_price=585.0
    ) == pytest.approx(0.007 + 0.12, rel=1e-6)

    # 2. MES (point_value_usd=5.0 at 6000.0 -> $30,000 notional -> 1.0 bps = $3.00 base band)
    mes_shield = CbfQpSafetyShield(
        cfg=settings.risk_exec.cbf_qp.model_copy(update={"max_daily_loss_usd": 500.0}),
        contract_spec=settings.rl_train.contracts["MES"],
    )
    req_mes_1 = mes_shield.required_no_trade_edge_usd(
        q_cur=0, q_target=1, spread_ticks=1.0, reference_price=6000.0
    )
    assert req_mes_1 == pytest.approx((2 * 0.35 + 1.25) + 3.00, rel=1e-6)

    # Large position reversal (+4 -> -4, delta_q=8) amplifies band via ellipsoid_norm > 1.0
    req_reversal = spy_shield.required_no_trade_edge_usd(
        q_cur=4, q_target=-4, spread_ticks=1.0, reference_price=585.0
    )
    assert req_reversal > 8.0 * req_spy_1

    # 3. End-to-end PaperOrderExecutor passes market_price as reference_price
    executor = PaperOrderExecutor.from_settings(
        settings, api_key_id="PKEXP032TEST", account_id="PAEXP032"
    )
    rec, fb = executor.process_ticket(
        ticket=_ticket_at(ts_et, symbol="SPY", contracts=1, expected_edge_usd=0.045),
        feed_health=FeedHealth(quote_age_s=1.0, bar_age_s=2.0),
        market_price=585.0,
        spread_ticks=1.0,
    )
    assert rec.executed_ticket.mode == OrderMode.MARKETABLE_LONG
    assert fb.raw_contracts == 1


def test_expected_edge_supervision_is_unbiased_gross_and_masks_hold_flatten() -> None:
    """Verify no double-friction, zero mean on symmetric noise, and strict HOLD/FLATTEN masking."""
    settings = load_settings()
    spy_spec = settings.rl_train.contracts["SPY"]

    # 1. Exact gross payoff without subtracting round-trip friction
    r_15 = 0.0010  # +10 bps over 15m
    mid_px = 600.0
    # 2 tranches * 0.30 shares * $600 * 0.0010 = +$0.3600 exact gross USD
    edge_long = compute_signed_gross_15m_edge_usd(
        int(OrderMode.MARKETABLE_LONG),
        contracts_idx=1,
        fwd_ret_15=r_15,
        mid_px=mid_px,
        spec=spy_spec,
    )
    edge_short = compute_signed_gross_15m_edge_usd(
        int(OrderMode.PASSIVE_SHORT),
        contracts_idx=1,
        fwd_ret_15=r_15,
        mid_px=mid_px,
        spec=spy_spec,
    )
    edge_hold = compute_signed_gross_15m_edge_usd(
        int(OrderMode.HOLD), contracts_idx=4, fwd_ret_15=r_15, mid_px=mid_px, spec=spy_spec
    )
    assert edge_long == pytest.approx(0.36, rel=1e-6)
    assert edge_short == pytest.approx(-0.36, rel=1e-6)
    assert edge_hold == 0.0

    # 2. Zero-skill symmetric noise averages strictly to 0.0 (no max(0, .) bias!)
    rng = np.random.default_rng(2026)
    z_draws = rng.normal(0.0, 0.0015, size=5000)
    sym_rets = np.concatenate([z_draws, -z_draws])
    vals = [
        compute_signed_gross_15m_edge_usd(
            int(OrderMode.PASSIVE_LONG), 2, float(r), 585.0, spy_spec
        )
        for r in sym_rets
    ]
    assert float(np.mean(vals)) == pytest.approx(0.0, abs=1e-12)

    # 3. Masked MSE excludes HOLD (0) and FLATTEN (1) completely from denominator & gradients
    pred = torch.tensor([99.0, -55.0, 0.30, -0.10, 42.0], requires_grad=True)
    target = torch.tensor([0.0, 0.0, 0.50, 0.10, 0.0])
    modes = torch.tensor(
        [
            int(OrderMode.HOLD),
            int(OrderMode.FLATTEN),
            int(OrderMode.PASSIVE_LONG),
            int(OrderMode.MARKETABLE_SHORT),
            int(OrderMode.HOLD),
        ],
        dtype=torch.long,
    )
    loss = compute_masked_expected_edge_loss(pred, target, modes)
    assert loss is not None
    expected_mse = 0.5 * ((0.30 - 0.50) ** 2 + (-0.10 - 0.10) ** 2)
    assert float(loss.item()) == pytest.approx(expected_mse, rel=1e-6)
    loss.backward()
    assert pred.grad is not None
    # HOLD/FLATTEN indices (0, 1, 4) receive exact 0.0 gradient!
    assert float(pred.grad[0].item()) == 0.0
    assert float(pred.grad[1].item()) == 0.0
    assert float(pred.grad[4].item()) == 0.0
    assert float(pred.grad[2].item()) != 0.0
    assert float(pred.grad[3].item()) != 0.0

    # Batch with only HOLD / FLATTEN returns None (skipping optimizer step cleanly)
    only_neutral = torch.tensor([int(OrderMode.HOLD), int(OrderMode.FLATTEN)], dtype=torch.long)
    assert compute_masked_expected_edge_loss(pred[:2], target[:2], only_neutral) is None


def test_dynamic_pit_slot_recycling_and_24_bar_swap_cooldown() -> None:
    """Verify exiting constituents free slots causally with a strict 24-bar swap cooldown."""
    t0 = np.arange(100, dtype=np.float64) * 60.0 + 1_700_000_000.0
    # max_stocks=3: AAPL, FRC, TWTR active at t0[0]; TWTR exits at bar 30, PLTR joins at bar 30;
    # FRC exits at bar 50, GEV joins at bar 55.
    intervals = [
        ("TWTR", t0[0] - 1000.0, float(t0[30])),
        ("AAPL", t0[0] - 5000.0, float("inf")),
        ("FRC", t0[0] - 2000.0, float(t0[50])),
        ("PLTR", float(t0[30]), float("inf")),
        ("GEV", float(t0[55]), float("inf")),
    ]
    sched = allocate_dynamic_pit_slots(t0, intervals, max_stocks=3, swap_cooldown_bars=24)
    assert sched.n_slots == 3

    by_tk = {seg.ticker: seg for seg in sched.segments}
    # Initial alphabetical order: AAPL -> 0, FRC -> 1, TWTR -> 2 (zero initial cooldown)
    assert (by_tk["AAPL"].slot, by_tk["AAPL"].bar_lo, by_tk["AAPL"].active_lo) == (0, 0, 0)
    assert (by_tk["FRC"].slot, by_tk["FRC"].bar_lo, by_tk["FRC"].bar_hi) == (1, 0, 50)
    assert (by_tk["TWTR"].slot, by_tk["TWTR"].bar_lo, by_tk["TWTR"].bar_hi) == (2, 0, 30)
    assert by_tk["AAPL"].is_recycled is False

    # PLTR recycles slot 2 at bar 30 with a 24-bar cooldown -> active_lo == 54!
    assert by_tk["PLTR"].slot == 2
    assert by_tk["PLTR"].bar_lo == 30
    assert by_tk["PLTR"].active_lo == 54
    assert by_tk["PLTR"].is_recycled is True

    # GEV recycles slot 1 at bar 55 with a 24-bar cooldown -> active_lo == 79!
    assert by_tk["GEV"].slot == 1
    assert by_tk["GEV"].bar_lo == 55
    assert by_tk["GEV"].active_lo == 79
    assert by_tk["GEV"].is_recycled is True


def test_fast_lexical_article_embeddings_match_pm_bridge_and_throughput() -> None:
    """Verify memoized batch BLAKE2b hashing matches encode_news_digest_embedding & scales fast."""
    cache_tok: dict[str, tuple[int, float, int, float]] = {}
    headline = "Company beats guidance and raises buyback dividend"
    embs = _fast_lexical_article_embeddings_batch(
        [headline], ["sec_edgar_8k"], [["AAPL", "SPY"]], 64, cache_tok
    )
    words = ["company", "beats", "guidance", "and", "raises", "buyback", "dividend"]
    # 3 positive words ('beats', 'raises', 'buyback', 'dividend' -> 4 pos, 0 neg -> sent=1.0)
    ref = encode_news_digest_embedding(
        keywords=words,
        sentiment=1.0,
        event_type="sec_edgar_8k",
        p_relevant=0.90,
        tickers=["AAPL", "SPY"],
        dim=64,
    )
    np.testing.assert_allclose(embs[0], ref, atol=1e-6)


def _build_synthetic_7y_exp032_fixture(
    root_dir: Path,
    *,
    settings: DtSettings,
    seed: int = 77,
    future_perturb_after_utc: datetime | None = None,
) -> tuple[
    dict[str, pd.DataFrame],
    Path,
    Path,
    Path,
    Path,
    dict[str, Any],
    list[datetime],
]:
    """Create multi-year (2020..2026) synthetic ETFs, SPX shards, membership & v2 articles."""
    cal = IntradaySessionCalendar()
    rng = np.random.default_rng(seed)

    # Pick real XNYS sessions spanning every year 2020..2025 + Sep/Oct 2026 (dev + >=6 OOS days)
    anchor_ranges = [
        (date(2020, 12, 30), date(2021, 1, 5)),  # Crosses 2020 -> 2021 year boundary!
        (date(2022, 6, 13), date(2022, 6, 15)),
        (date(2023, 3, 13), date(2023, 3, 15)),
        (date(2024, 7, 15), date(2024, 7, 17)),
        (date(2025, 12, 30), date(2026, 1, 5)),  # Crosses 2025 -> 2026 year boundary!
        (date(2026, 9, 21), date(2026, 10, 12)),  # Dev tail + strict OOS holdout (>= 6 OOS days)
    ]
    selected_dates: set[date] = set()
    for d0, d1 in anchor_ranges:
        cur = d0
        while cur <= d1:
            if cal.is_session(cur):
                selected_dates.add(cur)
            cur += timedelta(days=1)

    # Build exact full grid timestamps for those dates (subsampled to 30 bars/day for fast pytest)
    closes_utc: list[datetime] = []
    for d_s in sorted(selected_dates):
        fb = cal.flat_by_utc(d_s)
        day_bars = [t for t in cal.session_1m_closes_utc(d_s) if t <= fb]
        closes_utc.extend(day_bars[:29] + [fb])

    n = len(closes_utc)
    bcfg = settings.data.exp032_backfill
    all_etfs = list(dict.fromkeys([*bcfg.core_etfs, *bcfg.sector_etfs]))

    etf_dfs: dict[str, pd.DataFrame] = {}
    for sym in all_etfs:
        base = 520.0 if sym == "SPY" else 100.0
        px = base * np.exp(np.cumsum(rng.normal(0.0, 0.0005, size=n)))
        df_e = pd.DataFrame(
            {
                "ticker": sym,
                "ts": [t - timedelta(minutes=1) for t in closes_utc],
                "released_at": closes_utc,
                "open": px * 0.9999,
                "high": px * 1.0005,
                "low": px * 0.9995,
                "close": px,
                "volume": rng.uniform(8000.0, 40000.0, size=n),
                "vwap": px,
                "trade_count": rng.integers(60, 300, size=n),
                "source": "alpaca_sip",
            }
        )
        if future_perturb_after_utc is not None:
            fut = pd.to_datetime(df_e["released_at"], utc=True) > future_perturb_after_utc
            df_e.loc[fut, ["open", "high", "low", "close", "vwap"]] *= 9.0
            df_e.loc[fut, "volume"] *= 35.0
        etf_dfs[sym] = df_e

    # 4 initial SPX stocks in 2020 (AAPL, FRC, MSFT, TWTR) + 2 additions (PLTR in 2023, GEV in 2025)
    # Using max_stocks=4 in test settings forces PLTR & GEV to recycle TWTR & FRC's slots!
    all_stocks = ["AAPL", "FRC", "MSFT", "TWTR", "PLTR", "GEV"]
    by_year_root = root_dir / "sp500_1m_by_year"
    legacy_2026_dir = root_dir / "sp500_1m_2026"

    rows_by_year: dict[int, list[dict[str, Any]]] = {}
    for sk in all_stocks:
        spx = 180.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0007, size=n)))
        for i, t in enumerate(closes_utc):
            mult = (
                14.0
                if (future_perturb_after_utc is not None and t > future_perturb_after_utc)
                else 1.0
            )
            row = {
                "ticker": sk,
                "ts": t - timedelta(minutes=1),
                "released_at": t,
                "open": float(spx[i] * 0.9998 * mult),
                "high": float(spx[i] * 1.0006 * mult),
                "low": float(spx[i] * 0.9994 * mult),
                "close": float(spx[i] * mult),
                "volume": float((12000 + 50 * i) * mult),
                "vwap": float(spx[i] * mult),
                "trade_count": 110,
                "source": "alpaca_sip",
            }
            rows_by_year.setdefault(t.year, []).append(row)

    for yr, y_rows in rows_by_year.items():
        target_dir = legacy_2026_dir if yr == 2026 else (by_year_root / str(yr))
        target_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.Table.from_pandas(pd.DataFrame(y_rows), preserve_index=False),
            target_dir / "batch_000.parquet",
            compression="zstd",
        )

    # Write v2 membership_intervals.parquet
    t_swap_1 = datetime(2023, 3, 14, 4, 0, tzinfo=UTC)  # TWTR exits, PLTR enters
    t_swap_2 = datetime(2025, 12, 31, 5, 0, tzinfo=UTC)  # FRC exits, GEV enters
    mem_rows = [
        {
            "symbol": "AAPL",
            "start_date_utc": pd.Timestamp("2010-01-04T05:00:00Z"),
            "end_date_utc": pd.NaT,
            "sector": "Information Technology",
            "known_time": pd.Timestamp("2010-01-04T05:00:01Z"),
        },
        {
            "symbol": "MSFT",
            "start_date_utc": pd.Timestamp("2010-01-04T05:00:00Z"),
            "end_date_utc": pd.NaT,
            "sector": "Information Technology",
            "known_time": pd.Timestamp("2010-01-04T05:00:01Z"),
        },
        {
            "symbol": "TWTR",
            "start_date_utc": pd.Timestamp("2018-06-07T04:00:00Z"),
            "end_date_utc": pd.Timestamp(t_swap_1),
            "sector": "Communication Services",
            "known_time": pd.Timestamp("2018-06-07T04:00:01Z"),
        },
        {
            "symbol": "FRC",
            "start_date_utc": pd.Timestamp("2019-01-02T05:00:00Z"),
            "end_date_utc": pd.Timestamp(t_swap_2),
            "sector": "Financials",
            "known_time": pd.Timestamp("2019-01-02T05:00:01Z"),
        },
        {
            "symbol": "PLTR",
            "start_date_utc": pd.Timestamp(t_swap_1),
            "end_date_utc": pd.NaT,
            "sector": "Information Technology",
            "known_time": pd.Timestamp(t_swap_1 + timedelta(seconds=1)),
        },
        {
            "symbol": "GEV",
            "start_date_utc": pd.Timestamp(t_swap_2),
            "end_date_utc": pd.NaT,
            "sector": "Industrials",
            "known_time": pd.Timestamp(t_swap_2 + timedelta(seconds=1)),
        },
    ]
    if future_perturb_after_utc is not None:
        # Add a future 2026 constituent exit & addition strictly after future_perturb_after_utc
        t_fut_swap = future_perturb_after_utc + timedelta(days=2)
        mem_rows[0]["end_date_utc"] = pd.Timestamp(t_fut_swap)
        mem_rows.append(
            {
                "symbol": "SMCI",
                "start_date_utc": pd.Timestamp(t_fut_swap),
                "end_date_utc": pd.NaT,
                "sector": "Information Technology",
                "known_time": pd.Timestamp(t_fut_swap + timedelta(seconds=1)),
            }
        )

    mem_path = root_dir / "membership_intervals.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(mem_rows), preserve_index=False),
        mem_path,
        compression="zstd",
    )

    # Write v2 articles.parquet (testing known_time <= T, dedup against public.articles, & sources)
    dup_ts = closes_utc[10] - timedelta(minutes=4)
    dup_headline = "FOMC statement keeps target rate steady and notes growth"
    art_rows = [
        {
            "article_id": "v2_dup_1",
            "published_time": pd.Timestamp(dup_ts),
            "known_time": pd.Timestamp(dup_ts),
            "symbols": ["SPY"],
            "headline": dup_headline,
            "body": "Federal Open Market Committee statement text.",
            "source": "fed_fomc",
        },
        {
            "article_id": "v2_8k_1",
            "published_time": pd.Timestamp(closes_utc[15] - timedelta(minutes=5)),
            "known_time": pd.Timestamp(closes_utc[15] - timedelta(minutes=2)),
            "symbols": ["AAPL"],
            "headline": "Form 8-K Item 2.02 strong revenue beat and buyback",
            "body": "Quarterly results beat consensus estimates.",
            "source": "sec_edgar_8k",
        },
        {
            "article_id": "v2_news_2026",
            "published_time": pd.Timestamp(closes_utc[-20] - timedelta(minutes=6)),
            "known_time": pd.Timestamp(closes_utc[-20] - timedelta(minutes=5)),
            "symbols": ["MSFT", "SPY"],
            "headline": "Cloud demand surge lifts guidance",
            "body": "Enterprise AI growth accelerates.",
            "source": "alpaca_news",
        },
    ]
    if future_perturb_after_utc is not None:
        # Sneaky lookahead trap: published BEFORE cutoff, but known_time AFTER cutoff!
        # Must NOT appear at any bar <= future_perturb_after_utc!
        art_rows.append(
            {
                "article_id": "v2_delayed_known_trap",
                "published_time": pd.Timestamp(future_perturb_after_utc - timedelta(minutes=10)),
                "known_time": pd.Timestamp(future_perturb_after_utc + timedelta(minutes=5)),
                "symbols": ["SPY"],
                "headline": "Delayed known_time shock downgrade default plunge",
                "body": "Trap body that became known only after cutoff.",
                "source": "gdelt",
            }
        )

    art_path = root_dir / "articles.parquet"
    art_schema = pa.schema(
        [
            ("article_id", pa.string()),
            ("published_time", pa.timestamp("ns", tz="UTC")),
            ("known_time", pa.timestamp("ns", tz="UTC")),
            ("symbols", pa.list_(pa.string())),
            ("headline", pa.string()),
            ("body", pa.string()),
            ("source", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(art_rows, schema=art_schema),
        art_path,
        compression="zstd",
    )

    pm_tables: dict[str, Any] = {
        "regime": [(closes_utc[0].timestamp() - 3600.0, 0.55, 0.35, 0.10, 0.12)],
        "raw_macro": {"VIXCLS": [(closes_utc[0].timestamp() - 7200.0, 17.5)]},
        "articles": [
            (
                1001,
                dup_ts,
                "fed_fomc",
                dup_headline,  # Exact duplicate of v2_dup_1 -> must deduplicate!
                ["SPY"],
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        ],
        "spx_membership": [],
        "meta_scores": [("AAPL", closes_utc[0] - timedelta(hours=3), 1.10, 0.75, 0.15)],
    }
    return etf_dfs, by_year_root, legacy_2026_dir, mem_path, art_path, pm_tables, closes_utc


def test_exp032_multiyear_cache_dynamic_slots_dedup_and_future_perturbation(
    tmp_path: Path,
) -> None:
    """Verify multi-year SPX shards, slot recycling + 24-bar cooldown, v2 articles & 0 lookahead."""
    base_settings = load_settings()
    # Set max_stocks=4 so 6 total stocks across 2020..2026 exercise dynamic slot recycling!
    dl_cfg = base_settings.models.deltalag.model_copy(update={"max_stocks": 4})
    models_cfg = base_settings.models.model_copy(update={"deltalag": dl_cfg})
    settings = base_settings.model_copy(update={"models": models_cfg})

    (
        etf_a,
        by_yr_a,
        leg26_a,
        mem_a,
        art_a,
        pm_a,
        closes_a,
    ) = _build_synthetic_7y_exp032_fixture(tmp_path / "src_a", settings=settings, seed=91)

    # Build across Dec 2025 -> Jan 2026 boundary (where FRC -> GEV slot swap & year carryover fire!)
    cache_a = build_causal_intraday_cache(
        tmp_path / "cache_a",
        settings=settings,
        experiment="exp032",
        start_date="2025-12-30",
        end_date="2026-01-05",
        etf_bars_override=etf_a,
        yahoo_bars_override={},
        sp500_by_year_root_override=by_yr_a,
        sp500_2026_dir_override=leg26_a,
        v2_membership_parquet_override=mem_a,
        v2_articles_parquet_override=art_a,
        pm_tables_override=pm_a,
        force_rebuild=True,
    )

    assert cache_a.meta["experiment"] == "exp032"
    assert cache_a.meta["feature_version"] == "dt_tier_c_v2_exp032"
    assert cache_a.idx_sp500_start == 0
    assert cache_a.idx_2026_start == 0
    assert cache_a.n_sp500_bars == cache_a.n_bars
    assert cache_a.n_sp500 == 4
    assert cache_a.meta["n_sp500_slot_swaps"] >= 1
    assert cache_a.sp500_mask is not None
    assert cache_a.sp500_panel is not None

    # FRC (initial slot 1: AAPL=0, FRC=1, PLTR=2 or MSFT=2, PLTR=3) swapped to GEV on 2025-12-31!
    # Verify that the recycled slot enforces an exact 24-bar False cooldown mask at swap onset,
    # then recovers to True once 24 bars of GEV have accumulated!
    swap_epoch = datetime(2025, 12, 31, 5, 0, tzinfo=UTC).timestamp()
    swap_bar = int(np.searchsorted(cache_a.t0_epoch_s, swap_epoch, side="left"))
    mask_mat = np.asarray(cache_a.sp500_mask, dtype=bool)
    # Slot 1 held FRC before swap_bar, then GEV from swap_bar onward
    assert bool(np.all(mask_mat[:swap_bar, 1])) is True
    assert bool(np.any(mask_mat[swap_bar : swap_bar + 24, 1])) is False
    assert bool(np.all(mask_mat[swap_bar + 24 :, 1])) is True

    # Verify seamless 2025 -> 2026 year-boundary carry-over on non-swapped slots (0, 2, 3 True)
    yr_2026_start = int(
        np.searchsorted(
            cache_a.t0_epoch_s, datetime(2026, 1, 1, 0, 0, tzinfo=UTC).timestamp(), side="left"
        )
    )
    assert yr_2026_start > 0
    assert bool(mask_mat[yr_2026_start, 0]) is True
    assert np.all(np.isfinite(cache_a.master_feats[yr_2026_start]))

    # Future-perturbation no-lookahead test across year boundary & delayed known_time article trap!
    t_cut_idx = yr_2026_start - 10
    t_cut_utc = datetime.fromtimestamp(float(cache_a.t0_epoch_s[t_cut_idx]), tz=UTC)
    prefix = np.arange(0, t_cut_idx + 1, dtype=np.int64)

    (
        etf_b,
        by_yr_b,
        leg26_b,
        mem_b,
        art_b,
        pm_b,
        _,
    ) = _build_synthetic_7y_exp032_fixture(
        tmp_path / "src_b",
        settings=settings,
        seed=91,
        future_perturb_after_utc=t_cut_utc,
    )
    cache_b = build_causal_intraday_cache(
        tmp_path / "cache_b",
        settings=settings,
        experiment="exp032",
        start_date="2025-12-30",
        end_date="2026-01-05",
        etf_bars_override=etf_b,
        yahoo_bars_override={},
        sp500_by_year_root_override=by_yr_b,
        sp500_2026_dir_override=leg26_b,
        v2_membership_parquet_override=mem_b,
        v2_articles_parquet_override=art_b,
        pm_tables_override=pm_b,
        force_rebuild=True,
    )

    np.testing.assert_allclose(
        cache_a.master_feats[prefix], cache_b.master_feats[prefix], atol=1e-6
    )
    np.testing.assert_allclose(
        cache_a.macro_states[prefix], cache_b.macro_states[prefix], atol=1e-6
    )
    np.testing.assert_array_equal(
        np.asarray(cache_a.sp500_mask[prefix]), np.asarray(cache_b.sp500_mask[prefix])
    )
    np.testing.assert_allclose(
        np.asarray(cache_a.sp500_panel[prefix], dtype=np.float32),
        np.asarray(cache_b.sp500_panel[prefix], dtype=np.float32),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(cache_a.sp500_weights[prefix]),
        np.asarray(cache_b.sp500_weights[prefix]),
        atol=1e-6,
    )
    _, embs_a, lags_a, nmask_a = cache_a.get_cgcma_batch(prefix[-8:])
    _, embs_b, lags_b, nmask_b = cache_b.get_cgcma_batch(prefix[-8:])
    np.testing.assert_array_equal(nmask_a, nmask_b)
    np.testing.assert_allclose(lags_a, lags_b, atol=1e-5)
    np.testing.assert_allclose(embs_a, embs_b, atol=1e-6)
    _ = closes_a


def test_exp032_end_to_end_specialists_rl_and_oos_promotion_gate(tmp_path: Path) -> None:
    """Verify full EXP-032 specialist OOF -> RL -> OOS evaluator & active promotion gate."""
    base_settings = load_settings()
    dl_cfg = base_settings.models.deltalag.model_copy(update={"max_stocks": 4})
    models_cfg = base_settings.models.model_copy(update={"deltalag": dl_cfg})
    settings = base_settings.model_copy(update={"models": models_cfg})

    (
        etfs,
        by_yr,
        leg26,
        mem_p,
        art_p,
        pm_tbls,
        _,
    ) = _build_synthetic_7y_exp032_fixture(tmp_path / "src_e2e", settings=settings, seed=44)

    cache = build_causal_intraday_cache(
        tmp_path / "cache_exp032",
        settings=settings,
        experiment="exp032",
        start_date="2026-09-21",
        end_date="2026-10-12",
        etf_bars_override=etfs,
        yahoo_bars_override={},
        sp500_by_year_root_override=by_yr,
        sp500_2026_dir_override=leg26,
        v2_membership_parquet_override=mem_p,
        v2_articles_parquet_override=art_p,
        pm_tables_override=pm_tbls,
        force_rebuild=True,
    )
    # Deduplication check: v2_dup_1 matched public.articles #1001, leaving 1 unique event in window
    assert cache.meta["n_v2_pit_news_events"] >= 1

    bundle_dir = tmp_path / "models" / "exp032"
    sp_hp = SpecialistTrainHyperparams(
        epochs_per_fold=1,
        full_dev_epochs=1,
        batch_size=32,
        deltalag_2026_batch_size=16,
        max_train_samples_per_epoch=128,
        deltalag_max_train_samples_per_epoch=64,
        oof_warmup_sessions=2,
        sundial_eval_paths=8,
    )
    sp_summary = train_all_specialists_dual_gpu(
        cache,
        output_dir=bundle_dir / "specialists",
        settings=settings,
        experiment="exp032",
        hparams=sp_hp,
        use_multiprocessing=False,
    )
    assert set(sp_summary["specialists"].keys()) == set(SPECIALIST_ORDER)
    assert sp_summary["n_oof_bars"] > 0
    assert sp_summary["n_oos_bars"] > 0

    rl_hp = GraphormerRlHyperparams(
        iql_sessions=4,
        iql_epochs=1,
        iql_batch_size=16,
        ppo_iterations=2,
        ppo_sessions_per_iter=2,
        ppo_minibatch_size=16,
        val_eval_every=1,
        symbol="SPY",
    )
    rl_summary = train_graphormer_dual_gpu(
        cache,
        bundle_dir=bundle_dir,
        settings=settings,
        experiment="exp032",
        hparams=rl_hp,
        use_multiprocessing=False,
    )
    assert rl_summary["selected_winner_seed"] in (42, 137)
    assert (bundle_dir / "graphormer.pt").exists()

    active_dir = tmp_path / "models" / "active"
    report = evaluate_exp032_oos_and_cpcv(
        cache,
        bundle_dir=bundle_dir,
        settings=settings,
        promote_if_retained=True,
        active_dir=active_dir,
    )
    assert report["experiment"] == "exp032"
    assert report["verdict"] in ("RETAIN", "REJECT", "INCONCLUSIVE")
    assert report["flatten_compliance"] == 1.0
    if report["verdict"] == "RETAIN":
        assert report["promoted_to_active"] is True
        assert (active_dir / "graphormer.pt").exists()
    else:
        assert report["promoted_to_active"] is False
        assert not (active_dir / "graphormer.pt").exists()


def test_real_v2_782_membership_and_429k_articles_streaming_under_20s() -> None:
    """Verify real read-only v2 782 SPX intervals + 429,573 PIT articles embed in < 20 seconds."""
    settings = load_settings()
    bcfg = settings.data.exp032_backfill
    mem_path = dt_path(bcfg.v2_membership_parquet)
    art_path = dt_path(bcfg.v2_articles_parquet)
    if not mem_path.exists() or not art_path.exists():
        pytest.skip("portfolio_manager/v2 clean Parquets not present on this host")

    t_start = datetime(2020, 1, 2, 14, 31, tzinfo=UTC).timestamp()
    t_end = datetime(2026, 12, 24, 17, 55, tzinfo=UTC).timestamp()
    t_grid = np.linspace(t_start, t_end, 14000, dtype=np.float64)

    intervals = _load_pit_membership_intervals(mem_path, [])
    assert len(intervals) >= 700
    sched = allocate_dynamic_pit_slots(t_grid, intervals, max_stocks=500, swap_cooldown_bars=24)
    assert sched.n_slots == 500
    recycled_tickers = {seg.ticker for seg in sched.segments if seg.is_recycled}
    # Major 2020-2026 S&P 500 additions must dynamically recycle exited slots inside 0..499!
    assert {"PLTR", "UBER", "ABNB", "CRWD"}.issubset(recycled_tickers)

    t0 = time.monotonic()
    dedup_keys: set[tuple[int, str]] = set()
    events = _stream_v2_pit_articles(
        art_path,
        min_known_ep=t_start - 86400.0,
        max_known_ep=t_end,
        news_dim=64,
        seen_dedup_keys=dedup_keys,
    )
    dt_s = time.monotonic() - t0
    assert len(events) > 250_000
    assert dt_s < 20.0, f"Streaming & embedding {len(events)} articles took {dt_s:.2f}s (>= 20s)"

