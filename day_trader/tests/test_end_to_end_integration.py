"""Cross-track end-to-end integration tests uniting Track 1, Track 2, and CLI drivers."""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from dt.common.config import EXECUTION_MODE_LOCKED, load_settings
from dt.common.paths import DT_ROOT
from dt.common.schemas import SPECIALIST_ORDER, OrderMode, OrderTicket
from dt.db.pm_bridge import encode_news_digest_embedding
from dt.execution.scod_gate import FeedHealth
from dt.features.book_adapter import from_tier_c_l1_vp
from dt.orchestrator.cycle import DayTraderEnsemble


def _load_script_module(name: str):
    path = DT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_full_7_specialist_graphormer_cbf_feedback_loop_through_1555_flatten():
    """Run multi-bar 1m candle-close loop across all 7 specialists, 79-node Graphormer, and CBF."""
    settings = load_settings()
    ensemble = DayTraderEnsemble(settings, device="cpu")

    # Build 65 1m bars ending right at 15:56 ET (20:56 UTC on 2026-12-23, regular XNYS session)
    end_utc = datetime(2026, 12, 23, 20, 56, tzinfo=UTC)
    n_bars = 65
    start_utc = end_utc - timedelta(minutes=n_bars - 1)

    rng = np.random.default_rng(123)
    closes = 6040.0 + np.cumsum(rng.normal(0.0, 0.5, size=n_bars))
    rows = []
    for i in range(n_bars):
        ts = start_utc + timedelta(minutes=i)
        c = float(closes[i])
        rows.append(
            {
                "ts": ts - timedelta(minutes=1),
                "released_at": ts,
                "open": c - 0.25,
                "high": c + 0.50,
                "low": c - 0.50,
                "close": c,
                "volume": 2000.0 + 50.0 * i,
            }
        )
    es_bars = pd.DataFrame(rows)
    stock_panel_raw = rng.normal(0.0, 1.0, size=(n_bars, 20, 10)).astype(np.float32)

    news_events = [
        {
            "article_id": 101,
            "dt_sec": 12.0,
            "embedding": encode_news_digest_embedding(
                keywords=["fomc", "rates"],
                sentiment=0.65,
                event_type="macro",
                p_relevant=0.95,
                tickers=["SPY"],
                dim=settings.models.cgcma.news_emb_dim,
            ),
        }
    ]

    # Step 1: pre-15:55 ET candle close (bar_idx = 60 -> 20:52 UTC / 15:52 ET)
    ts_pre = pd.Timestamp(es_bars.iloc[60]["released_at"]).to_pydatetime()
    px_pre = float(es_bars.iloc[60]["close"])
    l1_pre = pd.DataFrame(
        [
            {
                "ts": ts_pre - timedelta(seconds=2),
                "released_at": ts_pre - timedelta(seconds=2),
                "kind": "quote",
                "bid_px": px_pre / 10.0 - 0.01,
                "bid_sz": 40.0,
                "ask_px": px_pre / 10.0 + 0.01,
                "ask_sz": 35.0,
                "trade_px": np.nan,
                "trade_sz": 0.0,
                "aggressor_side": 0,
            }
        ]
    )
    book_pre = from_tier_c_l1_vp(
        l1_pre,
        as_of_utc=ts_pre,
        bars_1m_df=es_bars.iloc[:61],
    )
    res_pre = ensemble.step_1m_candle_close(
        es_bars=es_bars,
        bar_idx=60,
        book_snapshot=book_pre,
        feed_health=FeedHealth(quote_age_s=2.0, bar_age_s=1.0),
        stock_panel_raw=stock_panel_raw,
        news_events=news_events,
        deterministic=True,
    )
    assert tuple(res_pre.specialist_outputs.keys()) == SPECIALIST_ORDER
    assert res_pre.specialist_outputs["cgcma"].scalars["news_trust_gate"] > 0.0
    assert res_pre.execution_record.execution_mode == EXECUTION_MODE_LOCKED

    # Open a 2-contract paper position prior to 15:55 ET, then verify 15:56 ET forces FLATTEN
    open_ticket = OrderTicket(
        decision_ts_utc=ts_pre,
        symbol="MES",
        mode=OrderMode.MARKETABLE_LONG,
        contracts=2,
        limit_offset_ticks=0,
        bracket_idx=0,
        stop_ticks=4,
        target_ticks=6,
        expected_edge_usd=25.0,
    )
    rec_open, fb_open = ensemble.executor.process_ticket(
        ticket=open_ticket,
        feed_health=FeedHealth(quote_age_s=1.0, bar_age_s=1.0),
        market_price=px_pre,
        spread_ticks=1.0,
    )
    ensemble.feedback = fb_open
    assert rec_open.position_after == 2

    # Step 2: 15:56 ET candle close (bar_idx = 64 -> 20:56 UTC / 15:56 ET >= 15:55 flat_by)
    ts_flat = pd.Timestamp(es_bars.iloc[64]["released_at"]).to_pydatetime()
    book_flat = from_tier_c_l1_vp(
        pd.DataFrame(),
        as_of_utc=ts_flat,
        bars_1m_df=es_bars,
    )
    res_flat = ensemble.step_1m_candle_close(
        es_bars=es_bars,
        bar_idx=64,
        book_snapshot=book_flat,
        feed_health=FeedHealth(quote_age_s=1.0, bar_age_s=1.0),
        stock_panel_raw=stock_panel_raw,
        deterministic=True,
    )
    assert res_flat.execution_record.executed_ticket.mode == OrderMode.FLATTEN
    assert res_flat.execution_record.position_after == 0
    assert res_flat.next_feedback.raw_contracts == 0


def test_cli_scripts_run_live_paper_and_train_pipeline_smoke():
    run_live = _load_script_module("run_live_paper")
    summary = run_live.run_dry_cycle(use_db_if_available=True)
    assert summary["execution_mode"] == "PAPER_SIM_ONLY"
    assert summary["equity_usd"] > 0.0

    train_mod = _load_script_module("train_pipeline")
    train_res = train_mod.run_training_smoke()
    assert np.isfinite(train_res["iql_loss"])
    assert np.isfinite(train_res["ppo_loss"])
    assert train_res["cpcv_splits"] == 15
