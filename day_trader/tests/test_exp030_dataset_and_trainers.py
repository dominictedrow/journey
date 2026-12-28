"""Unit and future-perturbation no-lookahead tests for EXP-030 backfill, dataset, and trainers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dt.collect.alpaca_sip_iex import AlpacaSipCollector
from dt.common.calendar import IntradaySessionCalendar
from dt.common.config import EXECUTION_MODE_LOCKED, load_settings
from dt.common.schemas import SPECIALIST_ORDER
from dt.orchestrator.cycle import DayTraderEnsemble
from dt.training.dataset import build_causal_intraday_cache
from dt.training.evaluator import evaluate_exp030_oos_and_cpcv
from dt.training.rl_trainer import GraphormerRlHyperparams, train_graphormer_dual_gpu
from dt.training.specialist_trainer import (
    SpecialistTrainHyperparams,
    train_all_specialists_dual_gpu,
)


def _make_synthetic_option_b_inputs(
    start_date: str,
    end_date: str,
    sp500_dir: Path,
    *,
    seed: int = 11,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, Any], list[datetime]]:
    """Create multi-session synthetic ETF, Yahoo, 500-stock, and PIT public.* tables."""
    settings = load_settings()
    cal = IntradaySessionCalendar()
    rng = np.random.default_rng(seed)

    cur = pd.Timestamp(start_date).date()
    end_d = pd.Timestamp(end_date).date()
    closes_utc: list[datetime] = []
    while cur <= end_d:
        if cal.is_session(cur):
            fb = cal.flat_by_utc(cur)
            # Subsample to 20 bars per session for fast test execution while keeping real XNYS dates
            day_bars = [t for t in cal.session_1m_closes_utc(cur) if t <= fb]
            closes_utc.extend(day_bars[:19] + [fb])
        cur += timedelta(days=1)

    n = len(closes_utc)
    all_etfs = list(
        dict.fromkeys(
            [
                *settings.data.exp030_backfill.core_etfs,
                *settings.data.exp030_backfill.sector_etfs,
            ]
        )
    )
    etf_dfs: dict[str, pd.DataFrame] = {}
    for sym in all_etfs:
        base = 550.0 if sym == "SPY" else 100.0
        px = base * np.exp(np.cumsum(rng.normal(0.0, 0.0004, size=n)))
        etf_dfs[sym] = pd.DataFrame(
            {
                "ticker": sym,
                "ts": [t - timedelta(minutes=1) for t in closes_utc],
                "released_at": closes_utc,
                "open": px * 0.9999,
                "high": px * 1.0004,
                "low": px * 0.9996,
                "close": px,
                "volume": rng.uniform(5000.0, 50000.0, size=n),
                "vwap": px,
                "trade_count": rng.integers(50, 400, size=n),
                "source": "alpaca_sip",
            }
        )

    yahoo_dfs = {
        "ES=F": pd.DataFrame(
            {
                "symbol": "ES=F",
                "ts": [t - timedelta(minutes=1) for t in closes_utc[-40:]],
                "released_at": closes_utc[-40:],
                "open": etf_dfs["SPY"]["close"].to_numpy()[-40:] * 10.0,
                "high": etf_dfs["SPY"]["high"].to_numpy()[-40:] * 10.0,
                "low": etf_dfs["SPY"]["low"].to_numpy()[-40:] * 10.0,
                "close": etf_dfs["SPY"]["close"].to_numpy()[-40:] * 10.0 + 2.5,
                "volume": 2000.0,
                "vwap": etf_dfs["SPY"]["close"].to_numpy()[-40:] * 10.0,
                "source": "yahoo_1m",
                "is_roll_adjusted": False,
            }
        )
    }

    # Write a 6-stock 2026 Parquet shard
    sp500_dir.mkdir(parents=True, exist_ok=True)
    sp_rows = []
    stock_syms = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL"]
    for sk in stock_syms:
        spx = 200.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0006, size=n)))
        for i, t in enumerate(closes_utc):
            sp_rows.append(
                {
                    "ticker": sk,
                    "ts": t - timedelta(minutes=1),
                    "released_at": t,
                    "open": float(spx[i] * 0.9998),
                    "high": float(spx[i] * 1.0005),
                    "low": float(spx[i] * 0.9995),
                    "close": float(spx[i]),
                    "volume": float(10000 + 100 * i),
                    "vwap": float(spx[i]),
                    "trade_count": 120,
                    "source": "alpaca_sip",
                }
            )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(sp_rows), preserve_index=False),
        sp500_dir / "batch_000.parquet",
        compression="zstd",
    )

    t_mid = closes_utc[len(closes_utc) // 2]
    t_late = closes_utc[-5]
    pm_tables: dict[str, Any] = {
        "regime": [
            (closes_utc[0].timestamp() - 3600.0, 0.60, 0.30, 0.10, 0.15),
            (t_late.timestamp(), 0.10, 0.20, 0.70, 0.85),
        ],
        "raw_macro": {
            "VIXCLS": [
                (closes_utc[0].timestamp() - 7200.0, 15.5),
                (t_late.timestamp(), 32.0),
            ]
        },
        "articles": [
            (
                1,
                closes_utc[5] - timedelta(minutes=2),
                "edgar_8k",
                "Company beats guidance and raises buyback",
                ["AAPL", "SPY"],
                t_late,  # future scored_at -> digest MUST NOT leak into bar 5!
                0.95,
                t_late,
                0.90,
                "earnings",
                ["guidance", "buyback"],
                ["AAPL"],
            ),
            (
                2,
                t_mid - timedelta(minutes=3),
                "cnbc_markets",
                "FOMC holds policy steady",
                ["SPY"],
                t_mid - timedelta(minutes=1),
                0.92,
                t_mid - timedelta(minutes=1),
                0.25,
                "macro",
                ["fomc", "rates"],
                ["SPY"],
            ),
        ],
        "spx_membership": [
            (closes_utc[0] - timedelta(days=5), closes_utc[0] - timedelta(days=4), sk)
            for sk in stock_syms
        ],
        "meta_scores": [
            ("AAPL", closes_utc[0] - timedelta(hours=4), 1.25, 0.80, 0.10),
        ],
    }
    return etf_dfs, yahoo_dfs, pm_tables, closes_utc


def test_alpaca_sip_collector_adjustment_all_and_429_retry_after() -> None:
    now_utc = datetime(2026, 5, 12, 15, 0, tzinfo=UTC)
    calls = {"n": 0}
    seen_adj: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        seen_adj.append(req.url.params.get("adjustment", ""))
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"message": "rate"})
        return httpx.Response(
            200,
            json={
                "bars": {
                    "SPY": [
                        {
                            "t": "2026-05-12T14:30:00Z",
                            "o": 580.0,
                            "h": 580.5,
                            "l": 579.9,
                            "c": 580.2,
                            "v": 25000,
                            "vw": 580.1,
                            "n": 210,
                        }
                    ]
                },
                "next_page_token": None,
            },
        )

    with AlpacaSipCollector(transport=httpx.MockTransport(handler)) as col:
        df = col.fetch_bars_1m(
            ["SPY"],
            start_utc=datetime(2026, 5, 12, 14, 30, tzinfo=UTC),
            end_utc=now_utc,
            now_utc=now_utc,
            adjustment="all",
            max_rps=1.25,
        )

    assert calls["n"] == 2
    assert seen_adj == ["all", "all"]
    assert len(df) == 1
    assert df["released_at"].iloc[0] - df["ts"].iloc[0] == pd.Timedelta(minutes=1)


def test_dataset_builder_future_perturbation_has_zero_lookahead(tmp_path: Path) -> None:
    """Mutating bars, 500-stock prices, macro, regime, and scored_at>T digests after T changes 0."""
    sp_dir_a = tmp_path / "sp_a"
    etf_a, yah_a, pm_a, closes_utc = _make_synthetic_option_b_inputs(
        "2026-09-24", "2026-10-06", sp_dir_a, seed=21
    )
    cache_a = build_causal_intraday_cache(
        tmp_path / "cache_a",
        start_date="2026-09-24",
        end_date="2026-10-06",
        etf_bars_override=etf_a,
        yahoo_bars_override=yah_a,
        sp500_2026_dir_override=sp_dir_a,
        pm_tables_override=pm_a,
        force_rebuild=True,
    )

    # Cutoff strictly inside the timeline
    t_cut_ts = float(cache_a.t0_epoch_s[len(cache_a.t0_epoch_s) // 2])
    prefix_idx = np.flatnonzero(cache_a.t0_epoch_s <= t_cut_ts)
    assert len(prefix_idx) >= 20

    # Wildly mutate everything with released_at > t_cut_ts AND mutate digest fields on article #1
    # whose article.released_at <= t_cut_ts BUT digest.scored_at > t_cut_ts!
    sp_dir_b = tmp_path / "sp_b"
    etf_b, yah_b, pm_b, _ = _make_synthetic_option_b_inputs(
        "2026-09-24", "2026-10-06", sp_dir_b, seed=21
    )
    t_cut_dt = datetime.fromtimestamp(t_cut_ts, tz=UTC)

    for sym, df in etf_b.items():
        fut = pd.to_datetime(df["released_at"], utc=True) > t_cut_dt
        df.loc[fut, ["open", "high", "low", "close", "vwap"]] *= 7.5
        df.loc[fut, "volume"] *= 50.0
        etf_b[sym] = df

    sp_df = pq.read_table(sp_dir_b / "batch_000.parquet").to_pandas()
    fut_sp = pd.to_datetime(sp_df["released_at"], utc=True) > t_cut_dt
    sp_df.loc[fut_sp, ["open", "high", "low", "close"]] *= 12.0
    pq.write_table(
        pa.Table.from_pandas(sp_df, preserve_index=False),
        sp_dir_b / "batch_000.parquet",
        compression="zstd",
    )

    # Mutate future regime, future VIXCLS, add a future article, AND change future-scored digest #1!
    pm_b["regime"][1] = (pm_b["regime"][1][0], 0.99, 0.0, 0.01, -5.0)
    pm_b["raw_macro"]["VIXCLS"][1] = (pm_b["raw_macro"]["VIXCLS"][1][0], 89.0)
    art0 = list(pm_b["articles"][0])
    art0[8] = -0.99  # flip future-scored LLM sentiment -> MUST NOT leak into prefix!
    art0[10] = ["bankruptcy", "fraud"]
    pm_b["articles"][0] = tuple(art0)
    pm_b["articles"].append(
        (
            99,
            t_cut_dt + timedelta(minutes=1),
            "edgar_8k",
            "Massive future shock",
            ["SPY"],
            t_cut_dt + timedelta(minutes=2),
            1.0,
            t_cut_dt + timedelta(minutes=2),
            -1.0,
            "shock",
            ["crash"],
            ["SPY"],
        )
    )

    cache_b = build_causal_intraday_cache(
        tmp_path / "cache_b",
        start_date="2026-09-24",
        end_date="2026-10-06",
        etf_bars_override=etf_b,
        yahoo_bars_override=yah_b,
        sp500_2026_dir_override=sp_dir_b,
        pm_tables_override=pm_b,
        force_rebuild=True,
    )

    np.testing.assert_allclose(
        cache_a.master_feats[prefix_idx], cache_b.master_feats[prefix_idx], atol=1e-6
    )
    np.testing.assert_allclose(
        cache_a.macro_states[prefix_idx], cache_b.macro_states[prefix_idx], atol=1e-6
    )
    np.testing.assert_allclose(
        cache_a.bid_walls[prefix_idx], cache_b.bid_walls[prefix_idx], atol=1e-6
    )
    np.testing.assert_allclose(
        cache_a.ask_walls[prefix_idx], cache_b.ask_walls[prefix_idx], atol=1e-6
    )
    np.testing.assert_allclose(
        cache_a.lob_frames[prefix_idx], cache_b.lob_frames[prefix_idx], atol=1e-6
    )
    np.testing.assert_array_equal(
        cache_a.bar_event_types[prefix_idx], cache_b.bar_event_types[prefix_idx]
    )
    np.testing.assert_allclose(
        cache_a.slow_stats[prefix_idx], cache_b.slow_stats[prefix_idx], atol=1e-6
    )

    _, embs_a, lags_a, mask_a = cache_a.get_cgcma_batch(prefix_idx)
    _, embs_b, lags_b, mask_b = cache_b.get_cgcma_batch(prefix_idx)
    np.testing.assert_array_equal(mask_a, mask_b)
    np.testing.assert_allclose(lags_a, lags_b, atol=1e-5)
    np.testing.assert_allclose(embs_a, embs_b, atol=1e-6)

    p_a, w_a, pr_a, mk_a = cache_a.get_deltalag_batch(prefix_idx[-4:])
    p_b, w_b, pr_b, mk_b = cache_b.get_deltalag_batch(prefix_idx[-4:])
    np.testing.assert_array_equal(mk_a, mk_b)
    np.testing.assert_allclose(p_a, p_b, atol=1e-4)
    np.testing.assert_allclose(w_a, w_b, atol=1e-6)
    np.testing.assert_allclose(pr_a, pr_b, atol=1e-4)


def test_end_to_end_specialists_oof_rl_and_oos_evaluator(tmp_path: Path) -> None:
    """Verify purged OOF specialist trainer -> Graphormer RL -> OOS CPCV/DSR/RAS & bundle load."""
    sp_dir = tmp_path / "sp500"
    # Span mid-Sep 2026 (dev <= 2026-09-30) through mid-Oct 2026 (OOS >= 2026-10-01, >= 6 OOS days)
    etfs, yahoos, pm_tbls, _ = _make_synthetic_option_b_inputs(
        "2026-09-14", "2026-10-12", sp_dir, seed=33
    )
    cache = build_causal_intraday_cache(
        tmp_path / "cache",
        start_date="2026-09-14",
        end_date="2026-10-12",
        etf_bars_override=etfs,
        yahoo_bars_override=yahoos,
        sp500_2026_dir_override=sp_dir,
        pm_tables_override=pm_tbls,
        force_rebuild=True,
    )

    bundle_dir = tmp_path / "bundle_exp030"
    sp_hp = SpecialistTrainHyperparams(
        epochs_per_fold=1,
        full_dev_epochs=1,
        batch_size=32,
        deltalag_2026_batch_size=16,
        max_train_samples_per_epoch=128,
        oof_warmup_sessions=3,
        sundial_eval_paths=8,
    )
    sp_res = train_all_specialists_dual_gpu(
        cache,
        output_dir=bundle_dir / "specialists",
        hparams=sp_hp,
        use_multiprocessing=False,
    )
    assert set(sp_res["specialists"].keys()) == set(SPECIALIST_ORDER)
    assert sp_res["n_oof_bars"] > 0
    assert sp_res["n_oos_bars"] > 0

    rl_hp = GraphormerRlHyperparams(
        iql_sessions=6,
        iql_epochs=1,
        iql_batch_size=16,
        ppo_iterations=2,
        ppo_sessions_per_iter=2,
        ppo_minibatch_size=16,
        val_eval_every=1,
        symbol="SPY",
    )
    rl_res = train_graphormer_dual_gpu(
        cache,
        bundle_dir=bundle_dir,
        hparams=rl_hp,
        use_multiprocessing=False,
    )
    assert (bundle_dir / "graphormer.pt").exists()
    assert (bundle_dir / "scod_gate.npz").exists()
    assert rl_res["selected_winner_seed"] in (42, 137)

    # Verify DayTraderEnsemble loads full bundle cleanly with paper lock intact
    ens = DayTraderEnsemble(device="cpu", connect_alpaca=False, checkpoint_dir=bundle_dir)
    assert ens.executor.scod_gate.is_fitted
    assert ens.executor.paper_lock.execution_mode == EXECUTION_MODE_LOCKED

    report = evaluate_exp030_oos_and_cpcv(
        cache,
        bundle_dir=bundle_dir,
        promote_if_retained=False,
        active_dir=tmp_path / "active",
    )
    assert report["verdict"] in ("RETAIN", "REJECT", "INCONCLUSIVE")
    assert report["oos_1x_costs"]["flatten_compliance_pct"] == 100.0
    assert report["oos_2x_costs"]["flatten_compliance_pct"] == 100.0
    assert report["oos_3x_costs"]["flatten_compliance_pct"] == 100.0
    assert report["panel_cpcv"]["n_splits"] == 15
    assert 0.0 <= report["panel_cpcv"]["pbo"] <= 1.0
    assert 0.0 <= report["dsr"]["dsr_probability"] <= 1.0
    assert np.isfinite(report["ras"]["haircut_per_bar"])
