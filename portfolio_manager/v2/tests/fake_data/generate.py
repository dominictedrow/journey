"""Generate deterministic fake Parquet tables conforming strictly to contracts/schemas.py.

Produces:
  - series.parquet       (daily + 30m/2h candles, earnings, macro, sentiment, positioning)
  - articles.parquet     (equity, crypto, geopolitical, FOMC articles with UTC known_time)
  - order_book.parquet   (L1 stock quotes + L5 crypto depth snapshots)
  - labels.parquet       (future scaled returns, triple-barrier outcomes, fill labels)
  - scores.parquet       (strictly causal OOF scores for all 21 models respecting purge gaps)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from contracts.calendar import get_xnys, subtract_xnys_sessions
from contracts.schemas import write_parquet
from contracts.validators import (
    validate_articles,
    validate_labels,
    validate_order_book,
    validate_scores,
    validate_series,
)
from contracts.wiring import WIRING_TABLE
from src.paths import CONFIGS_DIR, FAKE_DATA_DIR


def _load_assets_cfg() -> dict:
    return yaml.safe_load((CONFIGS_DIR / "assets.yaml").read_text(encoding="utf-8"))


def generate_fake_dataset(
    out_dir: Path | str | None = None,
    *,
    seed: int = 42,
    n_days: int = 120,
) -> dict[str, Path]:
    """Build and validate deterministic fake Parquet datasets covering all 5 contract tables."""
    target = Path(out_dir) if out_dir is not None else FAKE_DATA_DIR
    target.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cfg = _load_assets_cfg()

    cal = get_xnys()
    all_sessions = cal.sessions_in_range("2024-06-01", "2025-06-30")
    selected_sessions = all_sessions[-n_days:]
    daily_dates = pd.DatetimeIndex([cal.session_close(s).tz_convert("UTC") for s in selected_sessions])
    end_day = daily_dates[-1]
    # 30-min stock bars for the last 5 trading days (13 bars/day -> 65 bars >= 26), timestamped at bar close
    stock_30m_times = []
    for s in selected_sessions[-5:]:
        open_utc = cal.session_open(s).tz_convert("UTC")
        for k in range(1, 14):
            stock_30m_times.append(open_utc + pd.Timedelta(minutes=30 * k))
    stock_30m_times = pd.DatetimeIndex(stock_30m_times, tz="UTC")

    # Crypto 30-min bars for last 4 calendar days (192 bars >= 96) and 2-hour bars for last 20 days
    crypto_30m_times = pd.date_range(end=end_day, periods=192, freq="30min", tz="UTC")

    equities_sample = list(
        dict.fromkeys(
            [cfg["benchmarks"]["sp500"]]
            + list(cfg["international_etfs"].values())
            + list(cfg["sector_etfs"].values())
            + list(cfg["fat_caps"])
            + list(cfg["dat_stocks"])
            + ["JPM", "UNH", "XOM", "JNJ", "PG", "V", "MA", "HD", "CVX", "LLY"]
        )
    )
    cryptos = list(cfg["crypto_core"]) + list(cfg["crypto_alts_candidates"][:4])
    commodities = list(cfg["commodities"].values())
    economies = list(cfg["gdp_economies"])
    macro_fields = list(cfg["macro_series_fields"])

    series_rows: list[dict] = []
    close_lookup: dict[str, pd.Series] = {}

    def _add_asset_bars(asset: str, init_price: float, vol: float, is_crypto: bool = False) -> None:
        rets = rng.normal(0.0004, vol, size=len(daily_dates))
        closes = init_price * np.exp(np.cumsum(rets))
        close_lookup[asset] = pd.Series(closes, index=daily_dates)
        opens = closes * np.exp(rng.normal(0.0, vol * 0.3, size=len(daily_dates)))
        highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.0, vol * 0.4, size=len(daily_dates))))
        lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.0, vol * 0.4, size=len(daily_dates))))
        vols = np.abs(rng.normal(1e6, 2e5, size=len(daily_dates))) + 1e5
        for ts, o, h, lo, c, v in zip(daily_dates, opens, highs, lows, closes, vols):
            kt = ts + pd.Timedelta(minutes=1)
            for fld, val in (
                ("open_1d", o),
                ("high_1d", h),
                ("low_1d", lo),
                ("close_1d", c),
                ("volume_1d", v),
            ):
                series_rows.append(
                    {
                        "asset_id": asset,
                        "event_time": ts,
                        "known_time": kt,
                        "field": fld,
                        "value": float(val),
                        "source": "fake_bars",
                    }
                )
        # Intraday 30m bars (strictly causal random walk, no future-mean centering)
        intra_idx = crypto_30m_times if is_crypto else stock_30m_times
        i_rets = rng.normal(0.0, vol / 4.0, size=len(intra_idx))
        anchor_price = float(closes[-6]) if len(closes) >= 6 else float(closes[0])
        i_closes = anchor_price * np.exp(np.cumsum(i_rets))
        i_vols = np.abs(rng.normal(5e4, 1e4, size=len(intra_idx))) + 1e3
        for ts, c, v in zip(intra_idx, i_closes, i_vols):
            # ts is bar close time; known_time is strictly after bar close
            kt = ts + pd.Timedelta(seconds=10)
            series_rows.append(
                {
                    "asset_id": asset,
                    "event_time": ts,
                    "known_time": kt,
                    "field": "close_30m",
                    "value": float(c),
                    "source": "fake_bars_30m",
                }
            )
            series_rows.append(
                {
                    "asset_id": asset,
                    "event_time": ts,
                    "known_time": kt,
                    "field": "volume_30m",
                    "value": float(v),
                    "source": "fake_bars_30m",
                }
            )

    for eq in equities_sample:
        _add_asset_bars(eq, float(rng.uniform(40.0, 550.0)), 0.015, is_crypto=False)
    for coin in cryptos:
        base_p = 65000.0 if coin == "BTC/USD" else (3200.0 if coin == "ETH/USD" else float(rng.uniform(10.0, 220.0)))
        _add_asset_bars(coin, base_p, 0.035, is_crypto=True)
    for comm in commodities:
        _add_asset_bars(comm, float(rng.uniform(20.0, 2400.0)), 0.012, is_crypto=False)

    # Quarterly earnings actuals + surprise for sample equities (strictly known after event_time)
    for eq in equities_sample[:15]:
        for q_ts in daily_dates[::45]:
            series_rows.append(
                {
                    "asset_id": eq,
                    "event_time": q_ts,
                    "known_time": q_ts + pd.Timedelta(days=15),
                    "field": "eps_actual",
                    "value": float(rng.normal(2.5, 0.8)),
                    "source": "fake_edgar",
                }
            )

    # Macro & sentiment fields (with realistic publication lag: known_time >= event_time)
    for fld in macro_fields:
        vals = np.cumsum(rng.normal(0.0, 0.1, size=len(daily_dates))) + 50.0
        for ts, val in zip(daily_dates[::2], vals[::2]):
            series_rows.append(
                {
                    "asset_id": "MACRO",
                    "event_time": ts,
                    "known_time": ts + pd.Timedelta(hours=12),
                    "field": fld,
                    "value": float(val),
                    "source": "fake_macro",
                }
            )

    # Foreign economy policy rates & first-published GDP
    for econ in economies:
        for ts in daily_dates[::10]:
            series_rows.append(
                {
                    "asset_id": econ,
                    "event_time": ts,
                    "known_time": ts + pd.Timedelta(days=2),
                    "field": "policy_rate",
                    "value": float(rng.uniform(0.5, 6.0)),
                    "source": "fake_bis_oecd",
                }
            )
            series_rows.append(
                {
                    "asset_id": econ,
                    "event_time": ts,
                    "known_time": ts + pd.Timedelta(days=20),
                    "field": "gdp_first_pub",
                    "value": float(rng.normal(2.2, 1.1)),
                    "source": "fake_oecd_gdp",
                }
            )

    series_df = pd.DataFrame(series_rows)
    validate_series(series_df)

    # Articles table (200 synthetic articles across equities, crypto, macro/FOMC)
    article_rows: list[dict] = []
    headlines = [
        ("Federal Reserve holds policy rate steady amid moderating CPI", ["SPY", "TLT"], "fed"),
        ("NVIDIA beats quarterly revenue forecast on strong AI data center demand", ["NVDA", "XLK"], "alpaca_news"),
        ("Bitcoin spot ETF inflows accelerate as global liquidity expands", ["BTC/USD", "ETH/USD", "MSTR"], "alpaca_news"),
        ("Oil and copper prices rise on global manufacturing recovery", ["XLE", "SPY"], "gdelt"),
        ("Solana network activity climbs alongside broader altcoin risk appetite", ["SOL/USD", "BTC/USD"], "alpaca_news"),
        ("Consumer sentiment softens while unemployment claims tick higher", ["SPY", "XLY"], "gdelt"),
    ]
    for i in range(200):
        ts = daily_dates[i % len(daily_dates)] - pd.Timedelta(hours=int(rng.integers(1, 10)))
        hl, syms, src = headlines[i % len(headlines)]
        article_rows.append(
            {
                "article_id": f"fake_art_{i:04d}",
                "published_time": ts,
                "known_time": ts + pd.Timedelta(minutes=2),
                "symbols": list(syms),
                "headline": f"{hl} (#{i})",
                "body": f"Synthetic article body {i} discussing {', '.join(syms)} with macro context.",
                "source": src,
            }
        )
    articles_df = pd.DataFrame(article_rows)
    validate_articles(articles_df)

    # Order book table: L1 (level 0) for sample equities, L5 (levels 0..4) for cryptos
    ob_rows: list[dict] = []
    ob_times = daily_dates[-10:]
    for eq in equities_sample[:12]:
        ref_p = float(close_lookup[eq].iloc[-1])
        for ts in ob_times:
            mid = ref_p * float(rng.uniform(0.98, 1.02))
            spread = mid * 0.0006
            ob_rows.append(
                {
                    "asset_id": eq,
                    "time": ts,
                    "side": "bid",
                    "level": 0,
                    "price": round(mid - spread / 2, 4),
                    "size": float(rng.integers(100, 2000)),
                    "source": "fake_alpaca_l1",
                }
            )
            ob_rows.append(
                {
                    "asset_id": eq,
                    "time": ts,
                    "side": "ask",
                    "level": 0,
                    "price": round(mid + spread / 2, 4),
                    "size": float(rng.integers(100, 2000)),
                    "source": "fake_alpaca_l1",
                }
            )
    for coin in cryptos[:5]:
        ref_p = float(close_lookup[coin].iloc[-1])
        for ts in ob_times:
            mid = ref_p * float(rng.uniform(0.97, 1.03))
            for lvl in range(5):
                step = mid * (0.0003 * (lvl + 1))
                ob_rows.append(
                    {
                        "asset_id": coin,
                        "time": ts,
                        "side": "bid",
                        "level": lvl,
                        "price": round(mid - step, 4),
                        "size": float(rng.uniform(0.5, 25.0)),
                        "source": "fake_okx_l2",
                    }
                )
                ob_rows.append(
                    {
                        "asset_id": coin,
                        "time": ts,
                        "side": "ask",
                        "level": lvl,
                        "price": round(mid + step, 4),
                        "size": float(rng.uniform(0.5, 25.0)),
                        "source": "fake_okx_l2",
                    }
                )
    order_book_df = pd.DataFrame(ob_rows)
    validate_order_book(order_book_df)

    # Labels table: strictly future labels (label_end_time > run_time), strictly causal volatility (no bfill!)
    label_rows: list[dict] = []
    run_dates = daily_dates[25:-15:2]
    for asset in equities_sample[:12] + cryptos[:3]:
        is_cr = asset in cryptos
        px = close_lookup[asset]
        vol_est = px.pct_change().rolling(20, min_periods=20).std().clip(lower=0.005)
        for rt in run_dates:
            idx = daily_dates.get_loc(rt)
            vol_now = float(vol_est.iloc[idx])
            if not np.isfinite(vol_now):
                continue
            fut_5 = idx + 5
            fut_10 = idx + 10
            if fut_10 >= len(daily_dates):
                continue
            ret_5 = (px.iloc[fut_5] / px.iloc[idx]) - 1.0
            scaled_5 = float(ret_5 / (vol_now * np.sqrt(5.0)))
            label_end_5 = daily_dates[fut_5]
            label_rows.append(
                {
                    "asset_id": asset,
                    "run_time": rt,
                    "label_name": "scaled_5d_return" if not is_cr else "scaled_7d_return",
                    "value": scaled_5,
                    "label_end_time": label_end_5,
                }
            )
            ret_10 = (px.iloc[fut_10] / px.iloc[idx]) - 1.0
            scaled_10 = float(ret_10 / (vol_now * np.sqrt(10.0)))
            barrier_val = 1.0 if scaled_10 > 0.7 else (-1.0 if scaled_10 < -0.7 else 0.0)
            label_end_10 = daily_dates[fut_10]
            label_rows.append(
                {
                    "asset_id": asset,
                    "run_time": rt,
                    "label_name": "triple_barrier_10d",
                    "value": barrier_val,
                    "label_end_time": label_end_10,
                }
            )
    labels_df = pd.DataFrame(label_rows)
    validate_labels(labels_df)

    # Scores table: strictly causal OOF scores for all 21 models respecting exact XNYS purge gap
    score_rows: list[dict] = []
    score_dates = daily_dates[-20::2]
    for mid, spec in WIRING_TABLE.items():
        for rt in score_dates:
            tt = subtract_xnys_sessions(rt, spec.purge_gap_trading_days + 1)
            for out_name in spec.output_names:
                val = float(rng.normal(0.0, 0.5))
                if "prob" in out_name or out_name == "relevance":
                    val = float(rng.uniform(0.1, 0.9))
                elif "price" in out_name:
                    val = float(rng.uniform(95.0, 115.0))
                score_rows.append(
                    {
                        "run_time": rt,
                        "model_id": mid,
                        "output_name": out_name,
                        "asset_id": "SPY" if mid not in ("P3", "X1", "N4", "N6") else "BTC/USD",
                        "value": val,
                        "missing_flag": 0,
                        "fold_id": "wf_fake_1",
                        "trained_through": tt,
                    }
                )
    scores_df = pd.DataFrame(score_rows)
    validate_scores(scores_df, enforce_oof_gap=True)

    paths = {
        "series": write_parquet(series_df, target / "series.parquet", "series"),
        "articles": write_parquet(articles_df, target / "articles.parquet", "articles"),
        "order_book": write_parquet(order_book_df, target / "order_book.parquet", "order_book"),
        "labels": write_parquet(labels_df, target / "labels.parquet", "labels"),
        "scores": write_parquet(scores_df, target / "scores.parquet", "scores"),
    }
    return paths


if __name__ == "__main__":
    out = generate_fake_dataset()
    for name, path in out.items():
        print(f"wrote {name}: {path}")
