"""Unit tests for Wave 1 Task M15: CatBoost baselines, benchmark comparators, and scoring tools."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from contracts.calendar import subtract_xnys_sessions
from contracts.folds import SealedPeriodError
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import WIRING_TABLE
from src.baselines import (
    TRACKER_IDS,
    AlwaysBothDeciderBaseline,
    CatBoostTrackerBaseline,
    EqualSizeBaseline,
    FixedVolExitBaseline,
    KeywordFilterBaseline,
    LexiconSentimentBaseline,
    MomentumRankerBaseline,
    aggregate_scores,
    build_tracker_baseline,
    build_tracker_dataset_from_tables,
    check_direction_accuracy_leak_alarm,
    classification_metrics,
    compute_fixed_vol_levels,
    compute_yearly_metrics,
    directional_accuracy,
    directional_accuracy_with_alarm,
    evaluate_keep_decision,
    extract_tracker_raw_inputs_from_series,
    featurize_tracker_inputs,
    grouped_ndcg_at_k,
    grouped_spearman_ic,
    load_scores,
    load_tracker_baseline_config,
    ndcg_at_k,
    regression_metrics,
    save_scores,
    score_tracker_predictions,
    spearman_rank_ic,
    train_all_catboost_trackers_real,
    train_catboost_tracker_real,
    train_catboost_tracker_smoke,
    validate_oof_scores,
    yearly_metrics_table,
)
from src.lock import DataGateLockedError
from tests.fake_data.loader import load_fake_tables


@pytest.fixture(scope="module")
def fake_tables() -> dict[str, pd.DataFrame]:
    return load_fake_tables()


def _make_synthetic_labels_for_assets(
    series_df: pd.DataFrame,
    assets: list[str],
    label_name: str,
    run_times: list[pd.Timestamp],
    *,
    seed: int = 123,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for aid in assets:
        for rt in run_times:
            rows.append(
                {
                    "asset_id": aid,
                    "run_time": rt,
                    "label_name": label_name,
                    "value": float(rng.normal(0.0, 0.8)),
                    "label_end_time": rt + pd.Timedelta(days=7),
                }
            )
    df = pd.DataFrame(rows)
    df["run_time"] = pd.to_datetime(df["run_time"], utc=True).astype("datetime64[ns, UTC]")
    df["label_end_time"] = pd.to_datetime(df["label_end_time"], utc=True).astype("datetime64[ns, UTC]")
    return df


def _make_unsigned_gate(tmp_path: Path) -> Path:
    gate = tmp_path / "data_gate.json"
    gate.write_text('{"signed_by": "", "signed_date": "", "datasets": {}}', encoding="utf-8")
    return gate


# ---------------------------------------------------------------------------
# 1. CatBoost tracker baselines (P1..P5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_id", TRACKER_IDS)
def test_tracker_wiring_keys_exact_match(
    fake_tables: dict[str, pd.DataFrame],
    model_id: str,
) -> None:
    series = fake_tables["series"]
    rt = pd.Timestamp(series["event_time"].max()).tz_convert("UTC")
    cfg = load_tracker_baseline_config(model_id)
    raw = extract_tracker_raw_inputs_from_series(model_id, series, rt, cfg)
    assert set(raw.keys()) == set(WIRING_TABLE[model_id].raw_inputs)

    # Extra unpermitted raw key MUST fail wiring validation
    bad_raw = {**raw, "forbidden_extra_input": pd.DataFrame()}
    with pytest.raises(ValueError, match="Wiring violation"):
        featurize_tracker_inputs(model_id, run_time=rt, raw_inputs=bad_raw, score_inputs=None, config=cfg)

    # Extra unpermitted upstream score key MUST fail wiring validation
    with pytest.raises(ValueError, match="Wiring violation"):
        featurize_tracker_inputs(
            model_id,
            run_time=rt,
            raw_inputs=raw,
            score_inputs={"O4": pd.DataFrame()},
            config=cfg,
        )


def test_tracker_data_gate_lock_blocks_real_training(
    fake_tables: dict[str, pd.DataFrame],
    tmp_path: Path,
) -> None:
    gate = _make_unsigned_gate(tmp_path)
    model = build_tracker_baseline("P1")
    with pytest.raises(DataGateLockedError):
        model.fit({"X": pd.DataFrame({"a": [1.0, 2.0]}), "y": np.array([0.1, 0.2])}, gate_path=gate)

    with pytest.raises(DataGateLockedError):
        train_catboost_tracker_real("P1", fake_tables["series"], fake_tables["labels"], gate_path=gate)

    with pytest.raises(DataGateLockedError):
        train_all_catboost_trackers_real(fake_tables["series"], fake_tables["labels"], gate_path=gate)


def test_tracker_cpu_only_enforcement() -> None:
    model = build_tracker_baseline("P1")
    with pytest.raises((DataGateLockedError, ValueError)):
        model._fit_impl({"X": pd.DataFrame({"a": [1.0, 2.0]}), "y": np.array([0.1, 0.2])}, device="cuda", smoke=True)


def test_tracker_memorizes_32_fake_examples() -> None:
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(32, 8)), columns=[f"feat_{i}" for i in range(8)])
    # Smooth nonlinear target with a couple of NaNs in features to verify missing handling during fit
    y = 1.5 * X["feat_0"].to_numpy() - 0.8 * X["feat_1"].to_numpy() ** 2 + 0.5 * X["feat_2"].to_numpy()
    X.iloc[3, 4] = np.nan
    X.iloc[11, 6] = np.nan

    model = build_tracker_baseline("P1")
    metrics = model.fit_smoke({"X": X, "y": y})
    baseline_rmse = float(np.std(y))
    assert metrics["train_r2"] > 0.90
    assert metrics["train_rmse"] < baseline_rmse * 0.35

    complexity = model.model_complexity_summary()
    assert complexity["backend"] == "catboost"
    assert complexity["tree_count"] > 0
    assert complexity["n_features"] == 8


@pytest.mark.parametrize("model_id", TRACKER_IDS)
def test_all_five_trackers_smoke_fit_predict_save_reload(
    fake_tables: dict[str, pd.DataFrame],
    tmp_path: Path,
    model_id: str,
) -> None:
    series = fake_tables["series"]
    labels = fake_tables["labels"]
    scores = fake_tables["scores"]
    cfg = load_tracker_baseline_config(model_id)

    if model_id in ("P4", "P5"):
        rts = sorted(pd.DatetimeIndex(labels["run_time"]).unique())[:16]
        use_labels = _make_synthetic_labels_for_assets(
            series,
            list(cfg["tracker"]["target_assets"]),
            str(cfg["tracker"]["label_name"]),
            list(rts),
        )
    else:
        use_labels = labels

    model, metrics = train_catboost_tracker_smoke(
        model_id,
        series,
        use_labels,
        scores_df=scores,
        max_samples=32,
        save_dir=tmp_path / model_id.lower(),
    )
    assert metrics["n_samples"] >= 1
    assert np.isfinite(metrics["train_rmse"])

    rt = pd.Timestamp(series["event_time"].max()).tz_convert("UTC")
    raw = extract_tracker_raw_inputs_from_series(model_id, series, rt, cfg)
    up_ids = WIRING_TABLE[model_id].upstream_scores
    score_inp = {uid: scores.loc[scores["model_id"] == uid].copy() for uid in up_ids} if up_ids else None
    valid_tt = subtract_xnys_sessions(rt, WIRING_TABLE[model_id].purge_gap_trading_days + 1)

    pred_before = model.predict(
        run_time=rt,
        score_inputs=score_inp,
        raw_inputs=raw,
        fold_id="wf_test_1",
        trained_through=valid_tt,
    )
    validate_scores(pred_before, enforce_oof_gap=True)
    assert set(pred_before["output_name"].unique()).issubset(set(WIRING_TABLE[model_id].output_names))
    assert np.isfinite(pred_before["value"].to_numpy()).all()

    if model_id == "P2":
        assert len(pred_before) == 9
    elif model_id == "P3":
        assert len(pred_before) == 1
    elif model_id == "P4":
        comm_rows = pred_before.loc[pred_before["output_name"] == "commodity_score"]
        mkt_rows = pred_before.loc[pred_before["output_name"] == "commodity_market_score"]
        assert len(comm_rows) == 6
        assert len(mkt_rows) == 1
        assert np.isclose(mkt_rows["value"].iloc[0], comm_rows["value"].mean(), atol=1e-12)
    elif model_id == "P5":
        assert len(pred_before) == 10
    elif model_id == "P1":
        assert len(pred_before) == 1

    # Save & reload must produce identical outputs
    reloaded = CatBoostTrackerBaseline.load(tmp_path / model_id.lower())
    pred_after = reloaded.predict(
        run_time=rt,
        score_inputs=score_inp,
        raw_inputs=raw,
        fold_id="wf_test_1",
        trained_through=valid_tt,
    )
    pd.testing.assert_frame_equal(
        pred_before.drop(columns=["trained_through"]),
        pred_after.drop(columns=["trained_through"]),
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )

    # Missing raw values + skipped upstream branches (missing_flag=1) must not crash
    empty_raw = {k: None for k in WIRING_TABLE[model_id].raw_inputs}
    skipped_scores = None
    if up_ids:
        skipped_scores = {}
        for uid in up_ids:
            sub = scores.loc[scores["model_id"] == uid].copy()
            sub["missing_flag"] = np.int8(1)
            sub["value"] = 99999.0  # must be ignored when missing_flag=1
            skipped_scores[uid] = sub

    pred_missing = reloaded.predict(
        run_time=rt,
        score_inputs=skipped_scores,
        raw_inputs=empty_raw,
        fold_id="live",
    )
    validate_scores(pred_missing, enforce_oof_gap=False)
    assert np.isfinite(pred_missing["value"].to_numpy()).all()
    assert (pred_missing["missing_flag"] == 1).all()


def test_tracker_strict_pit_and_first_published_revision(fake_tables: dict[str, pd.DataFrame]) -> None:
    series = fake_tables["series"].copy()
    rt = pd.Timestamp(series["event_time"].iloc[80]).tz_convert("UTC")
    cfg = load_tracker_baseline_config("P1")

    raw_clean = extract_tracker_raw_inputs_from_series("P1", series, rt, cfg)
    x_clean, _, _ = featurize_tracker_inputs("P1", run_time=rt, raw_inputs=raw_clean, config=cfg)

    # Inject extreme future row with known_time > rt and a later macro revision for an existing event_time
    future_row = series.loc[(series["asset_id"] == "SPY") & (series["field"] == "close_1d")].iloc[[0]].copy()
    future_row["event_time"] = rt
    future_row["known_time"] = rt + pd.Timedelta(seconds=1)
    future_row["value"] = 1e9

    macro_orig = series.loc[(series["asset_id"] == "MACRO") & (series["field"] == "us_10y_yield")].iloc[[0]].copy()
    macro_rev = macro_orig.copy()
    macro_rev["known_time"] = macro_orig["known_time"] + pd.Timedelta(hours=6)
    macro_rev["value"] = 999.0

    polluted = pd.concat([series, future_row, macro_rev], ignore_index=True)
    raw_polluted = extract_tracker_raw_inputs_from_series("P1", polluted, rt, cfg)
    x_polluted, _, _ = featurize_tracker_inputs("P1", run_time=rt, raw_inputs=raw_polluted, config=cfg)
    pd.testing.assert_frame_equal(x_clean, x_polluted, check_exact=True)


def test_tracker_degenerate_constant_target_and_all_nan_features() -> None:
    X_nan = pd.DataFrame({"a": [np.nan, np.nan, np.nan], "b": [np.nan, np.nan, np.nan]})
    y_const = np.array([0.25, 0.25, 0.25])
    model = build_tracker_baseline("P1")
    m = model.fit_smoke({"X": X_nan, "y": y_const})
    assert m["train_rmse"] == pytest.approx(0.0)
    preds = model.predict_matrix(X_nan)
    assert np.allclose(preds, 0.25)


# ---------------------------------------------------------------------------
# 2. All 6 PLAN.md benchmark comparators
# ---------------------------------------------------------------------------


def test_n1_keyword_filter_baseline(fake_tables: dict[str, pd.DataFrame]) -> None:
    baseline = KeywordFilterBaseline()
    rt = pd.Timestamp("2025-06-20T20:00:00Z")
    articles = pd.DataFrame(
        [
            {
                "article_id": "rel_hi",
                "published_time": rt - pd.Timedelta(hours=2),
                "known_time": rt - pd.Timedelta(hours=1),
                "symbols": ["SPY", "BTC/USD"],
                "headline": "Federal Reserve FOMC warns on CPI inflation and interest rate liquidity",
                "body": "Bitcoin ETF inflow surged after unemployment payroll report and GDP forecast.",
                "source": "fed",
            },
            {
                "article_id": "rel_lo",
                "published_time": rt - pd.Timedelta(hours=2),
                "known_time": rt - pd.Timedelta(hours=1),
                "symbols": [],
                "headline": "Local bakery introduces seasonal blueberry muffin recipe",
                "body": None,
                "source": "blog",
            },
            {
                "article_id": "future_art",
                "published_time": rt,
                "known_time": rt + pd.Timedelta(minutes=5),
                "symbols": ["SPY"],
                "headline": "Fed CPI GDP oil gold bitcoin rally",
                "body": "Future leak article.",
                "source": "fed",
            },
        ]
    )
    out = baseline.predict(run_time=rt, raw_inputs={"articles_since_last_run": articles})
    validate_scores(out, enforce_oof_gap=False)
    assert set(out["asset_id"]) == {"rel_hi", "rel_lo"}  # future article excluded
    hi = float(out.loc[out["asset_id"] == "rel_hi", "value"].iloc[0])
    lo = float(out.loc[out["asset_id"] == "rel_lo", "value"].iloc[0])
    assert 0.0 <= lo < hi <= 1.0

    # Saturating mode bounded strictly < 1
    sat = KeywordFilterBaseline({"method": "saturating", "norm_divisor": 5.0})
    assert 0.0 < sat.score_text("fed cpi inflation gdp oil") < 1.0

    # Works cleanly on fake_data articles and rejects bad wiring key
    out_fake = baseline.predict(
        run_time=pd.Timestamp(fake_tables["articles"]["known_time"].max()).tz_convert("UTC"),
        raw_inputs={"articles_since_last_run": fake_tables["articles"]},
    )
    assert len(out_fake) == len(fake_tables["articles"])
    with pytest.raises(ValueError, match="Wiring violation"):
        baseline.predict(run_time=rt, raw_inputs={"wrong_key": articles})


def test_n2_always_both_decider_baseline() -> None:
    decider = AlwaysBothDeciderBaseline()
    rt = pd.Timestamp("2025-06-20T20:00:00Z")
    out = decider.predict(run_time=rt, score_inputs={"N1": pd.DataFrame()}, raw_inputs={"filtered_articles": pd.DataFrame()})
    validate_scores(out, enforce_oof_gap=False)
    eq = float(out.loc[out["output_name"] == "trade_equities_prob", "value"].iloc[0])
    cr = float(out.loc[out["output_name"] == "trade_crypto_prob", "value"].iloc[0])
    assert eq == 1.0
    assert cr == 1.0
    assert (out["missing_flag"] == 0).all()


def test_n3_n6_lexicon_sentiment_baseline() -> None:
    rt = pd.Timestamp("2025-06-20T20:00:00Z")
    pos_art = pd.DataFrame(
        [
            {
                "article_id": "a1",
                "published_time": rt - pd.Timedelta(hours=2),
                "known_time": rt - pd.Timedelta(hours=1),
                "symbols": ["XLK", "SPY"],
                "headline": "Strong rally and record beats drive growth",
                "body": "Upgrade and bullish inflows continue.",
                "source": "alpaca_news",
            },
            {
                "article_id": "a2",
                "published_time": rt - pd.Timedelta(hours=2),
                "known_time": rt - pd.Timedelta(hours=1),
                "symbols": ["BTC/USD", "SOL/USD"],
                "headline": "Crash and selloff after weak miss and bearish outflow",
                "body": "Recession warning and losses trigger downgrade.",
                "source": "alpaca_news",
            },
        ]
    )
    n3 = LexiconSentimentBaseline("N3")
    # Weight strongly toward positive article a1
    out_pos = n3.predict(
        run_time=rt,
        score_inputs={"N1": {"a1": 1.0, "a2": 0.0}},
        raw_inputs={"equity_articles": pos_art},
    )
    assert float(out_pos["value"].iloc[0]) > 0.0

    # Weight strongly toward negative article a2
    out_neg = n3.predict(
        run_time=rt,
        score_inputs={"N1": {"a1": 0.0, "a2": 1.0}},
        raw_inputs={"equity_articles": pos_art},
    )
    assert float(out_neg["value"].iloc[0]) < 0.0

    # N2 disabled market -> value=0.0, missing_flag=1
    out_off = n3.predict(
        run_time=rt,
        score_inputs={"N2": {"trade_equities_prob": 0.0, "trade_crypto_prob": 1.0}},
        raw_inputs={"equity_articles": pos_art},
    )
    assert float(out_off["value"].iloc[0]) == 0.0
    assert int(out_off["missing_flag"].iloc[0]) == 1

    # N5 outputs 11 sector ETFs, N6 outputs 13 approved coins
    out_n5 = LexiconSentimentBaseline("N5").predict(run_time=rt, raw_inputs={"equity_articles": pos_art})
    out_n6 = LexiconSentimentBaseline("N6").predict(run_time=rt, raw_inputs={"crypto_articles": pos_art})
    assert len(out_n5) == 11
    assert len(out_n6) == 13
    validate_scores(out_n5, enforce_oof_gap=False)
    validate_scores(out_n6, enforce_oof_gap=False)


def test_f1_momentum_ranker_baseline() -> None:
    ranker = MomentumRankerBaseline({"lookback_days": 5})
    dates = pd.date_range("2025-05-01", periods=10, freq="D", tz="UTC")
    rows = []
    for i, ts in enumerate(dates):
        rows.append(
            {"asset_id": "UP", "event_time": ts, "known_time": ts, "field": "close_1d", "value": 100.0 + 5.0 * i, "source": "t"}
        )
        rows.append(
            {"asset_id": "DOWN", "event_time": ts, "known_time": ts, "field": "close_1d", "value": 100.0 - 4.0 * i, "source": "t"}
        )
    # Add future spike for DOWN strictly after rt
    rt = dates[7]
    rows.append(
        {"asset_id": "DOWN", "event_time": rt, "known_time": rt + pd.Timedelta(hours=1), "field": "close_1d", "value": 10000.0, "source": "t"}
    )
    series = pd.DataFrame(rows)

    out = ranker.predict(
        run_time=rt,
        raw_inputs={"asset_features": series},
        candidate_assets=["UP", "DOWN", "MISSING"],
    )
    validate_scores(out, enforce_oof_gap=False)
    up_val = float(out.loc[out["asset_id"] == "UP", "value"].iloc[0])
    down_val = float(out.loc[out["asset_id"] == "DOWN", "value"].iloc[0])
    miss_row = out.loc[out["asset_id"] == "MISSING"].iloc[0]
    assert up_val > 0.0 > down_val
    assert int(miss_row["missing_flag"]) == 1
    assert float(miss_row["value"]) == 0.0


def test_f2_equal_size_baseline_respects_rules() -> None:
    sizer = EqualSizeBaseline({"top_k_long": 3, "bottom_k_short": 3})
    ranks = {
        "AAPL": 0.9,
        "MSFT": 0.8,
        "HELD_EQ": 0.95,
        "BTC/USD": -0.9,  # bearish coin MUST NOT be shorted!
        "TSLA": -0.7,
        "AMD": -0.6,
        "HTB": -0.8,      # hard-to-borrow MUST NOT be shorted!
    }
    sizes = sizer.compute_equal_sizes(
        ranks,
        nav_usd=100_000.0,
        available_cash_usd=100_000.0,
        open_positions=["HELD_EQ"],
        easy_to_borrow={"TSLA": True, "AMD": True, "HTB": False},
    )
    assert sizes["HELD_EQ"] == 0.0
    assert sizes["BTC/USD"] == 0.0  # crypto long-only!
    assert sizes["HTB"] == 0.0      # ETB enforced!
    assert sizes["AAPL"] > 0.0 and np.isclose(sizes["AAPL"], sizes["MSFT"])
    assert sizes["TSLA"] < 0.0 and np.isclose(sizes["TSLA"], sizes["AMD"])
    # 3% single short NAV cap strictly enforced
    assert abs(sizes["TSLA"]) <= 100_000.0 * 0.03 + 1e-9
    assert abs(sizes["AMD"]) <= 100_000.0 * 0.03 + 1e-9

    # Below $2,000 minimum account equity -> NO shorts allowed
    small_sizes = sizer.compute_equal_sizes(ranks, nav_usd=1500.0, available_cash_usd=1500.0)
    assert all(v >= 0.0 for v in small_sizes.values())

    # End-to-end predict() emits SCORES_SCHEMA
    rt = pd.Timestamp("2025-06-20T20:00:00Z")
    out = sizer.predict(
        run_time=rt,
        score_inputs={"F1": ranks},
        raw_inputs={"cash": 50_000.0, "open_positions": {"HELD_EQ": 10_000.0}},
        easy_to_borrow={"TSLA": True, "AMD": True, "HTB": False},
    )
    validate_scores(out, enforce_oof_gap=False)
    assert set(out["output_name"]) == {"target_dollars"}


def test_o4_fixed_vol_exit_baseline() -> None:
    lvl_long = compute_fixed_vol_levels(100.0, 0.02, direction="long")
    assert lvl_long["entry_price"] == pytest.approx(100.0)
    assert lvl_long["take_profit_price"] == pytest.approx(105.6)
    assert lvl_long["stop_loss_price"] == pytest.approx(97.2)
    assert lvl_long["stop_loss_price"] < lvl_long["entry_price"] < lvl_long["take_profit_price"]

    lvl_short = compute_fixed_vol_levels(100.0, 0.02, direction="short")
    assert lvl_short["take_profit_price"] == pytest.approx(94.4)
    assert lvl_short["stop_loss_price"] == pytest.approx(102.8)
    assert lvl_short["take_profit_price"] < lvl_short["entry_price"] < lvl_short["stop_loss_price"]

    # Extreme vol stays positive and strictly ordered
    lvl_ext = compute_fixed_vol_levels(50.0, 0.90, direction="long", max_daily_vol=0.90)
    assert 0.0 < lvl_ext["stop_loss_price"] < lvl_ext["entry_price"] < lvl_ext["take_profit_price"]

    o4 = FixedVolExitBaseline()
    rt = pd.Timestamp("2025-06-20T20:00:00Z")
    # O4 takes ZERO raw inputs per Wiring Table
    with pytest.raises(ValueError, match="Wiring violation"):
        o4.predict(run_time=rt, raw_inputs={"asset_candles": pd.DataFrame()})

    out = o4.predict(
        run_time=rt,
        score_inputs={
            "O1": {"SPY": {"prob_bullish": 0.7, "prob_bearish": 0.2, "prob_neutral": 0.1}},
            "O2": {"SPY": {"optimal_limit_price": 200.0}},
            "O3": {"SPY": {"path_vol": 0.02}},
        },
        vol_is_daily=True,
    )
    validate_scores(out, enforce_oof_gap=False)
    vals = dict(zip(out["output_name"], out["value"]))
    assert vals["entry_price"] == pytest.approx(200.0)
    assert vals["take_profit_price"] == pytest.approx(200.0 * (1.0 + 2.8 * 0.02))
    assert vals["stop_loss_price"] == pytest.approx(200.0 * (1.0 - 1.4 * 0.02))
    assert (out["missing_flag"] == 0).all()

    # Missing upstream O1/O2/O3 sets missing_flag=1 and emits valid finite ordered levels
    out_miss = o4.predict(run_time=rt, score_inputs={}, assets=["BTC/USD"])
    assert (out_miss["missing_flag"] == 1).all()
    assert np.isfinite(out_miss["value"].to_numpy()).all()


# ---------------------------------------------------------------------------
# 3. Shared scoring, leak alarm, keep decision & OOF Parquet I/O
# ---------------------------------------------------------------------------


def test_metrics_and_leak_alarm() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8, 5.1])
    assert spearman_rank_ic(y_true, y_pred) == pytest.approx(1.0)
    assert np.isnan(spearman_rank_ic([1.0, 1.0], [1.0, 2.0]))

    reg = regression_metrics(y_true, y_pred)
    assert reg["mse"] == pytest.approx(reg["rmse"] ** 2)
    assert reg["r2"] == pytest.approx(0.989)
    assert reg["mae"] > 0.0

    cls = classification_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert 0.0 < cls["brier_score"] < 0.05
    assert 0.0 < cls["log_loss"] < 0.25

    assert ndcg_at_k([3.0, 2.0, 1.0, -1.0], [10.0, 5.0, 1.0, -2.0], k=4) == pytest.approx(1.0)
    assert ndcg_at_k([3.0, 2.0, 1.0, -1.0], [-2.0, 1.0, 5.0, 10.0], k=4) < 0.8

    # Grouped IC & NDCG
    df_grp = pd.DataFrame(
        {
            "run_time": pd.to_datetime(["2025-01-01"] * 3 + ["2025-01-03"] * 3, utc=True),
            "y_true": [1.0, 2.0, 3.0, -1.0, 0.0, 2.0],
            "y_pred": [0.1, 0.2, 0.3, -0.5, 0.1, 0.9],
        }
    )
    ic_ser, ic_sum = grouped_spearman_ic(df_grp)
    assert len(ic_ser) == 2
    assert ic_sum["mean_run_ic"] == pytest.approx(1.0)
    ndcg_ser, mean_ndcg = grouped_ndcg_at_k(df_grp, k=3)
    assert len(ndcg_ser) == 2
    assert mean_ndcg == pytest.approx(1.0)

    # Automatic >60% 5-day direction accuracy leak alarm
    assert check_direction_accuracy_leak_alarm(0.60, threshold=0.60, horizon_days=5) is False
    assert check_direction_accuracy_leak_alarm(0.601, threshold=0.60, horizon_days=5) is True
    assert check_direction_accuracy_leak_alarm(0.65, threshold=0.60, horizon_days=7) is True
    assert check_direction_accuracy_leak_alarm(0.65, threshold=0.60, horizon_days=20) is False

    yt_dir = np.array([1, 1, 1, 1, 1, 1, 1, -1, -1, -1], dtype=float)
    yp_dir = np.array([1, 1, 1, 1, 1, 1, -1, -1, 1, 1], dtype=float)  # 7/10 = 70%
    assert directional_accuracy(yt_dir, yp_dir) == pytest.approx(0.70)
    info = directional_accuracy_with_alarm(yt_dir, yp_dir, horizon_days=5)
    assert info["leak_alarm"] is True


def test_yearly_metrics_and_keep_decision() -> None:
    df = pd.DataFrame(
        {
            "run_time": pd.to_datetime(
                ["2022-03-01", "2022-06-01", "2023-03-01", "2023-06-01", "2024-03-01", "2024-06-01"],
                utc=True,
            ),
            "y_true": [1.0, -1.0, 2.0, -2.0, 1.5, -1.5],
            "y_pred": [0.5, -0.5, 1.0, -1.0, 0.8, 0.5],
        }
    )
    by_year = compute_yearly_metrics(df, horizon_days=5)
    assert sorted(by_year.keys()) == [2022, 2023, 2024]
    tbl = yearly_metrics_table(by_year)
    assert list(tbl["year"]) == [2022, 2023, 2024]
    # 2022 and 2023 have 100% direction accuracy (> 0.60) -> leak alarm triggered!
    assert by_year[2022]["leak_alarm"] is True
    assert by_year[2024]["leak_alarm"] is False

    # Case A: Model wins 2/3 years, no leak alarm -> KEEP
    m_good = {
        2022: {"rmse": 0.80, "direction_accuracy": 0.55},
        2023: {"rmse": 0.90, "direction_accuracy": 0.56},
        2024: {"rmse": 1.10, "direction_accuracy": 0.52},
    }
    b_ref = {
        2022: {"rmse": 1.00, "direction_accuracy": 0.51},
        2023: {"rmse": 1.00, "direction_accuracy": 0.51},
        2024: {"rmse": 1.00, "direction_accuracy": 0.51},
    }
    dec_keep = evaluate_keep_decision(m_good, b_ref, primary_metric="rmse")
    assert dec_keep["decision"] == "KEEP"
    assert dec_keep["leak_alarm"] is False
    assert dec_keep["years_model_won"] == 2
    assert dec_keep["years_compared"] == 3

    # Case B: Model wins only 1/3 years -> FALLBACK_TO_BASELINE
    m_bad = {
        2022: {"rmse": 0.80, "direction_accuracy": 0.54},
        2023: {"rmse": 1.20, "direction_accuracy": 0.50},
        2024: {"rmse": 1.15, "direction_accuracy": 0.51},
    }
    dec_fb = evaluate_keep_decision(m_bad, b_ref, primary_metric="rmse")
    assert dec_fb["decision"] == "FALLBACK_TO_BASELINE"
    assert dec_fb["leak_alarm"] is False
    assert dec_fb["years_model_won"] == 1

    # Case C: Model wins 3/3 years, BUT 5-day dir acc = 0.63 > 0.60 -> FALLBACK_TO_BASELINE + LEAK_ALARM!
    m_leak = {
        2022: {"rmse": 0.50, "direction_accuracy": 0.55},
        2023: {"rmse": 0.50, "direction_accuracy": 0.63},
        2024: {"rmse": 0.50, "direction_accuracy": 0.54},
    }
    dec_leak = evaluate_keep_decision(m_leak, b_ref, primary_metric="rmse", horizon_days=5)
    assert dec_leak["decision"] == "FALLBACK_TO_BASELINE"
    assert dec_leak["beats_baseline_majority"] is True
    assert dec_leak["leak_alarm"] is True
    assert dec_leak["leak_alarm_years"] == [2023]

    # Case D: Higher-is-better tie handling
    m_tie = {
        2022: {"spearman_ic": 0.10, "direction_accuracy": 0.54},
        2023: {"spearman_ic": 0.02, "direction_accuracy": 0.52},
    }
    b_tie = {
        2022: {"spearman_ic": 0.05, "direction_accuracy": 0.50},
        2023: {"spearman_ic": 0.05, "direction_accuracy": 0.50},
    }
    assert evaluate_keep_decision(m_tie, b_tie, primary_metric="spearman_ic", strict_majority=True)["decision"] == "FALLBACK_TO_BASELINE"
    assert evaluate_keep_decision(m_tie, b_tie, primary_metric="spearman_ic", strict_majority=False)["decision"] == "KEEP"


def test_oof_score_validation_and_parquet_io(
    fake_tables: dict[str, pd.DataFrame],
    tmp_path: Path,
) -> None:
    scores = fake_tables["scores"]
    p1 = scores.loc[scores["model_id"] == "P1"].copy()
    p2 = scores.loc[scores["model_id"] == "P2"].copy()

    p1_path = save_scores(p1, tmp_path / "p1_scores.parquet", enforce_oof_gap=True)
    p2_path = save_scores(p2, tmp_path / "p2_scores.parquet", enforce_oof_gap=True)

    loaded_p1 = load_scores(p1_path, enforce_oof_gap=True)
    assert len(loaded_p1) == len(p1)
    assert str(loaded_p1["run_time"].dtype) == "datetime64[ns, UTC]"

    agg_path = tmp_path / "agg_scores.parquet"
    agg = aggregate_scores([p1_path, p2_path], out_path=agg_path, enforce_oof_gap=True)
    assert set(agg["model_id"].unique()) == {"P1", "P2"}
    assert len(agg) == len(p1) + len(p2)

    # Duplicate keys rejected
    with pytest.raises(ContractViolationError, match="Duplicate score keys"):
        validate_oof_scores(pd.concat([p1, p1], ignore_index=True), enforce_oof_gap=True)

    # Purge gap violation rejected
    bad_gap = p1.copy()
    bad_gap["trained_through"] = bad_gap["run_time"] - pd.Timedelta(days=1)
    with pytest.raises(ContractViolationError, match="purge gap"):
        save_scores(bad_gap, tmp_path / "bad_gap.parquet", enforce_oof_gap=True)

    # Live fold_id rejected when allow_live=False
    bad_live = p1.copy()
    bad_live["fold_id"] = "live"
    with pytest.raises(ContractViolationError, match="live"):
        validate_oof_scores(bad_live, enforce_oof_gap=True, allow_live=False)

    # Sealed test period lock enforced
    with pytest.raises(SealedPeriodError):
        validate_oof_scores(p1, enforce_oof_gap=True, sealed_start=p1["run_time"].min())


def test_end_to_end_score_tracker_predictions(fake_tables: dict[str, pd.DataFrame]) -> None:
    series = fake_tables["series"]
    labels = fake_tables["labels"]
    cfg = load_tracker_baseline_config("P1")
    ds = build_tracker_dataset_from_tables("P1", series, labels, config=cfg, max_samples=20)
    model = build_tracker_baseline("P1")
    model.fit_smoke(ds)

    pred_frames = []
    for rt in ds["run_times"][:6]:
        raw = extract_tracker_raw_inputs_from_series("P1", series, rt, cfg)
        tt = subtract_xnys_sessions(rt, 11)
        pred_frames.append(model.predict(run_time=rt, score_inputs=None, raw_inputs=raw, fold_id="wf_fake_1", trained_through=tt))
    all_preds = pd.concat(pred_frames, ignore_index=True)

    card = score_tracker_predictions(
        all_preds,
        labels,
        model_id="P1",
        output_name="sp500_score",
        label_name="scaled_5d_return",
        horizon_days=5,
    )
    assert card["n_joined"] == 6
    assert not card["yearly_table"].empty
    assert "rmse" in card["overall"]
