"""Comprehensive tests for Wave 1 Task S2 (src/live/run.py — 21-model pipeline runner)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from contracts.schemas import SCORES_COLUMNS, read_parquet
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import EXECUTION_ORDER, WIRING_TABLE
from src.live.run import (
    OrderIntent,
    PortfolioPipelineRunner,
    build_tiny_pipeline_models,
    main,
    validate_order_geometry,
)
from tests.fake_data.loader import load_fake_tables

RUN_TIME = pd.Timestamp("2025-06-30T20:01:00+00:00")
FAST_CANDIDATES = ["SPY", "MCHI", "INDA", "AAPL", "MSFT", "BTC/USD", "ETH/USD", "SOL/USD", "LINK/USD"]
ALL_EQ_ETB = ["SPY", "MCHI", "INDA", "AAPL", "MSFT"]


@pytest.fixture(scope="module")
def fake_tables() -> dict[str, pd.DataFrame]:
    return load_fake_tables()


@pytest.fixture(scope="module")
def tiny_models() -> dict[str, Any]:
    return build_tiny_pipeline_models(max_trained_through=RUN_TIME)


class _ModelPredictWrapper:
    """Thin delegating wrapper to override a single model's predict() output in tests."""

    def __init__(self, base: Any, transform) -> None:
        self._base = base
        self._transform = transform

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def predict(self, **kwargs: Any) -> pd.DataFrame:
        df = self._base.predict(**kwargs)
        return self._transform(df, kwargs)


def _assert_all_21_and_wiring(res) -> None:
    assert res.execution_order == EXECUTION_ORDER
    assert len(res.execution_order) == 21
    emitted = set(res.scores_df["model_id"].astype(str).unique().tolist())
    assert emitted == set(EXECUTION_ORDER)
    validate_scores(res.scores_df, enforce_oof_gap=True, allow_live=(res.fold_id == "live"))
    assert list(res.scores_df.columns) == list(SCORES_COLUMNS)
    # Exact wiring audit for every one of the 21 models
    assert set(res.wiring_verified.keys()) == set(EXECUTION_ORDER)
    for mid in EXECUTION_ORDER:
        spec = WIRING_TABLE[mid]
        assert set(res.wiring_verified[mid]["scores"]) == set(spec.upstream_scores), f"Score wiring mismatch for {mid}"
        assert set(res.wiring_verified[mid]["raw"]) == set(spec.raw_inputs), f"Raw wiring mismatch for {mid}"


def _assert_order_intent_valid(oi: OrderIntent, equity: float = 100_000.0) -> None:
    assert oi.target_dollars > 0.0 and math.isfinite(oi.target_dollars)
    assert validate_order_geometry(oi.side, oi.entry_price, oi.take_profit_price, oi.stop_loss_price)
    if oi.asset_class == "crypto":
        assert oi.side == "long"
    if oi.side == "short":
        assert oi.asset_class == "equity"
        assert oi.target_dollars <= equity * 0.03 + 1e-6
        assert oi.max_short_nav_frac == pytest.approx(0.03)
    assert oi.cancel_leftover_exits_first is True
    ts = pd.Timestamp(oi.day14_exit_time)
    assert ts.tzinfo is not None


def _make_deterministic_f2_wrapper(base_f2: Any, allocs: dict[str, float]):
    """Force deterministic F2 target_dollars while preserving missing_flag=1 for skipped markets."""

    def _transform(df: pd.DataFrame, kwargs: dict[str, Any]) -> pd.DataFrame:
        out = df.copy()
        for idx, row in out.iterrows():
            aid = str(row["asset_id"])
            if aid in allocs and int(row["missing_flag"]) == 0:
                out.at[idx, "value"] = np.float64(allocs[aid])
        return out

    return _ModelPredictWrapper(base_f2, _transform)


def _make_deterministic_f1_wrapper(base_f1: Any, scores: dict[str, float]):
    def _transform(df: pd.DataFrame, kwargs: dict[str, Any]) -> pd.DataFrame:
        out = df.copy()
        for idx, row in out.iterrows():
            aid = str(row["asset_id"])
            if aid in scores:
                out.at[idx, "value"] = np.float64(scores[aid])
                out.at[idx, "missing_flag"] = np.int8(0)
        return out

    return _ModelPredictWrapper(base_f1, _transform)


def _make_deterministic_o1_wrapper(base_o1: Any, dirs: dict[str, str]):
    def _transform(df: pd.DataFrame, kwargs: dict[str, Any]) -> pd.DataFrame:
        out = df.copy()
        for aid, d in dirs.items():
            if d == "bullish":
                probs = {"prob_bullish": 0.85, "prob_bearish": 0.05, "prob_neutral": 0.10}
            elif d == "bearish":
                probs = {"prob_bullish": 0.05, "prob_bearish": 0.85, "prob_neutral": 0.10}
            else:
                probs = {"prob_bullish": 0.20, "prob_bearish": 0.20, "prob_neutral": 0.60}
            for oname, pval in probs.items():
                mask = (out["asset_id"] == aid) & (out["output_name"] == oname)
                out.loc[mask, "value"] = np.float64(pval)
                out.loc[mask, "missing_flag"] = np.int8(0)
        return out

    return _ModelPredictWrapper(base_o1, _transform)


def _make_learned_missing_assert(res, model_id: str, model_obj: Any, expect_missing: bool) -> None:
    sub = res.scores_df.loc[res.scores_df["model_id"] == model_id]
    assert not sub.empty
    if expect_missing:
        assert (sub["missing_flag"] == 1).all(), f"Expected all {model_id} rows missing_flag=1"
        learned = model_obj.head.learned_missing_value.detach().cpu().to(float).numpy()
        assert np.allclose(sub["value"].to_numpy(dtype=float), learned, atol=1e-6)
    else:
        assert (sub["missing_flag"] == 0).all(), f"Expected all {model_id} rows missing_flag=0"


def _runner_with_overrides(tiny_models: dict[str, Any], **overrides: Any) -> PortfolioPipelineRunner:
    merged = dict(tiny_models)
    merged.update(overrides)
    return PortfolioPipelineRunner(models=merged, device="cpu")


def test_both_markets_on_full_21_models_and_outputs(
    fake_tables: dict[str, pd.DataFrame],
    tiny_models: dict[str, Any],
    tmp_path: Path,
) -> None:
    runner = _runner_with_overrides(
        tiny_models,
        F1=_make_deterministic_f1_wrapper(
            tiny_models["F1"],
            {"SPY": -2.5, "AAPL": 3.0, "BTC/USD": 2.8, "ETH/USD": -1.5, "LINK/USD": 2.2},
        ),
        F2=_make_deterministic_f2_wrapper(
            tiny_models["F2"],
            {"SPY": -50_000.0, "AAPL": 10_000.0, "BTC/USD": 8_000.0, "ETH/USD": -5_000.0, "LINK/USD": 4_000.0},
        ),
    )
    out_dir = tmp_path / "both_on"
    res = runner.run(
        series_df=fake_tables["series"],
        articles_df=fake_tables["articles"],
        order_book_df=fake_tables["order_book"],
        run_time=RUN_TIME,
        force_market_switches={"equities": True, "crypto": True},
        account_equity_usd=100_000.0,
        easy_to_borrow_assets=ALL_EQ_ETB,
        alts_unlocked_override=True,
        candidate_assets=FAST_CANDIDATES,
        o3_n_paths=8,
        o3_ddim_steps=3,
        out_dir=out_dir,
    )
    _assert_all_21_and_wiring(res)
    assert res.effective_market_switches == {"equities": True, "crypto": True}
    for mid in ("N3", "N4", "N5", "N6"):
        _make_learned_missing_assert(res, mid, tiny_models[mid], expect_missing=False)

    # Confirm we got valid orders across both markets (SPY short capped at 3% = $3,000; BTC/USD long)
    by_sym = {oi.symbol: oi for oi in res.order_intents}
    assert "BTC/USD" in by_sym
    assert by_sym["BTC/USD"].asset_class == "crypto"
    assert by_sym["BTC/USD"].side == "long"
    assert "SPY" in by_sym
    assert by_sym["SPY"].side == "short"
    assert by_sym["SPY"].target_dollars == pytest.approx(3_000.0)
    assert by_sym["SPY"].easy_to_borrow_checked is True
    # Bearish crypto ETH/USD MUST be skipped, never shorted
    assert "ETH/USD" not in by_sym
    assert any(s["asset_id"] == "ETH/USD" and s["reason"] == "crypto_long_only" for s in res.skipped_picks)
    for oi in res.order_intents:
        _assert_order_intent_valid(oi, equity=100_000.0)

    # Check persisted Parquet & JSON summary
    scores_path = Path(res.output_paths["scores_parquet"])
    summary_path = Path(res.output_paths["summary_json"])
    assert scores_path.is_file()
    assert summary_path.is_file()
    reloaded = read_parquet(scores_path, "scores")
    validate_scores(reloaded, enforce_oof_gap=True, allow_live=True)
    assert set(reloaded["model_id"].unique()) == set(EXECUTION_ORDER)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["n_models_emitted"] == 21
    assert summary["n_order_intents"] == len(res.order_intents)


def test_equities_off_crypto_on(
    fake_tables: dict[str, pd.DataFrame],
    tiny_models: dict[str, Any],
) -> None:
    runner = _runner_with_overrides(
        tiny_models,
        F1=_make_deterministic_f1_wrapper(
            tiny_models["F1"],
            {"SPY": -2.0, "MCHI": 3.5, "BTC/USD": 2.8, "LINK/USD": 2.0, "ETH/USD": -1.2},
        ),
        F2=_make_deterministic_f2_wrapper(
            tiny_models["F2"],
            {"SPY": -3_000.0, "MCHI": 10_000.0, "BTC/USD": 5_000.0, "LINK/USD": 4_000.0},
        ),
    )
    res = runner.run(
        series_df=fake_tables["series"],
        articles_df=fake_tables["articles"],
        order_book_df=fake_tables["order_book"],
        run_time=RUN_TIME,
        force_market_switches={"equities": False, "crypto": True},
        account_equity_usd=100_000.0,
        easy_to_borrow_assets=ALL_EQ_ETB,
        alts_unlocked_override=True,
        candidate_assets=FAST_CANDIDATES,
        o3_n_paths=8,
        o3_ddim_steps=3,
    )
    _assert_all_21_and_wiring(res)
    assert res.effective_market_switches == {"equities": False, "crypto": True}
    # Equity news LLMs carry learned missing values + missing_flag=1
    _make_learned_missing_assert(res, "N3", tiny_models["N3"], expect_missing=True)
    _make_learned_missing_assert(res, "N5", tiny_models["N5"], expect_missing=True)
    # Crypto news LLMs remain active
    _make_learned_missing_assert(res, "N4", tiny_models["N4"], expect_missing=False)
    _make_learned_missing_assert(res, "N6", tiny_models["N6"], expect_missing=False)
    # F2 equity rows are zeroed with missing_flag=1
    f2_eq = res.scores_df.loc[
        (res.scores_df["model_id"] == "F2") & (res.scores_df["asset_id"].isin(ALL_EQ_ETB))
    ]
    assert not f2_eq.empty
    assert (f2_eq["missing_flag"] == 1).all()
    assert (f2_eq["value"] == 0.0).all()
    # Zero equity orders; crypto long-only orders allowed
    assert all(oi.asset_class == "crypto" and oi.side == "long" for oi in res.order_intents)
    assert any(oi.symbol == "BTC/USD" for oi in res.order_intents)
    for oi in res.order_intents:
        _assert_order_intent_valid(oi)


def test_equities_on_crypto_off(
    fake_tables: dict[str, pd.DataFrame],
    tiny_models: dict[str, Any],
) -> None:
    runner = _runner_with_overrides(
        tiny_models,
        F1=_make_deterministic_f1_wrapper(
            tiny_models["F1"],
            {"SPY": -2.5, "MCHI": 3.0, "BTC/USD": 3.5, "LINK/USD": 3.2},
        ),
        F2=_make_deterministic_f2_wrapper(
            tiny_models["F2"],
            {"SPY": -3_000.0, "MCHI": 9_000.0, "BTC/USD": 8_000.0, "LINK/USD": 6_000.0},
        ),
    )
    res = runner.run(
        series_df=fake_tables["series"],
        articles_df=fake_tables["articles"],
        order_book_df=fake_tables["order_book"],
        run_time=RUN_TIME,
        force_market_switches={"equities": True, "crypto": False},
        account_equity_usd=100_000.0,
        easy_to_borrow_assets=ALL_EQ_ETB,
        alts_unlocked_override=True,
        candidate_assets=FAST_CANDIDATES,
        o3_n_paths=8,
        o3_ddim_steps=3,
    )
    _assert_all_21_and_wiring(res)
    assert res.effective_market_switches == {"equities": True, "crypto": False}
    _make_learned_missing_assert(res, "N3", tiny_models["N3"], expect_missing=False)
    _make_learned_missing_assert(res, "N5", tiny_models["N5"], expect_missing=False)
    _make_learned_missing_assert(res, "N4", tiny_models["N4"], expect_missing=True)
    _make_learned_missing_assert(res, "N6", tiny_models["N6"], expect_missing=True)
    # F2 crypto rows are zeroed with missing_flag=1
    f2_cr = res.scores_df.loc[
        (res.scores_df["model_id"] == "F2") & (res.scores_df["asset_id"].str.contains("/", regex=False))
    ]
    assert not f2_cr.empty
    assert (f2_cr["missing_flag"] == 1).all()
    assert (f2_cr["value"] == 0.0).all()
    # Zero crypto orders; equity orders allowed
    assert all(oi.asset_class == "equity" for oi in res.order_intents)
    assert any(oi.symbol in ("SPY", "MCHI") for oi in res.order_intents)
    for oi in res.order_intents:
        _assert_order_intent_valid(oi)


def test_both_markets_off_zero_orders_keeps_open_positions(
    fake_tables: dict[str, pd.DataFrame],
    tiny_models: dict[str, Any],
) -> None:
    runner = _runner_with_overrides(tiny_models)
    open_pos = [{"symbol": "MSFT", "quantity": 10.0, "side": "long", "market_value": 4_000.0}]
    res = runner.run(
        series_df=fake_tables["series"],
        articles_df=fake_tables["articles"],
        order_book_df=fake_tables["order_book"],
        run_time=RUN_TIME,
        force_market_switches={"equities": False, "crypto": False},
        account_equity_usd=100_000.0,
        cash_usd=96_000.0,
        open_positions=open_pos,
        easy_to_borrow_assets=ALL_EQ_ETB,
        candidate_assets=FAST_CANDIDATES,
        o3_n_paths=8,
        o3_ddim_steps=3,
    )
    _assert_all_21_and_wiring(res)
    assert res.effective_market_switches == {"equities": False, "crypto": False}
    for mid in ("N3", "N4", "N5", "N6"):
        _make_learned_missing_assert(res, mid, tiny_models[mid], expect_missing=True)
    f2_non_cash = res.scores_df.loc[
        (res.scores_df["model_id"] == "F2") & (res.scores_df["asset_id"] != "CASH")
    ]
    assert (f2_non_cash["missing_flag"] == 1).all()
    assert (f2_non_cash["value"] == 0.0).all()
    f2_cash = res.scores_df.loc[
        (res.scores_df["model_id"] == "F2") & (res.scores_df["asset_id"] == "CASH")
    ]
    assert float(f2_cash["value"].iloc[-1]) == pytest.approx(96_000.0)
    assert res.order_intents == []
    assert res.kept_open_positions == ["MSFT"]


def test_ranker_vs_o1_disagreement_and_repeat_held_skipped(
    fake_tables: dict[str, pd.DataFrame],
    tiny_models: dict[str, Any],
) -> None:
    runner = _runner_with_overrides(
        tiny_models,
        F1=_make_deterministic_f1_wrapper(
            tiny_models["F1"],
            {"MCHI": 3.5, "SPY": -3.5, "BTC/USD": 3.0, "LINK/USD": 2.5},
        ),
        F2=_make_deterministic_f2_wrapper(
            tiny_models["F2"],
            {"MCHI": 8_000.0, "SPY": -3_000.0, "BTC/USD": 6_000.0, "LINK/USD": 4_000.0},
        ),
        # MCHI long contradicts bearish O1; SPY short contradicts bullish O1; BTC/USD agrees bullish
        O1=_make_deterministic_o1_wrapper(
            tiny_models["O1"],
            {"MCHI": "bearish", "SPY": "bullish", "BTC/USD": "bullish", "LINK/USD": "bullish"},
        ),
    )
    res = runner.run(
        series_df=fake_tables["series"],
        articles_df=fake_tables["articles"],
        order_book_df=fake_tables["order_book"],
        run_time=RUN_TIME,
        force_market_switches={"equities": True, "crypto": True},
        account_equity_usd=100_000.0,
        held_assets=["LINK/USD"],
        easy_to_borrow_assets=ALL_EQ_ETB,
        alts_unlocked_override=True,
        candidate_assets=FAST_CANDIDATES,
        o3_n_paths=8,
        o3_ddim_steps=3,
    )
    _assert_all_21_and_wiring(res)
    emitted_syms = {oi.symbol for oi in res.order_intents}
    assert "MCHI" not in emitted_syms
    assert "SPY" not in emitted_syms
    assert "LINK/USD" not in emitted_syms
    assert "BTC/USD" in emitted_syms
    reasons = {(s["asset_id"], s["reason"]) for s in res.skipped_picks}
    assert ("MCHI", "chart_disagreement") in reasons
    assert ("SPY", "chart_disagreement") in reasons
    assert ("LINK/USD", "already_held") in reasons
    assert res.kept_open_positions == ["LINK/USD"]


def test_short_rules_and_alt_coin_unlock_gate(
    fake_tables: dict[str, pd.DataFrame],
    tiny_models: dict[str, Any],
) -> None:
    runner = _runner_with_overrides(
        tiny_models,
        F1=_make_deterministic_f1_wrapper(
            tiny_models["F1"],
            {"SPY": -3.5, "MCHI": -3.0, "BTC/USD": 2.5, "LINK/USD": 3.5},
        ),
        F2=_make_deterministic_f2_wrapper(
            tiny_models["F2"],
            {"SPY": -2_000.0, "MCHI": -2_000.0, "BTC/USD": 500.0, "LINK/USD": 500.0},
        ),
    )

    # 1) Equity below $2,000 blocks ALL shorts + alt_unlocked=False blocks LINK/USD
    res_low_eq = runner.run(
        series_df=fake_tables["series"],
        articles_df=fake_tables["articles"],
        order_book_df=fake_tables["order_book"],
        run_time=RUN_TIME,
        force_market_switches={"equities": True, "crypto": True},
        account_equity_usd=1_500.0,
        easy_to_borrow_assets=ALL_EQ_ETB,
        alts_unlocked_override=False,
        candidate_assets=["SPY", "MCHI", "BTC/USD", "LINK/USD"],
        o3_n_paths=8,
        o3_ddim_steps=3,
    )
    assert all(oi.side != "short" for oi in res_low_eq.order_intents)
    assert all(oi.symbol != "LINK/USD" for oi in res_low_eq.order_intents)
    reasons_low = {(s["asset_id"], s["reason"]) for s in res_low_eq.skipped_picks}
    assert ("LINK/USD", "alts_locked_x1") in reasons_low
    assert ("SPY", "equity_below_2000") in reasons_low

    # 2) ETB list blocks non-ETB short (SPY missing from ETB list)
    res_etb = runner.run(
        series_df=fake_tables["series"],
        articles_df=fake_tables["articles"],
        order_book_df=fake_tables["order_book"],
        run_time=RUN_TIME,
        force_market_switches={"equities": True, "crypto": False},
        account_equity_usd=100_000.0,
        easy_to_borrow_assets=["MCHI"],
        candidate_assets=["SPY", "MCHI"],
        o3_n_paths=8,
        o3_ddim_steps=3,
    )
    assert all(oi.symbol != "SPY" for oi in res_etb.order_intents)
    assert any(s["asset_id"] == "SPY" and s["reason"] == "not_easy_to_borrow" for s in res_etb.skipped_picks)

    # 3) require_etb_list_for_shorts=True with None blocks ALL shorts safely
    res_no_etb = runner.run(
        series_df=fake_tables["series"],
        articles_df=fake_tables["articles"],
        order_book_df=fake_tables["order_book"],
        run_time=RUN_TIME,
        force_market_switches={"equities": True, "crypto": False},
        account_equity_usd=100_000.0,
        easy_to_borrow_assets=None,
        require_etb_list_for_shorts=True,
        candidate_assets=["SPY", "MCHI"],
        o3_n_paths=8,
        o3_ddim_steps=3,
    )
    assert all(oi.side != "short" for oi in res_no_etb.order_intents)


def test_day14_holiday_rollback_for_stocks_and_exact_for_crypto(
    fake_tables: dict[str, pd.DataFrame],
    tiny_models: dict[str, Any],
) -> None:
    # 2025-06-21 + 14 calendar days = 2025-07-05 (Saturday); 2025-07-04 is Independence Day.
    # Equities MUST roll back to Thursday 2025-07-03 early-close session (1:00 PM EDT = 17:00 UTC).
    # Crypto MUST stay exact calendar day 14 (2025-07-05T20:00:00+00:00).
    sat_rt = pd.Timestamp("2025-06-21T20:00:00+00:00")
    runner = _runner_with_overrides(
        tiny_models,
        F1=_make_deterministic_f1_wrapper(tiny_models["F1"], {"SPY": 3.0, "BTC/USD": 3.0}),
        F2=_make_deterministic_f2_wrapper(tiny_models["F2"], {"SPY": 5_000.0, "BTC/USD": 5_000.0}),
    )
    res = runner.run(
        series_df=fake_tables["series"],
        articles_df=fake_tables["articles"],
        order_book_df=fake_tables["order_book"],
        run_time=sat_rt,
        trained_through=pd.Timestamp("2025-06-20T20:00:00+00:00"),
        force_market_switches={"equities": True, "crypto": True},
        easy_to_borrow_assets=["SPY"],
        candidate_assets=["SPY", "BTC/USD"],
        o3_n_paths=8,
        o3_ddim_steps=3,
    )
    by_sym = {oi.symbol: oi for oi in res.order_intents}
    assert pd.Timestamp(by_sym["SPY"].day14_exit_time) == pd.Timestamp("2025-07-03T17:00:00+00:00")
    assert pd.Timestamp(by_sym["BTC/USD"].day14_exit_time) == pd.Timestamp("2025-07-05T20:00:00+00:00")


def test_order_intent_geometry_and_future_trained_through_rejected(
    fake_tables: dict[str, pd.DataFrame],
    tiny_models: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="long-only"):
        OrderIntent(
            symbol="BTC/USD",
            asset_class="crypto",
            side="short",
            target_dollars=100.0,
            entry_price=100.0,
            take_profit_price=90.0,
            stop_loss_price=110.0,
            day14_exit_time=RUN_TIME.isoformat(),
        )
    with pytest.raises(ValueError, match="Invalid order geometry"):
        OrderIntent(
            symbol="SPY",
            asset_class="equity",
            side="long",
            target_dollars=100.0,
            entry_price=100.0,
            take_profit_price=95.0,
            stop_loss_price=90.0,
            day14_exit_time=RUN_TIME.isoformat(),
        )
    with pytest.raises(ValueError, match="Invalid order geometry"):
        OrderIntent(
            symbol="SPY",
            asset_class="equity",
            side="short",
            target_dollars=100.0,
            entry_price=100.0,
            take_profit_price=95.0,
            stop_loss_price=99.0,
            day14_exit_time=RUN_TIME.isoformat(),
        )

    # Strict leak guard: runner.run() MUST reject trained_through > run_time (no silent clamping).
    future_tt = RUN_TIME + pd.Timedelta(days=1)
    runner = _runner_with_overrides(tiny_models)
    with pytest.raises(ContractViolationError, match="trained_through > run_time"):
        runner.run(
            series_df=fake_tables["series"],
            articles_df=fake_tables["articles"],
            order_book_df=fake_tables["order_book"],
            run_time=RUN_TIME,
            trained_through=future_tt,
            candidate_assets=["SPY", "BTC/USD"],
            o3_n_paths=4,
            o3_ddim_steps=2,
        )


def test_cli_fake_data_both_off(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_both_off"
    rc = main(
        [
            "--fake-data",
            "--force-equities",
            "off",
            "--force-crypto",
            "off",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["n_models_emitted"] == 21
    assert summary["n_order_intents"] == 0
    assert summary["effective_market_switches"] == {"equities": False, "crypto": False}
