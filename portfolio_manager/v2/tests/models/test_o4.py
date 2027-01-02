"""Comprehensive CPU-only tests for Wave 1 Task M14 — Model O4 (Combined verdict)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from contracts.calendar import subtract_xnys_sessions
from contracts.model_base import BaseV2Model
from contracts.schemas import SCORES_COLUMNS, coerce_utc_timestamps, read_parquet
from contracts.validators import ContractViolationError, validate_scores
from contracts.wiring import WIRING_TABLE
from src.lock import DataGateLockedError
from src.models.o4 import (
    O4_INPUT_FEAT_DIM,
    O4_OUTPUT_NAMES,
    O4_RAW_INPUT_KEYS,
    O4_UPSTREAM_MODELS,
    O4Model,
    extract_o4_inputs_at_time,
    load_o4_config,
    load_rules_starting_levels,
    parse_score_inputs_to_arrays,
    score_o4,
    starting_exit_levels,
    train_real,
    train_smoke,
    write_o4_scores,
)
from src.models.o4.train import main as train_main
from tests.fake_data.loader import load_fake_tables


def _make_score_dict(
    *,
    bull: float = 0.65,
    bear: float = 0.20,
    neutral: float = 0.15,
    fill_prob: float = 0.72,
    opt_price: float = 100.0,
    p10: float = -0.05,
    p50: float = 0.02,
    p90: float = 0.09,
    path_vol: float = 0.0632455532,  # sqrt(10) * 0.02 -> daily_vol == 0.02
    missing_o1: int = 0,
    missing_o2: int = 0,
    missing_o3: int = 0,
) -> dict[str, dict[str, tuple[float, int]]]:
    return {
        "O1": {
            "prob_bullish": (bull, missing_o1),
            "prob_bearish": (bear, missing_o1),
            "prob_neutral": (neutral, missing_o1),
        },
        "O2": {
            "fill_prob_best": (fill_prob, missing_o2),
            "optimal_limit_price": (opt_price, missing_o2),
        },
        "O3": {
            "path_p10": (p10, missing_o3),
            "path_p50": (p50, missing_o3),
            "path_p90": (p90, missing_o3),
            "path_vol": (path_vol, missing_o3),
        },
    }


def _assert_valid_order(entry: float, tp: float, sl: float, direction: str) -> None:
    assert all(np.isfinite([entry, tp, sl]))
    assert entry > 0.0 and tp > 0.0 and sl > 0.0
    if direction == "long":
        assert sl < entry < tp, f"Expected LONG sl < entry < tp, got sl={sl}, entry={entry}, tp={tp}"
    else:
        assert tp < entry < sl, f"Expected SHORT tp < entry < sl, got tp={tp}, entry={entry}, sl={sl}"


def test_architecture_params_cpu_and_starting_init() -> None:
    full_cfg = load_o4_config(tiny=False)
    tiny_cfg = load_o4_config(tiny=True)
    full_model = O4Model(full_cfg)
    tiny_model = O4Model(tiny_cfg)

    assert isinstance(full_model, BaseV2Model)
    assert full_model.model_id == "O4"
    assert full_model.spec.upstream_scores == ("O1", "O2", "O3")
    assert full_model.spec.raw_inputs == ()
    assert full_model.spec.output_names == O4_OUTPUT_NAMES == (
        "entry_price",
        "take_profit_price",
        "stop_loss_price",
    )
    assert O4_INPUT_FEAT_DIM == 25
    assert full_model.count_parameters() > tiny_model.count_parameters() > 1_000
    assert next(full_model.net.parameters()).device.type == "cpu"
    assert next(tiny_model.net.parameters()).device.type == "cpu"

    tp_mult, sl_mult = load_rules_starting_levels()
    assert tp_mult == pytest.approx(2.8)
    assert sl_mult == pytest.approx(1.4)

    # Check initial head outputs sit right around configured TP / SL priors in daily-vol units.
    exp_tp = float(full_model.config["geometry"]["take_profit_daily_vol_mult"])
    exp_sl = float(full_model.config["geometry"]["stop_loss_daily_vol_mult"])
    sc = _make_score_dict(opt_price=100.0, path_vol=0.02 * np.sqrt(10.0))
    lv = full_model.predict_levels(score_inputs=sc, raw_inputs={}, asset_id="SPY", direction="long")
    assert lv["tp_distance_vol"][0] == pytest.approx(exp_tp, abs=0.08)
    assert lv["sl_distance_vol"][0] == pytest.approx(exp_sl, abs=0.08)
    assert lv["entry_offset_vol"][0] == pytest.approx(0.05, abs=0.05)


def test_exact_wiring_rejects_any_raw_input_and_unlisted_scores() -> None:
    spec = WIRING_TABLE["O4"]
    assert O4_UPSTREAM_MODELS == spec.upstream_scores == ("O1", "O2", "O3")
    assert O4_RAW_INPUT_KEYS == spec.raw_inputs == ()

    model = O4Model(load_o4_config(tiny=True))
    rt = pd.Timestamp("2025-06-27T20:00:00Z")
    sc = _make_score_dict()

    # Reject ANY non-empty raw_inputs everywhere.
    for bad_raw in (
        {"asset_candles": np.zeros((10, 5))},
        {"recent_order_book": pd.DataFrame()},
        {"ref_price": 100.0},
        {"sp500_change": 0.01},
        {"anything": None},
    ):
        with pytest.raises(ValueError, match="raw_inputs"):
            model.validate_inputs(sc, bad_raw)
        with pytest.raises(ValueError, match="raw_inputs"):
            model.predict(run_time=rt, score_inputs=sc, raw_inputs=bad_raw, asset_id="SPY")
        with pytest.raises(ValueError, match="raw_inputs"):
            model.predict_levels(score_inputs=sc, raw_inputs=bad_raw, asset_id="SPY")
        with pytest.raises(ValueError, match="raw_inputs"):
            parse_score_inputs_to_arrays(sc, raw_inputs=bad_raw)
        with pytest.raises(ValueError, match="raw_inputs"):
            extract_o4_inputs_at_time(run_time=rt, asset_id="SPY", scores=None, raw_inputs=bad_raw)

    # Reject unlisted upstream models.
    for extra_mid in ("F1", "P1", "N1", "N3", "X1", "O4"):
        bad_sc = {**sc, extra_mid: {"x": (0.1, 0)}}
        with pytest.raises(ValueError, match="unexpected upstream score"):
            model.validate_inputs(bad_sc, {})
        with pytest.raises(ValueError, match="unexpected upstream score"):
            model.predict(run_time=rt, score_inputs=bad_sc, raw_inputs={}, asset_id="SPY")

    # Reject foreign model_id rows smuggled inside score_inputs["O1"] DataFrame.
    smuggled_df = coerce_utc_timestamps(
        pd.DataFrame(
            [
                {
                    "run_time": rt,
                    "model_id": "F1",
                    "output_name": "rank_score",
                    "asset_id": "SPY",
                    "value": 0.5,
                    "missing_flag": np.int8(0),
                    "fold_id": "live",
                    "trained_through": rt,
                }
            ]
        ),
        ("run_time", "trained_through"),
    )
    with pytest.raises(ValueError, match="foreign model_id"):
        model.predict(run_time=rt, score_inputs={"O1": smuggled_df}, raw_inputs={}, asset_id="SPY")

    # Reject future upstream score row (> run_time) passed directly into predict().
    future_o1 = coerce_utc_timestamps(
        pd.DataFrame(
            [
                {
                    "run_time": rt + pd.Timedelta(days=1),
                    "model_id": "O1",
                    "output_name": "prob_bullish",
                    "asset_id": "SPY",
                    "value": 0.8,
                    "missing_flag": np.int8(0),
                    "fold_id": "live",
                    "trained_through": rt,
                }
            ]
        ),
        ("run_time", "trained_through"),
    )
    with pytest.raises(ContractViolationError, match="Future upstream score"):
        model.predict(run_time=rt, score_inputs={"O1": future_o1}, raw_inputs={}, asset_id="SPY")


def test_starting_exit_levels_baseline_helper() -> None:
    long_lv = starting_exit_levels(100.0, 0.02, "long")
    assert long_lv["entry_price"] == pytest.approx(100.0)
    assert long_lv["take_profit_price"] == pytest.approx(105.6)
    assert long_lv["stop_loss_price"] == pytest.approx(97.2)
    _assert_valid_order(long_lv["entry_price"], long_lv["take_profit_price"], long_lv["stop_loss_price"], "long")

    short_lv = starting_exit_levels(100.0, 0.02, "short")
    assert short_lv["entry_price"] == pytest.approx(100.0)
    assert short_lv["take_profit_price"] == pytest.approx(94.4)
    assert short_lv["stop_loss_price"] == pytest.approx(102.8)
    _assert_valid_order(short_lv["entry_price"], short_lv["take_profit_price"], short_lv["stop_loss_price"], "short")

    # Extreme vol stays strictly positive and strictly ordered.
    ext_long = starting_exit_levels(50.0, 1.2, "long")
    ext_short = starting_exit_levels(50.0, 1.2, "short")
    _assert_valid_order(ext_long["entry_price"], ext_long["take_profit_price"], ext_long["stop_loss_price"], "long")
    _assert_valid_order(ext_short["entry_price"], ext_short["take_profit_price"], ext_short["stop_loss_price"], "short")

    # Zero daily vol still enforces strict ordering via eps.
    zero_vol_long = starting_exit_levels(100.0, 0.0, "long")
    _assert_valid_order(
        zero_vol_long["entry_price"], zero_vol_long["take_profit_price"], zero_vol_long["stop_loss_price"], "long"
    )

    with pytest.raises(ValueError):
        starting_exit_levels(0.0, 0.02, "long")
    with pytest.raises(ValueError):
        starting_exit_levels(100.0, -0.01, "long")
    with pytest.raises(ValueError):
        starting_exit_levels(100.0, 0.02, "sideways")


def test_long_short_geometry_and_extreme_scales() -> None:
    model = O4Model(load_o4_config(tiny=True))
    rt = pd.Timestamp("2025-06-27T20:00:00Z")

    # Inferred LONG (bull > bear) and inferred SHORT (bear > bull).
    bull_sc = _make_score_dict(bull=0.75, bear=0.15, opt_price=250.0)
    bear_sc = _make_score_dict(bull=0.15, bear=0.75, opt_price=250.0)

    df_long = model.predict(run_time=rt, score_inputs=bull_sc, raw_inputs={}, asset_id="AAPL")
    df_short = model.predict(run_time=rt, score_inputs=bear_sc, raw_inputs={}, asset_id="AAPL")
    assert list(df_long.columns) == list(SCORES_COLUMNS)
    assert tuple(df_long["output_name"]) == O4_OUTPUT_NAMES
    assert df_long["missing_flag"].dtype == np.int8
    validate_scores(df_long, enforce_oof_gap=True, allow_live=True)
    validate_scores(df_short, enforce_oof_gap=True, allow_live=True)

    l_vals = dict(zip(df_long["output_name"], df_long["value"], strict=True))
    s_vals = dict(zip(df_short["output_name"], df_short["value"], strict=True))
    _assert_valid_order(l_vals["entry_price"], l_vals["take_profit_price"], l_vals["stop_loss_price"], "long")
    _assert_valid_order(s_vals["entry_price"], s_vals["take_profit_price"], s_vals["stop_loss_price"], "short")

    # Explicit direction overrides O1 probabilities.
    df_override = model.predict(
        run_time=rt, score_inputs=bull_sc, raw_inputs={}, asset_id="AAPL", direction="short"
    )
    o_vals = dict(zip(df_override["output_name"], df_override["value"], strict=True))
    _assert_valid_order(o_vals["entry_price"], o_vals["take_profit_price"], o_vals["stop_loss_price"], "short")

    # Micro-price and BTC-scale prices + extreme network logits stay strictly positive & ordered.
    with torch.no_grad():
        for p in model.net.parameters():
            p.mul_(50.0)
    for aid, price, pvol, d in (
        ("MICRO", 0.0005, 0.00001, "long"),
        ("BTC/USD", 120_000.0, 5.0, "short"),
        ("SPY", 500.0, -0.5, "long"),
    ):
        lv = model.predict_levels(
            score_inputs=_make_score_dict(opt_price=price, path_vol=pvol),
            raw_inputs={},
            asset_id=aid,
            direction=d,
        )
        _assert_valid_order(
            float(lv["entry_price"][0]),
            float(lv["take_profit_price"][0]),
            float(lv["stop_loss_price"][0]),
            d,
        )


def test_memorizes_32_fake_examples_cpu() -> None:
    model, metrics = train_smoke(n_samples=32, use_tiny=True)
    assert model.is_fitted is True
    assert metrics["order_valid_rate"] == 1.0
    assert np.isfinite(metrics["initial_loss"]) and np.isfinite(metrics["final_loss"])
    assert metrics["final_loss"] < metrics["initial_loss"] * 0.10, (
        f"Expected sharp loss drop on 32 fake examples, got {metrics}"
    )
    assert metrics["r2_log_dist"] > 0.90, f"Expected high R2 on 32 fake examples, got {metrics}"


def test_pnl_surrogate_loss_learns_with_finite_gradients() -> None:
    rng = np.random.default_rng(7)
    n = 16
    t_steps = 10
    raw_v = np.column_stack(
        [
            rng.uniform(0.2, 0.8, size=n),
            rng.uniform(0.2, 0.8, size=n),
            rng.uniform(0.1, 0.5, size=n),
            rng.uniform(0.3, 0.9, size=n),
            rng.uniform(50.0, 200.0, size=n),
            rng.uniform(-0.10, -0.01, size=n),
            rng.uniform(-0.02, 0.04, size=n),
            rng.uniform(0.02, 0.14, size=n),
            rng.uniform(0.04, 0.10, size=n),
        ]
    )
    signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    # Construct profitable drift aligned with trade direction.
    drift = np.linspace(0.0, 0.06, t_steps)[None, :] * signs[:, None]
    noise = rng.normal(0.0, 0.005, size=(n, t_steps))
    close_path = drift + noise
    high_path = close_path + 0.015
    low_path = close_path - 0.015

    cfg = load_o4_config(tiny=True)
    cfg["smoke_training"]["max_epochs"] = 40
    model = O4Model(cfg)
    metrics = model.fit_smoke(
        {
            "raw_values": raw_v,
            "missing_flags": np.zeros_like(raw_v),
            "direction_sign": signs,
            "horizon_days": np.full((n,), 10.0),
            "future_log_high": high_path,
            "future_log_low": low_path,
            "future_log_close": close_path,
            "spread_bps": np.full((n,), 5.0),
        }
    )
    assert metrics["loss_mode_pnl"] == 1.0
    assert np.isfinite(metrics["final_loss"])
    assert metrics["final_loss"] < metrics["initial_loss"]
    assert metrics["order_valid_rate"] == 1.0


def test_missing_values_and_skipped_branches_produce_valid_levels() -> None:
    model = O4Model(load_o4_config(tiny=True))
    rt = pd.Timestamp("2025-06-27T20:00:00Z")

    # 1) O1 skipped (None) -> still finite strictly ordered levels, missing_flag=0 (O2 anchor present).
    sc_no_o1 = {"O1": None, "O2": _make_score_dict()["O2"], "O3": _make_score_dict()["O3"]}
    df1 = model.predict(run_time=rt, score_inputs=sc_no_o1, raw_inputs={}, asset_id="SPY")
    assert (df1["missing_flag"] == 0).all()
    _assert_valid_order(*df1["value"].tolist(), "long")

    # 2) O3 skipped (missing_flag=1) -> uses default daily vol, still valid.
    sc_no_o3 = _make_score_dict(missing_o3=1)
    df2 = model.predict(run_time=rt, score_inputs=sc_no_o3, raw_inputs={}, asset_id="SPY", direction="short")
    assert (df2["missing_flag"] == 0).all()
    _assert_valid_order(*df2["value"].tolist(), "short")

    # 3) O2 skipped -> falls back to fallback_ref_price, marks missing_flag=1, strictly ordered!
    sc_no_o2 = _make_score_dict(missing_o2=1)
    df3_l = model.predict(run_time=rt, score_inputs=sc_no_o2, raw_inputs={}, asset_id="SPY", direction="long")
    df3_s = model.predict(run_time=rt, score_inputs=sc_no_o2, raw_inputs={}, asset_id="SPY", direction="short")
    assert (df3_l["missing_flag"] == 1).all()
    assert (df3_s["missing_flag"] == 1).all()
    _assert_valid_order(*df3_l["value"].tolist(), "long")
    _assert_valid_order(*df3_s["value"].tolist(), "short")

    # 4) ALL upstream branches skipped (None) -> no crash, missing_flag=1, strictly ordered.
    df4 = model.predict(run_time=rt, score_inputs={}, raw_inputs={}, asset_id="SPY", direction="short")
    assert (df4["missing_flag"] == 1).all()
    _assert_valid_order(*df4["value"].tolist(), "short")
    validate_scores(df4, enforce_oof_gap=True, allow_live=True)

    # 5) NaN, +inf, -inf, and negative price/vol inputs -> zero crashes, finite strictly ordered levels.
    corrupt_sc = {
        "O1": {
            "prob_bullish": (float("nan"), 0),
            "prob_bearish": (float("inf"), 0),
            "prob_neutral": (float("-inf"), 0),
        },
        "O2": {
            "fill_prob_best": (float("nan"), 0),
            "optimal_limit_price": (-42.0, 0),
        },
        "O3": {
            "path_p10": (float("inf"), 0),
            "path_p50": (float("nan"), 0),
            "path_p90": (float("-inf"), 0),
            "path_vol": (-3.0, 0),
        },
    }
    df5 = model.predict(run_time=rt, score_inputs=corrupt_sc, raw_inputs={}, asset_id="SPY", direction="long")
    assert (df5["missing_flag"] == 1).all()
    _assert_valid_order(*df5["value"].tolist(), "long")


def test_save_and_reload_exact_match(tmp_path: Path) -> None:
    model, _ = train_smoke(n_samples=32, use_tiny=True)
    save_dir = tmp_path / "o4_saved"
    model.save(save_dir)
    reloaded = O4Model.load(save_dir)

    rt = pd.Timestamp("2025-06-27T20:00:00Z")
    for sc, direction in (
        (_make_score_dict(opt_price=142.5, bull=0.7, bear=0.1), "long"),
        (_make_score_dict(opt_price=68_500.0, bull=0.1, bear=0.8, path_vol=0.12), "short"),
        (_make_score_dict(missing_o1=1, missing_o3=1, opt_price=55.0), "long"),
        ({}, "short"),
    ):
        a = model.predict(run_time=rt, score_inputs=sc, raw_inputs={}, asset_id="TEST", direction=direction)
        b = reloaded.predict(run_time=rt, score_inputs=sc, raw_inputs={}, asset_id="TEST", direction=direction)
        pd.testing.assert_frame_equal(a.drop(columns=["value"]), b.drop(columns=["value"]))
        assert np.allclose(a["value"].to_numpy(), b["value"].to_numpy(), rtol=0.0, atol=1e-12)


def test_data_gate_lock_and_score_o4_oof(tmp_path: Path) -> None:
    model = O4Model(load_o4_config(tiny=True))
    with pytest.raises(DataGateLockedError):
        train_real()
    with pytest.raises(DataGateLockedError):
        model.fit({"raw_values": np.zeros((2, 9)), "missing_flags": np.zeros((2, 9)), "direction_sign": np.ones(2)})
    with pytest.raises(DataGateLockedError):
        train_main([])

    # CLI smoke test runs cleanly on CPU.
    smoke_dir = tmp_path / "cli_o4"
    metrics = train_main(["--smoke", "--out-dir", str(smoke_dir), "--n-samples", "32"])
    assert (smoke_dir / "weights.pt").is_file()
    assert (smoke_dir / "metadata.json").is_file()
    assert metrics["order_valid_rate"] == 1.0

    # Score fake_data O1/O2/O3 strictly via score_o4 with valid OOF XNYS purge gap.
    tables = load_fake_tables()
    sc_df = tables["scores"]
    up_rts = sorted(sc_df.loc[sc_df["model_id"].isin(O4_UPSTREAM_MODELS), "run_time"].unique())
    rt_latest = up_rts[-1]
    tt_oof = subtract_xnys_sessions(rt_latest, 10)
    reloaded = O4Model.load(smoke_dir)
    out_df = score_o4(
        reloaded,
        scores_df=sc_df,
        asset_ids=["SPY"],
        run_times=[rt_latest],
        fold_id="wf_2025",
        trained_through=tt_oof,
        enforce_oof_gap=True,
    )
    assert len(out_df) == 3
    assert set(out_df["output_name"]) == set(O4_OUTPUT_NAMES)
    validate_scores(out_df, enforce_oof_gap=True, allow_live=False)

    out_path = write_o4_scores(out_df, tmp_path / "o4_scores.parquet", allow_live=False)
    rt_back = read_parquet(out_path, "scores")
    assert len(rt_back) == 3
    validate_scores(rt_back, enforce_oof_gap=True, allow_live=False)
